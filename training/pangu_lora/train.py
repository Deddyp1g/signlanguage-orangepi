"""盘古 1B LoRA 训练入口。

模块导入和默认 dry-run 只依赖标准库。只有显式 --execute、数据闸门通过且
CUDA 可用时，才会惰性导入 torch、Transformers、PEFT 或 bitsandbytes。
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import json
import math
import sys
import types
from pathlib import Path
from typing import Any, Mapping, Sequence

from .prep import (
    KNOWN_MODELING_SHA256,
    KNOWN_CONFIGURATION_SHA256,
    PANGU_CHAT_TEMPLATE,
    PANGU_EOS_TOKEN_ID,
    PANGU_PAD_TOKEN_ID,
    PANGU_TOKENIZER_FILE_SHA256,
    PANGU_TRANSFORMERS_VERSION,
    PANGU_VOCAB_SIZE,
    TrainingDataRefusal,
    adapt_modeling_source,
    verify_file_sha256s,
    verify_prepared_directory,
)


DEFAULT_MODEL_DIR = Path("models/llm/openPangu-Embedded-1B-V1.1")
DEFAULT_SEQ_LENGTH = 512
DEFAULT_MICROBATCH = 1
DEFAULT_LORA_RANK = 8
DEFAULT_LORA_ALPHA = 16
DEFAULT_GRADIENT_ACCUMULATION = 8
DEFAULT_TRAINING_CONFIG = {
    "max_steps": 100,
    "gradient_accumulation_steps": DEFAULT_GRADIENT_ACCUMULATION,
    "seq_length": DEFAULT_SEQ_LENGTH,
    "learning_rate": 2e-4,
    "lora_rank": DEFAULT_LORA_RANK,
    "lora_alpha": DEFAULT_LORA_ALPHA,
    "lora_dropout": 0.05,
    "bf16": True,
    "qlora": False,
}
LORA_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


class TrainingRefusal(RuntimeError):
    """训练前置条件不满足时抛出，且不回退 CPU。"""


def load_training_config(
    path: Path | None,
    *,
    overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Load a strict, fingerprinted training config without importing ML libraries."""
    effective = dict(DEFAULT_TRAINING_CONFIG)
    source_sha256 = None
    if path is not None:
        try:
            raw = Path(path).read_bytes()
            loaded = json.loads(raw.decode("utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise TrainingRefusal(f"无法读取训练配置：{path}") from error
        if not isinstance(loaded, dict):
            raise TrainingRefusal("训练配置顶层必须是 JSON 对象")
        unknown = set(loaded) - set(DEFAULT_TRAINING_CONFIG) - {"schema_version"}
        if unknown:
            raise TrainingRefusal(f"训练配置包含 unknown 字段：{', '.join(sorted(unknown))}")
        if loaded.get("schema_version", 1) != 1:
            raise TrainingRefusal("训练配置 schema_version 只支持 1")
        effective.update({key: value for key, value in loaded.items() if key != "schema_version"})
        source_sha256 = hashlib.sha256(raw).hexdigest()
    if overrides:
        unknown = set(overrides) - set(effective)
        if unknown:
            raise TrainingRefusal(f"训练覆盖参数包含 unknown 字段：{', '.join(sorted(unknown))}")
        effective.update({key: value for key, value in overrides.items() if value is not None})

    for field in ("max_steps", "gradient_accumulation_steps", "seq_length", "lora_rank", "lora_alpha"):
        value = effective[field]
        if type(value) is not int or value <= 0:
            raise TrainingRefusal(f"训练配置 {field} 必须是正整数")
    learning_rate = effective["learning_rate"]
    if (
        isinstance(learning_rate, bool)
        or not isinstance(learning_rate, (int, float))
        or not math.isfinite(float(learning_rate))
        or not 0 < learning_rate < 1
    ):
        raise TrainingRefusal("训练配置 learning_rate 必须在 (0, 1) 内")
    if isinstance(effective["lora_dropout"], bool) or not isinstance(effective["lora_dropout"], (int, float)):
        raise TrainingRefusal("训练配置 lora_dropout 必须是数值")
    if not math.isfinite(float(effective["lora_dropout"])) or not 0 <= effective["lora_dropout"] < 1:
        raise TrainingRefusal("训练配置 lora_dropout 必须在 [0, 1) 内")
    if effective["bf16"] is not True:
        raise TrainingRefusal("训练配置 bf16 必须为 true；FP16 训练路径未获验证")
    if type(effective["qlora"]) is not bool:
        raise TrainingRefusal("训练配置 qlora 必须是布尔值")
    canonical_config = json.dumps(effective, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return {
        **effective,
        "config_sha256": hashlib.sha256(canonical_config.encode("utf-8")).hexdigest(),
        "config_source_sha256": source_sha256,
        "config_source_path": str(Path(path).resolve()) if path is not None else None,
    }


def enforce_execute_preconditions(
    manifest: Mapping[str, Any],
    torch_module: Any,
) -> None:
    if manifest.get("gate_approved") is not True:
        raise TrainingRefusal("准备集 manifest 的 gate_approved 不是 true，拒绝训练")
    fingerprint = manifest.get("dataset_fingerprint")
    if not isinstance(fingerprint, str) or not fingerprint:
        raise TrainingRefusal("准备集缺少 dataset_fingerprint，拒绝训练")
    cuda = getattr(torch_module, "cuda", None)
    is_available = getattr(cuda, "is_available", None)
    if not callable(is_available) or not bool(is_available()):
        raise TrainingRefusal("CUDA 不可用，拒绝训练；不会回退 CPU")


def _check_tokenizer_files(
    model_dir: Path,
    expected_hashes: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """按内容核对 tokenizer/config/vocab 文件；同大小变映射也会被拒绝。"""
    try:
        return verify_file_sha256s(
            model_dir,
            PANGU_TOKENIZER_FILE_SHA256 if expected_hashes is None else expected_hashes,
        )
    except TrainingDataRefusal as error:
        raise TrainingRefusal(f"Tokenizer/vocab 材料指纹校验失败：{error}") from error


def _check_model_material(model_dir: Path) -> None:
    """只读核对官方模型目录中的固定配置和 tokenizer 合同，不加载权重。"""
    _check_tokenizer_files(model_dir)
    try:
        config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        tokenizer_config = json.loads(
            (model_dir / "tokenizer_config.json").read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError) as error:
        raise TrainingRefusal("官方模型配置或 tokenizer 配置不可读") from error
    if not isinstance(config, dict) or not isinstance(tokenizer_config, dict):
        raise TrainingRefusal("官方模型配置或 tokenizer 配置顶层必须是对象")
    if (
        config.get("vocab_size") != PANGU_VOCAB_SIZE
        or config.get("eos_token_id") != PANGU_EOS_TOKEN_ID
        or config.get("pad_token_id") != PANGU_PAD_TOKEN_ID
        or config.get("transformers_version") != PANGU_TRANSFORMERS_VERSION
    ):
        raise TrainingRefusal("官方 config 的词表/EOS/pad/Transformers 要求不符合已核对版本")
    if (
        tokenizer_config.get("eos_token") != "[unused10]"
        or tokenizer_config.get("chat_template") != PANGU_CHAT_TEMPLATE
    ):
        raise TrainingRefusal("官方 tokenizer_config 的 EOS/chat_template 不符合已核对版本")
    added_tokens = tokenizer_config.get("added_tokens_decoder")
    if not isinstance(added_tokens, dict) or added_tokens.get("45892", {}).get("content") != "[unused10]":
        raise TrainingRefusal("官方 tokenizer_config 未绑定 [unused10] EOS 映射")


def _check_transformers_dependency(transformers_module: Any) -> None:
    actual = getattr(transformers_module, "__version__", None)
    if actual != PANGU_TRANSFORMERS_VERSION:
        raise TrainingRefusal(
            "Transformers 版本不兼容：模型声明要求 "
            f"{PANGU_TRANSFORMERS_VERSION}，实际为 {actual!r}；当前版本未完成兼容性验证"
        )


def _require_module(name: str, purpose: str) -> Any:
    try:
        return importlib.import_module(name)
    except ImportError as error:
        raise TrainingRefusal(f"缺少 {purpose} 依赖 {name}，未安装则不能执行训练") from error


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise TrainingRefusal(f"无法读取 JSON：{path}") from error
    if not isinstance(value, dict):
        raise TrainingRefusal(f"JSON 顶层必须是对象：{path}")
    return value


def _verify_source_copy_integrity(source_copy: Path) -> dict[str, str]:
    """在动态 import 前核对官方源文本与确定性适配结果。

    副本 manifest 中的哈希只作为可追溯记录；预期适配哈希必须由实际的、
    固定指纹官方源文本重新计算，不能由副本和 sidecar 一起自证。
    """
    if not source_copy.is_dir():
        raise TrainingRefusal(f"CUDA 源码副本目录不存在：{source_copy}")

    manifest = _read_json(source_copy / "cuda_source_manifest.json")
    expected_files = [
        "configuration_openpangu_dense.py",
        "modeling_openpangu_dense.py",
    ]
    if manifest.get("checked_files") != expected_files or manifest.get("copied_files") != expected_files:
        raise TrainingRefusal("CUDA 源码副本清单不是限定且已检查的运行文件")
    if manifest.get("torch_npu_disabled") is not True:
        raise TrainingRefusal("CUDA 源码副本未声明禁用 torch_npu")
    if manifest.get("attention_path") != "standard_eager":
        raise TrainingRefusal("CUDA 源码副本不是 standard_eager 路径")

    source_dir_value = manifest.get("source_dir")
    if not isinstance(source_dir_value, str) or not source_dir_value:
        raise TrainingRefusal("CUDA 源码副本缺少绑定的官方 source_dir")
    source_dir = Path(source_dir_value)
    source_modeling_path = source_dir / "modeling_openpangu_dense.py"
    source_configuration_path = source_dir / "configuration_openpangu_dense.py"
    try:
        source_modeling_bytes = source_modeling_path.read_bytes()
        source_configuration_bytes = source_configuration_path.read_bytes()
    except OSError as error:
        raise TrainingRefusal("绑定的官方源码文件不可读，拒绝导入") from error

    source_modeling_hash = hashlib.sha256(source_modeling_bytes).hexdigest()
    source_configuration_hash = hashlib.sha256(source_configuration_bytes).hexdigest()
    if source_modeling_hash != KNOWN_MODELING_SHA256:
        raise TrainingRefusal("绑定的官方 modeling 源指纹不是固定已核对版本")
    if source_configuration_hash != KNOWN_CONFIGURATION_SHA256:
        raise TrainingRefusal("绑定的官方 configuration 源指纹不是固定已核对版本")
    if manifest.get("source_modeling_sha256") != KNOWN_MODELING_SHA256:
        raise TrainingRefusal("CUDA 源码副本的源指纹不是已审核版本")
    source_hashes = manifest.get("source_file_sha256")
    if not isinstance(source_hashes, dict) or set(source_hashes) != set(expected_files):
        raise TrainingRefusal("CUDA 源码副本缺少逐文件源指纹")
    if (
        source_hashes.get("modeling_openpangu_dense.py") != source_modeling_hash
        or source_hashes.get("configuration_openpangu_dense.py") != source_configuration_hash
    ):
        raise TrainingRefusal("CUDA 源码副本源文件指纹记录与固定官方源不一致")

    modeling_path = source_copy / "modeling_openpangu_dense.py"
    configuration_path = source_copy / "configuration_openpangu_dense.py"
    if not modeling_path.is_file() or not configuration_path.is_file():
        raise TrainingRefusal("CUDA 源码副本缺少已检查的运行源码")
    actual_files = {path.name for path in source_copy.iterdir() if path.is_file()}
    if actual_files != {
        "cuda_source_manifest.json",
        "configuration_openpangu_dense.py",
        "modeling_openpangu_dense.py",
    }:
        raise TrainingRefusal("CUDA 源码副本含有清单外文件，拒绝混合旧副本")

    actual_configuration_bytes = configuration_path.read_bytes()
    actual_configuration_hash = hashlib.sha256(actual_configuration_bytes).hexdigest()
    if actual_configuration_hash != source_configuration_hash:
        raise TrainingRefusal("CUDA 源码副本 configuration 文件指纹不匹配")

    try:
        source_modeling_text = source_modeling_bytes.decode("utf-8")
        modeling_text = modeling_path.read_bytes().decode("utf-8")
        expected_adapted_text = adapt_modeling_source(
            source_modeling_text,
            expected_sha256=KNOWN_MODELING_SHA256,
        )
    except (UnicodeDecodeError, TrainingDataRefusal) as error:
        raise TrainingRefusal("固定官方源码无法按已核对形态安全适配") from error
    expected_adapted_bytes = expected_adapted_text.encode("utf-8")
    expected_adapted_hash = hashlib.sha256(expected_adapted_bytes).hexdigest()
    actual_modeling_bytes = modeling_text.encode("utf-8")
    actual_adapted_hash = hashlib.sha256(actual_modeling_bytes).hexdigest()
    if actual_adapted_hash != expected_adapted_hash:
        raise TrainingRefusal("CUDA 源码副本适配源码不是由固定官方源确定性生成，拒绝导入")
    if manifest.get("adapted_modeling_sha256") != expected_adapted_hash:
        raise TrainingRefusal("CUDA 源码副本适配指纹记录与确定性适配结果不一致")
    if any(
        marker in modeling_text
        for marker in (
            "torch_npu",
            "transfer_to_npu",
            "torch.npu.get_device_name",
            "npu_fused_infer_attention_score",
        )
    ):
        raise TrainingRefusal("CUDA 源码副本仍含 NPU 导入、设备查询或 fused attention")
    if "NPU_ATTN_INFR = False" not in modeling_text or "attention_interface(" not in modeling_text:
        raise TrainingRefusal("CUDA 源码副本未确认标准 eager attention 形态")
    return {
        "source_dir": str(source_dir.resolve()),
        "source_modeling_sha256": source_modeling_hash,
        "source_configuration_sha256": source_configuration_hash,
        "expected_adapted_modeling_sha256": expected_adapted_hash,
        "actual_adapted_modeling_sha256": actual_adapted_hash,
    }


def _load_source_copy(source_copy: Path) -> tuple[type[Any], type[Any]]:
    verified = _verify_source_copy_integrity(source_copy)
    modeling_path = source_copy / "modeling_openpangu_dense.py"
    configuration_path = source_copy / "configuration_openpangu_dense.py"

    package_name = "_pangu_cuda_source_" + verified["source_modeling_sha256"][:12].lower()
    package = types.ModuleType(package_name)
    package.__path__ = [str(source_copy)]
    sys.modules[package_name] = package

    config_name = package_name + ".configuration_openpangu_dense"
    try:
        config_spec = importlib.util.spec_from_file_location(
            config_name,
            configuration_path,
        )
        if config_spec is None or config_spec.loader is None:
            raise ImportError("configuration spec 不可用")
        config_module = importlib.util.module_from_spec(config_spec)
        sys.modules[config_name] = config_module
        config_spec.loader.exec_module(config_module)

        modeling_name = package_name + ".modeling_openpangu_dense"
        modeling_spec = importlib.util.spec_from_file_location(
            modeling_name,
            modeling_path,
        )
        if modeling_spec is None or modeling_spec.loader is None:
            raise ImportError("modeling spec 不可用")
        modeling_module = importlib.util.module_from_spec(modeling_spec)
        sys.modules[modeling_name] = modeling_module
        modeling_spec.loader.exec_module(modeling_module)
    except TrainingRefusal:
        raise
    except Exception as error:
        raise TrainingRefusal(
            "CUDA 源码副本动态导入失败，当前 Transformers/源码组合未完成兼容性验证"
        ) from error
    return (
        config_module.PanguEmbeddedConfig,
        modeling_module.PanguEmbeddedForCausalLM,
    )


def _check_tokenizer(tokenizer: Any) -> None:
    if getattr(tokenizer, "eos_token_id", None) != PANGU_EOS_TOKEN_ID:
        raise TrainingRefusal(
            f"Tokenizer eos_token_id 必须为 {PANGU_EOS_TOKEN_ID}，拒绝猜测 EOS"
        )
    if getattr(tokenizer, "pad_token_id", None) != PANGU_PAD_TOKEN_ID:
        raise TrainingRefusal(
            f"Tokenizer pad_token_id 必须为 {PANGU_PAD_TOKEN_ID}，拒绝猜测 padding"
        )
    if getattr(tokenizer, "vocab_size", None) != PANGU_VOCAB_SIZE:
        raise TrainingRefusal(
            f"Tokenizer vocab_size 必须为真实词表大小 {PANGU_VOCAB_SIZE}"
        )
    convert = getattr(tokenizer, "convert_tokens_to_ids", None)
    if not callable(convert) or convert("[unused10]") != PANGU_EOS_TOKEN_ID:
        raise TrainingRefusal("Tokenizer 的 [unused10] 不是已核对的 EOS token")
    if getattr(tokenizer, "eos_token", None) != "[unused10]":
        raise TrainingRefusal("Tokenizer eos_token 不是 [unused10]")
    template = getattr(tokenizer, "chat_template", None)
    if not isinstance(template, str) or template != PANGU_CHAT_TEMPLATE:
        raise TrainingRefusal("Tokenizer chat_template 与已核对盘古模板不一致")


def _check_model_vocab(model: Any) -> None:
    config = getattr(model, "config", None)
    if getattr(config, "vocab_size", None) != PANGU_VOCAB_SIZE:
        raise TrainingRefusal("模型 config.vocab_size 与真实盘古词表不一致")
    get_embeddings = getattr(model, "get_input_embeddings", None)
    if not callable(get_embeddings):
        raise TrainingRefusal("模型缺少输入 embedding，拒绝猜测词表")
    embeddings = get_embeddings()
    if getattr(embeddings, "num_embeddings", None) != PANGU_VOCAB_SIZE:
        raise TrainingRefusal("模型输入 embedding 行数与真实盘古词表不一致")


def _tokenize_examples(
    rows: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    *,
    max_seq_length: int,
) -> list[dict[str, list[int]]]:
    if max_seq_length <= 0:
        raise TrainingRefusal("seq length 必须为正数")
    examples: list[dict[str, list[int]]] = []
    for row in rows:
        prompt = row["prompt"]
        target = row["target"]
        if not prompt.endswith("[unused9]助手："):
            raise TrainingRefusal(f"记录 {row['id']} 的 prompt 不是盘古 assistant 起始模板")
        if not target.startswith("{") or not target.endswith("}"):
            raise TrainingRefusal(f"记录 {row['id']} 的 target 不是紧凑 JSON")
        try:
            target_value = json.loads(target)
        except json.JSONDecodeError as error:
            raise TrainingRefusal(f"记录 {row['id']} 的 target JSON 无效") from error
        if not isinstance(target_value, dict) or set(target_value) != {"a", "h", "u", "t"}:
            raise TrainingRefusal(f"记录 {row['id']} 的 target 字段不符合跨组件协议")
        if target_value["a"] not in {"keep", "rewrite", "hold"}:
            raise TrainingRefusal(f"记录 {row['id']} 的 target action 无效")
        action = target_value["a"]
        selected_hypothesis = target_value["h"]
        unresolved_indices = target_value["u"]
        text = target_value["t"]
        if (
            not isinstance(unresolved_indices, list)
            or any(
                isinstance(item, bool) or not isinstance(item, int) or item < 0
                for item in unresolved_indices
            )
            or not isinstance(text, str)
        ):
            raise TrainingRefusal(f"记录 {row['id']} 的 target 类型不符合跨组件协议")
        if selected_hypothesis is None:
            if action != "hold" or unresolved_indices or text != "":
                raise TrainingRefusal(f"记录 {row['id']} 的 target 类型不符合跨组件协议")
        elif (
            isinstance(selected_hypothesis, bool)
            or not isinstance(selected_hypothesis, int)
            or selected_hypothesis < 0
            or (action != "hold" and not text.strip())
        ):
            raise TrainingRefusal(f"记录 {row['id']} 的 target 类型不符合跨组件协议")

        prompt_tokens = tokenizer(
            prompt,
            add_special_tokens=False,
            truncation=False,
        )["input_ids"]
        full_text = prompt + target + getattr(tokenizer, "eos_token", "")
        full_tokens = tokenizer(
            full_text,
            add_special_tokens=False,
            truncation=False,
        )["input_ids"]
        if full_tokens[: len(prompt_tokens)] != prompt_tokens:
            raise TrainingRefusal(
                f"记录 {row['id']} 的 tokenizer 无法保持 prompt/assistant 边界"
            )
        assistant_tokens = full_tokens[len(prompt_tokens) :]
        if not assistant_tokens or assistant_tokens[-1] != PANGU_EOS_TOKEN_ID:
            raise TrainingRefusal(
                f"记录 {row['id']} 的 assistant 目标没有明确盘古 EOS"
            )
        if len(full_tokens) > max_seq_length:
            raise TrainingRefusal(
                f"记录 {row['id']} 超过 seq length={max_seq_length}；"
                "为避免静默截断关键答案，训练拒绝该记录"
            )
        examples.append(
            {
                "input_ids": list(full_tokens),
                "attention_mask": [1] * len(full_tokens),
                "labels": [-100] * len(prompt_tokens) + list(assistant_tokens),
            }
        )
    return examples


class AssistantOnlyCollator:
    """仅对 assistant 目标产生 labels，prompt 部分始终为 -100。"""

    def __init__(self, torch_module: Any, pad_token_id: int = PANGU_PAD_TOKEN_ID):
        self.torch = torch_module
        self.pad_token_id = pad_token_id

    def __call__(self, features: Sequence[Mapping[str, Sequence[int]]]) -> dict[str, Any]:
        if not features:
            raise TrainingRefusal("空 batch 不能训练")
        max_length = max(len(feature["input_ids"]) for feature in features)
        input_ids = []
        attention_mask = []
        labels = []
        for feature in features:
            padding = max_length - len(feature["input_ids"])
            input_ids.append(list(feature["input_ids"]) + [self.pad_token_id] * padding)
            attention_mask.append(list(feature["attention_mask"]) + [0] * padding)
            labels.append(list(feature["labels"]) + [-100] * padding)
        return {
            "input_ids": self.torch.tensor(input_ids, dtype=self.torch.long),
            "attention_mask": self.torch.tensor(attention_mask, dtype=self.torch.long),
            "labels": self.torch.tensor(labels, dtype=self.torch.long),
        }


class PreparedDataset:
    def __init__(self, examples: Sequence[Mapping[str, Sequence[int]]]):
        self.examples = [dict(example) for example in examples]

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        return self.examples[index]


def _load_tokenizer(transformers_module: Any, model_dir: Path) -> Any:
    try:
        tokenizer = transformers_module.AutoTokenizer.from_pretrained(
            str(model_dir),
            trust_remote_code=True,
            local_files_only=True,
            use_fast=False,
        )
    except Exception as error:
        raise TrainingRefusal(
            "无法从官方只读模型目录加载盘古 tokenizer；请检查本地依赖和文件"
        ) from error
    _check_tokenizer(tokenizer)
    return tokenizer


def _load_model(
    transformers_module: Any,
    torch_module: Any,
    model_dir: Path,
    source_copy: Path,
    *,
    qlora: bool,
) -> Any:
    config_class, model_class = _load_source_copy(source_copy)
    try:
        config = config_class.from_pretrained(str(model_dir), local_files_only=True)
        config.use_cache = False
        config._attn_implementation = "eager"
        model_kwargs: dict[str, Any] = {
            "config": config,
            "torch_dtype": torch_module.bfloat16,
            "local_files_only": True,
            "attn_implementation": "eager",
        }
        if qlora:
            bitsandbytes = _require_module("bitsandbytes", "QLoRA")
            del bitsandbytes
            model_kwargs["quantization_config"] = transformers_module.BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch_module.bfloat16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
        model = model_class.from_pretrained(str(model_dir), **model_kwargs)
    except TrainingRefusal:
        raise
    except Exception as error:
        raise TrainingRefusal(
            "无法从官方只读模型目录加载盘古模型；训练分支未回退 CPU"
        ) from error
    _check_model_vocab(model)
    model.config.use_cache = False
    return model


def _ensure_training_output_dir(output_dir: Path) -> None:
    """Allow TrainingArguments to pre-create the new run directory."""
    output_dir.mkdir(parents=True, exist_ok=True)


def execute_training(
    *,
    execute: bool = False,
    prepared_dir: Path,
    model_dir: Path,
    source_copy: Path,
    output_dir: Path,
    max_steps: int = 100,
    gradient_accumulation_steps: int = DEFAULT_GRADIENT_ACCUMULATION,
    seq_length: int = DEFAULT_SEQ_LENGTH,
    qlora: bool = False,
    learning_rate: float = DEFAULT_TRAINING_CONFIG["learning_rate"],
    lora_rank: int = DEFAULT_LORA_RANK,
    lora_alpha: int = DEFAULT_LORA_ALPHA,
    lora_dropout: float = DEFAULT_TRAINING_CONFIG["lora_dropout"],
    training_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if execute is not True:
        raise TrainingRefusal("真实训练必须显式传入 execute=True（对应 CLI --execute）")
    if max_steps <= 0:
        raise TrainingRefusal("max_steps 必须为正数")
    if gradient_accumulation_steps <= 0:
        raise TrainingRefusal("gradient_accumulation_steps 必须为正数")
    if output_dir.exists():
        raise TrainingRefusal(f"训练输出目录已存在，拒绝覆盖：{output_dir}")
    # 这是训练入口的第一条有状态边界：先用标准库重读 source/review 和
    # 三个 split，重建 manifest，再允许任何 torch/模型依赖出现。
    try:
        verified = verify_prepared_directory(prepared_dir)
    except TrainingDataRefusal as error:
        raise TrainingRefusal(f"准备集完整来源闸门验证失败：{error}") from error
    manifest = verified["manifest"]
    # 源码副本也属于训练材料：在导入 torch/Transformers 前先用固定官方源
    # 重算其适配结果，避免普通 manifest 字段替代实际材料校验。
    _verify_source_copy_integrity(source_copy)
    pilot_path = bool(manifest.get("pilot_path"))
    if pilot_path and not (
        manifest.get("synthetic_allowed") is True
        and manifest.get("model_reviewed_allowed") is True
        and manifest.get("review_basis") == "independent_model_review"
        and manifest.get("human_acceptance") is False
        and manifest.get("production_acceptance") is False
        ):
            raise TrainingRefusal("pilot manifest 缺少明确的合成/独立模型审核隔离标记")
    _check_model_material(model_dir)
    torch_module = _require_module("torch", "CUDA 训练")
    enforce_execute_preconditions(manifest, torch_module)
    transformers_module = _require_module("transformers", "训练")
    _check_transformers_dependency(transformers_module)
    peft_module = _require_module("peft", "LoRA")
    train_rows = verified["splits"]["train"]
    valid_rows = verified["splits"]["valid"]
    tokenizer = _load_tokenizer(transformers_module, model_dir)
    train_examples = _tokenize_examples(
        train_rows,
        tokenizer,
        max_seq_length=seq_length,
    )
    valid_examples = _tokenize_examples(
        valid_rows,
        tokenizer,
        max_seq_length=seq_length,
    ) if valid_rows else []
    model = _load_model(
        transformers_module,
        torch_module,
        model_dir,
        source_copy,
        qlora=qlora,
    )
    if qlora:
        model = peft_module.prepare_model_for_kbit_training(model)
    lora_config = peft_module.LoraConfig(
        task_type="CAUSAL_LM",
        r=lora_rank,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        target_modules=list(LORA_TARGET_MODULES),
    )
    model = peft_module.get_peft_model(model, lora_config)
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    training_args = transformers_module.TrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=DEFAULT_MICROBATCH,
        per_device_eval_batch_size=DEFAULT_MICROBATCH,
        gradient_accumulation_steps=gradient_accumulation_steps,
        max_steps=max_steps,
        learning_rate=learning_rate,
        bf16=True,
        fp16=False,
        gradient_checkpointing=True,
        optim="adamw_torch",
        logging_steps=1,
        save_steps=max(1, min(100, max_steps)),
        save_total_limit=2,
        report_to=[],
        remove_unused_columns=False,
    )
    trainer = transformers_module.Trainer(
        model=model,
        args=training_args,
        train_dataset=PreparedDataset(train_examples),
        eval_dataset=PreparedDataset(valid_examples) if valid_examples else None,
        data_collator=AssistantOnlyCollator(torch_module),
    )
    _ensure_training_output_dir(output_dir)
    trainer.train()
    trainer.save_model(str(output_dir))
    source_type_counts: dict[str, int] = {}
    for row in (*verified["splits"]["train"], *verified["splits"]["valid"], *verified["splits"]["test"]):
        source_type = str(row.get("source_type", "unknown"))
        source_type_counts[source_type] = source_type_counts.get(source_type, 0) + 1
    if source_type_counts and set(source_type_counts) == {"synthetic_text_only"}:
        evidence_level = "synthetic_teacher_data_only"
    elif "synthetic_text_only" in source_type_counts:
        evidence_level = "mixed_training_sources_including_synthetic"
    elif "human_reviewed" in source_type_counts:
        evidence_level = "human_reviewed_training_source"
    else:
        evidence_level = "nonhuman_or_unclassified_training_source"
    normalized_config = {
        key: value
        for key, value in (training_config or {}).items()
        if key in DEFAULT_TRAINING_CONFIG
    }
    normalized_config.update({
        "max_steps": max_steps,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "seq_length": seq_length,
        "learning_rate": learning_rate,
        "lora_rank": lora_rank,
        "lora_alpha": lora_alpha,
        "lora_dropout": lora_dropout,
        "bf16": True,
        "qlora": qlora,
    })
    normalized_json = json.dumps(normalized_config, sort_keys=True, separators=(",", ":"), allow_nan=False)
    config_sha256 = hashlib.sha256(normalized_json.encode("utf-8")).hexdigest()
    (output_dir / "pangu_lora_training_manifest.json").write_text(
        json.dumps(
            {
                "dataset_fingerprint": manifest["dataset_fingerprint"],
                "source_fingerprint": manifest["source_fingerprint"],
                "source_type_counts": source_type_counts,
                "evidence_level": evidence_level,
                "human_acceptance": manifest.get("human_acceptance"),
                "production_acceptance": manifest.get("production_acceptance"),
                "semantic_improvement_established_by_training": False,
                "semantic_claim_note": "训练来源的证据等级不替代独立人工 holdout 评估。",
                "training_config": normalized_config,
                "training_config_sha256": config_sha256,
                "training_config_source_sha256": (training_config or {}).get("config_source_sha256"),
                "model_dir": str(model_dir),
                "source_copy": str(source_copy),
                "seq_length": seq_length,
                "microbatch": DEFAULT_MICROBATCH,
                "lora_rank": lora_rank,
                "lora_alpha": lora_alpha,
                "gradient_checkpointing": True,
                "use_cache": False,
                "bf16": True,
                "qlora": qlora,
                "eos_token_id": PANGU_EOS_TOKEN_ID,
                "vocab_size": PANGU_VOCAB_SIZE,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return {
        "output_dir": str(output_dir),
        "dataset_fingerprint": manifest["dataset_fingerprint"],
        "train_count": len(train_examples),
        "valid_count": len(valid_examples),
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="盘古 1B LoRA 训练入口（默认 dry-run；训练必须显式 --execute）"
    )
    parser.add_argument("--execute", action="store_true", help="显式执行 CUDA 训练")
    parser.add_argument("--prepared-dir", type=Path, help="已通过闸门的准备集目录")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--source-copy", type=Path, help="已固定指纹的 CUDA 源码副本")
    parser.add_argument("--output-dir", type=Path, help="新训练输出目录")
    parser.add_argument("--config", type=Path, help="训练配置 JSON；仅允许已验证的训练参数")
    parser.add_argument("--check-data", action="store_true", help="只读重建并核验已准备数据，不启动训练")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
    )
    parser.add_argument("--seq-length", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--lora-rank", type=int)
    parser.add_argument("--lora-alpha", type=int)
    parser.add_argument("--lora-dropout", type=float)
    parser.add_argument("--qlora", action="store_true", default=None, help="使用可选 bitsandbytes 4-bit 路线")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    overrides = {
        "max_steps": args.max_steps,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "seq_length": args.seq_length,
        "learning_rate": args.learning_rate,
        "lora_rank": args.lora_rank,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "qlora": args.qlora,
    }
    try:
        config = load_training_config(args.config, overrides=overrides)
    except TrainingRefusal as error:
        print(f"拒绝：{error}", flush=True)
        return 2
    if args.check_data:
        if args.execute or args.prepared_dir is None:
            print("拒绝：--check-data 需要 --prepared-dir 且不能与 --execute 同用")
            return 2
        try:
            verified = verify_prepared_directory(args.prepared_dir)
        except TrainingDataRefusal as error:
            print(f"拒绝：准备集完整来源闸门验证失败：{error}", flush=True)
            return 2
        manifest = verified["manifest"]
        summary = {
            "status": "prepared_data_verified",
            "dataset_fingerprint": manifest["dataset_fingerprint"],
            "source_fingerprint": manifest["source_fingerprint"],
            "evidence_level": "synthetic_teacher_data_only" if manifest.get("synthetic_count") == manifest.get("accepted_count") else "mixed_or_reviewed_source",
            "human_acceptance": manifest.get("human_acceptance"),
            "splits": {name: len(rows) for name, rows in verified["splits"].items()},
            "training_started": False,
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    if not args.execute:
        print(
            json.dumps(
                {
                    "mode": "dry-run",
                    "execute_required": True,
                    "cuda_required": True,
                    "config": {
                        "microbatch": DEFAULT_MICROBATCH,
                        **config,
                        "gradient_checkpointing": True,
                        "use_cache": False,
                        "bf16": True,
                        "qlora": "optional",
                    },
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    if args.prepared_dir is None or args.source_copy is None or args.output_dir is None:
        print("拒绝：--execute 必须提供 --prepared-dir、--source-copy 和 --output-dir")
        return 2
    try:
        result = execute_training(
            execute=True,
            prepared_dir=args.prepared_dir,
            model_dir=args.model_dir,
            source_copy=args.source_copy,
            output_dir=args.output_dir,
            max_steps=config["max_steps"],
            gradient_accumulation_steps=config["gradient_accumulation_steps"],
            seq_length=config["seq_length"],
            qlora=config["qlora"],
            learning_rate=config["learning_rate"],
            lora_rank=config["lora_rank"],
            lora_alpha=config["lora_alpha"],
            lora_dropout=config["lora_dropout"],
            training_config=config,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (OSError, TrainingDataRefusal, TrainingRefusal) as error:
        print(f"拒绝：{error}", flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
