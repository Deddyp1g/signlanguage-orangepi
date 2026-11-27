"""Run the latest CUDA LoRA adapter on the four TFNet outputs.

This is an evaluation-only script. It never changes the board service and never
falls back to CPU model forward.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
import time


ROOT = Path(r".")
PACKAGE_DIR = ROOT / "training" / "pangu_lora"
MODEL_DIR = Path(r"models/llm/openPangu-Embedded-1B-V1.1")
SOURCE_COPY = PACKAGE_DIR / "cuda_source_copy_20260907"
ADAPTER_DIR = PACKAGE_DIR / "run_cuda_20261014_140614"
OUTPUT_DIR = ROOT / "reports" / "lora_four_materials_20261014"

CASES = [
    {"id": "test-00116", "tfnet_text": "你东西。", "tokens": ["你", "东西"]},
    {"id": "test-00155", "tfnet_text": "借我愿意。", "tokens": ["借", "我", "愿意"]},
    {
        "id": "test-00157",
        "tfnet_text": "我咖啡我愿意做喝。",
        "tokens": ["我", "咖啡", "我", "愿意", "做", "喝"],
    },
    {
        "id": "test-00057_mp4",
        "tfnet_text": "你帮助找可以？",
        "tokens": ["你", "帮助", "找", "可以"],
    },
]

DECODE_POLICY = {
    "do_sample": False,
    "num_beams": 1,
    "max_new_tokens": 128,
    "repetition_penalty": 1.0,
    "eos_token_id": 45892,
    "pad_token_id": 0,
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_json(value: object) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def parse_protocol(raw: str) -> dict[str, object]:
    """Parse the last JSON object without repairing or inventing model text."""
    candidates = re.findall(r"\{.*\}", raw, flags=re.DOTALL)
    for candidate in reversed(candidates):
        try:
            value = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and set(value) == {"a", "h", "u", "t"}:
            valid = (
                value.get("a") in {"keep", "rewrite", "hold"}
                and (isinstance(value.get("h"), int) or value.get("h") is None)
                and isinstance(value.get("u"), list)
                and isinstance(value.get("t"), str)
            )
            return {"protocol_valid": valid, "parsed": value}
    return {"protocol_valid": False, "parsed": None}


def assert_cuda_model(model: object, torch: object, label: str) -> None:
    for parameter in model.parameters():
        if parameter.device.type != "cuda":
            raise RuntimeError(f"{label}: non-CUDA parameter detected: {parameter.device}")


def generate_one(model: object, tokenizer: object, prompt: str, torch: object) -> dict[str, object]:
    encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False, truncation=False)
    input_length = int(encoded["input_ids"].shape[1])
    if input_length > 1024:
        raise RuntimeError(f"prompt too long: {input_length}")
    encoded = {key: value.to("cuda:0") for key, value in encoded.items()}
    torch.cuda.synchronize()
    started = time.perf_counter()
    with torch.inference_mode():
        generated = model.generate(
            **encoded,
            do_sample=False,
            num_beams=1,
            max_new_tokens=DECODE_POLICY["max_new_tokens"],
            repetition_penalty=DECODE_POLICY["repetition_penalty"],
            eos_token_id=DECODE_POLICY["eos_token_id"],
            pad_token_id=DECODE_POLICY["pad_token_id"],
        )
    torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    output_ids = generated[0, input_length:].detach().cpu().tolist()
    raw = tokenizer.decode(output_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    parsed = parse_protocol(raw)
    return {
        "raw_output": raw,
        "protocol_valid": parsed["protocol_valid"],
        "parsed": parsed["parsed"],
        "latency_ms": round(elapsed_ms, 3),
        "input_tokens": input_length,
        "generated_tokens": len(output_ids),
    }


def main() -> int:
    if OUTPUT_DIR.exists():
        raise RuntimeError(f"refusing to overwrite {OUTPUT_DIR}")
    if not ADAPTER_DIR.joinpath("adapter_model.safetensors").is_file():
        raise RuntimeError(f"missing adapter: {ADAPTER_DIR}")

    sys.path.insert(0, str(ROOT / "training"))
    from pangu_lora import prep, train

    import torch
    import transformers
    from peft import PeftModel

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA with BF16 is required; CPU fallback is prohibited")
    torch.cuda.set_device(0)
    train._check_transformers_dependency(transformers)
    train._verify_source_copy_integrity(SOURCE_COPY)
    tokenizer = train._load_tokenizer(transformers, MODEL_DIR)
    base_model = train._load_model(transformers, torch, MODEL_DIR, SOURCE_COPY, qlora=False)
    base_model.to("cuda:0")
    base_model.eval()
    base_model.config.use_cache = True
    assert_cuda_model(base_model, torch, "base")

    adapter_model = PeftModel.from_pretrained(
        base_model, str(ADAPTER_DIR), is_trainable=False, local_files_only=True
    )
    adapter_model.to("cuda:0")
    adapter_model.eval()
    adapter_model.config.use_cache = True
    assert_cuda_model(adapter_model, torch, "adapter")

    records: list[dict[str, object]] = []
    for case in CASES:
        prompt = prep.build_prompt({"tokens": case["tokens"]})
        base_result = generate_one(base_model, tokenizer, prompt, torch)
        adapter_result = generate_one(adapter_model, tokenizer, prompt, torch)
        records.append(
            {
                "material_id": case["id"],
                "tfnet_output": case["tfnet_text"],
                "tfnet_confidence": "not_available_in_saved_four_material_receipt",
                "prompt": prompt,
                "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                "base_cuda": base_result,
                "lora_cuda": adapter_result,
                "final_lora_text": (
                    adapter_result["parsed"].get("t", "")
                    if isinstance(adapter_result["parsed"], dict)
                    else ""
                ),
                "final_lora_action": (
                    adapter_result["parsed"].get("a")
                    if isinstance(adapter_result["parsed"], dict)
                    else None
                ),
            }
        )

    report = {
        "schema": "pangu_lora.four_tfnet_materials.v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "execution_scope": "local_cuda_only",
        "board_execution": False,
        "cpu_model_forward": False,
        "base_model_dir": str(MODEL_DIR),
        "source_copy": str(SOURCE_COPY),
        "adapter_dir": str(ADAPTER_DIR),
        "adapter_sha256": sha256_file(ADAPTER_DIR / "adapter_model.safetensors"),
        "adapter_manifest": json.loads(
            (ADAPTER_DIR / "pangu_lora_training_manifest.json").read_text(encoding="utf-8")
        ),
        "decode_policy": DECODE_POLICY,
        "decode_policy_sha256": sha256_json(DECODE_POLICY),
        "device": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "peft_version": __import__("peft").__version__,
        "all_tfnet_outputs_sent_to_lora": True,
        "records": records,
        "limitations": [
            "四条结果是本机 CUDA LoRA 推理，不是香橙派板端 LoRA 推理。",
            "保存的四例回执没有逐条 TFNET 数值置信度，因此记录为 unavailable；没有用置信度跳过改写。",
            "训练数据 manifest 标记为 synthetic_text_only，不能据此宣称真实人工语义提升。",
        ],
    }
    OUTPUT_DIR.mkdir(parents=True)
    (OUTPUT_DIR / "four_materials_lora_results.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (OUTPUT_DIR / "four_materials_lora_results.jsonl").open("x", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
    lines = [
        "# 四个 TFNET 素材的最新 LoRA 改写结果",
        "",
        f"- 适配器：{ADAPTER_DIR}",
        f"- SHA-256：{report['adapter_sha256']}",
        f"- 执行设备：{report['device']}（本机 CUDA）",
        "- 板端 LoRA：未部署，本报告不冒充板端结果",
        "- 四条 TFNET 输出均已调用 LoRA 改写，未设置 uncertain/低置信度跳过门禁",
        "",
        "| 素材 | TFNET 输出 | LoRA action | LoRA 改写结果 | 协议 | 延迟 |",
        "|---|---|---|---|---|---:|",
    ]
    for record in records:
        result = record["lora_cuda"]
        parsed = result["parsed"] if isinstance(result, dict) else None
        action = parsed.get("a", "") if isinstance(parsed, dict) else "协议无效"
        text = parsed.get("t", "") if isinstance(parsed, dict) else ""
        lines.append(
            f"| {record['material_id']} | {record['tfnet_output']} | {action} | {text} | "
            f"{result['protocol_valid']} | {result['latency_ms']} ms |"
        )
    (OUTPUT_DIR / "four_materials_lora_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"status": "ok", "output_dir": str(OUTPUT_DIR), "records": records}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
