"""Verify complete generation ledger; report drift and exact-match historical review coverage."""
from collections import Counter, defaultdict
import importlib.util
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("_precision_audit", Path(__file__).with_name("precision_audit_20261014.py"))
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def main():
    out = audit.REPORT / "cuda100_v1"
    run = json.loads((out / "run_complete.json").read_text(encoding="utf-8"))
    if run["status"] != "complete" or not run["source_hashes_rechecked"]:
        raise ValueError("Full completed run required")
    inputs = audit.read_jsonl(audit.MANIFEST)
    codec = audit.load_module("_summary_native_codec", audit.SINGLE / "native_codec.py")
    review_path = audit.PREVIOUS / "evaluation/reviews/real100_raw_singlehs0_v1_checkpoint150_20261013_blind_agent/final_review.jsonl"
    old_judgments = audit.read_jsonl(review_path)
    dimensions = ("reasonableness", "reference_translation_accuracy", "hallucination", "fact_protection")
    by_content = defaultdict(list)
    for judgment in old_judgments:
        key = audit.canonical([judgment["gloss"], judgment["reference_zh"], judgment["output"], judgment["protocol_valid"]])
        by_content[key].append(judgment)
    inherited = {}
    exports = []
    current_records = {}
    metrics = {}
    for arm, receipt in run["arms"].items():
        path = Path(receipt["raw_path"])
        if audit.digest(path) != receipt["sha256"]:
            raise ValueError(f"Raw file hash changed: {arm}")
        rows = audit.read_jsonl(path)
        if len(rows) != 100 or [r["id"] for r in rows] != [r["id"] for r in inputs]:
            raise ValueError("Full ordered 100 rows required per arm")
        current_records[arm] = rows
        metrics[arm] = audit.arm_metrics(rows, inputs, codec)
        if metrics[arm] != receipt["metrics"]:
            raise ValueError("Independent metric recomputation mismatch")
        matching = []
        pending = []
        counts = {dimension: Counter() for dimension in dimensions}
        for row, generation in zip(inputs, rows):
            ids = generation["new_token_ids"]
            if (len(ids) != generation["generated_length"] or generation["eos_observed"] != bool(ids and ids[-1] == 45892)
                    or generation["device"] != "cuda:0" or generation["cpu_model_forward"] is not False
                    or generation["prompt_sha256"] != audit.sha_text(row["prompt"])):
                raise ValueError("Token/device/input integrity mismatch")
            parsed = audit.parsed_output(codec, generation["content"], row)
            text = parsed["t"] if parsed else generation["content"]
            key = audit.canonical([row["gloss"], row["reference_zh"], text, parsed is not None])
            candidates = by_content.get(key, [])
            verdicts = {audit.canonical({dimension: c[dimension] for dimension in dimensions}) for c in candidates}
            if len(verdicts) == 1:
                chosen = candidates[0]
                matching.append(row["id"])
                for dimension in dimensions:
                    counts[dimension][chosen[dimension]] += 1
                exports.append({"id": row["id"], "arm": arm, "text": text,
                                "judgment_origin": "historical model review inherited only on identical gloss/reference/rendered text/protocol-validity",
                                "historical_blind_id": chosen["blind_id"],
                                "verdicts": {dimension: chosen[dimension] for dimension in dimensions}})
            else:
                pending.append(row["id"])
                exports.append({"id": row["id"], "arm": arm, "text": text, "judgment_origin": "PENDING; never infer labels for changed text"})
        inherited[arm] = {
            "matched_historical_review": len(matching), "pending_new_or_conflicting": len(pending),
            "pending_ids": pending, "known_verdict_counts": {key: dict(value) for key, value in counts.items()},
            "reasonableness_pass_count_bounds_over_all100": [counts["reasonableness"]["pass"], counts["reasonableness"]["pass"] + len(pending)],
            "note": "Bounds only, NOT a new score. Historical model-only judgments, no human or new blind review. Changed outputs remain unrated.",
        }
    historical_base = audit.read_jsonl(audit.PREVIOUS / "evaluation/runs/real100_raw_singlehs0_v1_checkpoint150_20261013_direct/before_raw.jsonl")
    compare_old_base = audit.pair_comparison(historical_base, current_records["base_bf16"])
    comparisons = {**run["comparisons"], "historical_base_vs_current_base": compare_old_base}
    result = {"status": "verified", "generations": 400, "complete_arms": 4, "n_each_arm": 100,
              "run_complete_sha256": audit.digest(out / "run_complete.json"), "metrics": metrics,
              "comparisons": comparisons, "historical_review_sha256": audit.digest(review_path),
              "semantic_review_inheritance": inherited,
              "strict_official_100_outputs_requirement": "UNMET; project predictions on official videos are not author-published outputs",
              "independent_test": False, "training_run_this_turn": False, "board_run_this_turn": False,
              "production_ready": False}
    audit.write_json(audit.REPORT / "verified_summary.json", result)
    audit.write_json(audit.REPORT / "historical_review_matching.json", exports)
    table = ["| 运行组 | n | 严格协议有效 | EOS | 128截断 | 非hold非空 | 生成长度中位数 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for arm, m in metrics.items():
        table.append(f"| {arm} | {m['n']} | {m['strict_protocol_valid']} | {m['eos']} | {m['token_budget_saturated']} | {m['nonempty_nonhold']} | {m['generated_length_median']} |")
    pairs = ["| 配对 | token完全一致 | 解码内容完全一致 |", "|---|---:|---:|"]
    for key, value in comparisons.items():
        pairs.append(f"| {key} | {value['token_ids_exact']}/100 | {value['content_exact']}/100 |")
    semantics = ["| 运行组 | 可按相同输入/文本继承旧评审 | 新文本待评 | 合理性已知通过数 |", "|---|---:|---:|---:|"]
    for arm, value in inherited.items():
        semantics.append(f"| {arm} | {value['matched_historical_review']} | {value['pending_new_or_conflicting']} | {value['known_verdict_counts']['reasonableness'].get('pass', 0)} |")
    report = "\n".join([
        "# LoRA 四组真实100条 CUDA复评结果", "",
        "本轮完整完成400次生成，每组100条；不是训练计划或启动截图。原始token、完整JSON/文本、PID事件、环境、输入和权重SHA256全部保留。",
        "", "## 工程结果", "", *table, "", "以上是协议/EOS等工程指标，不是语义准确率；基座协议无效也不代表它完全没有语义内容。",
        "", "## 合并与精度转换一致性", "", *pairs, "",
        "BF16 adapter→BF16 merged包含合并舍入和计算顺序变化；BF16 merged→FP16包还包含权重转换、计算dtype、合并算法与配置差异，不能将漂移归因于一个变量。",
        "", "## 已有语义评审可复用的范围", "", *semantics, "",
        "旧评审是单模型评审，非人工金标。本轮仅对gloss、官方参考、呈现文本和协议合法性全部相同的行继承已有判断；改变文本的行全部pending。已知通过数不能作为未评100条的完整通过率，也不构成新的独立盲评。",
        "", "## 数据边界", "",
        "3,349合成训练/552合成开发；完整输入无重复或冲突，TFNET词表外token=0。train/dev语义模板族及来源组无交叉，train/dev/真实100条的词组合组交叉均为0。教师API调用与人工标签均为0。",
        "真实100条来自项目对官方CE-CSL视频运行TFNET；作者发布中文100条输出的严格要求仍未满足。该100条已暴露，只作回归审计；没有用本轮输出改数据、提示或checkpoint。",
        "", "## 候选与下一步", "",
        f"固定adapter：`{audit.ADAPTER.as_posix()}`；SHA256 `{audit.PINS[audit.ADAPTER / 'adapter_model.safetensors']}`。",
        f"BF16合并包：`{audit.MERGED_BF16.as_posix()}`；SHA256 `{audit.PINS[audit.MERGED_BF16 / 'model.safetensors']}`。",
        f"FP16合并包：`{audit.MERGED_FP16.as_posix()}`；SHA256 `{audit.PINS[audit.MERGED_FP16 / 'model.safetensors']}`。",
        "保留adapter及两种候选供后续复核。合并输出漂移需逐条审阅；语义门、当前板端模型来源匹配及NPU验收仍须分别核验。本轮没有板端访问、模型加载、生产服务修改或CPU模型前向。",
        "", "## 复现与证据", "",
        "执行命令和完整来源说明见同目录 `AUDIT_SCOPE.md`。实际worker PID见 `cuda100_v1/events.jsonl`；启动器信息见 `cuda100_v1.launch.json`。完整完成依据是 `cuda100_v1/run_complete.json`，本摘要独立重算了四组行数、token长度、EOS、协议、SHA、输入绑定。",
        "`verified_summary.json`含机器可读结果；`cuda100_v1/drift_and_protocol_failures.json`完整保留漂移/协议失败样例；`source_checkpoint_audit.json`含来源和checkpoint选择审计。", "",
    ])
    path = audit.REPORT / "RESULTS.md"
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(report)
    print(audit.canonical({"status": "verified", "generations": 400, "comparisons": comparisons, "metrics": metrics,
                           "semantic_inheritance": inherited}))


if __name__ == "__main__":
    main()
