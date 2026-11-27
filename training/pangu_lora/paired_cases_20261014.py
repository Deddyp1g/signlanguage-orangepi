"""Publish all 100 raw base/adapter/merged pairs plus explicitly lexical risk alerts."""
import importlib.util
import json
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("_precision_audit", Path(__file__).with_name("precision_audit_20261014.py"))
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)
NEGATION = {"不", "没有", "没", "不是", "不行", "不可以", "不能", "不要", "别", "不用", "不想", "忘记", "禁止", "无法", "无"}
NUMBER = re.compile(r"(?:第)?(?:[0-9０-９]+(?:[.．][0-9０-９]+)?|[零〇一二两三四五六七八九十百千万亿]+)(?:个|位|岁|元|块|年|月|日|天|次|点|分|分钟|小时|米|公里|本|张|只|件|人|号)?")


def cell(value):
    return str(value).replace("|", "\\|").replace("\r", "").replace("\n", "<br>")


def main():
    out = audit.REPORT / "cuda100_v1"
    summary = json.loads((audit.REPORT / "verified_summary.json").read_text(encoding="utf-8"))
    if summary["generations"] != 400:
        raise ValueError("Expected full completed batch")
    codec = audit.load_module("_pairs_codec", audit.SINGLE / "native_codec.py")
    inputs = audit.read_jsonl(audit.MANIFEST)
    arms = ("base_bf16", "adapter_bf16", "merged_bf16", "merged_fp16")
    generations = {arm: audit.read_jsonl(out / f"{arm}_raw.jsonl") for arm in arms}
    old_labels = json.loads((audit.REPORT / "historical_review_matching.json").read_text(encoding="utf-8"))
    label_map = {(row["id"], row["arm"]): row for row in old_labels}
    pairs, alerts = [], []
    md = ["# 完整100条：原始基座与adapter/合并包配对", "",
          "包含全部100条，原始base输出不做JSON失败置空，也不裁剪。各列先列已有合理性判定，再列本次原始输出（保留EOS标记）。",
          "判定只有在相同gloss、官方参考、呈现文本及协议合法性与旧记录一致时才继承；pending表示新文本待评。旧评审是单模型评审，不是人工标签。本表为已暴露回归，不作调参或独立改进证明。",
          "数字/否定缺失仅作词面风险提示；同义表达、否定作用域及事实角色必须逐条审查，词面检查不能自动成为事实保护分数。", "",
          "| ID / 实际gloss / 官方参考 | base_raw BF16 | adapter BF16 | merged BF16 | merged FP16 |",
          "|---|---|---|---|---|"]
    for i, row in enumerate(inputs):
        negations = [t for t in row["gloss"] if t in NEGATION]
        numbers = [t for t in row["gloss"] if NUMBER.fullmatch(t)]
        pair = {"id": row["id"], "actual_gloss": row["gloss"], "official_reference": row["reference_zh"],
                "input_negation_tokens": negations, "input_number_tokens": numbers, "arms": {}}
        cells = [f"{row['id']}<br>gloss：{' / '.join(row['gloss'])}<br>reference：{row['reference_zh']}"]
        for arm in arms:
            generated = generations[arm][i]
            if generated["id"] != row["id"]:
                raise ValueError("Pair order mismatch")
            parsed = audit.parsed_output(codec, generated["content"], row)
            rendered = parsed["t"] if parsed else generated["content"]
            judgment = label_map[(row["id"], arm)]
            status = judgment.get("verdicts", {}).get("reasonableness", "pending")
            flags = []
            if negations and not any(word in rendered for word in NEGATION):
                flags.append("all_input_negation_markers_absent_needs_scope_review")
            for token in numbers:
                if token not in rendered:
                    flags.append("literal_number_absent_or_rephrased:" + token)
            if judgment.get("verdicts", {}).get("fact_protection") == "fail":
                flags.append("historical_model_fact_protection_fail_on_identical_text")
            if flags:
                alerts.append({"id": row["id"], "arm": arm, "gloss": row["gloss"], "rendered_text": rendered,
                               "raw": generated["raw"], "flags": flags,
                               "note": "Review leads only; no regex-generated semantic accuracy claim"})
            pair["arms"][arm] = {"raw": generated["raw"], "content": generated["content"],
                                 "rendered_text": rendered, "protocol_valid": parsed is not None,
                                 "reasonableness": status, "judgment": judgment, "review_flags": flags,
                                 "raw_file": str(out / f"{arm}_raw.jsonl"), "raw_line": i + 1}
            cells.append(f"合理性={status}<br>{generated['raw']}")
        pairs.append(pair)
        md.append("| " + " | ".join(cell(value) for value in cells) + " |")
    audit.write_json(audit.REPORT / "paired_reasonableness100.json", pairs)
    audit.write_json(audit.REPORT / "fact_negation_number_review_leads.json", alerts)
    with (audit.REPORT / "paired_reasonableness100.md").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write("\n".join(md) + "\n")
    print(audit.canonical({"pairs": len(pairs), "input_rows_with_negation": sum(bool(p["input_negation_tokens"]) for p in pairs),
                           "input_rows_with_number": sum(bool(p["input_number_tokens"]) for p in pairs), "risk_leads": len(alerts)}))


if __name__ == "__main__":
    main()
