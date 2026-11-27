"""Build paired, evidence-labelled reports from frozen base/adapter outputs.

Automatic text similarity to a synthetic teacher target is a teacher-imitation
measure, not a semantic translation score. Human semantic conclusions belong to
score_blind_review.py and require a completed, independently rated holdout.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import re
import statistics
import unicodedata
from collections import Counter, defaultdict
from typing import Any, Iterable


SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
ARMS = ("base", "adapter")
NEGATION_WORDS = (
    "没有", "不能", "不要", "不是", "不想", "不必", "不", "没", "未", "无", "别",
)
EVIDENCE_NOTES = {
    "synthetic_teacher_reference": (
        "合成教师参考证据：仅衡量对合成教师目标的文本/协议匹配；不能证明人工语义或真实手语翻译提升。"
    ),
    "public_exposed_reference": (
        "公开或已暴露参考证据：结果只适用于该回归集；不能证明新 holdout 泛化或人工语义提升。"
    ),
    "prepared_reference_nonholdout": (
        "准备集参考证据，不构成独立新 holdout；字符与协议指标仅作回归比较，不能证明人工语义提升。"
    ),
    "human_holdout": (
        "人工 holdout 元数据已按字段校验；自动字符指标仍不是语义评分，请使用人工盲评分报告。"
    ),
}


def canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def normalize_text(value: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", value))


def levenshtein(left: str, right: str) -> int:
    if left == right:
        return 0
    if not left:
        return len(right)
    if not right:
        return len(left)
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for i, left_char in enumerate(left, 1):
        current = [i]
        for j, right_char in enumerate(right, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (left_char != right_char)))
        previous = current
    return previous[-1]


def _parse_protocol(raw_output: str, hypothesis_count: int | None) -> tuple[bool, dict[str, Any] | None]:
    try:
        decoder = json.JSONDecoder()
        value, end = decoder.raw_decode(raw_output.strip())
        if raw_output.strip()[end:].strip():
            return False, None
    except (json.JSONDecodeError, TypeError):
        return False, None
    if not isinstance(value, dict) or set(value) != {"a", "h", "u", "t"}:
        return False, None
    if value["a"] not in {"keep", "rewrite", "hold"}:
        return False, None
    selected = value["h"]
    if selected is None:
        if value["a"] != "hold" or value["u"] or value["t"] != "":
            return False, None
    elif isinstance(selected, bool) or not isinstance(selected, int) or selected < 0:
        return False, None
    elif hypothesis_count is not None and selected >= hypothesis_count:
        return False, None
    if not isinstance(value["u"], list) or any(
        isinstance(item, bool) or not isinstance(item, int) or item < 0
        for item in value["u"]
    ):
        return False, None
    if not isinstance(value["t"], str):
        return False, None
    if value["a"] != "hold" and not value["t"].strip():
        return False, None
    return True, value


def _require_sha(value: Any, field: str, case_id: str) -> str:
    if not isinstance(value, str) or not SHA256_RE.fullmatch(value):
        raise ValueError(f"{case_id}: {field} must be a lowercase SHA-256 digest")
    return value


def _validate_rows(rows: list[dict[str, Any]]) -> str:
    if not rows:
        raise ValueError("paired evaluation requires at least one record")
    ids: set[str] = set()
    evidence_levels: set[str] = set()
    prompt_hashes: set[str] = set()
    decode_hashes: set[str] = set()
    for row in rows:
        case_id = row.get("id")
        group_id = row.get("group_id")
        if not isinstance(case_id, str) or not case_id or case_id in ids:
            raise ValueError("paired records require unique non-empty id values")
        if not isinstance(group_id, str) or not group_id:
            raise ValueError(f"{case_id}: group_id must be non-empty")
        ids.add(case_id)
        evidence = row.get("evidence_level")
        if evidence not in EVIDENCE_NOTES:
            raise ValueError(f"{case_id}: unsupported automatic-evaluation evidence_level")
        if evidence == "human_holdout":
            annotators = row.get("reference_annotator_ids")
            adjudicator = row.get("reference_adjudicator_id")
            if (
                row.get("reference_source") != "independent_human_video_review"
                or not isinstance(annotators, list)
                or len(annotators) < 2
                or len(set(annotators)) != len(annotators)
                or not isinstance(adjudicator, str)
                or adjudicator in annotators
                or row.get("reference_adjudicated") is not True
                or row.get("train_dev_overlap_count") != 0
                or row.get("previously_exposed") is not False
            ):
                raise ValueError(f"{case_id}: human_holdout independence fields are incomplete or invalid")
            _require_sha(row.get("holdout_lock_sha256"), "holdout_lock_sha256", case_id)
            _require_sha(row.get("overlap_audit_sha256"), "overlap_audit_sha256", case_id)
        evidence_levels.add(evidence)
        if not isinstance(row.get("reference_zh"), str):
            raise ValueError(f"{case_id}: reference_zh must be text")
        hypothesis_count = row.get("hypothesis_count")
        if hypothesis_count is not None and (
            isinstance(hypothesis_count, bool) or not isinstance(hypothesis_count, int) or hypothesis_count < 0
        ):
            raise ValueError(f"{case_id}: hypothesis_count must be a non-negative integer")
        _require_sha(row.get("input_sha256"), "input_sha256", case_id)
        prompt_hashes.add(_require_sha(row.get("prompt_sha256"), "prompt_sha256", case_id))
        decode_hashes.add(_require_sha(row.get("decode_policy_sha256"), "decode_policy_sha256", case_id))
        if not isinstance(row.get("protected_tokens"), dict):
            raise ValueError(f"{case_id}: protected_tokens must be an object")
        for arm in ARMS:
            record = row.get(arm)
            if not isinstance(record, dict) or not isinstance(record.get("raw_output"), str):
                raise ValueError(f"{case_id}/{arm}: raw_output must be text")
            if type(record.get("protocol_valid")) is not bool:
                raise ValueError(f"{case_id}/{arm}: protocol_valid must be a boolean")
            _require_sha(record.get("weights_binding_sha256"), f"{arm}.weights_binding_sha256", case_id)
            parsed_valid, _ = _parse_protocol(record["raw_output"], hypothesis_count)
            if parsed_valid is not record["protocol_valid"]:
                raise ValueError(f"{case_id}/{arm}: protocol_valid disagrees with strict raw-output parsing")
        if row["base"]["weights_binding_sha256"] == row["adapter"]["weights_binding_sha256"]:
            raise ValueError(f"{case_id}: base and adapter weights_binding_sha256 must differ")
    if len(evidence_levels) != 1:
        raise ValueError("all paired rows must use one evidence_level")
    if len(prompt_hashes) != 1:
        raise ValueError("prompt_sha256 must be frozen across cases and both arms")
    if len(decode_hashes) != 1:
        raise ValueError("decode_policy_sha256 must be frozen across cases and both arms")
    return next(iter(evidence_levels))


def _retention(text: str, tokens: Any, case_id: str, label: str) -> tuple[int, int]:
    if not isinstance(tokens, list) or any(not isinstance(token, str) for token in tokens):
        raise ValueError(f"{case_id}: protected_tokens.{label} must be a list of strings")
    normalized = normalize_text(text)
    return sum(normalize_text(token) in normalized for token in tokens), len(tokens)


def _arm_metrics(rows: list[dict[str, Any]], arm: str) -> tuple[dict[str, Any], list[float]]:
    similarities: list[float] = []
    exact = valid = 0
    errors: list[float] = []
    number_kept = number_total = negation_kept = negation_total = 0
    for row in rows:
        is_valid, parsed = _parse_protocol(row[arm]["raw_output"], row.get("hypothesis_count"))
        valid += int(is_valid)
        text = parsed["t"] if is_valid and parsed is not None else ""
        reference = normalize_text(row["reference_zh"])
        prediction = normalize_text(text)
        denominator = max(len(reference), len(prediction), 1)
        similarity = 1.0 - levenshtein(prediction, reference) / denominator if is_valid else 0.0
        similarities.append(similarity)
        errors.append(levenshtein(prediction, reference) / max(len(reference), 1) if is_valid else 1.0)
        exact += int(is_valid and prediction == reference)
        kept, total = _retention(text, row["protected_tokens"].get("number", []), row["id"], "number")
        number_kept += kept
        number_total += total
        kept, total = _retention(text, row["protected_tokens"].get("negation", []), row["id"], "negation")
        negation_kept += kept
        negation_total += total
    return (
        {
            "n": len(rows),
            "protocol_valid": valid,
            "protocol_valid_rate": valid / len(rows),
            "reference_text_exact": exact,
            "reference_text_exact_rate": exact / len(rows),
            "normalized_character_similarity_mean": statistics.fmean(similarities),
            "character_error_rate_mean": statistics.fmean(errors),
            "number_tokens_kept": number_kept,
            "number_tokens_total": number_total,
            "number_retention_rate": number_kept / number_total if number_total else None,
            "negation_tokens_kept": negation_kept,
            "negation_tokens_total": negation_total,
            "negation_retention_rate": negation_kept / negation_total if negation_total else None,
        },
        similarities,
    )


def _percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] + fraction * (ordered[upper] - ordered[lower])


def _cluster_bootstrap(
    rows: list[dict[str, Any]], deltas: list[float], *, seed: int, samples: int
) -> dict[str, Any]:
    if samples < 1:
        raise ValueError("bootstrap_samples must be positive")
    grouped: dict[str, list[float]] = defaultdict(list)
    for row, delta in zip(rows, deltas):
        grouped[row["group_id"]].append(delta)
    group_ids = sorted(grouped)
    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(samples):
        sampled = [group_ids[rng.randrange(len(group_ids))] for _ in group_ids]
        values = [delta for group_id in sampled for delta in grouped[group_id]]
        boot_means.append(statistics.fmean(values))
    return {
        "mean": statistics.fmean(deltas),
        "ci95_low": _percentile(boot_means, 0.025),
        "ci95_high": _percentile(boot_means, 0.975),
        "n": len(deltas),
        "group_count": len(group_ids),
        "bootstrap_samples": samples,
        "seed": seed,
        "unit": "group_id cluster",
    }


def build_report(rows: list[dict[str, Any]], *, seed: int, bootstrap_samples: int = 5000) -> dict[str, Any]:
    evidence_level = _validate_rows(rows)
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    metrics: dict[str, Any] = {}
    arm_scores: dict[str, list[float]] = {}
    for arm in ARMS:
        metrics[arm], arm_scores[arm] = _arm_metrics(rows, arm)
    deltas = [adapter - base for base, adapter in zip(arm_scores["base"], arm_scores["adapter"])]
    wins = sum(delta > 1e-12 for delta in deltas)
    losses = sum(delta < -1e-12 for delta in deltas)
    group_rows: dict[str, list[float]] = defaultdict(list)
    for row, delta in zip(rows, deltas):
        group_rows[row["group_id"]].append(delta)
    return {
        "schema": "pangu_lora.paired_quantitative_report.v1",
        "evidence": {
            "level": evidence_level,
            "source_types": dict(Counter(str(row.get("source_type", "unknown")) for row in rows)),
            "note": EVIDENCE_NOTES[evidence_level],
            "human_reference_available": evidence_level == "human_holdout",
            "semantic_improvement_claim_allowed": False,
            "automatic_metrics_are_semantic_judgments": False,
        },
        "n": len(rows),
        "seed": seed,
        "arms": metrics,
        "paired": {
            "n": len(rows),
            "similarity_delta": _cluster_bootstrap(rows, deltas, seed=seed, samples=bootstrap_samples),
            "group_count": len(group_rows),
            "win_tie_loss": {"adapter_win": wins, "tie": len(deltas) - wins - losses, "base_win": losses},
            "per_group_mean_similarity_delta": {
                group: statistics.fmean(values) for group, values in sorted(group_rows.items())
            },
        },
        "interpretation": (
            "字面 exact/CER/字符相似度和协议/词项计数均不是语义评分。即使合成参考上的数值提高，"
            "也不能据此证明人工语义提升；该结论需要独立新 holdout 的盲评评分报告。"
        ),
    }


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: JSONL rows must be objects")
            rows.append(value)
    return rows


def render_markdown(report: dict[str, Any]) -> str:
    evidence = report["evidence"]
    base = report["arms"]["base"]
    adapter = report["arms"]["adapter"]
    delta = report["paired"]["similarity_delta"]
    lines = [
        "# LoRA 配对量化对比报告",
        "",
        f"- 证据等级：`{evidence['level']}`",
        f"- 样本数：{report['n']}；组数：{delta['group_count']}；bootstrap 种子：{report['seed']}",
        f"- 证据说明：{evidence['note']}",
        "- 本报告不输出人工语义提升结论。",
        "",
        "| 指标 | Base | Adapter | Adapter−Base |",
        "|---|---:|---:|---:|",
        f"| 协议有效率 | {base['protocol_valid_rate']:.4f} | {adapter['protocol_valid_rate']:.4f} | {adapter['protocol_valid_rate'] - base['protocol_valid_rate']:+.4f} |",
        f"| 参考文本字面 exact | {base['reference_text_exact_rate']:.4f} | {adapter['reference_text_exact_rate']:.4f} | {adapter['reference_text_exact_rate'] - base['reference_text_exact_rate']:+.4f} |",
        f"| 规范化字符相似度 | {base['normalized_character_similarity_mean']:.4f} | {adapter['normalized_character_similarity_mean']:.4f} | {delta['mean']:+.4f} |",
        f"| 字符错误率 CER | {base['character_error_rate_mean']:.4f} | {adapter['character_error_rate_mean']:.4f} | {adapter['character_error_rate_mean'] - base['character_error_rate_mean']:+.4f} |",
        f"| 数字保持率 | {_fmt(base['number_retention_rate'])} | {_fmt(adapter['number_retention_rate'])} | — |",
        f"| 否定保持率 | {_fmt(base['negation_retention_rate'])} | {_fmt(adapter['negation_retention_rate'])} | — |",
        "",
        f"配对字符相似度 delta 的按组 bootstrap 95% CI：`[{delta['ci95_low']:.4f}, {delta['ci95_high']:.4f}]`。",
        "",
        report["interpretation"],
        "",
    ]
    return "\n".join(lines)


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def write_report(output_dir: Path, report: dict[str, Any]) -> None:
    output_dir = Path(output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite quantitative report: {output_dir}")
    output_dir.mkdir(parents=True)
    with (output_dir / "report.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    with (output_dir / "report.md").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(render_markdown(report))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="paired prediction JSONL")
    parser.add_argument("--output", type=Path, required=True, help="new report directory")
    parser.add_argument("--seed", type=int, required=True, help="pre-registered group-bootstrap seed")
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    args = parser.parse_args(argv)
    rows = read_jsonl(args.input)
    report = build_report(rows, seed=args.seed, bootstrap_samples=args.bootstrap_samples)
    report["input_sha256"] = hashlib.sha256(args.input.read_bytes()).hexdigest()
    write_report(args.output, report)
    print(json.dumps({"status": "report_ready", "n": report["n"], "evidence_level": report["evidence"]["level"], "output": str(args.output.resolve())}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
