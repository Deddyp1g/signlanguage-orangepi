"""Summarize frozen human blind scores without folding protocol into semantics."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import statistics
from collections import Counter, defaultdict
from typing import Any


ARMS = ("base_bf16", "adapter_bf16")


def _number(value: Any, field: str, blind_id: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{blind_id}: {field} must be numeric") from error
    if number not in (0.0, 1.0, 2.0):
        raise ValueError(f"{blind_id}: {field} must be one of 0, 1, or 2")
    return number


def _yes_no(value: Any, field: str, blind_id: str) -> str:
    normalized = str(value).strip().lower()
    aliases = {"yes": "yes", "true": "yes", "no": "no", "false": "no", "unknown": "unknown"}
    if normalized not in aliases:
        raise ValueError(f"{blind_id}: {field} must be yes, no, or unknown")
    return aliases[normalized]


def _percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = lower if lower == position else lower + 1
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (position - lower) * (ordered[upper] - ordered[lower])


def _cluster_bootstrap(deltas: list[float], groups: list[str], *, seed: int, samples: int) -> dict[str, Any]:
    if not deltas or len(deltas) != len(groups):
        raise ValueError("semantic score deltas and groups must have equal non-zero length")
    if samples < 1:
        raise ValueError("bootstrap_samples must be positive")
    by_group: dict[str, list[float]] = defaultdict(list)
    for group, delta in zip(groups, deltas):
        by_group[group].append(delta)
    group_ids = sorted(by_group)
    rng = random.Random(seed)
    boot_means = []
    for _ in range(samples):
        sampled = [group_ids[rng.randrange(len(group_ids))] for _ in group_ids]
        boot_values = [delta for group in sampled for delta in by_group[group]]
        boot_means.append(statistics.fmean(boot_values))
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


def _index_unique(rows: list[dict[str, Any]], field: str, label: str) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for row in rows:
        value = row.get(field)
        if not isinstance(value, str) or not value:
            raise ValueError(f"{label}: {field} must be non-empty")
        if value in indexed:
            raise ValueError(f"duplicate {label} {field}: {value}")
        indexed[value] = row
    return indexed


def _validate_key(receipt: dict[str, Any], key_rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    if receipt.get("human_review_required") is not True:
        raise ValueError("a human blind review receipt is required")
    n = receipt.get("n")
    if type(n) is not int or n < 100:
        raise ValueError("human blind review scoring requires at least 100 cases")
    indexed = _index_unique(key_rows, "blind_id", "key")
    if len(indexed) != n:
        raise ValueError("private review key count does not match receipt n")
    for blind_id, row in indexed.items():
        if row.get("left_arm") not in ARMS or row.get("right_arm") not in ARMS:
            raise ValueError(f"{blind_id}: key must contain base_bf16 and adapter_bf16")
        if row["left_arm"] == row["right_arm"]:
            raise ValueError(f"{blind_id}: left/right arms must differ")
        if type(row.get("left_protocol_valid")) is not bool or type(row.get("right_protocol_valid")) is not bool:
            raise ValueError(f"{blind_id}: protocol validity must be boolean")
        if not isinstance(row.get("group_id"), str) or not row["group_id"]:
            raise ValueError(f"{blind_id}: group_id must be non-empty")
    return indexed


def _validate_ratings(
    key: dict[str, dict[str, Any]], ratings: list[dict[str, Any]], adjudications: list[dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    by_blind: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in ratings:
        blind_id = row.get("blind_id")
        if blind_id not in key:
            raise ValueError(f"rating references unknown blind_id: {blind_id}")
        rater_id = row.get("rater_id")
        if not isinstance(rater_id, str) or not rater_id:
            raise ValueError(f"{blind_id}: rater_id must be non-empty")
        _number(row.get("left_semantic_fidelity"), "left_semantic_fidelity", blind_id)
        _number(row.get("right_semantic_fidelity"), "right_semantic_fidelity", blind_id)
        by_blind[blind_id].append(row)
    adjudicated = _index_unique(adjudications, "blind_id", "adjudication")
    result: dict[str, dict[str, Any]] = {}
    for blind_id, key_row in key.items():
        rows = by_blind.get(blind_id, [])
        rater_ids = {row["rater_id"] for row in rows}
        if len(rows) != 2 or len(rater_ids) != 2:
            raise ValueError(f"{blind_id}: exactly two distinct raters are required")
        for row in rows:
            preference = row.get("pair_preference")
            if preference not in {"left", "right", "tie"}:
                raise ValueError(f"{blind_id}: pair_preference must be left, right, or tie")
        adjudication = adjudicated.get(blind_id)
        if adjudication is None:
            raise ValueError(f"{blind_id}: missing adjudication")
        adjudicator_id = adjudication.get("adjudicator_id")
        if not isinstance(adjudicator_id, str) or adjudicator_id in rater_ids:
            raise ValueError(f"{blind_id}: adjudicator must be independent of raters")
        left = _number(adjudication.get("left_semantic_fidelity"), "left_semantic_fidelity", blind_id)
        right = _number(adjudication.get("right_semantic_fidelity"), "right_semantic_fidelity", blind_id)
        if adjudication.get("pair_preference") not in {"left", "right", "tie"}:
            raise ValueError(f"{blind_id}: adjudicated pair_preference must be left, right, or tie")
        result[blind_id] = {
            "base": left if key_row["left_arm"] == "base_bf16" else right,
            "adapter": left if key_row["left_arm"] == "adapter_bf16" else right,
            "left_arm": key_row["left_arm"],
            "pair_preference": adjudication["pair_preference"],
            "left_input_supported": _yes_no(adjudication.get("left_input_supported"), "left_input_supported", blind_id),
            "right_input_supported": _yes_no(adjudication.get("right_input_supported"), "right_input_supported", blind_id),
            "left_hallucination": _yes_no(adjudication.get("left_hallucination"), "left_hallucination", blind_id),
            "right_hallucination": _yes_no(adjudication.get("right_hallucination"), "right_hallucination", blind_id),
            "left_critical_error_types": str(adjudication.get("left_critical_error_types", "")).strip(),
            "right_critical_error_types": str(adjudication.get("right_critical_error_types", "")).strip(),
        }
    if set(adjudicated) != set(key):
        raise ValueError("adjudications must cover every blind_id exactly once")
    return result


def build_score_report(
    receipt: dict[str, Any],
    key_rows: list[dict[str, Any]],
    ratings: list[dict[str, Any]],
    adjudications: list[dict[str, Any]],
    *,
    seed: int,
    bootstrap_samples: int = 5000,
) -> dict[str, Any]:
    key = _validate_key(receipt, key_rows)
    adjudicated = _validate_ratings(key, ratings, adjudications)
    ordered_ids = sorted(key)
    deltas = [adjudicated[blind_id]["adapter"] - adjudicated[blind_id]["base"] for blind_id in ordered_ids]
    groups = [key[blind_id]["group_id"] for blind_id in ordered_ids]
    protocol = {}
    for arm in ARMS:
        valid = sum(
            key_row["left_protocol_valid"] if key_row["left_arm"] == arm else key_row["right_protocol_valid"]
            for key_row in key.values()
        )
        protocol[arm] = {"valid": valid, "n": len(key), "rate": valid / len(key)}
    critical_by_arm = {arm: Counter() for arm in ARMS}
    support_yes = Counter()
    support_known = Counter()
    hallucinations = Counter()
    hallucination_known = Counter()
    preferences = Counter()
    rater_score_differences: list[float] = []
    rater_preference_agreements = 0
    for blind_id in ordered_ids:
        row = adjudicated[blind_id]
        key_row = key[blind_id]
        for side, arm, errors_field, support_field, hallucination_field in (
            ("left", key_row["left_arm"], "left_critical_error_types", "left_input_supported", "left_hallucination"),
            ("right", key_row["right_arm"], "right_critical_error_types", "right_input_supported", "right_hallucination"),
        ):
            for item in (part.strip() for part in row[errors_field].split(";") if part.strip()):
                critical_by_arm[arm][item] += 1
            if row[support_field] != "unknown":
                support_known[arm] += 1
                support_yes[arm] += int(row[support_field] == "yes")
            if row[hallucination_field] != "unknown":
                hallucination_known[arm] += 1
                hallucinations[arm] += int(row[hallucination_field] == "yes")
        preference = row["pair_preference"]
        preference_arm = key_row["left_arm"] if preference == "left" else key_row["right_arm"] if preference == "right" else "tie"
        preferences[preference_arm] += 1
        raw_raters = [rating for rating in ratings if rating["blind_id"] == blind_id]
        rater_score_differences.extend(
            [
                abs(float(raw_raters[0]["left_semantic_fidelity"]) - float(raw_raters[1]["left_semantic_fidelity"])),
                abs(float(raw_raters[0]["right_semantic_fidelity"]) - float(raw_raters[1]["right_semantic_fidelity"])),
            ]
        )
        rater_preference_agreements += int(raw_raters[0]["pair_preference"] == raw_raters[1]["pair_preference"])
    semantic = _cluster_bootstrap(deltas, groups, seed=seed, samples=bootstrap_samples)
    semantic["adapter_score_mean"] = statistics.fmean(adjudicated[blind_id]["adapter"] for blind_id in ordered_ids)
    semantic["base_score_mean"] = statistics.fmean(adjudicated[blind_id]["base"] for blind_id in ordered_ids)
    semantic["adapter_wins"] = sum(delta > 0 for delta in deltas)
    semantic["ties"] = sum(delta == 0 for delta in deltas)
    semantic["base_wins"] = sum(delta < 0 for delta in deltas)
    all_error_types = set(critical_by_arm["base_bf16"]) | set(critical_by_arm["adapter_bf16"])
    critical_not_increased = all(
        critical_by_arm["adapter_bf16"][error_type] <= critical_by_arm["base_bf16"][error_type]
        for error_type in all_error_types
    )
    return {
        "schema": "pangu_lora.human_blind_score_report.v1",
        "evidence_level": "human_blind_holdout",
        "n": len(key),
        "group_count": len(set(groups)),
        "semantic_fidelity": {"adapter_minus_base": semantic},
        "protocol_validity": protocol,
        "input_support": {
            arm: {"supported": support_yes[arm], "known": support_known[arm], "rate": support_yes[arm] / support_known[arm] if support_known[arm] else None}
            for arm in ARMS
        },
        "hallucination": {
            arm: {"yes": hallucinations[arm], "known": hallucination_known[arm], "rate": hallucinations[arm] / hallucination_known[arm] if hallucination_known[arm] else None}
            for arm in ARMS
        },
        "pair_preference": {"adapter_win": preferences["adapter_bf16"], "tie": preferences["tie"], "base_win": preferences["base_bf16"]},
        "critical_error_counts": {arm: dict(sorted(counts.items())) for arm, counts in critical_by_arm.items()},
        "interrater": {
            "semantic_score_mean_absolute_difference": statistics.fmean(rater_score_differences),
            "semantic_score_observations": len(rater_score_differences),
            "pair_preference_agreement_rate": rater_preference_agreements / len(key),
            "pair_preference_cases": len(key),
        },
        "decision": {
            "human_semantic_improvement_supported_on_this_holdout": (
                semantic["ci95_low"] > 0 and critical_not_increased
            ),
            "critical_errors_not_increased": critical_not_increased,
            "rule": "adapter-base semantic fidelity CI lower bound > 0 and each adjudicated critical-error type does not increase",
            "does_not_generalize_to": ["all signers", "board latency", "production deployment"],
        },
        "interpretation": "协议有效率单独报告，不能把协议失败折算为语义 0 分。",
    }


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def read_csv_rows(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_report(output_dir: Path, report: dict[str, Any]) -> None:
    output_dir = Path(output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite blind score report: {output_dir}")
    output_dir.mkdir(parents=True)
    with (output_dir / "report.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    semantic = report["semantic_fidelity"]["adapter_minus_base"]
    lines = [
        "# LoRA 人工盲评评分报告",
        "",
        "- 证据等级：`human_blind_holdout`",
        f"- 样本数：{report['n']}；组数：{report['group_count']}",
        f"- Adapter−Base 语义保真均值：{semantic['mean']:+.4f}",
        f"- 按组 bootstrap 95% CI：`[{semantic['ci95_low']:.4f}, {semantic['ci95_high']:.4f}]`",
        f"- 本冻结集结论：`{report['decision']['human_semantic_improvement_supported_on_this_holdout']}`",
        "",
        "| 臂 | 协议有效 | 样本数 | 协议有效率 |",
        "|---|---:|---:|---:|",
    ]
    for arm in ARMS:
        item = report["protocol_validity"][arm]
        lines.append(f"| {arm} | {item['valid']} | {item['n']} | {item['rate']:.4f} |")
    lines.extend(["", report["interpretation"], ""])
    (output_dir / "report.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--ratings", type=Path, required=True, help="CSV containing two rows per blind_id")
    parser.add_argument("--adjudications", type=Path, required=True, help="CSV containing one adjudicated row per blind_id")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    args = parser.parse_args(argv)
    receipt = json.loads(args.receipt.read_text(encoding="utf-8"))
    key_digest = hashlib.sha256(args.key.read_bytes()).hexdigest()
    expected_key_digest = receipt.get("private_review_key_sha256")
    if expected_key_digest != key_digest:
        raise ValueError("private review key hash does not match receipt")
    report = build_score_report(
        receipt,
        read_jsonl(args.key),
        read_csv_rows(args.ratings),
        read_csv_rows(args.adjudications),
        seed=args.seed,
        bootstrap_samples=args.bootstrap_samples,
    )
    report["input_sha256"] = {
        str(path): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (args.receipt, args.key, args.ratings, args.adjudications)
    }
    write_report(args.output, report)
    print(json.dumps({"status": "blind_score_report_ready", "n": report["n"], "output": str(args.output.resolve())}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
