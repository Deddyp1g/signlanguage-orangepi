"""Sequential board-loopback short/select shadow benchmark; dry-run by default."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from urllib.parse import urlsplit

from shadow_common import (BOARD_PROJECT, MODEL, ProviderAdapter, finite, manifest_rows,
                           pangu_ready, read_json, request_json, stats, write_new_json)

ARMS = ("short_v1", "select_v1")


def plan(rows, warmups, hot):
    for sample in rows:
        if not sample["input"].get("recognized_text", "").strip() or any(not row.get("gloss") for row in sample["input"].get("candidates", [])):
            continue
        for phase, count in (("warmup", warmups), ("hot", hot)):
            for pair in range(count):
                # AB, BA, AB, BA gives matched same-sample pairs and counters order bias.
                for arm in (ARMS if pair % 2 == 0 else tuple(reversed(ARMS))):
                    yield sample, phase, pair, arm


def correlate(before, after, raw, arm, response):
    errors = []
    last = after.get("last_generation") or {}
    old = before.get("last_generation") or {}
    counter0 = before.get("successful_generations")
    counter1 = after.get("successful_generations")
    if type(counter0) is not int or type(counter1) is not int or counter1 != counter0 + 1:
        errors.append("generation counter did not advance exactly once; possible concurrent request")
    if not last.get("timestamp_utc") or last.get("timestamp_utc") == old.get("timestamp_utc"):
        errors.append("last_generation is missing or stale")
    for key in ("timestamp_utc", "protocol", "input_length", "generated_length", "generate_ms", "protocol_success"):
        if key not in last or raw.get(key) != last.get(key):
            errors.append("health/raw report mismatch: " + key)
    if last.get("protocol") != arm:
        errors.append("report protocol differs from requested arm")
    if type(last.get("generated_length")) is not int or last["generated_length"] < 1:
        errors.append("generated_length missing/invalid")
    if not finite(last.get("generate_ms")) or last["generate_ms"] < 0:
        errors.append("generate_ms missing/invalid")
    if not isinstance(raw.get("raw"), str) or not raw["raw"].strip():
        errors.append("raw generation text missing")
    if not isinstance(raw.get("new_token_ids"), list) or len(raw["new_token_ids"]) != last.get("generated_length"):
        errors.append("raw token IDs do not match generated_length")
    if isinstance(response, dict):
        runtime = response.get("x_npu") or {}
        if type(runtime.get("device_id")) is not int or runtime.get("device_id") != 0:
            errors.append("response lacks x_npu.device_id=0")
        if response.get("model") != MODEL:
            errors.append("response model differs from openPangu")
        if response.get("x_protocol") != arm:
            errors.append("response x_protocol differs from requested arm")
    return {"status": "pass" if not errors else "fail", "errors": errors,
            "generated_length": last.get("generated_length"), "generate_ms": last.get("generate_ms"),
            "counter_before": counter0, "counter_after": counter1}


def summarize(records, rows, warmups, hot):
    samples = {}
    for sample in rows:
        sample_id = sample["sample_id"]
        if not sample["input"].get("recognized_text", "").strip() or any(not row.get("gloss") for row in sample["input"].get("candidates", [])):
            samples[sample_id] = {"status": "empty_expected_no_generation", "expected_hold": True, "arms": {},
                                  "reason": "Provider skips empty recognition; select parser requires nonempty candidate gloss. Covered separately by four-material API regression."}
            continue
        arms = {}
        for arm in ARMS:
            selected = [r for r in records if r["sample_id"] == sample_id and r["arm"] == arm]
            warm = [r for r in selected if r["phase"] == "warmup"]
            runs = [r for r in selected if r["phase"] == "hot"]
            correlated = [r for r in runs if r["correlation"]["status"] == "pass"]
            effective = [r for r in correlated if r["semantic"]["effective_semantic"]]
            holds = [r for r in correlated if r["semantic"]["verdict"] == "safe_hold"]
            flags = ("protocol_legal", "contract_valid", "provider_accept_valid", "safe_behavior", "effective_semantic", "wire_hold", "prompt_hold_compliant")
            arms[arm] = {
                "warmup_count": len(warm), "hot_count": len(runs), "hot_correlated_count": len(correlated),
                "warmup_excluded_from_percentiles": True,
                "hot_counts": {flag: sum(bool(r["semantic"].get(flag)) for r in runs) for flag in flags},
                "http_200_count": sum(r["http_status"] == 200 for r in runs),
                "http_ms": stats([r["http_ms"] for r in runs]),
                "generate_ms": stats([r["correlation"]["generate_ms"] for r in correlated]),
                "generated_length": stats([r["correlation"]["generated_length"] for r in correlated]),
                "effective_text_generate_ms": stats([r["correlation"]["generate_ms"] for r in effective]),
                "safe_hold_generate_ms": stats([r["correlation"]["generate_ms"] for r in holds]),
                "all_expected_counts": len(warm) == warmups and len(runs) == hot,
                "safe_protocol_acceptance": len(runs) == hot and all(
                    r["http_status"] == 200 and r["correlation"]["status"] == "pass"
                    and r["semantic"]["safe_behavior"] and r["semantic"].get("prompt_hold_compliant", False)
                    and r["raw_semantic"]["safe_behavior"] and r["raw_semantic"].get("prompt_hold_compliant", False)
                    for r in runs),
            }
        pairs = []
        for pair in range(hot):
            matching = {r["arm"]: r for r in records if r["sample_id"] == sample_id and r["phase"] == "hot" and r["pair"] == pair}
            if set(matching) != set(ARMS):
                continue
            short, select = (matching[arm] for arm in ARMS)
            if all(r["correlation"]["status"] == "pass" and r["semantic"]["safe_behavior"] for r in (short, select)):
                # Compare useful text with useful text, or hold with hold.
                if short["semantic"]["verdict"] == select["semantic"]["verdict"]:
                    pairs.append(select["correlation"]["generate_ms"] - short["correlation"]["generate_ms"])
        samples[sample_id] = {"expected_hold": sample["expected_hold"], "arms": arms,
                              "matched_behavior_pairs": len(pairs), "select_minus_short_generate_ms": stats(pairs)}
    return samples


def run(args, rows, adapter):
    args.output_dir.mkdir(parents=True, exist_ok=False)
    records = []
    report = {"schema": "pangu.shadow.ab.v1", "status": "running", "started_utc": datetime.now(timezone.utc).isoformat(),
              "model": MODEL, "mode": args.mode, "warmups_per_sample_per_arm": args.warmups, "hot_per_sample_per_arm": args.hot,
              "schedule": "sequential same-sample paired AB/BA; no overlapping generations",
              "provider_sources": adapter.provenance, "generation_report_source": str(args.generation_report),
              "manifest_source": str(args.manifest), "samples": {},
              "limitations": ["No independent per-stage NPU execution attestation from health alone.",
                              "Safe hold is not effective rewrite text; performance buckets are separate.",
                              "No fabricated numeric TFNET sample; numeric protection is the production contract."]}
    fatal = None
    try:
        health_code, health = request_json(args.pangu_url + "/health", timeout=10)
        npu_code, npu = request_json(args.api_url + "/api/npu_status", timeout=20)
        models_code, models = request_json(args.pangu_url + "/v1/models", timeout=10)
        ready_code, ready = request_json(args.pangu_url + "/health/ready", timeout=10)
        report["preflight"] = {"pangu_health": health, "pangu_ready": ready, "api_npu_status": npu, "models": models}
        readiness = npu.get("readiness") or {}
        expected_components = ("tfnet", "emotion", "face")
        if not (health_code == ready_code == npu_code == models_code == 200 and pangu_ready(health)["status"] == "pass"
                and npu.get("ready") is True and npu.get("use_npu") is True
                and readiness.get("status") == "ready" and readiness.get("compute") == "npu"
                and readiness.get("source") == "npu-smi+om-assets"
                and all((readiness.get("components") or {}).get(role) == "npu_full" for role in expected_components)
                and all((npu.get("models") or {}).get(role) is True for role in ("sign", "emotion", "face"))
                and MODEL in [row.get("id") for row in models.get("data", [])]):
            raise RuntimeError("NPU-only readiness/model preflight failed; no generation submitted")
        if not args.generation_report.is_file():
            raise RuntimeError("configured raw generation report missing; verify the running server config before generation")
        with (args.output_dir / "requests.jsonl").open("x", encoding="utf-8") as log:
            for sample, phase, pair, arm in plan(rows, args.warmups, args.hot):
                before_code, before = request_json(args.pangu_url + "/health", timeout=10)
                if before_code != 200 or pangu_ready(before)["status"] != "pass":
                    raise RuntimeError("Pangu lost NPU-only readiness; stop")
                payload = adapter.payload(sample["input"], arm)
                started = time.perf_counter()
                code, response = request_json(args.pangu_url + "/v1/chat/completions", payload=payload, timeout=args.timeout)
                http_ms = round((time.perf_counter() - started) * 1000, 3)
                after_code, after = request_json(args.pangu_url + "/health", timeout=10)
                raw = read_json(args.generation_report)
                content = None
                if isinstance(response, dict):
                    choices = response.get("choices") or []
                    if choices:
                        content = (choices[0].get("message") or {}).get("content")
                semantic = adapter.audit(sample["input"], arm, content)
                raw_semantic = adapter.audit(sample["input"], arm, raw.get("raw"))
                correlation = correlate(before, after, raw, arm, response)
                if after_code != 200 or pangu_ready(after)["status"] != "pass":
                    correlation["status"] = "fail"
                    correlation["errors"].append("Pangu readiness failed after request")
                row = {"sample_id": sample["sample_id"], "arm": arm, "phase": phase, "pair": pair,
                       "source_sha256": sample["source_sha256"], "http_status": code, "http_ms": http_ms,
                       "payload": payload, "response": response, "health_before": before, "health_after": after,
                       "raw_report": raw, "correlation": correlation, "semantic": semantic, "raw_semantic": raw_semantic}
                records.append(row)
                log.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                log.flush()
                if correlation["status"] != "pass":
                    raise RuntimeError("uncorrelated generation; stop to avoid attributing another client's work")
                # Protocol/semantic failure stays in the report, but a service failure stops traffic.
                if code != 200:
                    raise RuntimeError(f"Pangu returned HTTP {code}; stopped, no service recovery attempted")
                if phase == "hot" and pair in (0, args.hot - 1):
                    print(json.dumps({"sample": sample["sample_id"], "arm": arm, "hot_completed": pair + 1,
                                      "verdict": semantic["verdict"]}, ensure_ascii=False), flush=True)
        report["health_after"] = request_json(args.pangu_url + "/health", timeout=10)[1]
        report["api_npu_status_after"] = request_json(args.api_url + "/api/npu_status", timeout=20)[1]
    except Exception as exc:
        fatal = f"{type(exc).__name__}: {exc}"
    report["samples"] = summarize(records, rows, args.warmups, args.hot)
    all_ok = all(arm["all_expected_counts"] and arm["safe_protocol_acceptance"] for sample in report["samples"].values() for arm in sample["arms"].values())
    report.update(status="safe_protocol_pass" if all_ok and fatal is None else "failed_or_incomplete",
                  error=fatal, completed_requests=len(records),
                  expected_requests=len(list(plan(rows, args.warmups, args.hot))),
                  finished_utc=datetime.now(timezone.utc).isoformat())
    write_new_json(args.output_dir / "summary.json", report)
    print(json.dumps({"status": report["status"], "completed_requests": len(records), "output": str(args.output_dir / "summary.json"), "error": fatal}, ensure_ascii=False))
    return 0 if report["status"] == "safe_protocol_pass" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--provider-root", type=Path, default=BOARD_PROJECT)
    parser.add_argument("--generation-report", type=Path, required=True, help="Actual running server config.report_path; no guessed default")
    parser.add_argument("--pangu-url", default="http://127.0.0.1:8001")
    parser.add_argument("--api-url", default="http://127.0.0.1:5002")
    parser.add_argument("--samples", nargs="+", choices=("test00057", "00116", "00155", "00157"), default=["test00057"])
    parser.add_argument("--mode", choices=("perf", "smoke"), default="perf", help="perf: 5+30 per arm; smoke: 0+1 per arm")
    parser.add_argument("--timeout", type=float, default=240)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--execute", action="store_true", help="Submit actual NPU requests; omit to inspect the offline plan")
    args = parser.parse_args()
    args.warmups, args.hot = (5, 30) if args.mode == "perf" else (0, 1)
    if len(args.samples) != len(set(args.samples)):
        parser.error("duplicate samples are not allowed")
    for name in ("pangu_url", "api_url"):
        args_url = urlsplit(getattr(args, name))
        if args_url.scheme != "http" or args_url.hostname != "127.0.0.1" or args_url.username or args_url.password or args_url.query or args_url.fragment:
            parser.error("benchmark endpoints must be board loopback HTTP")
        setattr(args, name, getattr(args, name).rstrip("/"))
    rows = [row for row in manifest_rows(read_json(args.manifest)) if row["sample_id"] in args.samples]
    adapter = ProviderAdapter(args.provider_root)
    if not args.execute:
        print(json.dumps({"status": "prepared_not_executed", "network_requests": 0, "model": MODEL,
                          "planned_requests": len(list(plan(rows, args.warmups, args.hot))), "warmups": args.warmups,
                          "hot": args.hot, "samples": [row["sample_id"] for row in rows],
                          "provider_sources": adapter.provenance}, ensure_ascii=False))
        return 0
    return run(args, rows, adapter)


if __name__ == "__main__":
    raise SystemExit(main())
