"""Four real frame sets through public API; dry-run default, no browser or playback."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import struct
import time
from urllib.parse import urljoin, urlsplit
import wave

from shadow_common import (DEPLOYMENT, MODEL, ProviderAdapter, digest, finite, load_acceptance,
                           manifest_rows, pangu_ready, read_json, stats, write_new_json)

MAX_AUDIO_BYTES = 16 * 1024 * 1024


def check_wav(body, *, expected_rate=22050, min_rms=1e-4, max_clip_fraction=.001):
    """Inspect native WAV PCM/IEEE-float without resampling away rate evidence."""
    errors = []
    result = {"status": "fail", "sha256": hashlib.sha256(body).hexdigest(), "bytes": len(body),
              "expected_sample_rate": expected_rate, "clipping_threshold": .999,
              "max_clip_fraction": max_clip_fraction, "min_rms": min_rms}
    try:
        if len(body) < 44 or body[:4] != b"RIFF" or body[8:12] != b"WAVE":
            raise ValueError("not a RIFF WAVE resource")
        if struct.unpack_from("<I", body, 4)[0] + 8 != len(body):
            raise ValueError("RIFF declared size differs from downloaded bytes")
        cursor, fmt, data = 12, None, None
        while cursor + 8 <= len(body):
            kind, length = body[cursor:cursor + 4], struct.unpack_from("<I", body, cursor + 4)[0]
            start, end = cursor + 8, cursor + 8 + length
            if end > len(body):
                raise ValueError("truncated WAV chunk")
            if kind == b"fmt ":
                fmt = body[start:end]
            elif kind == b"data":
                if data is not None:
                    raise ValueError("multiple data chunks unsupported")
                data = body[start:end]
            cursor = end + length % 2
        if fmt is None or len(fmt) < 16 or data is None:
            raise ValueError("WAV fmt/data chunk missing")
        codec, channels, rate, byte_rate, block_align, bits = struct.unpack_from("<HHIIHH", fmt)
        if codec not in (1, 3) or bits not in (8, 16, 24, 32) or (codec == 3 and bits != 32):
            raise ValueError("WAV must be PCM8/16/24/32 or IEEE float32")
        width = bits // 8
        if channels < 1 or block_align != channels * width or byte_rate != rate * block_align or len(data) % block_align:
            raise ValueError("WAV alignment/byte rate inconsistent")
        if codec == 3:
            values = [item[0] for item in struct.iter_unpack("<f", data)]
        elif bits == 8:
            values = [(item - 128) / 128 for item in data]
        elif bits == 24:
            values = [int.from_bytes(data[index:index + 3], "little", signed=True) / 8388608 for index in range(0, len(data), 3)]
        else:
            format_code = "<h" if bits == 16 else "<i"
            divisor = float(2 ** (bits - 1))
            values = [item[0] / divisor for item in struct.iter_unpack(format_code, data)]
        all_finite = all(finite(value) for value in values)
        if not values or not all_finite:
            errors.append("audio empty or contains NaN/Inf")
        peak = max((abs(value) for value in values), default=0) if all_finite else None
        rms = (sum(value * value for value in values) / len(values)) ** .5 if values and all_finite else None
        clipped = sum(abs(value) >= .999 for value in values) if all_finite else None
        clip_fraction = clipped / len(values) if values and clipped is not None else None
        if rate != expected_rate:
            errors.append("unexpected native sample rate")
        if channels != 1:
            errors.append("expected mono Piper audio")
        if rms is None or rms < min_rms:
            errors.append("silent/near-silent audio")
        if peak is None or peak > 1 or clip_fraction > max_clip_fraction:
            errors.append("clipping exceeds threshold")
        result.update(sample_rate=rate, channels=channels, sample_width_bytes=width, codec=codec,
                      sample_count=len(values) // channels, finite=all_finite,
                      duration_seconds=len(values) / channels / rate if rate > 0 else None,
                      rms=rms, peak=peak, clipped_samples=clipped, clip_fraction=clip_fraction)
    except (ValueError, struct.error, ZeroDivisionError) as exc:
        errors.append(str(exc))
    result.update(status="pass" if not errors else "fail", errors=errors,
                  scope="resource decode and signal checks; no listening or speaker playback evidence")
    return result


def check_rewrite(result, adapter):
    base = adapter.base(result)
    action = result.get("rewrite_action")
    expected_hold = bool(base["uncertain_gloss_indices"]) or not base["recognized_text"].strip()
    errors = []
    metadata = result.get("rewrite_metadata") or {}
    if expected_hold or action == "hold":
        safe = (action == "hold" and result.get("rewrite_verified") is False
                and result.get("generated_sentence") == base["recognized_text"]
                and not result.get("audio_url") and not result.get("audio_filename"))
        if not safe:
            errors.append("uncertain/empty evidence must hold original text and suppress TTS")
        # A timeout/error fallback is distinguished from an intentional safe protocol hold.
        intended = result.get("rewrite_status") in {"hold", "uncertain", "hold_no_evidence"}
        if not intended:
            errors.append("hold is rejection/provider failure, not a successful protocol decision")
        return {"status": "pass" if not errors else "fail", "expected_hold": expected_hold,
                "effective_semantic": False, "safe_hold": safe and intended, "errors": errors,
                "outcome": "safe_hold_no_audio" if not errors else "invalid_or_failed_hold"}
    if action not in {"keep", "rewrite"} or result.get("rewrite_verified") is not True or result.get("rewrite_status") != "succeeded":
        errors.append("rewrite is not verified keep/rewrite")
    if metadata.get("provider") != "local" or metadata.get("model") != MODEL:
        errors.append("rewrite provenance lacks local openPangu")
    runtime = metadata.get("runtime") or {}
    if type(runtime.get("device_id")) is not int or runtime.get("device_id") != 0:
        errors.append("rewrite runtime lacks device0 receipt")
    decisions = []
    try:
        decisions.append(adapter.contract.validate_rewrite_response(
            {"a": action, "h": result.get("rewrite_candidate_id"), "u": [], "t": result.get("generated_sentence")},
            base["candidates"], base["recognized_text"]))
        # Protect facts from the highest-scoring TFNET candidate when selecting another.
        decisions.append(adapter.contract.validate_rewrite_response(
            {"a": "rewrite", "h": base["candidates"][0]["id"], "u": [], "t": result.get("generated_sentence")},
            base["candidates"], base["recognized_text"]))
    except Exception as exc:
        errors.append(f"contract: {type(exc).__name__}: {exc}")
    return {"status": "pass" if not errors else "fail", "expected_hold": expected_hold,
            "effective_semantic": not errors, "safe_hold": False, "errors": errors,
            "changed": result.get("generated_sentence") != base["recognized_text"], "decisions": decisions,
            "outcome": "effective_text" if not errors else "unsafe_or_failed_rewrite",
            "proof_scope": "protected-token and registered-rule consistency, not manual recognition accuracy"}


def piper_receipt(result, audio, health):
    metadata = result.get("audio_metadata") or {}
    receipt = metadata.get("runtime_receipt") or {}
    errors = []
    expected = {"device": "CPU", "model_forward_on_cpu": True, "backend": "sherpa-onnx-vits-dsp"}
    for key, value in expected.items():
        if receipt.get(key) != value:
            errors.append("Piper receipt " + key + " missing/invalid")
    model = receipt.get("model") or {}
    if "piper" not in str(model.get("identity", "")).lower():
        errors.append("receipt model identity is not Piper")
    if not isinstance(health.get("model_sha256"), str) or health.get("model_sha256") != receipt.get("model_sha256"):
        errors.append("API audio receipt not bound to the inspected Piper service model")
    if receipt.get("text") != result.get("generated_sentence"):
        errors.append("Piper receipt text differs from verified rewrite")
    claim = receipt.get("audio") or {}
    for key in ("sha256", "sample_rate", "channels", "sample_count"):
        if claim.get(key) != audio.get(key):
            errors.append("receipt/download mismatch: " + key)
    if metadata.get("receipt_valid") is not True:
        errors.append("provider did not validate TTS receipt")
    return {"status": "pass" if not errors else "fail", "errors": errors,
            "scope": "Piper CPU explicitly authorized; provider receipt consistency, not perceptual quality", "receipt": receipt}


def get_json(client, url):
    response = client.get(url)
    response.raise_for_status()
    return response.json()


def one_material(args, sample, repeat, adapter, acceptance, client):
    sample_id = sample["sample_id"]
    report = {"sample_id": sample_id, "repeat": repeat, "status": "running", "checks": {},
              "source_report": sample["source_report"], "source_sha256": sample["source_sha256"],
              "playback": {"status": "unverified", "reason": "HTTP runner does not play audio or operate a browser; browser evidence is separate"}}
    checks = report["checks"]
    before = get_json(client, args.base_url + "/api/npu_status")
    pangu_before = get_json(client, args.pangu_url + "/health")
    piper_health = get_json(client, args.piper_url + "/health")
    models = get_json(client, args.pangu_url + "/v1/models")
    report["observations"] = {"npu_before": before, "pangu_health_before": pangu_before,
                              "piper_health": piper_health, "pangu_models": models}
    checks["npu_before"] = acceptance._assess_one_npu_snapshot(before)
    checks["pangu_before"] = pangu_ready(pangu_before)
    provider = before.get("provider") or {}
    errors = []
    if provider.get("rewrite") != "local" or provider.get("tts") != "local":
        errors.append("API requires local rewrite and local TTS providers")
    if MODEL not in [row.get("id") for row in models.get("data", [])]:
        errors.append("openPangu model missing")
    if piper_health.get("ready") is not True or piper_health.get("device") != "CPU" or piper_health.get("model_forward_on_cpu") is not True:
        errors.append("authorized Piper CPU service not ready")
    checks["providers"] = {"status": "pass" if not errors else "fail", "errors": errors}
    if any(check["status"] != "pass" for check in checks.values()):
        report.update(status="preflight_failed", submitted=False)
        return report
    frame_dir = Path(sample["frame_dir"])
    frames = [frame_dir / row["name"] for row in sample["frames"]]
    for frame, expected in zip(frames, sample["frames"]):
        if digest(frame) != expected["sha256"]:
            raise ValueError(f"real frame changed since fixture extraction: {frame}")
    started = time.perf_counter()
    # Same public CLI flow as acceptance/board_full_chain_api_acceptance_20261011.py.
    upload = client.post(args.base_url + "/save_frames_batch", files=[("frames", (frame.name, frame.read_bytes(), "image/jpeg")) for frame in frames])
    upload.raise_for_status()
    session_id = upload.json()["session_id"]
    submitted = client.post(args.base_url + "/api/v1/jobs", data={
        "session_id": session_id, "generation": str(10 + repeat), "window_id": "0",
        "frame_start": "0", "frame_end": "51", "end_of_sentence": "true",
    })
    submitted.raise_for_status()
    job_id = submitted.json()["job_id"]
    report.update(job_id=job_id, session_id=session_id, submitted=True)
    events = []
    final = None
    while time.perf_counter() - started < args.timeout:
        job = get_json(client, args.base_url + "/api/v1/jobs/" + job_id)
        events.append({"at_ms": round((time.perf_counter() - started) * 1000, 3), "status": job.get("status"),
                       "stage": job.get("stage"), "timeline": job.get("timeline")})
        if job.get("status") in {"succeeded", "failed", "cancelled"}:
            final = job
            break
        time.sleep(.2)
    if final is None:
        report.update(status="job_timeout", events=events, active_job_may_remain=True)
        return report
    report.update(job=final, events=events, http_material_elapsed_ms=round((time.perf_counter() - started) * 1000, 3))
    result = final.get("result") or {}
    after = get_json(client, args.base_url + "/api/npu_status")
    pangu_after = get_json(client, args.pangu_url + "/health")
    report["observations"].update(npu_after=after, pangu_health_after=pangu_after)
    checks.update(task=acceptance.assess_completed_job(final, job_id),
                  npu=acceptance.assess_npu([before, after]), pangu_after=pangu_ready(pangu_after),
                  emotion=acceptance.assess_emotion(result, job=final, expected_job_id=job_id, npu_snapshots=[before, after]),
                  rewrite=check_rewrite(result, adapter))
    # The existing generic all-NPU TTS assessor would reject the intentionally CPU Piper.
    # Check TFNET/emotion declarations separately, then the explicitly allowed TTS receipt.
    tfnet_only = {key: value for key, value in result.items() if key != "audio_metadata"}
    timeline = acceptance.timeline_probe
    report["execution_evidence"] = {
        "tfnet_emotion_cpu_fallback": timeline.assess_no_cpu_fallback(tfnet_only, npu_snapshots=[before, after]),
        "tfnet_emotion_independent_execution": timeline.assess_npu_execution_evidence(tfnet_only, [before, after]),
        "pangu_device0_declaration": pangu_ready(pangu_after),
    }
    if report["execution_evidence"]["tfnet_emotion_cpu_fallback"]["status"] == "fail":
        checks["forbidden_cpu_fallback"] = {"status": "fail"}
    audio_url = result.get("audio_url")
    if checks["rewrite"].get("safe_hold"):
        checks["audio_policy"] = {"status": "pass", "reason": "legitimate hold suppresses TTS; no WAV required"}
        report["wav"] = None
    elif not isinstance(audio_url, str) or not audio_url:
        checks["audio"] = {"status": "fail", "reason": "effective text must expose downloadable WAV"}
    else:
        resolved = urljoin(args.base_url + "/", audio_url)
        if urlsplit(resolved)[:2] != urlsplit(args.base_url)[:2]:
            raise ValueError("audio URL leaves the inspected public API")
        with client.stream("GET", resolved) as response:
            response.raise_for_status()
            content_type = response.headers.get("content-type", "")
            chunks, total = [], 0
            for chunk in response.iter_bytes():
                total += len(chunk)
                if total > MAX_AUDIO_BYTES:
                    raise ValueError("audio exceeds 16 MiB")
                chunks.append(chunk)
        body = b"".join(chunks)
        destination = args.output_dir / f"{sample_id}_repeat{repeat}.wav"
        with destination.open("xb") as handle:
            handle.write(body)
        audio = check_wav(body, expected_rate=args.expected_sample_rate)
        if content_type.split(";")[0].strip().lower() not in {"audio/wav", "audio/x-wav", "audio/wave", "application/octet-stream"}:
            audio["status"] = "fail"
            audio["errors"].append("unexpected audio resource content type")
        if result.get("audio_error"):
            audio["status"] = "fail"
            audio["errors"].append("API reports audio_error")
        checks["audio"] = audio
        checks["piper_receipt"] = piper_receipt(result, audio, piper_health)
        report.update(wav=str(destination), downloaded_audio_sha256=audio["sha256"], content_type=content_type)
    passed = all(value.get("status") == "pass" for value in checks.values())
    report.update(status="core_policy_pass" if passed else "failed", outcome=checks["rewrite"]["outcome"],
                  full_execution_and_playback_verified=False,
                  recognized_text=result.get("recognized_text"), generated_sentence=result.get("generated_sentence"),
                  timeline=final.get("timeline"))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--deployment-root", type=Path, default=DEPLOYMENT)
    parser.add_argument("--provider-root", type=Path, default=Path(__file__).resolve().parents[1] / "board_current")
    parser.add_argument("--base-url", default="http://127.0.0.1:15020")
    parser.add_argument("--pangu-url", default="http://127.0.0.1:18001")
    parser.add_argument("--piper-url", default="http://127.0.0.1:18013")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=240)
    parser.add_argument("--expected-sample-rate", type=int, default=22050)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--execute", action="store_true", help="Upload real frames and submit jobs; omitted by default")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("repeat must be positive")
    for key in ("base_url", "pangu_url", "piper_url"):
        value = urlsplit(getattr(args, key))
        if value.scheme != "http" or value.hostname != "127.0.0.1" or value.username or value.password or value.query or value.fragment:
            parser.error("use existing loopback SSH tunnels")
        setattr(args, key, getattr(args, key).rstrip("/"))
    if args.output_dir.resolve().drive.upper() != "F:":
        parser.error("reports and downloaded WAVs must be saved to F:")
    rows = manifest_rows(read_json(args.manifest))
    adapter = ProviderAdapter(args.provider_root, require_select=False)
    acceptance = load_acceptance(args.deployment_root)
    if not args.execute:
        print(json.dumps({"status": "prepared_not_executed", "network_requests": 0,
                          "jobs_planned": len(rows) * args.repeat, "output_dir": str(args.output_dir),
                          "provider_sources": adapter.provenance,
                          "samples": [row["sample_id"] for row in rows], "playback": "separate_browser_task"}, ensure_ascii=False))
        return 0
    import httpx
    args.output_dir.mkdir(parents=True, exist_ok=False)
    summary = {"schema": "pangu.full_api_auxiliary.v1", "status": "running", "reports": [],
               "started_utc": datetime.now(timezone.utc).isoformat(), "provider_sources": adapter.provenance,
               "profile": "TFNET/emotion/Pangu NPU; Piper CPU explicitly authorized",
               "full_execution_and_playback_verified": False,
               "limitations": ["readiness is not independent per-job execution proof", "safe hold yields no audio",
                               "HTTP WAV decoding does not prove actual speaker playback or perceptual quality"]}
    with httpx.Client(timeout=httpx.Timeout(30, connect=5), trust_env=False, follow_redirects=False) as client:
        for sample in rows:
            for repeat in range(1, args.repeat + 1):
                try:
                    report = one_material(args, sample, repeat, adapter, acceptance, client)
                except Exception as exc:
                    report = {"sample_id": sample["sample_id"], "repeat": repeat, "status": "error",
                              "error": f"{type(exc).__name__}: {exc}", "active_job_may_remain": True}
                path = args.output_dir / f"{sample['sample_id']}_repeat{repeat}.json"
                write_new_json(path, report)
                summary["reports"].append({"sample_id": sample["sample_id"], "repeat": repeat, "status": report["status"],
                                           "outcome": report.get("outcome"), "path": str(path), "wav": report.get("wav"),
                                           "http_material_elapsed_ms": report.get("http_material_elapsed_ms"), "timeline": report.get("timeline")})
                print(json.dumps(summary["reports"][-1], ensure_ascii=False), flush=True)
                # Do not submit another job if the previous job could still be running.
                if report.get("active_job_may_remain") or report["status"] == "preflight_failed":
                    break
            if report.get("active_job_may_remain") or report["status"] == "preflight_failed":
                break
    summary["timings_by_same_sample"] = {}
    for sample in rows:
        runs = [row for row in summary["reports"] if row["sample_id"] == sample["sample_id"] and row["status"] == "core_policy_pass"]
        summary["timings_by_same_sample"][sample["sample_id"]] = {
            "scope": "repeat public API observations; cache state may differ; not the 30-hot Pangu benchmark",
            "http_material_elapsed_ms": stats([row["http_material_elapsed_ms"] for row in runs]),
            "server_timeline": {key: stats([(row.get("timeline") or {}).get(key) for row in runs]) for key in ("recognition_ready_ms", "rewrite_ready_ms", "audio_ready_ms", "complete_ms")}}
    passed = len(summary["reports"]) == len(rows) * args.repeat and all(row["status"] == "core_policy_pass" for row in summary["reports"])
    summary.update(status="core_policy_pass" if passed else "failed_or_incomplete", finished_utc=datetime.now(timezone.utc).isoformat())
    write_new_json(args.output_dir / "summary.json", summary)
    print(json.dumps({"status": summary["status"], "reports": len(summary["reports"]), "output": str(args.output_dir / "summary.json"),
                      "full_execution_and_playback_verified": False}, ensure_ascii=False))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
