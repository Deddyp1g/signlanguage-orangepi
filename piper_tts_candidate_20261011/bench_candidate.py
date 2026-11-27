"""Repeatable isolated Piper candidate benchmark; writes no production state."""
from __future__ import annotations

import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from candidate_config import load_config


TEXTS = ["你好", "我去学校", "请稍等一下", "今天的天气很好", "我们一起完成这个任务"]


def post(port: int, text: str, emotion: str) -> dict:
    payload = json.dumps({"text": text, "emotion": emotion, "response_format": "wav"}).encode()
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/synthesize", data=payload,
        headers={"Content-Type": "application/json"}, method="POST")
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=30) as response:
        body = json.loads(response.read())
    elapsed = (time.perf_counter() - started) * 1000
    receipt = body["receipt"]
    return {"text": text, "emotion": emotion, "http_wall_ms": elapsed,
            "receipt_wall_ms": receipt["timing"]["wall_ms"],
            "rtf": receipt["timing"]["rtf"],
            "duration_seconds": receipt["audio"]["duration_seconds"],
            "audio_sha256": receipt["audio"]["sha256"],
            "model_sha256": receipt["model_sha256"],
            "device": receipt["device"], "backend": receipt["backend"],
            "model_forward_on_cpu": receipt["model_forward_on_cpu"],
            "receipt_schema": receipt["schema"]}


def main() -> None:
    cfg = load_config()
    records = []
    # One request warms the process; the first request remains in the report.
    for index, text in enumerate(TEXTS):
        records.append(post(cfg.port, text, "normal"))
        records[-1]["phase"] = "cold" if index == 0 else "warm"
    report = {
        "schema": "piper_candidate_board_benchmark.v1",
        "config": {"port": cfg.port, "model_dir": str(cfg.model_dir),
                    "threads": cfg.threads, "sid": cfg.sid},
        "records": records,
        "summary": {
            "cold_wall_ms": records[0]["http_wall_ms"],
            "warm_wall_ms": [r["http_wall_ms"] for r in records[1:]],
            "warm_median_ms": statistics.median(r["http_wall_ms"] for r in records[1:]),
            "warm_rtf_median": statistics.median(r["rtf"] for r in records[1:]),
            "all_receipts_cpu": all(r["model_forward_on_cpu"] for r in records),
        },
        "environment": {"machine": os.uname().machine, "cpu_count": os.cpu_count()},
    }
    target = ROOT / "evidence" / "board_piper_benchmark.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
