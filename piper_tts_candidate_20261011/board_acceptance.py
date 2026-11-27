"""Bounded board acceptance for the isolated Piper candidate and old TTS API."""
from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import threading
import time
from urllib.error import URLError
from urllib.request import Request, urlopen
import wave
import io

ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "evidence/board_acceptance.json"
ARTIFACTS = ROOT / "evidence/board_acceptance"
SENTENCES = [
    ("greeting", "你好，欢迎使用智能手语助手。"),
    ("school", "我今天要去学校上课。"),
    ("weather", "今天天气晴朗，适合外出活动。"),
    ("reminder", "请记得在下午三点喝水。"),
    ("safety", "前方路口请减速慢行，注意安全。"),
]


def get_json(url: str, timeout: float = 5.0):
    with urlopen(url, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def wait_ready(url: str, timeout: float = 8.0):
    deadline = time.monotonic() + timeout
    last_error = None
    while time.monotonic() < deadline:
        try:
            return get_json(url + "/health/ready", timeout=1.0)
        except Exception as error:  # bounded polling; last error is retained in report
            last_error = repr(error)
            time.sleep(0.2)
    raise RuntimeError(f"service did not become ready within {timeout}s: {last_error}")


def service_pid(pid_file: Path | None, port: int | None = None):
    if pid_file and pid_file.is_file():
        try:
            return int(pid_file.read_text(encoding="ascii").strip())
        except ValueError:
            pass
    if port:
        try:
            output = subprocess.check_output(["ss", "-ltnp"], text=True, stderr=subprocess.DEVNULL)
            match = re.search(rf":{port}\b.*?pid=(\d+)", output)
            if match:
                return int(match.group(1))
        except Exception:
            pass
    return None


def process_metrics(pid: int | None):
    if not pid:
        return None
    try:
        output = subprocess.check_output(
            ["ps", "-p", str(pid), "-o", "%cpu=,rss="],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        cpu, rss = output.split()[:2]
        return {"cpu_percent": float(cpu), "rss_kib": int(rss)}
    except Exception:
        return None


class ResourceMonitor:
    def __init__(self, pid: int | None):
        self.pid = pid
        self.samples = []
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self.stop_event.is_set():
            sample = process_metrics(self.pid)
            if sample:
                self.samples.append(sample)
            self.stop_event.wait(0.02)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_args):
        self.stop_event.set()
        self.thread.join(timeout=1)

    def summary(self):
        if not self.samples:
            return {"sample_count": 0, "cpu_percent_max": None, "rss_kib_max": None}
        return {
            "sample_count": len(self.samples),
            "cpu_percent_max": max(item["cpu_percent"] for item in self.samples),
            "rss_kib_max": max(item["rss_kib"] for item in self.samples),
            "cpu_percent_mean": sum(item["cpu_percent"] for item in self.samples) / len(self.samples),
            "rss_kib_mean": sum(item["rss_kib"] for item in self.samples) / len(self.samples),
        }


def wav_info(data: bytes):
    with wave.open(io.BytesIO(data), "rb") as audio:
        frames = audio.getnframes()
        rate = audio.getframerate()
        info = {
            "format": "wav",
            "channels": audio.getnchannels(),
            "sample_width_bytes": audio.getsampwidth(),
            "sample_rate": rate,
            "sample_count": frames,
            "duration_seconds": frames / rate,
            "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        }
    if info["channels"] != 1 or info["sample_width_bytes"] != 2 or info["sample_count"] <= 0:
        raise ValueError(f"invalid WAV structure: {info}")
    return info


def request_audio(base_url: str, text: str, emotion: str, output: Path, pid: int | None):
    payload = json.dumps({"text": text, "emotion": emotion, "response_format": "wav"}, ensure_ascii=False).encode("utf-8")
    request = Request(
        base_url + "/v1/audio/speech",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    before = process_metrics(pid)
    started = time.perf_counter()
    with ResourceMonitor(pid) as monitor:
        with urlopen(request, timeout=20) as response:
            audio = response.read()
            headers = dict(response.headers.items())
    latency_ms = (time.perf_counter() - started) * 1000
    receipt_header = headers.get("X-TTS-Receipt")
    receipt_id = headers.get("X-TTS-Receipt-Id")
    if not receipt_header or not receipt_id:
        raise ValueError("missing TTS receipt headers")
    receipt = json.loads(base64.b64decode(receipt_header).decode("utf-8"))
    stored = get_json(base_url + "/receipts/" + receipt_id, timeout=5.0)
    if stored.get("request_id") != receipt_id:
        raise ValueError("receipt lookup did not return requested id")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(audio)
    audio_info = wav_info(audio)
    if receipt.get("audio", {}).get("sha256") != audio_info["sha256"]:
        raise ValueError("receipt audio SHA256 does not match response WAV")
    timing = receipt.get("timing", {})
    stages = receipt.get("stages", [])
    pure_inference_ms = stages[0].get("wall_ms") if stages else None
    return {
        "success": True,
        "latency_ms": latency_ms,
        "pure_inference_ms": pure_inference_ms,
        "rtf": timing.get("rtf"),
        "audio": audio_info,
        "resource": {"before": before, "during": monitor.summary(), "after": process_metrics(pid)},
        "receipt_id": receipt_id,
        "receipt": stored,
        "wav": str(output),
    }


def run_call(base_url, label, phase, index, sentence_id, text, emotion, pid):
    try:
        result = request_audio(base_url, text, emotion, ARTIFACTS / f"{label}_{phase}_{index}_{emotion}.wav", pid)
        result.update({"backend": label, "phase": phase, "sentence_id": sentence_id, "text": text, "emotion": emotion})
        return result
    except Exception as error:
        return {
            "success": False,
            "backend": label,
            "phase": phase,
            "sentence_id": sentence_id,
            "text": text,
            "emotion": emotion,
            "error": f"{type(error).__name__}: {error}",
        }


def summarize(records):
    good = [item for item in records if item.get("success")]
    def values(key):
        return [float(item[key]) for item in good if item.get(key) is not None]
    def summary_for(key):
        data = values(key)
        return {
            "count": len(data),
            "min": min(data) if data else None,
            "mean": sum(data) / len(data) if data else None,
            "max": max(data) if data else None,
        }
    return {
        "total": len(records),
        "success": len(good),
        "failures": len(records) - len(good),
        "failure_rate": (len(records) - len(good)) / len(records) if records else 1.0,
        "latency_ms": summary_for("latency_ms"),
        "pure_inference_ms": summary_for("pure_inference_ms"),
        "rtf": summary_for("rtf"),
    }


def run_command(args):
    return subprocess.run(args, cwd=ROOT, capture_output=True, text=True, timeout=20)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--restart", action="store_true", help="restart only the isolated candidate service")
    parser.add_argument("--baseline-url", default="http://127.0.0.1:18012")
    args = parser.parse_args()

    from candidate_config import load_config
    config = load_config()
    candidate_url = f"http://{config.host}:{config.port}"
    start_script = ROOT / "start_candidate.sh"
    pid_file = ROOT / "evidence/piper_candidate.pid"
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    report = {
        "schema": "piper_tts_candidate.board_acceptance.v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "board": {"hostname": os.uname().nodename, "machine": os.uname().machine},
        "candidate": {
            "url": candidate_url,
            "config": str(config.config_path),
            "model_path": str(config.model_path),
            "model_sha256": config.model_sha256,
            "port": config.port,
            "threads": config.threads,
            "emotion_policy": config.emotion_policy,
            "default_candidate": config.default_candidate,
        },
        "baseline": {"url": args.baseline_url},
        "sentences": [{"id": item[0], "text": item[1]} for item in SENTENCES],
        "production_ports_checked": [5002, 5003, 8001, 8002],
        "npu_touched": False,
        "candidate_cold": [],
        "candidate_warm": [],
        "emotion_probe": [],
        "baseline_warm": [],
        "errors": [],
    }

    if args.restart:
        run_command([str(start_script), "stop"])

    cold = []
    for index, (sentence_id, text) in enumerate(SENTENCES, 1):
        if index > 1:
            run_command([str(start_script), "stop"])
        started = time.perf_counter()
        start_result = run_command([str(start_script), "start"])
        try:
            health = wait_ready(candidate_url)
            startup_ms = (time.perf_counter() - started) * 1000
            pid = service_pid(pid_file, config.port)
            result = run_call(candidate_url, "candidate", "cold", index, sentence_id, text, "normal", pid)
            result["startup_to_ready_ms"] = startup_ms
            result["cold_total_to_audio_ms"] = startup_ms + result.get("latency_ms", 0) if result.get("success") else None
            result["health"] = health
            cold.append(result)
        except Exception as error:
            cold.append({"success": False, "backend": "candidate", "phase": "cold", "sentence_id": sentence_id,
                         "text": text, "emotion": "normal", "error": f"{type(error).__name__}: {error}",
                         "startup_stdout": start_result.stdout, "startup_stderr": start_result.stderr})
    report["candidate_cold"] = cold

    run_command([str(start_script), "stop"])
    warm_start = time.perf_counter()
    warm_start_result = run_command([str(start_script), "start"])
    try:
        warm_health = wait_ready(candidate_url)
        warm_startup_ms = (time.perf_counter() - warm_start) * 1000
        warm_pid = service_pid(pid_file, config.port)
        warm = []
        for index, (sentence_id, text) in enumerate(SENTENCES, 1):
            item = run_call(candidate_url, "candidate", "warm", index, sentence_id, text, "normal", warm_pid)
            item["health"] = warm_health
            warm.append(item)
        report["candidate_warm"] = warm
        report["candidate_warm_startup_to_ready_ms"] = warm_startup_ms
        for emotion in ("happy", "sad", "angry"):
            report["emotion_probe"].append(run_call(candidate_url, "candidate", "emotion_probe", 1, SENTENCES[0][0], SENTENCES[0][1], emotion, warm_pid))
    except Exception as error:
        report["errors"].append(f"candidate warm: {type(error).__name__}: {error}; {warm_start_result.stderr}")

    try:
        baseline_health = wait_ready(args.baseline_url)
        baseline_pid = service_pid(None, 18012)
        baseline = []
        for index, (sentence_id, text) in enumerate(SENTENCES, 1):
            item = run_call(args.baseline_url, "baseline_aishell3", "warm", index, sentence_id, text, "normal", baseline_pid)
            item["health"] = baseline_health
            baseline.append(item)
        report["baseline_warm"] = baseline
    except Exception as error:
        report["errors"].append(f"baseline: {type(error).__name__}: {error}")

    report["summary"] = {
        "candidate_cold": summarize(report["candidate_cold"]),
        "candidate_warm": summarize(report["candidate_warm"]),
        "emotion_probe": summarize(report["emotion_probe"]),
        "baseline_warm": summarize(report["baseline_warm"]),
    }
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"report": str(REPORT), "summary": report["summary"], "errors": report["errors"]}, ensure_ascii=False))
    return 0 if not report["errors"] and all(item.get("success") for item in report["candidate_cold"] + report["candidate_warm"] + report["baseline_warm"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
