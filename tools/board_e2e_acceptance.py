"""Acceptance runner for video -> TFNET -> Pangu -> emotional TTS -> audio.

The command fails closed when rewrite or audio is unavailable.  It is meant to
be run against the board API after the corresponding NPU services have passed
their independent smoke tests.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import httpx

from tools.board_video_smoke import encode_frames, read_frames


def _audio_is_valid(response: httpx.Response) -> bool:
    if response.status_code != 200 or not response.content:
        return False
    content_type = response.headers.get("content-type", "").lower()
    if "audio/" not in content_type:
        return False
    body = response.content
    return body.startswith(b"ID3") or body[:2] == b"\xff\xfb" or body[:4] == b"RIFF"


def run_acceptance(input_path: Path, *, base_url: str, token: str, max_frames: int, timeout: float) -> dict:
    frames, metadata = read_frames(input_path)
    encoded, indices = encode_frames(frames, max_frames)
    headers = {"Authorization": f"Bearer {token}" } if token else {}
    report = {"result": "fail", "input": str(input_path), "metadata": metadata, "selected_indices": indices}
    with httpx.Client(base_url=base_url.rstrip("/"), headers=headers, timeout=10) as client:
        started = time.perf_counter()
        upload = client.post(
            "/save_frames_batch",
            files=[("frames", (f"{i:05d}.jpg", value, "image/jpeg")) for i, value in enumerate(encoded)],
        )
        upload.raise_for_status()
        session_id = upload.json()["session_id"]
        accepted = client.post("/api/v1/jobs", data={"session_id": session_id})
        accepted.raise_for_status()
        job_id = accepted.json()["job_id"]
        first_result_at = None
        final = None
        while time.perf_counter() - started < timeout:
            job = client.get(f"/api/v1/jobs/{job_id}").json()
            if job.get("result") is not None and first_result_at is None:
                first_result_at = time.perf_counter() - started
            if job.get("status") in {"succeeded", "failed"}:
                final = job
                break
            time.sleep(0.1)
        if final is None:
            raise TimeoutError("端到端任务超时")
        result = final.get("result") or {}
        report.update(
            status=final.get("status"),
            stage=final.get("stage"),
            recognized_text=result.get("recognized_text"),
            generated_sentence=result.get("generated_sentence"),
            combined_emotion=result.get("combined_emotion"),
            rewrite_action=result.get("rewrite_action"),
            rewrite_status=result.get("rewrite_status"),
            rewrite_verified=result.get("rewrite_verified"),
            first_result_seconds=first_result_at,
            complete_seconds=time.perf_counter() - started,
        )
        audio_url = result.get("audio_url")
        if not result.get("rewrite_verified"):
            report["error"] = "盘古改写未通过协议验证"
            return report
        if not audio_url:
            report["error"] = "缺少情绪 TTS 音频 URL"
            return report
        audio = client.get(audio_url)
        report["audio_bytes"] = len(audio.content)
        report["audio_valid"] = _audio_is_valid(audio)
        if not report["audio_valid"]:
            report["error"] = "音频响应不是可播放的 MP3/WAV"
            return report
        report["result"] = "pass"
        return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--base-url", default=os.getenv("SIGNVERSION2_API_URL", "http://127.0.0.1:5002"))
    parser.add_argument("--token", default=os.getenv("SIGNVERSION2_API_TOKEN", ""))
    parser.add_argument("--max-frames", type=int, default=52)
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = run_acceptance(args.input.resolve(), base_url=args.base_url, token=args.token, max_frames=args.max_frames, timeout=args.timeout)
    encoded = json.dumps(report, ensure_ascii=False, indent=2)
    print(encoded)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n", encoding="utf-8")
    return 0 if report.get("result") == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
