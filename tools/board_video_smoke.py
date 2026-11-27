"""Run TFNET NPU inference on a video or an extracted-JPEG directory."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv"}


def _read_image(path: Path):
    # cv2.imread on some Windows builds cannot open non-ASCII paths.  Reading
    # bytes through pathlib and decoding from memory works on both Windows and
    # Linux while preserving the same BGR result.
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def select_indices(count, limit):
    if count < 1:
        return np.empty((0,), dtype=np.int64)
    if count <= limit:
        return np.arange(count, dtype=np.int64)
    return np.linspace(0, count - 1, limit).round().astype(np.int64)


def encode_frames(frames, limit):
    indices = select_indices(len(frames), limit)
    if not len(indices):
        raise ValueError("没有可用帧")
    encoded = []
    for index in indices:
        frame = cv2.resize(frames[int(index)], (256, 256), interpolation=cv2.INTER_AREA)
        ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            raise ValueError(f"JPEG 编码失败，帧索引={int(index)}")
        encoded.append(buffer.tobytes())
    return encoded, [int(item) for item in indices]


def read_frames(path: Path):
    if path.is_dir():
        files = sorted(
            (item for item in path.iterdir() if item.suffix.lower() in IMAGE_SUFFIXES),
            key=lambda item: item.name.lower(),
        )
        frames = []
        for item in files:
            image = _read_image(item)
            if image is None:
                raise ValueError(f"无法读取图片: {item}")
            frames.append(image)
        return frames, {"kind": "image_directory", "source_frames": len(files)}
    if path.suffix.lower() not in VIDEO_SUFFIXES:
        raise ValueError(f"不支持的测试输入: {path}")
    temporary_path = None
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened() and os.name == "nt":
        # Apply the same Unicode-path workaround to OpenCV video backends.
        handle = tempfile.NamedTemporaryFile(suffix=path.suffix, delete=False)
        temporary_path = Path(handle.name)
        try:
            handle.write(path.read_bytes())
        finally:
            handle.close()
        capture = cv2.VideoCapture(str(temporary_path))
    if not capture.isOpened():
        if temporary_path:
            temporary_path.unlink(missing_ok=True)
        raise ValueError(f"无法打开视频: {path}")
    frames = []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(frame)
        metadata = {
            "kind": "video",
            "source_frames": len(frames),
            "fps": capture.get(cv2.CAP_PROP_FPS),
            "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        }
    finally:
        capture.release()
        if temporary_path:
            temporary_path.unlink(missing_ok=True)
    return frames, metadata


def run_one(engine, path: Path, limit: int):
    started = time.perf_counter()
    frames, metadata = read_frames(path)
    encoded, indices = encode_frames(frames, limit)
    decode_seconds = time.perf_counter() - started
    infer_started = time.perf_counter()
    result = engine.predict_image_bytes_detailed(encoded)
    infer_seconds = time.perf_counter() - infer_started
    return {
        "input": str(path),
        **metadata,
        "selected_frames": len(encoded),
        "selected_indices": indices,
        "recognized_text": result.get("text", ""),
        "tokens": result.get("tokens", []),
        "confidence_method": result.get("confidence_method"),
        "uncalibrated": bool(result.get("uncalibrated", True)),
        "decode_and_encode_seconds": round(decode_seconds, 4),
        "npu_inference_seconds": round(infer_seconds, 4),
        "total_seconds": round(time.perf_counter() - started, 4),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--max-frames", type=int, default=52)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not 1 <= args.max_frames <= 52:
        parser.error("--max-frames 必须在 1–52 之间")
    if os.getenv("SIGNVERSION2_REQUIRE_NPU") != "1":
        raise SystemExit("拒绝运行：SIGNVERSION2_REQUIRE_NPU 必须为 1")
    if os.getenv("SIGNVERSION2_TFNET_BACKEND") != "segmented":
        raise SystemExit("拒绝运行：必须显式使用 segmented TFNET NPU 后端")

    from TFNET.infer import get_engine

    engine = get_engine()
    report = {
        "result": "pass",
        "backend": "segmented_npu",
        "spectral_om": os.getenv("SIGNVERSION2_TFNET_SPECTRAL_TEMPORAL_OM"),
        "inputs": [],
    }
    try:
        for path in args.inputs:
            report["inputs"].append(run_one(engine, path.resolve(), args.max_frames))
    except Exception as exc:
        report.update(result="fail", error_type=type(exc).__name__, error=str(exc))
    finally:
        close = getattr(engine, "close", None)
        if close:
            close()

    encoded = json.dumps(report, ensure_ascii=False, indent=2)
    print(encoded)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n", encoding="utf-8")
    return 0 if report["result"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
