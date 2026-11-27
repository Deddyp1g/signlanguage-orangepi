#!/usr/bin/env python3
"""Export the YOLO face detector to ONNX for Ascend ATC conversion."""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--weights",
        type=Path,
        default=repo_root / "model" / "yolov8n-face.pt",
        help="Path to the YOLO face detector weights.",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Static export image size. Keep this fixed for Ascend conversion.",
    )
    parser.add_argument("--opset", type=int, default=13)
    args = parser.parse_args()

    if not args.weights.exists():
        raise FileNotFoundError(f"missing weights: {args.weights}")

    model = YOLO(str(args.weights))
    exported = model.export(
        format="onnx",
        imgsz=args.imgsz,
        opset=args.opset,
        dynamic=False,
        simplify=False,
        half=False,
        nms=False,
    )

    output_dir = repo_root / "npu_models"
    output_dir.mkdir(parents=True, exist_ok=True)
    exported_path = Path(exported)
    target = output_dir / "yolov8n_face.onnx"
    if exported_path.resolve() != target.resolve():
        exported_path.replace(target)

    print(f"exported: {target}")
    print(f"input: images float32[1,3,{args.imgsz},{args.imgsz}]")


if __name__ == "__main__":
    main()
