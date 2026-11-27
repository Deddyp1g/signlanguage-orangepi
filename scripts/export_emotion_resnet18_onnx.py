#!/usr/bin/env python3
"""Export the emotion ResNet18 classifier to ONNX for Ascend ATC conversion."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn
from torchvision import models


CLASS_NAMES = ["愤怒", "厌恶", "恐惧", "开心", "中性", "悲伤", "惊讶"]


def build_resnet18(num_classes: int) -> nn.Module:
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def load_state(model: nn.Module, ckpt_path: Path) -> None:
    state = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(state)


def export_onnx(ckpt_path: Path, output_path: Path, opset: int) -> None:
    if not ckpt_path.exists():
        raise FileNotFoundError(f"missing checkpoint: {ckpt_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    model = build_resnet18(len(CLASS_NAMES))
    load_state(model, ckpt_path)
    model.eval()

    dummy = torch.randn(1, 3, 224, 224, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(output_path),
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["images"],
        output_names=["logits"],
        dynamic_axes=None,
    )
    print(f"exported: {output_path}")
    print("input: images float32[1,3,224,224]")
    print("output: logits float32[1,7]")


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ckpt",
        type=Path,
        default=repo_root / "model" / "resnet18_best.pth",
        help="Path to the trained emotion classifier checkpoint.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=repo_root / "npu_models" / "emotion_resnet18.onnx",
        help="Output ONNX path.",
    )
    parser.add_argument("--opset", type=int, default=13)
    args = parser.parse_args()

    export_onnx(args.ckpt, args.output, args.opset)


if __name__ == "__main__":
    main()
