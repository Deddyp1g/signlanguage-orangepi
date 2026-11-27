#!/usr/bin/env python3
"""Export TFNET visual backbone to ONNX.

This exports only moduleNet.conv2d for a fixed frame count. The exported model
maps normalized video tensors [1, 3, T, 224, 224] to frame features [T, 512].
The temporal Conv/LSTM/CTC decoder remains in PyTorch for now.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn

from TFNET.infer import get_engine


class TFNetBackbone(nn.Module):
    def __init__(self, conv2d: nn.Module):
        super().__init__()
        self.conv2d = conv2d

    def forward(self, video: torch.Tensor) -> torch.Tensor:
        framewise, _out1, _out2, _out3 = self.conv2d(video)
        return framewise


def export_onnx(output_path: Path, frames: int, opset: int) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    engine = get_engine()
    model = TFNetBackbone(engine.model.conv2d).cpu().eval()

    dummy = torch.zeros(1, 3, frames, 224, 224, dtype=torch.float32)
    with torch.inference_mode():
        reference = model(dummy)

    torch.onnx.export(
        model,
        dummy,
        str(output_path),
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["video"],
        output_names=["frame_features"],
        dynamic_axes=None,
    )

    print(f"exported: {output_path}")
    print(f"input: video float32[1,3,{frames},224,224]")
    print(f"output: frame_features float32{tuple(reference.shape)}")


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", type=int, default=64)
    parser.add_argument("--opset", type=int, default=13)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output ONNX path. Defaults to npu_models/tfnet_backbone_<frames>.onnx.",
    )
    args = parser.parse_args()

    output = args.output or repo_root / "npu_models" / f"tfnet_backbone_{args.frames}.onnx"
    export_onnx(output, args.frames, args.opset)


if __name__ == "__main__":
    main()
