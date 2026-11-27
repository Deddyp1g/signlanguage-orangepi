#!/usr/bin/env python3
"""Export the TFNET temporal stage as small fixed-shape NPU graphs.

The monolithic temporal graph is expensive for ATC to compile and difficult
to isolate when a device-side failure occurs.  These three graphs preserve the
same learned computation while making the runtime boundary explicit:

    frame_features -> normal_encoded
    frame_features -> spectral_encoded
    normal_encoded + spectral_encoded -> logits
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn

try:
    from .export_tfnet_temporal_onnx import (
        FoldedSpectralConv1d,
        ReducedSpectralMagnitude512,
    )
except ImportError:
    from export_tfnet_temporal_onnx import (  # type: ignore
        FoldedSpectralConv1d,
        ReducedSpectralMagnitude512,
    )


FRAME_FEATURE_SHAPE = (1, 512, 64)
ENCODED_FEATURE_SHAPE = (1, 13, 1024)
LOGIT_SHAPE = (1, 13, 3516)


class _TemporalBranch(nn.Module):
    def __init__(self, convolution: nn.Module, rnn: nn.Module):
        super().__init__()
        self.convolution = convolution
        self.rnn = rnn

    def forward(self, frame_features: torch.Tensor) -> torch.Tensor:
        visual = self.convolution(frame_features)
        sequence = visual.permute(2, 0, 1)
        encoded = self.rnn(sequence)[0]
        return encoded.permute(1, 0, 2)


class _SpectralBranch(nn.Module):
    def __init__(self, convolution: nn.Module, rnn: nn.Module):
        super().__init__()
        self.spectral_magnitude = ReducedSpectralMagnitude512()
        self.convolution = FoldedSpectralConv1d(convolution)
        self.rnn = rnn

    def forward(self, frame_features: torch.Tensor) -> torch.Tensor:
        spectrum = self.spectral_magnitude(frame_features.float())
        visual = self.convolution(spectrum)
        sequence = visual.permute(2, 0, 1)
        encoded = self.rnn(sequence)[0]
        return encoded.permute(1, 0, 2)


class _FusionStage(nn.Module):
    def __init__(self, classifier: nn.Module):
        super().__init__()
        self.classifier = classifier

    def forward(self, normal_encoded: torch.Tensor, spectral_encoded: torch.Tensor) -> torch.Tensor:
        return self.classifier(normal_encoded + spectral_encoded)


def build_normal_branch(model: nn.Module) -> nn.Module:
    return _TemporalBranch(model.conv1d.temporal_conv, model.temporal_model.rnn).eval()


def build_spectral_branch(model: nn.Module) -> nn.Module:
    return _SpectralBranch(model.conv1d1, model.temporal_model1.rnn).eval()


def build_fusion_stage(model: nn.Module) -> nn.Module:
    return _FusionStage(model.classifier55).eval()


def _export(module: nn.Module, inputs: tuple[torch.Tensor, ...], output: Path, names: list[str], outputs: list[str]) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        torch.onnx.export(
            module,
            inputs,
            str(output),
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            input_names=names,
            output_names=outputs,
            dynamic_axes=None,
            dynamo=False,
        )
    print(f"exported: {output}")


def export_segments(checkpoint: Path, output_dir: Path, vocabulary_size: int) -> None:
    from TFNET.Net import moduleNet

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = moduleNet(1024, vocabulary_size, "TFNet", torch.device("cpu"), "CE-CSL", True)
    model.load_state_dict(state)
    model.eval()

    features = torch.zeros(FRAME_FEATURE_SHAPE, dtype=torch.float32)
    normal = build_normal_branch(model)
    spectral = build_spectral_branch(model)
    fusion = build_fusion_stage(model)

    _export(normal, (features,), output_dir / "tfnet_temporal_normal_64.onnx", ["frame_features"], ["normal_encoded"])
    _export(spectral, (features,), output_dir / "tfnet_temporal_spectral_64.onnx", ["frame_features"], ["spectral_encoded"])
    encoded_a = torch.zeros(ENCODED_FEATURE_SHAPE, dtype=torch.float32)
    encoded_b = torch.zeros(ENCODED_FEATURE_SHAPE, dtype=torch.float32)
    _export(
        fusion,
        (encoded_a, encoded_b),
        output_dir / "tfnet_temporal_fusion_64.onnx",
        ["normal_encoded", "spectral_encoded"],
        ["logits"],
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--vocabulary-size", type=int, default=3516)
    args = parser.parse_args()
    export_segments(args.checkpoint, args.output_dir, args.vocabulary_size)


if __name__ == "__main__":
    main()
