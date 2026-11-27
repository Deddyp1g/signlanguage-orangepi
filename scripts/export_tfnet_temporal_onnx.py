#!/usr/bin/env python3
"""Export the fixed-shape TFNET temporal/classification stage.

The visual backbone is intentionally outside this module.  Board inference
feeds its frame features directly into this stage, which keeps the boundary
stable for either an ATC model or a future Ascend C fused operator.

Input contract:
    ``float32[1, 512, 64]`` (batch, feature_channels, time)

Output contract:
    ``float32[1, 13, vocabulary_size]`` raw classifier logits.

The model preserves the original TFNET computation: one spatial branch, one
FFT-magnitude branch, two temporal models, feature summation, and the final
``classifier55`` head.  It does not perform CTC decoding; decoding remains a
small, separately testable post-processing step.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import torch
from torch import nn

try:
    from .tfnet_operator_reference import (
        REAL_SPECTRUM_CHANNELS,
        fold_real_spectrum_conv_weight,
    )
except ImportError:  # direct ``python scripts/export_tfnet_temporal_onnx.py``
    from tfnet_operator_reference import (  # type: ignore
        REAL_SPECTRUM_CHANNELS,
        fold_real_spectrum_conv_weight,
    )


TEMPORAL_INPUT_SHAPE = (1, 512, 64)
TEMPORAL_OUTPUT_TIME = 13


class FixedSpectralMagnitude512(nn.Module):
    """ATC-friendly 512-point FFT magnitude for real-valued features.

    The original TFNET graph applies FFT along the 512 feature-channel axis
    for every one of the 64 time positions.  The first 257 bins are
    sufficient; the remaining bins are their conjugate mirror.  A pair of
    constant matrix multiplies therefore replaces complex FFT and
    avoids an unsupported complex tensor crossing the ONNX/ATC boundary.
    """

    def __init__(self):
        super().__init__()
        n = torch.arange(512, dtype=torch.float32)
        k = torch.arange(257, dtype=torch.float32).unsqueeze(1)
        angle = 2.0 * math.pi * k * n / 512.0
        self.register_buffer("cosine", angle.cos())
        self.register_buffer("sine", -angle.sin())

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 3 or tuple(features.shape[1:]) != (512, 64):
            raise ValueError("features must have shape [batch, 512, 64]")
        time_major = features.transpose(1, 2).float()
        real = torch.matmul(time_major, self.cosine.transpose(0, 1)) / 512.0
        imaginary = torch.matmul(time_major, self.sine.transpose(0, 1)) / 512.0
        magnitude = torch.sqrt(real * real + imaginary * imaginary)
        # Keep DC and Nyquist once; mirror bins 1..255 to obtain all 512
        # feature-frequency bins, then restore [batch, frequency, time].
        full = torch.cat((magnitude, magnitude[..., 1:256].flip(-1)), dim=-1)
        return full.transpose(1, 2)


class ReducedSpectralMagnitude512(nn.Module):
    """Return only the 257 non-redundant bins of a real 512-point spectrum."""

    def __init__(self):
        super().__init__()
        self.frequency_bins = REAL_SPECTRUM_CHANNELS
        n = torch.arange(512, dtype=torch.float32)
        k = torch.arange(REAL_SPECTRUM_CHANNELS, dtype=torch.float32).unsqueeze(1)
        angle = 2.0 * math.pi * k * n / 512.0
        self.register_buffer("cosine", angle.cos())
        self.register_buffer("sine", -angle.sin())

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 3 or tuple(features.shape[1:]) != (512, 64):
            raise ValueError("features must have shape [batch, 512, 64]")
        time_major = features.transpose(1, 2).float()
        real = torch.matmul(time_major, self.cosine.transpose(0, 1)) / 512.0
        imaginary = torch.matmul(time_major, self.sine.transpose(0, 1)) / 512.0
        return torch.sqrt(real * real + imaginary * imaginary).transpose(1, 2)


class FoldedSpectralConv1d(nn.Module):
    """Original spectral Conv1d with its mirror-frequency channels folded."""

    def __init__(self, original: nn.Module):
        super().__init__()
        if hasattr(original, "temporal_conv"):
            original = original.temporal_conv
        elif hasattr(original, "layers"):
            original = original.layers
        if isinstance(original, nn.Sequential):
            layers = list(original.children())
            conv_index = next((i for i, layer in enumerate(layers) if isinstance(layer, nn.Conv1d)), None)
            if conv_index != 0:
                raise ValueError("spectral temporal block must start with Conv1d")
            source = layers[0]
            tail = layers[1:]
        elif isinstance(original, nn.Conv1d):
            source, tail = original, []
        else:
            raise TypeError("spectral temporal block must be Conv1d or Sequential")
        if source.groups != 1 or source.in_channels != 512:
            raise ValueError("only an ungrouped 512-channel spectral Conv1d is supported")
        self.conv = nn.Conv1d(
            REAL_SPECTRUM_CHANNELS,
            source.out_channels,
            source.kernel_size,
            source.stride,
            source.padding,
            source.dilation,
            groups=1,
            bias=source.bias is not None,
            padding_mode=source.padding_mode,
        )
        with torch.no_grad():
            self.conv.weight.copy_(fold_real_spectrum_conv_weight(source.weight))
            if source.bias is not None:
                self.conv.bias.copy_(source.bias)
        self.tail = nn.Sequential(*tail)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.tail(self.conv(features))


def _temporal_output(module: Any, features: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Run either the real TFNET TemporalConv or a tensor-only test module."""

    try:
        output = module(features, [lengths])
    except TypeError:
        output = module(features)
    if isinstance(output, dict):
        output = output["visual_feat"]
    if not isinstance(output, torch.Tensor) or output.ndim != 3:
        raise TypeError("temporal convolution must return a rank-3 tensor")
    return output


def _sequence_output(module: Any, sequence: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Run a TFNET BiLSTM or a regular PyTorch LSTM used by the contract test."""

    # TFNET's BiLSTMLayer consumes a length tensor; torch.nn.LSTM treats its
    # second positional argument as the hidden state.  The explicit attribute
    # check keeps the export path deterministic and avoids catching unrelated
    # model errors as a signature mismatch.
    if hasattr(module, "rnn"):
        # The fixed export window always contains the complete sequence.  By
        # calling the underlying RNN directly we remove pack/pad bookkeeping
        # from the static graph while preserving the full-length result.
        output = module.rnn(sequence)[0]
    else:
        output = module(sequence)
    if isinstance(output, dict):
        output = output["predictions"]
    elif isinstance(output, tuple):
        output = output[0]
    if not isinstance(output, torch.Tensor) or output.ndim != 3:
        raise TypeError("temporal model must return a rank-3 tensor")
    return output


class TFNetTemporalStage(nn.Module):
    """Fixed-shape TFNET temporal stage with a batch-first public output."""

    def __init__(self, model: nn.Module, vocabulary_size: int):
        super().__init__()
        if vocabulary_size < 2:
            raise ValueError("vocabulary_size must include blank and at least one token")
        self.conv1d = model.conv1d
        self.conv1d1 = FoldedSpectralConv1d(model.conv1d1)
        self.temporal_model = model.temporal_model
        self.temporal_model1 = model.temporal_model1
        self.classifier55 = model.classifier55
        self.spectral_magnitude = ReducedSpectralMagnitude512()
        self.vocabulary_size = int(vocabulary_size)

    def forward(self, frame_features: torch.Tensor) -> torch.Tensor:
        if tuple(frame_features.shape) != TEMPORAL_INPUT_SHAPE:
            raise ValueError(
                f"frame_features must have shape {TEMPORAL_INPUT_SHAPE}, "
                f"got {tuple(frame_features.shape)}"
            )
        lengths = frame_features.new_tensor([frame_features.shape[-1]], dtype=torch.long)

        normal = _temporal_output(self.conv1d, frame_features, lengths)
        spectral_input = self.spectral_magnitude(frame_features.float())
        spectral = _temporal_output(self.conv1d1, spectral_input, lengths)

        normal_sequence = normal.permute(2, 0, 1)
        spectral_sequence = spectral.permute(2, 0, 1)
        # Both fixed branches have the same valid length after K5/pool/K5/pool
        # (64 -> 13).  Derive it from the actual tensor rather than reusing
        # the pre-convolution frame count.
        encoded_lengths = normal.new_tensor([normal.shape[-1]], dtype=torch.long)
        normal_encoded = _sequence_output(self.temporal_model, normal_sequence, encoded_lengths)
        spectral_encoded = _sequence_output(self.temporal_model1, spectral_sequence, encoded_lengths)
        logits = self.classifier55(normal_encoded + spectral_encoded)
        if logits.ndim != 3:
            raise ValueError("classifier55 must return [time, batch, vocabulary]")
        logits = logits.permute(1, 0, 2)
        if logits.shape[1] != TEMPORAL_OUTPUT_TIME or logits.shape[2] != self.vocabulary_size:
            raise ValueError(
                "unexpected temporal output shape: "
                f"expected [1, {TEMPORAL_OUTPUT_TIME}, {self.vocabulary_size}], "
                f"got {tuple(logits.shape)}"
            )
        return logits


def build_temporal_stage(model: nn.Module, vocabulary_size: int | None = None) -> TFNetTemporalStage:
    """Build the exportable stage from a TFNET-compatible module."""

    if vocabulary_size is None:
        weight = getattr(getattr(model, "classifier55", None), "weight", None)
        if weight is None or weight.ndim != 2:
            raise ValueError("vocabulary_size is required when classifier55 has no 2-D weight")
        vocabulary_size = int(weight.shape[-1])
    return TFNetTemporalStage(model, vocabulary_size).eval()


def export_onnx(output_path: Path, model: nn.Module, vocabulary_size: int, opset: int = 17) -> None:
    """Export one static ONNX graph and validate its reference output."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    stage = build_temporal_stage(model, vocabulary_size)
    dummy = torch.zeros(TEMPORAL_INPUT_SHAPE, dtype=torch.float32)
    with torch.inference_mode():
        reference = stage(dummy)
    torch.onnx.export(
        stage,
        dummy,
        str(output_path),
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["frame_features"],
        output_names=["logits"],
        dynamic_axes=None,
        dynamo=False,
    )
    print(f"exported: {output_path}")
    print(f"input: frame_features float32{TEMPORAL_INPUT_SHAPE}")
    print(f"output: logits float32{tuple(reference.shape)}")


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=repo_root / "npu_models" / "tfnet_temporal_64.onnx")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--vocabulary-size", type=int, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    state = checkpoint.get("moduleNet_state_dict", checkpoint)
    from TFNET.Net import moduleNet

    model = moduleNet(1024, args.vocabulary_size, "TFNet", torch.device("cpu"), "CE-CSL", True)
    model.load_state_dict(state)
    export_onnx(args.output, model, args.vocabulary_size, args.opset)


if __name__ == "__main__":
    main()
