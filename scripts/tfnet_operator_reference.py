"""Reference math for the planned Ascend C TFNET fused operator.

This module is a development oracle, not a production inference backend.  The
target Ascend C operator will fuse the same two operations on AI Core:

    real 512-point FFT magnitude -> first spectral Conv1d

For real input, magnitudes at bins ``k`` and ``512-k`` are identical.  Folding
the convolution weights lets the kernel consume only the 257 non-redundant
bins, avoiding a 512-channel intermediate write and roughly halving the
spectral convolution's input-channel work.
"""

from __future__ import annotations

import torch
from torch import nn


FFT_SIZE = 512
REAL_SPECTRUM_CHANNELS = FFT_SIZE // 2 + 1


def fold_real_spectrum_conv_weight(weight: torch.Tensor) -> torch.Tensor:
    """Fold a full-spectrum Conv1d weight onto the non-redundant real spectrum."""

    if weight.ndim != 3 or weight.shape[1] != FFT_SIZE:
        raise ValueError(f"weight must have shape [out, {FFT_SIZE}, kernel]")
    folded = weight[:, :REAL_SPECTRUM_CHANNELS, :].clone()
    for frequency in range(1, REAL_SPECTRUM_CHANNELS - 1):
        folded[:, frequency, :] += weight[:, FFT_SIZE - frequency, :]
    return folded


def fused_spectral_conv_reference(features: torch.Tensor, conv: nn.Conv1d) -> torch.Tensor:
    """Reference implementation for the fused operator's public contract."""

    if features.ndim != 3 or tuple(features.shape[1:]) != (FFT_SIZE, 64):
        raise ValueError("features must have shape [batch, 512, 64]")
    if conv.in_channels != FFT_SIZE:
        raise ValueError("conv must consume 512 full-spectrum channels")
    spectrum = torch.fft.rfft(features.transpose(1, 2).float(), dim=-1, norm="forward").abs()
    folded = fold_real_spectrum_conv_weight(conv.weight)
    return nn.functional.conv1d(spectrum.transpose(1, 2), folded, conv.bias, conv.stride, conv.padding, conv.dilation, conv.groups)


__all__ = [
    "FFT_SIZE",
    "REAL_SPECTRUM_CHANNELS",
    "fold_real_spectrum_conv_weight",
    "fused_spectral_conv_reference",
]
