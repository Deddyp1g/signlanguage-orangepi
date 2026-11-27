"""Exact reference for the TFNET spectral temporal-front-end operator.

This module is deliberately framework-only.  It is the numerical oracle for
the board-side Ascend C kernel and is not presented as an acceleration
backend.  The production kernel should fuse the first four operations:

    512-point real DFT -> magnitude -> 257-bin fold -> Conv1d(512, 1024, 5)

The remaining ``BN -> ReLU -> MaxPool -> Conv1d -> BN -> ReLU -> MaxPool``
tail is kept explicit here so the complete reference has the same fixed
``[1, 512, 64] -> [1, 1024, 13]`` contract as TFNET's spectral branch.
"""

from __future__ import annotations

import math
from typing import Iterable

import torch
from torch import nn
from torch.nn import functional as F

try:
    from .tfnet_operator_reference import (
        REAL_SPECTRUM_CHANNELS,
        fold_real_spectrum_conv_weight,
    )
except ImportError:  # direct script import
    from tfnet_operator_reference import (  # type: ignore
        REAL_SPECTRUM_CHANNELS,
        fold_real_spectrum_conv_weight,
    )


FFT_SIZE = 512
FUSED_INPUT_SHAPE = (1, FFT_SIZE, 64)
FUSED_OUTPUT_SHAPE = (1, 1024, 13)


def _as_1d(value: int | tuple[int, ...]) -> tuple[int, ...]:
    return (value,) if isinstance(value, int) else value


def _batch_norm_eval(x: torch.Tensor, layer: nn.BatchNorm1d) -> torch.Tensor:
    """Apply frozen inference BN without a module call or training branch."""

    return F.batch_norm(
        x,
        layer.running_mean,
        layer.running_var,
        layer.weight,
        layer.bias,
        training=False,
        momentum=0.0,
        eps=layer.eps,
    )


class FusedSpectralTemporalFrontend(nn.Module):
    """Numerical oracle for the fused TFNET spectral temporal front-end.

    The first spectral Conv1d is stored with its redundant mirror-frequency
    channels folded into 257 channels.  This removes the 512-channel
    intermediate tensor and halves the first convolution's input-channel
    multiply work.  All parameters are frozen buffers because this object is
    only for inference/export validation.
    """

    def __init__(
        self,
        conv1_weight: torch.Tensor,
        conv1_bias: torch.Tensor | None,
        conv1_bn: nn.BatchNorm1d,
        conv1_relu: nn.ReLU,
        pool1: nn.MaxPool1d,
        conv2: nn.Conv1d,
        conv2_bn: nn.BatchNorm1d,
        conv2_relu: nn.ReLU,
        pool2: nn.MaxPool1d,
    ) -> None:
        super().__init__()
        if tuple(conv1_weight.shape[1:]) != (REAL_SPECTRUM_CHANNELS, 5):
            raise ValueError("conv1 must be folded to [out, 257, 5]")
        if conv1_bias is None:
            conv1_bias = torch.zeros(conv1_weight.shape[0], dtype=conv1_weight.dtype)
        self.register_buffer("conv1_weight", conv1_weight.detach().clone())
        self.register_buffer("conv1_bias", conv1_bias.detach().clone())
        self.register_buffer("conv1_bn_weight", conv1_bn.weight.detach().clone())
        self.register_buffer("conv1_bn_bias", conv1_bn.bias.detach().clone())
        self.register_buffer("conv1_bn_mean", conv1_bn.running_mean.detach().clone())
        self.register_buffer("conv1_bn_var", conv1_bn.running_var.detach().clone())
        self.conv1_bn_eps = float(conv1_bn.eps)
        self.pool1_kernel = int(pool1.kernel_size if isinstance(pool1.kernel_size, int) else pool1.kernel_size[0])
        self.pool1_stride = int(pool1.stride if isinstance(pool1.stride, int) else pool1.stride[0])
        self.register_buffer("conv2_weight", conv2.weight.detach().clone())
        self.register_buffer(
            "conv2_bias",
            conv2.bias.detach().clone() if conv2.bias is not None else torch.zeros(conv2.out_channels),
        )
        self.register_buffer("conv2_bn_weight", conv2_bn.weight.detach().clone())
        self.register_buffer("conv2_bn_bias", conv2_bn.bias.detach().clone())
        self.register_buffer("conv2_bn_mean", conv2_bn.running_mean.detach().clone())
        self.register_buffer("conv2_bn_var", conv2_bn.running_var.detach().clone())
        self.conv2_bn_eps = float(conv2_bn.eps)
        self.pool2_kernel = int(pool2.kernel_size if isinstance(pool2.kernel_size, int) else pool2.kernel_size[0])
        self.pool2_stride = int(pool2.stride if isinstance(pool2.stride, int) else pool2.stride[0])

        n = torch.arange(FFT_SIZE, dtype=torch.float32)
        k = torch.arange(REAL_SPECTRUM_CHANNELS, dtype=torch.float32).unsqueeze(1)
        angle = 2.0 * math.pi * k * n / FFT_SIZE
        self.register_buffer("dft_cosine", angle.cos())
        self.register_buffer("dft_sine", -angle.sin())

    @classmethod
    def from_temporal_conv(cls, module: nn.Module) -> "FusedSpectralTemporalFrontend":
        """Create the oracle from TFNET ``TemporalConv.temporal_conv``."""

        layers = list(module.temporal_conv if hasattr(module, "temporal_conv") else module.children())
        if len(layers) != 8:
            raise ValueError("TFNET conv_type=2 must contain exactly 8 layers")
        conv1, bn1, relu1, pool1, conv2, bn2, relu2, pool2 = layers
        if not isinstance(conv1, nn.Conv1d) or not isinstance(conv2, nn.Conv1d):
            raise TypeError("TFNET temporal front-end must start with two Conv1d layers")
        if not isinstance(bn1, nn.BatchNorm1d) or not isinstance(bn2, nn.BatchNorm1d):
            raise TypeError("TFNET temporal front-end requires BatchNorm1d after each Conv1d")
        if not isinstance(relu1, nn.ReLU) or not isinstance(relu2, nn.ReLU):
            raise TypeError("TFNET temporal front-end requires ReLU after each BatchNorm1d")
        if not isinstance(pool1, nn.MaxPool1d) or not isinstance(pool2, nn.MaxPool1d):
            raise TypeError("TFNET temporal front-end requires MaxPool1d after each ReLU")
        if conv1.in_channels != FFT_SIZE or conv1.kernel_size != (5,) or conv1.padding != (0,):
            raise ValueError("conv1 must be an unpadded Conv1d(512, hidden, 5)")
        if conv2.kernel_size != (5,) or conv2.padding != (0,):
            raise ValueError("conv2 must be an unpadded Conv1d(hidden, hidden, 5)")
        if tuple(_as_1d(pool1.kernel_size)) != (2,) or tuple(_as_1d(pool1.stride)) != (2,):
            raise ValueError("pool1 must be MaxPool1d(2, stride=2)")
        if tuple(_as_1d(pool2.kernel_size)) != (2,) or tuple(_as_1d(pool2.stride)) != (2,):
            raise ValueError("pool2 must be MaxPool1d(2, stride=2)")
        if conv1.groups != 1 or conv2.groups != 1:
            raise ValueError("grouped temporal convolution is not supported")
        return cls(
            fold_real_spectrum_conv_weight(conv1.weight),
            conv1.bias,
            bn1,
            relu1,
            pool1,
            conv2,
            bn2,
            relu2,
            pool2,
        ).eval()
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if tuple(features.shape) != FUSED_INPUT_SHAPE:
            raise ValueError(f"features must have shape {FUSED_INPUT_SHAPE}")
        x = features.float().transpose(1, 2)
        real = torch.matmul(x, self.dft_cosine.transpose(0, 1)) / FFT_SIZE
        imaginary = torch.matmul(x, self.dft_sine.transpose(0, 1)) / FFT_SIZE
        spectrum = torch.sqrt(real * real + imaginary * imaginary).transpose(1, 2)

        x = F.conv1d(spectrum, self.conv1_weight, self.conv1_bias)
        x = F.batch_norm(x, self.conv1_bn_mean, self.conv1_bn_var,
                          self.conv1_bn_weight, self.conv1_bn_bias,
                          training=False, momentum=0.0, eps=self.conv1_bn_eps)
        x = F.relu(x)
        x = F.max_pool1d(x, self.pool1_kernel, self.pool1_stride)
        x = F.conv1d(x, self.conv2_weight, self.conv2_bias)
        x = F.batch_norm(x, self.conv2_bn_mean, self.conv2_bn_var,
                          self.conv2_bn_weight, self.conv2_bn_bias,
                          training=False, momentum=0.0, eps=self.conv2_bn_eps)
        x = F.relu(x)
        x = F.max_pool1d(x, self.pool2_kernel, self.pool2_stride)
        if tuple(x.shape) != FUSED_OUTPUT_SHAPE:
            raise RuntimeError(f"unexpected fused output shape: {tuple(x.shape)}")
        return x


__all__ = [
    "FFT_SIZE",
    "FUSED_INPUT_SHAPE",
    "FUSED_OUTPUT_SHAPE",
    "FusedSpectralTemporalFrontend",
]
