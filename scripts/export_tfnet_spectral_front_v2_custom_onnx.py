#!/usr/bin/env python3
"""Export the TFNET front-end graph with one fused Ascend custom operator.

The graph keeps DFT, window packing, bias/ReLU and the second temporal stage
in ordinary ONNX operators.  ``TFNetSpectralConvFrontV2`` replaces only the
first Cube matrix multiplication.  The windows are padded to
``[1, 64, 1296]`` so the custom kernel can use a fixed 64x1024x1296 Cube
matmul tile without an internal cross-block barrier or scalar convolution
loop.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FEATURES_SHAPE = (1, 512, 64)
OUTPUT_SHAPE = (1, 1024, 13)
WINDOWS_SHAPE = (1, 64, 1296)


def _value(name: str, shape: tuple[int, ...], dtype: int = TensorProto.FLOAT16):
    return helper.make_tensor_value_info(name, dtype, list(shape))


def _initializer(name: str, value: np.ndarray) -> onnx.TensorProto:
    array = np.asarray(value)
    if array.dtype.kind in "iu":
        array = array.astype(np.int64)
    else:
        array = np.ascontiguousarray(array.astype(np.float16))
    return numpy_helper.from_array(array, name=name)


def _dft_basis() -> tuple[np.ndarray, np.ndarray]:
    n = np.arange(512, dtype=np.float64)
    k = np.arange(257, dtype=np.float64)[:, None]
    angle = 2.0 * math.pi * k * n[None, :] / 512.0
    return np.cos(angle).T.astype(np.float16), (-np.sin(angle)).T.astype(np.float16)


def synthetic_weights() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return small deterministic tensors for graph-only contract tests."""
    rng = np.random.default_rng(20261007)
    return (
        rng.standard_normal((1024, 257, 5)).astype(np.float16),
        rng.standard_normal((1024,)).astype(np.float16),
        rng.standard_normal((1024, 1024, 5)).astype(np.float16),
        rng.standard_normal((1024,)).astype(np.float16),
    )


def _spectrum_nodes(initializers: list[onnx.TensorProto]) -> tuple[list[onnx.NodeProto], str]:
    cosine, sine = _dft_basis()
    initializers.extend([
        _initializer("dft_cosine", cosine),
        _initializer("dft_sine", sine),
        _initializer("dft_scale", np.asarray(1.0 / 512.0, dtype=np.float16)),
    ])
    return [
        helper.make_node("Transpose", ["features"], ["features_time"], perm=[0, 2, 1]),
        helper.make_node("MatMul", ["features_time", "dft_cosine"], ["real_raw"]),
        helper.make_node("MatMul", ["features_time", "dft_sine"], ["imag_raw"]),
        helper.make_node("Mul", ["real_raw", "dft_scale"], ["real"]),
        helper.make_node("Mul", ["imag_raw", "dft_scale"], ["imag"]),
        helper.make_node("Mul", ["real", "real"], ["real_sq"]),
        helper.make_node("Mul", ["imag", "imag"], ["imag_sq"]),
        helper.make_node("Add", ["real_sq", "imag_sq"], ["power"]),
        helper.make_node("Sqrt", ["power"], ["magnitude_time"]),
        helper.make_node("Transpose", ["magnitude_time"], ["spectrum"], perm=[0, 2, 1]),
    ], "spectrum"


def _window_nodes(initializers: list[onnx.TensorProto]) -> list[onnx.NodeProto]:
    initializers.extend([
        _initializer("window_indices", np.arange(60, dtype=np.int64)[:, None] + np.arange(5, dtype=np.int64)[None, :]),
        _initializer("window_shape", np.asarray([1, 60, 1285], dtype=np.int64)),
        _initializer("window_pad_k", np.asarray([0, 0, 0, 0, 0, 11], dtype=np.int64)),
        _initializer("window_pad_time", np.asarray([0, 0, 0, 0, 4, 0], dtype=np.int64)),
        _initializer("window_zero", np.asarray(0.0, dtype=np.float16)),
    ])
    return [
        helper.make_node("Gather", ["spectrum", "window_indices"], ["window_gather"], axis=2),
        helper.make_node("Transpose", ["window_gather"], ["window_time_major"], perm=[0, 2, 1, 3]),
        helper.make_node("Reshape", ["window_time_major", "window_shape"], ["window_flat"]),
        helper.make_node("Pad", ["window_flat", "window_pad_k", "window_zero"], ["window_k_padded"], mode="constant"),
        helper.make_node("Pad", ["window_k_padded", "window_pad_time", "window_zero"], ["windows_padded"], mode="constant"),
    ]


def build_model(
    output: Path,
    conv1_weight: np.ndarray,
    conv1_bias: np.ndarray,
    conv2_weight: np.ndarray,
    conv2_bias: np.ndarray,
) -> None:
    conv1_weight = np.asarray(conv1_weight, dtype=np.float16)
    conv1_bias = np.asarray(conv1_bias, dtype=np.float16)
    conv2_weight = np.asarray(conv2_weight, dtype=np.float16)
    conv2_bias = np.asarray(conv2_bias, dtype=np.float16)
    if conv1_weight.shape != (1024, 257, 5):
        raise ValueError(f"conv1_weight must be [1024,257,5], got {conv1_weight.shape}")
    if conv1_bias.shape != (1024,) or conv2_bias.shape != (1024,):
        raise ValueError("biases must be [1024]")
    if conv2_weight.shape != (1024, 1024, 5):
        raise ValueError(f"conv2_weight must be [1024,1024,5], got {conv2_weight.shape}")

    packed_conv1 = np.pad(
        conv1_weight.transpose(1, 2, 0).reshape(1285, 1024),
        ((0, 11), (0, 0)),
    )
    initializers = [
        _initializer("conv1_weight", packed_conv1),
        _initializer("conv1_bias", conv1_bias),
        _initializer("conv2_weight", conv2_weight),
        _initializer("conv2_bias", conv2_bias),
    ]
    nodes, _ = _spectrum_nodes(initializers)
    nodes.extend(_window_nodes(initializers))
    nodes.extend([
        helper.make_node(
            "TFNetSpectralConvFrontV2",
            ["windows_padded", "conv1_weight"],
            ["conv1_linear_padded"],
            name="tfnet_spectral_matmul_relu_v2",
            domain="customize",
        ),
        helper.make_node("Add", ["conv1_linear_padded", "conv1_bias"], ["conv1_biased_padded"]),
        helper.make_node("Relu", ["conv1_biased_padded"], ["conv1_relu_padded"]),
        helper.make_node(
            "Slice",
            ["conv1_relu_padded", "slice_start", "slice_end", "slice_axes"],
            ["conv1_flat"],
        ),
        helper.make_node("Transpose", ["conv1_flat"], ["conv1_relu"], perm=[0, 2, 1]),
        helper.make_node("MaxPool", ["conv1_relu"], ["pool1"], kernel_shape=[2], strides=[2]),
        helper.make_node(
            "Conv",
            ["pool1", "conv2_weight", "conv2_bias"],
            ["conv2_linear"],
            kernel_shape=[5], strides=[1], pads=[0, 0], dilations=[1],
        ),
        helper.make_node("Relu", ["conv2_linear"], ["conv2_relu"]),
        helper.make_node("MaxPool", ["conv2_relu"], ["output"], kernel_shape=[2], strides=[2]),
    ])
    initializers.extend([
        _initializer("slice_start", np.asarray([0, 0, 0], dtype=np.int64)),
        _initializer("slice_end", np.asarray([1, 60, 1024], dtype=np.int64)),
        _initializer("slice_axes", np.asarray([0, 1, 2], dtype=np.int64)),
    ])
    model = helper.make_model(
        helper.make_graph(
            nodes,
            "tfnet_spectral_front_v2_custom",
            [_value("features", FEATURES_SHAPE)],
            [_value("output", OUTPUT_SHAPE)],
            initializer=initializers,
        ),
        producer_name="signversion2",
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("customize", 1)],
    )
    model.ir_version = 8
    onnx.checker.check_model(model)
    output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, output)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--vocabulary-size", type=int, default=3516)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.checkpoint is None:
        weights = synthetic_weights()
    else:
        from scripts.export_tfnet_spectral_conv_v2_onnx import load_folded_weights

        weights = load_folded_weights(args.checkpoint, args.vocabulary_size)
    build_model(args.output, *weights)
    print(args.output)


if __name__ == "__main__":
    main()
