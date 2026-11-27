#!/usr/bin/env python3
"""Export the fixed-shape TFNET spectral front-end V2.

V2 is the graph-level reference for the next Ascend C implementation.  It
keeps the spectral magnitude and convolution math exact, but exposes the
convolutions as packed matrix multiplies over static im2col windows:

    [1,512,64] -> DFT magnitude -> im2col/MatMul -> ReLU/Pool
                -> im2col/MatMul -> ReLU/Pool -> [1,1024,13]

The ``v2`` graph has one input and stores folded, batch-normalisation-fused
weights as initializers.  ``baseline`` keeps the five weight inputs, while
``baseline-static`` stores the same weights and uses ordinary Conv/MaxPool
operators for a fair standard-operator comparison.  No inference is run by
this exporter; it only constructs and validates the ONNX graph.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


FEATURES_SHAPE = (1, 512, 64)
OUTPUT_SHAPE = (1, 1024, 13)
PACKED_CONV1_SHAPE = (1, 1296, 1024)  # 257 * 5 by 1024
PACKED_CONV2_SHAPE = (1, 5120, 1024)  # 1024 * 5 by 1024
SPECTRUM_SHAPE = (1, 257, 64)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _value(name: str, shape: Iterable[int], dtype: int = TensorProto.FLOAT16):
    return helper.make_tensor_value_info(name, dtype, list(shape))


def _initializer(name: str, value: np.ndarray | Iterable[int]) -> onnx.TensorProto:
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


def _window_indices(length: int, kernel: int) -> np.ndarray:
    return np.arange(length, dtype=np.int64)[:, None] + np.arange(kernel, dtype=np.int64)[None, :]


def _spectrum_nodes(
    inputs: list[onnx.ValueInfoProto],
    initializers: list[onnx.TensorProto],
) -> tuple[list[onnx.NodeProto], str]:
    cosine, sine = _dft_basis()
    initializers.extend(
        [
            _initializer("dft_cosine", cosine),
            _initializer("dft_sine", sine),
            _initializer("dft_scale", np.asarray(1.0 / 512.0, dtype=np.float16)),
        ]
    )
    nodes = [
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
    ]
    return nodes, "spectrum"


def _matmul_conv_nodes(
    input_name: str,
    output_name: str,
    weight_name: str,
    bias_name: str,
    *,
    input_channels: int,
    input_time: int,
    kernel: int,
    output_channels: int,
    prefix: str,
    initializers: list[onnx.TensorProto],
    padded_k: int | None = None,
) -> list[onnx.NodeProto]:
    output_time = input_time - kernel + 1
    raw_k = input_channels * kernel
    padded_k = padded_k or raw_k
    if padded_k < raw_k:
        raise ValueError("padded_k cannot be smaller than the convolution window")
    indices_name = f"{prefix}_indices"
    shape_name = f"{prefix}_window_shape"
    transpose_name = f"{prefix}_windows_time_major"
    flat_raw_name = f"{prefix}_windows_flat_raw"
    flat_name = f"{prefix}_windows_flat"
    matmul_name = f"{prefix}_matmul"
    add_name = f"{prefix}_bias_add"
    initializers.extend(
        [
            _initializer(indices_name, _window_indices(output_time, kernel)),
            _initializer(shape_name, np.asarray([1, output_time, raw_k], dtype=np.int64)),
        ]
    )
    nodes = [
        helper.make_node("Gather", [input_name, indices_name], [f"{prefix}_gather"], axis=2),
        helper.make_node(
            "Transpose",
            [f"{prefix}_gather"],
            [transpose_name],
            perm=[0, 2, 1, 3],
        ),
        helper.make_node("Reshape", [transpose_name, shape_name], [flat_raw_name]),
    ]
    if padded_k != raw_k:
        pad_name = f"{prefix}_pads"
        zero_name = f"{prefix}_pad_zero"
        initializers.extend([
            _initializer(pad_name, np.asarray([0, 0, 0, 0, 0, padded_k - raw_k], dtype=np.int64)),
            _initializer(zero_name, np.asarray(0.0, dtype=np.float16)),
        ])
        nodes.append(helper.make_node("Pad", [flat_raw_name, pad_name, zero_name], [flat_name], mode="constant"))
    else:
        nodes.append(helper.make_node("Identity", [flat_raw_name], [flat_name]))
    nodes.extend([
        helper.make_node("MatMul", [flat_name, weight_name], [matmul_name]),
        helper.make_node("Add", [matmul_name, bias_name], [add_name]),
        helper.make_node("Relu", [add_name], [output_name]),
    ])
    return nodes


def _pool_nodes(input_name: str, output_name: str, channels: int, time: int, prefix: str,
                initializers: list[onnx.TensorProto]) -> list[onnx.NodeProto]:
    if time % 2:
        raise ValueError("fixed pooling input time must be even")
    shape_name = f"{prefix}_shape"
    axes_name = f"{prefix}_axes"
    initializers.extend(
        [
            _initializer(shape_name, np.asarray([1, channels, time // 2, 2], dtype=np.int64)),
            _initializer(axes_name, np.asarray([3], dtype=np.int64)),
        ]
    )
    return [
        helper.make_node("Transpose", [input_name], [f"{prefix}_channel_major"], perm=[0, 2, 1]),
        helper.make_node("Reshape", [f"{prefix}_channel_major", shape_name], [f"{prefix}_reshaped"]),
        helper.make_node("ReduceMax", [f"{prefix}_reshaped"], [output_name], axes=[3], keepdims=0),
    ]


def _make_model(inputs, outputs, nodes, initializers, name: str) -> onnx.ModelProto:
    graph = helper.make_graph(nodes, name, inputs, outputs, initializer=initializers)
    model = helper.make_model(
        graph,
        producer_name="signversion2",
        opset_imports=[helper.make_opsetid("", 17)],
    )
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model


def build_v2_model(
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

    initializers: list[onnx.TensorProto] = [
        _initializer("conv1_weight_packed", np.pad(
            conv1_weight.transpose(1, 2, 0).reshape(257 * 5, 1024),
            ((0, 1296 - 257 * 5), (0, 0)),
        )),
        _initializer("conv1_bias_fused", conv1_bias),
        _initializer("conv2_weight_packed", conv2_weight.transpose(1, 2, 0).reshape(1024 * 5, 1024)),
        _initializer("conv2_bias_fused", conv2_bias),
    ]
    nodes, spectrum = _spectrum_nodes([], initializers)
    nodes.extend(
        _matmul_conv_nodes(
            spectrum,
            "conv1_relu",
            "conv1_weight_packed",
            "conv1_bias_fused",
            input_channels=257,
            input_time=64,
            kernel=5,
            output_channels=1024,
            prefix="conv1",
            initializers=initializers,
            padded_k=1296,
        )
    )
    nodes.extend(_pool_nodes("conv1_relu", "pool1", 1024, 60, "pool1", initializers))
    nodes.extend(
        _matmul_conv_nodes(
            "pool1",
            "conv2_relu",
            "conv2_weight_packed",
            "conv2_bias_fused",
            input_channels=1024,
            input_time=30,
            kernel=5,
            output_channels=1024,
            prefix="conv2",
            initializers=initializers,
        )
    )
    nodes.extend(_pool_nodes("conv2_relu", "output", 1024, 26, "pool2", initializers))
    model = _make_model(
        [_value("features", FEATURES_SHAPE)],
        [_value("output", OUTPUT_SHAPE)],
        nodes,
        initializers,
        "tfnet_spectral_conv_v2",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, output)


def build_baseline_model(output: Path) -> None:
    """Build a standard five-input graph with the same static math."""
    inputs = [
        _value("features", FEATURES_SHAPE),
        _value("conv1_weight", (1024, 257, 5)),
        _value("conv1_bias", (1024,)),
        _value("conv2_weight", (1024, 1024, 5)),
        _value("conv2_bias", (1024,)),
    ]
    initializers: list[onnx.TensorProto] = []
    nodes, spectrum = _spectrum_nodes(inputs, initializers)
    # The baseline also uses standard MatMul/Reshape nodes so it has exactly
    # the same arithmetic contract while remaining a non-custom graph.
    for input_name, output_name, weight_name, bias_name, channels, time, kernel, prefix in [
        (spectrum, "conv1_relu", "conv1_weight", "conv1_bias", 257, 64, 5, "conv1"),
        ("pool1", "conv2_relu", "conv2_weight", "conv2_bias", 1024, 30, 5, "conv2"),
    ]:
        raw_weight_name = f"{prefix}_weight_raw"
        raw_weight_shape = [1024, channels, kernel]
        weight_shape_name = f"{prefix}_weight_shape"
        weight_transpose_name = f"{prefix}_weight_transposed"
        initializers.append(_initializer(weight_shape_name, np.asarray([channels * kernel, 1024], dtype=np.int64)))
        nodes.extend([
            helper.make_node("Transpose", [weight_name], [weight_transpose_name], perm=[1, 2, 0]),
            helper.make_node("Reshape", [weight_transpose_name, weight_shape_name], [raw_weight_name]),
        ])
        if prefix == "conv1":
            padded_weight_name = "conv1_weight_padded"
            initializers.extend([
                _initializer("conv1_weight_pads", np.asarray([0, 11, 0, 0], dtype=np.int64)),
                _initializer("conv1_weight_pad_zero", np.asarray(0.0, dtype=np.float16)),
            ])
            nodes.append(helper.make_node("Pad", [raw_weight_name, "conv1_weight_pads", "conv1_weight_pad_zero"], [padded_weight_name], mode="constant"))
            matmul_weight_name = padded_weight_name
        else:
            matmul_weight_name = raw_weight_name
        nodes.extend(_matmul_conv_nodes(input_name, output_name, matmul_weight_name, bias_name,
                                        input_channels=channels, input_time=time,
                                        kernel=kernel, output_channels=1024,
                                        prefix=prefix, initializers=initializers,
                                        padded_k=1296 if prefix == "conv1" else None))
        if prefix == "conv1":
            nodes.extend(_pool_nodes(output_name, "pool1", 1024, 60, "pool1", initializers))
        else:
            nodes.extend(_pool_nodes(output_name, "output", 1024, 26, "pool2", initializers))
    model = _make_model(inputs, [_value("output", OUTPUT_SHAPE)], nodes, initializers,
                        "tfnet_spectral_conv_standard_matmul_baseline")
    output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, output)


def build_standard_static_model(
    output: Path,
    conv1_weight: np.ndarray,
    conv1_bias: np.ndarray,
    conv2_weight: np.ndarray,
    conv2_bias: np.ndarray,
) -> None:
    """Build a single-input standard-operator comparison graph.

    This graph deliberately keeps the same folded weights and DFT basis as
    ``build_v2_model`` but expresses the two temporal stages with ordinary
    Conv/MaxPool operators.  It is the fair execution baseline for board-side
    measurements: there are no runtime weight inputs, so host-to-device
    weight-transfer cost cannot be mixed into the operator timing.
    """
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

    initializers: list[onnx.TensorProto] = [
        _initializer("conv1_weight", conv1_weight),
        _initializer("conv1_bias", conv1_bias),
        _initializer("conv2_weight", conv2_weight),
        _initializer("conv2_bias", conv2_bias),
    ]
    nodes, spectrum = _spectrum_nodes([], initializers)
    nodes.extend([
        helper.make_node(
            "Conv",
            [spectrum, "conv1_weight", "conv1_bias"],
            ["conv1_linear"],
            kernel_shape=[5],
            strides=[1],
            pads=[0, 0],
            dilations=[1],
            group=1,
        ),
        helper.make_node("Relu", ["conv1_linear"], ["conv1_relu"]),
        helper.make_node(
            "MaxPool",
            ["conv1_relu"],
            ["pool1"],
            kernel_shape=[2],
            strides=[2],
            pads=[0, 0],
            dilations=[1],
        ),
        helper.make_node(
            "Conv",
            ["pool1", "conv2_weight", "conv2_bias"],
            ["conv2_linear"],
            kernel_shape=[5],
            strides=[1],
            pads=[0, 0],
            dilations=[1],
            group=1,
        ),
        helper.make_node("Relu", ["conv2_linear"], ["conv2_relu"]),
        helper.make_node(
            "MaxPool",
            ["conv2_relu"],
            ["output"],
            kernel_shape=[2],
            strides=[2],
            pads=[0, 0],
            dilations=[1],
        ),
    ])
    model = _make_model(
        [_value("features", FEATURES_SHAPE)],
        [_value("output", OUTPUT_SHAPE)],
        nodes,
        initializers,
        "tfnet_spectral_conv_standard_static",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, output)


def _fold_batch_norm(conv, bn):
    import torch

    weight = conv.weight.detach().cpu().float()
    bias = conv.bias.detach().cpu().float() if conv.bias is not None else torch.zeros(weight.shape[0])
    scale = bn.weight.detach().cpu().float() / torch.sqrt(bn.running_var.detach().cpu().float() + bn.eps)
    folded_weight = weight * scale.reshape(-1, 1, 1)
    folded_bias = (bias - bn.running_mean.detach().cpu().float()) * scale + bn.bias.detach().cpu().float()
    return folded_weight.numpy(), folded_bias.numpy()


def load_folded_weights(checkpoint: Path, vocabulary_size: int = 3516):
    import torch
    from TFNET.Net import moduleNet
    from scripts.tfnet_operator_reference import fold_real_spectrum_conv_weight

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = state.get("moduleNet_state_dict", state)
    model = moduleNet(1024, vocabulary_size, "TFNet", torch.device("cpu"), "CE-CSL", True)
    model.load_state_dict(state)
    model.eval()
    first = list(model.conv1d1.temporal_conv.children())
    second = list(model.conv1d.temporal_conv.children())
    conv1_weight, conv1_bias = _fold_batch_norm(first[0], first[1])
    conv1_weight = fold_real_spectrum_conv_weight(torch.from_numpy(conv1_weight)).numpy()
    conv2_weight, conv2_bias = _fold_batch_norm(first[4], first[5])
    return conv1_weight, conv1_bias, conv2_weight, conv2_bias


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("v2", "baseline", "baseline-static"), default="v2")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--vocabulary-size", type=int, default=3516)
    args = parser.parse_args()
    if args.mode == "baseline":
        build_baseline_model(args.output)
    else:
        if args.checkpoint is None:
            parser.error("--checkpoint is required for --mode v2 or --mode baseline-static")
        weights = load_folded_weights(args.checkpoint, args.vocabulary_size)
        if args.mode == "baseline-static":
            build_standard_static_model(args.output, *weights)
        else:
            build_v2_model(args.output, *weights)
    print(args.output)


if __name__ == "__main__":
    main()
