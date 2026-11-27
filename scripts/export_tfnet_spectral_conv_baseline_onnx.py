#!/usr/bin/env python3
"""Export the standard-ONNX baseline for the fused TFNET spectral operator.

The graph has the same five-input/fixed-shape contract as ``TFNetSpectralConv``
but expands the work into ordinary ONNX nodes: real DFT projection, magnitude,
two Conv/Relu/MaxPool stages.  This is the control model for the board-side
performance comparison; it deliberately contains no custom operator.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


FEATURES_SHAPE = (1, 512, 64)
OUTPUT_SHAPE = (1, 1024, 13)
SPECTRUM_SHAPE = (1, 257, 64)


def _value(name: str, shape: tuple[int, ...]):
    return helper.make_tensor_value_info(name, TensorProto.FLOAT16, list(shape))


def _constant(name: str, value: np.ndarray):
    return numpy_helper.from_array(np.ascontiguousarray(value.astype(np.float16)), name=name)


def _dft_basis() -> tuple[np.ndarray, np.ndarray]:
    n = np.arange(512, dtype=np.float64)
    k = np.arange(257, dtype=np.float64)[:, None]
    angle = 2.0 * math.pi * k * n[None, :] / 512.0
    return angle.T.astype(np.float16), (-angle).T.astype(np.float16)


def build_model(output: Path) -> None:
    cosine, sine = _dft_basis()
    graph_inputs = [
        _value("features", FEATURES_SHAPE),
        _value("conv1_weight", (1024, 257, 5)),
        _value("conv1_bias", (1024,)),
        _value("conv2_weight", (1024, 1024, 5)),
        _value("conv2_bias", (1024,)),
    ]
    graph_outputs = [_value("output", OUTPUT_SHAPE)]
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
        helper.make_node(
            "Conv",
            ["spectrum", "conv1_weight", "conv1_bias"],
            ["conv1"],
            kernel_shape=[5],
            pads=[0, 0],
            strides=[1],
            dilations=[1],
        ),
        helper.make_node("Relu", ["conv1"], ["relu1"]),
        helper.make_node("MaxPool", ["relu1"], ["pool1"], kernel_shape=[2], strides=[2]),
        helper.make_node(
            "Conv",
            ["pool1", "conv2_weight", "conv2_bias"],
            ["conv2"],
            kernel_shape=[5],
            pads=[0, 0],
            strides=[1],
            dilations=[1],
        ),
        helper.make_node("Relu", ["conv2"], ["relu2"]),
        helper.make_node("MaxPool", ["relu2"], ["output"], kernel_shape=[2], strides=[2]),
    ]
    graph = helper.make_graph(
        nodes,
        "tfnet_spectral_conv_standard_baseline",
        graph_inputs,
        graph_outputs,
        initializer=[
            _constant("dft_cosine", cosine),
            _constant("dft_sine", sine),
            _constant("dft_scale", np.array(1.0 / 512.0, dtype=np.float16)),
        ],
    )
    model = helper.make_model(
        graph,
        producer_name="signversion2",
        opset_imports=[helper.make_opsetid("", 11)],
    )
    model.ir_version = 8
    onnx.checker.check_model(model)
    output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, output)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build_model(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
