#!/usr/bin/env python3
"""Create the fixed-shape ONNX graph used for custom-op smoke testing."""

from __future__ import annotations

import argparse
from pathlib import Path

import onnx
from onnx import TensorProto, helper


def build_model(output: Path) -> None:
    inputs = [
        helper.make_tensor_value_info("features", TensorProto.FLOAT16, [1, 512, 64]),
        helper.make_tensor_value_info("conv1_weight", TensorProto.FLOAT16, [1024, 257, 5]),
        helper.make_tensor_value_info("conv1_bias", TensorProto.FLOAT16, [1024]),
        helper.make_tensor_value_info("conv2_weight", TensorProto.FLOAT16, [1024, 1024, 5]),
        helper.make_tensor_value_info("conv2_bias", TensorProto.FLOAT16, [1024]),
    ]
    output_info = helper.make_tensor_value_info(
        "output", TensorProto.FLOAT16, [1, 1024, 13]
    )
    node = helper.make_node(
        "TFNetSpectralConv",
        [item.name for item in inputs],
        [output_info.name],
        name="tfnet_spectral_conv_smoke",
    )
    graph = helper.make_graph(
        [node],
        "tfnet_spectral_conv_smoke",
        inputs,
        [output_info],
    )
    model = helper.make_model(
        graph,
        producer_name="signversion2",
        opset_imports=[helper.make_opsetid("", 11)],
    )
    model.ir_version = 8
    # The standard ONNX checker intentionally does not know this project's
    # registered custom domain-less operator. ATC validates it after loading
    # the installed custom-op package.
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
