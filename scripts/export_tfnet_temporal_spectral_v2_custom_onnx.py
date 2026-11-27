#!/usr/bin/env python3
"""Export the spectral TFNET branch with the V2 custom front-end.

The ``TFNetSpectralConvFrontV2`` custom operator replaces the fixed spectral temporal-convolution front
end.  The learned two-layer bidirectional LSTM remains a standard ONNX tail,
so the result keeps the existing ``spectral_encoded[1,13,1024]`` interface
used by the normal/fusion segmented deployment.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, helper
import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FRAME_FEATURE_SHAPE = (1, 512, 64)
OUTPUT_SHAPE = (1, 13, 1024)
output_shape = OUTPUT_SHAPE


def _rename_graph_fragment(model: onnx.ModelProto, prefix: str, input_name: str):
    mapping = {}
    for value in list(model.graph.input) + list(model.graph.output) + list(model.graph.value_info):
        mapping[value.name] = f"{prefix}{value.name}"
    for initializer in model.graph.initializer:
        mapping[initializer.name] = f"{prefix}{initializer.name}"
    for node in model.graph.node:
        for value in list(node.input) + list(node.output):
            if value and value not in mapping:
                mapping[value] = f"{prefix}{value}"
    mapping[next(iter(model.graph.input)).name] = input_name
    nodes = []
    for source in model.graph.node:
        node = onnx.NodeProto()
        node.CopyFrom(source)
        node.input[:] = [mapping.get(item, item) for item in node.input]
        node.output[:] = [mapping.get(item, item) for item in node.output]
        nodes.append(node)
    initializers = []
    for source in model.graph.initializer:
        initializer = onnx.TensorProto()
        initializer.CopyFrom(source)
        initializer.name = mapping[initializer.name]
        initializers.append(initializer)
    output_name = mapping[model.graph.output[0].name]
    return nodes, initializers, output_name


def _export_lstm_tail(rnn: torch.nn.LSTM, output: Path, input_name: str):
    with tempfile.TemporaryDirectory(prefix="tfnet_lstm_export_", dir=str(output.parent)) as temp_dir:
        fragment_path = Path(temp_dir) / "lstm.onnx"
        dummy = torch.zeros((13, 1, 1024), dtype=torch.float32)
        torch.onnx.export(
            rnn.eval(),
            dummy,
            str(fragment_path),
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            input_names=["sequence"],
            output_names=["encoded_sequence"],
            dynamic_axes=None,
            dynamo=False,
        )
        fragment = onnx.load(fragment_path)
        return _rename_graph_fragment(fragment, "spectral_lstm_", input_name)


def _build_base_front(output: Path, weights: tuple[np.ndarray, ...]) -> onnx.ModelProto:
    from scripts.export_tfnet_spectral_front_v2_custom_onnx import build_model

    build_model(output, *weights)
    return onnx.load(output)


def build_spectral_model(output: Path, weights: tuple[np.ndarray, ...], rnn: torch.nn.LSTM) -> None:
    base = _build_base_front(output, weights)
    base.graph.input[0].name = "frame_features"
    base.graph.input[0].type.tensor_type.elem_type = TensorProto.FLOAT
    base.graph.node.insert(
        0,
        helper.make_node(
            "Cast",
            ["frame_features"],
            ["features_fp16"],
            to=TensorProto.FLOAT16,
        ),
    )
    base.graph.output[0].name = "front_features"
    for node in base.graph.node:
        for index, name in enumerate(node.input):
            if name == "features":
                node.input[index] = "features_fp16"
        for index, name in enumerate(node.output):
            if name == "output":
                node.output[index] = "front_features"

    base.graph.node.extend([
        helper.make_node(
            "Cast",
            ["front_features"],
            ["front_features_fp32"],
            to=TensorProto.FLOAT,
        ),
        helper.make_node("Transpose", ["front_features_fp32"], ["spectral_sequence"], perm=[2, 0, 1]),
    ])
    lstm_nodes, lstm_initializers, encoded_name = _export_lstm_tail(
        rnn, output, "spectral_sequence"
    )
    base.graph.node.extend(lstm_nodes)
    base.graph.node.extend([
        helper.make_node("Transpose", [encoded_name], ["spectral_encoded"], perm=[1, 0, 2]),
    ])
    base.graph.initializer.extend(lstm_initializers)
    base.graph.output[0].CopyFrom(
        helper.make_tensor_value_info("spectral_encoded", TensorProto.FLOAT, list(OUTPUT_SHAPE))
    )
    onnx.checker.check_model(base)
    output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(base, output)


def build_synthetic_model(output: Path) -> None:
    from scripts.export_tfnet_spectral_front_v2_custom_onnx import synthetic_weights

    rnn = torch.nn.LSTM(1024, 512, num_layers=2, bidirectional=True).eval()
    build_spectral_model(output, synthetic_weights(), rnn)


def build_from_checkpoint(checkpoint: Path, output: Path, vocabulary_size: int) -> None:
    from TFNET.Net import moduleNet
    from scripts.export_tfnet_spectral_conv_v2_onnx import load_folded_weights

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = state.get("moduleNet_state_dict", state)
    model = moduleNet(1024, vocabulary_size, "TFNet", torch.device("cpu"), "CE-CSL", True)
    model.load_state_dict(state)
    model.eval()
    weights = load_folded_weights(checkpoint, vocabulary_size)
    build_spectral_model(output, weights, model.temporal_model1.rnn)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--vocabulary-size", type=int, default=3516)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.checkpoint is None:
        build_synthetic_model(args.output)
    else:
        build_from_checkpoint(args.checkpoint, args.output, args.vocabulary_size)
    print(args.output)


if __name__ == "__main__":
    main()
