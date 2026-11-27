#!/usr/bin/env python3
"""Prepare an ATC 8.0-only derivative and NPU MatMul equivalence probes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import onnx
from onnx import TensorProto, defs, helper


ROOT = Path(__file__).resolve().parents[1]
PORTABLE_MODEL = ROOT / "npu_models" / "corrected_20261007" / "tfnet_temporal_spectral_v2_custom.onnx"
ATC8_MODEL = ROOT / "npu_models" / "corrected_20261007" / "tfnet_temporal_spectral_v2_custom_atc8.onnx"
FRONT_V2_OP = "TFNetSpectralConvFrontV2"
PORTABLE_DOMAIN = "customize"
ATC8_OPSET = 17
FRONT_INPUT_SHAPES = ((1, 64, 1296), (1296, 1024))
FRONT_OUTPUT_SHAPE = (1, 64, 1024)


def register_front_v2_schema() -> None:
    """Register the default-domain schema required by ONNX checker, once."""
    try:
        defs.get_schema(FRONT_V2_OP, ATC8_OPSET, "")
        return
    except defs.SchemaError:
        pass

    input_parameters = [
        defs.OpSchema.FormalParameter("windows", "T"),
        defs.OpSchema.FormalParameter("weight", "T"),
    ]
    output_parameters = [defs.OpSchema.FormalParameter("output", "T")]
    schema = defs.OpSchema(
        FRONT_V2_OP,
        "",
        ATC8_OPSET,
        "TFNet front-v2 matrix product implemented by the registered Ascend C operator.",
        inputs=input_parameters,
        outputs=output_parameters,
        type_constraints=[("T", ["tensor(float16)"], "float16 only")],
    )
    defs.register_schema(schema)


def prepare_atc8_model_proto(source: onnx.ModelProto) -> onnx.ModelProto:
    """Return an ATC8 derivative without mutating the portable source model."""
    prepared = onnx.ModelProto()
    prepared.CopyFrom(source)

    default_opsets = [item for item in prepared.opset_import if item.domain == ""]
    portable_opsets = [item for item in prepared.opset_import if item.domain == PORTABLE_DOMAIN]
    unexpected_opsets = [item.domain for item in prepared.opset_import if item.domain not in ("", PORTABLE_DOMAIN)]
    if len(default_opsets) != 1 or default_opsets[0].version != ATC8_OPSET:
        raise ValueError("ATC8 conversion requires exactly one default-domain opset 17 import")
    if len(portable_opsets) != 1 or portable_opsets[0].version != 1:
        raise ValueError("portable graph must contain exactly one customize opset 1 import")
    if unexpected_opsets:
        raise ValueError(f"unsupported non-default opset imports: {unexpected_opsets}")

    front_nodes = [
        node
        for node in prepared.graph.node
        if node.op_type == FRONT_V2_OP and node.domain == PORTABLE_DOMAIN
    ]
    if len(front_nodes) != 1:
        raise ValueError(f"expected exactly one {FRONT_V2_OP} node in {PORTABLE_DOMAIN!r}")

    for node in prepared.graph.node:
        if node.domain == PORTABLE_DOMAIN:
            if node.op_type != FRONT_V2_OP:
                raise ValueError(f"unsupported node in {PORTABLE_DOMAIN!r}: {node.op_type}")
            node.domain = ""
        elif node.domain:
            raise ValueError(f"unsupported non-default node domain: {node.domain}")

    retained_opsets = [item for item in prepared.opset_import if item.domain == ""]
    del prepared.opset_import[:]
    prepared.opset_import.extend(retained_opsets)

    register_front_v2_schema()
    onnx.checker.check_model(prepared)
    return prepared


def prepare_atc8_model(input_path: Path, output_path: Path) -> onnx.ModelProto:
    input_path = Path(input_path)
    output_path = Path(output_path)
    if input_path.resolve() == output_path.resolve():
        raise ValueError("ATC8 conversion must write a derivative, not overwrite the portable model")
    prepared = prepare_atc8_model_proto(onnx.load(input_path))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save_model(prepared, output_path)
    return prepared


def convert_model(input_path: Path, output_path: Path) -> onnx.ModelProto:
    """Public name used by tests and deployment helpers."""

    return prepare_atc8_model(input_path, output_path)


def _probe_model(node: onnx.NodeProto, name: str) -> onnx.ModelProto:
    graph = helper.make_graph(
        [node],
        name,
        [
            helper.make_tensor_value_info("windows", TensorProto.FLOAT16, list(FRONT_INPUT_SHAPES[0])),
            helper.make_tensor_value_info("weight", TensorProto.FLOAT16, list(FRONT_INPUT_SHAPES[1])),
        ],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT16, list(FRONT_OUTPUT_SHAPE))],
    )
    model = helper.make_model(
        graph,
        producer_name="tfnet-custom-atc8-probe",
        opset_imports=[helper.make_opsetid("", ATC8_OPSET)],
    )
    # ONNX opset 17 uses IR 8; pin it for the CANN 8.0 parser.
    model.ir_version = 8
    return model


def write_matmul_equivalence_probes(output_directory: Path) -> dict[str, Path]:
    """Write the custom-op and standard ONNX MatMul models used on the board."""
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    register_front_v2_schema()

    custom_path = output_directory / "tfnet_front_v2_custom_probe.onnx"
    matmul_path = output_directory / "tfnet_front_v2_standard_matmul_probe.onnx"
    manifest_path = output_directory / "tfnet_front_v2_equivalence_probe.json"
    custom_model = _probe_model(
        helper.make_node(FRONT_V2_OP, ["windows", "weight"], ["output"], domain=""),
        "tfnet_front_v2_custom_probe",
    )
    matmul_model = _probe_model(
        helper.make_node("MatMul", ["windows", "weight"], ["output"]),
        "tfnet_front_v2_standard_matmul_probe",
    )
    onnx.checker.check_model(custom_model)
    onnx.checker.check_model(matmul_model)
    onnx.save_model(custom_model, custom_path)
    onnx.save_model(matmul_model, matmul_path)

    manifest = {
        "custom_model": custom_path.name,
        "standard_model": matmul_path.name,
        "opset": ATC8_OPSET,
        "custom_node": {"op_type": FRONT_V2_OP, "domain": ""},
        "standard_node": {"op_type": "MatMul", "domain": ""},
        "windows_shape": list(FRONT_INPUT_SHAPES[0]),
        "weight_shape": list(FRONT_INPUT_SHAPES[1]),
        "output_shape": list(FRONT_OUTPUT_SHAPE),
        "input_dtype": "float16",
        "output_dtype": "float16",
        "board_input_recipe": "numpy.random.default_rng(20261007).normal(0, 0.02, shape).astype(numpy.float16)",
        "comparison": {"rtol": 0.02, "atol": 0.02, "require_finite": True, "require_nonzero": True},
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return {"custom": custom_path, "matmul": matmul_path, "manifest": manifest_path}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-model", type=Path, default=PORTABLE_MODEL)
    parser.add_argument("--output-model", type=Path, default=ATC8_MODEL)
    parser.add_argument("--probe-dir", type=Path, default=ROOT / "reports" / "npu_models")
    args = parser.parse_args()

    prepared = prepare_atc8_model(args.input_model, args.output_model)
    probes = write_matmul_equivalence_probes(args.probe_dir)
    print(
        json.dumps(
            {
                "atc8_model": str(args.output_model),
                "opsets": [{"domain": item.domain, "version": item.version} for item in prepared.opset_import],
                "front_v2_nodes": sum(node.op_type == FRONT_V2_OP for node in prepared.graph.node),
                "probe_artifacts": {name: str(path) for name, path in probes.items()},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
