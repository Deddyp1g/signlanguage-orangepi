"""Print a compact ONNX signature and operator inventory for TTS conversion."""

from __future__ import annotations

import argparse
from pathlib import Path

import onnx


def _shape(value):
    dims = []
    for dim in value.type.tensor_type.shape.dim:
        dims.append(dim.dim_value if dim.dim_value else (dim.dim_param or "?"))
    return dims


def inspect(path: Path) -> dict:
    model = onnx.load(str(path), load_external_data=False)
    ops: dict[str, int] = {}
    for node in model.graph.node:
        ops[node.op_type] = ops.get(node.op_type, 0) + 1
    return {
        "path": str(path),
        "ir_version": model.ir_version,
        "opset": [(item.domain, item.version) for item in model.opset_import],
        "inputs": [{"name": x.name, "elem_type": x.type.tensor_type.elem_type, "shape": _shape(x)} for x in model.graph.input],
        "outputs": [{"name": x.name, "elem_type": x.type.tensor_type.elem_type, "shape": _shape(x)} for x in model.graph.output],
        "node_count": len(model.graph.node),
        "ops": dict(sorted(ops.items())),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    import json

    print(json.dumps(inspect(args.path.resolve()), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
