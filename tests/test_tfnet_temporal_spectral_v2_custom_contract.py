from pathlib import Path

import onnx


ROOT = Path(__file__).resolve().parents[1]


def test_spectral_v2_custom_export_contract_is_documented():
    source = (ROOT / "scripts" / "export_tfnet_temporal_spectral_v2_custom_onnx.py").read_text(encoding="utf-8")
    assert "spectral_encoded" in source
    assert "TFNetSpectralConvFrontV2" in source
    assert "torch.onnx.export" in source
    assert "output_shape" in source


def test_spectral_v2_custom_graph_is_static_and_keeps_lstm_tail(tmp_path):
    module_path = ROOT / "scripts" / "export_tfnet_temporal_spectral_v2_custom_onnx.py"
    namespace = {"__file__": str(module_path), "__name__": "spectral_v2_test"}
    exec(compile(module_path.read_text(encoding="utf-8"), str(module_path), "exec"), namespace)
    output = tmp_path / "spectral_v2.onnx"
    namespace["build_synthetic_model"](output)

    model = onnx.load(output)
    onnx.checker.check_model(model)
    assert [item.name for item in model.graph.input] == ["frame_features"]
    assert [item.name for item in model.graph.output] == ["spectral_encoded"]
    assert model.graph.input[0].type.tensor_type.elem_type == onnx.TensorProto.FLOAT
    assert model.graph.output[0].type.tensor_type.elem_type == onnx.TensorProto.FLOAT
    assert [dim.dim_value for dim in model.graph.input[0].type.tensor_type.shape.dim] == [1, 512, 64]
    assert [dim.dim_value for dim in model.graph.output[0].type.tensor_type.shape.dim] == [1, 13, 1024]
    assert sum(node.op_type == "TFNetSpectralConvFrontV2" for node in model.graph.node) == 1
    assert sum(node.op_type == "LSTM" for node in model.graph.node) == 2
    assert sum(node.op_type == "Cast" for node in model.graph.node) >= 2
