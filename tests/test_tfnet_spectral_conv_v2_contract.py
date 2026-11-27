import json
import importlib.util
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_v2_export_contract_declares_static_single_input_graph():
    source = (ROOT / "scripts" / "export_tfnet_spectral_conv_v2_onnx.py").read_text(encoding="utf-8")
    assert "FEATURES_SHAPE = (1, 512, 64)" in source
    assert "OUTPUT_SHAPE = (1, 1024, 13)" in source
    assert "PACKED_CONV1_SHAPE = (1, 1296, 1024)" in source
    assert "PACKED_CONV2_SHAPE = (1, 5120, 1024)" in source
    assert "_value(\"features\", FEATURES_SHAPE)" in source
    assert "_value(\"output\", OUTPUT_SHAPE)" in source
    assert "dynamic" not in source.lower()


def test_v2_uses_packed_matmul_path_and_keeps_baseline_mode():
    source = (ROOT / "scripts" / "export_tfnet_spectral_conv_v2_onnx.py").read_text(encoding="utf-8")
    assert 'helper.make_node("MatMul"' in source
    assert 'helper.make_node("Gather"' in source
    assert 'padded_k=1296' in source
    assert "--mode" in source
    assert "baseline" in source
    assert "v2" in source


def test_v2_op_metadata_is_explicitly_versioned():
    metadata = ROOT / "scripts" / "tfnet_spectral_conv_v2_opinfo.json"
    value = json.loads(metadata.read_text(encoding="utf-8"))
    assert value[0]["op"] == "TFNetSpectralConvV2"
    assert value[0]["input_desc"] == [
        {"name": "features", "param_type": "required", "format": ["ND"], "type": ["float16"]}
    ]
    assert value[0]["output_desc"] == [
        {"name": "output", "param_type": "required", "format": ["ND"], "type": ["float16"]}
    ]


def test_v2_exporter_exposes_project_root_for_checkpoint_imports(monkeypatch):
    source = ROOT / "scripts" / "export_tfnet_spectral_conv_v2_onnx.py"
    monkeypatch.setattr(sys, "path", [item for item in sys.path if item != str(ROOT)])
    spec = importlib.util.spec_from_file_location("v2_exporter", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert str(ROOT) in sys.path


def test_static_baseline_has_standard_conv_pool_path_and_cli_mode():
    source = (ROOT / "scripts" / "export_tfnet_spectral_conv_v2_onnx.py").read_text(encoding="utf-8")
    assert "build_standard_static_model" in source
    assert 'choices=("v2", "baseline", "baseline-static")' in source
    assert '"Conv",' in source
    assert '"MaxPool",' in source
