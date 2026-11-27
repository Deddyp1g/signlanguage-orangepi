from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_baseline_exporter_keeps_the_custom_op_input_contract():
    source = (ROOT / "scripts" / "export_tfnet_spectral_conv_baseline_onnx.py").read_text(
        encoding="utf-8"
    )
    for name in ("features", "conv1_weight", "conv1_bias", "conv2_weight", "conv2_bias"):
        assert name in source
    assert 'make_node("TFNetSpectralConv"' not in source
    assert "onnx.save" in source


def test_baseline_graph_declares_fixed_output_shape():
    source = (ROOT / "scripts" / "export_tfnet_spectral_conv_baseline_onnx.py").read_text(
        encoding="utf-8"
    )
    assert "(1, 512, 64)" in source
    assert "(1, 1024, 13)" in source
    assert "helper.make_graph" in source


def test_baseline_conv_nodes_declare_atc_required_attributes():
    source = (ROOT / "scripts" / "export_tfnet_spectral_conv_baseline_onnx.py").read_text(
        encoding="utf-8"
    )
    assert 'kernel_shape=[5]' in source
    assert 'pads=[0, 0]' in source
    assert 'strides=[1]' in source
    assert 'dilations=[1]' in source
