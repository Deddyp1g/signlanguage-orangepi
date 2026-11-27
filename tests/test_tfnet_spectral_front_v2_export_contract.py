import importlib.util
from pathlib import Path

import onnx
import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]


def _load_exporter(name="export_tfnet_spectral_front_v2_custom_onnx.py"):
    source = ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location("front_v2_exporter", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_custom_front_export_has_one_external_input_and_standard_tail(tmp_path):
    module = _load_exporter()
    output = tmp_path / "front_v2.onnx"
    weights = module.synthetic_weights()
    module.build_model(output, *weights)

    model = onnx.load(output)
    onnx.checker.check_model(model)
    assert [item.name for item in model.graph.input] == ["features"]
    assert [item.name for item in model.graph.output] == ["output"]
    assert [item.op_type for item in model.graph.node].count("TFNetSpectralConvFrontV2") == 1
    custom_node = next(item for item in model.graph.node if item.op_type == "TFNetSpectralConvFrontV2")
    assert {item.name for item in custom_node.attribute} == set()
    assert [item.op_type for item in model.graph.node].count("Conv") == 1
    assert [item.op_type for item in model.graph.node].count("MaxPool") == 2


def test_custom_front_export_preserves_fixed_shapes_and_initializer_weights(tmp_path):
    module = _load_exporter()
    output = tmp_path / "front_v2.onnx"
    module.build_model(output, *module.synthetic_weights())
    model = onnx.load(output)

    input_shape = [dim.dim_value for dim in model.graph.input[0].type.tensor_type.shape.dim]
    output_shape = [dim.dim_value for dim in model.graph.output[0].type.tensor_type.shape.dim]
    assert input_shape == [1, 512, 64]
    assert output_shape == [1, 1024, 13]
    initializer_names = {item.name for item in model.graph.initializer}
    assert {"conv1_weight", "conv1_bias", "conv2_weight", "conv2_bias"}.issubset(initializer_names)
    assert {"dft_cosine", "dft_sine"}.issubset(initializer_names)


@pytest.mark.parametrize("exporter_name", [
    "export_tfnet_spectral_front_v2_custom_onnx.py",
    "export_tfnet_spectral_conv_v2_onnx.py",
])
def test_dft_basis_contains_fourier_coefficients_not_angles(exporter_name):
    """An angle table changes the spectrum although the ONNX graph is valid."""
    cosine, sine = _load_exporter(exporter_name)._dft_basis()
    np.testing.assert_allclose(cosine[0], np.ones(257), atol=1e-3)
    np.testing.assert_allclose(sine[0], np.zeros(257), atol=1e-3)
    np.testing.assert_allclose(cosine[:, 0], np.ones(512), atol=1e-3)
    np.testing.assert_allclose(sine[:, 0], np.zeros(512), atol=1e-3)
    np.testing.assert_allclose([cosine[128, 1], sine[128, 1]], [0, -1], atol=1e-3)
    assert np.max(np.abs(cosine)) <= 1
    assert np.max(np.abs(sine)) <= 1
