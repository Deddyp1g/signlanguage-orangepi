from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


def test_benchmark_compares_both_models_on_the_same_inputs():
    source = (ROOT / "tools" / "benchmark_tfnet_spectral_conv.py").read_text(encoding="utf-8")
    assert "custom_om" in source
    assert "baseline_om" in source
    assert "np.random.default_rng" in source
    assert "max_abs_error" in source
    assert "p95_ms" in source
    assert "output_norm" in source


def test_benchmark_does_not_create_a_cpu_neural_network_fallback():
    source = (ROOT / "tools" / "benchmark_tfnet_spectral_conv.py").read_text(encoding="utf-8")
    assert "torch" not in source
    assert "onnxruntime" not in source
    assert "AscendOmSession" in source


def test_spectral_branch_v2_benchmark_is_npu_only_and_reports_accuracy():
    source = (ROOT / "tools" / "benchmark_tfnet_spectral_branch_v2.py").read_text(encoding="utf-8")
    assert "AscendOmSession" in source
    assert "cosine_similarity" in source
    assert "speedup_p50" in source
    assert "np.random.default_rng" in source
    assert "onnxruntime" not in source
    assert "torch" not in source


def test_benchmark_rejects_non_equivalent_custom_output():
    from tools.benchmark_tfnet_spectral_conv import validate_comparison

    with pytest.raises(RuntimeError, match="numerical equivalence"):
        validate_comparison(
            custom_output_norm=0.0,
            baseline_output_norm=10.0,
            cosine_similarity=0.0,
            max_abs_error=10.0,
            mean_abs_error=1.0,
        )


def test_benchmark_accepts_finite_equivalent_custom_output():
    from tools.benchmark_tfnet_spectral_conv import validate_comparison

    validate_comparison(
        custom_output_norm=10.0,
        baseline_output_norm=10.0,
        cosine_similarity=0.9999,
        max_abs_error=0.02,
        mean_abs_error=0.001,
    )


def test_segmented_benchmark_rejects_zero_custom_branch():
    from tools.benchmark_tfnet_segmented_pipeline import validate_equivalence

    with pytest.raises(RuntimeError, match="spectral numerical equivalence"):
        validate_equivalence(
            actual=__import__("numpy").zeros((1, 13, 1024), dtype="float32"),
            reference=__import__("numpy").ones((1, 13, 1024), dtype="float32"),
            stage="spectral",
        )


def test_segmented_benchmark_uses_fail_closed_equivalence_gate():
    source = (ROOT / "tools" / "benchmark_tfnet_segmented_pipeline.py").read_text(encoding="utf-8")
    assert "validate_equivalence" in source
    assert "compare_arrays" not in source


def test_branch_benchmark_uses_fail_closed_equivalence_gate():
    from tools.benchmark_tfnet_spectral_branch_v2 import validate_equivalence
    import numpy as np

    with pytest.raises(RuntimeError, match="spectral numerical equivalence"):
        validate_equivalence(
            np.zeros((1, 13, 1024), dtype=np.float32),
            np.ones((1, 13, 1024), dtype=np.float32),
            stage="spectral",
        )


def test_speedup_gate_rejects_custom_kernel_that_is_not_faster():
    from tools.benchmark_validation import validate_speedup

    with pytest.raises(RuntimeError, match="performance advantage"):
        validate_speedup(standard_p50_ms=10.0, custom_p50_ms=10.0, stage="spectral")


def test_speedup_gate_accepts_custom_kernel_advantage():
    from tools.benchmark_validation import validate_speedup

    assert validate_speedup(standard_p50_ms=10.0, custom_p50_ms=8.0, stage="spectral") == 1.25
