from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_segmented_benchmark_is_npu_only_and_reports_stage_and_end_to_end_metrics():
    source = (ROOT / "tools" / "benchmark_tfnet_segmented_pipeline.py").read_text(encoding="utf-8")
    assert "AscendOmSession" in source
    assert "onnxruntime" not in source
    assert "torch" not in source
    for field in (
        "spectral_p50_ms",
        "spectral_p95_ms",
        "segmented_p50_ms",
        "segmented_p95_ms",
        "speedup_spectral_p50",
        "speedup_segmented_p50",
        "max_abs_error",
        "mean_abs_error",
        "cosine_similarity",
        "repeat",
    ):
        assert field in source


def test_segmented_benchmark_requires_at_least_one_hundred_repetitions():
    source = (ROOT / "tools" / "benchmark_tfnet_segmented_pipeline.py").read_text(encoding="utf-8")
    assert "default=100" in source
    assert "if args.repeat < 100" in source
