"""Fail-closed numerical checks shared by NPU benchmark tools."""

from __future__ import annotations

import numpy as np


def validate_equivalence(
    actual: np.ndarray,
    reference: np.ndarray,
    *,
    stage: str,
) -> dict[str, float]:
    """Return comparison metrics or reject a broken custom output.

    Latency is meaningful only after the custom and standard graphs are
    numerically equivalent.  The checks are conservative for FP16/FP32
    inference and explicitly reject an all-zero custom result.
    """
    if actual.shape != reference.shape:
        raise ValueError(f"{stage} output shape mismatch: {actual.shape} != {reference.shape}")
    actual_f = np.asarray(actual, dtype=np.float32).reshape(-1)
    reference_f = np.asarray(reference, dtype=np.float32).reshape(-1)
    if not np.isfinite(actual_f).all() or not np.isfinite(reference_f).all():
        raise RuntimeError(f"{stage} numerical equivalence failed: non-finite output")
    delta = actual_f - reference_f
    actual_norm = float(np.linalg.norm(actual_f))
    reference_norm = float(np.linalg.norm(reference_f))
    if reference_norm <= 1e-8:
        raise RuntimeError(f"{stage} numerical equivalence failed: zero reference output")
    if actual_norm <= max(1e-8, reference_norm * 1e-3):
        raise RuntimeError(f"{stage} numerical equivalence failed: custom output is zero")
    cosine = float(np.dot(actual_f, reference_f) / max(actual_norm * reference_norm, 1e-12))
    max_abs_error = float(np.max(np.abs(delta)))
    mean_abs_error = float(np.mean(np.abs(delta)))
    relative_norm_error = abs(actual_norm - reference_norm) / reference_norm
    relative_mean_error = mean_abs_error / reference_norm
    if cosine < 0.995 or relative_norm_error > 0.05 or relative_mean_error > 0.02:
        raise RuntimeError(
            f"{stage} numerical equivalence failed: cosine={cosine:.6f}, "
            f"relative_norm_error={relative_norm_error:.6f}, "
            f"relative_mean_error={relative_mean_error:.6f}, "
            f"max_abs_error={max_abs_error:.6g}"
        )
    return {
        "max_abs_error": max_abs_error,
        "mean_abs_error": mean_abs_error,
        "cosine_similarity": cosine,
        "actual_output_norm": actual_norm,
        "reference_output_norm": reference_norm,
    }


def validate_speedup(*, standard_p50_ms: float, custom_p50_ms: float, stage: str) -> float:
    """Return speedup and reject a custom path without a measured advantage."""
    values = np.asarray([standard_p50_ms, custom_p50_ms], dtype=np.float64)
    if not np.isfinite(values).all() or standard_p50_ms <= 0 or custom_p50_ms <= 0:
        raise RuntimeError(f"{stage} performance advantage check failed: invalid latency")
    speedup = float(standard_p50_ms / custom_p50_ms)
    if speedup <= 1.0:
        raise RuntimeError(
            f"{stage} performance advantage check failed: speedup={speedup:.6f}"
        )
    return speedup
