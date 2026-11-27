#!/usr/bin/env python3
"""Compare the custom TFNET spectral OM against its standard-ONNX baseline.

Both OM files receive the exact same five FP16 tensors.  This tool performs
only ACL/Ascend OM inference; it intentionally has no CPU neural-network
fallback.  The baseline and custom model must expose the same output shape so
the numerical comparison and speedup are meaningful.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from npu_runtime import AscendOmSession
from tools.benchmark_validation import validate_speedup


INPUT_SHAPES = (
    (1, 512, 64),
    (1024, 257, 5),
    (1024,),
    (1024, 1024, 5),
    (1024,),
)


def make_inputs(seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [rng.standard_normal(shape).astype(np.float16) for shape in INPUT_SHAPES]


def percentile(values: list[float], fraction: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), fraction * 100.0))


def run_session(session: AscendOmSession, inputs: list[np.ndarray], repeat: int) -> tuple[np.ndarray, dict]:
    session.infer(inputs)
    samples = []
    result = None
    for _ in range(repeat):
        start = time.perf_counter()
        result = np.asarray(session.infer(inputs))
        samples.append((time.perf_counter() - start) * 1000.0)
    assert result is not None
    return result, {
        "repeat": repeat,
        "mean_ms": float(np.mean(samples)),
        "p50_ms": percentile(samples, 0.50),
        "p95_ms": percentile(samples, 0.95),
        "min_ms": float(np.min(samples)),
        "max_ms": float(np.max(samples)),
    }


def validate_comparison(
    *,
    custom_output_norm: float,
    baseline_output_norm: float,
    cosine_similarity: float,
    max_abs_error: float,
    mean_abs_error: float,
) -> None:
    """Reject latency reports produced by a numerically broken kernel."""
    metrics = np.asarray(
        [custom_output_norm, baseline_output_norm, cosine_similarity,
         max_abs_error, mean_abs_error],
        dtype=np.float64,
    )
    if not np.isfinite(metrics).all():
        raise RuntimeError("custom-op numerical equivalence check failed: non-finite metric")
    if baseline_output_norm <= 1e-8:
        raise RuntimeError("custom-op numerical equivalence check failed: zero baseline output")
    if custom_output_norm <= max(1e-8, baseline_output_norm * 1e-3):
        raise RuntimeError("custom-op numerical equivalence check failed: custom output is zero")
    relative_norm_error = abs(custom_output_norm - baseline_output_norm) / baseline_output_norm
    relative_mean_error = mean_abs_error / baseline_output_norm
    if cosine_similarity < 0.995 or relative_norm_error > 0.05 or relative_mean_error > 0.02:
        raise RuntimeError(
            "custom-op numerical equivalence check failed: "
            f"cosine={cosine_similarity:.6f}, "
            f"relative_norm_error={relative_norm_error:.6f}, "
            f"relative_mean_error={relative_mean_error:.6f}, "
            f"max_abs_error={max_abs_error:.6g}"
        )


def compare(custom_om: Path, baseline_om: Path, repeat: int, seed: int, device_id: int) -> dict:
    inputs = make_inputs(seed)
    custom = baseline = None
    try:
        custom = AscendOmSession(custom_om, device_id=device_id)
        baseline = AscendOmSession(baseline_om, device_id=device_id)
        custom_output, custom_stats = run_session(custom, inputs, repeat)
        baseline_output, baseline_stats = run_session(baseline, inputs, repeat)
        if custom_output.shape != baseline_output.shape:
            raise ValueError(
                f"output shape mismatch: custom={custom_output.shape}, baseline={baseline_output.shape}"
            )
        delta = custom_output.astype(np.float32) - baseline_output.astype(np.float32)
        baseline_norm = float(np.linalg.norm(baseline_output.astype(np.float32)))
        custom_norm = float(np.linalg.norm(custom_output.astype(np.float32)))
        cosine = float(np.dot(
            custom_output.astype(np.float32).reshape(-1),
            baseline_output.astype(np.float32).reshape(-1),
        ) / max(custom_norm * baseline_norm, 1e-12))
        max_abs_error = float(np.max(np.abs(delta)))
        mean_abs_error = float(np.mean(np.abs(delta)))
        validate_comparison(
            custom_output_norm=custom_norm,
            baseline_output_norm=baseline_norm,
            cosine_similarity=cosine,
            max_abs_error=max_abs_error,
            mean_abs_error=mean_abs_error,
        )
        speedup = validate_speedup(
            standard_p50_ms=baseline_stats["p50_ms"],
            custom_p50_ms=custom_stats["p50_ms"],
            stage="spectral",
        )
        custom_p50 = custom_stats["p50_ms"]
        baseline_p50 = baseline_stats["p50_ms"]
        return {
            "result": "pass",
            "device_id": device_id,
            "custom_om": str(custom_om),
            "baseline_om": str(baseline_om),
            "seed": seed,
            "custom": custom_stats,
            "baseline": baseline_stats,
            "speedup_p50": speedup,
            "max_abs_error": max_abs_error,
            "mean_abs_error": mean_abs_error,
            "cosine_similarity": cosine,
            "custom_output_norm": custom_norm,
            "baseline_output_norm": baseline_norm,
            "custom_output_min": float(np.min(custom_output)),
            "custom_output_max": float(np.max(custom_output)),
            "baseline_output_min": float(np.min(baseline_output)),
            "baseline_output_max": float(np.max(baseline_output)),
            "custom_output_finite": bool(np.isfinite(custom_output).all()),
            "baseline_output_finite": bool(np.isfinite(baseline_output).all()),
            "output_shape": list(custom_output.shape),
            "output_dtype": str(custom_output.dtype),
        }
    finally:
        if baseline is not None:
            baseline.close()
        if custom is not None:
            custom.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--custom-om", type=Path, required=True)
    parser.add_argument("--baseline-om", type=Path, required=True)
    parser.add_argument("--repeat", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20261007)
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()
    if args.repeat < 3:
        parser.error("--repeat must be at least 3")
    report = compare(args.custom_om, args.baseline_om, args.repeat, args.seed, args.device_id)
    encoded = json.dumps(report, ensure_ascii=False, indent=2)
    print(encoded)
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(encoded + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
