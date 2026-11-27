#!/usr/bin/env python3
"""NPU-only comparison for the standard and V2 TFNET spectral branches.

Both OM files must expose ``float32[1,512,64] -> float32[1,13,1024]``.  The
tool performs no CPU neural-network inference and reports only host-timed ACL
calls, numerical agreement, and repeated-call stability.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from npu_runtime import AscendOmSession
from tools.benchmark_validation import validate_equivalence, validate_speedup


INPUT_SHAPE = (1, 512, 64)
OUTPUT_SHAPE = (1, 13, 1024)


def make_input(seed: int) -> np.ndarray:
    return np.ascontiguousarray(np.random.default_rng(seed).standard_normal(INPUT_SHAPE).astype(np.float32))


def _percentile(values: list[float], fraction: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), fraction * 100.0))


def _run(session: AscendOmSession, value: np.ndarray, repeat: int) -> tuple[np.ndarray, dict]:
    session.infer(value)
    samples: list[float] = []
    output = None
    for _ in range(repeat):
        started = time.perf_counter()
        output = np.asarray(session.infer(value))
        samples.append((time.perf_counter() - started) * 1000.0)
    if output is None:
        raise RuntimeError("no output")
    return output, {
        "repeat": repeat,
        "p50_ms": _percentile(samples, 0.50),
        "p95_ms": _percentile(samples, 0.95),
        "min_ms": float(np.min(samples)),
        "max_ms": float(np.max(samples)),
        "finite": bool(np.isfinite(output).all()),
    }


def compare(custom_om: Path, standard_om: Path, repeat: int, seed: int, device_id: int) -> dict:
    value = make_input(seed)
    custom = standard = None
    try:
        custom = AscendOmSession(custom_om, device_id=device_id)
        standard = AscendOmSession(standard_om, device_id=device_id)
        custom_output, custom_stats = _run(custom, value, repeat)
        standard_output, standard_stats = _run(standard, value, repeat)
        if tuple(custom_output.shape) != OUTPUT_SHAPE or tuple(standard_output.shape) != OUTPUT_SHAPE:
            raise ValueError(
                f"expected output {OUTPUT_SHAPE}, custom={custom_output.shape}, standard={standard_output.shape}"
            )
        # validate_equivalence returns max_abs_error, mean_abs_error, and
        # cosine_similarity only after the equivalence gate passes.
        metrics = validate_equivalence(custom_output, standard_output, stage="spectral")
        speedup = validate_speedup(
            standard_p50_ms=standard_stats["p50_ms"],
            custom_p50_ms=custom_stats["p50_ms"],
            stage="spectral",
        )
        return {
            "result": "pass",
            "device_id": device_id,
            "custom_om": str(custom_om),
            "standard_om": str(standard_om),
            "seed": seed,
            "custom": custom_stats,
            "standard": standard_stats,
            "speedup_p50": speedup,
            **metrics,
            "output_shape": list(custom_output.shape),
            "output_dtype": str(custom_output.dtype),
        }
    finally:
        if standard is not None:
            standard.close()
        if custom is not None:
            custom.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--custom-om", type=Path, required=True)
    parser.add_argument("--standard-om", type=Path, required=True)
    parser.add_argument("--repeat", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261007)
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if args.repeat < 10:
        parser.error("--repeat must be at least 10")
    report = compare(args.custom_om, args.standard_om, args.repeat, args.seed, args.device_id)
    encoded = json.dumps(report, ensure_ascii=False, indent=2)
    print(encoded)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(encoded + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
