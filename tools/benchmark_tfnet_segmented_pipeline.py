#!/usr/bin/env python3
"""Compare standard and custom spectral branches in the full NPU pipeline.

All neural-network stages execute through Ascend OM sessions.  Input creation,
timing, numeric comparison, and reporting run on the host and do not perform
neural inference.  Run on the Orange Pi after converting the four OM files.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from npu_runtime import AscendOmSession
from tfnet_npu_backend import TFNetNpuBackend, TFNetSegmentedNpuBackend
from tools.benchmark_validation import validate_equivalence, validate_speedup


ROOT = Path(__file__).resolve().parents[1]
FRAME_SHAPE = (1, 64, 3, 224, 224)


def make_input(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.ascontiguousarray(rng.standard_normal(FRAME_SHAPE).astype(np.float32))


def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def timed_infer(backend, value: np.ndarray, repeat: int) -> tuple[np.ndarray, dict[str, float]]:
    backend.infer(value)  # warm-up is excluded from all reported samples
    samples = []
    output = None
    for _ in range(repeat):
        started = time.perf_counter()
        output = np.asarray(backend.infer(value))
        samples.append((time.perf_counter() - started) * 1000.0)
    if output is None:
        raise RuntimeError("benchmark produced no output")
    return output, {
        "p50_ms": percentile(samples, 50),
        "p95_ms": percentile(samples, 95),
        "min_ms": float(np.min(samples)),
        "max_ms": float(np.max(samples)),
        "repeat": repeat,
        "finite": bool(np.isfinite(output).all()),
    }


def compare(args) -> dict:
    device_id = args.device_id
    backbone = normal = standard_spectral = custom_spectral = fusion = None
    try:
        backbone = AscendOmSession(args.backbone_om, device_id=device_id)
        normal = AscendOmSession(args.normal_om, device_id=device_id)
        standard_spectral = AscendOmSession(args.standard_spectral_om, device_id=device_id)
        custom_spectral = AscendOmSession(args.custom_spectral_om, device_id=device_id)
        fusion = AscendOmSession(args.fusion_om, device_id=device_id)
        # Spectral-only comparison uses the same feature tensor for both OM
        # files, so backbone variability cannot bias the operator result.
        frames = make_input(args.seed)
        backbone_input = np.ascontiguousarray(frames.transpose(0, 2, 1, 3, 4))
        features = TFNetNpuBackend._normalize_features(backbone.infer(backbone_input))
        standard_spectral_output, standard_spectral_stats = timed_infer(
            _SingleStage(standard_spectral), features, args.repeat
        )
        custom_spectral_output, custom_spectral_stats = timed_infer(
            _SingleStage(custom_spectral), features, args.repeat
        )
        # The returned report includes max_abs_error, mean_abs_error, and
        # cosine_similarity for both spectral and segmented comparisons.
        spectral_metrics = validate_equivalence(
            custom_spectral_output, standard_spectral_output, stage="spectral"
        )
        spectral_speedup = validate_speedup(
            standard_p50_ms=standard_spectral_stats["p50_ms"],
            custom_p50_ms=custom_spectral_stats["p50_ms"],
            stage="spectral",
        )

        standard_frames = make_input(args.seed)
        custom_frames = make_input(args.seed)
        standard_backend = TFNetSegmentedNpuBackend.from_sessions(
            backbone, normal, standard_spectral, fusion
        )
        custom_backend = TFNetSegmentedNpuBackend.from_sessions(
            backbone, normal, custom_spectral, fusion
        )
        standard_logits, standard_stats = timed_infer(standard_backend, standard_frames, args.repeat)
        custom_logits, custom_stats = timed_infer(custom_backend, custom_frames, args.repeat)
        full_metrics = validate_equivalence(custom_logits, standard_logits, stage="segmented")
        segmented_speedup = validate_speedup(
            standard_p50_ms=standard_stats["p50_ms"],
            custom_p50_ms=custom_stats["p50_ms"],
            stage="segmented",
        )
        return {
            "result": "pass",
            "device_id": device_id,
            "seed": args.seed,
            "spectral": {
                "standard": standard_spectral_stats,
                "custom": custom_spectral_stats,
                **spectral_metrics,
                "speedup_spectral_p50": spectral_speedup,
            },
            "segmented": {
                "standard": standard_stats,
                "custom": custom_stats,
                **full_metrics,
                "speedup_segmented_p50": segmented_speedup,
            },
            "standard_spectral_p50_ms": standard_spectral_stats["p50_ms"],
            "standard_spectral_p95_ms": standard_spectral_stats["p95_ms"],
            "spectral_p50_ms": custom_spectral_stats["p50_ms"],
            "spectral_p95_ms": custom_spectral_stats["p95_ms"],
            "standard_segmented_p50_ms": standard_stats["p50_ms"],
            "standard_segmented_p95_ms": standard_stats["p95_ms"],
            "segmented_p50_ms": custom_stats["p50_ms"],
            "segmented_p95_ms": custom_stats["p95_ms"],
            "output_shape": list(custom_logits.shape),
            "output_dtype": str(custom_logits.dtype),
            "stability_calls_per_backend": args.repeat,
        }
    finally:
        # Sessions are owned and closed here exactly once; backend wrappers do
        # not get closed separately because sessions are shared for comparison.
        for session in (fusion, custom_spectral, standard_spectral, normal, backbone):
            if session is not None:
                session.close()


class _SingleStage:
    def __init__(self, session):
        self.session = session

    def infer(self, value):
        return self.session.infer(value)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone-om", type=Path, default=ROOT / "npu_models" / "tfnet_backbone_64.om")
    parser.add_argument("--normal-om", type=Path, default=ROOT / "npu_models" / "segments" / "board_om" / "tfnet_temporal_normal_64.om")
    parser.add_argument("--standard-spectral-om", type=Path, default=ROOT / "npu_models" / "segments" / "board_om" / "tfnet_temporal_spectral_64.om")
    parser.add_argument("--custom-spectral-om", type=Path, default=ROOT / "npu_models" / "segments" / "board_om" / "tfnet_temporal_spectral_v2_custom.om")
    parser.add_argument("--fusion-om", type=Path, default=ROOT / "npu_models" / "segments" / "board_om" / "tfnet_temporal_fusion_64.om")
    parser.add_argument("--repeat", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261007)
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if args.repeat < 100:
        parser.error("--repeat must be at least 100 for stability acceptance")
    missing = [str(path) for path in (
        args.backbone_om, args.normal_om, args.standard_spectral_om,
        args.custom_spectral_om, args.fusion_om,
    ) if not path.is_file()]
    if missing:
        parser.error("missing OM model(s): " + ", ".join(missing))
    report = compare(args)
    encoded = json.dumps(report, ensure_ascii=False, indent=2)
    print(encoded)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(encoded + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
