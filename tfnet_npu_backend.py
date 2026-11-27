"""Full TFNET NPU composition boundary.

The backend deliberately contains no PyTorch model construction.  CPU work
here is limited to layout conversion and protocol/shape validation; both
neural stages are executed by the supplied OM sessions.
"""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np

from npu_runtime import try_create_om_session


BACKBONE_INPUT_SHAPE = (1, 3, 64, 224, 224)
FEATURE_SHAPE = (1, 512, 64)
TEMPORAL_OUTPUT_SHAPE_PREFIX = (1, 13)
ENCODED_SHAPE = (1, 13, 1024)


class TFNetNpuBackend:
    def __init__(self, backbone_session, temporal_session):
        self.backbone = backbone_session
        self.temporal = temporal_session

    @classmethod
    def from_paths(cls, backbone_path: str | Path, temporal_path: str | Path, device_id: int = 0):
        backbone = try_create_om_session(backbone_path, device_id=device_id)
        try:
            temporal = try_create_om_session(temporal_path, device_id=device_id)
        except Exception:
            backbone.close()
            raise
        return cls(backbone, temporal)

    @classmethod
    def from_sessions(cls, backbone_session, temporal_session):
        return cls(backbone_session, temporal_session)

    def infer(self, frames: np.ndarray) -> np.ndarray:
        frames = np.asarray(frames)
        if frames.shape != (1, 64, 3, 224, 224):
            raise ValueError(
                "frames must have shape [1, 64, 3, 224, 224], "
                f"got {tuple(frames.shape)}"
            )
        if frames.dtype != np.float32:
            raise TypeError(f"frames dtype must be float32, got {frames.dtype}")

        # Camera staging uses [N,T,C,H,W]; the backbone OM uses [N,C,T,H,W].
        backbone_input = np.ascontiguousarray(frames.transpose(0, 2, 1, 3, 4))
        backbone_output = np.asarray(self.backbone.infer(backbone_input))
        features = self._normalize_features(backbone_output)
        temporal_output = np.asarray(self.temporal.infer(features))
        if temporal_output.ndim != 3 or tuple(temporal_output.shape[:2]) != TEMPORAL_OUTPUT_SHAPE_PREFIX:
            raise ValueError(
                "temporal OM output shape must be [1, 13, vocabulary], "
                f"got {tuple(temporal_output.shape)}"
            )
        if not np.isfinite(temporal_output).all():
            raise ValueError("temporal OM output contains non-finite values")
        return temporal_output

    @staticmethod
    def _normalize_features(value: np.ndarray) -> np.ndarray:
        if value.shape == FEATURE_SHAPE:
            return np.ascontiguousarray(value, dtype=np.float32)
        if value.shape == (64, 512):
            return np.ascontiguousarray(value.T[None], dtype=np.float32)
        if value.shape == (1, 64, 512):
            return np.ascontiguousarray(value.transpose(0, 2, 1), dtype=np.float32)
        raise ValueError(
            "backbone OM output shape must be [1,512,64], [64,512], or [1,64,512], "
            f"got {tuple(value.shape)}"
        )

    def close(self):
        for session in (self.temporal, self.backbone):
            close = getattr(session, "close", None)
            if close:
                close()


class TFNetSegmentedNpuBackend:
    """Run the complete segmented TFNET graph through NPU OM sessions.

    The graph boundary is intentionally explicit:

        backbone -> normal temporal
                  -> spectral temporal -> fusion -> logits

    Layout conversion, shape checks, and timing stay on the host.  Every
    neural stage is an ``AscendOmSession``; this class never constructs a
    PyTorch model and never falls back to CPU inference.
    """

    def __init__(self, backbone_session, normal_session, spectral_session, fusion_session):
        self.backbone = backbone_session
        self.normal_temporal = normal_session
        self.spectral_temporal = spectral_session
        self.fusion = fusion_session

    @classmethod
    def from_paths(
        cls,
        backbone_path: str | Path,
        normal_path: str | Path,
        spectral_path: str | Path,
        fusion_path: str | Path,
        device_id: int = 0,
    ):
        sessions = []
        try:
            for path in (backbone_path, normal_path, spectral_path, fusion_path):
                sessions.append(try_create_om_session(path, device_id=device_id))
            return cls(*sessions)
        except Exception:
            for session in reversed(sessions):
                close = getattr(session, "close", None)
                if close:
                    close()
            raise

    @classmethod
    def from_sessions(cls, backbone_session, normal_session, spectral_session, fusion_session):
        return cls(backbone_session, normal_session, spectral_session, fusion_session)

    def infer(self, frames: np.ndarray) -> np.ndarray:
        logits, _timings = self.infer_with_timings(frames)
        return logits

    def infer_with_timings(self, frames: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
        started = time.perf_counter()
        frames = np.asarray(frames)
        if frames.shape != (1, 64, 3, 224, 224):
            raise ValueError(
                "frames must have shape [1, 64, 3, 224, 224], "
                f"got {tuple(frames.shape)}"
            )
        if frames.dtype != np.float32:
            raise TypeError(f"frames dtype must be float32, got {frames.dtype}")

        stage_start = time.perf_counter()
        backbone_input = np.ascontiguousarray(frames.transpose(0, 2, 1, 3, 4))
        backbone_output = np.asarray(self.backbone.infer(backbone_input))
        features = TFNetNpuBackend._normalize_features(backbone_output)
        timings = {"backbone": (time.perf_counter() - stage_start) * 1000.0}

        stage_start = time.perf_counter()
        normal = self._normalize_encoded(
            self.normal_temporal.infer(features), "normal temporal"
        )
        timings["normal_temporal"] = (time.perf_counter() - stage_start) * 1000.0

        stage_start = time.perf_counter()
        spectral = self._normalize_encoded(
            self.spectral_temporal.infer(features), "spectral temporal"
        )
        timings["spectral_temporal"] = (time.perf_counter() - stage_start) * 1000.0

        stage_start = time.perf_counter()
        logits = np.asarray(self.fusion.infer([normal, spectral]))
        timings["fusion"] = (time.perf_counter() - stage_start) * 1000.0
        if logits.ndim != 3 or tuple(logits.shape[:2]) != TEMPORAL_OUTPUT_SHAPE_PREFIX:
            raise ValueError(
                "fusion output shape must be [1, 13, vocabulary], "
                f"got {tuple(logits.shape)}"
            )
        if not np.isfinite(logits).all():
            raise ValueError("fusion output contains non-finite values")
        timings["total"] = (time.perf_counter() - started) * 1000.0
        return np.ascontiguousarray(logits), timings

    @staticmethod
    def _normalize_encoded(value, stage: str) -> np.ndarray:
        value = np.asarray(value)
        if tuple(value.shape) != ENCODED_SHAPE:
            raise ValueError(
                f"{stage} output shape must be {ENCODED_SHAPE}, got {tuple(value.shape)}"
            )
        if not np.isfinite(value).all():
            raise ValueError(f"{stage} output contains non-finite values")
        return np.ascontiguousarray(value, dtype=np.float32)

    def close(self):
        for session in (
            self.fusion,
            self.spectral_temporal,
            self.normal_temporal,
            self.backbone,
        ):
            close = getattr(session, "close", None)
            if close:
                close()


__all__ = [
    "TFNetNpuBackend",
    "TFNetSegmentedNpuBackend",
    "BACKBONE_INPUT_SHAPE",
    "FEATURE_SHAPE",
    "ENCODED_SHAPE",
]
