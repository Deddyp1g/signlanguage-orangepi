from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from tfnet_npu_backend import TFNetSegmentedNpuBackend


ROOT = Path(__file__).resolve().parents[1]


class FakeSession:
    def __init__(self, output, input_shape, name):
        self.output = np.asarray(output, dtype=np.float32)
        self.input_shape = tuple(input_shape)
        self.name = name
        self.calls = []
        self.closed = False

    def infer(self, value):
        self.calls.append(value)
        return self.output.copy()

    def close(self):
        self.closed = True


def _backend():
    backbone = FakeSession(np.zeros((64, 512), np.float32), (1, 3, 64, 224, 224), "backbone")
    normal = FakeSession(np.ones((1, 13, 1024), np.float32), (1, 512, 64), "normal")
    spectral = FakeSession(np.full((1, 13, 1024), 2, np.float32), (1, 512, 64), "spectral")
    fusion = FakeSession(np.full((1, 13, 3516), 3, np.float32), (1, 13, 1024), "fusion")
    return TFNetSegmentedNpuBackend.from_sessions(backbone, normal, spectral, fusion), (backbone, normal, spectral, fusion)


def test_segmented_backend_executes_all_four_npu_stages_and_reports_timings():
    backend, sessions = _backend()
    frames = np.zeros((1, 64, 3, 224, 224), dtype=np.float32)

    try:
        logits, timings = backend.infer_with_timings(frames)
    finally:
        backend.close()

    assert logits.shape == (1, 13, 3516)
    assert logits.dtype == np.float32
    assert set(timings) == {"backbone", "normal_temporal", "spectral_temporal", "fusion", "total"}
    assert all(value >= 0 for value in timings.values())
    assert sessions[0].calls[0].shape == (1, 3, 64, 224, 224)
    assert sessions[1].calls[0].shape == (1, 512, 64)
    assert sessions[2].calls[0].shape == (1, 512, 64)
    fusion_inputs = sessions[3].calls[0]
    assert len(fusion_inputs) == 2
    assert all(value.shape == (1, 13, 1024) for value in fusion_inputs)
    assert all(session.closed for session in sessions)


def test_segmented_backend_rejects_bad_stage_shapes_without_cpu_fallback():
    backbone = FakeSession(np.zeros((64, 512), np.float32), (1, 3, 64, 224, 224), "backbone")
    normal = FakeSession(np.zeros((1, 12, 1024), np.float32), (1, 512, 64), "normal")
    spectral = FakeSession(np.zeros((1, 13, 1024), np.float32), (1, 512, 64), "spectral")
    fusion = FakeSession(np.zeros((1, 13, 3516), np.float32), (1, 13, 1024), "fusion")
    backend = TFNetSegmentedNpuBackend.from_sessions(backbone, normal, spectral, fusion)
    try:
        with pytest.raises(ValueError, match="normal temporal"):
            backend.infer(np.zeros((1, 64, 3, 224, 224), dtype=np.float32))
    finally:
        backend.close()


def test_segmented_backend_closes_created_sessions_when_later_stage_fails():
    created = []

    def make(path, device_id=0):
        if str(path) == "spectral.om":
            raise RuntimeError("spectral load failed")
        session = FakeSession(np.zeros((1, 13, 1024), np.float32), (1, 512, 64), str(path))
        created.append(session)
        return session

    with patch("tfnet_npu_backend.try_create_om_session", side_effect=make):
        with pytest.raises(RuntimeError, match="spectral load failed"):
            TFNetSegmentedNpuBackend.from_paths(
                "backbone.om", "normal.om", "spectral.om", "fusion.om"
            )

    assert len(created) == 2
    assert all(session.closed for session in created)


def test_segmented_backend_source_has_no_cpu_neural_inference_dependency():
    source = (ROOT / "tfnet_npu_backend.py").read_text(encoding="utf-8")
    assert "torch" not in source
    assert "onnxruntime" not in source
