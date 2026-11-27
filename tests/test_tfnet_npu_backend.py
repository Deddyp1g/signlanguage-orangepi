import importlib
import os
import unittest
from unittest.mock import patch

import numpy as np


class FakeSession:
    def __init__(self, input_shape, output):
        self._input_shape = tuple(input_shape)
        self._output = np.asarray(output)
        self.calls = []

    def infer(self, value):
        self.calls.append(np.asarray(value).copy())
        return self._output.copy()

    def close(self):
        return None


class TfnetNpuBackendTests(unittest.TestCase):
    def test_composes_backbone_and_temporal_om_without_torch_model(self):
        module = importlib.import_module("tfnet_npu_backend")
        backbone = FakeSession((1, 3, 64, 224, 224), np.zeros((64, 512), np.float32))
        temporal = FakeSession((1, 512, 64), np.ones((1, 13, 3517), np.float32))
        backend = module.TFNetNpuBackend.from_sessions(backbone, temporal)

        frames = np.zeros((1, 64, 3, 224, 224), np.float32)
        logits = backend.infer(frames)

        self.assertEqual(logits.shape, (1, 13, 3517))
        self.assertEqual(backbone.calls[0].shape, (1, 3, 64, 224, 224))
        self.assertEqual(temporal.calls[0].shape, (1, 512, 64))
        np.testing.assert_array_equal(logits, 1.0)

    def test_rejects_wrong_temporal_output_and_never_returns_cpu_result(self):
        module = importlib.import_module("tfnet_npu_backend")
        backbone = FakeSession((1, 3, 64, 224, 224), np.zeros((64, 512), np.float32))
        temporal = FakeSession((1, 512, 64), np.zeros((1, 12, 3517), np.float32))
        backend = module.TFNetNpuBackend.from_sessions(backbone, temporal)

        with self.assertRaisesRegex(ValueError, "output shape"):
            backend.infer(np.zeros((1, 64, 3, 224, 224), np.float32))

    def test_factory_uses_both_om_sessions(self):
        module = importlib.import_module("tfnet_npu_backend")
        created = []

        def make(path, device_id=0):
            created.append((path, device_id))
            if "backbone" in str(path):
                return FakeSession((1, 3, 64, 224, 224), np.zeros((64, 512), np.float32))
            return FakeSession((1, 512, 64), np.zeros((1, 13, 3517), np.float32))

        with patch.object(module, "try_create_om_session", side_effect=make):
            backend = module.TFNetNpuBackend.from_paths("backbone.om", "temporal.om", device_id=0)

        self.assertEqual([item[0] for item in created], ["backbone.om", "temporal.om"])
        backend.close()

    def test_tfnet_factory_can_select_segmented_four_stage_backend(self):
        module = importlib.import_module("TFNET.infer")
        sentinel = object()
        with patch.dict(
            os.environ,
            {
                "SIGNVERSION2_TFNET_BACKEND": "segmented",
                "SIGNVERSION2_TFNET_BACKBONE_OM": "backbone.om",
                "SIGNVERSION2_TFNET_NORMAL_TEMPORAL_OM": "normal.om",
                "SIGNVERSION2_TFNET_SPECTRAL_TEMPORAL_OM": "spectral.om",
                "SIGNVERSION2_TFNET_FUSION_OM": "fusion.om",
            },
        ), patch.object(
            module.TFNetSegmentedNpuBackend,
            "from_paths",
            return_value=sentinel,
        ) as factory:
            result = module.SignLanguageRecognizer._create_npu_backend()

        self.assertIs(result, sentinel)
        factory.assert_called_once_with(
            "backbone.om", "normal.om", "spectral.om", "fusion.om", device_id=0
        )


if __name__ == "__main__":
    unittest.main()
