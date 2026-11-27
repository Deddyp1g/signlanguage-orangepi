import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import npu_om_smoke_test


class FakeSession:
    instances = []

    def __init__(self, model_path, device_id=0):
        self.model_path = model_path
        self.device_id = device_id
        self.warmup_calls = 0
        self.closed = False
        self._acl_session = object()
        self._session = None
        self._input_shape = (1, 3, 224, 224)
        self._output_shape = (1, 7)
        self._input_dtype = "float32"
        self.__class__.instances.append(self)

    def warmup(self):
        self.warmup_calls += 1
        return {"ready": True, "successful_calls": 1, "self_test": {"passed": True}}

    def status(self):
        return {"ready": True, "successful_calls": 1, "self_test": {"passed": True}}

    def close(self):
        self.closed = True


class NpuOmSmokeTestTests(unittest.TestCase):
    def setUp(self):
        FakeSession.instances.clear()

    def test_alarm_does_not_skip_one_npu_warmup_and_session_is_closed(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            model = Path(temp_dir) / "emotion.om"
            model.write_bytes(b"fixture")
            with patch.object(npu_om_smoke_test, "AscendOmSession", FakeSession), patch.object(
                npu_om_smoke_test, "npu_snapshot", side_effect=[
                    {"health": "Alarm", "power": "0.0 W"},
                    {"health": "Alarm", "power": "0.0 W"},
                ]
            ):
                result = npu_om_smoke_test.run_smoke_test(model, device_id=0)

        self.assertEqual(result["result"], "pass")
        self.assertEqual(result["before"]["health"], "Alarm")
        self.assertEqual(result["after"]["health"], "Alarm")
        self.assertEqual(len(FakeSession.instances), 1)
        self.assertEqual(FakeSession.instances[0].warmup_calls, 1)
        self.assertTrue(FakeSession.instances[0].closed)

    def test_missing_om_is_rejected_before_npu_snapshot_or_session_creation(self):
        with patch.object(npu_om_smoke_test, "AscendOmSession", FakeSession), patch.object(
            npu_om_smoke_test, "npu_snapshot"
        ) as snapshot:
            with self.assertRaises(FileNotFoundError):
                npu_om_smoke_test.run_smoke_test(Path("missing.om"), device_id=0)

        snapshot.assert_not_called()
        self.assertEqual(FakeSession.instances, [])


if __name__ == "__main__":
    unittest.main()
