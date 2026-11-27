"""Run with pytest, or unittest on the offline board (only weights/NPU are faked)."""
import ast
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import io
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# Load our independent helper without depending on another task's tests package.
_spec = importlib.util.spec_from_file_location("model_fakes", Path(__file__).with_name("model_fakes.py"))
fakes = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fakes)
import npu_runtime as runtime
from device_policy import DeviceCapabilities, DevicePolicyError

try:
    import torch
    import torchvision
    import cv2
except ImportError:
    torch = None


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "model.om"
        self.path.touch()
        self.env = patch.dict(os.environ, {"SIGNVERSION2_REQUIRE_NPU": "0"})
        self.env.start()
        self.addCleanup(self.env.stop)

    def ais(self):
        modules = patch.dict(sys.modules, fakes.ais_modules())
        modules.start()
        self.addCleanup(modules.stop)
        session = runtime.AscendOmSession(self.path)
        self.addCleanup(lambda: getattr(session, "close", lambda: None)())
        return session

    def acl(self, fake=None):
        fake = fake or fakes.FakeACL()
        modules = patch.dict(sys.modules, {"acl": fake})
        modules.start()
        self.addCleanup(modules.stop)
        session = runtime.PyAclOmSession(self.path)
        self.addCleanup(session.close)
        return session, fake

    def tearDown(self):
        # Old implementation leaked class state; reset only the fake runtime.
        cls = runtime.PyAclOmSession
        cls._initialized = False
        cls._context = cls._device_id = None
        if hasattr(cls, "_references"):
            cls._references = 0

    def test_strict_missing_om_raises(self):
        with patch.dict(os.environ, {"SIGNVERSION2_REQUIRE_NPU": "1"}):
            with self.assertRaises((FileNotFoundError, RuntimeError, ValueError)):
                runtime.try_create_om_session(self.path.with_name("missing.om"))

    def test_strict_absent_path_raises(self):
        with patch.dict(os.environ, {"SIGNVERSION2_REQUIRE_NPU": "1"}):
            with self.assertRaises((ValueError, RuntimeError)):
                runtime.try_create_om_session(None)

    def test_ais_rejects_same_bytes_wrong_shape(self):
        session = self.ais()
        with self.assertRaisesRegex(ValueError, "shape"):
            session.infer(np.zeros((1, 2, 3, 2), np.float32))

    def test_ais_rejects_dtype(self):
        session = self.ais()
        with self.assertRaisesRegex((ValueError, TypeError), "dtype"):
            session.infer(np.zeros((1, 3, 2, 2), np.int32))

    def test_ais_rejects_wrong_output_shape(self):
        session = self.ais()
        with patch.object(fakes.FakeAIS, "output", np.zeros((7, 1), np.float32)):
            with self.assertRaisesRegex(ValueError, "shape"):
                session.infer(np.zeros((1, 3, 2, 2), np.float32))

    def test_ais_serializes_calls(self):
        session = self.ais()
        with ThreadPoolExecutor(4) as executor:
            list(executor.map(lambda _: session.infer(np.zeros((1, 3, 2, 2), np.float32)), range(8)))
        self.assertEqual(session._session.max_active, 1)

    def test_ais_status_self_test_failure_and_close(self):
        session = self.ais()
        self.assertTrue(hasattr(session, "status"), "session needs execution status")
        self.assertEqual(session.status()["successful_calls"], 0)
        self.assertFalse(session.status()["ready"])
        session.warmup()
        self.assertTrue(session.status()["self_test"]["passed"])
        self.assertEqual(session.status()["successful_calls"], 1)
        backend = session._session
        backend.fail = True
        with self.assertRaises(RuntimeError):
            session.infer(np.zeros((1, 3, 2, 2), np.float32))
        self.assertEqual(session.status()["successful_calls"], 1)
        self.assertFalse(session.status()["ready"])
        self.assertIn("failure", session.status()["last_error"])
        session.close()
        session.close()
        self.assertTrue(backend.freed)
        with self.assertRaises(RuntimeError):
            session.infer(np.zeros((1, 3, 2, 2), np.float32))

    def test_acl_rejects_same_bytes_wrong_shape(self):
        session, _ = self.acl()
        with self.assertRaisesRegex(ValueError, "shape"):
            session.infer(np.zeros((1, 2, 3, 2), np.float32))

    def test_acl_rejects_dtype_without_casting(self):
        session, _ = self.acl()
        with self.assertRaisesRegex((TypeError, ValueError), "dtype"):
            session.infer(np.zeros((1, 3, 2, 2), np.int32))

    def test_acl_output_has_model_shape(self):
        session, _ = self.acl()
        self.assertEqual(session.infer(np.zeros((1, 3, 2, 2), np.float32)).shape, (2, 3))

    def test_acl_last_close_keeps_runtime_available_for_future_sessions(self):
        session, fake = self.acl()
        session.close()
        session.close()
        self.assertEqual(set(fake.live.values()), {"context"})
        self.assertEqual(fake.finalize_calls, 0)
        second = runtime.PyAclOmSession(self.path)
        try:
            self.assertEqual(fake.init_calls, 1)
            second.infer(np.zeros((1, 3, 2, 2), np.float32))
        finally:
            second.close()
            runtime.PyAclOmSession.finalize_runtime(fake)
        self.assertEqual(fake.live, {})
        self.assertEqual(fake.finalize_calls, 1)
        self.assertEqual(fake.reset_calls, 0)

    def test_acl_partial_constructor_failure_releases_all(self):
        fake = fakes.FakeACL(fail_at="malloc")
        with patch.dict(sys.modules, {"acl": fake}):
            with self.assertRaises(RuntimeError):
                runtime.PyAclOmSession(self.path)
        self.assertEqual(fake.live, {})

    def test_acl_concurrent_initialization_and_reference_lifetime(self):
        fake = fakes.FakeACL()
        with patch.dict(sys.modules, {"acl": fake}):
            with ThreadPoolExecutor(4) as executor:
                sessions = list(executor.map(lambda _: runtime.PyAclOmSession(self.path), range(4)))
            try:
                self.assertEqual(fake.init_calls, 1)
                sessions[0].close()
                self.assertEqual(fake.finalize_calls, 0)
                sessions[1].infer(np.zeros((1, 3, 2, 2), np.float32))
            finally:
                for session in sessions:
                    session.close()
                runtime.PyAclOmSession.finalize_runtime(fake)
        self.assertEqual(fake.live, {})

    def test_infer_has_no_flask_import(self):
        tree = ast.parse((ROOT / "TFNET" / "infer.py").read_text(encoding="utf-8"))
        modules = [node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
        self.assertNotIn("flask", modules)

    def test_emotion_inference_never_fabricates_random_results(self):
        source = (ROOT / "emotion_recognizer.py").read_text(encoding="utf-8")
        self.assertNotIn("import random", source)
        self.assertNotIn("使用模拟数据", source)


@unittest.skipIf(torch is None, "requires real torch/torchvision/OpenCV; run on isolated board")
class ModelTests(unittest.TestCase):
    def setUp(self):
        import emotion_recognizer
        import TFNET.infer
        self.emotion = emotion_recognizer
        self.sign = TFNET.infer
        self.env = patch.dict(os.environ, {"SIGNVERSION2_REQUIRE_NPU": "0", "SIGNVERSION2_USE_NPU": "0",
                                         "SIGNVERSION2_USE_TFNET_BACKBONE_NPU": "0"})
        self.env.start()
        self.addCleanup(self.env.stop)
        torch.set_num_threads(2)

    def emotion_engine(self, face=True):
        detection = np.zeros((1, 20, 8400), np.float32)
        detection[0, :5, 0] = [320, 320, 320, 320, 0.95 if face else 0]
        detector = fakes.FakeOM(detection, (1, 3, 640, 640))
        classifier = fakes.FakeOM([[0, 0, 0, 2, 1, 0, 0]], (1, 3, 224, 224))
        capabilities = DeviceCapabilities(
            compute="npu",
            health="healthy",
            components={"tfnet": "npu_full", "emotion": "npu_full", "face": "npu_full"},
            source="test-fake-om",
        )
        with patch.dict(os.environ, {"SIGNVERSION2_USE_NPU": "1"}), \
             patch("device_policy._get_trusted_device_capabilities", return_value=capabilities), \
             patch.object(self.emotion, "try_create_om_session", side_effect=[classifier, detector]):
            engine = self.emotion.EmotionRecognizer()
        self.addCleanup(lambda: getattr(engine, "close", lambda: None)())
        return engine, detector, classifier

    def test_om_only_detector_is_used(self):
        engine, detector, _ = self.emotion_engine()
        engine.recognize_from_image(np.zeros((32, 32, 3), np.uint8))
        self.assertEqual(detector.calls, 1)

    def test_no_face_returns_unknown_without_classification(self):
        engine, _, classifier = self.emotion_engine(face=False)
        result = engine.recognize_from_image(np.zeros((32, 32, 3), np.uint8))
        self.assertEqual(result, ("未知", 0.0, {}))
        self.assertEqual(classifier.calls, 0)

    def test_happy_argmax_not_artificially_suppressed(self):
        engine, _, _ = self.emotion_engine()
        label, confidence, _ = engine.recognize_from_image(np.zeros((32, 32, 3), np.uint8))
        self.assertEqual(label, "开心")
        self.assertLess(confidence, 0.9)

    def test_invalid_and_empty_images_raise(self):
        engine, _, _ = self.emotion_engine()
        with self.assertRaises(TypeError):
            engine.recognize_from_image(object())
        with self.assertRaises(ValueError):
            engine.recognize_from_images([])

    def test_model_error_never_returns_random_emotion(self):
        engine, detector, _ = self.emotion_engine()
        detector.fail = True
        with self.assertRaisesRegex(RuntimeError, "failure"):
            engine.recognize_from_image(np.zeros((32, 32, 3), np.uint8))

    def test_missing_emotion_weights_raise_before_build(self):
        engine = self.emotion.EmotionRecognizer.__new__(self.emotion.EmotionRecognizer)
        engine.device = torch.device("cpu")
        with self.assertRaises(DevicePolicyError) as caught:
            engine._load_emotion_model("/missing/weights.pth")
        self.assertEqual(caught.exception.status, "unsupported_cpu")

    def test_emotion_warmup_executes_both_models_even_without_face(self):
        engine, detector, classifier = self.emotion_engine(face=False)
        self.assertTrue(hasattr(engine, "warmup"), "model needs an actual warmup")
        result = engine.warmup()
        self.assertTrue(result["ready"])
        self.assertGreater(detector.calls, 0)
        self.assertGreater(classifier.calls, 0)
        engine.close()
        self.assertTrue(detector.closed and classifier.closed)

    def decoder(self):
        engine = self.sign.SignLanguageRecognizer.__new__(self.sign.SignLanguageRecognizer)
        engine.id_to_word = {1: "你好", 2: "谢谢", 3: "我", 4: "你"}
        return engine

    def logits(self, ids):
        return torch.nn.functional.one_hot(torch.tensor(ids), 5).float().unsqueeze(1) * 3

    def test_ctc_blank_separated_repeated_words(self):
        engine = self.decoder()
        self.assertEqual(engine._max_decode(self.logits([1, 1, 0, 1, 2, 2]), torch.tensor([6])), "你好你好谢谢")

    def test_ctc_all_blank_is_empty_string(self):
        self.assertEqual(self.decoder()._max_decode(self.logits([0, 0]), torch.tensor([2])), "")

    def test_ctc_detailed_posterior_spans_and_candidates(self):
        engine = self.decoder()
        self.assertTrue(hasattr(engine, "_decode_detailed"), "detailed CTC decoder is required")
        scores = self.logits([1, 1, 0, 1, 2, 2])
        result = engine._decode_detailed(scores, torch.tensor([6]))
        self.assertEqual(result["text"], "你好你好谢谢")
        self.assertEqual(result["confidence_method"], "ctc_token_posterior_uncalibrated")
        self.assertEqual([(t["start_step"], t["end_step"]) for t in result["tokens"]], [(0, 2), (3, 4), (4, 6)])
        self.assertEqual("".join(t["text"] for t in result["tokens"]), result["text"])
        for token in result["tokens"]:
            self.assertAlmostEqual(token["confidence"], torch.softmax(scores, -1)[0, 0, 1].item(), places=6)
            self.assertLessEqual(len(token["alternatives"]), 3)
            self.assertNotIn(token["text"], [x["text"] for x in token["alternatives"]])
            for item in [token] + token["alternatives"]:
                self.assertTrue(0 <= item["confidence"] <= 1)
        self.assertEqual(engine._decode_detailed(self.logits([0]), torch.tensor([1]))["tokens"], [])

    def test_ctc_rejects_nonfinite_logits(self):
        engine = self.decoder()
        with self.assertRaises(ValueError):
            engine._max_decode(torch.full((2, 1, 5), float("nan")), torch.tensor([2]))

    def test_invalid_image_bytes_raise(self):
        engine = self.decoder()
        with self.assertRaises(ValueError):
            engine.predict_image_bytes([b"bad image"])

    def test_tfnet_infer_does_not_import_torch_model_definition(self):
        source = (ROOT / "TFNET" / "infer.py").read_text(encoding="utf-8")
        self.assertNotIn("import TFNET.Net", source)
        self.assertNotIn("torch.load", source)

    def test_tfnet_source_uses_full_npu_backend_before_torch_model_construction(self):
        source = (ROOT / "TFNET" / "infer.py").read_text(encoding="utf-8")
        self.assertIn("TFNetNpuBackend", source)
        self.assertIn("self.npu_backend", source)
        self.assertIn("require_tfnet_deployment", source)
        self.assertNotIn("moduleNet", source)
        self.assertIn("if self.npu_backend is None", source)


if __name__ == "__main__":
    unittest.main()
