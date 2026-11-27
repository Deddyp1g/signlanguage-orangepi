import importlib
import os
import subprocess
import sys
import tempfile
import types
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

from device_policy import (
    DeviceCapabilities,
    DevicePolicyError,
    assess_npu_capabilities,
    require_npu_capabilities,
    require_tfnet_deployment,
)


def capabilities(*, compute="npu", health="healthy", tfnet="npu_full"):
    return DeviceCapabilities(
        compute=compute,
        health=health,
        components={"tfnet": tfnet, "emotion": "npu_full", "face": "npu_full"},
        source="test-fake-backend",
    )


def trusted(capability_snapshot):
    return patch(
        "device_policy._get_trusted_device_capabilities",
        return_value=capability_snapshot,
        create=True,
    )


def fake_pil_modules():
    pil = types.ModuleType("PIL")
    image = types.ModuleType("PIL.Image")

    class FakeImage:
        def save(self, stream, format=None, quality=None):
            stream.write(b"fake-jpeg")

    image.new = lambda *args, **kwargs: FakeImage()
    image.Image = FakeImage
    pil.Image = image
    pil.UnidentifiedImageError = OSError
    return {"PIL": pil, "PIL.Image": image}


class DevicePolicyTests(unittest.TestCase):
    def test_trusted_provider_accepts_board_alarm_but_requires_real_om_assets(self):
        import device_policy

        output = """NPU ID                         : 0
Health Status                  : Alarm
"""
        with patch.object(device_policy.shutil, "which", return_value="/usr/local/sbin/npu-smi"), \
             patch.object(device_policy.subprocess, "run", return_value=subprocess.CompletedProcess(
                 ["npu-smi", "info", "-l"], 0, output, "")), \
             patch.object(device_policy.Path, "exists", return_value=True):
            snapshot = device_policy._get_trusted_device_capabilities()

        self.assertEqual(snapshot.compute, "npu")
        self.assertEqual(snapshot.health, "alarm")
        self.assertEqual(snapshot.components["tfnet"], "npu_full")
        self.assertEqual(snapshot.components["emotion"], "npu_full")
        self.assertEqual(snapshot.components["face"], "npu_full")

    def test_trusted_provider_accepts_segmented_tfnet_om_assets(self):
        import device_policy

        output = """NPU ID                         : 0
Health Status                  : Healthy
"""
        required = {
            "tfnet_backbone_64.om",
            "tfnet_temporal_normal_64.om",
            "tfnet_temporal_spectral_64.om",
            "tfnet_temporal_fusion_64.om",
            "emotion_resnet18.om",
            "yolov8n_face.om",
        }

        def exists(path):
            return path.name in required

        with patch.dict(os.environ, {"SIGNVERSION2_TFNET_BACKEND": "segmented"}), \
             patch.object(device_policy.shutil, "which", return_value="/usr/local/sbin/npu-smi"), \
             patch.object(device_policy.subprocess, "run", return_value=subprocess.CompletedProcess(
                 ["npu-smi", "info", "-l"], 0, output, "")), \
             patch.object(device_policy.Path, "exists", new=exists):
            snapshot = device_policy._get_trusted_device_capabilities()

        self.assertEqual(snapshot.components["tfnet"], "npu_full")

    def test_cpu_selection_is_rejected(self):
        with trusted(capabilities(compute="cpu")):
            with self.assertRaises(DevicePolicyError) as caught:
                require_npu_capabilities()

        self.assertEqual(caught.exception.status, "unsupported_cpu")

    def test_missing_health_is_rejected_without_cpu_fallback(self):
        with trusted(capabilities(health=None)):
            with self.assertRaises(DevicePolicyError) as caught:
                require_npu_capabilities()

        self.assertEqual(caught.exception.status, "unsupported_unknown_health")

    def test_alarm_health_is_non_blocking_without_cpu_fallback(self):
        with trusted(capabilities(health="Alarm")):
            report = require_npu_capabilities()

        self.assertEqual(report["status"], "ready")
        self.assertEqual(report["health"], "alarm")
        self.assertIn("warning", report)
        self.assertIn("Alarm", report["warning"])

    def test_backbone_only_tfnet_is_rejected_as_partial_npu(self):
        with trusted(capabilities(tfnet="backbone_only")):
            with self.assertRaises(DevicePolicyError) as caught:
                require_npu_capabilities()

        self.assertEqual(caught.exception.status, "unsupported_partial_npu")

    def test_full_capability_report_is_ready_for_fake_backend(self):
        report = assess_npu_capabilities(capabilities())

        self.assertEqual(report["status"], "ready")
        self.assertEqual(report["components"]["tfnet"], "npu_full")

    def test_tfnet_entry_is_ready_when_all_stages_are_npu(self):
        with trusted(capabilities()):
            report = require_tfnet_deployment()

        self.assertEqual(report["status"], "ready")
        self.assertEqual(report["components"]["tfnet"], "npu_full")

    def test_boolean_environment_flags_cannot_claim_health(self):
        with patch.dict(os.environ, {"SIGNVERSION2_USE_NPU": "1", "SIGNVERSION2_REQUIRE_NPU": "0"}):
            with self.assertRaises(DevicePolicyError) as caught:
                require_npu_capabilities()

        self.assertEqual(caught.exception.status, "unsupported_unknown_hardware")
        self.assertEqual(caught.exception.report["source"], "not_probed")

    def test_production_gate_rejects_external_capability_mapping(self):
        try:
            require_npu_capabilities(
                capabilities={
                    "compute": "npu",
                    "health": "healthy",
                    "components": {"emotion": "npu_full", "face": "npu_full"},
                }
            )
        except TypeError:
            pass
        except Exception as exc:
            self.fail(f"external capability mapping reached the production gate: {type(exc).__name__}")
        else:
            self.fail("external capability mapping was accepted by the production gate")

    def test_untrusted_mapping_from_provider_is_not_a_capability_snapshot(self):
        with trusted({
            "compute": "npu",
            "health": "healthy",
            "components": {name: "npu_full" for name in ("tfnet", "emotion", "face")},
        }):
            with self.assertRaises(DevicePolicyError) as caught:
                require_npu_capabilities()

        self.assertEqual(caught.exception.status, "unsupported_unknown_hardware")

    def test_internal_provider_patch_is_the_only_test_capability_injection(self):
        try:
            with trusted(capabilities()):
                report = require_npu_capabilities()
        except DevicePolicyError as exc:
            self.fail(f"internal provider was ignored: {exc.status}")

        self.assertEqual(report["status"], "ready")
        self.assertEqual(report["source"], "test-fake-backend")

    def test_non_strict_om_creation_never_returns_none(self):
        from npu_runtime import try_create_om_session

        with patch.dict(os.environ, {"SIGNVERSION2_REQUIRE_NPU": "0"}):
            with self.assertRaises(DevicePolicyError) as caught:
                try_create_om_session(None)

        self.assertEqual(caught.exception.status, "unsupported_npu_runtime")

    def test_pipeline_enters_factory_only_for_full_npu_capability(self):
        providers = types.ModuleType("signserver.providers")

        class FakeProviderService:
            rewrite_provider = "fake"
            tts_provider = "fake"
            local_lora_adapter = None

            async def close(self):
                return None

            async def enrich(self, result, options, audio_dir):
                return result

        providers.ProviderService = FakeProviderService
        voices = types.ModuleType("signserver.voices")
        voices.get_available_voices = lambda gender, library: []
        with patch.dict(sys.modules, {"signserver.providers": providers, "signserver.voices": voices}):
            pipeline_module = importlib.import_module("signserver.pipeline")

        settings = types.SimpleNamespace(
            asset_dir=Path("."),
            use_npu=True,
            require_npu=True,
            torch_threads=2,
            emotion_frame_count=8,
        )
        pipeline = pipeline_module.TranslationPipeline(settings)
        factory_calls = []
        emotion_module = types.ModuleType("emotion_recognizer")
        emotion_module.EmotionRecognizer = lambda **kwargs: factory_calls.append("emotion")
        tfnet_module = types.ModuleType("TFNET.infer")
        tfnet_module.get_engine = lambda: factory_calls.append("tfnet")

        with trusted(capabilities()):
            with patch.dict(sys.modules, {"emotion_recognizer": emotion_module, "TFNET.infer": tfnet_module}):
                with self.assertRaises(pipeline_module.PipelineError) as caught:
                    pipeline.run([], {})

        self.assertIn("推理失败", str(caught.exception))
        self.assertEqual(factory_calls, ["emotion", "tfnet"])
        self.assertEqual(pipeline.status()["readiness"]["status"], "ready")

    def test_lifespan_degrades_without_models_and_keeps_static_and_health_available(self):
        factory_calls = []
        emotion_module = types.ModuleType("emotion_recognizer")
        emotion_module.EmotionRecognizer = lambda **kwargs: factory_calls.append("emotion")
        tfnet_module = types.ModuleType("TFNET.infer")
        tfnet_module.get_engine = lambda: factory_calls.append("tfnet")

        with patch.dict(sys.modules, fake_pil_modules()):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                from fastapi.testclient import TestClient
            from signserver.api import create_app
            from signserver.config import Settings
            from signserver.pipeline import PipelineError, TranslationPipeline

            with tempfile.TemporaryDirectory() as temp_dir:
                settings = Settings.from_env({"SIGNVERSION2_DATA_DIR": temp_dir})
                pipeline = TranslationPipeline(settings)
                fake_pil = fake_pil_modules()
                with patch.dict(
                    sys.modules,
                    {
                        **fake_pil,
                        "emotion_recognizer": emotion_module,
                        "TFNET.infer": tfnet_module,
                        "python_multipart": types.SimpleNamespace(__version__="0.0.20"),
                    },
                ):
                    with TestClient(create_app(settings, pipeline)) as client:
                        self.assertEqual(client.get("/health/live").status_code, 200)
                        ready = client.get("/health/ready")
                        self.assertEqual(ready.status_code, 503)
                        self.assertFalse(ready.json()["ready"])
                        self.assertEqual(client.get("/api/npu_status").status_code, 200)
                        self.assertEqual(client.get("/static/js/camera.js").status_code, 200)
                        self.assertEqual(pipeline.status()["worker"]["state"], "degraded")
                        self.assertEqual(
                            pipeline.status()["readiness"]["status"],
                            "unsupported_unknown_hardware",
                        )

                self.assertEqual(pipeline.status()["worker"]["state"], "closed")
                with self.assertRaises(PipelineError):
                    pipeline.run([], {})
                self.assertEqual(pipeline.status()["worker"]["state"], "degraded")

        self.assertEqual(factory_calls, [])

    def test_warmup_does_not_swallow_unexpected_programming_errors(self):
        from signserver.pipeline import TranslationPipeline

        settings = types.SimpleNamespace(
            asset_dir=Path("."),
            torch_threads=2,
            emotion_frame_count=8,
        )
        pipeline = TranslationPipeline(settings)

        def programming_error(_frames, _options):
            raise RuntimeError("programming bug")

        pipeline.run = programming_error
        with patch("signserver.pipeline.require_tfnet_deployment", return_value={"status": "ready"}):
            with patch.dict(sys.modules, fake_pil_modules()):
                with self.assertRaises(RuntimeError):
                    pipeline.warmup()

    def test_emotion_entry_rejects_external_snapshot_before_om_factory(self):
        fake_torch = types.ModuleType("torch")
        fake_torch.device = lambda value: value
        fake_cv2 = types.ModuleType("cv2")
        fake_torchvision = types.ModuleType("torchvision")
        fake_transforms = types.ModuleType("torchvision.transforms")
        fake_transforms.Compose = lambda items: items
        fake_torchvision.transforms = fake_transforms
        fake_numpy = types.ModuleType("numpy")
        fake_npu_runtime = types.ModuleType("npu_runtime")
        fake_npu_runtime.try_create_om_session = lambda path: object()
        dependencies = {
            **fake_pil_modules(),
            "torch": fake_torch,
            "cv2": fake_cv2,
            "numpy": fake_numpy,
            "torchvision": fake_torchvision,
            "torchvision.transforms": fake_transforms,
            "npu_runtime": fake_npu_runtime,
        }
        with patch.dict(sys.modules, dependencies):
            emotion_module = importlib.import_module("emotion_recognizer")
        factory_calls = []

        with patch.object(
            emotion_module,
            "try_create_om_session",
            side_effect=lambda path: factory_calls.append(path) or object(),
        ):
            with self.assertRaises(TypeError):
                emotion_module.EmotionRecognizer(
                    emotion_om_path="fake-emotion.om",
                    yolo_om_path="fake-face.om",
                    device_capabilities=capabilities(),
                )

        self.assertEqual(factory_calls, [])

    def test_deployment_config_rejects_cpu_selection(self):
        from signserver.config import Settings

        with self.assertRaises(ValueError) as caught:
            Settings.from_env({"SIGNVERSION2_USE_NPU": "0"})

        self.assertIn("unsupported_cpu", str(caught.exception))

    def test_deployment_config_rejects_non_strict_mode(self):
        from signserver.config import Settings

        with self.assertRaises(ValueError) as caught:
            Settings.from_env({"SIGNVERSION2_USE_NPU": "1", "SIGNVERSION2_REQUIRE_NPU": "0"})

        self.assertIn("unsupported_non_strict", str(caught.exception))

    def test_direct_realtime_entry_rejects_unsafe_capabilities_before_backend_calls(self):
        fake_cv2 = types.ModuleType("cv2")
        fake_numpy = types.ModuleType("numpy")
        fake_pil = types.ModuleType("PIL")
        fake_image = types.ModuleType("PIL.Image")
        fake_image_draw = types.ModuleType("PIL.ImageDraw")
        fake_image_font = types.ModuleType("PIL.ImageFont")
        fake_pil.Image = fake_image
        fake_pil.ImageDraw = fake_image_draw
        fake_pil.ImageFont = fake_image_font
        with patch.dict(
            sys.modules,
            {
                "cv2": fake_cv2,
                "numpy": fake_numpy,
                "PIL": fake_pil,
                "PIL.Image": fake_image,
                "PIL.ImageDraw": fake_image_draw,
                "PIL.ImageFont": fake_image_font,
            },
        ):
            realtime = importlib.import_module("device_realtime")

        class FakeBackend:
            def __init__(self):
                self.calls = []

            def predict_image_bytes(self, frames):
                self.calls.append("predict_image_bytes")
                raise AssertionError("fake sign backend must not be called")

            def recognize_from_images(self, images):
                self.calls.append("recognize_from_images")
                raise AssertionError("fake emotion backend must not be called")

            def generate_sentence(self, keywords, emotion):
                self.calls.append("generate_sentence")
                raise AssertionError("fake tts backend must not be called")

        cases = (
            ("unsupported_cpu", capabilities(compute="cpu")),
            ("unsupported_unknown_hardware", capabilities(compute="unknown")),
            ("unsupported_unknown_health", capabilities(health=None)),
            ("unsupported_partial_npu", capabilities(tfnet="backbone_only")),
        )
        for expected_status, device_capabilities in cases:
            with self.subTest(expected_status=expected_status):
                backend = FakeBackend()
                with trusted(device_capabilities):
                    with self.assertRaises(DevicePolicyError) as caught:
                        realtime.run_inference([], backend, backend, backend, False)
                self.assertEqual(caught.exception.status, expected_status)
                self.assertEqual(backend.calls, [])

        self.assertEqual(realtime.fallback_sentence(["你好"], "开心"), "你好")


if __name__ == "__main__":
    unittest.main()
