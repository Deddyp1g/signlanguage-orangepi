import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEPLOYMENT_DOCS = (
    ROOT / "NPU_DEPLOY.md",
    ROOT / "STANDALONE_DEVICE.md",
    ROOT / "DEPLOY_SUMMARY_2026-05-09.md",
)


def test_deployment_scripts_prefer_the_project_virtualenv():
    for script_name in ("run_kiosk_app.sh", "check_npu_ready.sh"):
        script = (ROOT / "scripts" / script_name).read_text(encoding="utf-8")
        assert 'PYTHON_BIN="${SIGNVERSION2_PYTHON:-$APP_DIR/.venv/bin/python}"' in script


def test_requirements_keep_numpy_compatible_with_cann_acl():
    requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    assert "numpy>=1.26,<2" in requirements
    assert "opencv-python==4.10.0.84" in requirements


def test_requirements_declare_pillow_for_image_api_modules():
    requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    assert "Pillow>=10,<12" in requirements


def test_cuda_training_requirements_declare_safetensors_for_pangu_weights():
    requirements = (ROOT / "requirements-training-cuda.txt").read_text(encoding="utf-8")
    assert "safetensors==0.8.0" in requirements


def test_deployment_docs_are_fail_closed_about_unavailable_npu():
    docs = "\n".join(path.read_text(encoding="utf-8") for path in DEPLOYMENT_DOCS)
    forbidden = (
        "falls back to",
        "CPU fallback",
        "回退到 CPU",
        "强制 CPU 测试",
        "NPU/CPU 推理",
        "PyTorch CPU 路径",
    )
    for phrase in forbidden:
        assert phrase not in docs
    assert "不得继续启动" in docs
    assert "CPU 神经网络推理不受支持" in docs


class DeploymentServiceContractTests(unittest.TestCase):
    def test_kiosk_can_defer_backend_ownership_to_api_service(self):
        script = (ROOT / "scripts" / "run_kiosk_app.sh").read_text(encoding="utf-8")
        self.assertIn('MANAGE_API="${SIGNVERSION2_MANAGE_API:-1}"', script)
        self.assertIn('if [[ "$MANAGE_API" == "1" ]]', script)

    def test_api_service_script_uses_project_virtualenv_and_exec(self):
        script_path = ROOT / "scripts" / "run_api_service.sh"
        self.assertTrue(script_path.is_file())
        script = script_path.read_text(encoding="utf-8")
        self.assertIn('PYTHON_BIN="${SIGNVERSION2_PYTHON:-$APP_DIR/.venv/bin/python}"', script)
        self.assertIn('exec "$PYTHON_BIN" -m signserver.main', script)

    def test_api_unit_checks_npu_before_starting_the_service(self):
        unit_path = ROOT / "scripts" / "signversion2-api.service"
        self.assertTrue(unit_path.is_file())
        unit = unit_path.read_text(encoding="utf-8")
        self.assertIn("ExecStartPre=/opt/signlanguage-orangepi/scripts/check_npu_ready.sh", unit)
        self.assertIn("ExecStart=/opt/signlanguage-orangepi/scripts/run_api_service.sh", unit)
        self.assertIn("Restart=on-failure", unit)
        self.assertIn("WantedBy=multi-user.target", unit)

    def test_direct_service_launchers_run_the_npu_readiness_gate(self):
        for script_name in ("run_api_service.sh", "run_kiosk_app.sh"):
            script = (ROOT / "scripts" / script_name).read_text(encoding="utf-8")
            self.assertIn('CHECK_SCRIPT="$APP_DIR/scripts/check_npu_ready.sh"', script)
            self.assertIn('"$CHECK_SCRIPT"', script)
            self.assertNotIn("SIGNVERSION2_REQUIRE_NPU=0", script)
            self.assertNotIn("SIGNVERSION2_USE_TFNET_BACKBONE_NPU=0", script)

    def test_direct_service_launchers_default_to_segmented_tfnet_backend(self):
        for script_name in ("run_api_service.sh", "run_kiosk_app.sh"):
            script = (ROOT / "scripts" / script_name).read_text(encoding="utf-8")
            self.assertIn(
                'SIGNVERSION2_TFNET_BACKEND="${SIGNVERSION2_TFNET_BACKEND:-segmented}"',
                script,
            )
            self.assertIn("SIGNVERSION2_TFNET_OM_DIR", script)

    def test_npu_readiness_check_validates_segmented_tfnet_assets(self):
        script = (ROOT / "scripts" / "check_npu_ready.sh").read_text(encoding="utf-8")
        for name in (
            "tfnet_temporal_normal_64.om",
            "tfnet_temporal_spectral_64.om",
            "tfnet_temporal_fusion_64.om",
        ):
            self.assertIn(name, script)
        self.assertIn("SIGNVERSION2_TFNET_BACKEND", script)

    def test_board_validation_tools_use_segmented_backend_and_om_metadata_dtypes(self):
        npu_tool = (ROOT / "tools" / "board_validate_npu.py").read_text(encoding="utf-8")
        pipeline_tool = (ROOT / "tools" / "board_validate_pipeline.py").read_text(encoding="utf-8")
        self.assertIn("tfnet_temporal_normal_64.om", npu_tool)
        self.assertIn("tfnet_temporal_spectral_64.om", npu_tool)
        self.assertIn("tfnet_temporal_fusion_64.om", npu_tool)
        self.assertIn("session.warmup()", npu_tool)
        self.assertIn('SIGNVERSION2_TFNET_BACKEND", "segmented"', pipeline_tool)

    def test_x_kiosk_entry_delegates_to_the_guarded_kiosk_launcher(self):
        script = (ROOT / "scripts" / "start_x_kiosk.sh").read_text(encoding="utf-8")
        self.assertIn("exec /opt/signlanguage-orangepi/scripts/run_kiosk_app.sh", script)

    def test_legacy_cpu_unit_is_retired_fail_closed(self):
        unit_path = ROOT / "scripts" / "signversion2-cpu.service"
        self.assertTrue(unit_path.is_file())
        unit = unit_path.read_text(encoding="utf-8")
        self.assertIn("CPU 回退入口已停用", unit)
        self.assertIn("ExecStart=/bin/sh -c", unit)
        self.assertNotIn("Environment=SIGNVERSION2_USE_NPU=0", unit)
        self.assertNotIn("Environment=SIGNVERSION2_REQUIRE_NPU=0", unit)
        self.assertNotIn("Environment=SIGNVERSION2_USE_TFNET_BACKBONE_NPU=0", unit)

    def test_http_smoke_must_fail_when_job_fails(self):
        script = (ROOT / "tools" / "board_http_smoke.py").read_text(encoding="utf-8")
        self.assertIn("raise RuntimeError", script)
        self.assertIn("job.get(\"status\") == \"failed\"", script)

    def test_spectral_v2_board_conversion_uses_the_generated_standard_branch(self):
        script = (ROOT / "scripts" / "convert_tfnet_spectral_v2_board.sh").read_text(encoding="utf-8")
        self.assertIn('SEGMENT_DIR="${SIGNVERSION2_SEGMENT_DIR:-${MODEL_DIR}/segments}"', script)
        self.assertIn('STANDARD_ONNX="${SIGNVERSION2_STANDARD_SPECTRAL_ONNX:-${SEGMENT_DIR}/tfnet_temporal_spectral_64.onnx}"', script)
        self.assertIn('CUSTOM_ONNX="${MODEL_DIR}/tfnet_temporal_spectral_v2_custom.onnx"', script)
        self.assertIn('[[ ! -s "${STANDARD_ONNX}" ]]', script)
        self.assertIn('[[ ! -s "${CUSTOM_ONNX}" ]]', script)
        self.assertIn('--model="${STANDARD_ONNX}"', script)
        self.assertIn('--model="${CUSTOM_ONNX}"', script)

    def test_segmented_board_conversion_covers_the_complete_tfnet_graph(self):
        script_path = ROOT / "scripts" / "convert_tfnet_segments_board.sh"
        self.assertTrue(script_path.is_file())
        script = script_path.read_text(encoding="utf-8")
        for name in (
            "tfnet_temporal_normal_64",
            "tfnet_temporal_spectral_64",
            "tfnet_temporal_spectral_v2_custom",
            "tfnet_temporal_fusion_64",
        ):
            self.assertIn(name, script)
        self.assertIn("SIGNVERSION2_TFNET_BACKEND=segmented", script)

    def test_segmented_board_conversion_discovers_local_custom_opp_environment(self):
        script = (ROOT / "scripts" / "convert_tfnet_segments_board.sh").read_text(encoding="utf-8")
        self.assertIn("build_out/makepkg/set_env.bash", script)
        self.assertIn("SIGNVERSION2_CUSTOM_OPP_ENV", script)
        self.assertIn("ASCEND_CUSTOM_OPP_PATH", script)

    def test_board_acceptance_orchestrator_is_fail_closed_and_runs_custom_comparison(self):
        script_path = ROOT / "scripts" / "board_acceptance.sh"
        self.assertTrue(script_path.is_file())
        script = script_path.read_text(encoding="utf-8")
        for command in (
            "convert_tfnet_segments_board.sh",
            "check_npu_ready.sh",
            "board_validate_npu.py",
            "benchmark_tfnet_segmented_pipeline.py",
            "board_validate_pipeline.py",
        ):
            self.assertIn(command, script)
        self.assertIn("--repeat 100", script)
        self.assertIn("SIGNVERSION2_REQUIRE_NPU=1", script)
        self.assertIn("SIGNVERSION2_TFNET_BACKEND=segmented", script)
