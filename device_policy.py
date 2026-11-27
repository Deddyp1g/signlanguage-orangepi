"""部署侧设备能力门禁。

本模块不探测硬件，也不加载模型。没有受信的能力报告时一律返回未知，
部署入口必须在创建模型工厂或执行前调用相应的 ``require_*`` 函数。
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from typing import Iterable, Mapping
import os
import shutil
import subprocess
from pathlib import Path


DEFAULT_COMPONENTS = ("tfnet", "emotion", "face")
NPU_FULL = "npu_full"


def _token(value: object) -> str:
    if not isinstance(value, str):
        return "unknown"
    value = value.strip().lower()
    return value or "unknown"


@dataclass(frozen=True)
class DeviceCapabilities:
    """由受信后端提供的能力快照；环境变量不构成能力快照。"""

    compute: str | None = "unknown"
    health: str | None = "unknown"
    components: Mapping[str, str] = field(default_factory=dict)
    source: str = "not_probed"
    detail: str = ""

    def component_status(self, name: str) -> str:
        return _token(self.components.get(name))


class DevicePolicyError(RuntimeError):
    """可恢复的部署能力错误，调用方应保留服务和健康接口。"""

    def __init__(self, report: Mapping[str, object]):
        self.report = dict(report)
        self.status = str(self.report.get("status", "unsupported"))
        reason = str(self.report.get("reason", "部署能力不满足要求"))
        super().__init__(f"{self.status}: {reason}")


def unknown_capabilities() -> DeviceCapabilities:
    """返回未接入硬件探测接口时的保守快照。"""

    return DeviceCapabilities(
        compute="unknown",
        health="unknown",
        components={name: "unknown" for name in DEFAULT_COMPONENTS},
        source="not_probed",
        detail="未接入受信的 NPU 硬件与健康探测接口",
    )


def _get_trusted_device_capabilities() -> DeviceCapabilities:
    """Return the internal hardware capability provider's snapshot.

    Probe only local, executable evidence.  Environment variables and caller
    supplied mappings are deliberately not accepted as capability evidence.
    ``Alarm`` is retained as a warning by ``assess_npu_capabilities`` because
    the board's previously validated NPU path is allowed to run experimentally.
    """

    smi = shutil.which("npu-smi")
    if not smi:
        return unknown_capabilities()

    info_future_error = None
    health_future_error = None
    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="device-policy-probe") as executor:
        info_future = executor.submit(
            subprocess.run,
            [smi, "info", "-l"],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
        health_future = executor.submit(
            subprocess.run,
            [smi, "info", "-t", "health", "-i", "0", "-c", "0"],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
        wait((info_future, health_future))

        try:
            completed = info_future.result()
        except BaseException as exc:
            completed = None
            info_future_error = exc
        try:
            health_completed = health_future.result()
        except BaseException as exc:
            health_completed = None
            health_future_error = exc

    expected_probe_errors = (OSError, subprocess.SubprocessError)
    unexpected_errors = [
        error
        for error in (info_future_error, health_future_error)
        if error is not None and not isinstance(error, expected_probe_errors)
    ]
    if unexpected_errors:
        raise unexpected_errors[0]
    if info_future_error is not None or completed is None:
        return unknown_capabilities()
    output = f"{completed.stdout}\n{completed.stderr}"
    if completed.returncode != 0 or "NPU ID" not in output:
        return unknown_capabilities()

    if health_future_error is not None or health_completed is None:
        health_output = ""
    else:
        health_output = f"{health_completed.stdout}\n{health_completed.stderr}"
        if health_completed.returncode != 0:
            health_output = ""

    health_value = "unknown"
    for line in health_output.splitlines():
        label, separator, value = line.partition(":")
        if separator and label.strip().lower() == "health status":
            health_value = value.strip().lower()
            break
    if health_value == "alarm":
        health = "alarm"
    elif health_value in {"healthy", "ok"}:
        health = "healthy"
    else:
        health = "unknown"

    root = Path(__file__).resolve().parent
    models = root / "npu_models"
    tfnet_backend = os.getenv("SIGNVERSION2_TFNET_BACKEND", "monolithic").strip().lower()
    if tfnet_backend == "segmented":
        segmented_root = Path(
            os.getenv("SIGNVERSION2_TFNET_OM_DIR", str(models / "segments" / "board_om"))
        )
        tfnet_assets = (
            models / "tfnet_backbone_64.om",
            segmented_root / "tfnet_temporal_normal_64.om",
            segmented_root / "tfnet_temporal_spectral_64.om",
            segmented_root / "tfnet_temporal_fusion_64.om",
        )
    else:
        tfnet_assets = (models / "tfnet_backbone_64.om", models / "tfnet_temporal_64.om")
    components = {
        "tfnet": "npu_full" if all(path.exists() for path in tfnet_assets) else "unknown",
        "emotion": "npu_full" if (models / "emotion_resnet18.om").exists() else "unknown",
        "face": "npu_full" if (models / "yolov8n_face.om").exists() else "unknown",
    }
    return DeviceCapabilities(
        compute="npu",
        health=health,
        components=components,
        source="npu-smi+om-assets",
        detail="由本机 npu-smi 与固定项目 OM 资产探测得到",
    )


def _coerce(value: DeviceCapabilities | None) -> DeviceCapabilities:
    if value is None:
        return unknown_capabilities()
    if isinstance(value, DeviceCapabilities):
        return value
    raise TypeError("capabilities must be a DeviceCapabilities snapshot or None")


def _trusted_capabilities() -> DeviceCapabilities:
    value = _get_trusted_device_capabilities()
    if isinstance(value, DeviceCapabilities):
        return value
    return DeviceCapabilities(
        compute="unknown",
        health="unknown",
        components={name: "unknown" for name in DEFAULT_COMPONENTS},
        source="invalid_provider",
        detail="受信能力提供者未返回 DeviceCapabilities，已保守阻断部署模型。",
    )


def assess_npu_capabilities(
    capabilities: DeviceCapabilities | None = None,
    required_components: Iterable[str] = DEFAULT_COMPONENTS,
) -> dict[str, object]:
    """生成可审查的 NPU 就绪报告，不执行硬件探测或模型操作。"""

    caps = _coerce(capabilities)
    required = tuple(required_components)
    components = {name: caps.component_status(name) for name in required}
    compute = _token(caps.compute)
    health = _token(caps.health)
    report: dict[str, object] = {
        "status": "ready",
        "compute": compute,
        "health": health,
        "components": components,
        "source": caps.source,
        "detail": caps.detail,
    }

    if compute == "cpu":
        report.update(
            status="unsupported_cpu",
            reason="部署神经网络禁止选择 CPU；请提供受信的 NPU 能力报告后恢复。",
        )
    elif compute != "npu":
        report.update(
            status="unsupported_unknown_hardware",
            reason="硬件类型未知或未探测；未接入受信探测接口，拒绝继续加载模型。",
        )
    elif health not in {"healthy", "alarm"}:
        report.update(
            status="unsupported_unknown_health",
            reason="NPU 健康状态未知，禁止自动切换到 CPU；请完成健康探测后重试。",
        )
    else:
        if health == "alarm":
            report["warning"] = (
                "NPU 健康报告为 Alarm；按实验配置继续使用 NPU，"
                "但不将该状态视为硬件健康。"
            )
        incomplete = {name: status for name, status in components.items() if status != NPU_FULL}
        if incomplete:
            report.update(
                status="unsupported_partial_npu",
                reason=f"NPU 仅覆盖部分网络或能力未证明完整：{incomplete}。",
            )

    return report


def require_npu_capabilities(
    required_components: Iterable[str] = DEFAULT_COMPONENTS,
) -> dict[str, object]:
    report = assess_npu_capabilities(_trusted_capabilities(), required_components)
    if report["status"] != "ready":
        raise DevicePolicyError(report)
    return report


def assess_tfnet_deployment(
    capabilities: DeviceCapabilities | None = None,
) -> dict[str, object]:
    """评估当前 TFNET 实现；只有完整时序 OM 才能放行全链路。"""

    report = assess_npu_capabilities(capabilities, DEFAULT_COMPONENTS)
    if report["status"] == "ready" and report["components"].get("tfnet") != NPU_FULL:
        report = dict(report)
        report.update(
            status="unsupported_partial_npu",
            reason="当前 TFNET 缺少完整时序/分类 OM；视觉骨干 OM 不能代表全链路 NPU。",
        )
    return report


def require_tfnet_deployment() -> dict[str, object]:
    report = assess_tfnet_deployment(_trusted_capabilities())
    if report["status"] != "ready":
        raise DevicePolicyError(report)
    return report
