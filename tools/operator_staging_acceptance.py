"""Pure validation helpers for isolated Ascend operator staging.

These helpers deliberately do not load models, call ACL, or mutate services.
They only construct an explicit staging environment and fail closed when an
execution error is present in a receipt or log.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
import math
from typing import Any


_EXECUTION_CODE = "507011"
_EXECUTION_MARKERS = (
    "execute failed",
    "modelexecute",
    "model stream execute",
    "acl.mdl.execute",
)


def classify_runtime_errors(log_text: str) -> dict[str, Any]:
    """Classify model execution errors without treating missing logs as pass."""

    text = str(log_text or "")
    contexts = [
        line.strip()
        for line in text.splitlines()
        if _EXECUTION_CODE in line and line.strip()
    ]
    execution_failure = any(
        any(marker in line.lower() for marker in _EXECUTION_MARKERS)
        for line in contexts
    )
    return {
        "found": bool(contexts),
        "execution_failure": execution_failure,
        "occurrences": len(re.findall(rf"\b{_EXECUTION_CODE}\b", text)),
        "contexts": contexts,
    }


def build_staging_environment(
    *, app_dir: str, custom_spectral_om: str, staging_port: int
) -> dict[str, str]:
    """Return an explicit, NPU-only environment for a non-production process."""

    if not custom_spectral_om.endswith(".om"):
        raise ValueError("custom_spectral_om must point to an .om file")
    if not 1024 <= int(staging_port) <= 65535:
        raise ValueError("staging_port must be a valid non-privileged port")
    if int(staging_port) == 5002:
        raise ValueError("staging_port must not use the production API port 5002")
    return {
        "SIGNVERSION2_APP_DIR": str(app_dir),
        "SIGNVERSION2_PORT": str(int(staging_port)),
        "SIGNVERSION2_TFNET_BACKEND": "segmented",
        "SIGNVERSION2_TFNET_SPECTRAL_TEMPORAL_OM": str(custom_spectral_om),
        "SIGNVERSION2_USE_NPU": "1",
        "SIGNVERSION2_REQUIRE_NPU": "1",
        "SIGNVERSION2_USE_TFNET_BACKBONE_NPU": "1",
    }


def validate_acceptance_report(report: Mapping[str, Any]) -> None:
    """Fail closed unless every required staging evidence layer is present."""

    required_layers = (
        "file_loading",
        "npu_execution",
        "numerical_correctness",
        "performance",
        "end_to_end",
    )
    missing = [name for name in required_layers if name not in report]
    if missing:
        raise ValueError(f"missing acceptance layers: {', '.join(missing)}")
    file_loading = report["file_loading"]
    model_hash = str(file_loading.get("sha256", ""))

    npu_execution = report["npu_execution"]
    if npu_execution.get("status") != "pass":
        raise ValueError("npu_execution is not verified")
    if int(npu_execution.get("successful_calls", 0)) < 1:
        raise ValueError("npu_execution has no successful ACL calls")
    if "runtime_errors" not in npu_execution:
        raise ValueError("npu_execution requires an explicit runtime error scan")
    runtime_errors = npu_execution["runtime_errors"]
    if not isinstance(runtime_errors, Mapping):
        raise ValueError("npu_execution requires an explicit runtime error scan")
    if (
        runtime_errors.get("found") is not False
        or runtime_errors.get("execution_failure") is not False
        or runtime_errors.get("occurrences") != 0
        or runtime_errors.get("contexts") != []
    ):
        raise ValueError("npu_execution contains a model execution failure")
    if npu_execution.get("om_sha256") != model_hash:
        raise ValueError("npu_execution OM hash does not match loaded OM hash")

    if file_loading.get("status") != "pass":
        raise ValueError("file_loading must pass")
    loaded = file_loading.get("loaded")
    if not loaded or not any(str(item).lower().endswith(".om") for item in loaded):
        raise ValueError("file_loading must record the loaded OM artifact")
    if not re.fullmatch(r"[0-9a-fA-F]{64}", model_hash):
        raise ValueError("file_loading must bind the loaded OM SHA-256")
    if file_loading.get("artifact_kind") != "custom_om":
        raise ValueError("file_loading must identify a custom OM")
    candidate_hash = str(report.get("candidate_om_sha256", ""))
    if not re.fullmatch(r"[0-9a-fA-F]{64}", candidate_hash):
        raise ValueError("acceptance report must bind candidate_om_sha256")
    if candidate_hash.lower() != model_hash.lower():
        raise ValueError("candidate OM SHA-256 does not match loaded OM SHA-256")

    numerical = report["numerical_correctness"]
    if numerical.get("status") != "pass":
        raise ValueError("numerical_correctness is not verified")
    similarity = numerical.get("cosine_similarity")
    if (
        not isinstance(similarity, (int, float))
        or not math.isfinite(similarity)
        or not 0.0 <= similarity <= 1.0
    ):
        raise ValueError("numerical_correctness must include a finite cosine similarity")

    performance = report["performance"]
    if performance.get("status") not in {"measured", "pass"}:
        raise ValueError("performance is not measured")
    custom_p50 = performance.get("custom_p50_ms")
    standard_p50 = performance.get("standard_p50_ms")
    if (
        not isinstance(custom_p50, (int, float))
        or not isinstance(standard_p50, (int, float))
        or not math.isfinite(custom_p50)
        or not math.isfinite(standard_p50)
        or custom_p50 <= 0
        or standard_p50 <= 0
    ):
        raise ValueError("performance must include positive custom and standard p50 timings")
    if custom_p50 >= standard_p50:
        raise ValueError("custom operator performance advantage is not demonstrated")

    end_to_end = report["end_to_end"]
    if end_to_end.get("status") != "pass":
        raise ValueError("end_to_end is not verified")
    if (
        end_to_end.get("audio_valid") is not True
        or end_to_end.get("audio_playback_completed") is not True
        or end_to_end.get("frontend_displayed") is not True
        or end_to_end.get("emotion_applied") is not True
        or not str(end_to_end.get("emotion", "")).strip()
        or end_to_end.get("tfnet_backend") != "npu"
        or end_to_end.get("pangu_backend") != "npu"
        or end_to_end.get("om_sha256") != model_hash
    ):
        raise ValueError("end_to_end lacks verified NPU, subtitle, emotion, audio, or OM hash evidence")
