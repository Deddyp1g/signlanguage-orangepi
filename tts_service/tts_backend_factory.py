"""Bridge the HTTP runtime configuration to the board-owned CosyVoice backend."""

from __future__ import annotations

import importlib
import os
from typing import Any


DEFAULT_ROOT = "/opt/signlanguage-orangepi/tts_backend_step1"
DEFAULT_WEIGHTS_DIR = "/opt/signlanguage-orangepi/tts_backend_step1/text_deps/cosyvoice_inputs"
DEFAULT_MODEL_DIR = "/opt/signlanguage-orangepi/models/tts/CosyVoice-300M-Instruct"


def create_backend(config: Any) -> Any:
    """Construct the backend without importing it until the service loads it."""
    module = importlib.import_module("tts_cosyvoice_om_backend")
    backend_type = getattr(module, "CosyVoiceOmBackend")

    root = os.environ.get("SIGNVERSION2_TTS_ROOT") or DEFAULT_ROOT
    weights_dir = os.environ.get("SIGNVERSION2_TTS_WEIGHTS_DIR") or DEFAULT_WEIGHTS_DIR
    model_dir = os.environ.get("SIGNVERSION2_TTS_MODEL_DIR") or DEFAULT_MODEL_DIR
    options: dict[str, Any] = {
        "weights_dir": weights_dir,
        "model_dir": model_dir,
        "device_id": config.device_id,
    }
    for env_name, option_name in (
        ("SIGNVERSION2_TTS_OM_DIR", "om_dir"),
        ("SIGNVERSION2_TTS_BOARD_VALIDATION", "board_validation"),
    ):
        value = os.environ.get(env_name)
        if value:
            options[option_name] = value

    return backend_type(root, **options)
