from pathlib import Path

import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from candidate_config import load_config


def test_candidate_config_is_isolated_and_resolves_piper_model():
    config = load_config(ROOT / "config.json")

    assert config.port == 18013
    assert config.default_candidate is False
    assert config.model_dir.name == "vits-piper-zh_CN-xiao_ya-medium-int8"
    assert config.model_dir.is_dir()
    assert config.production_ports == (5002, 5003, 8001, 8002)


def test_candidate_config_rejects_protected_port(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(
        '{"port": 8001, "model_dir": "models/vits-piper-zh_CN-xiao_ya-medium-int8"}',
        encoding="utf-8",
    )

    try:
        load_config(path)
    except ValueError as error:
        assert "production port" in str(error)
    else:
        raise AssertionError("protected production port was accepted")
