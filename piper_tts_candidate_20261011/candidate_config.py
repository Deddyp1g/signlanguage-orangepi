"""Configuration and safety checks for the isolated Piper candidate."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
PRODUCTION_PORTS = (5002, 5003, 8001, 8002)


@dataclass(frozen=True)
class CandidateConfig:
    config_path: Path
    host: str
    port: int
    threads: int
    sid: int
    model_dir: Path
    model_path: Path
    model_sha256: str
    default_candidate: bool
    production_ports: tuple[int, ...]
    emotion_policy: str


def _model_path(model_dir: Path) -> Path:
    models = sorted(model_dir.glob("*.onnx"))
    if len(models) != 1:
        raise ValueError(f"expected exactly one ONNX model in {model_dir}, found {len(models)}")
    return models[0]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_config(path: str | Path | None = None) -> CandidateConfig:
    config_path = Path(path or ROOT / "config.json").resolve()
    raw: dict[str, Any] = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("configuration must be a JSON object")

    production_ports = tuple(sorted({int(p) for p in raw.get("production_ports", PRODUCTION_PORTS)}))
    port = int(raw.get("port", 18013))
    if port in production_ports:
        raise ValueError(f"production port {port} is protected")
    if port <= 0 or port > 65535:
        raise ValueError(f"invalid port {port}")

    threads = int(raw.get("threads", 2))
    if threads not in (1, 2):
        raise ValueError("threads must be 1 or 2")

    host = str(raw.get("host", "127.0.0.1"))
    if host not in ("127.0.0.1", "::1"):
        raise ValueError("isolated candidate must bind to loopback")

    model_dir = (config_path.parent / str(raw["model_dir"])).resolve()
    if not model_dir.is_dir():
        raise FileNotFoundError(f"model directory does not exist: {model_dir}")
    model_path = _model_path(model_dir)
    actual_hash = _sha256(model_path)
    expected_hash = str(raw.get("model_sha256", actual_hash)).lower()
    if actual_hash != expected_hash:
        raise ValueError(f"model SHA256 mismatch: expected {expected_hash}, got {actual_hash}")

    return CandidateConfig(
        config_path=config_path,
        host=host,
        port=port,
        threads=threads,
        sid=int(raw.get("sid", 0)),
        model_dir=model_dir,
        model_path=model_path,
        model_sha256=actual_hash,
        default_candidate=bool(raw.get("default_candidate", False)),
        production_ports=production_ports,
        emotion_policy=str(raw.get("emotion_policy", "speed_pitch_gain_dsp")),
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("config", nargs="?", type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    print(json.dumps({
        "config_path": str(config.config_path),
        "host": config.host,
        "port": config.port,
        "threads": config.threads,
        "sid": config.sid,
        "model_dir": str(config.model_dir),
        "model_path": str(config.model_path),
        "model_sha256": config.model_sha256,
        "default_candidate": config.default_candidate,
        "production_ports": list(config.production_ports),
        "emotion_policy": config.emotion_policy,
    }, ensure_ascii=False))
