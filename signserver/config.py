from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping


@dataclass(frozen=True)
class Settings:
    source_dir: Path
    asset_dir: Path
    data_dir: Path
    host: str = '127.0.0.1'
    port: int = 5002
    api_token: str = field(default='', repr=False)
    use_npu: bool = True
    require_npu: bool = True
    torch_threads: int = 2
    max_upload_bytes: int = 12 * 1024 * 1024
    max_frame_bytes: int = 512 * 1024
    max_frames: int = 52
    max_record_seconds: int = 12
    emotion_frame_count: int = 8
    cache_bytes: int = 32 * 1024 * 1024
    cache_sessions: int = 8
    cache_ttl: float = 120
    queue_size: int = 1
    job_ttl: float = 180
    max_jobs: int = 32
    inference_timeout: float = 15
    startup_timeout: float = 90
    enhancement_timeout: float = 4
    candidate_beam_width: int = 10
    candidate_top_n: int = 3
    candidate_token_prune_top_k: int = 32
    audio_ttl: float = 600
    allowed_hosts: tuple[str, ...] = ('127.0.0.1', 'localhost', '[::1]', 'testserver')

    def __post_init__(self):
        if not self.use_npu:
            raise ValueError('unsupported_cpu: 部署神经网络禁止选择 CPU')
        if not self.require_npu:
            raise ValueError('unsupported_non_strict: 部署禁止隐式 CPU fallback')
        if self.candidate_top_n > self.candidate_beam_width:
            raise ValueError('CANDIDATE_TOP_N must not exceed CANDIDATE_BEAM_WIDTH')

    @property
    def audio_dir(self) -> Path:
        return self.data_dir / 'audio'

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> 'Settings':
        env = os.environ if env is None else env
        base = Path(__file__).resolve().parent.parent

        def boolean(key: str, default: bool) -> bool:
            raw = env.get(key, str(int(default))).lower()
            if raw not in {'1', '0', 'yes', 'no', 'true', 'false', 'on', 'off'}:
                raise ValueError(f'{key} must be a boolean')
            return raw in {'1', 'yes', 'true', 'on'}

        def number(key: str, default: float, low: float, high: float, integer=False):
            value = (int if integer else float)(env.get('SIGNVERSION2_' + key, default))
            if not low <= value <= high:
                raise ValueError(f'SIGNVERSION2_{key} outside [{low}, {high}]')
            return value

        host = env.get('SIGNVERSION2_HOST', '127.0.0.1')
        token = env.get('SIGNVERSION2_API_TOKEN', '')
        if host not in {'localhost', '127.0.0.1', '::1'} and not token:
            raise ValueError('Remote binding requires SIGNVERSION2_API_TOKEN')
        use_npu = boolean('SIGNVERSION2_USE_NPU', True)
        require_npu = boolean('SIGNVERSION2_REQUIRE_NPU', use_npu)
        if not use_npu:
            raise ValueError('unsupported_cpu: SIGNVERSION2_USE_NPU=0 被部署策略拒绝')
        if not require_npu:
            raise ValueError('unsupported_non_strict: SIGNVERSION2_REQUIRE_NPU=0 被部署策略拒绝')
        hosts = tuple(x.strip() for x in env.get('SIGNVERSION2_ALLOWED_HOSTS', '127.0.0.1,localhost,[::1],testserver').split(',') if x.strip())
        if '*' in hosts:
            raise ValueError('ALLOWED_HOSTS must list explicit host names')
        return cls(
            source_dir=base,
            asset_dir=Path(env.get('SIGNVERSION2_ASSET_DIR', str(base))).resolve(),
            data_dir=Path(env.get('SIGNVERSION2_DATA_DIR', str(base / 'runtime'))).resolve(),
            host=host, port=number('PORT', 5002, 1024, 65535, True), api_token=token,
            use_npu=use_npu, require_npu=require_npu,
            torch_threads=number('TORCH_THREADS', 2, 1, 8, True),
            queue_size=number('QUEUE_SIZE', 1, 1, 8, True),
            emotion_frame_count=number('EMOTION_FRAME_COUNT', 8, 1, 52, True),
            inference_timeout=number('INFERENCE_TIMEOUT', 15, .1, 120),
            startup_timeout=number('STARTUP_TIMEOUT', 90, 1, 300),
            enhancement_timeout=number('ENHANCEMENT_TIMEOUT', 4, .1, 180),
            candidate_beam_width=number('CANDIDATE_BEAM_WIDTH', 10, 1, 64, True),
            candidate_top_n=number('CANDIDATE_TOP_N', 3, 1, 16, True),
            candidate_token_prune_top_k=number('CANDIDATE_TOKEN_PRUNE_TOP_K', 32, 1, 128, True),
            allowed_hosts=hosts,
        )

    def worker_config(self) -> dict:
        return {'asset_dir': str(self.asset_dir), 'use_npu': self.use_npu,
                'require_npu': self.require_npu, 'torch_threads': self.torch_threads,
                'candidate_beam_width': self.candidate_beam_width,
                'candidate_top_n': self.candidate_top_n,
                'candidate_token_prune_top_k': self.candidate_token_prune_top_k}
