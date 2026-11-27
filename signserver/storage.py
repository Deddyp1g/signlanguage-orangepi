from __future__ import annotations

import io
import re
import threading
import time
import uuid
import warnings
from pathlib import Path
from typing import Callable

from PIL import Image, UnidentifiedImageError

AUDIO_NAME = re.compile(r'^audio_[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\.(?:mp3|wav)$')


class StoreError(Exception):
    def __init__(self, message: str, status_code: int = 400, code: str = 'invalid_input'):
        super().__init__(message)
        self.status_code = status_code
        self.code = code


class FrameStore:
    """Single-use, bounded recording sessions. All operations are atomic."""
    def __init__(self, max_bytes=32*1024*1024, max_sessions=8, ttl=120,
                 clock: Callable[[], float] = time.monotonic):
        self.max_bytes, self.max_sessions, self.ttl = max_bytes, max_sessions, ttl
        self._clock, self._lock = clock, threading.Lock()
        self._sessions: dict[str, tuple[float, list[bytes], int]] = {}
        self._bytes = 0

    def _expire(self):
        now = self._clock()
        for key in [k for k, (expires, _, _) in self._sessions.items() if expires <= now]:
            self._bytes -= self._sessions.pop(key)[2]

    def put(self, frames: list[bytes]) -> str:
        size = sum(map(len, frames))
        if not frames or size == 0:
            raise StoreError('没有可处理的图片')
        with self._lock:
            self._expire()
            if len(self._sessions) >= self.max_sessions or self._bytes + size > self.max_bytes:
                raise StoreError('录制缓存已满，请稍后重试', 429, 'cache_full')
            sid = str(uuid.uuid4())
            self._sessions[sid] = (self._clock() + self.ttl, frames, size)
            self._bytes += size
            return sid

    def take(self, sid: str) -> list[bytes]:
        with self._lock:
            self._expire()
            entry = self._sessions.pop(sid, None)
            if entry is None:
                raise StoreError('录制不存在、已处理或已过期，请重新录制', 404, 'session_missing')
            self._bytes -= entry[2]
            return entry[1]

    def discard(self, sid: str):
        with self._lock:
            entry = self._sessions.pop(sid, None)
            if entry:
                self._bytes -= entry[2]

    def stats(self):
        with self._lock:
            self._expire()
            return {'sessions': len(self._sessions), 'bytes': self._bytes}


def normalize_frames(frames: list[bytes], max_frames=52, max_frame_bytes=512*1024) -> list[bytes]:
    if not 1 <= len(frames) <= max_frames:
        raise StoreError(f'图片数量必须为 1–{max_frames}', 413, 'too_many_frames')
    normalized = []
    for raw in frames:
        if not raw or len(raw) > max_frame_bytes:
            raise StoreError('单帧超过大小限制', 413, 'frame_too_large')
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('error', Image.DecompressionBombWarning)
                with Image.open(io.BytesIO(raw)) as image:
                    if image.format not in {'JPEG', 'PNG'} or image.width * image.height > 4_000_000:
                        raise StoreError('仅支持不超过四百万像素的 JPEG/PNG 图片')
                    image.load()
                    if image.size == (256, 256) and image.mode == 'RGB' and image.format == 'JPEG':
                        normalized.append(raw)  # already normalized in the browser; avoid recompression
                    else:
                        resized = image.convert('RGB').resize((256, 256), Image.Resampling.BILINEAR)
                        out = io.BytesIO()
                        resized.save(out, format='JPEG', quality=85)
                        normalized.append(out.getvalue())
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
            raise StoreError('图片无法解码') from exc
    return normalized


def cleanup_audio(directory: Path, ttl: float = 600, now: float | None = None) -> int:
    now = time.time() if now is None else now
    count = 0
    for path in directory.iterdir():
        if AUDIO_NAME.fullmatch(path.name) and not path.is_symlink() and path.is_file():
            try:
                if now - path.stat().st_mtime > ttl:
                    path.unlink()
                    count += 1
            except FileNotFoundError:
                pass
    return count
