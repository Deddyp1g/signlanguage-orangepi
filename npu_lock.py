"""Small cross-process mutex for exclusive Ascend NPU graph execution."""

from __future__ import annotations

from contextlib import contextmanager
import errno
import os
from pathlib import Path
import threading
import time
from typing import Iterator

try:  # Linux board; unavailable on the Windows development machine.
    import fcntl
except ImportError:  # pragma: no cover - exercised only on Windows
    fcntl = None


class NpuDeviceBusy(TimeoutError):
    """The shared NPU lock could not be acquired before the deadline."""


_local_guard = threading.Lock()
_local_locks: dict[str, threading.Lock] = {}


def _lock_path(path: str | os.PathLike[str] | None) -> Path:
    value = path or os.environ.get("SIGNVERSION2_NPU_LOCK_PATH", "/run/lock/signversion2-npu.lock")
    return Path(value).expanduser()


def _local_lock(path: Path) -> threading.Lock:
    key = str(path.absolute())
    with _local_guard:
        return _local_locks.setdefault(key, threading.Lock())


@contextmanager
def npu_device_lock(
    path: str | os.PathLike[str] | None = None,
    *,
    timeout: float | None = None,
    poll_seconds: float = 0.02,
) -> Iterator[None]:
    """Acquire the same lock from the API, Pangu and TTS processes.

    The thread lock makes the behavior deterministic in local tests; ``flock``
    is the process-level part used on the Linux board.
    """

    target = _lock_path(path)
    if timeout is None:
        timeout = float(os.environ.get("SIGNVERSION2_NPU_LOCK_TIMEOUT", "120"))
    timeout = max(0.0, float(timeout))
    started = time.monotonic()
    local = _local_lock(target)
    while not local.acquire(blocking=False):
        if time.monotonic() - started >= timeout:
            raise NpuDeviceBusy(f"NPU lock busy: {target}")
        time.sleep(min(poll_seconds, max(0.001, timeout - (time.monotonic() - started))))

    handle = None
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        handle = target.open("a+b")
        if fcntl is not None:
            while True:
                try:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except OSError as exc:
                    if exc.errno not in (errno.EACCES, errno.EAGAIN):
                        raise
                    if time.monotonic() - started >= timeout:
                        raise NpuDeviceBusy(f"NPU lock busy: {target}") from exc
                    time.sleep(min(poll_seconds, max(0.001, timeout - (time.monotonic() - started))))
        yield
    finally:
        if handle is not None:
            if fcntl is not None:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            handle.close()
        local.release()
