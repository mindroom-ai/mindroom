"""Workers with a tool call in flight, which idle cleanup refreshes so it never reaps one mid-call."""

from __future__ import annotations

import threading
from collections import Counter
from contextlib import contextmanager
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from mindroom.workers.backend import WorkerBackend

__all__ = ["acquire_worker_in_flight", "touch_workers_in_flight", "worker_call_in_flight"]

_lock = threading.Lock()
# Keyed by the backend's cleanup locator, so a backend touches only its own workers.
_in_flight: Counter[tuple[str | None, str]] = Counter()


def acquire_worker_in_flight(backend: WorkerBackend, worker_key: str) -> Callable[[], None]:
    """Count one active use of *worker_key* and return an idempotent release function."""
    key = (backend.cleanup_locator, worker_key)
    with _lock:
        _in_flight[key] += 1
    released = False

    def release() -> None:
        nonlocal released
        with _lock:
            if released:
                return
            released = True
            _in_flight[key] -= 1
            if not _in_flight[key]:
                del _in_flight[key]

    return release


@contextmanager
def worker_call_in_flight(backend: WorkerBackend, worker_key: str) -> Iterator[None]:
    """Count one call on a worker while it runs; a long call outlasts any idle timeout."""
    release = acquire_worker_in_flight(backend, worker_key)
    try:
        yield
    finally:
        release()


def touch_workers_in_flight(backend: WorkerBackend) -> None:
    """Refresh every worker of this backend with a call in flight, immediately before idle cleanup."""
    with _lock:
        worker_keys = sorted(key for locator, key in _in_flight if locator == backend.cleanup_locator)
    for worker_key in worker_keys:
        backend.touch_worker(worker_key)
