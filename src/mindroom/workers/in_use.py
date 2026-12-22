"""What keeps a worker in use during idle cleanup.

Use resets a worker's idle clock. Before cleanup, ``maintain_leased_workers`` refreshes workers held by:

- a tool call or an HTTP request or WebSocket relayed to an app or plugin service in the worker
- a shell command moved to the background in a shell scope, until that scope finishes closing
- an unfinished worker-backed background script
- a live Computer viewer stream or an SSH connection in a fresh activity report

If a refresh raises, the pass stops nothing and the next scheduled pass tries again.
A detached process does not keep its worker in use on its own.
Backends decide when idle workers expire. Some workers also expire at a maximum age even while in use.
"""

from __future__ import annotations

import threading
from collections import Counter
from contextlib import contextmanager
from typing import TYPE_CHECKING

from mindroom.workers.backend import maintain_workers

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from mindroom.workers.backend import WorkerBackend
    from mindroom.workers.models import WorkerMaintenanceResult

__all__ = ["acquire_worker_in_flight", "maintain_leased_workers", "worker_call_in_flight"]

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


def _touch_workers_in_flight(backend: WorkerBackend) -> None:
    """Refresh every worker of this backend with a call in flight, immediately before idle cleanup."""
    with _lock:
        worker_keys = sorted(key for locator, key in _in_flight if locator == backend.cleanup_locator)
    for worker_key in worker_keys:
        backend.touch_worker(worker_key)


def maintain_leased_workers(
    manager: WorkerBackend,
    *,
    touch_live_workers: Callable[[WorkerBackend], None],
    held_worker_keys: frozenset[str],
) -> WorkerMaintenanceResult:
    """Refresh script, connection, and call workers, then run maintenance on the leased backend."""
    touch_live_workers(manager)
    for worker_key in held_worker_keys:
        manager.touch_worker(worker_key)
    _touch_workers_in_flight(manager)
    return maintain_workers(manager)
