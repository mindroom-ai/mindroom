"""What keeps a worker in use, and the cleanup pass that can stop idle workers.

A worker can expire once it goes unused for its idle timeout. Each use resets that clock, and
``maintain_leased_workers`` resets it again before cleanup for the workers one of these holds:

- a tool call executing in the worker, also as a background job,
  or a request or stream relayed to an app or plugin service
- a shell command that moved to the background, until the turn, subagent run, or voice call
  that started it has cleaned up
- an unfinished background script that runs in the worker
- an open Computer viewer stream, or an SSH connection its gateway recently reported as open

If a reset raises an error, the pass stops nothing and the next scheduled pass tries again.
An attached terminal viewer instead marks its worker used every minute (``terminal/client.py``).
A process that a finished call left behind does not keep its worker on its own.
Some workers also end at a maximum age, even in use. The backends own the timeouts and that age.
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
    """Refresh every worker in use, then run the backend's maintenance pass on a leased manager.

    ``touch_live_workers`` refreshes the workers of unfinished background scripts.
    ``held_worker_keys`` are the workers a Computer viewer or an SSH connection holds open.
    The pass cleans idle workers and, on Kubernetes, reconciles drifted pod templates.
    """
    touch_live_workers(manager)
    for worker_key in held_worker_keys:
        manager.touch_worker(worker_key)
    _touch_workers_in_flight(manager)
    return maintain_workers(manager)
