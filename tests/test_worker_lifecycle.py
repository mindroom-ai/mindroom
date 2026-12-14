"""Tests for backend-neutral worker lifecycle helpers."""

from __future__ import annotations

import json
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, TextIO, cast

import pytest
from structlog.testing import capture_logs

from mindroom.workers import named as named_module
from mindroom.workers.backend import effective_idle_status, filter_and_sort_worker_handles
from mindroom.workers.backends import local as local_module
from mindroom.workers.backends._lifecycle import (
    WorkerLifecycleState,
    WorkerLocks,
    mark_worker_failed,
    mark_worker_idle,
    touch_worker_lifecycle,
)
from mindroom.workers.backends._metadata_store import save_worker_metadata
from mindroom.workers.backends.static_runner import StaticSandboxRunnerBackend
from mindroom.workers.models import WorkerHandle, WorkerSpec, WorkerStatus
from tests.support.common import SETTLE_TIMEOUT_SECONDS

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.workers.backend import WorkerBackend


def _handle(worker_key: str, *, status: WorkerStatus, last_used_at: float) -> WorkerHandle:
    return WorkerHandle(
        worker_id=f"worker-{worker_key}",
        worker_key=worker_key,
        endpoint="http://worker/api/sandbox-runner/execute",
        auth_token=None,
        status=status,
        backend_name="test",
        last_used_at=last_used_at,
        created_at=0.0,
    )


def test_worker_lock_is_shared_with_waiters_and_freed_after_they_finish() -> None:
    """Waiters keep the same live lock, but a finished key does not remain in the backend forever."""
    locks = WorkerLocks()
    worker_key = "test-worker"
    held = locks.for_key(worker_key)
    reference = weakref.ref(held)
    ready = threading.Event()

    def wait_for_lock() -> bool:
        lock = locks.for_key(worker_key)
        ready.set()
        with lock:
            return lock is reference()

    with ThreadPoolExecutor(max_workers=1) as pool:
        with held:
            waiter = pool.submit(wait_for_lock)
            assert ready.wait(timeout=SETTLE_TIMEOUT_SECONDS)
            assert locks.for_key(worker_key) is held
        assert waiter.result(timeout=SETTLE_TIMEOUT_SECONDS)
    del held
    assert reference() is None


def test_effective_idle_status_only_marks_ready_workers_idle_at_timeout_boundary() -> None:
    """Idle timeout presentation should only affect ready workers at or beyond the timeout."""
    assert effective_idle_status("ready", 10.0, 5.0, 14.99) == "ready"
    assert effective_idle_status("ready", 10.0, 5.0, 15.0) == "idle"
    assert effective_idle_status("starting", 10.0, 5.0, 20.0) == "starting"
    assert effective_idle_status("failed", 10.0, 5.0, 20.0) == "failed"


def test_filter_and_sort_worker_handles_hides_idle_workers_and_orders_by_recent_use() -> None:
    """Worker lists should preserve existing idle filtering and newest-first ordering."""
    handles = [
        _handle("old-ready", status="ready", last_used_at=10.0),
        _handle("idle", status="idle", last_used_at=30.0),
        _handle("new-ready", status="ready", last_used_at=20.0),
    ]

    assert [handle.worker_key for handle in filter_and_sort_worker_handles(handles, True)] == [
        "idle",
        "new-ready",
        "old-ready",
    ]
    assert [handle.worker_key for handle in filter_and_sort_worker_handles(handles, False)] == [
        "new-ready",
        "old-ready",
    ]


def test_touch_revives_idle_worker_to_ready() -> None:
    """Touching an idle worker brings it back to ready and refreshes last-used."""
    state = WorkerLifecycleState(created_at=1.0, last_used_at=1.0, status="idle")
    revived = touch_worker_lifecycle(state, now=50.0)
    assert revived.status == "ready"
    assert revived.last_used_at == 50.0


def test_touch_clears_stale_failure_reason_when_not_failed() -> None:
    """Reviving an idle worker clears a stale failure reason but keeps the count."""
    state = WorkerLifecycleState(
        created_at=1.0,
        last_used_at=1.0,
        status="idle",
        failure_count=2,
        failure_reason="boom",
    )
    revived = touch_worker_lifecycle(state, now=50.0)
    assert revived.status == "ready"
    assert revived.failure_reason is None
    assert revived.failure_count == 2


def test_touch_keeps_failed_status_and_reason() -> None:
    """A failed worker is not revived by a touch."""
    state = WorkerLifecycleState(created_at=1.0, last_used_at=1.0, status="failed", failure_reason="boom")
    touched = touch_worker_lifecycle(state, now=50.0)
    assert touched.status == "failed"
    assert touched.failure_reason == "boom"


def test_mark_idle_clears_failure_reason() -> None:
    """Idling a worker clears any leftover failure reason."""
    state = WorkerLifecycleState(created_at=1.0, last_used_at=1.0, status="ready", failure_reason="boom")
    idled = mark_worker_idle(state)
    assert idled.status == "idle"
    assert idled.failure_reason is None


def test_mark_failed_increments_count_and_records_reason() -> None:
    """Failing a worker records the reason and increments the failure count."""
    state = WorkerLifecycleState(created_at=1.0, last_used_at=1.0, status="ready", failure_count=1)
    failed = mark_worker_failed(state, now=9.0, failure_reason="kaboom")
    assert failed.status == "failed"
    assert failed.failure_count == 2
    assert failed.failure_reason == "kaboom"
    assert failed.last_used_at == 9.0


@pytest.mark.usefixtures("current_static_runner")
def test_static_backend_touch_revives_idle_worker() -> None:
    """The static backend adopts the helper: a touch revives an idled worker."""
    backend = StaticSandboxRunnerBackend(
        api_root="http://runner",
        auth_token="tok",  # noqa: S106
        idle_timeout_seconds=10.0,
    )
    backend.ensure_worker(WorkerSpec(worker_key="v1:t:shared:a"), now=0.0)

    idled = backend.cleanup_idle_workers(now=11.0)[0]
    assert idled.status == "idle"

    touched = backend.touch_worker("v1:t:shared:a", now=12.0)
    assert touched is not None
    assert touched.status == "ready"


@pytest.mark.usefixtures("current_static_runner")
def test_static_backend_touch_does_not_revive_failed_worker() -> None:
    """Touching a failed static worker keeps it failed (only idle revives)."""
    backend = StaticSandboxRunnerBackend(
        api_root="http://runner",
        auth_token="tok",  # noqa: S106
        idle_timeout_seconds=10.0,
    )
    backend.ensure_worker(WorkerSpec(worker_key="v1:t:shared:a"), now=0.0)
    backend.record_failure("v1:t:shared:a", "boom", now=0.0)

    touched = backend.touch_worker("v1:t:shared:a", now=1.0)
    assert touched is not None
    assert touched.status == "failed"
    assert touched.failure_reason == "boom"


def test_worker_backends_without_named_workers_use_safe_defaults(tmp_path: Path) -> None:
    """Shared and local runners report no named workers and cannot retire an exact worker."""
    key = "v1:t:shared:a"
    for backend in (
        StaticSandboxRunnerBackend(api_root="http://runner", auth_token=None),
        local_module._LocalWorkerBackend(
            worker_root=tmp_path / "workers",
            api_root="/api/sandbox-runner",
            idle_timeout_seconds=10.0,
        ),
    ):
        assert backend.named_workers_max == 0
        assert not backend.has_named_worker(key)
        assert backend.named_worker_keys() == frozenset()
        assert not hasattr(backend, "retire_worker")


def test_retiring_a_named_worker_without_a_capable_backend_logs_the_error() -> None:
    """An incapable backend takes the same logged failure path as a retirement that fails."""
    with capture_logs() as logs:
        named_module._retire_named_worker(cast("WorkerBackend", object()), "v1:t:shared:a")
    [warning] = logs
    assert warning["event"] == "named_worker_retire_failed"
    assert warning["log_level"] == "warning"


def test_local_backend_touch_revives_idle_worker_and_clears_failure(tmp_path: Path) -> None:
    """The local backend adopts the helper: a touch revives idle and clears stale failure."""
    backend = local_module._LocalWorkerBackend(
        worker_root=tmp_path / "workers",
        api_root="/api/sandbox-runner",
        idle_timeout_seconds=1800.0,
    )
    worker_key = "v1:t:shared:a"
    paths = local_module._local_worker_state_paths(worker_key, worker_root=backend.worker_root)
    paths.metadata_dir.mkdir(parents=True, exist_ok=True)
    save_worker_metadata(
        paths,
        local_module._LocalWorkerMetadata(
            worker_id="w",
            worker_key=worker_key,
            endpoint="/api/sandbox-runner/execute",
            backend_name=backend.backend_name,
            lifecycle=WorkerLifecycleState(created_at=0.0, last_used_at=0.0, status="idle", failure_reason="boom"),
        ),
    )

    touched = backend.touch_worker(worker_key, now=5.0)
    assert touched is not None
    assert touched.status == "ready"
    assert touched.failure_reason is None


def test_worker_metadata_stores_its_lifecycle_flat_beside_its_other_fields(tmp_path: Path) -> None:
    """A record round-trips through one flat sorted-key document, and a document with an unknown key is no record."""
    backend = local_module._LocalWorkerBackend(
        worker_root=tmp_path / "workers",
        api_root="/api/sandbox-runner",
        idle_timeout_seconds=1800.0,
    )
    paths = local_module._local_worker_state_paths("v1:t:shared:a", worker_root=backend.worker_root)
    metadata = backend._default_metadata("v1:t:shared:a", 1.0)
    metadata.lifecycle = mark_worker_failed(metadata.lifecycle, now=2.0, failure_reason="boom")
    save_worker_metadata(paths, metadata, ensure_root=True)

    document = json.loads(paths.metadata_file.read_text(encoding="utf-8"))
    assert list(document) == sorted(document)
    assert document == {
        "backend_name": "local_sandbox_runner",
        "created_at": 1.0,
        "endpoint": "/api/sandbox-runner/execute",
        "failure_count": 1,
        "failure_reason": "boom",
        "last_started_at": None,
        "last_used_at": 2.0,
        "startup_count": 0,
        "status": "failed",
        "worker_id": metadata.worker_id,
        "worker_key": "v1:t:shared:a",
    }
    assert backend._load_metadata(paths) == metadata

    paths.metadata_file.write_text(json.dumps({**document, "lifecycle": {}}), encoding="utf-8")
    assert backend._load_metadata(paths) is None


def test_worker_metadata_replace_preserves_previous_document_when_serialization_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed keepalive write must not truncate the identity used for worker retirement."""
    backend = local_module._LocalWorkerBackend(
        worker_root=tmp_path / "workers",
        api_root="/api/sandbox-runner",
        idle_timeout_seconds=1800.0,
    )
    paths = local_module._local_worker_state_paths("v1:t:shared:a", worker_root=backend.worker_root)
    save_worker_metadata(paths, backend._default_metadata("v1:t:shared:a", 1.0), ensure_root=True)
    original_bytes = paths.metadata_file.read_bytes()

    def fail_after_partial_write(_payload: object, stream: TextIO, **_kwargs: object) -> None:
        stream.write("{")
        msg = "serialization interrupted"
        raise RuntimeError(msg)

    monkeypatch.setattr(json, "dump", fail_after_partial_write)

    with pytest.raises(RuntimeError, match="serialization interrupted"):
        save_worker_metadata(paths, backend._default_metadata("v1:t:shared:a", 2.0))

    assert paths.metadata_file.read_bytes() == original_bytes
