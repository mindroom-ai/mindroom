"""Tests for the dashboard API's lifespan inside `mindroom run`."""

from __future__ import annotations

import asyncio
import threading
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import FastAPI

from mindroom import constants
from mindroom.api import config_lifecycle, main
from mindroom.workers import runtime as worker_runtime
from mindroom.workers.backends import docker as docker_backend_module
from mindroom.workers.backends.docker import _DockerWorkerBackend
from mindroom.workers.models import ConfiguredWorkerBackend, WorkerMaintenanceResult, WorkerSpec
from mindroom.workers.runtime import (
    bind_worker_launch_config_source,
    idle_worker_cleanup_runs,
    lease_primary_worker_manager,
    shutdown_primary_worker_manager,
    worker_cleanup_interval_seconds,
)
from tests.runtime_fakes import bind_test_embedded_runtime
from tests.test_docker_worker_backend import _FakeDockerClient, _FakeDockerError, _FakeImage, _FakeNotFoundError

if TYPE_CHECKING:
    from collections.abc import Coroutine
    from pathlib import Path

    from mindroom.workers.models import WorkerHandle

_DOCKER_WORKER_IMAGE = "ghcr.io/mindroom-ai/mindroom:latest"
_AUXILIARY_SCRATCH_ENV = {
    "MINDROOM_SCRATCH_WORKER_BACKEND": "kubernetes",
    "MINDROOM_KUBERNETES_SCRATCH_WORKER_URL_TEMPLATE": "https://{worker}.scratch.example.org",
    "MINDROOM_SCRATCH_WORKER_AUTH_TOKEN": "test-scratch",
    "MINDROOM_SANDBOX_PROXY_TOKEN": "test-docker",
}


def _api_app(tmp_path: Path) -> FastAPI:
    runtime_paths = constants.resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "data",
        process_env={},
    )
    api_app = FastAPI()
    main.initialize_api_app(api_app, runtime_paths)
    return api_app


def _scratch_paths(api_app: FastAPI, **overrides: str) -> constants.RuntimePaths:
    paths = main._app_runtime_paths(api_app)
    return replace(
        paths,
        process_env={**paths.process_env, "MINDROOM_WORKER_BACKEND": "docker", **_AUXILIARY_SCRATCH_ENV, **overrides},
    )


@pytest.mark.asyncio
async def test_the_api_refuses_to_serve_outside_mindroom_run(tmp_path: Path) -> None:
    """Served without the runtime `mindroom run` lends it, the dashboard API fails at startup instead of serving."""
    api_app = _api_app(tmp_path)

    with pytest.raises(RuntimeError, match="only inside `mindroom run`"):
        async with main._lifespan(api_app):
            pytest.fail("the API served without a runtime")


@pytest.mark.asyncio
async def test_the_lifespan_leaves_config_loads_to_mindroom_run(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """`mindroom run` published its config load before serving the API and publishes every later load itself.

    Idle-worker cleanup keeps the workers of the runtime's live background scripts.
    """
    api_app = _api_app(tmp_path)

    def keep_live_script_workers(_backend: object) -> None:
        pass

    bind_test_embedded_runtime(api_app, script_worker_keepalive=keep_live_script_workers)
    snapshot_before = main._app_context(api_app)
    ran: dict[bool, object] = {}
    stopped: set[bool] = set()

    async def record_cleanup(
        stop_event: asyncio.Event,
        _app: FastAPI,
        *,
        touch_live_workers: object,
        auxiliary_scratch: bool = False,
    ) -> None:
        ran[auxiliary_scratch] = touch_live_workers
        try:
            await stop_event.wait()
        finally:
            stopped.add(auxiliary_scratch)

    monkeypatch.setattr(main, "_worker_cleanup_loop", record_cleanup)

    async with main._lifespan(api_app):
        await asyncio.sleep(0)

    assert ran.keys() == stopped == {False, True}
    assert ran[False] is keep_live_script_workers
    assert ran[True] is not keep_live_script_workers
    assert main._app_context(api_app) is snapshot_before


@pytest.mark.asyncio
@pytest.mark.parametrize("auxiliary_failure", [True, False], ids=["scratch", "primary"])
async def test_lifespan_reports_cleanup_failures_by_lane(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    auxiliary_failure: bool,
) -> None:
    """Scratch failure only logs; primary failure surfaces on shutdown without skipping teardown."""
    api_app = _api_app(tmp_path)
    paths = _scratch_paths(api_app, MINDROOM_WORKER_CLEANUP_INTERVAL_SECONDS="60")
    main.initialize_api_app(api_app, paths)
    bind_test_embedded_runtime(api_app)
    failed = asyncio.Event()
    logger = Mock()
    close_dictation = AsyncMock()
    message = "unexpected worker cleanup failure"

    def interval(runtime_paths: constants.RuntimePaths, *, auxiliary_scratch: bool = False) -> float:
        if auxiliary_scratch is auxiliary_failure:
            failed.set()
            raise RuntimeError(message)
        return worker_cleanup_interval_seconds(runtime_paths, auxiliary_scratch=auxiliary_scratch)

    monkeypatch.setattr(main, "worker_cleanup_interval_seconds", interval)
    monkeypatch.setattr(main, "logger", logger)
    monkeypatch.setattr(main, "close_dictation_http_client", close_dictation)

    with nullcontext() if auxiliary_failure else pytest.raises(RuntimeError, match=message):
        async with main._lifespan(api_app), asyncio.timeout(2):
            await failed.wait()
            assert idle_worker_cleanup_runs(paths) is auxiliary_failure
            assert idle_worker_cleanup_runs(paths, auxiliary_scratch=True) is not auxiliary_failure

    if auxiliary_failure:
        logger.exception.assert_called_once_with("Auxiliary scratch cleanup loop stopped unexpectedly")
    else:
        logger.exception.assert_not_called()
    close_dictation.assert_awaited_once_with(api_app)
    assert not idle_worker_cleanup_runs(paths)
    assert not idle_worker_cleanup_runs(paths, auxiliary_scratch=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("auxiliary_scratch", "overrides", "interval"),
    [
        pytest.param(False, {}, 0.0, id="docker-unset"),
        pytest.param(True, {}, 30.0, id="auxiliary-unset"),
        pytest.param(False, {"MINDROOM_WORKER_CLEANUP_INTERVAL_SECONDS": "60"}, 60.0, id="docker-enabled"),
        pytest.param(
            True,
            {"MINDROOM_WORKER_BACKEND": "kubernetes", "MINDROOM_WORKER_CLEANUP_INTERVAL_SECONDS": "60"},
            0.0,
            id="exclusive-kubernetes-is-not-auxiliary",
        ),
    ],
)
async def test_cleanup_loop_dispatch_and_ownership_are_lane_specific(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    auxiliary_scratch: bool,
    overrides: dict[str, str],
    interval: float,
) -> None:
    """The real loop observes runtime changes and cleans only its own configured lane."""
    api_app = _api_app(tmp_path)
    default_docker = replace(main._app_runtime_paths(api_app), process_env={"MINDROOM_WORKER_BACKEND": "docker"})
    main.initialize_api_app(api_app, default_docker)
    paths = _scratch_paths(api_app, **overrides)
    ordinary_enabled = _scratch_paths(api_app, MINDROOM_WORKER_CLEANUP_INTERVAL_SECONDS="60")
    maintain_workers = Mock(return_value=WorkerMaintenanceResult((), ()))
    lease = Mock(
        return_value=nullcontext(SimpleNamespace(cleanup_locator="local:test", maintain_workers=maintain_workers)),
    )
    monkeypatch.setattr(main, "lease_configured_primary_worker_manager", lease)
    delays: asyncio.Queue[float] = asyncio.Queue()
    tick = asyncio.Event()

    async def advance_timer(waiter: Coroutine[object, object, bool], *, timeout: float) -> bool:  # noqa: ASYNC109
        try:
            delays.put_nowait(timeout)
            await tick.wait()
            tick.clear()
        finally:
            waiter.close()
        raise TimeoutError

    monkeypatch.setattr(asyncio, "wait_for", advance_timer)
    task = asyncio.create_task(
        main._worker_cleanup_loop(
            asyncio.Event(),
            api_app,
            touch_live_workers=lambda _backend: None,
            auxiliary_scratch=auxiliary_scratch,
        ),
    )
    try:
        async with asyncio.timeout(2):
            assert await delays.get() == 1.0  # No opt-in and no ordinary interval: just poll for changes.
            main.initialize_api_app(api_app, paths)
            tick.set()
            assert await delays.get() == (interval or 1.0)
            lease.assert_not_called()
            assert idle_worker_cleanup_runs(ordinary_enabled) is (not auxiliary_scratch)
            assert idle_worker_cleanup_runs(paths) is (not auxiliary_scratch and bool(interval))
            assert idle_worker_cleanup_runs(paths, auxiliary_scratch=True) is (auxiliary_scratch and bool(interval))

            tick.set()
            assert await delays.get() == (interval or 1.0)
            if interval:
                lease.assert_called_once_with(paths, auxiliary_scratch=auxiliary_scratch)
                maintain_workers.assert_called_once_with(now=None)

            main.initialize_api_app(api_app, default_docker)
            tick.set()  # Even a pending cleanup tick must honor disabling the lane.
            assert await delays.get() == 1.0
            assert lease.call_count == int(bool(interval))
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    assert not idle_worker_cleanup_runs(ordinary_enabled)
    assert not idle_worker_cleanup_runs(paths, auxiliary_scratch=True)


def _docker_worker_api_app(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[FastAPI, _FakeDockerClient]:
    """Return an API app configured for Docker workers, served by an in-memory Docker daemon."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text("agents: {}\n", encoding="utf-8")
    runtime_paths = constants.resolve_primary_runtime_paths(
        config_path=config_path,
        storage_path=tmp_path / "data",
        process_env={
            "MINDROOM_WORKER_BACKEND": "docker",
            "MINDROOM_DOCKER_WORKER_IMAGE": _DOCKER_WORKER_IMAGE,
        },
    )
    api_app = FastAPI()
    main.initialize_api_app(api_app, runtime_paths)
    docker_daemon = _FakeDockerClient()
    docker_daemon.images.by_name[_DOCKER_WORKER_IMAGE] = _FakeImage("sha256:image-v1")
    docker_errors = SimpleNamespace(DockerException=_FakeDockerError, NotFound=_FakeNotFoundError)
    monkeypatch.setattr(
        docker_backend_module,
        "_load_docker_client_and_errors",
        lambda **_kwargs: (docker_daemon, docker_errors),
    )
    # The in-memory daemon runs no sandbox runner to answer the readiness probe.
    monkeypatch.setattr(
        _DockerWorkerBackend,
        "_wait_for_ready",
        lambda _backend, _container, **_kwargs: None,
    )
    return api_app, docker_daemon


def _containers(docker_daemon: _FakeDockerClient) -> list[tuple[str, str]]:
    return [(container.name, container.status) for container in docker_daemon.containers.list(all=True)]


def _start_docker_worker(api_app: FastAPI) -> WorkerHandle:
    """Start one worker the way a worker-routed tool call does, launching from the process's applied config."""
    runtime_paths = main._app_runtime_paths(api_app)
    with lease_primary_worker_manager(
        runtime_paths,
        proxy_url=None,
        proxy_token="test-token",  # noqa: S106
    ) as worker_manager:
        return worker_manager.ensure_worker(WorkerSpec("v1:default:unscoped:code"))


def test_hung_auxiliary_io_does_not_hold_docker_or_event_loop_shutdown(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A real auxiliary pass with global cleanup unset cannot make Docker join its blocked I/O."""
    api_app, docker_daemon = _docker_worker_api_app(monkeypatch, tmp_path)
    paths = _scratch_paths(api_app)
    main.initialize_api_app(api_app, paths)
    bind_test_embedded_runtime(api_app)
    config_lifecycle.load_config_into_app(paths, api_app)
    release_io = threading.Event()
    scratch_closed = threading.Event()
    running_on_daemon: list[bool] = []
    wait_for = asyncio.wait_for

    async def expire_scratch_timer(waiter: Coroutine[object, object, bool], *, timeout: float) -> bool:  # noqa: ASYNC109
        return await wait_for(waiter, timeout=0 if timeout == 30.0 else timeout)

    monkeypatch.setattr(asyncio, "wait_for", expire_scratch_timer)

    async def serve_and_stop() -> None:
        loop = asyncio.get_running_loop()
        entered = asyncio.Event()

        def block_in_maintenance(*, now: float | None) -> WorkerMaintenanceResult:
            assert now is None
            running_on_daemon.append(threading.current_thread().daemon)
            loop.call_soon_threadsafe(entered.set)
            release_io.wait(timeout=5)  # Bound a regression that joins this thread.
            return WorkerMaintenanceResult((), ())

        scratch = SimpleNamespace(maintain_workers=block_in_maintenance, shutdown=scratch_closed.set)
        monkeypatch.setattr(
            worker_runtime,
            "_configure_auxiliary_scratch_backend",
            lambda _paths: ConfiguredWorkerBackend(("scratch",), ("scratch",), lambda _launch: scratch),
        )
        try:
            with bind_worker_launch_config_source(lambda: main._app_context(api_app).runtime_config):
                async with main._lifespan(api_app), asyncio.timeout(2):
                    worker = _start_docker_worker(api_app)
                    await entered.wait()
                    assert idle_worker_cleanup_runs(paths, auxiliary_scratch=True)
                    assert not idle_worker_cleanup_runs(paths)
                    assert _containers(docker_daemon) == [(worker.worker_id, "running")]

            assert not idle_worker_cleanup_runs(paths, auxiliary_scratch=True)
        finally:
            # Exercise the expired lease-drain budget while the auxiliary manager is still leased.
            shutdown_primary_worker_manager(timeout_seconds=0.0)
        assert not _containers(docker_daemon)
        assert not scratch_closed.is_set()

    try:
        asyncio.run(serve_and_stop())
        assert running_on_daemon == [True]
        assert not scratch_closed.is_set()
    finally:
        release_io.set()
    assert scratch_closed.wait(timeout=2)


@pytest.mark.asyncio
async def test_embedded_api_shutdown_leaves_workers_to_the_orchestrator(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """`mindroom run` stops the worker manager itself once its bots have stopped, so its API shutdown must not."""
    api_app, docker_daemon = _docker_worker_api_app(monkeypatch, tmp_path)
    bind_test_embedded_runtime(api_app)
    # `mindroom run` loads the config into its API before serving it.
    config_lifecycle.load_config_into_app(main._app_runtime_paths(api_app), api_app)

    try:
        # `mindroom run` owns the applied config there, so the embedded API binds none of its own.
        with bind_worker_launch_config_source(lambda: main._app_context(api_app).runtime_config):
            async with main._lifespan(api_app):
                worker = _start_docker_worker(api_app)

        assert _containers(docker_daemon) == [(worker.worker_id, "running")]
    finally:
        shutdown_primary_worker_manager(timeout_seconds=0.0)
