"""Reload confirmation must follow runtime application of the exact source tree."""

from __future__ import annotations

import asyncio
import hashlib
import shutil
import threading
from functools import partial
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import pytest

from mindroom.api import config_lifecycle as api_config_lifecycle
from mindroom.api.config_lifecycle import load_config_into_app
from mindroom.config.load_attempt import load_config_attempt
from mindroom.config.reload_status import ConfigReloadStatus
from mindroom.config.runtime import load_config
from mindroom.config.yaml_includes import source_files_fingerprint
from mindroom.constants import resolve_runtime_paths
from mindroom.orchestrator import _MultiAgentOrchestrator
from tests.api.conftest import api_snapshot, make_api_app
from tests.support.config_reload import make_config_reload_lifecycle

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.config.load_attempt import ConfigLoad
    from mindroom.constants import RuntimePaths


def _paths(root: Path) -> RuntimePaths:
    return resolve_runtime_paths(
        config_path=root / "config.yaml",
        storage_path=root / "data",
        process_env={"MATRIX_HOMESERVER": "http://localhost:8008", "MINDROOM_NAMESPACE": ""},
    )


def test_loaded_fingerprint_covers_includes_and_survives_disk_changes(tmp_path: Path) -> None:
    """A root-only hash or a hash reread after loading would miss an included edit."""
    first = tmp_path / "first"
    first.mkdir()
    (first / "config.yaml").write_text("defaults: !include defaults.yaml\n")
    (first / "defaults.yaml").write_text("enable_streaming: false\n")
    second = tmp_path / "second"
    shutil.copytree(first, second)
    original = load_config(_paths(first))
    copied = load_config(_paths(second))
    assert original.source_fingerprint == copied.source_fingerprint
    assert original.source_fingerprint is not None
    (first / "defaults.yaml").write_text("enable_streaming: true\n")
    edited = load_config(_paths(first))
    assert original.source_fingerprint != edited.source_fingerprint
    assert copied.source_fingerprint == original.source_fingerprint


@pytest.mark.asyncio
async def test_config_load_in_a_thread_cannot_publish_after_shutdown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancelling the watcher cannot stop an in-flight thread, but it must not publish its result."""
    paths = _paths(tmp_path)
    paths.config_path.write_text("{}\n")
    app = make_api_app(paths)
    assert load_config_into_app(paths, app).loaded
    before = api_snapshot(app)
    paths.config_path.write_text("defaults: {enable_streaming: false}\n")
    shutdown, release = threading.Event(), threading.Event()
    entered = asyncio.Event()
    loop = asyncio.get_running_loop()

    def load_then_pause(runtime_paths: RuntimePaths, **_kwargs: object) -> ConfigLoad:
        attempt = load_config_attempt(runtime_paths)
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(timeout=5)
        return attempt

    monkeypatch.setattr(api_config_lifecycle, "load_config_attempt", load_then_pause)
    pending = asyncio.create_task(asyncio.to_thread(load_config_into_app, paths, app, shutdown_pending=shutdown.is_set))
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        shutdown.set()
    finally:
        release.set()
    assert (await pending).superseded
    assert api_snapshot(app) is before


@pytest.mark.asyncio
async def test_confirmation_waits_for_apply_completion(tmp_path: Path) -> None:
    """Loading and publishing a config cannot acknowledge a blocked runtime apply."""
    (tmp_path / "config.yaml").write_text("defaults: {enable_streaming: false}\n")
    lifecycle = make_config_reload_lifecycle(_paths(tmp_path))
    entered = asyncio.Event()
    release = asyncio.Event()

    async def apply(_config: object, _plan: object) -> bool:
        entered.set()
        await release.wait()
        return True

    lifecycle.apply_update_plan = apply
    task = asyncio.create_task(lifecycle._apply_queued_config_reload())
    try:
        await asyncio.wait_for(entered.wait(), 2)
        assert lifecycle.status.status == "pending"
        assert lifecycle.status.fingerprint is not None
        release.set()
        await asyncio.wait_for(task, 2)
        assert lifecycle.status.status == "applied"
        assert lifecycle.status.fingerprint == load_config(_paths(tmp_path)).source_fingerprint
    finally:
        release.set()
        await task


@pytest.mark.asyncio
async def test_comment_only_edit_is_acknowledged(tmp_path: Path) -> None:
    """Equivalent authored config still acknowledges the newly loaded source bytes."""
    path = tmp_path / "config.yaml"
    path.write_text("{}\n")
    lifecycle = make_config_reload_lifecycle(_paths(tmp_path))
    current = load_config(lifecycle.runtime_paths)
    lifecycle.current_config = lambda: current
    lifecycle._record_applied(current)
    path.write_text("# reformatted\n{}\n")
    await lifecycle._apply_queued_config_reload()
    assert lifecycle.status.status == "applied"
    assert lifecycle.status.fingerprint != current.source_fingerprint
    # The dashboard's generation advanced with the new bytes, so trigger delivery rebinds to it.
    lifecycle.rebind_published_config_consumers.assert_called_once_with()


@pytest.mark.asyncio
@pytest.mark.parametrize(("original", "requested"), [("classic", "sliding"), ("sliding", "classic")])
async def test_headless_matrix_reload_refuses_mode_but_applies_limits(
    tmp_path: Path,
    original: str,
    requested: str,
) -> None:
    """The reload veto does not need a dashboard or a bot; explicit same-mode edits still apply."""
    paths = _paths(tmp_path)
    paths.config_path.write_text(f"matrix_sync: {{mode: {original}}}\n")
    startup = load_config(paths)
    runtime = _MultiAgentOrchestrator(runtime_paths=paths, config=startup, api_enabled=False)
    lifecycle = runtime.config_reload
    apply = lifecycle.apply_update_plan = AsyncMock(return_value=False)
    before_replacement = lifecycle.before_runtime_replacement = AsyncMock()
    refused = f"matrix_sync: {{mode: {requested}}}\n"
    paths.config_path.write_text(refused)
    await lifecycle._apply_queued_config_reload()
    fingerprint = hashlib.sha256(refused.encode()).hexdigest()
    assert lifecycle.status == ConfigReloadStatus(status="failed", fingerprint=fingerprint)
    assert paths.config_path.read_text() == refused
    assert not lifecycle.response_admission_gate.closed
    apply.assert_not_awaited()
    before_replacement.assert_not_awaited()

    paths.config_path.write_text(f"matrix_sync: {{mode: {original}, max_response_bytes: 8000000}}\n")
    await lifecycle._apply_queued_config_reload()
    assert lifecycle.status.status == "applied"
    apply.assert_awaited_once()
    assert apply.await_args.args[1].new_config.matrix_sync.max_response_bytes == 8_000_000


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failure", "child_source"),
    [
        ("parse", "enable_streaming: [unclosed\n"),
        ("validation", "enable_streaming: invalid\n"),
        ("apply", "enable_streaming: false\n"),
    ],
)
async def test_failure_keeps_publication_identity_separate_from_runtime_receipt(
    tmp_path: Path,
    failure: str,
    child_source: str,
) -> None:
    """An incomplete tree still publishes a revision but cannot authorize a bundle rollback."""
    path = tmp_path / "config.yaml"
    path.write_text("{}\n")
    paths = _paths(tmp_path)
    api_app = make_api_app(paths)
    load = partial(load_config_into_app, paths, api_app)
    current = load().loaded_config()
    before = api_snapshot(api_app)
    lifecycle = make_config_reload_lifecycle(paths, current_config=current, load_config=load)
    lifecycle._record_applied(current)
    child = tmp_path / "defaults.yaml"
    path.write_text("defaults: !include defaults.yaml\n")
    child.write_text(child_source)
    digests = {file.resolve(): hashlib.sha256(file.read_bytes()).hexdigest() for file in (path, child)}
    fingerprint = digests[path.resolve()] if failure == "parse" else source_files_fingerprint(path, digests)
    lifecycle.apply_update_plan = AsyncMock(side_effect=RuntimeError("private error payload"))

    await lifecycle._apply_queued_config_reload()

    after = api_snapshot(api_app)
    assert after.generation == before.generation + 1
    assert after.revision == before.revision + 1
    assert after.source_fingerprint == fingerprint
    assert after.uses_includes is True
    assert lifecycle.watched_source_files == frozenset(digests)
    assert lifecycle.fully_applied_config is current
    assert lifecycle.status == ConfigReloadStatus(
        status="failed",
        fingerprint=None if failure == "parse" else fingerprint,
    )
    assert "private error payload" not in lifecycle.status.model_dump_json()
    if failure == "apply":
        assert after.load_error is None
        assert after.runtime_config is not None
        assert after.runtime_config.defaults.enable_streaming is False
    else:
        assert after.load_error is not None
        assert after.runtime_config is current
        # A repeat read does not change the consumer generation, but invalidates stale writes.
        attempt = load()
        assert attempt.failure_receipt_fingerprint == lifecycle.status.fingerprint
        repeated = api_snapshot(api_app)
        assert repeated.generation == after.generation
        assert repeated.revision == after.revision + 1


@pytest.mark.asyncio
async def test_queued_change_preserves_active_failure_fingerprint(tmp_path: Path) -> None:
    """A newer file event cannot erase attribution for an apply already in progress."""
    (tmp_path / "config.yaml").write_text("defaults: {enable_streaming: false}\n")
    lifecycle = make_config_reload_lifecycle(_paths(tmp_path))
    expected = load_config(lifecycle.runtime_paths).source_fingerprint

    async def fail_after_new_change(_config: object, _plan: object) -> bool:
        lifecycle.request_reload()
        msg = "apply failed"
        raise RuntimeError(msg)

    lifecycle.apply_update_plan = fail_after_new_change
    task = asyncio.create_task(lifecycle._apply_queued_config_reload())
    lifecycle._reload_task = task
    await task
    assert lifecycle.status.status == "failed"
    assert lifecycle.status.fingerprint == expected
