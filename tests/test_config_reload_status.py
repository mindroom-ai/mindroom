"""Reload confirmation must follow runtime application of the exact source tree."""

from __future__ import annotations

import asyncio
import hashlib
import shutil
import threading
from functools import partial
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, create_autospec
from uuid import uuid4

import pytest
from nio.durable import DurableSyncConfig, SlidingSyncConfig
from structlog.testing import capture_logs

from mindroom.api import config_lifecycle as api_config_lifecycle
from mindroom.api import main as api_main
from mindroom.api.config_lifecycle import load_config_into_app
from mindroom.bot import AgentBot
from mindroom.config.load_attempt import load_config_attempt
from mindroom.config.reload_status import ConfigReloadStatus
from mindroom.config.runtime import load_config
from mindroom.config.yaml_includes import source_files_fingerprint
from mindroom.constants import resolve_runtime_paths
from mindroom.matrix._owned_session import MatrixCredentials, open_owned_matrix_session
from mindroom.matrix.users import AgentMatrixUser
from mindroom.orchestration.config_lifecycle import load_startup_config
from mindroom.orchestrator import _MultiAgentOrchestrator
from tests.api.conftest import api_snapshot, commit_tool_change, make_api_app
from tests.runtime_fakes import ready_runtime
from tests.support.config_reload import make_config_reload_lifecycle

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.config.load_attempt import ConfigLoad
    from mindroom.config.main import Config
    from mindroom.config.matrix import MatrixSyncMode
    from mindroom.constants import RuntimePaths
    from mindroom.orchestration.config_updates import ConfigUpdatePlan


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

    def load_then_pause(runtime_paths: RuntimePaths) -> ConfigLoad:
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
    lifecycle.apply_update_plan.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(("original", "requested"), [("classic", "sliding"), ("sliding", "classic")])
async def test_sync_mode_reload_refuses_to_disrupt_retained_bots(
    tmp_path: Path,
    original: MatrixSyncMode,
    requested: MatrixSyncMode,
) -> None:
    """Reject the whole edit with a response still admitted; restoring the mode lets other edits apply."""
    paths = _paths(tmp_path)
    source = "models: {default: {provider: openai, id: synthetic-model}}\nagents: {helper: {display_name: Helper}}\n"
    paths.config_path.write_text(f"{source}matrix_sync: {{mode: {original}}}\n")
    current = load_config(paths)
    bot = create_autospec(AgentBot, instance=True, stored_sync_mode=original)
    lifecycle = make_config_reload_lifecycle(paths, current_config=current, agent_bots={"helper": bot})
    lifecycle._record_applied(current)
    edits = "defaults: {enable_streaming: false}\n"
    paths.config_path.write_text(f"{source}{edits}matrix_sync: {{mode: {requested}}}\n")
    expected = load_config(paths).source_fingerprint
    gate = lifecycle.response_admission_gate

    assert gate.admit()
    try:
        with capture_logs() as logs:
            await asyncio.wait_for(lifecycle._apply_queued_config_reload(), timeout=2)
        assert lifecycle.status == ConfigReloadStatus(status="failed", fingerprint=expected)
        assert lifecycle.fully_applied_config is current
        assert not gate.closed
        assert gate.in_flight_response_count == 1
        lifecycle.apply_update_plan.assert_not_awaited()
        lifecycle.before_runtime_replacement.assert_not_awaited()
        assert any(f"matrix_sync.mode: {original}" in log.get("action", "") for log in logs)
    finally:
        gate.release()

    paths.config_path.write_text(
        f"{source}{edits}matrix_sync:\n"
        f"  mode: {original}\n"
        "  max_response_bytes: 8000000\n"
        "  max_pending_bytes: 16000000\n"
        "  sliding_timeline_limit: 12\n",
    )
    await lifecycle._apply_queued_config_reload()

    assert lifecycle.status.status == "applied"
    lifecycle.apply_update_plan.assert_awaited_once()
    previous, plan = lifecycle.apply_update_plan.await_args.args
    assert previous is current
    assert plan.restart == {"helper"}
    assert plan.new_config.matrix_sync.max_response_bytes == 8_000_000
    assert plan.new_config.matrix_sync.max_pending_bytes == 16_000_000
    assert plan.new_config.matrix_sync.sliding_timeline_limit == 12
    assert plan.new_config.defaults.enable_streaming is False


@pytest.mark.asyncio
async def test_sync_mode_reload_allows_recovery_after_startup_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A disabled bot does not pin the wrong startup YAML when its store reports the original mode."""
    paths = _paths(tmp_path)
    source = "models: {default: {provider: openai, id: synthetic-model}}\nagents: {helper: {display_name: Helper}}\n"
    paths.config_path.write_text(f"{source}matrix_sync: {{mode: sliding}}\n")
    startup_config = load_config(paths)
    runtime = ready_runtime(startup_config, paths)
    agent = AgentMatrixUser("helper", "@helper:localhost", "Helper", password=None)
    bot = AgentBot(agent, rooms=[], orchestrator=runtime)
    runtime.fleet.add("helper", bot)
    credentials = MatrixCredentials(agent.user_id, "DEVICE", uuid4().hex)
    open_session = partial(
        open_owned_matrix_session,
        "http://localhost:8008",
        credentials,
        paths,
        consumer_store=bot.journal_principal(),
    )
    monkeypatch.setattr(
        "mindroom.matrix.users._owned_agent_credentials",
        AsyncMock(return_value=(credentials, "test credentials")),
    )
    try:
        first = await open_session(config=DurableSyncConfig(), new_consumer_generation=uuid4())
        await first.session.close()
        await first.client.close()
        await runtime.fleet.try_start(["helper"])
        assert runtime.fleet.is_disabled("helper")
        lifecycle = make_config_reload_lifecycle(paths, current_config=startup_config, agent_bots=runtime.agent_bots)
        lifecycle._record_applied(startup_config)
        paths.config_path.write_text(f"{source}matrix_sync: {{mode: classic}}\n")

        async def reopen_store(_previous: Config, plan: ConfigUpdatePlan) -> bool:
            assert plan.restart == {"helper"}
            sliding = SlidingSyncConfig() if plan.new_config.matrix_sync.mode == "sliding" else None
            reopened = await open_session(config=DurableSyncConfig(sliding=sliding), new_consumer_generation=uuid4())
            try:
                assert reopened.consumer == first.consumer
            finally:
                await reopened.session.close()
                await reopened.client.close()
            return True

        lifecycle.apply_update_plan = AsyncMock(side_effect=reopen_store)
        await lifecycle._apply_queued_config_reload()

        assert lifecycle.status.status == "applied"
        lifecycle.apply_update_plan.assert_awaited_once()
    finally:
        await runtime.event_journal_store().close()


@pytest.mark.asyncio
async def test_sync_mode_reload_without_retained_bots_is_applied(tmp_path: Path) -> None:
    """The API-only runtime has no owned sync sessions to disrupt."""
    paths = _paths(tmp_path)
    paths.config_path.write_text("matrix_sync: {mode: sliding}\n")
    lifecycle = make_config_reload_lifecycle(paths)

    await lifecycle._apply_queued_config_reload()

    assert lifecycle.status.status == "applied"
    assert lifecycle.fully_applied_config is not None
    assert lifecycle.fully_applied_config.matrix_sync.mode == "sliding"


@pytest.mark.asyncio
async def test_mode_reload_preserves_retry_when_credentials_failed_before_store_open(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unknown mode does not authorize replacing the original bot's retry."""
    paths = _paths(tmp_path)
    source = "models: {default: {provider: openai, id: synthetic-model}}\nagents: {helper: {display_name: Helper}}\n"
    paths.config_path.write_text(source)
    startup = load_config(paths)
    runtime = ready_runtime(startup, paths)
    agent = AgentMatrixUser("helper", "@helper:localhost", "Helper", password=None)
    bot = AgentBot(agent, rooms=[], orchestrator=runtime)
    runtime.fleet.add("helper", bot)
    credentials = MatrixCredentials(agent.user_id, "DEVICE", uuid4().hex)
    journal = runtime.event_journal_store()
    try:
        original = await open_owned_matrix_session(
            "http://localhost:8008",
            credentials,
            paths,
            consumer_store=bot.journal_principal(),
            new_consumer_generation=uuid4(),
            config=DurableSyncConfig(),
        )
        await original.session.close()
        await original.client.close()
        resolve = AsyncMock(side_effect=[TimeoutError(), (credentials, "test credentials")])
        monkeypatch.setattr("mindroom.matrix.users._owned_agent_credentials", resolve)
        assert (await runtime.fleet.try_start(["helper"])).retryable_entities == ["helper"]
        assert bot.stored_sync_mode is None

        lifecycle = make_config_reload_lifecycle(paths, current_config=startup, agent_bots=runtime.agent_bots)
        paths.config_path.write_text(f"{source}matrix_sync: {{mode: sliding}}\n")
        await lifecycle._apply_queued_config_reload()
        assert lifecycle.status.status == "failed"
        lifecycle.apply_update_plan.assert_not_awaited()
        lifecycle.before_runtime_replacement.assert_not_awaited()
        assert runtime.agent_bots["helper"] is bot

        monkeypatch.setattr("mindroom.matrix.users._sync_profile_display_name", AsyncMock())
        monkeypatch.setattr("mindroom.matrix.users.ensure_agent_cross_signing", AsyncMock(return_value=False))
        await bot._open_owned_matrix_client()
        assert bot.stored_sync_mode == "classic"
    finally:
        await bot._close_owned_matrix_after_start_failure()
        await journal.close()


@pytest.mark.asyncio
async def test_startup_publishes_cold_config_for_an_already_initialized_app(tmp_path: Path) -> None:
    """Cold startup must seed live config, rather than stage its input for a future reload."""
    paths = _paths(tmp_path)
    app = api_main.app
    paths.config_path.write_text("matrix_sync: {mode: classic}\n")
    first = await load_startup_config(paths, api_enabled=True)
    api_main.bind_embedded_runtime(app, ready_runtime(first, paths).embedded_runtime())

    paths.config_path.write_text("matrix_sync: {mode: sliding}\n")
    startup = await load_startup_config(paths, api_enabled=True)

    assert startup.matrix_sync.mode == "sliding"
    assert api_config_lifecycle.read_app_committed_runtime_config(app) == (startup, paths)


@pytest.mark.asyncio
async def test_api_only_reload_publishes_an_accepted_sync_mode_edit(tmp_path: Path) -> None:
    """A mode edit stays editor-only until the runtime publishes it and keeps its editor generation on promotion."""
    paths = _paths(tmp_path)
    paths.config_path.write_text("matrix_sync: {mode: classic}\n")
    app = api_main.app
    startup = await load_startup_config(paths, api_enabled=True)
    runtime = _MultiAgentOrchestrator(runtime_paths=paths, config=startup, no_matrix=True)
    runtime.running = True
    api_main.bind_embedded_runtime(app, runtime.embedded_runtime())
    before = api_snapshot(app)
    paths.config_path.write_text("matrix_sync: {mode: sliding}\n")
    assert load_config_into_app(paths, app).loaded
    staged = api_snapshot(app)
    assert staged.runtime_config is startup
    assert staged.editor_generation == before.editor_generation + 1
    assert staged.generation == before.generation

    await runtime.config_reload._apply_queued_config_reload()

    live = api_snapshot(app)
    assert runtime.config_reload.status.status == "applied"
    assert live.generation > staged.generation
    assert live.editor_generation == staged.editor_generation
    assert live.runtime_config is runtime.config
    assert runtime.config.matrix_sync.mode == "sliding"


@pytest.mark.asyncio
@pytest.mark.parametrize("during_repair", ["none", "newer_save", "failure"])
async def test_api_only_mode_rollback_republishes_live_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    during_repair: str,
) -> None:
    """Repair publishes what actually runs, even if the saved source is different."""
    paths = _paths(tmp_path)
    paths.config_path.write_text("matrix_sync: {mode: classic}\n")
    app = api_main.app
    startup = await load_startup_config(paths, api_enabled=True)
    runtime = _MultiAgentOrchestrator(runtime_paths=paths, config=startup, no_matrix=True)
    runtime.running = True
    api_main.bind_embedded_runtime(app, runtime.embedded_runtime())
    lifecycle = runtime.config_reload

    async def fail_after_publication(*_args: object) -> None:
        assert runtime.config.matrix_sync.mode == "sliding"
        msg = "failure after mode publication"
        raise RuntimeError(msg)

    monkeypatch.setattr(runtime, "_emit_config_reloaded", fail_after_publication)
    paths.config_path.write_text("matrix_sync: {mode: sliding}\n")
    await lifecycle._apply_queued_config_reload()
    assert lifecycle.status.status == "failed"
    failed = api_snapshot(app)
    assert failed.runtime_config is runtime.config
    assert lifecycle.fully_applied_config is startup

    paths.config_path.write_text("# Restore the original settings\nmatrix_sync:\n  mode: classic\n")
    restored = load_config(paths)
    assert restored.source_fingerprint != startup.source_fingerprint

    async def during_rollback(*_args: object) -> None:
        assert runtime.config is startup
        if during_repair == "newer_save":
            commit_tool_change(
                {"matrix_sync": {"mode": "classic"}, "defaults": {"enable_streaming": False}},
                paths,
                loaded=restored,
            )
        if during_repair == "failure":
            msg = "failure after repair publication"
            raise RuntimeError(msg)

    monkeypatch.setattr(runtime, "_emit_config_reloaded", during_rollback)
    await lifecycle._apply_queued_config_reload()

    live = api_snapshot(app)
    assert live.runtime_config is not None
    assert live.runtime_config.effective_reload_state() == runtime.config.effective_reload_state()
    assert live.generation > failed.generation
    assert lifecycle.status == ConfigReloadStatus(
        status="failed" if during_repair == "failure" else "applied",
        fingerprint=restored.source_fingerprint,
    )
    saved = load_config(paths)
    assert live.source_fingerprint == saved.source_fingerprint
    assert live.authored_config is not None
    assert live.authored_config.effective_reload_state() == saved.effective_reload_state()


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
