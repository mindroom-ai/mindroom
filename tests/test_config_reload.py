"""Tests for config auto-reload and room membership updates."""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import sys
import tempfile
import threading
from contextlib import suppress
from copy import deepcopy
from dataclasses import replace
from datetime import date
from itertools import accumulate
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import nio
import pytest
import yaml
from structlog.testing import capture_logs

import mindroom.orchestration.plugin_watch as plugin_watch_module
import mindroom.orchestrator as orchestrator_module
import mindroom.tool_system.plugin_imports as plugin_module
from mindroom.ai_policy import AIPolicyError, is_vector_extraction_allowed
from mindroom.background_tasks import wait_for_background_tasks
from mindroom.bot import AgentBot
from mindroom.config.agent import AgentConfig, RoomConfig, TeamConfig
from mindroom.config.ai_policy import AIPolicyConfig
from mindroom.config.approval import ApprovalRuleConfig, ToolApprovalConfig
from mindroom.config.calls import CallsConfig, CascadedCallProfile, LiveCallProfile, RealtimeCallProfile
from mindroom.config.knowledge import KnowledgeBaseConfig
from mindroom.config.main import Config, ConfigRuntimeValidationError
from mindroom.config.memory import MemoryConfig
from mindroom.config.models import ModelConfig, ModelPricing, RouterConfig
from mindroom.config.runtime import validate_config_with_runtime
from mindroom.config.voice import SpeechServiceConfig
from mindroom.constants import ROUTER_AGENT_NAME
from mindroom.delivery_gateway import SendTextRequest
from mindroom.file_watcher import tree_snapshot
from mindroom.hooks.context import ConfigReloadedContext
from mindroom.hooks.decorators import hook
from mindroom.hooks.types import EVENT_MESSAGE_RECEIVED
from mindroom.knowledge.availability import KnowledgeAvailability
from mindroom.knowledge.refresh_runner import KnowledgeRefreshResult
from mindroom.matrix.source_provenance import SYSTEM_OUTPUT
from mindroom.matrix.users import AgentMatrixUser
from mindroom.model_defaults import OPENAI_LIVE_NATIVE_VIDEO
from mindroom.orchestration.config_updates import (
    _AGENT_LIVE_FIELDS,
    _TEAM_LIVE_FIELDS,
    ConfigUpdatePlan,
    build_config_update_plan,
)
from mindroom.orchestration.entity_fleet import EntityStartResults
from mindroom.orchestration.plugin_watch import (
    WATCH_DEFERRED_RELOAD_BACKOFF_SECONDS,
    PluginReloadDeferredError,
    _collect_plugin_root_changes,
    _drop_unconfigured_plugin_root_snapshots,
    watch_plugins_task,
)
from mindroom.orchestration.runtime import log_startup_phase_finished, log_startup_phase_started
from mindroom.orchestration.script_runtime import ScriptReloadBlockedError
from mindroom.orchestrator import _MultiAgentOrchestrator, _watch_skills_task
from mindroom.personal_agents import _append_personal_agent_roster_entry
from mindroom.providers.pipeline import wrapped
from mindroom.reply_turn.request import ResponseRequest
from mindroom.response_admission import ResponseAdmissionRefusedError
from mindroom.response_sources import Owned, ResponseSources, SourceFate
from mindroom.runtime_shutdown import CONFIG_RELOAD_SHUTDOWN, ENTITY_REMOVED_SHUTDOWN, SYNC_RESTART_SHUTDOWN
from mindroom.script_runs.models import ScriptRunRecord, ScriptRunState
from mindroom.script_runs.reasons import PLUGIN_TOOLS_CHANGED
from mindroom.startup_errors import PermanentStartupError
from mindroom.tool_system.plugins import PluginGeneration, PluginReloadResult, config_plugins, dispose_plugins
from mindroom.tool_system.worker_routing import build_requester_execution_identity
from mindroom.workflow_runs.models import WorkflowRunState
from tests.bot_helpers import make_test_agent_bot
from tests.memory_test_support import TestMemoryEmbedder, wire_openai_extraction
from tests.providers.golden_support import Wire
from tests.runtime_fakes import ready_runtime
from tests.runtime_fixture_helpers import bind_runtime_paths, runtime_paths_for, test_runtime_paths
from tests.support.common import TEST_PASSWORD
from tests.support.config_reload import (
    initialize_from_config_file,
    install_bots,
    orchestrator_runtime_paths,
    published_config_load,
)
from tests.support.plugins import cached_plugin_module, write_hook_plugin
from tests.support.turn_deps import replace_response_runner_deps, unwrap_extracted_collaborator
from tests.support.turn_inputs import message_origin, request_envelope
from tests.support.turn_mocks import install_send_response_mock
from tests.test_personal_agents_config import BASE as PERSONAL_AGENTS_BASE
from tests.test_personal_agents_config import _entry as personal_agent_entry
from tests.test_plugins import _write_import_task_plugin
from tests.workflow_helpers import set_run, workflow_stack

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable, Sequence
    from collections.abc import Set as AbstractSet

    from mindroom.constants import RuntimePaths
    from mindroom.embeddings.base import EmbeddingPurpose
    from mindroom.orchestration.entity_fleet import EntityFleet
    from mindroom.orchestration.rooms import RoomSetup


def _calls_for(
    agent_name: str,
    *,
    enabled: bool = True,
    voice: str = "marin",
) -> CallsConfig:
    return CallsConfig(
        enabled=enabled,
        profiles={
            "voice": RealtimeCallProfile(
                backend="realtime",
                model="gpt-realtime",
                credentials_service="openai",
                voice=voice,
            ),
        },
        agents={agent_name: "voice"},
    )


def _delegated_calls_for(agent_name: str, *, model: str | None, backend: str) -> CallsConfig:
    if backend == "live":
        return CallsConfig(
            enabled=True,
            profiles={
                "voice": LiveCallProfile(
                    backend="live",
                    model="gpt-live-1",
                    credentials_service="openai_live",
                    voice="marin",
                    agent_model=model,
                ),
            },
            agents={agent_name: "voice"},
        )
    speech_service = SpeechServiceConfig(
        provider="openai_compatible",
        model="local-speech",
        host="http://127.0.0.1:9000",
    )
    return CallsConfig(
        enabled=True,
        profiles={
            "voice": CascadedCallProfile(
                backend="cascaded",
                model=model,
                stt=speech_service,
                tts=speech_service,
            ),
        },
        agents={agent_name: "voice"},
    )


def _call_bots(entities: Iterable[str], *, in_call: AbstractSet[str] = frozenset()) -> dict[str, AsyncMock]:
    """Return running bots, with the agents in ``in_call`` holding an active voice call."""
    return {
        entity: AsyncMock(active_call_requesters=("@caller:example.org",) if entity in in_call else ())
        for entity in entities
    }


def _runtime_bound_config(config: Config, runtime_root: Path | None = None) -> Config:
    """Return a runtime-bound config for reload tests."""
    runtime_paths = test_runtime_paths(runtime_root or Path(tempfile.mkdtemp()))
    return bind_runtime_paths(config, runtime_paths)


def test_startup_phase_logging_helpers_emit_structured_timing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Startup phase logging helpers should emit one stable structured event pair."""
    logger_mock = MagicMock()
    monkeypatch.setattr("mindroom.orchestration.runtime.logger", logger_mock)

    with patch("mindroom.orchestration.runtime.time.monotonic", side_effect=[10.0, 10.1234]):
        started_at = log_startup_phase_started("phase.name")
        log_startup_phase_finished("phase.name", started_at, status="failed")

    assert started_at == 10.0
    logger_mock.info.assert_any_call("startup_phase_started", phase="phase.name")
    logger_mock.info.assert_any_call(
        "startup_phase_finished",
        phase="phase.name",
        status="failed",
        elapsed_ms=123.4,
    )


@pytest.mark.asyncio
async def test_watch_skills_task_snapshots_off_event_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    """The skills watcher snapshots off the asyncio loop and keeps watching until cancelled, even after shutdown begins."""

    class DummyOrchestrator:
        running = True

    class StopWatchingError(Exception):
        pass

    dummy_orchestrator = DummyOrchestrator()
    snapshot_function_calls: list[object] = []
    clear_calls = 0
    sleeps = 0

    def direct_snapshot_call() -> object:
        raise AssertionError

    async def fake_to_thread(function: object, *args: object, **kwargs: object) -> tuple[tuple[str, int, int], ...]:
        del args, kwargs
        snapshot_function_calls.append(function)
        if len(snapshot_function_calls) == 1:
            return (("before", 1, 1),)
        dummy_orchestrator.running = False
        return (("after", 2, 2),)

    async def fake_sleep(delay: float) -> None:
        del delay
        nonlocal sleeps
        sleeps += 1
        if sleeps == 2:
            raise StopWatchingError

    def fake_clear_skill_cache() -> None:
        nonlocal clear_calls
        clear_calls += 1

    monkeypatch.setattr(orchestrator_module, "get_skill_snapshot", direct_snapshot_call)
    monkeypatch.setattr(asyncio, "to_thread", fake_to_thread)
    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(orchestrator_module, "clear_skill_cache", fake_clear_skill_cache)

    with pytest.raises(StopWatchingError):
        await _watch_skills_task(dummy_orchestrator)  # type: ignore[arg-type]

    # Both snapshots run the same off-loop reader, never get_skill_snapshot on the loop itself.
    assert len(snapshot_function_calls) == 2
    assert snapshot_function_calls[0] is snapshot_function_calls[1]
    assert snapshot_function_calls[0] is not direct_snapshot_call
    assert clear_calls == 1


def _write_plugin_removal_test_files(tmp_path: Path) -> Path:
    """Create one minimal plugin used by config-reload teardown tests."""
    plugin_root = tmp_path / "plugins" / "removed-task-plugin"
    plugin_root.mkdir(parents=True)
    (plugin_root / "mindroom.plugin.json").write_text(
        json.dumps({"name": "removed-task-plugin", "hooks_module": "hooks.py", "skills": []}),
        encoding="utf-8",
    )
    hooks_path = plugin_root / "hooks.py"
    hooks_path.write_text(
        "from mindroom.plugin_api import hook\n"
        "\n"
        "@hook('message:received')\n"
        "async def audit(ctx):\n"
        "    del ctx\n"
        "    return 'ok'\n",
        encoding="utf-8",
    )
    return hooks_path


def _write_plugin_removal_test_config(tmp_path: Path, *, with_plugin: bool) -> None:
    """Write one minimal config for config-reload plugin teardown tests."""
    config_data = {
        "models": {"default": {"provider": "anthropic", "id": "claude-sonnet-5"}},
        "router": {"model": "default"},
        "agents": {
            "assistant": {
                "display_name": "Assistant",
                "role": "Helpful",
                "model": "default",
                "rooms": ["lobby"],
            },
        },
        "administrators": ["@owner:localhost"],
        "plugins": [{"path": "./plugins/removed-task-plugin"}] if with_plugin else [],
    }
    (tmp_path / "config.yaml").write_text(
        yaml.safe_dump(config_data, sort_keys=False),
        encoding="utf-8",
    )


async def _noop_prepare_managed_accounts(
    config: Config,
    runtime_paths: RuntimePaths,
    entity_names: Iterable[str],
    *,
    include_internal_user: bool,
    update_runtime_state: bool,
) -> dict[str, AgentMatrixUser]:
    del runtime_paths, include_internal_user, update_runtime_state
    return {
        entity_name: AgentMatrixUser(
            agent_name=entity_name,
            user_id=f"@actual_{entity_name}:localhost",
            display_name=config.entity_display_name(entity_name),
            password=TEST_PASSWORD,
        )
        for entity_name in entity_names
    }


async def _noop_sync_mcp_manager(
    self: _MultiAgentOrchestrator,
    config: Config,
) -> set[str]:
    del self, config
    return set()


async def _noop_sync_runtime_support_services(
    self: _MultiAgentOrchestrator,
    config: Config,
    *,
    previous_config: Config | None = None,
) -> None:
    del self, config, previous_config


async def _noop_setup_rooms_and_memberships(self: RoomSetup, bots: list[AgentBot]) -> None:
    del self, bots


def _noop_start_sync(self: EntityFleet, bots: Iterable[AgentBot]) -> None:
    del self, bots


async def _noop_start(self: AgentBot) -> None:
    self.running = True


async def _noop_stop(self: AgentBot, *, shutdown_intent: object | None = None) -> None:
    del shutdown_intent
    self.running = False


def _patch_orchestrator_plugin_update_test_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    """Patch bot and orchestrator runtime helpers unrelated to plugin teardown."""
    monkeypatch.setattr("mindroom.orchestrator.prepare_managed_accounts", _noop_prepare_managed_accounts)
    monkeypatch.setattr(
        "mindroom.orchestrator._MultiAgentOrchestrator._sync_mcp_manager",
        _noop_sync_mcp_manager,
    )
    monkeypatch.setattr(
        "mindroom.orchestrator._MultiAgentOrchestrator._sync_runtime_support_services",
        _noop_sync_runtime_support_services,
    )
    monkeypatch.setattr(
        "mindroom.orchestration.rooms.RoomSetup.setup",
        _noop_setup_rooms_and_memberships,
    )
    monkeypatch.setattr("mindroom.orchestration.entity_fleet.EntityFleet.start_sync", _noop_start_sync)
    monkeypatch.setattr("mindroom.bot.AgentBot.start", _noop_start)
    monkeypatch.setattr("mindroom.bot.AgentBot.stop", _noop_stop)


@pytest.mark.asyncio
async def test_plugin_watcher_debounces_changes_and_ignores_unconfigured_roots(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Plugin watcher should coalesce local edits and ignore unconfigured plugin roots."""
    monkeypatch.setattr("mindroom.file_watcher.WATCH_SCAN_INTERVAL_SECONDS", 0.01)
    monkeypatch.setattr("mindroom.file_watcher.WATCH_TREE_DEBOUNCE_SECONDS", 0.01)

    plugin_root = tmp_path / "plugins" / "demo"
    plugin_root.mkdir(parents=True)
    (plugin_root / "mindroom.plugin.json").write_text(
        '{"name": "demo", "hooks_module": "hooks.py", "skills": []}',
        encoding="utf-8",
    )
    (plugin_root / "hooks.py").write_text("VALUE = 1\n", encoding="utf-8")
    ignored_root = tmp_path / "plugins" / "ignored"
    ignored_root.mkdir(parents=True)
    (ignored_root / "hooks.py").write_text("VALUE = 1\n", encoding="utf-8")

    config = _runtime_bound_config(Config(plugins=["./plugins/demo"]), tmp_path)
    orchestrator = _MultiAgentOrchestrator(runtime_paths_for(config), config=config)
    orchestrator.running = True

    reload_calls: list[tuple[str, tuple[Path, ...]]] = []
    reload_seen = asyncio.Event()

    async def record_reload(*, source: str, changed_paths: tuple[Path, ...] = (), **_: object) -> PluginReloadResult:
        reload_calls.append((source, changed_paths))
        reload_seen.set()
        return PluginReloadResult((), 0)

    orchestrator.reload_plugins_now = AsyncMock(side_effect=record_reload)
    watcher_task = asyncio.create_task(watch_plugins_task(orchestrator))
    try:
        await asyncio.sleep(0.05)
        (ignored_root / "hooks.py").write_text("VALUE = 2\n", encoding="utf-8")
        await asyncio.sleep(0.08)
        assert reload_calls == []

        (plugin_root / "hooks.py").write_text("VALUE = 2\n", encoding="utf-8")
        await asyncio.sleep(0.005)
        (plugin_root / "helper.py").write_text("VALUE = 3\n", encoding="utf-8")
        await asyncio.wait_for(reload_seen.wait(), timeout=1)
    finally:
        watcher_task.cancel()
        with suppress(asyncio.CancelledError):
            await watcher_task

    assert len(reload_calls) == 1
    source, changed_paths = reload_calls[0]
    assert source == "watcher"
    assert (plugin_root / "hooks.py") in changed_paths
    assert (plugin_root / "helper.py") in changed_paths
    assert all(path.is_relative_to(plugin_root) for path in changed_paths)


def test_plugin_watcher_drops_unconfigured_root_snapshots(tmp_path: Path) -> None:
    """Plugin watcher snapshot pruning should remove only unconfigured roots."""
    configured_root = tmp_path / "plugins" / "configured"
    removed_root = tmp_path / "plugins" / "removed"
    snapshots = {
        configured_root: {configured_root / "hooks.py": 1},
        removed_root: {removed_root / "hooks.py": 1},
    }

    _drop_unconfigured_plugin_root_snapshots((configured_root,), snapshots)

    assert snapshots == {configured_root: {configured_root / "hooks.py": 1}}


@pytest.mark.asyncio
async def test_plugin_watcher_tracks_configured_absolute_root_outside_config_dir(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Plugin watcher should follow configured absolute roots, not just config_dir/plugins."""
    monkeypatch.setattr("mindroom.file_watcher.WATCH_SCAN_INTERVAL_SECONDS", 0.01)
    monkeypatch.setattr("mindroom.file_watcher.WATCH_TREE_DEBOUNCE_SECONDS", 0.01)

    runtime_root = tmp_path / "runtime"
    external_plugin_root = tmp_path / "external-plugin"
    external_plugin_root.mkdir(parents=True)
    (external_plugin_root / "mindroom.plugin.json").write_text(
        '{"name": "external-demo", "hooks_module": "hooks.py", "skills": []}',
        encoding="utf-8",
    )
    hooks_path = external_plugin_root / "hooks.py"
    hooks_path.write_text("VALUE = 1\n", encoding="utf-8")

    config = _runtime_bound_config(Config(plugins=[str(external_plugin_root)]), runtime_root)
    orchestrator = _MultiAgentOrchestrator(runtime_paths_for(config), config=config)
    orchestrator.running = True

    reload_calls: list[tuple[str, tuple[Path, ...]]] = []
    reload_seen = asyncio.Event()

    async def record_reload(*, source: str, changed_paths: tuple[Path, ...] = (), **_: object) -> PluginReloadResult:
        reload_calls.append((source, changed_paths))
        reload_seen.set()
        return PluginReloadResult((), 0)

    orchestrator.reload_plugins_now = AsyncMock(side_effect=record_reload)
    watcher_task = asyncio.create_task(watch_plugins_task(orchestrator))
    try:
        await asyncio.sleep(0.05)
        hooks_path.write_text("VALUE = 2\n", encoding="utf-8")
        await asyncio.wait_for(reload_seen.wait(), timeout=1)
    finally:
        watcher_task.cancel()
        with suppress(asyncio.CancelledError):
            await watcher_task

    assert len(reload_calls) == 1
    source, changed_paths = reload_calls[0]
    assert source == "watcher"
    assert changed_paths == (hooks_path,)


@pytest.mark.asyncio
async def test_plugin_watcher_catches_first_save_after_startup(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A save immediately after watcher startup should still trigger one reload."""
    monkeypatch.setattr("mindroom.file_watcher.WATCH_SCAN_INTERVAL_SECONDS", 0.05)
    monkeypatch.setattr("mindroom.file_watcher.WATCH_TREE_DEBOUNCE_SECONDS", 0.01)

    plugin_root = tmp_path / "plugins" / "demo"
    plugin_root.mkdir(parents=True)
    (plugin_root / "mindroom.plugin.json").write_text(
        '{"name": "demo", "hooks_module": "hooks.py", "skills": []}',
        encoding="utf-8",
    )
    hooks_path = plugin_root / "hooks.py"
    hooks_path.write_text("VALUE = 1\n", encoding="utf-8")

    config = _runtime_bound_config(Config(plugins=["./plugins/demo"]), tmp_path)
    orchestrator = _MultiAgentOrchestrator(runtime_paths_for(config), config=config)
    orchestrator.running = True

    reload_calls: list[tuple[str, tuple[Path, ...]]] = []
    reload_seen = asyncio.Event()

    async def record_reload(*, source: str, changed_paths: tuple[Path, ...] = (), **_: object) -> PluginReloadResult:
        reload_calls.append((source, changed_paths))
        reload_seen.set()
        return PluginReloadResult((), 0)

    orchestrator.reload_plugins_now = AsyncMock(side_effect=record_reload)
    watcher_task = asyncio.create_task(watch_plugins_task(orchestrator))
    try:
        await asyncio.sleep(0.01)
        hooks_path.write_text("VALUE = 2\n", encoding="utf-8")
        await asyncio.wait_for(reload_seen.wait(), timeout=1)
    finally:
        watcher_task.cancel()
        with suppress(asyncio.CancelledError):
            await watcher_task

    assert reload_calls == [("watcher", (hooks_path,))]


@pytest.mark.asyncio
async def test_plugin_watcher_catches_first_save_after_config_switch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A save under a newly configured plugin root should not be absorbed into its first baseline."""
    monkeypatch.setattr("mindroom.file_watcher.WATCH_SCAN_INTERVAL_SECONDS", 0.05)
    monkeypatch.setattr("mindroom.file_watcher.WATCH_TREE_DEBOUNCE_SECONDS", 0.01)

    first_root = tmp_path / "plugins" / "first"
    first_root.mkdir(parents=True)
    (first_root / "mindroom.plugin.json").write_text(
        '{"name": "first", "hooks_module": "hooks.py", "skills": []}',
        encoding="utf-8",
    )
    (first_root / "hooks.py").write_text("VALUE = 1\n", encoding="utf-8")

    second_root = tmp_path / "plugins" / "second"
    second_root.mkdir(parents=True)
    (second_root / "mindroom.plugin.json").write_text(
        '{"name": "second", "hooks_module": "hooks.py", "skills": []}',
        encoding="utf-8",
    )
    second_hooks_path = second_root / "hooks.py"
    second_hooks_path.write_text("VALUE = 1\n", encoding="utf-8")

    first_config = _runtime_bound_config(Config(plugins=["./plugins/first"]), tmp_path)
    second_config = _runtime_bound_config(Config(plugins=["./plugins/second"]), tmp_path)
    orchestrator = _MultiAgentOrchestrator(runtime_paths_for(first_config), config=first_config)
    orchestrator.running = True

    reload_calls: list[tuple[str, tuple[Path, ...]]] = []
    reload_seen = asyncio.Event()

    async def record_reload(*, source: str, changed_paths: tuple[Path, ...] = (), **_: object) -> PluginReloadResult:
        reload_calls.append((source, changed_paths))
        reload_seen.set()
        return PluginReloadResult((), 0)

    orchestrator.reload_plugins_now = AsyncMock(side_effect=record_reload)
    watcher_task = asyncio.create_task(watch_plugins_task(orchestrator))
    try:
        await asyncio.sleep(0.08)
        orchestrator.config = second_config
        orchestrator.plugin_watch.sync_roots(second_config)
        await asyncio.sleep(0.01)
        second_hooks_path.write_text("VALUE = 2\n", encoding="utf-8")
        await asyncio.wait_for(reload_seen.wait(), timeout=1)
    finally:
        watcher_task.cancel()
        with suppress(asyncio.CancelledError):
            await watcher_task

    assert len(reload_calls) == 1
    source, changed_paths = reload_calls[0]
    assert source == "watcher"
    assert second_hooks_path in changed_paths
    assert all(path.is_relative_to(second_root) for path in changed_paths)


@pytest.mark.asyncio
async def test_plugin_watcher_does_not_reload_on_config_switch_without_plugin_edit(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Switching configured plugin roots should not trigger a watcher reload on its own."""
    monkeypatch.setattr("mindroom.file_watcher.WATCH_SCAN_INTERVAL_SECONDS", 0.05)
    monkeypatch.setattr("mindroom.file_watcher.WATCH_TREE_DEBOUNCE_SECONDS", 0.01)

    first_root = tmp_path / "plugins" / "first"
    first_root.mkdir(parents=True)
    (first_root / "mindroom.plugin.json").write_text(
        '{"name": "first", "hooks_module": "hooks.py", "skills": []}',
        encoding="utf-8",
    )
    (first_root / "hooks.py").write_text("VALUE = 1\n", encoding="utf-8")

    second_root = tmp_path / "plugins" / "second"
    second_root.mkdir(parents=True)
    (second_root / "mindroom.plugin.json").write_text(
        '{"name": "second", "hooks_module": "hooks.py", "skills": []}',
        encoding="utf-8",
    )
    (second_root / "hooks.py").write_text("VALUE = 1\n", encoding="utf-8")

    first_config = _runtime_bound_config(Config(plugins=["./plugins/first"]), tmp_path)
    second_config = _runtime_bound_config(Config(plugins=["./plugins/second"]), tmp_path)
    orchestrator = _MultiAgentOrchestrator(runtime_paths_for(first_config), config=first_config)
    orchestrator.running = True

    reload_calls: list[tuple[str, tuple[Path, ...]]] = []

    async def record_reload(*, source: str, changed_paths: tuple[Path, ...] = (), **_: object) -> PluginReloadResult:
        reload_calls.append((source, changed_paths))
        return PluginReloadResult((), 0)

    orchestrator.reload_plugins_now = AsyncMock(side_effect=record_reload)
    watcher_task = asyncio.create_task(watch_plugins_task(orchestrator))
    try:
        await asyncio.sleep(0.08)
        orchestrator.config = second_config
        orchestrator.plugin_watch.sync_roots(second_config)
        await asyncio.sleep(0.25)
    finally:
        watcher_task.cancel()
        with suppress(asyncio.CancelledError):
            await watcher_task

    assert reload_calls == []


@pytest.mark.asyncio
async def test_plugin_watcher_ignores_cache_artifacts_created_during_reload(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Plugin watcher should not self-trigger on cache artifacts created during reload."""
    monkeypatch.setattr("mindroom.file_watcher.WATCH_SCAN_INTERVAL_SECONDS", 0.01)
    monkeypatch.setattr("mindroom.file_watcher.WATCH_TREE_DEBOUNCE_SECONDS", 0.01)

    plugin_root = tmp_path / "plugins" / "demo"
    plugin_root.mkdir(parents=True)
    (plugin_root / "mindroom.plugin.json").write_text(
        '{"name": "demo", "hooks_module": "hooks.py", "skills": []}',
        encoding="utf-8",
    )
    hooks_path = plugin_root / "hooks.py"
    hooks_path.write_text("VALUE = 1\n", encoding="utf-8")

    config = _runtime_bound_config(Config(plugins=["./plugins/demo"]), tmp_path)
    orchestrator = _MultiAgentOrchestrator(runtime_paths_for(config), config=config)
    orchestrator.running = True

    reload_calls: list[tuple[str, tuple[Path, ...]]] = []
    reload_seen = asyncio.Event()

    async def record_reload(*, source: str, changed_paths: tuple[Path, ...] = (), **_: object) -> PluginReloadResult:
        reload_calls.append((source, changed_paths))
        if len(reload_calls) == 1:
            pycache_dir = plugin_root / "__pycache__"
            pycache_dir.mkdir(exist_ok=True)
            (pycache_dir / "hooks.cpython-312.pyc").write_bytes(b"compiled")
            ruff_cache_dir = plugin_root / ".ruff_cache"
            ruff_cache_dir.mkdir(exist_ok=True)
            (ruff_cache_dir / "hooks.json").write_text("{}", encoding="utf-8")
            mypy_cache_dir = plugin_root / ".mypy_cache"
            mypy_cache_dir.mkdir(exist_ok=True)
            (mypy_cache_dir / "meta.json").write_text("{}", encoding="utf-8")
            pytest_cache_dir = plugin_root / ".pytest_cache" / "v" / "cache"
            pytest_cache_dir.mkdir(parents=True, exist_ok=True)
            (pytest_cache_dir / "nodeids").write_text("[]", encoding="utf-8")
            reload_seen.set()
        return PluginReloadResult((), 0)

    orchestrator.reload_plugins_now = AsyncMock(side_effect=record_reload)
    watcher_task = asyncio.create_task(watch_plugins_task(orchestrator))
    try:
        await asyncio.sleep(0.05)
        hooks_path.write_text("VALUE = 2\n", encoding="utf-8")
        await asyncio.wait_for(reload_seen.wait(), timeout=1)
        await asyncio.sleep(0.08)
    finally:
        watcher_task.cancel()
        with suppress(asyncio.CancelledError):
            await watcher_task

    assert len(reload_calls) == 1
    source, changed_paths = reload_calls[0]
    assert source == "watcher"
    assert hooks_path in changed_paths
    assert all("__pycache__" not in path.parts for path in changed_paths)
    assert all(".ruff_cache" not in path.parts for path in changed_paths)
    assert all(".mypy_cache" not in path.parts for path in changed_paths)
    assert all(".pytest_cache" not in path.parts for path in changed_paths)


@pytest.mark.asyncio
async def test_manual_plugin_reload_consumes_pending_watcher_changes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A manual reload should consume the current dirty save so the watcher does not reload it again."""
    monkeypatch.setattr("mindroom.file_watcher.WATCH_SCAN_INTERVAL_SECONDS", 0.01)
    monkeypatch.setattr("mindroom.file_watcher.WATCH_TREE_DEBOUNCE_SECONDS", 0.05)

    plugin_root = tmp_path / "plugins" / "demo"
    plugin_root.mkdir(parents=True)
    (plugin_root / "mindroom.plugin.json").write_text(
        '{"name": "demo", "hooks_module": "hooks.py", "skills": []}',
        encoding="utf-8",
    )
    hooks_path = plugin_root / "hooks.py"
    hooks_path.write_text("VALUE = 1\n", encoding="utf-8")

    config = _runtime_bound_config(Config(plugins=["./plugins/demo"]), tmp_path)
    orchestrator = _MultiAgentOrchestrator(runtime_paths_for(config), config=config)
    orchestrator.running = True

    reload_call_count = 0

    def record_reload(config: Config, runtime_paths: object) -> PluginGeneration:
        nonlocal reload_call_count
        del config, runtime_paths
        reload_call_count += 1
        return PluginGeneration()

    watcher_task = asyncio.create_task(watch_plugins_task(orchestrator))
    try:
        await asyncio.sleep(0.05)
        with patch("mindroom.orchestrator.prepare_plugins", side_effect=record_reload):
            hooks_path.write_text("VALUE = 2\n", encoding="utf-8")
            await asyncio.sleep(0.02)
            await orchestrator.reload_plugins_now(source="command")
            await asyncio.sleep(0.12)
    finally:
        watcher_task.cancel()
        with suppress(asyncio.CancelledError):
            await watcher_task

    assert reload_call_count == 1


@pytest.mark.asyncio
async def test_manual_plugin_reload_interrupts_scripts_before_plugin_publication(tmp_path: Path) -> None:
    """Command and watcher reloads share the fail-closed script boundary."""
    config = _runtime_bound_config(Config(), tmp_path)
    orchestrator = _MultiAgentOrchestrator(runtime_paths_for(config), config=config)
    orchestrator.running = True
    order: list[str] = []

    async def interrupt_for_plugin_reload(_runtime: object, *, only_if_idle: bool = False) -> None:
        assert not only_if_idle
        order.append("scripts")

    async def finish_reload(_runtime: object) -> None:
        order.append("complete")

    def reload_current_plugins(_config: Config, _runtime_paths: object) -> PluginGeneration:
        order.append("plugins")
        return PluginGeneration()

    with (
        patch.object(
            type(orchestrator.script_runtime),
            "interrupt_for_plugin_reload",
            new=interrupt_for_plugin_reload,
        ),
        patch.object(
            type(orchestrator.script_runtime),
            "finish_reload",
            new=finish_reload,
        ),
        patch("mindroom.orchestrator.prepare_plugins", side_effect=reload_current_plugins),
    ):
        await orchestrator.reload_plugins_now(source="command")

    assert order == ["scripts", "plugins", "complete"]


def _plugin_watcher_race_runtime(
    tmp_path: Path,
    *,
    runtime_paths: RuntimePaths | None = None,
) -> tuple[_MultiAgentOrchestrator, Config, Path, Path]:
    plugin_root = tmp_path / "plugin"
    plugin_root.mkdir()
    (plugin_root / "mindroom.plugin.json").write_text('{"name":"demo","skills":[]}', encoding="utf-8")
    hooks_path = plugin_root / "hooks.py"
    hooks_path.write_text("VALUE = 1\n", encoding="utf-8")
    config = bind_runtime_paths(Config(plugins=[str(plugin_root)]), runtime_paths or test_runtime_paths(tmp_path))
    orchestrator = _MultiAgentOrchestrator(runtime_paths_for(config), config=config)
    orchestrator.running = True
    return orchestrator, config, plugin_root, hooks_path


async def _watch_plugin_ticks(
    monkeypatch: pytest.MonkeyPatch,
    orchestrator: _MultiAgentOrchestrator,
    *,
    ticks: int,
    on_tick: Callable[[int], object],
) -> None:
    """Drive real scans against a virtual polling clock without changing other asyncio users."""
    now = 0

    async def tick(_delay: float) -> None:
        nonlocal now
        now += 1
        if now > ticks:
            raise asyncio.CancelledError
        result = on_tick(now)
        if inspect.isawaitable(result):
            await result

    monkeypatch.setattr(
        plugin_watch_module,
        "asyncio",
        SimpleNamespace(
            sleep=tick,
            get_running_loop=lambda: SimpleNamespace(time=lambda: now),
            to_thread=asyncio.to_thread,
        ),
    )
    with pytest.raises(asyncio.CancelledError):
        await watch_plugins_task(orchestrator, shutdown_requested=orchestrator.shutdown_requested)


@pytest.mark.asyncio
async def test_plugin_watcher_leaves_recovered_workflow_running_until_it_finishes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """One edit may revoke an attempt, but its retries must not exhaust the recovering workflow's idle resumes."""
    with workflow_stack(tmp_path, extra_tools=("workflow",)) as stack:
        orchestrator, _, plugin_root, _ = _plugin_watcher_race_runtime(
            tmp_path,
            runtime_paths=stack.context.runtime_paths,
        )
        runtime = orchestrator.script_runtime
        cleanup = AsyncMock(side_effect=TimeoutError)
        monkeypatch.setattr(type(runtime), "_interrupt_durably_revoked_runs", cleanup)
        run = await stack.start("def main(args):\n    return 'done'\n")
        set_run(stack.store, run.run_id, idle_resumes=4)
        first_attempt = stack.attempt.run_id
        retry_ticks = [int(tick) for tick in accumulate(WATCH_DEFERRED_RELOAD_BACKOFF_SECONDS, initial=2)]

        async def advance_workflow(tick: int) -> None:
            if tick == 1:
                write_hook_plugin(plugin_root, "demo", [_audit])
            if tick == 3:
                assert not runtime._reload_launch_fence_started
                assert stack.attempt.cancel_requested_at is not None
                assert stack.attempt.cancellation_reason == PLUGIN_TOOLS_CHANGED
                await stack.scripts.end(first_attempt, ScriptRunState.INTERRUPTED, reason=PLUGIN_TOOLS_CHANGED)
                # Run recover_runs on the durable workflow and attempt rows.
                assert await stack.maintain() == [run.run_id]
                assert stack.attempt.run_id != first_attempt
            if tick - 1 in retry_ticks[1:-1]:
                assert _live_hook_plugins(orchestrator) == []
                assert stack.attempt.cancel_requested_at is None
                assert stack.attempt.state is ScriptRunState.RUNNING
                assert stack.store.get_run(run.run_id).idle_resumes == 5
                assert runtime.manager._startup_reconciliation_owners == 0
            if tick == retry_ticks[-1]:
                await stack.finish_attempt(result="done")

        try:
            await _watch_plugin_ticks(monkeypatch, orchestrator, ticks=retry_ticks[-1], on_tick=advance_workflow)
            assert stack.store.get_run(run.run_id).state is WorkflowRunState.COMPLETED
            assert [
                attempt.run_id
                for attempt in runtime.store.list_runs()
                if attempt.cancellation_reason == PLUGIN_TOOLS_CHANGED
            ] == [
                first_attempt,
            ]
            assert _live_hook_plugins(orchestrator) == ["demo"]
        finally:
            await stack.engine.close()


@pytest.mark.asyncio
async def test_passive_plugin_reload_finishes_revoked_cleanup_and_publishes(tmp_path: Path) -> None:
    """Old revocations can finish without ordering any new interruptions."""
    with workflow_stack(tmp_path, extra_tools=("workflow",)) as stack:
        orchestrator, _, plugin_root, _ = _plugin_watcher_race_runtime(
            tmp_path,
            runtime_paths=stack.context.runtime_paths,
        )
        runtime = orchestrator.script_runtime
        await stack.start("def main(args):\n    return 'done'\n")
        old = stack.attempt.run_id
        runtime.store.request_cancel(old, reason=PLUGIN_TOOLS_CHANGED)
        write_hook_plugin(plugin_root, "demo", [_audit])

        async def finalize(*, run_id: str, broker_revoked: bool) -> ScriptRunRecord:
            assert broker_revoked
            assert not runtime._reload_launch_fence_started
            return await stack.scripts.end(run_id, ScriptRunState.INTERRUPTED, reason=PLUGIN_TOOLS_CHANGED)

        try:
            with (
                patch.object(type(runtime.manager), "revoke", side_effect=stack.scripts.revoke),
                patch.object(type(runtime.manager), "reconcile_revoked_process", new=AsyncMock()),
                patch.object(type(runtime.manager), "reconcile_durable", side_effect=finalize) as reconcile,
                patch.object(type(runtime), "_interrupt_runs") as interrupt,
            ):
                await orchestrator.reload_plugins_now(source="watcher", expected_revision=0, only_if_idle=True)
            reconcile.assert_awaited_once_with(run_id=old, broker_revoked=True)
            interrupt.assert_not_called()
            assert runtime.store.get_run(old).state is ScriptRunState.INTERRUPTED
            assert _live_hook_plugins(orchestrator) == ["demo"]
            assert not runtime._reload_launch_fence_started
        finally:
            await stack.engine.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("stall_before_pass", [True, False], ids=["fenced-baseline", "progress-check"])
async def test_plugin_watcher_defers_when_a_fenced_run_snapshot_stalls(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    stall_before_pass: bool,
) -> None:
    """A hung store read must not strand either admission gate or prevent watcher backoff."""
    orchestrator, _, _, hooks = _plugin_watcher_race_runtime(tmp_path)
    runtime = orchestrator.script_runtime
    runtime.pass_timeout_seconds = 0.5
    runtime.bind_api("http://primary.test")
    runtime.broker.open_call_admission()
    run = MagicMock(spec=ScriptRunRecord, cancel_requested_at=None)
    release_read = threading.Event()
    fenced_reads = 0
    stall_at = 1 if stall_before_pass else 3  # baseline, pass's final check, then progress check

    def list_runs(*, include_finished: bool) -> list[ScriptRunRecord]:
        nonlocal fenced_reads
        assert not include_finished
        if runtime._reload_launch_fence_started:
            fenced_reads += 1
            if fenced_reads >= stall_at:
                release_read.wait()
        return [run]

    monkeypatch.setattr(runtime.store, "list_runs", list_runs)
    monkeypatch.setattr(type(runtime), "_interrupt_runs", AsyncMock())
    try:
        with capture_logs() as logs:
            async with asyncio.timeout(5.0):
                await _watch_plugin_ticks(
                    monkeypatch,
                    orchestrator,
                    ticks=2,
                    on_tick=lambda tick: hooks.write_text("VALUE = 2\n", encoding="utf-8") if tick == 1 else None,
                )

        assert fenced_reads == stall_at
        assert runtime.manager._startup_reconciliation_owners == 0
        assert runtime.broker._call_admission_open.is_set()
        assert not orchestrator._config_update_lock.locked()
        blocked_message = (
            "Background script reload did not durably revoke every active run before the reload deadline."
            if stall_before_pass
            else "Plugin reload did not interrupt every active background script."
        )
        assert [(log["retry_in_seconds"], log["error"]) for log in logs if "retry_in_seconds" in log] == [
            (WATCH_DEFERRED_RELOAD_BACKOFF_SECONDS[0], blocked_message),
        ]
    finally:
        release_read.set()


@pytest.mark.asyncio
@pytest.mark.parametrize("edit_during_backoff", [False, True])
async def test_plugin_watcher_caps_backoff_and_retries_passively_until_idle(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    edit_during_backoff: bool,
) -> None:
    """Keep trying once a minute without warning spam, and let a fresh edit reset backoff."""
    monkeypatch.setattr("mindroom.file_watcher.WATCH_TREE_DEBOUNCE_SECONDS", 2.0)
    orchestrator, _, root, hooks = _plugin_watcher_race_runtime(tmp_path)
    helper = root / "helper.py"
    now = 0
    attempt_ticks: list[int] = []
    backoff = (10.0, 30.0, 60.0, 60.0, 60.0)
    retry_ticks = [int(tick) for tick in accumulate(backoff, initial=6 if edit_during_backoff else 3)]

    def edit(tick: int) -> None:
        nonlocal now
        now = tick
        if tick == 1:
            hooks.write_text("VALUE = 2\n", encoding="utf-8")
        if edit_during_backoff and tick == 4:
            helper.touch()

    interrupt = orchestrator.script_runtime.interrupt_for_plugin_reload

    async def defer_until_idle(*, only_if_idle: bool = False) -> None:
        attempt_ticks.append(now)
        if now < retry_ticks[-1]:
            msg = "Script is still running"
            raise ScriptReloadBlockedError(msg)
        await interrupt(only_if_idle=only_if_idle)

    reload = AsyncMock(wraps=orchestrator.reload_plugins_now)
    orchestrator.reload_plugins_now = reload
    monkeypatch.setattr(
        type(orchestrator.script_runtime),
        "interrupt_for_plugin_reload",
        AsyncMock(side_effect=defer_until_idle),
    )
    paths = tuple(sorted((hooks, helper))) if edit_during_backoff else (hooks,)
    with capture_logs() as logs:
        await _watch_plugin_ticks(monkeypatch, orchestrator, ticks=retry_ticks[-1] + 61, on_tick=edit)

    assert attempt_ticks == [*([3] if edit_during_backoff else []), *retry_ticks]
    assert [(call.kwargs["changed_paths"], call.kwargs["only_if_idle"]) for call in reload.await_args_list] == [
        *([((hooks,), False)] if edit_during_backoff else []),
        (paths, False),
        *((paths, True) for _ in backoff),
    ]
    assert [(log["log_level"], log["retry_in_seconds"]) for log in logs if "retry_in_seconds" in log] == [
        *([("warning", 10.0)] if edit_during_backoff else []),
        ("warning", 10.0),
        ("warning", 30.0),
        ("warning", 60.0),
        ("debug", 60.0),
        ("debug", 60.0),
    ]
    assert orchestrator.plugin_watch.revision == 1


@pytest.mark.asyncio
async def test_plugin_watcher_preserves_deferred_retries_after_scan_errors(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A failed poll during backoff must not advance the next attempt or reset backoff."""
    monkeypatch.setattr("mindroom.file_watcher.WATCH_TREE_DEBOUNCE_SECONDS", 2.0)
    orchestrator, _, _, hooks = _plugin_watcher_race_runtime(tmp_path)
    expected = [int(tick) for tick in accumulate(WATCH_DEFERRED_RELOAD_BACKOFF_SECONDS, initial=3)]
    fail_at = {tick + 1 for tick in expected[:-1]}
    now = 0
    attempts: list[int] = []

    def on_tick(tick: int) -> None:
        nonlocal now
        now = tick
        if tick == 1:
            hooks.write_text("VALUE = 2\n", encoding="utf-8")

    async def collect(roots: tuple[Path, ...], snapshots: dict[Path, dict[Path, int]]) -> set[Path]:
        if now in fail_at:
            msg = "Transient scan error"
            raise OSError(msg)
        return await _collect_plugin_root_changes(roots, snapshots)

    async def defer(**_: object) -> None:
        attempts.append(now)
        msg = "Script is still stopping"
        raise PluginReloadDeferredError(msg)

    monkeypatch.setattr(plugin_watch_module, "_collect_plugin_root_changes", collect)
    orchestrator.reload_plugins_now = AsyncMock(side_effect=defer)
    with capture_logs() as logs:
        await _watch_plugin_ticks(monkeypatch, orchestrator, ticks=expected[-1] + 59, on_tick=on_tick)

    assert attempts == expected
    scan_error_event = "Exception during plugin watcher callback - continuing to watch"
    assert sum(log["event"] == scan_error_event for log in logs) == len(fail_at)


@pytest.mark.asyncio
@pytest.mark.parametrize("publish_during_attempt", [False, True])
async def test_plugin_watcher_discards_deferred_reload_on_revision_change(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    publish_during_attempt: bool,
) -> None:
    """Another publication consumes the edit, whether it races the attempt or its backoff."""
    orchestrator, config, _, hooks = _plugin_watcher_race_runtime(tmp_path)

    def publish() -> None:
        orchestrator.plugin_watch.replace_snapshots(*orchestrator.plugin_watch.capture(config))

    def edit(tick: int) -> None:
        if tick == 1:
            hooks.write_text("VALUE = 2\n", encoding="utf-8")
        if tick == 3 and not publish_during_attempt:
            publish()

    async def defer(**_: object) -> None:
        if publish_during_attempt:
            publish()
        msg = "Script is still stopping"
        raise PluginReloadDeferredError(msg)

    reload = AsyncMock(side_effect=defer)
    orchestrator.reload_plugins_now = reload
    with capture_logs() as logs:
        await _watch_plugin_ticks(monkeypatch, orchestrator, ticks=20, on_tick=edit)

    reload.assert_awaited_once_with(source="watcher", changed_paths=(hooks,), expected_revision=0, only_if_idle=False)
    assert len([log for log in logs if "retry_in_seconds" in log]) == int(not publish_during_attempt)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stage", "error"),
    [
        ("capture", OSError("snapshot failed")),
        ("capture", asyncio.CancelledError()),
        ("prepare", SyntaxError("invalid syntax")),
        ("prepare", ImportError("invalid import")),
        ("prepare", ScriptReloadBlockedError("not from the script interruption boundary")),
    ],
)
async def test_plugin_reload_failures_after_interruption_release_the_fence_without_deferring(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    stage: str,
    error: BaseException,
) -> None:
    """Snapshot and source failures are untranslated and cannot leak the fence or schedule a retry."""
    orchestrator, _, root, _ = _plugin_watcher_race_runtime(tmp_path)
    runtime = orchestrator.script_runtime

    def fail(*_: object) -> None:
        assert runtime._reload_launch_fence_started
        raise error

    target = (
        patch.object(type(orchestrator.plugin_watch), "capture", side_effect=fail)
        if stage == "capture"
        else patch("mindroom.orchestrator.prepare_plugins", side_effect=fail)
    )
    with target as failing_call:
        with pytest.raises(type(error)) as raised:
            await orchestrator.reload_plugins_now(source="command")
        assert raised.value is error
        assert not runtime._reload_launch_fence_started

        if not isinstance(error, asyncio.CancelledError):
            failing_call.reset_mock()
            await _watch_plugin_ticks(
                monkeypatch,
                orchestrator,
                ticks=20,
                on_tick=lambda tick: (root / "new.py").touch() if tick == 1 else None,
            )
            failing_call.assert_called_once()


@pytest.mark.asyncio
async def test_plugin_reload_translates_only_the_script_interruption_block(tmp_path: Path) -> None:
    """A blocked script drain is retryable and doesn't get as far as taking a plugin snapshot."""
    orchestrator, _, _, _ = _plugin_watcher_race_runtime(tmp_path)
    blocked = ScriptReloadBlockedError("Script is still stopping")
    with (
        patch.object(type(orchestrator.script_runtime), "interrupt_for_plugin_reload", side_effect=blocked),
        patch.object(type(orchestrator.plugin_watch), "capture") as capture,
        pytest.raises(PluginReloadDeferredError, match=str(blocked)) as raised,
    ):
        await orchestrator.reload_plugins_now(source="command")

    assert raised.value.__cause__ is blocked
    capture.assert_not_called()


@pytest.mark.asyncio
async def test_plugin_watcher_drops_pending_changes_when_reload_commits_during_scan(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A reload committing mid-scan should consume pending edits."""
    monkeypatch.setattr("mindroom.file_watcher.WATCH_SCAN_INTERVAL_SECONDS", 0.0)
    monkeypatch.setattr("mindroom.file_watcher.WATCH_TREE_DEBOUNCE_SECONDS", 0.0)
    orchestrator, config, plugin_root, hooks_path = _plugin_watcher_race_runtime(tmp_path)
    second_scan_started = asyncio.Event()
    release_second_scan = asyncio.Event()
    third_scan_started = asyncio.Event()
    collect_count = 0

    async def collect(roots: tuple[Path, ...], _snapshots: dict[Path, dict[Path, int]]) -> set[Path]:
        nonlocal collect_count
        assert roots == (plugin_root,)
        collect_count += 1
        if collect_count == 1:
            return {hooks_path}
        if collect_count == 2:
            second_scan_started.set()
            await release_second_scan.wait()
        else:
            third_scan_started.set()
        return set()

    monkeypatch.setattr("mindroom.orchestration.plugin_watch._collect_plugin_root_changes", collect)
    reload_mock = AsyncMock()
    orchestrator.reload_plugins_now = reload_mock
    task = asyncio.create_task(watch_plugins_task(orchestrator))
    try:
        await asyncio.wait_for(second_scan_started.wait(), timeout=1)
        orchestrator.plugin_watch.replace_snapshots(*orchestrator.plugin_watch.capture(config))
        release_second_scan.set()
        # The scan after the committed reload shows the watcher already handled the pending edit.
        await asyncio.wait_for(third_scan_started.wait(), timeout=1)
    finally:
        task.cancel()
        release_second_scan.set()
        with suppress(asyncio.CancelledError):
            await task
    reload_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_manual_plugin_reload_keeps_edit_landing_while_source_loads(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """An edit during source loading should remain visible to the watcher."""
    orchestrator, _, plugin_root, hooks_path = _plugin_watcher_race_runtime(tmp_path)
    source_loaded = False

    def snapshot(_root: Path) -> dict[Path, int]:
        return {hooks_path: 2 if source_loaded else 1}

    def load_source(_config: Config, _runtime_paths: object) -> PluginGeneration:
        nonlocal source_loaded
        source_loaded = True
        return PluginGeneration()

    monkeypatch.setattr("mindroom.orchestration.plugin_watch.file_watcher.tree_snapshot", snapshot)
    with patch("mindroom.orchestrator.prepare_plugins", side_effect=load_source):
        await orchestrator.reload_plugins_now(source="command")
    changed_paths = await _collect_plugin_root_changes((plugin_root,), orchestrator.plugin_watch.last_snapshot_by_root)
    assert changed_paths == {hooks_path}


@pytest.mark.asyncio
async def test_watcher_reload_drops_stale_revision_after_waiting_for_config_lock(tmp_path: Path) -> None:
    """A newer publication while lock-blocked should consume watcher work."""
    orchestrator, config, _, hooks_path = _plugin_watcher_race_runtime(tmp_path)
    orchestrator.plugin_watch.sync_roots(config)
    await orchestrator._config_update_lock.acquire()
    task = asyncio.create_task(
        orchestrator.reload_plugins_now(
            source="watcher",
            changed_paths=(hooks_path,),
            expected_revision=orchestrator.plugin_watch.revision,
        ),
    )
    await asyncio.sleep(0)
    orchestrator.plugin_watch.replace_snapshots(*orchestrator.plugin_watch.capture(config))
    orchestrator._config_update_lock.release()
    assert await task is None


@pytest.mark.asyncio
async def test_plugin_watcher_idles_until_cancelled_once_shutdown_begins(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A watcher that returned at shutdown would be restarted with a warning, so it idles until cancelled."""
    monkeypatch.setattr("mindroom.file_watcher.WATCH_SCAN_INTERVAL_SECONDS", 0.01)
    monkeypatch.setattr("mindroom.file_watcher.WATCH_TREE_DEBOUNCE_SECONDS", 0.01)
    plugin_root = tmp_path / "plugins" / "demo"
    plugin_root.mkdir(parents=True)
    (plugin_root / "mindroom.plugin.json").write_text(
        '{"name": "demo", "hooks_module": "hooks.py", "skills": []}',
        encoding="utf-8",
    )
    (plugin_root / "hooks.py").write_text("VALUE = 1\n", encoding="utf-8")
    config = _runtime_bound_config(Config(plugins=["./plugins/demo"]), tmp_path)
    orchestrator = _MultiAgentOrchestrator(runtime_paths_for(config), config=config)
    orchestrator.running = True
    orchestrator.reload_plugins_now = AsyncMock()
    watcher_task = asyncio.create_task(watch_plugins_task(orchestrator))
    try:
        await asyncio.sleep(0.05)
        orchestrator.running = False
        (plugin_root / "hooks.py").write_text("VALUE = 2\n", encoding="utf-8")
        await asyncio.sleep(0.1)
        assert not watcher_task.done()
    finally:
        watcher_task.cancel()
        with suppress(asyncio.CancelledError):
            await watcher_task

    orchestrator.reload_plugins_now.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("shutdown_during_scan", [False, True])
async def test_plugin_watcher_idles_after_shutdown_request_during_api_drain(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    shutdown_during_scan: bool,
) -> None:
    """Shutdown clears a deferred edit before the runtime stops, without ending the supervised watcher."""
    orchestrator, _, _, hooks = _plugin_watcher_race_runtime(tmp_path)
    shutdown_requested = orchestrator.shutdown_requested = asyncio.Event()
    reload = AsyncMock(wraps=orchestrator.reload_plugins_now)
    orchestrator.reload_plugins_now = reload
    retry_at = int(2 + WATCH_DEFERRED_RELOAD_BACKOFF_SECONDS[0])
    now = 0
    scans: list[int] = []

    def on_tick(tick: int) -> None:
        nonlocal now
        now = tick
        if tick == 1:
            hooks.write_text("VALUE = 2\n", encoding="utf-8")
        if tick == retry_at and not shutdown_during_scan:
            shutdown_requested.set()

    async def collect(roots: tuple[Path, ...], snapshots: dict[Path, dict[Path, int]]) -> set[Path]:
        scans.append(now)
        changes = await _collect_plugin_root_changes(roots, snapshots)
        if now == retry_at:
            assert shutdown_during_scan
            shutdown_requested.set()
        return changes

    monkeypatch.setattr(plugin_watch_module, "_collect_plugin_root_changes", collect)
    with (
        patch.object(
            type(orchestrator.script_runtime),
            "interrupt_for_plugin_reload",
            side_effect=ScriptReloadBlockedError,
        ) as interrupt,
        patch.object(orchestrator, "_prepare_serving_plugins") as prepare,
        patch("mindroom.orchestrator.publish_plugins") as publish,
    ):
        await _watch_plugin_ticks(monkeypatch, orchestrator, ticks=retry_at + 61, on_tick=on_tick)

    assert orchestrator.running
    assert shutdown_requested.is_set()
    assert scans == list(range(1, retry_at + int(shutdown_during_scan)))
    reload.assert_awaited_once()
    interrupt.assert_awaited_once_with(only_if_idle=False)
    prepare.assert_not_called()
    publish.assert_not_called()


@pytest.mark.asyncio
async def test_watcher_reload_queued_at_shutdown_does_not_interrupt_scripts(tmp_path: Path) -> None:
    """The config lock can outlast admission: neither queued nor new reloads may start after the signal."""
    orchestrator, _, _, _ = _plugin_watcher_race_runtime(tmp_path)
    shutdown_requested = orchestrator.shutdown_requested = asyncio.Event()
    with (
        patch.object(type(orchestrator.script_runtime), "interrupt_for_plugin_reload") as interrupt,
        patch("mindroom.orchestrator.publish_plugins") as publish,
    ):
        async with orchestrator._config_update_lock:
            queued = asyncio.create_task(
                orchestrator.reload_plugins_now(source="watcher", expected_revision=0, only_if_idle=True),
            )
            await asyncio.sleep(0)
            assert not queued.done()
            shutdown_requested.set()
            # These requests must not wait for the lock at all.
            async with asyncio.timeout(1):
                assert await orchestrator.reload_plugins_now(source="watcher", expected_revision=0) is None
                with pytest.raises(RuntimeError, match="Plugin reload unavailable during shutdown"):
                    await orchestrator.reload_plugins_now(source="command")
        assert await queued is None

    assert orchestrator.running
    interrupt.assert_not_called()
    publish.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("during_staging", [False, True], ids=["interruption", "staging"])
@pytest.mark.parametrize("watcher", [False, True], ids=["command", "watcher"])
async def test_shutdown_during_plugin_reload_releases_fence_without_publishing(
    tmp_path: Path,
    *,
    during_staging: bool,
    watcher: bool,
) -> None:
    """An admitted reload must release its fence and discard any candidate rather than publish on shutdown."""
    orchestrator, _, _, _ = _plugin_watcher_race_runtime(tmp_path)
    shutdown_requested = orchestrator.shutdown_requested = asyncio.Event()
    runtime = orchestrator.script_runtime
    interrupt = runtime.interrupt_for_plugin_reload
    prepare = orchestrator._prepare_serving_plugins

    async def fence(*, only_if_idle: bool = False) -> None:
        await interrupt(only_if_idle=only_if_idle)
        if not during_staging:
            shutdown_requested.set()

    async def stage(
        config: Config,
        watch: orchestrator_module._PluginWatchCapture,
    ) -> orchestrator_module._StagedPlugins:
        assert runtime._reload_launch_fence_started
        staged = await prepare(config, watch)
        shutdown_requested.set()
        return staged

    with (
        patch.object(type(runtime), "interrupt_for_plugin_reload", side_effect=fence),
        patch.object(orchestrator, "_prepare_serving_plugins", side_effect=stage) as staging,
        patch("mindroom.orchestrator.dispose_plugins", wraps=dispose_plugins) as dispose,
        patch("mindroom.orchestrator.publish_plugins") as publish,
    ):
        if watcher:
            assert (
                await orchestrator.reload_plugins_now(source="watcher", expected_revision=0, only_if_idle=True) is None
            )
        else:
            with pytest.raises(RuntimeError, match="Plugin reload unavailable during shutdown"):
                await orchestrator.reload_plugins_now(source="command")

    assert staging.await_count == dispose.call_count == int(during_staging)
    publish.assert_not_called()
    assert orchestrator.plugin_watch.revision == 0
    assert not runtime._reload_launch_fence_started


def test_plugin_tree_snapshot_ignores_git_metadata(tmp_path: Path) -> None:
    """Plugin tree snapshots should ignore Git metadata files inside watched repos."""
    plugin_root = tmp_path / "plugins" / "demo"
    plugin_root.mkdir(parents=True)
    hooks_path = plugin_root / "hooks.py"
    hooks_path.write_text("VALUE = 1\n", encoding="utf-8")
    git_dir = plugin_root / ".git"
    git_dir.mkdir()
    git_head = git_dir / "HEAD"
    git_head.write_text("ref: refs/heads/main\n", encoding="utf-8")
    git_ref = git_dir / "refs" / "heads" / "main"
    git_ref.parent.mkdir(parents=True)
    git_ref.write_text("deadbeef\n", encoding="utf-8")

    snapshot = tree_snapshot(plugin_root)

    assert hooks_path in snapshot
    assert git_head not in snapshot
    assert git_ref not in snapshot


def test_plugin_tree_snapshot_never_reads_ignored_directories(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The watcher scans every plugin root each second, so it must not stat what it ignores, such as Git objects."""
    plugin_root = tmp_path / "plugins" / "demo"
    hooks_path = plugin_root / "hooks.py"
    ignored = [plugin_root / ".git" / "objects" / "ab" / "cdef", plugin_root / "__pycache__" / "hooks.cpython-314.pyc"]
    for path in [hooks_path, *ignored]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x\n", encoding="utf-8")
    statted: list[str] = []
    real_stat = os.stat

    def recording_stat(path: str | os.PathLike[str], *, follow_symlinks: bool = True) -> os.stat_result:
        statted.append(os.fspath(path))
        return real_stat(path, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(os, "stat", recording_stat)

    snapshot = tree_snapshot(plugin_root)

    assert list(snapshot) == [hooks_path]
    assert not [path for path in statted if "/.git/" in path or "/__pycache__/" in path]


@pytest.mark.asyncio
async def test_plugin_watcher_does_not_retry_failed_reload_without_new_change(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """One broken save should trigger one failed reload attempt until another change arrives."""
    monkeypatch.setattr("mindroom.file_watcher.WATCH_SCAN_INTERVAL_SECONDS", 0.01)
    monkeypatch.setattr("mindroom.file_watcher.WATCH_TREE_DEBOUNCE_SECONDS", 0.01)

    plugin_root = tmp_path / "plugins" / "demo"
    plugin_root.mkdir(parents=True)
    (plugin_root / "mindroom.plugin.json").write_text(
        '{"name": "demo", "hooks_module": "hooks.py", "skills": []}',
        encoding="utf-8",
    )
    hooks_path = plugin_root / "hooks.py"
    hooks_path.write_text("VALUE = 1\n", encoding="utf-8")

    config = _runtime_bound_config(Config(plugins=["./plugins/demo"]), tmp_path)
    orchestrator = _MultiAgentOrchestrator(runtime_paths_for(config), config=config)
    orchestrator.running = True

    reload_calls: list[tuple[str, tuple[Path, ...]]] = []
    first_reload_seen = asyncio.Event()
    second_reload_seen = asyncio.Event()
    error_message = "broken plugin"

    async def record_reload(*, source: str, changed_paths: tuple[Path, ...] = (), **_: object) -> PluginReloadResult:
        reload_calls.append((source, changed_paths))
        if len(reload_calls) == 1:
            first_reload_seen.set()
        if len(reload_calls) == 2:
            second_reload_seen.set()
        raise RuntimeError(error_message)

    orchestrator.reload_plugins_now = AsyncMock(side_effect=record_reload)
    watcher_task = asyncio.create_task(watch_plugins_task(orchestrator))
    try:
        await asyncio.sleep(0.05)
        hooks_path.write_text("VALUE = 2\n", encoding="utf-8")
        await asyncio.wait_for(first_reload_seen.wait(), timeout=1)
        await asyncio.sleep(0.08)

        assert len(reload_calls) == 1

        hooks_path.write_text("VALUE = 3\n", encoding="utf-8")
        await asyncio.wait_for(second_reload_seen.wait(), timeout=1)
    finally:
        watcher_task.cancel()
        with suppress(asyncio.CancelledError):
            await watcher_task

    assert len(reload_calls) == 2
    assert reload_calls[0][0] == "watcher"
    assert reload_calls[1][0] == "watcher"


@pytest.mark.asyncio
async def test_an_explicit_reload_skips_a_broken_plugin_and_ends_its_tasks(tmp_path: Path) -> None:
    """A plugin that broke since the last reload is skipped and reported, and its live module's task ends."""
    plugin_root = tmp_path / "plugins" / "broken-reload"
    plugin_root.mkdir(parents=True)
    (plugin_root / "mindroom.plugin.json").write_text(
        '{"name": "broken-reload", "hooks_module": "hooks.py", "skills": []}',
        encoding="utf-8",
    )
    hooks_path = (plugin_root / "hooks.py").resolve()
    hooks_path.write_text(
        "from mindroom.plugin_api import hook\n"
        "\n"
        "@hook('message:received')\n"
        "async def audit(ctx):\n"
        "    del ctx\n"
        "    return 'ok'\n",
        encoding="utf-8",
    )
    config = _runtime_bound_config(Config(plugins=["./plugins/broken-reload"]), tmp_path)
    orchestrator = _MultiAgentOrchestrator(runtime_paths_for(config), config=config)
    orchestrator.running = True

    shared_task = asyncio.create_task(asyncio.Event().wait())
    try:
        initial = await orchestrator.reload_plugins_now(source="test")
        assert initial.active_plugin_names == ("broken-reload",)
        assert len(orchestrator.hook_registry.hooks_for(EVENT_MESSAGE_RECEIVED)) == 1

        cached_plugin_module(hooks_path)._AUTO_POKE_TASK = shared_task
        hooks_path.unlink()

        result = await orchestrator.reload_plugins_now(source="test")
        await asyncio.sleep(0)

        assert result.active_plugin_names == ()
        assert [plugin.path for plugin in result.skipped] == ["./plugins/broken-reload"]
        assert shared_task.cancelled()
        assert orchestrator.hook_registry.hooks_for(EVENT_MESSAGE_RECEIVED) == ()
    finally:
        shared_task.cancel()
        await asyncio.gather(shared_task, return_exceptions=True)


@pytest.mark.asyncio
async def test_a_reload_with_two_plugins_of_one_name_keeps_the_live_hooks_and_skills(tmp_path: Path) -> None:
    """A reload whose plugins collide on a name publishes nothing, so the live plugins keep their hooks and skills."""
    first_root = tmp_path / "plugins" / "first"
    first_root.mkdir(parents=True)
    (first_root / "mindroom.plugin.json").write_text(
        '{"name": "first", "hooks_module": "hooks.py", "skills": ["skills"]}',
        encoding="utf-8",
    )
    (first_root / "hooks.py").write_text(
        "from mindroom.plugin_api import hook\n"
        "\n"
        "@hook('message:received')\n"
        "async def audit(ctx):\n"
        "    del ctx\n"
        "    return 'first'\n",
        encoding="utf-8",
    )
    first_skills = first_root / "skills" / "first-skill"
    first_skills.mkdir(parents=True)
    (first_skills / "SKILL.md").write_text(
        "---\nname: first-skill\ndescription: test\n---\n",
        encoding="utf-8",
    )

    second_root = tmp_path / "plugins" / "second"
    second_root.mkdir(parents=True)
    second_manifest_path = second_root / "mindroom.plugin.json"
    second_manifest_path.write_text(
        '{"name": "second", "hooks_module": "hooks.py", "skills": []}',
        encoding="utf-8",
    )
    (second_root / "hooks.py").write_text(
        "from mindroom.plugin_api import hook\n"
        "\n"
        "@hook('message:received')\n"
        "async def audit(ctx):\n"
        "    del ctx\n"
        "    return 'second'\n",
        encoding="utf-8",
    )

    config = _runtime_bound_config(Config(plugins=["./plugins/first", "./plugins/second"]), tmp_path)
    runtime_paths = runtime_paths_for(config)
    orchestrator = _MultiAgentOrchestrator(runtime_paths, config=config)
    orchestrator.running = True

    initial = await orchestrator.reload_plugins_now(source="test")
    assert initial.active_plugin_names == ("first", "second")
    live_hooks = orchestrator.hook_registry
    assert [hook.plugin_name for hook in live_hooks.hooks_for(EVENT_MESSAGE_RECEIVED)] == ["first", "second"]
    assert config_plugins(config, runtime_paths).skill_roots == ((first_root / "skills").resolve(),)

    second_manifest_path.write_text(
        '{"name": "first", "hooks_module": "hooks.py", "skills": []}',
        encoding="utf-8",
    )

    with pytest.raises(plugin_module.PluginValidationError, match="Duplicate plugin manifest names configured"):
        await orchestrator.reload_plugins_now(source="test")

    assert orchestrator.hook_registry is live_hooks
    assert config_plugins(config, runtime_paths).skill_roots == ((first_root / "skills").resolve(),)


@pytest.mark.asyncio
async def test_a_reload_that_fails_as_a_whole_keeps_the_live_plugins_and_their_tasks(tmp_path: Path) -> None:
    """A reload whose plugin set no tolerant load can accept publishes nothing: the live plugins keep hooks and tasks."""
    _write_import_task_plugin(tmp_path / "plugins" / "import-task")
    other_manifest = tmp_path / "plugins" / "other" / "mindroom.plugin.json"
    other_manifest.parent.mkdir(parents=True)
    other_manifest.write_text('{"name": "other", "skills": []}', encoding="utf-8")
    config = _runtime_bound_config(Config(plugins=["./plugins/import-task", "./plugins/other"]), tmp_path)
    orchestrator = _MultiAgentOrchestrator(runtime_paths_for(config), config=config)
    orchestrator.running = True
    hooks_path = (tmp_path / "plugins" / "import-task" / "hooks.py").resolve()

    tasks: list[asyncio.Task[None]] = []
    try:
        await orchestrator.reload_plugins_now(source="command")
        live_task = cached_plugin_module(hooks_path)._BACKGROUND_TASK
        tasks.append(live_task)
        # The other plugin now claims the live plugin's name, which skipping broken plugins cannot resolve.
        other_manifest.write_text('{"name": "import-task", "skills": []}', encoding="utf-8")

        with pytest.raises(plugin_module.PluginValidationError, match="Duplicate plugin manifest names configured"):
            await orchestrator.reload_plugins_now(source="command")
        await asyncio.sleep(0)

        assert not live_task.done()
        assert _live_hook_plugins(orchestrator) == ["import-task"]
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.asyncio
async def test_plugin_hot_reload_rejects_retired_functions_conflicting_with_approval_rules(tmp_path: Path) -> None:
    """A hot reload adding retired_functions that conflict with active tool_approval.rules fails and keeps the previous generation."""
    plugin_root = tmp_path / "plugins" / "demo_consolidated"
    plugin_root.mkdir(parents=True)
    (plugin_root / "mindroom.plugin.json").write_text(
        '{"name": "demo_consolidated", "mindroom_plugin_api": "1.35", "tools_module": "tools.py"}',
        encoding="utf-8",
    )
    tools_path = (plugin_root / "tools.py").resolve()
    tools_path.write_text(
        """import asyncio
from mindroom.plugin_api import ToolCategory, ToolFileAccess, Toolkit, register_tool_with_metadata, tool

_BACKGROUND_TASK = asyncio.create_task(asyncio.Event().wait(), name="retired-reload-v1")


class DemoConsolidatedTools(Toolkit):
    name = "demo_consolidated"

    @tool
    def unlink_demo(self) -> str:
        return "v1"


@register_tool_with_metadata(
    name="demo_consolidated",
    display_name="Demo Consolidated",
    description="v1",
    category=ToolCategory.DEVELOPMENT,
    file_access=ToolFileAccess.NONE,
    function_names=("unlink_demo",),
)
def demo_consolidated_tools() -> type[DemoConsolidatedTools]:
    return DemoConsolidatedTools
""",
        encoding="utf-8",
    )

    runtime_paths = orchestrator_runtime_paths(tmp_path)
    config = validate_config_with_runtime(
        {
            "models": {"default": {"provider": "openai", "id": "x"}},
            "plugins": [{"path": "./plugins/demo_consolidated"}],
            "agents": {
                "code": {
                    "display_name": "Code",
                    "tools": ["demo_consolidated"],
                    "include_default_tools": False,
                },
            },
            "tool_approval": {
                "default": "auto_approve",
                "rules": [{"match": "unlink_demo", "action": "require_approval"}],
            },
        },
        runtime_paths,
    )
    orchestrator = _MultiAgentOrchestrator(runtime_paths, config=config)
    orchestrator.running = True

    tasks: list[asyncio.Task[None]] = []
    try:
        initial = await orchestrator.reload_plugins_now(source="test")
        assert initial.active_plugin_names == ("demo_consolidated",)
        live_task = cached_plugin_module(tools_path)._BACKGROUND_TASK
        tasks.append(live_task)
        live_hooks = orchestrator.hook_registry
        assert config_plugins(config, runtime_paths).tools.entries["demo_consolidated"].description == "v1"

        tools_path.write_text(
            """import asyncio
from mindroom.plugin_api import ToolCategory, ToolFileAccess, Toolkit, register_tool_with_metadata, tool

_BACKGROUND_TASK = asyncio.create_task(asyncio.Event().wait(), name="retired-reload-v2")


class DemoConsolidatedTools(Toolkit):
    name = "demo_consolidated"

    @tool
    def demo_action_tool(self, action: str) -> str:
        return action


@register_tool_with_metadata(
    name="demo_consolidated",
    display_name="Demo Consolidated",
    description="v2",
    category=ToolCategory.DEVELOPMENT,
    file_access=ToolFileAccess.NONE,
    function_names=("demo_action_tool",),
    action_scoped_grants=("demo_action_tool",),
    retired_functions={"unlink_demo": "demo_action_tool"},
)
def demo_consolidated_tools() -> type[DemoConsolidatedTools]:
    return DemoConsolidatedTools
""",
            encoding="utf-8",
        )

        with (
            patch.object(
                orchestrator_module,
                "dispose_plugins",
                wraps=dispose_plugins,
            ) as dispose_spy,
            pytest.raises(ConfigRuntimeValidationError, match="demo_action_tool"),
        ):
            await orchestrator.reload_plugins_now(source="command")
        await asyncio.sleep(0)

        dispose_spy.assert_called_once()
        assert not live_task.done()
        assert all(task.get_name() != "retired-reload-v2" for task in asyncio.all_tasks())
        assert orchestrator.hook_registry is live_hooks
        live_metadata = config_plugins(config, runtime_paths).tools.entries["demo_consolidated"]
        assert live_metadata.description == "v1"
        assert live_metadata.retired_functions == {}
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


@hook("message:received")
async def _audit(ctx: object) -> None:
    """Be the one default-priority `message:received` hook of a plugin the reload tests write."""
    del ctx


def _write_hook_plugins_config(
    tmp_path: Path,
    plugin_entries: list[str | dict[str, Any]],
    *,
    role: str = "Helpful",
) -> None:
    """Write the config file of the plugin reload tests: one agent and ``plugin_entries`` in order."""
    config_data = {
        "models": {"default": {"provider": "anthropic", "id": "claude-sonnet-5-6"}},
        "router": {"model": "default"},
        "agents": {"assistant": {"display_name": "Assistant", "role": role, "model": "default", "rooms": ["lobby"]}},
        "administrators": ["@owner:localhost"],
        "plugins": plugin_entries,
    }
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(config_data, sort_keys=False), encoding="utf-8")


def _live_hook_context(orchestrator: _MultiAgentOrchestrator) -> ConfigReloadedContext:
    """Return a hook context bound to the orchestrator's live hook registry, as a dispatched hook would be."""
    return ConfigReloadedContext(
        event_name="config:reloaded",
        plugin_name="test",
        settings={},
        config=orchestrator.config,
        runtime_paths=orchestrator.runtime_paths,
        logger=MagicMock(),
        correlation_id="reload",
        _hook_registry_state=orchestrator.hook_registry_state,
        _hook_registry_snapshot=config_plugins(orchestrator.config, orchestrator.runtime_paths).hooks,
        changed_entities=(),
        added_entities=(),
        removed_entities=(),
        plugin_changes=(),
    )


def _live_hook_plugins(orchestrator: _MultiAgentOrchestrator) -> list[str]:
    return [hook.plugin_name for hook in orchestrator.hook_registry.hooks_for(EVENT_MESSAGE_RECEIVED)]


@pytest.mark.asyncio
async def test_a_hook_stays_active_through_a_config_edit_and_ends_with_a_plugin_publication(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """An edit that leaves the plugin entries alone keeps the live hooks; a plugin reload replaces them."""
    write_hook_plugin(tmp_path / "plugins" / "p", "p", [_audit])
    cutoff = date(2026, 12, 4)
    entries: list[str | dict[str, Any]] = [{"path": "./plugins/p", "settings": {"cutoff": cutoff}}]
    _write_hook_plugins_config(tmp_path, entries)
    _patch_orchestrator_plugin_update_test_runtime(monkeypatch)
    orchestrator = await initialize_from_config_file(orchestrator_runtime_paths(tmp_path))
    orchestrator.running = True
    context = _live_hook_context(orchestrator)
    assert context.is_active()
    _write_hook_plugins_config(tmp_path, entries, role="Edited")

    assert await orchestrator.config_reload._update_config() is True
    assert orchestrator.config.agents["assistant"].role == "Edited"
    assert orchestrator.config.plugins[0].settings["cutoff"] == cutoff
    assert context.is_active()
    assert _live_hook_context(orchestrator).is_active()

    await orchestrator.reload_plugins_now(source="test")

    assert not context.is_active()
    assert _live_hook_context(orchestrator).is_active()


@pytest.mark.asyncio
@pytest.mark.parametrize("role", ["Helpful", "Edited"], ids=["type-only", "with-agent-edit"])
async def test_a_plugin_setting_type_edit_republishes_the_live_hooks(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    role: str,
) -> None:
    """Reload a setting whose YAML type changed even though the Python values compare equal."""
    write_hook_plugin(tmp_path / "plugins" / "p", "p", [_audit])
    _write_hook_plugins_config(tmp_path, [{"path": "./plugins/p", "settings": {"retry": 0}}])
    _patch_orchestrator_plugin_update_test_runtime(monkeypatch)
    orchestrator = await initialize_from_config_file(orchestrator_runtime_paths(tmp_path))
    orchestrator.running = True
    previous = _live_hook_context(orchestrator)
    assert previous.is_active()
    _write_hook_plugins_config(tmp_path, [{"path": "./plugins/p", "settings": {"retry": False}}], role=role)

    assert await orchestrator.config_reload._update_config() is True
    assert orchestrator.config.agents["assistant"].role == role
    (hook_entry,) = orchestrator.hook_registry.hooks_for(EVENT_MESSAGE_RECEIVED)
    assert hook_entry.settings["retry"] is False
    assert not previous.is_active()
    assert _live_hook_context(orchestrator).is_active()


@pytest.mark.asyncio
async def test_reordering_plugins_publishes_them_with_their_hooks_in_the_new_order(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Plugin order orders hooks of equal priority, so reordering plugins is a plugin change that publishes."""
    write_hook_plugin(tmp_path / "plugins" / "p", "p", [_audit])
    write_hook_plugin(tmp_path / "plugins" / "q", "q", [_audit])
    _write_hook_plugins_config(tmp_path, ["./plugins/p", "./plugins/q"])
    _patch_orchestrator_plugin_update_test_runtime(monkeypatch)
    orchestrator = await initialize_from_config_file(orchestrator_runtime_paths(tmp_path))
    assert _live_hook_plugins(orchestrator) == ["p", "q"]
    previous = _live_hook_context(orchestrator)
    _write_hook_plugins_config(tmp_path, ["./plugins/q", "./plugins/p"])

    assert await orchestrator.config_reload._update_config() is True

    assert _live_hook_plugins(orchestrator) == ["q", "p"]
    assert not previous.is_active()
    assert _live_hook_context(orchestrator).is_active()


@pytest.mark.asyncio
async def test_a_reload_publishes_the_healthy_plugin_and_ends_the_task_a_failed_one_started(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A plugin whose tools module starts a task before its hooks module raises is skipped, and its task ends."""
    write_hook_plugin(tmp_path / "plugins" / "healthy", "healthy", [_audit])
    failing_root = tmp_path / "plugins" / "failing"
    failing_root.mkdir(parents=True)
    (failing_root / "mindroom.plugin.json").write_text(
        json.dumps({"name": "failing", "tools_module": "tools.py", "hooks_module": "hooks.py", "skills": []}),
        encoding="utf-8",
    )
    (failing_root / "tools.py").write_text(
        "import asyncio\nimport sys\n"
        "_TASK = asyncio.get_running_loop().create_task(asyncio.Event().wait())\n"
        "sys.modules['mindroom_test_task_probe'].tasks.append(_TASK)\n",
        encoding="utf-8",
    )
    (failing_root / "hooks.py").write_text("", encoding="utf-8")
    probe = ModuleType("mindroom_test_task_probe")
    probe.tasks = []
    monkeypatch.setitem(sys.modules, probe.__name__, probe)
    config = _runtime_bound_config(Config(plugins=["./plugins/healthy", "./plugins/failing"]), tmp_path)
    # The plugin breaks after the config that lists it was accepted.
    (failing_root / "hooks.py").write_text("raise RuntimeError('hooks module failed')\n", encoding="utf-8")
    await asyncio.gather(*probe.tasks, return_exceptions=True)
    probe.tasks.clear()
    orchestrator = _MultiAgentOrchestrator(runtime_paths_for(config), config=config)
    orchestrator.running = True

    try:
        result = await orchestrator.reload_plugins_now(source="command")
        await asyncio.sleep(0)

        assert result.active_plugin_names == ("healthy",)
        assert [plugin.path for plugin in result.skipped] == ["./plugins/failing"]
        assert _live_hook_plugins(orchestrator) == ["healthy"]
        assert len(probe.tasks) == 1
        assert probe.tasks[0].cancelled()
    finally:
        for task in probe.tasks:
            task.cancel()
        await asyncio.gather(*probe.tasks, return_exceptions=True)


_GENERAL_AGENT = {"display_name": "GeneralAgent", "model": "default"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("updated_sections", "account_names", "include_internal_user"),
    [
        pytest.param(
            {"agents": {"general": _GENERAL_AGENT, "writer": {"display_name": "WriterAgent", "model": "default"}}},
            ["writer"],
            False,
            id="new-agent",
        ),
        pytest.param(
            {"agents": {"general": {"display_name": "RenamedGeneralAgent", "model": "default"}}},
            ["general"],
            False,
            id="restarted-agent",
        ),
        pytest.param(
            {"agents": {"general": _GENERAL_AGENT}, "mindroom_user": {"username": "mindroom_user"}},
            [],
            True,
            id="internal-user",
        ),
    ],
)
async def test_update_config_keeps_current_config_when_account_preparation_fails(
    tmp_path: Path,
    updated_sections: dict[str, Any],
    account_names: list[str],
    include_internal_user: bool,
) -> None:
    """A reload publishes nothing until the accounts of started and restarted entities and a changed internal user exist."""
    models = {"default": {"provider": "openai", "id": "test-model"}}
    current_config = _runtime_bound_config(Config(agents={"general": _GENERAL_AGENT}, models=models), tmp_path)
    new_config = _runtime_bound_config(Config(models=models, **updated_sections), tmp_path)
    orchestrator = _MultiAgentOrchestrator(runtime_paths_for(current_config), config=current_config)
    install_bots(orchestrator, {ROUTER_AGENT_NAME: MagicMock(), "general": MagicMock()})
    orchestrator.running = True
    account_error = PermanentStartupError("configured entities share a Matrix ID")

    with (
        patch.object(orchestrator.config_reload, "load_config", return_value=published_config_load(new_config)),
        patch("mindroom.orchestrator.prepare_managed_accounts", new=AsyncMock(side_effect=account_error)) as prepare,
        pytest.raises(PermanentStartupError, match="share a Matrix ID"),
    ):
        await orchestrator.config_reload._update_config()

    assert orchestrator.config is current_config
    prepare.assert_awaited_once_with(
        new_config,
        orchestrator.runtime_paths,
        account_names,
        include_internal_user=include_internal_user,
        update_runtime_state=False,
    )


@pytest.mark.asyncio
async def test_update_config_starts_agent_added_only_by_personal_agent_roster(tmp_path: Path) -> None:
    """A roster entry changes no authored byte, but its generated agent still needs the reload."""
    paths = test_runtime_paths(tmp_path)
    current_config = validate_config_with_runtime(deepcopy(PERSONAL_AGENTS_BASE), paths)
    _append_personal_agent_roster_entry(paths, personal_agent_entry())
    new_config = validate_config_with_runtime(deepcopy(PERSONAL_AGENTS_BASE), paths)
    assert current_config.authored_model_dump() == new_config.authored_model_dump()
    orchestrator = _MultiAgentOrchestrator(paths, config=current_config)
    install_bots(orchestrator, {ROUTER_AGENT_NAME: MagicMock()})
    orchestrator.running = True

    with (
        patch.object(orchestrator.config_reload, "load_config", return_value=published_config_load(new_config)),
        patch(
            "mindroom.orchestrator.prepare_managed_accounts",
            new=AsyncMock(side_effect=PermanentStartupError("stop")),
        ) as prepare,
        pytest.raises(PermanentStartupError, match="stop"),
    ):
        await orchestrator.config_reload._update_config()

    assert orchestrator.config is current_config
    assert prepare.await_args.args[2] == ["mind_alice_smith"]


@pytest.mark.asyncio
async def test_initialize_binds_nothing_when_entity_account_preparation_fails(tmp_path: Path) -> None:
    """Startup must not bind the journal or build bots before entity accounts validate."""
    config = _runtime_bound_config(
        Config(
            agents={"general": {"display_name": "GeneralAgent", "model": "default"}},
            models={"default": {"provider": "openai", "id": "test-model"}},
        ),
        tmp_path,
    )
    orchestrator = _MultiAgentOrchestrator(runtime_paths_for(config), config=config)
    account_error = PermanentStartupError("configured entities share a Matrix ID")

    with (
        patch("mindroom.orchestrator.prepare_managed_accounts", new=AsyncMock(side_effect=account_error)),
        pytest.raises(PermanentStartupError, match="share a Matrix ID"),
    ):
        await orchestrator.initialize()

    assert orchestrator._open_journal is None
    assert orchestrator.agent_bots == {}


@pytest.mark.asyncio
async def test_initialize_can_finish_after_shutdown_is_requested(tmp_path: Path) -> None:
    """The shutdown signal closes reload admission without failing already-running initialization."""
    write_hook_plugin(tmp_path / "plugin", "demo", [_audit])
    config = _runtime_bound_config(Config(plugins=["./plugin"], server_emoji={"enabled": False}), tmp_path)
    shutdown_requested = asyncio.Event()
    orchestrator = _MultiAgentOrchestrator(
        runtime_paths_for(config),
        config=config,
        shutdown_requested=shutdown_requested,
    )

    async def prepare_accounts(*_args: object, **_kwargs: object) -> dict[str, AgentMatrixUser]:
        shutdown_requested.set()
        return {}

    try:
        with patch("mindroom.orchestrator.prepare_managed_accounts", side_effect=prepare_accounts):
            await orchestrator.initialize(sync_mcp=False)

        assert shutdown_requested.is_set()
        assert not orchestrator._stopping
        assert _live_hook_plugins(orchestrator) == ["demo"]
    finally:
        await orchestrator.stop()


@pytest.mark.asyncio
async def test_ready_personal_agent_nudges_every_bots_reconciliation(tmp_path: Path) -> None:
    """A generated agent's first sync lets whichever bot observes onboarding onboard its owner at once."""
    paths = test_runtime_paths(tmp_path)
    _append_personal_agent_roster_entry(paths, personal_agent_entry())
    data = deepcopy(PERSONAL_AGENTS_BASE) | {"agents": {"general": {"display_name": "General"}}}
    orchestrator = _MultiAgentOrchestrator(paths, config=validate_config_with_runtime(data, paths))
    router, general = MagicMock(spec=AgentBot), MagicMock(spec=AgentBot)
    install_bots(orchestrator, {ROUTER_AGENT_NAME: router, "general": general})

    await orchestrator.handle_bot_ready(MagicMock(spec=AgentBot, agent_name="general"))
    router.personal_room_target_ready.assert_not_called()
    await orchestrator.handle_bot_ready(MagicMock(spec=AgentBot, agent_name="mind_alice_smith"))
    router.personal_room_target_ready.assert_called_once_with()
    general.personal_room_target_ready.assert_called_once_with()


@pytest.mark.asyncio
async def test_update_config_cancels_tasks_for_removed_plugins(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Config-driven plugin removal should tear down the old live plugin runtime."""
    hooks_path = _write_plugin_removal_test_files(tmp_path)
    task = asyncio.create_task(asyncio.Event().wait())
    try:
        _write_plugin_removal_test_config(tmp_path, with_plugin=True)
        _patch_orchestrator_plugin_update_test_runtime(monkeypatch)
        orchestrator = await initialize_from_config_file(orchestrator_runtime_paths(tmp_path))

        hooks_module = cached_plugin_module(hooks_path.resolve())
        package_root = hooks_module.__name__.split(".", 1)[0]
        hooks_module._AUTO_POKE_TASK = task

        _write_plugin_removal_test_config(tmp_path, with_plugin=False)
        updated = await orchestrator.config_reload._update_config()
        await asyncio.sleep(0)

        assert updated is True
        assert task.cancelled()
        assert all(
            cached.module.__file__ != str(hooks_path.resolve()) for cached in plugin_module.MODULE_IMPORT_CACHE.values()
        )
        assert not any(
            module_name == package_root or module_name.startswith(f"{package_root}.") for module_name in sys.modules
        )
        assert not orchestrator.hook_registry.has_hooks(EVENT_MESSAGE_RECEIVED)
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_initialize_and_reload_warn_about_foreign_homeserver_authorities(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Startup and every applied reload must name authorities homed on another homeserver."""
    warning = (
        "Administrators, room invitees, or room admins are on another homeserver; remove them unless you trust them"
    )

    def write_config(*, administrators: list[str], invite_users: list[str]) -> None:
        config_data = {
            "models": {"default": {"provider": "anthropic", "id": "claude-sonnet-5"}},
            "router": {"model": "default"},
            "agents": {"assistant": {"display_name": "Assistant", "model": "default", "rooms": ["lobby"]}},
            "administrators": administrators,
            "room_defaults": {"invite_users": invite_users},
        }
        (tmp_path / "config.yaml").write_text(yaml.safe_dump(config_data, sort_keys=False), encoding="utf-8")

    _patch_orchestrator_plugin_update_test_runtime(monkeypatch)
    write_config(administrators=["@owner:localhost"], invite_users=["@test:m-test-4.mindroom.chat"])
    with capture_logs() as startup_logs:
        orchestrator = await initialize_from_config_file(orchestrator_runtime_paths(tmp_path))

    write_config(administrators=["@owner:localhost", "@admin:remote.example"], invite_users=["@owner:localhost"])
    with capture_logs() as reload_logs:
        updated = await orchestrator.config_reload._update_config()

    assert updated is False
    assert [log["user_ids"] for log in startup_logs if log["event"] == warning] == [["@test:m-test-4.mindroom.chat"]]
    assert [log["user_ids"] for log in reload_logs if log["event"] == warning] == [["@admin:remote.example"]]


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["admins", "name", "personal-on", "personal-off"])
async def test_update_config_only_reconciles_managed_space_for_managed_changes(tmp_path: Path, change: str) -> None:
    """The personal-link flag publishes normally without rerunning managed Space setup/invitations."""
    owner, new_admin = "@owner:localhost", "@new-admin:localhost"
    initial_config = Config(
        rooms={"lobby": {}},
        room_defaults={"admins": [owner]},
        matrix_space={"include_personal_rooms": change == "personal-off"},
    )
    updated_config = initial_config.model_copy(deep=True)
    if change == "admins":
        updated_config.room_defaults.admins = [owner, new_admin]
    elif change == "name":
        updated_config.matrix_space.name = "New root"
    else:
        updated_config.matrix_space.include_personal_rooms = change == "personal-on"
    orchestrator = _MultiAgentOrchestrator(runtime_paths=orchestrator_runtime_paths(tmp_path), config=initial_config)
    client = AsyncMock(spec=nio.AsyncClient, user_id="@router:localhost", rooms={})
    client.room_get_state.return_value = nio.RoomGetStateResponse([], "!lobby:localhost")
    client.joined_rooms.return_value = nio.JoinedRoomsResponse([])
    router = MagicMock(spec=AgentBot, running=True, client=client, agent_name=ROUTER_AGENT_NAME)
    install_bots(orchestrator, {ROUTER_AGENT_NAME: router})
    room_ids = {"lobby": "!lobby:localhost"}

    with (
        patch.object(orchestrator.config_reload, "load_config", return_value=published_config_load(updated_config)),
        patch.object(orchestrator._rooms, "ensure_rooms_exist", new=AsyncMock(return_value=room_ids)) as ensure_rooms,
        patch(
            "mindroom.orchestration.rooms.ensure_root_space",
            new=AsyncMock(return_value="!space:localhost"),
        ) as space,
    ):
        updated = await orchestrator.config_reload._update_config()

    assert updated is False  # No bots had to restart.
    router.apply_published_config.assert_called_once_with()
    should_reconcile = change in {"admins", "name"}
    assert ensure_rooms.await_count == space.await_count == int(should_reconcile)
    if should_reconcile:
        assert space.await_args.kwargs["admin_user_ids"] == ({owner, new_admin} if change == "admins" else {owner})


@pytest.mark.asyncio
async def test_initialize_and_reload_warn_about_unrestricted_file_access_next_to_worker_code_tools(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Startup and every applied reload must flag path tools that can bypass a worker-isolated shell."""
    warning = (
        "Agent isolates code tools in a worker, but primary-process tools that are not confined "
        "by file_access can read runtime secrets"
    )

    def write_config(agent_name: str) -> None:
        config_data = {
            "models": {"default": {"provider": "anthropic", "id": "claude-sonnet-5"}},
            "router": {"model": "default"},
            "agents": {
                agent_name: {
                    "display_name": agent_name.title(),
                    "model": "default",
                    "rooms": ["lobby"],
                    "tools": ["shell", "gmail"],
                    "worker_tools": ["shell"],
                    "file_access": "unrestricted",
                },
            },
        }
        (tmp_path / "config.yaml").write_text(yaml.safe_dump(config_data, sort_keys=False), encoding="utf-8")

    _patch_orchestrator_plugin_update_test_runtime(monkeypatch)
    write_config("coder")
    with capture_logs() as startup_logs:
        orchestrator = await initialize_from_config_file(orchestrator_runtime_paths(tmp_path))

    write_config("builder")
    with capture_logs() as reload_logs:
        updated = await orchestrator.config_reload._update_config()

    assert updated is True
    assert [log["agent"] for log in startup_logs if log["event"] == warning] == ["coder"]
    assert [log["agent"] for log in reload_logs if log["event"] == warning] == ["builder"]


@pytest.mark.asyncio
async def test_update_config_serializes_live_plugin_reload_against_staged_plugin_commit(
    tmp_path: Path,
) -> None:
    """A concurrent live reload must wait until the staged config reload commit finishes."""
    plugin_root = tmp_path / "plugins" / "demo"
    plugin_root.mkdir(parents=True)
    hooks_path = plugin_root / "hooks.py"
    (plugin_root / "mindroom.plugin.json").write_text(
        '{"name":"demo","hooks_module":"hooks.py","skills":[]}',
        encoding="utf-8",
    )
    hooks_path.write_text("VALUE = 1\n", encoding="utf-8")

    other_root = tmp_path / "plugins" / "other"
    other_root.mkdir(parents=True)
    (other_root / "mindroom.plugin.json").write_text(
        '{"name":"other","hooks_module":"hooks.py","skills":[]}',
        encoding="utf-8",
    )
    (other_root / "hooks.py").write_text("OTHER = 1\n", encoding="utf-8")

    current_config = _runtime_bound_config(
        Config(
            agents={"general": {"display_name": "GeneralAgent", "model": "default"}},
            models={"default": {"provider": "openai", "id": "test-model"}},
            plugins=["./plugins/demo"],
        ),
        tmp_path,
    )
    new_config = _runtime_bound_config(
        Config(
            agents={"general": {"display_name": "GeneralAgent", "model": "default"}},
            models={"default": {"provider": "openai", "id": "test-model"}},
            plugins=["./plugins/demo", "./plugins/other"],
        ),
        tmp_path,
    )

    orchestrator = _MultiAgentOrchestrator(runtime_paths_for(current_config), config=current_config)
    orchestrator.running = True

    plan = ConfigUpdatePlan(new_config=new_config)
    reload_task: asyncio.Task[PluginReloadResult] | None = None
    try:
        await orchestrator.reload_plugins_now(source="initial")
        assert cached_plugin_module(hooks_path.resolve()).VALUE == 1

        async def start_blocked_reload(*_args: object, **_kwargs: object) -> set[str]:
            nonlocal reload_task
            hooks_path.write_text("VALUE = 2\n", encoding="utf-8")
            reload_task = asyncio.create_task(orchestrator.reload_plugins_now(source="interleaved"))
            await asyncio.sleep(0)
            assert reload_task is not None
            assert not reload_task.done()
            return set()

        with (
            patch.object(orchestrator.config_reload, "load_config", return_value=published_config_load(new_config)),
            patch(
                "mindroom.orchestration.config_lifecycle.build_config_update_plan",
                side_effect=lambda **kwargs: replace(plan, plugin_changes=kwargs["plugin_changes"]),
            ),
            # Removal runs after the changed plugins are staged and before they are committed.
            patch.object(orchestrator.fleet, "remove", new=AsyncMock(side_effect=start_blocked_reload)),
            patch.object(orchestrator, "_sync_mcp_manager", new=AsyncMock(return_value=set())),
            patch.object(orchestrator, "_sync_runtime_support_services", new=AsyncMock()),
        ):
            updated = await orchestrator.config_reload._update_config()

        assert updated is False
        assert reload_task is not None
        result = await reload_task

        assert result.active_plugin_names == ("demo", "other")
        assert cached_plugin_module(hooks_path.resolve()).VALUE == 2
    finally:
        if reload_task is not None:
            await asyncio.gather(reload_task, return_exceptions=True)


@pytest.mark.asyncio
async def test_config_update_serializes_manual_plugin_reload_and_mcp_catalog_change(
    tmp_path: Path,
) -> None:
    """Manual plugin reloads and MCP restarts must wait for config application."""
    config = _runtime_bound_config(
        Config(
            agents={"agent1": AgentConfig(display_name="Agent 1", tools=["mcp_demo"])},
            mcp_servers={"demo": {"transport": "stdio", "command": "npx"}},
        ),
        tmp_path,
    )
    orchestrator = _MultiAgentOrchestrator(runtime_paths_for(config), config=config)
    orchestrator.running = True
    # The catalog change restarts only dependents that have a bot.
    install_bots(orchestrator, {"agent1": MagicMock(spec=AgentBot, running=True)})
    reloaded_config = _runtime_bound_config(
        Config(
            agents={"agent1": AgentConfig(display_name="Agent 1", tools=["mcp_demo"])},
            mcp_servers={"demo": {"transport": "stdio", "command": "npx"}},
            defaults={"enable_streaming": False},
        ),
        tmp_path,
    )
    apply_started = asyncio.Event()
    finish_apply = asyncio.Event()

    async def apply_update_plan(_current_config: Config, _plan: ConfigUpdatePlan) -> bool:
        apply_started.set()
        await finish_apply.wait()
        return False

    staged = PluginGeneration()
    with (
        patch.object(orchestrator.config_reload, "load_config", return_value=published_config_load(reloaded_config)),
        patch.object(orchestrator.config_reload, "apply_update_plan", new=apply_update_plan),
        patch("mindroom.orchestrator.prepare_plugins", return_value=staged) as prepare_plugins_mock,
    ):
        config_task = asyncio.create_task(orchestrator.config_reload._update_config())
        await asyncio.wait_for(apply_started.wait(), timeout=1)
        plugin_task = asyncio.create_task(orchestrator.reload_plugins_now(source="test"))
        mcp_task = asyncio.create_task(orchestrator._handle_mcp_catalog_change("demo"))
        await asyncio.sleep(0)

        assert not plugin_task.done()
        assert not mcp_task.done()
        prepare_plugins_mock.assert_not_called()

        # The authoritative under-lock recheck must observe the config current
        # when the queued MCP replacement finally applies.
        replacement_config = _runtime_bound_config(Config(), tmp_path)
        orchestrator.config = replacement_config
        finish_apply.set()
        assert await config_task is False
        assert (await plugin_task).active_plugin_names == ()
        await mcp_task

    prepare_plugins_mock.assert_called_once_with(replacement_config, orchestrator.runtime_paths)


@pytest.mark.asyncio
async def test_deferred_mcp_catalog_restart_drains_skill_reviews_and_notices_before_replacing_bots(
    tmp_path: Path,
) -> None:
    """A catalog-triggered replacement must wait for the old bot's reviews and notices to unwind."""
    config = _runtime_bound_config(
        Config(
            agents={"agent1": AgentConfig(display_name="Agent 1", tools=["mcp_demo"])},
            mcp_servers={"demo": {"transport": "stdio", "command": "npx"}},
        ),
        tmp_path,
    )
    runtime = _MultiAgentOrchestrator(runtime_paths_for(config), config=config)
    runtime.running = True
    install_bots(runtime, {"agent1": MagicMock(spec=AgentBot, running=True)})
    started = [asyncio.Event(), asyncio.Event()]
    cancelled = [asyncio.Event(), asyncio.Event()]
    release = asyncio.Event()

    async def active(ready: asyncio.Event, unwinding: asyncio.Event) -> None:
        ready.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            unwinding.set()
            await release.wait()
            raise

    review, notice = [
        asyncio.create_task(active(ready, unwind)) for ready, unwind in zip(started, cancelled, strict=True)
    ]
    runtime.skill_reviews._reviews["agent1:session"] = review
    runtime.skill_reviews._notices[notice] = "agent1"
    await asyncio.wait_for(asyncio.gather(*(event.wait() for event in started)), timeout=5)

    async def replace_fleet(names: set[str]) -> EntityStartResults:
        assert names == runtime.skill_reviews._fenced_agents == {"agent1"}
        assert review.cancelled()
        assert notice.cancelled()
        return EntityStartResults()

    with (
        patch.object(runtime.fleet, "replace", side_effect=replace_fleet) as replace_bots,
        patch.object(runtime, "_set_up_rooms_then_bind", new=AsyncMock()),
    ):
        restart = asyncio.create_task(runtime._apply_mcp_catalog_change("demo"))
        try:
            await asyncio.wait_for(asyncio.gather(*(event.wait() for event in cancelled)), timeout=5)
            replace_bots.assert_not_awaited()
        finally:
            release.set()
            await asyncio.wait_for(restart, timeout=5)
        replace_bots.assert_awaited_once_with({"agent1"})
    assert not runtime.skill_reviews._fenced_agents


def _reply_request(agent_name: str) -> ResponseRequest:
    """Return one request for ``agent_name`` to answer ``$reply`` in ``!room:localhost``."""
    return ResponseRequest(
        sources=ResponseSources(
            pending_event_ids=("$reply",),
            logical_source_event_ids=("$reply",),
        ),
        thread_history=(),
        prompt="Hello",
        response_envelope=request_envelope(
            room_id="!room:localhost",
            reply_to_event_id="$reply",
            agent_name=agent_name,
        ),
    )


@pytest.mark.asyncio
async def test_queued_config_reload_waits_for_in_flight_response(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    mock_agent_users: dict[str, AgentMatrixUser],
) -> None:
    """A queued reload applies its update plan only after the in-flight response finishes."""
    monkeypatch.setattr("mindroom.orchestration.config_lifecycle._CONFIG_RELOAD_DEBOUNCE_SECONDS", 0.01)
    monkeypatch.setattr("mindroom.orchestration.config_lifecycle._REPLACEMENT_DRAIN_IDLE_POLL_SECONDS", 0.01)

    config = _runtime_bound_config(
        Config(
            agents={"agent1": AgentConfig(display_name="Agent 1", rooms=["lobby"])},
            router=RouterConfig(model="default"),
        ),
        tmp_path,
    )
    bot = make_test_agent_bot(
        agent_user=mock_agent_users["agent1"],
        config=config,
        runtime_paths=runtime_paths_for(config),
    )
    bot.client = AsyncMock()

    response_started = asyncio.Event()
    release_response = asyncio.Event()

    runner = unwrap_extracted_collaborator(bot._response_runner)
    request = _reply_request(bot.agent_name)

    async def run_response() -> SourceFate:
        response_started.set()
        await release_response.wait()
        return Owned()

    # The bot's runtime owns the one shared gate that every managed bot admits through and a reload drains.
    orchestrator = bot.orchestrator
    reloaded_config = _runtime_bound_config(
        config.model_copy(update={"defaults": config.defaults.model_copy(update={"enable_streaming": False})}),
        tmp_path,
    )
    load_config_mock = MagicMock(return_value=published_config_load(reloaded_config))
    monkeypatch.setattr(orchestrator.config_reload, "load_config", load_config_mock)
    orchestrator.config_reload.apply_update_plan = AsyncMock(return_value=True)

    response_task = asyncio.create_task(
        runner._run_locked_response_lifecycle(
            request,
            response_kind="ai",
            locked_operation=run_response,
        ),
    )

    try:
        await asyncio.wait_for(response_started.wait(), timeout=1)
        assert bot.in_flight_response_count == 1

        orchestrator.config_reload.request_reload()
        task = orchestrator.config_reload._reload_task
        assert task is not None

        await asyncio.sleep(0.05)
        load_config_mock.assert_called_once()
        orchestrator.config_reload.apply_update_plan.assert_not_awaited()

        release_response.set()
        await asyncio.wait_for(response_task, timeout=1)
        await asyncio.wait_for(task, timeout=1)

        orchestrator.config_reload.apply_update_plan.assert_awaited_once()
    finally:
        release_response.set()
        await asyncio.gather(response_task, return_exceptions=True)
        await orchestrator.config_reload.cancel()


def _entity_edit_config(change: Callable[[dict[str, Any]], object] | None = None) -> Config:
    data: dict[str, Any] = {
        "agents": {
            "helper": {
                "display_name": "Helper",
                "default_subagent_model": "default",
                "tools": [{"shell": {"enable_run_shell_command": False}}],
            },
            "other": {"display_name": "Other"},
        },
        "teams": {"crew": {"display_name": "Crew", "role": "Coordinate", "agents": ["helper"]}},
        "models": {
            "default": {"provider": "openai", "id": "gpt-6.1-sol"},
            "fast": {"provider": "openai", "id": "gpt-6-luna"},
        },
        "mcp_servers": {"docs": {"transport": "stdio", "command": "npx"}},
        "judgments": {"mid-turn": {"provider": "typesafe"}},
    }
    if change is not None:
        change(data)
    return _runtime_bound_config(Config.model_validate(data))


def _entity_edit_plan(
    change: Callable[[dict[str, Any]], object],
    *,
    stopped: AbstractSet[str] = frozenset(),
) -> ConfigUpdatePlan:
    entities = {ROUTER_AGENT_NAME, "helper", "other", "crew"}
    new_config = _entity_edit_config(change)
    return build_config_update_plan(
        current_config=_entity_edit_config(),
        new_config=new_config,
        bots={entity: AsyncMock(running=entity not in stopped) for entity in entities},
    )


def test_every_agent_and_team_field_is_classified_for_config_reload() -> None:
    """A new entity field must be classified, so it cannot silently skip a restart its bot needs."""
    assert set(AgentConfig.model_fields) >= _AGENT_LIVE_FIELDS
    assert set(AgentConfig.model_fields) - _AGENT_LIVE_FIELDS == {
        "display_name",
        "accept_invites",
        "private",
        "matrix_username",
    }
    assert set(TeamConfig.model_fields) >= _TEAM_LIVE_FIELDS
    assert set(TeamConfig.model_fields) - _TEAM_LIVE_FIELDS == {"display_name", "accept_invites"}


def _update_helper(**fields: object) -> Callable[[dict[str, Any]], object]:
    return lambda data: data["agents"]["helper"].update(fields)


@pytest.mark.parametrize(
    ("change", "entity"),
    [
        pytest.param(_update_helper(instructions=["Be brief."]), "helper", id="instructions"),
        pytest.param(_update_helper(desktop_pairing_users=["@guest:localhost"]), "helper", id="desktop-pairing-users"),
        pytest.param(_update_helper(model="fast"), "helper", id="model"),
        pytest.param(_update_helper(max_model_calls_per_turn=3), "helper", id="agent-model-call-limit"),
        pytest.param(_update_helper(tools=["shell", "calculator"]), "helper", id="tools"),
        pytest.param(
            _update_helper(tools=[{"shell": {"enable_run_shell_command": True}}]),
            "helper",
            id="tool-override",
        ),
        pytest.param(_update_helper(participation={"decline_reaction": "👍"}), "helper", id="participation"),
        pytest.param(_update_helper(mid_turn={"judgment": "mid-turn"}), "helper", id="mid-turn"),
        pytest.param(_update_helper(contacts={"rules": ["Be brief."]}), "helper", id="contacts"),
        pytest.param(_update_helper(cheap_model="fast"), "helper", id="cheap-model"),
        pytest.param(_update_helper(default_subagent_model="fast"), "helper", id="default-subagent-model"),
        pytest.param(_update_helper(allowed_subagent_models=["default"]), "helper", id="allowed-subagent-models"),
        pytest.param(_update_helper(allow_ai_tags=["local"]), "helper", id="agent-trust-zone"),
        pytest.param(_update_helper(cheap_model="fast", cold_cache={}), "helper", id="cold-cache"),
        pytest.param(_update_helper(access={"users": ["@alice:localhost"]}), "helper", id="access"),
        pytest.param(_update_helper(listen={"rooms": ["!lobby:localhost"], "tools": ["shell"]}), "helper", id="listen"),
        pytest.param(lambda data: data["teams"]["crew"].update(mode="collaborate"), "crew", id="team-mode"),
        pytest.param(
            lambda data: data["teams"]["crew"].update(max_model_calls_per_turn=4),
            "crew",
            id="team-model-call-limit",
        ),
        pytest.param(lambda data: data["teams"]["crew"].update(agents=["helper", "other"]), "crew", id="team-members"),
    ],
)
def test_config_update_plan_applies_live_entity_edits_without_restarting(
    change: Callable[[dict[str, Any]], object],
    entity: str,
) -> None:
    """Edits to fields running bots read live reach them through the unchanged-bot path."""
    plan = _entity_edit_plan(change)

    assert plan.restart == set()
    assert plan.live_updated == {entity}


def test_config_update_plan_applies_one_users_ai_zone_without_restarting(tmp_path: Path) -> None:
    """A user override's zone reaches that user's running agent through the live config."""
    paths = test_runtime_paths(tmp_path)
    entry = personal_agent_entry()
    _append_personal_agent_roster_entry(paths, entry)
    data = deepcopy(PERSONAL_AGENTS_BASE)
    data["personal_agents"]["mind"]["users"] = {entry.user_id: {"allow_ai_tags": ["local"]}}
    unzoned = validate_config_with_runtime(deepcopy(PERSONAL_AGENTS_BASE), paths)
    zoned = validate_config_with_runtime(data, paths)
    bots = {name: AsyncMock(running=True) for name in (ROUTER_AGENT_NAME, entry.agent_name)}

    for current, new in ((unzoned, zoned), (zoned, unzoned)):
        plan = build_config_update_plan(current_config=current, new_config=new, bots=bots)

        assert plan.restart == set()
        assert plan.live_updated == {entry.agent_name}


def test_config_update_plan_reconciles_the_rooms_of_an_agent_whose_contacts_are_set_or_removed() -> None:
    """An agent keeps its contact rooms only while it has contacts, so it leaves them without a restart once removed."""
    with_contacts = _update_helper(contacts={})
    bots = {entity: AsyncMock(running=True) for entity in (ROUTER_AGENT_NAME, "helper", "other", "crew")}

    def plan(current: Config, new: Config) -> ConfigUpdatePlan:
        return build_config_update_plan(current_config=current, new_config=new, bots=bots)

    removed = plan(_entity_edit_config(with_contacts), _entity_edit_config())
    added = plan(_entity_edit_config(), _entity_edit_config(with_contacts))
    changed = plan(_entity_edit_config(with_contacts), _entity_edit_config(_update_helper(contacts={"rules": ["x"]})))

    assert (removed.restart, removed.reconcile_rooms) == (set(), {"helper"})
    assert (added.restart, added.reconcile_rooms) == (set(), {"helper"})
    assert (changed.restart, changed.reconcile_rooms) == (set(), set())


@pytest.mark.parametrize(
    ("change", "restarted"),
    [
        pytest.param(_update_helper(display_name="Helpful"), {"helper"}, id="display-name"),
        pytest.param(_update_helper(accept_invites=False), {"helper"}, id="accept-invites"),
        pytest.param(lambda data: data["agents"]["other"].update(private={"per": "user"}), {"other"}, id="private"),
        pytest.param(_update_helper(tools=["shell", "desktop"]), {"helper"}, id="desktop"),
        pytest.param(_update_helper(tools=["shell", "mcp_docs"]), {"helper"}, id="mcp-tool"),
        pytest.param(
            lambda data: data.update(defaults={"tools": ["scheduler", "desktop"]}),
            {"helper", "other"},
            id="inherited-desktop",
        ),
        pytest.param(lambda data: data["teams"]["crew"].update(display_name="Crew Two"), {"crew"}, id="team-name"),
        pytest.param(lambda data: data["teams"]["crew"].update(accept_invites=False), {"crew"}, id="team-invites"),
    ],
)
def test_config_update_plan_restarts_only_entities_whose_startup_inputs_changed(
    change: Callable[[dict[str, Any]], object],
    restarted: set[str],
) -> None:
    """Fields a bot reads only when it starts restart that bot and no other."""
    plan = _entity_edit_plan(change)

    assert plan.restart == restarted
    assert plan.live_updated == set()


def _remove_other_and_crew(data: dict[str, Any]) -> None:
    del data["agents"]["other"]
    del data["teams"]["crew"]


def _remove_helper_and_change_docs_server(data: dict[str, Any]) -> None:
    del data["agents"]["helper"]
    data["teams"]["crew"]["agents"] = ["other"]
    data["mcp_servers"]["docs"]["command"] = "uvx"


def _helper_uses_docs(data: dict[str, Any]) -> None:
    data["agents"]["helper"]["tools"] = ["mcp_docs"]


@pytest.mark.parametrize(
    ("change", "removed"),
    [
        pytest.param(_remove_other_and_crew, {"other", "crew"}, id="plain-removal"),
        pytest.param(_remove_helper_and_change_docs_server, {"helper"}, id="removed-mcp-dependent"),
    ],
)
def test_config_update_plan_removes_deleted_entities_without_restarting_them(
    change: Callable[[dict[str, Any]], object],
    removed: set[str],
) -> None:
    """A deleted entity is only removed, so its removal path still finds its bot."""
    entities = {ROUTER_AGENT_NAME, "helper", "other", "crew"}
    current_config = _entity_edit_config(_helper_uses_docs)
    new_config = _entity_edit_config(change)
    plan = build_config_update_plan(
        current_config=current_config,
        new_config=new_config,
        bots={entity: AsyncMock(running=True) for entity in entities},
        plugin_changes=("plugins/changed",),
    )

    assert plan.remove == removed
    assert not plan.restart & removed


def _crew_becomes_agent(data: dict[str, Any]) -> None:
    del data["teams"]["crew"]
    data["agents"]["crew"] = {"display_name": "Crew"}


def _other_becomes_team(data: dict[str, Any]) -> None:
    del data["agents"]["other"]
    data["teams"]["other"] = {"display_name": "Other", "role": "Coordinate", "agents": ["helper"]}


@pytest.mark.parametrize(
    ("change", "entity"),
    [
        pytest.param(_crew_becomes_agent, "crew", id="team-to-agent"),
        pytest.param(_other_becomes_team, "other", id="agent-to-team"),
    ],
)
def test_config_update_plan_rebuilds_an_entity_that_changes_kind_under_the_same_name(
    change: Callable[[dict[str, Any]], object],
    entity: str,
) -> None:
    """The kept account needs the other kind of bot, so the entity restarts instead of keeping its old bot."""
    plan = _entity_edit_plan(change)

    assert entity in plan.restart
    assert entity not in plan.start | plan.remove


@pytest.mark.parametrize(
    ("section", "entity"),
    [pytest.param("teams", "crew", id="team"), pytest.param("agents", "other", id="agent")],
)
def test_config_update_plan_rebuilds_a_bot_left_over_from_a_failed_removal(section: str, entity: str) -> None:
    """Restoring an entity whose removal failed part way rebuilds its half-stopped bot instead of keeping it."""
    removal_config = _entity_edit_config(lambda data: data[section].pop(entity))
    plan = build_config_update_plan(
        current_config=removal_config,
        new_config=_entity_edit_config(),
        bots={name: AsyncMock(running=True) for name in (ROUTER_AGENT_NAME, "helper", "other", "crew")},
    )

    assert entity in plan.restart
    assert entity not in plan.start | plan.remove


@pytest.mark.parametrize(
    ("change", "entity"),
    [
        pytest.param(_update_helper(instructions=["Be brief."]), "helper", id="agent"),
        pytest.param(lambda data: data["teams"]["crew"].update(mode="collaborate"), "crew", id="team"),
    ],
)
def test_config_update_plan_restarts_a_stopped_bot_for_any_edit(
    change: Callable[[dict[str, Any]], object],
    entity: str,
) -> None:
    """An edit to a bot whose startup failed retries that startup, even for a field read live."""
    plan = _entity_edit_plan(change, stopped={entity})

    assert plan.restart == {entity}
    assert plan.live_updated == set()


@pytest.mark.parametrize("prompt_name", ["HIDDEN_TOOL_CALLS_PROMPT", "DELEGATE_BACKGROUND_JOB_INSTRUCTIONS"])
def test_config_update_plan_restarts_running_entities_when_construction_prompts_change(prompt_name: str) -> None:
    """Construction-time root prompt overrides should restart running agents, teams, and router."""
    old_config = _runtime_bound_config(
        Config(
            agents={"general": AgentConfig(display_name="General Agent", rooms=["lobby"])},
            teams={
                "team1": TeamConfig(
                    display_name="Team 1",
                    role="Collaborate",
                    agents=["general"],
                ),
            },
            router=RouterConfig(model="default"),
        ),
    )
    new_config = _runtime_bound_config(
        Config(
            agents={"general": AgentConfig(display_name="General Agent", rooms=["lobby"])},
            teams={
                "team1": TeamConfig(
                    display_name="Team 1",
                    role="Collaborate",
                    agents=["general"],
                ),
            },
            router=RouterConfig(model="default"),
            prompts={prompt_name: "Custom construction-time prompt."},
        ),
    )

    running_entities = {ROUTER_AGENT_NAME, "general", "team1"}
    plan = build_config_update_plan(
        current_config=old_config,
        new_config=new_config,
        bots={entity: AsyncMock() for entity in running_entities},
    )

    assert plan.restart == running_entities


def test_config_update_plan_does_not_restart_for_request_time_prompt_change() -> None:
    """Request-time prompt overrides should not tear down running entities."""
    old_config = _runtime_bound_config(
        Config(
            agents={"general": AgentConfig(display_name="General Agent")},
            teams={
                "team1": TeamConfig(
                    display_name="Team 1",
                    role="Collaborate",
                    agents=["general"],
                ),
            },
            router=RouterConfig(model="default"),
        ),
    )
    new_config = _runtime_bound_config(
        Config(
            agents={"general": AgentConfig(display_name="General Agent")},
            teams={
                "team1": TeamConfig(
                    display_name="Team 1",
                    role="Collaborate",
                    agents=["general"],
                ),
            },
            router=RouterConfig(model="default"),
            prompts={"ROUTER_AGENT_SELECTION_PROMPT_TEMPLATE": "Pick one agent: {agents_info}\n{message}"},
        ),
    )

    running_entities = {ROUTER_AGENT_NAME, "general", "team1"}
    plan = build_config_update_plan(
        current_config=old_config,
        new_config=new_config,
        bots={entity: AsyncMock() for entity in running_entities},
    )

    assert plan.restart == set()


def test_config_update_plan_reconciles_room_metadata_without_restarting_bots() -> None:
    """Room display-name edits should reconcile Matrix room state without bot restarts."""
    old_config = _runtime_bound_config(
        Config(
            agents={"general": AgentConfig(display_name="General Agent", rooms=["lobby"])},
            rooms={"lobby": RoomConfig(display_name="Lobby")},
            router=RouterConfig(model="default"),
        ),
    )
    new_config = _runtime_bound_config(
        Config(
            agents={"general": AgentConfig(display_name="General Agent", rooms=["lobby"])},
            rooms={"lobby": RoomConfig(display_name="Project Lobby")},
            router=RouterConfig(model="default"),
        ),
    )

    running_entities = {ROUTER_AGENT_NAME, "general"}
    plan = build_config_update_plan(
        current_config=old_config,
        new_config=new_config,
        bots={entity: AsyncMock() for entity in running_entities},
    )

    assert plan.restart == set()
    assert plan.room_access_changed is True


@pytest.mark.parametrize(
    ("changes", "requires_drain"),
    [
        pytest.param({"defaults": {"enable_streaming": False}}, False, id="defaults"),
        pytest.param({"defaults": {"tool_trace_preview": {"max_args_chars": 80}}}, False, id="tool-trace-preview"),
        pytest.param({"router": {"model": "fast"}}, False, id="router-model"),
        pytest.param({"matrix_space": {"name": "Team Space"}}, False, id="space-name"),
        pytest.param({"agents": {"general": {"display_name": "General", "role": "New"}}}, False, id="agent-live"),
        pytest.param({"agents": {"general": {"display_name": "General Agent"}}}, True, id="agent-restart"),
        pytest.param(
            {"agents": {"general": {"display_name": "General", "access": {"users": ["@alice:localhost"]}}}},
            True,
            id="agent-access",
        ),
        pytest.param({"administrators": ["@admin:localhost"]}, True, id="administrators"),
        pytest.param({"authorization": {"aliases": {"@alice:localhost": ["@tg_1:localhost"]}}}, True, id="aliases"),
        pytest.param({"bot_accounts": ["@bridge:localhost"]}, True, id="bot-accounts"),
        pytest.param({"room_defaults": {"invite_users": ["@alice:localhost"]}}, True, id="room-defaults"),
        pytest.param({"router": {"access": {"users": ["@alice:localhost"]}}}, True, id="router-access"),
        pytest.param({"triggers": {"enabled": False}}, True, id="trigger-policy"),
    ],
)
def test_config_update_plan_drains_responses_only_for_restarts_or_reply_authorization(
    changes: dict[str, object],
    requires_drain: bool,
) -> None:
    """Edits that restart nothing and leave reply authorization alone may publish during replies."""
    base = {
        "agents": {"general": {"display_name": "General"}},
        "server_emoji": {"enabled": True},
        "models": {
            "default": {"provider": "openai", "id": "gpt-6.1-sol"},
            "fast": {"provider": "openai", "id": "gpt-6-luna"},
        },
    }
    running_entities = {ROUTER_AGENT_NAME, "general"}

    plan = build_config_update_plan(
        current_config=_runtime_bound_config(Config.model_validate(base)),
        new_config=_runtime_bound_config(Config.model_validate({**base, **changes})),
        bots={entity: AsyncMock() for entity in running_entities},
    )

    assert plan.requires_response_drain is requires_drain


def test_config_update_plan_restarts_agents_when_tool_output_threshold_changes() -> None:
    """The tool output auto-save threshold is captured when agent and team toolkits are built."""
    old_config = _runtime_bound_config(
        Config(
            agents={"general": AgentConfig(display_name="General Agent")},
            teams={
                "team1": TeamConfig(
                    display_name="Team 1",
                    role="Collaborate",
                    agents=["general"],
                ),
            },
            router=RouterConfig(model="default"),
        ),
    )
    new_config = _runtime_bound_config(
        Config(
            agents={"general": AgentConfig(display_name="General Agent")},
            teams={
                "team1": TeamConfig(
                    display_name="Team 1",
                    role="Collaborate",
                    agents=["general"],
                ),
            },
            router=RouterConfig(model="default"),
            defaults={"tool_output_auto_save_threshold_bytes": 64 * 1024},
        ),
    )

    running_entities = {ROUTER_AGENT_NAME, "general", "team1"}
    plan = build_config_update_plan(
        current_config=old_config,
        new_config=new_config,
        bots={entity: AsyncMock() for entity in running_entities},
    )

    assert plan.restart == {"general", "team1"}


def test_config_update_plan_restarts_old_and_new_call_agents_when_calls_change() -> None:
    """A changed call model or agent selection rebuilds every affected call manager."""
    old_config = _runtime_bound_config(
        Config(
            agents={
                "general": AgentConfig(display_name="General Agent"),
                "writer": AgentConfig(display_name="Writer Agent"),
            },
            calls=_calls_for("general", voice="marin"),
            router=RouterConfig(model="default"),
        ),
    )
    new_config = _runtime_bound_config(
        Config(
            agents={
                "general": AgentConfig(display_name="General Agent"),
                "writer": AgentConfig(display_name="Writer Agent"),
            },
            calls=_calls_for("writer", voice="cedar"),
            router=RouterConfig(model="default"),
        ),
    )
    running_entities = {ROUTER_AGENT_NAME, "general", "writer"}

    plan = build_config_update_plan(
        current_config=old_config,
        new_config=new_config,
        bots=_call_bots(running_entities),
    )

    assert plan.restart == {"general", "writer"}


def _two_call_agents_config(change: Callable[[dict[str, Any]], object] | None = None) -> Config:
    speech_service = {"provider": "openai_compatible", "model": "local-speech", "host": "http://127.0.0.1:9000"}
    realtime_profile = {
        "backend": "realtime",
        "model": "gpt-realtime",
        "credentials_service": "openai",
        "voice": "marin",
    }
    data: dict[str, Any] = {
        "agents": {
            "general": {"display_name": "General Agent"},
            "writer": {"display_name": "Writer Agent"},
            "helper": {"display_name": "Helper Agent", "instructions": ["Be brief."]},
        },
        "models": {
            "default": {"provider": "openai", "id": "default-model"},
            "call": {"provider": "openai", "id": "call-model"},
        },
        "calls": {
            "enabled": True,
            "profiles": {
                "realtime": realtime_profile,
                "realtime-copy": dict(realtime_profile),
                "cascaded": {"backend": "cascaded", "model": "call", "stt": speech_service, "tts": speech_service},
            },
            "agents": {"general": "realtime", "writer": "cascaded"},
        },
        "router": {"model": "default"},
    }
    if change is not None:
        change(data)
    return _runtime_bound_config(Config.model_validate(data))


@pytest.mark.parametrize(
    ("change", "expected_call_restarts"),
    [
        pytest.param(lambda d: d["agents"]["helper"].update(instructions=["Be thorough."]), set(), id="other-agent"),
        pytest.param(lambda d: d["router"].update(model="call"), set(), id="router-model"),
        pytest.param(lambda d: d.update(administrators=["@admin:example.org"]), set(), id="administrators"),
        pytest.param(
            lambda d: d.update(tool_approval={"rules": [{"match": "read_file", "action": "require_approval"}]}),
            set(),
            id="tool-approval",
        ),
        pytest.param(lambda d: d["models"]["default"].update(id="new-default"), set(), id="agent-model-definition"),
        pytest.param(
            lambda d: d["models"]["default"].update(extra_kwargs={"metadata": {"tags": ["provider-specific"]}}),
            set(),
            id="provider-kwargs-tags",
        ),
        pytest.param(lambda d: d["calls"]["profiles"]["realtime"].update(voice="cedar"), set(), id="voice"),
        pytest.param(
            lambda d: d["calls"]["profiles"]["realtime"].update(model="gpt-realtime-new"),
            set(),
            id="realtime-model",
        ),
        pytest.param(lambda d: d["models"]["call"].update(id="new-call-model"), set(), id="profile-model"),
        pytest.param(
            lambda d: d["calls"]["agents"].update(general="cascaded"),
            {"general"},
            id="backend-change-profile-assignment",
        ),
        pytest.param(
            lambda d: d["calls"]["profiles"]["realtime"].update(backend="live"),
            {"general"},
            id="backend-change-on-profile",
        ),
        pytest.param(
            lambda d: d["calls"]["agents"].update(general="realtime-copy"),
            set(),
            id="same-backend-profile-assignment",
        ),
        pytest.param(
            lambda d: d["calls"].update(livekit_service_url="https://livekit.example.org"),
            set(),
            id="livekit-service-url",
        ),
        pytest.param(
            lambda d: d["calls"]["agents"].update(helper="realtime"),
            {"helper"},
            id="add-call-agent",
        ),
        pytest.param(
            lambda d: d["calls"]["agents"].pop("writer"),
            {"writer"},
            id="remove-call-agent",
        ),
        pytest.param(
            lambda d: d["calls"].update(enabled=False),
            {"general", "writer"},
            id="calls-disabled",
        ),
    ],
)
@pytest.mark.parametrize("in_call", [frozenset(), frozenset({"general"})], ids=["idle", "general-in-call"])
def test_config_update_plan_restarts_call_agents_for_their_call_setup_or_a_call_in_progress(
    change: Callable[[dict[str, Any]], object],
    expected_call_restarts: set[str],
    in_call: frozenset[str],
) -> None:
    """Idle call agents restart only for construction-time call setup; an agent in a call restarts for any change."""
    running_entities = {ROUTER_AGENT_NAME, "general", "writer", "helper"}

    plan = build_config_update_plan(
        current_config=_two_call_agents_config(),
        new_config=_two_call_agents_config(change),
        bots=_call_bots(running_entities, in_call=in_call),
    )

    assert plan.restart & {"general", "writer", "helper"} == expected_call_restarts | in_call


def test_a_knowledge_graph_change_leaves_an_agent_in_a_call_running() -> None:
    """Starting the graphs over does not end a call in progress, which keeps the graphs it joined with."""
    running_entities = {ROUTER_AGENT_NAME, "general", "writer", "helper"}

    plan = build_config_update_plan(
        current_config=_two_call_agents_config(),
        new_config=_two_call_agents_config(lambda d: d.update(knowledge_graph={"generation": 1})),
        bots=_call_bots(running_entities, in_call={"general"}),
    )

    assert plan.restart == set()


@pytest.mark.parametrize(
    ("before", "after"),
    [
        pytest.param(None, lambda d: d.update(ai_policy={"default": []}), id="emergency-default-deny"),
        pytest.param(None, lambda d: d["models"]["default"].update(tags=["local"]), id="model-tags"),
        pytest.param(
            lambda d: d["calls"]["profiles"]["realtime"].update(tags=["local"]),
            None,
            id="remove-profile-tags",
        ),
        pytest.param(None, lambda d: d.update(voice={"stt": {"tags": ["local"]}}), id="implicit-stt-tags"),
    ],
)
def test_ai_policy_changes_restart_an_agent_in_a_call(
    before: Callable[[dict[str, Any]], object] | None,
    after: Callable[[dict[str, Any]], object] | None,
) -> None:
    """Changing trust rules or destination tags ends a call that captured the old settings."""
    running_entities = {ROUTER_AGENT_NAME, "general", "writer", "helper"}
    new_config = _two_call_agents_config(after)
    plan = build_config_update_plan(
        current_config=_two_call_agents_config(before),
        new_config=new_config,
        bots=_call_bots(running_entities, in_call={"general"}),
    )

    assert plan.restart == {"general"}
    assert plan.new_config is new_config


def test_config_update_plan_restarts_call_agents_when_administrators_change() -> None:
    """Active call tool contexts rebuild so administrator changes cannot leave stale policy."""
    old_config = _runtime_bound_config(
        Config(
            agents={"general": AgentConfig(display_name="General Agent")},
            calls=_calls_for("general"),
            administrators=["@allowed:example.org"],
            router=RouterConfig(model="default"),
        ),
    )
    new_config = _runtime_bound_config(
        Config(
            agents={"general": AgentConfig(display_name="General Agent")},
            calls=_calls_for("general"),
            administrators=["@replacement:example.org"],
            router=RouterConfig(model="default"),
        ),
    )
    running_entities = {ROUTER_AGENT_NAME, "general"}

    plan = build_config_update_plan(
        current_config=old_config,
        new_config=new_config,
        bots=_call_bots(running_entities, in_call={"general"}),
    )

    assert plan.restart == {"general"}


def test_config_update_plan_restarts_call_agents_for_captured_policy_changes() -> None:
    """Active call tool closures are rebuilt when their approval policy changes."""
    old_config = _runtime_bound_config(
        Config(
            agents={"general": AgentConfig(display_name="General Agent")},
            calls=_calls_for("general"),
            router=RouterConfig(model="default"),
        ),
    )
    new_config = _runtime_bound_config(
        Config(
            agents={"general": AgentConfig(display_name="General Agent")},
            calls=_calls_for("general"),
            tool_approval={"rules": [{"match": "read_file", "action": "require_approval"}]},
            router=RouterConfig(model="default"),
        ),
    )
    running_entities = {ROUTER_AGENT_NAME, "general"}

    plan = build_config_update_plan(
        current_config=old_config,
        new_config=new_config,
        bots=_call_bots(running_entities, in_call={"general"}),
    )

    assert plan.restart == {"general"}


def test_config_update_plan_restarts_call_agent_when_inherited_tools_change() -> None:
    """An active call rebuilds when its effective default-provided tool surface changes."""
    old_config = _runtime_bound_config(
        Config(
            agents={"general": AgentConfig(display_name="General Agent")},
            calls=_calls_for("general"),
            defaults={"tools": ["shell"]},
            router=RouterConfig(model="default"),
        ),
    )
    new_config = _runtime_bound_config(
        Config(
            agents={"general": AgentConfig(display_name="General Agent")},
            calls=_calls_for("general"),
            defaults={"tools": []},
            router=RouterConfig(model="default"),
        ),
    )
    running_entities = {ROUTER_AGENT_NAME, "general"}

    plan = build_config_update_plan(
        current_config=old_config,
        new_config=new_config,
        bots=_call_bots(running_entities, in_call={"general"}),
    )

    assert plan.restart == {"general"}


def test_config_update_plan_restarts_call_agent_when_worker_routing_changes() -> None:
    """An active call rebuilds when inherited worker routing changes for its tools."""
    old_config = _runtime_bound_config(
        Config(
            agents={"general": AgentConfig(display_name="General Agent")},
            calls=_calls_for("general"),
            defaults={"tools": ["shell"], "worker_tools": ["shell"]},
            router=RouterConfig(model="default"),
        ),
    )
    new_config = _runtime_bound_config(
        Config(
            agents={"general": AgentConfig(display_name="General Agent")},
            calls=_calls_for("general"),
            defaults={"tools": ["shell"], "worker_tools": []},
            router=RouterConfig(model="default"),
        ),
    )
    running_entities = {ROUTER_AGENT_NAME, "general"}

    plan = build_config_update_plan(
        current_config=old_config,
        new_config=new_config,
        bots=_call_bots(running_entities, in_call={"general"}),
    )

    assert plan.restart == {"general"}


@pytest.mark.parametrize("backend", ["cascaded", "live"])
@pytest.mark.parametrize("in_call", [frozenset(), frozenset({"general"})], ids=["idle", "in-call"])
def test_config_update_plan_restarts_delegated_call_agent_only_in_call_when_profile_model_changes(
    backend: str,
    in_call: frozenset[str],
) -> None:
    """Editing a call profile's agent_model/model leaves an idle agent running and restarts one in a call."""
    models = {
        "default": ModelConfig(provider="openai", id="default-model"),
        "call": ModelConfig(provider="openai", id="call-model"),
        "local": ModelConfig(provider="openai", id="local-model"),
    }
    old_config = _runtime_bound_config(
        Config(
            agents={"general": AgentConfig(display_name="General Agent")},
            models=models,
            calls=_delegated_calls_for("general", model="call", backend=backend),
            router=RouterConfig(model="default"),
        ),
    )
    new_config = _runtime_bound_config(
        Config(
            agents={"general": AgentConfig(display_name="General Agent")},
            models=models,
            calls=_delegated_calls_for("general", model="local", backend=backend),
            router=RouterConfig(model="default"),
        ),
    )
    running_entities = {"general"}

    plan = build_config_update_plan(
        current_config=old_config,
        new_config=new_config,
        bots=_call_bots(running_entities, in_call=in_call),
    )

    assert plan.restart == in_call
    assert plan.requires_response_drain is bool(in_call)


@pytest.mark.parametrize("backend", ["cascaded", "live"])
@pytest.mark.parametrize("in_call", [frozenset(), frozenset({"general"})], ids=["idle", "in-call"])
def test_config_update_plan_restarts_delegated_call_agent_when_referenced_model_changes(
    backend: str,
    in_call: frozenset[str],
) -> None:
    """Editing a call profile's referenced model leaves an idle agent running and restarts one in a call."""
    old_config = _runtime_bound_config(
        Config(
            agents={"general": AgentConfig(display_name="General Agent")},
            models={
                "default": ModelConfig(provider="openai", id="default-model"),
                "call": ModelConfig(provider="openai", id="old-model"),
            },
            calls=_delegated_calls_for("general", model="call", backend=backend),
            router=RouterConfig(model="default"),
        ),
    )
    new_config = _runtime_bound_config(
        Config(
            agents={"general": AgentConfig(display_name="General Agent")},
            models={
                "default": ModelConfig(provider="openai", id="default-model"),
                "call": ModelConfig(provider="openai", id="new-model"),
            },
            calls=_delegated_calls_for("general", model="call", backend=backend),
            router=RouterConfig(model="default"),
        ),
    )
    running_entities = {"general"}

    plan = build_config_update_plan(
        current_config=old_config,
        new_config=new_config,
        bots=_call_bots(running_entities, in_call=in_call),
    )

    assert plan.restart == in_call
    assert plan.requires_response_drain is bool(in_call)


def test_config_update_plan_restarts_idle_call_agent_when_native_video_toggles() -> None:
    """Native opt-in is part of manager construction, unlike a change to voice or model."""
    config = _runtime_bound_config(
        Config(
            agents={"general": AgentConfig(display_name="General Agent")},
            calls=_delegated_calls_for("general", model=None, backend="live"),
            router=RouterConfig(model="default"),
        ),
    )
    config.calls.profiles["voice"].model = OPENAI_LIVE_NATIVE_VIDEO
    opted_in = config.model_copy(deep=True)
    profile = opted_in.calls.resolve_agent_config("general")
    assert profile.backend == "live"
    profile.native_video = True
    bots = _call_bots({"general"}, in_call=frozenset())
    for before, after in ((config, opted_in), (opted_in, config)):
        assert build_config_update_plan(current_config=before, new_config=after, bots=bots).restart == {"general"}


@pytest.mark.parametrize("backend", ["cascaded", "live"])
def test_config_update_plan_keeps_call_agents_running_when_only_model_prices_change(backend: str) -> None:
    """Budgets read prices at each refresh, so a price edit must not rebuild an idle call manager."""
    old_config = _runtime_bound_config(
        Config(
            agents={"general": AgentConfig(display_name="General Agent")},
            models={
                "default": ModelConfig(provider="openai", id="default-model"),
                "call": ModelConfig(provider="openai", id="call-model", pricing=ModelPricing(input=5, output=30)),
            },
            calls=_delegated_calls_for("general", model="call", backend=backend),
            router=RouterConfig(model="default"),
        ),
    )
    new_config = _runtime_bound_config(
        Config(
            agents={"general": AgentConfig(display_name="General Agent")},
            models={
                "default": ModelConfig(provider="openai", id="default-model"),
                "call": ModelConfig(provider="openai", id="call-model", pricing=ModelPricing(input=4, output=20)),
            },
            calls=_delegated_calls_for("general", model="call", backend=backend),
            router=RouterConfig(model="default"),
        ),
    )
    running_entities = {ROUTER_AGENT_NAME, "general"}

    plan = build_config_update_plan(
        current_config=old_config,
        new_config=new_config,
        bots=_call_bots(running_entities),
    )

    assert plan.restart == set()


def test_config_update_plan_restarts_realtime_call_agent_when_agent_model_changes() -> None:
    """An active realtime call rebuilds when the normal agent's model definition changes."""
    old_config = _runtime_bound_config(
        Config(
            agents={"general": AgentConfig(display_name="General Agent")},
            models={"default": ModelConfig(provider="openai", id="old-model")},
            calls=_calls_for("general"),
            router=RouterConfig(model="default"),
        ),
    )
    new_config = _runtime_bound_config(
        Config(
            agents={"general": AgentConfig(display_name="General Agent")},
            models={"default": ModelConfig(provider="openai", id="new-model")},
            calls=_calls_for("general"),
            router=RouterConfig(model="default"),
        ),
    )
    running_entities = {ROUTER_AGENT_NAME, "general"}

    plan = build_config_update_plan(
        current_config=old_config,
        new_config=new_config,
        bots=_call_bots(running_entities, in_call={"general"}),
    )

    assert plan.restart == {"general"}


@pytest.mark.parametrize("backend", ["cascaded", "live"])
def test_config_update_plan_restarts_implicit_delegated_call_agent_when_room_model_changes(backend: str) -> None:
    """An active call's implicit delegated model selection rebuilds when room routing changes."""
    models = {
        "default": ModelConfig(provider="openai", id="default-model"),
        "focused": ModelConfig(provider="openai", id="focused-model"),
        "fast": ModelConfig(provider="openai", id="fast-model"),
    }
    old_config = _runtime_bound_config(
        Config(
            agents={"general": AgentConfig(display_name="General Agent", rooms=["lobby"])},
            models=models,
            room_models={"lobby": "focused"},
            calls=_delegated_calls_for("general", model=None, backend=backend),
            router=RouterConfig(model="default"),
        ),
    )
    new_config = _runtime_bound_config(
        Config(
            agents={"general": AgentConfig(display_name="General Agent", rooms=["lobby"])},
            models=models,
            room_models={"lobby": "fast"},
            calls=_delegated_calls_for("general", model=None, backend=backend),
            router=RouterConfig(model="default"),
        ),
    )
    running_entities = {ROUTER_AGENT_NAME, "general"}

    plan = build_config_update_plan(
        current_config=old_config,
        new_config=new_config,
        bots=_call_bots(running_entities, in_call={"general"}),
    )

    assert plan.restart == {"general"}


@pytest.mark.parametrize(
    "encryption_config",
    [
        {"room_defaults": {"encrypted": True}},
        {"rooms": {"lobby": {"encrypted": True}}},
    ],
)
def test_config_update_plan_restarts_call_agents_when_room_encryption_policy_changes(
    encryption_config: dict[str, object],
) -> None:
    """Active call sessions must rebuild when their rooms switch to encrypted media."""
    old_config = _runtime_bound_config(
        Config(
            agents={"general": AgentConfig(display_name="General Agent", rooms=["lobby"])},
            calls=_calls_for("general"),
            router=RouterConfig(model="default"),
        ),
    )
    new_config = _runtime_bound_config(
        Config(
            agents={"general": AgentConfig(display_name="General Agent", rooms=["lobby"])},
            calls=_calls_for("general"),
            router=RouterConfig(model="default"),
            **encryption_config,
        ),
    )
    running_entities = {ROUTER_AGENT_NAME, "general"}

    plan = build_config_update_plan(
        current_config=old_config,
        new_config=new_config,
        bots=_call_bots(running_entities, in_call={"general"}),
    )

    assert plan.restart == {"general"}


def test_config_update_plan_restarts_call_agent_when_knowledge_definition_changes() -> None:
    """Active call tooling must not keep a captured stale knowledge definition."""
    common = {
        "agents": {
            "general": AgentConfig(
                display_name="General Agent",
                knowledge_bases=["docs"],
            ),
        },
        "calls": _calls_for("general"),
        "router": RouterConfig(model="default"),
    }
    old_config = _runtime_bound_config(
        Config(
            **common,
            knowledge_bases={"docs": KnowledgeBaseConfig(path="./old-docs")},
        ),
    )
    new_config = _runtime_bound_config(
        Config(
            **common,
            knowledge_bases={"docs": KnowledgeBaseConfig(path="./new-docs")},
        ),
    )
    running_entities = {ROUTER_AGENT_NAME, "general"}

    plan = build_config_update_plan(
        current_config=old_config,
        new_config=new_config,
        bots=_call_bots(running_entities, in_call={"general"}),
    )

    assert plan.restart == {"general"}


def test_config_update_plan_restarts_call_agent_when_its_rooms_change() -> None:
    """Replacing a call agent in a call must terminate sessions in rooms it leaves."""
    old_config = _runtime_bound_config(
        Config(
            agents={"general": AgentConfig(display_name="General Agent", rooms=["lobby"])},
            calls=_calls_for("general"),
            router=RouterConfig(model="default"),
        ),
    )
    new_config = _runtime_bound_config(
        Config(
            agents={"general": AgentConfig(display_name="General Agent", rooms=["project"])},
            calls=_calls_for("general"),
            router=RouterConfig(model="default"),
        ),
    )
    running_entities = {ROUTER_AGENT_NAME, "general"}

    plan = build_config_update_plan(
        current_config=old_config,
        new_config=new_config,
        bots=_call_bots(running_entities, in_call={"general"}),
    )

    assert plan.restart == {"general"}
    assert plan.reconcile_rooms == {ROUTER_AGENT_NAME}


def test_config_update_plan_reconciles_agent_and_router_room_changes_without_restarts() -> None:
    """Room-list edits should update memberships without replacing Matrix clients."""
    old_config = _runtime_bound_config(
        Config(
            agents={
                "general": AgentConfig(display_name="General Agent", rooms=["lobby"]),
                "writer": AgentConfig(display_name="Writer Agent", rooms=["writers"]),
            },
            teams={
                "editors": TeamConfig(
                    display_name="Editors",
                    role="Edit documents",
                    agents=["writer"],
                    rooms=["reviews"],
                ),
            },
            router=RouterConfig(model="default"),
        ),
    )
    new_config = _runtime_bound_config(
        Config(
            agents={
                "general": AgentConfig(display_name="General Agent", rooms=["project"]),
                "writer": AgentConfig(display_name="Writer Agent", rooms=["writers"]),
            },
            teams={
                "editors": TeamConfig(
                    display_name="Editors",
                    role="Edit documents",
                    agents=["writer"],
                    rooms=["published"],
                ),
            },
            router=RouterConfig(model="default"),
        ),
    )
    running_entities = {ROUTER_AGENT_NAME, "general", "writer", "editors"}

    plan = build_config_update_plan(
        current_config=old_config,
        new_config=new_config,
        bots={entity: AsyncMock() for entity in running_entities},
    )

    assert plan.restart == set()
    assert plan.reconcile_rooms == {ROUTER_AGENT_NAME, "general", "editors"}


def test_config_update_plan_stops_call_agents_when_calls_are_disabled() -> None:
    """Disabling calls restarts former call agents so their managers shut down."""
    old_config = _runtime_bound_config(
        Config(
            agents={"general": AgentConfig(display_name="General Agent")},
            calls=_calls_for("general"),
            router=RouterConfig(model="default"),
        ),
    )
    new_config = _runtime_bound_config(
        Config(
            agents={"general": AgentConfig(display_name="General Agent")},
            calls=_calls_for("general", enabled=False),
            router=RouterConfig(model="default"),
        ),
    )
    running_entities = {ROUTER_AGENT_NAME, "general"}

    plan = build_config_update_plan(
        current_config=old_config,
        new_config=new_config,
        bots=_call_bots(running_entities),
    )

    assert plan.restart == {"general"}


def test_config_update_plan_starts_added_entities_without_restarting_them() -> None:
    """An added entity is started, not restarted, so account preparation and hooks see it as added."""
    old_config = _runtime_bound_config(
        Config(
            agents={"general": AgentConfig(display_name="General Agent")},
            router=RouterConfig(model="default"),
        ),
    )
    new_config = _runtime_bound_config(
        Config(
            agents={
                "general": AgentConfig(display_name="General Agent"),
                "writer": AgentConfig(display_name="Writer Agent"),
            },
            router=RouterConfig(model="default"),
        ),
    )

    plan = build_config_update_plan(
        current_config=old_config,
        new_config=new_config,
        bots={ROUTER_AGENT_NAME: AsyncMock(), "general": AsyncMock()},
    )

    assert plan.start == {"writer"}
    assert plan.restart == set()


@pytest.fixture
def mock_agent_users() -> dict[str, AgentMatrixUser]:
    """Create mock agent users."""
    return {
        name: AgentMatrixUser(
            agent_name=name,
            user_id=f"@mindroom_{name}:localhost",
            display_name=display_name,
            password=TEST_PASSWORD,
        )
        for name, display_name in (
            ("agent1", "Agent 1"),
            ("agent2", "Agent 2"),
        )
    }


@pytest.mark.asyncio
async def test_in_flight_response_count_nonzero_during_send_response(
    tmp_path: Path,
    mock_agent_users: dict[str, AgentMatrixUser],
) -> None:
    """in_flight_response_count must be >0 even while the visible send is still awaiting."""
    config = _runtime_bound_config(
        Config(
            agents={"agent1": AgentConfig(display_name="Agent 1")},
            router=RouterConfig(model="default"),
        ),
        tmp_path,
    )
    bot = make_test_agent_bot(
        agent_user=mock_agent_users["agent1"],
        config=config,
        runtime_paths=runtime_paths_for(config),
    )
    bot.client = AsyncMock()

    send_entered = asyncio.Event()
    release_send = asyncio.Event()

    async def slow_send(*_args: object, **_kwargs: object) -> str:
        send_entered.set()
        await release_send.wait()
        return "$msg"

    send_response = AsyncMock(side_effect=slow_send)
    install_send_response_mock(bot, send_response)

    runner = unwrap_extracted_collaborator(bot._response_runner)
    request = _reply_request(bot.agent_name)

    async def run_response() -> SourceFate:
        await bot._delivery_gateway.send_text(
            SendTextRequest(
                target=request.response_envelope.target,
                response_text="the answer",
                provenance=SYSTEM_OUTPUT,
            ),
        )
        return Owned()

    task = asyncio.create_task(
        runner._run_locked_response_lifecycle(
            request,
            response_kind="ai",
            locked_operation=run_response,
        ),
    )

    try:
        await asyncio.wait_for(send_entered.wait(), timeout=1)
        assert bot.in_flight_response_count == 1
    finally:
        release_send.set()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_in_flight_response_count_stays_per_entity_across_bots(
    tmp_path: Path,
    mock_agent_users: dict[str, AgentMatrixUser],
) -> None:
    """One bot's active response must not make a different bot look busy.

    Every bot shares one admission gate, whose count is process-wide. Callers
    like the todo-poke idle check ask whether *this* entity is busy, so the
    per-bot count must stay distinct from the gate total.
    """
    config = _runtime_bound_config(
        Config(
            agents={"agent1": AgentConfig(display_name="Agent 1"), "agent2": AgentConfig(display_name="Agent 2")},
            router=RouterConfig(model="default"),
        ),
        tmp_path,
    )
    runtime = ready_runtime(config, runtime_paths_for(config))
    bots = {}
    for agent_name in ("agent1", "agent2"):
        bot = make_test_agent_bot(mock_agent_users[agent_name], orchestrator=runtime)
        bot.client = AsyncMock()
        bots[agent_name] = bot

    shared_gate = runtime.response_admission_gate

    busy, idle = bots["agent1"], bots["agent2"]
    entered = asyncio.Event()
    release = asyncio.Event()

    async def blocked_response() -> SourceFate:
        entered.set()
        await release.wait()
        return Owned()

    busy_runner = unwrap_extracted_collaborator(busy._response_runner)
    task = asyncio.create_task(
        busy_runner._run_locked_response_lifecycle(
            _reply_request(busy.agent_name),
            response_kind="ai",
            locked_operation=blocked_response,
        ),
    )
    try:
        await asyncio.wait_for(entered.wait(), timeout=1)
        assert busy.in_flight_response_count == 1
        # The shared gate sees the response, so a reload correctly defers...
        assert shared_gate.in_flight_response_count == 1
        # ...but the unrelated bot is still idle.
        assert idle.in_flight_response_count == 0
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)

    assert busy.in_flight_response_count == 0
    assert shared_gate.in_flight_response_count == 0


@pytest.mark.asyncio
async def test_closed_admission_defers_response_until_gate_reopens(
    tmp_path: Path,
    mock_agent_users: dict[str, AgentMatrixUser],
) -> None:
    """A response arriving during config apply should run after the gate reopens."""
    config = _runtime_bound_config(
        Config(
            agents={"agent1": AgentConfig(display_name="Agent 1")},
            router=RouterConfig(model="default"),
        ),
        tmp_path,
    )
    bot = make_test_agent_bot(
        agent_user=mock_agent_users["agent1"],
        config=config,
        runtime_paths=runtime_paths_for(config),
    )
    bot.client = AsyncMock()
    runner = unwrap_extracted_collaborator(bot._response_runner)
    admission_gate = bot.orchestrator.response_admission_gate
    response_started = asyncio.Event()

    async def run_response() -> SourceFate:
        response_started.set()
        return Owned()

    assert admission_gate.close_if_idle()
    task = asyncio.create_task(
        runner._run_locked_response_lifecycle(
            _reply_request(bot.agent_name),
            response_kind="ai",
            locked_operation=run_response,
        ),
    )
    try:
        await asyncio.sleep(0)
        assert not task.done()
        assert not response_started.is_set()
        assert bot.in_flight_response_count == 0

        admission_gate.reopen()

        assert await asyncio.wait_for(task, timeout=1) == Owned()
        assert response_started.is_set()
        assert bot.in_flight_response_count == 0
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_replaced_runtime_refuses_deferred_response_without_matrix_io(
    tmp_path: Path,
    mock_agent_users: dict[str, AgentMatrixUser],
) -> None:
    """A replaced runtime should fail its waiter so checkpoint replay owns recovery."""
    config = _runtime_bound_config(
        Config(
            agents={"agent1": AgentConfig(display_name="Agent 1")},
            router=RouterConfig(model="default"),
        ),
        tmp_path,
    )
    bot = make_test_agent_bot(
        agent_user=mock_agent_users["agent1"],
        config=config,
        runtime_paths=runtime_paths_for(config),
    )
    bot.client = AsyncMock()
    send_response = AsyncMock(return_value="$thinking")
    install_send_response_mock(bot, send_response)
    admission_gate = bot.orchestrator.response_admission_gate
    refusal_logger = MagicMock()
    replace_response_runner_deps(bot, logger=refusal_logger)

    # Stand where a config apply stands: admission closed, plan in progress.
    assert admission_gate.close_if_idle()
    task = bot._response_runner.inbox.track_inbox_response(
        bot._response_runner.generate_response(
            _reply_request(bot.agent_name),
        ),
        name="test_reload_admission_race",
        room_id="!room:example.org",
    )
    try:
        await asyncio.sleep(0)
        assert not task.done()
        assert bot.in_flight_response_count == 0
        send_response.assert_not_awaited()

        # Replacement shutdown wakes pre-admission waiters without cancelling
        # them, so the callback failure poisons the old sync checkpoint.
        await bot.prepare_for_sync_shutdown(shutdown_intent=SYNC_RESTART_SHUTDOWN)

        # A refusal is an admission failure, not a cancellation: handlers that
        # treat CancelledError as teardown must not mistake it for one.
        assert task.done()
        assert not task.cancelled()
        assert isinstance(task.exception(), ResponseAdmissionRefusedError)
        assert str(task.exception()) == "Runtime replacement is restarting this entity"
        assert bot.in_flight_response_count == 0
        send_response.assert_not_awaited()
        assert any(
            call.args and call.args[0] == "response_deferred_during_replacement"
            for call in refusal_logger.info.call_args_list
        )
        assert any(
            call.args and call.args[0] == "response_refused_after_runtime_replacement"
            for call in refusal_logger.warning.call_args_list
        )
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_shutdown_during_active_drain_cancels_reload(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Stop config admission and a queued publication during the API drain, before core stop."""
    monkeypatch.setattr("mindroom.orchestration.config_lifecycle._CONFIG_RELOAD_DEBOUNCE_SECONDS", 0.01)
    monkeypatch.setattr("mindroom.orchestration.config_lifecycle._REPLACEMENT_DRAIN_IDLE_POLL_SECONDS", 0.01)

    current_config = _runtime_bound_config(Config(), tmp_path)
    reloaded_config = _runtime_bound_config(Config(defaults={"enable_streaming": False}), tmp_path)
    orchestrator = _MultiAgentOrchestrator(runtime_paths=orchestrator_runtime_paths(tmp_path), config=current_config)
    orchestrator.running = True

    mock_bot = MagicMock(spec=AgentBot)
    mock_bot.pending_response_owner_count = 0
    mock_bot.pending_response_phase_counts = {}
    mock_bot.deferred_stop_phase = None
    mock_bot.deferred_stop_required = False
    mock_bot.stop = AsyncMock()
    orchestrator.fleet.add("agent1", mock_bot)
    # An admitted response that never finishes, so the drain never goes idle.
    assert orchestrator.config_reload.response_admission_gate.admit()
    load_config_mock = MagicMock(return_value=published_config_load(reloaded_config))
    monkeypatch.setattr(orchestrator.config_reload, "load_config", load_config_mock)
    orchestrator.config_reload.apply_update_plan = AsyncMock(return_value=True)
    orchestrator.config_reload.request_reload()
    task = orchestrator.config_reload._reload_task
    assert task is not None

    # Let the drain loop start polling
    await asyncio.sleep(0.05)
    load_config_mock.assert_called_once()
    orchestrator.config_reload.apply_update_plan.assert_not_awaited()

    try:
        orchestrator.begin_shutdown()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=3)
        orchestrator.config_reload.request_reload()
        assert orchestrator.config_reload._reload_task is None
        assert orchestrator.config_reload._requested_at is None
        load_config_mock.assert_called_once()
        orchestrator.config_reload.apply_update_plan.assert_not_awaited()
    finally:
        await orchestrator.stop()


@pytest.mark.asyncio
async def test_shutdown_during_reload_does_not_restart_paused_startup_maintenance(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Cancelling an applying reload during listener drain must not restart interrupted maintenance."""
    monkeypatch.setattr("mindroom.orchestration.config_lifecycle._CONFIG_RELOAD_DEBOUNCE_SECONDS", 0)
    config = _runtime_bound_config(Config(agents={"agent1": AgentConfig(display_name="Agent 1")}), tmp_path)
    incoming = config.model_copy(update={"defaults": config.defaults.model_copy(update={"enable_streaming": False})})
    orchestrator = _MultiAgentOrchestrator(runtime_paths_for(config), config=config)
    orchestrator.running = True
    bot = AsyncMock(spec=AgentBot, agent_name="agent1", running=True, pending_response_owner_count=0)
    install_bots(orchestrator, {"agent1": bot})
    staging_started = asyncio.Event()

    async def wait_for_first_syncs(_bots: list[AgentBot], _deadline: float | None) -> None:
        await asyncio.Event().wait()

    async def stage_plugins(_plan: ConfigUpdatePlan) -> None:
        staging_started.set()
        await asyncio.Event().wait()

    reload_lifecycle = orchestrator.config_reload
    monkeypatch.setattr(reload_lifecycle, "load_config", lambda: published_config_load(incoming))
    monkeypatch.setattr(orchestrator, "_stage_plugins", stage_plugins)
    maintenance = orchestrator._startup_maintenance
    maintenance.wait_for_first_syncs = wait_for_first_syncs
    maintenance.start([bot], config)
    original = maintenance.task
    try:
        reload_lifecycle.request_reload()
        reload_task = reload_lifecycle._reload_task
        assert reload_task is not None
        await asyncio.wait_for(staging_started.wait(), timeout=5)
        assert original is not None
        assert original.cancelled()
        assert maintenance.task is None

        orchestrator.begin_shutdown()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(reload_task, timeout=5)
        assert orchestrator.running
        assert maintenance.task is None
    finally:
        await orchestrator.stop()


def _owner_reload_config(rooms: list[str], *, display_name: str = "General") -> Config:
    """Return a config with no root Space whose `general` agent lists ``rooms`` and whose `other` agent lists none.

    `general` answers the members of the room it is asked in, so its room list is no reply grant.
    """
    access = {"current_room_members": True, "members_of_rooms": []}
    return _runtime_bound_config(
        Config.model_validate(
            {
                "agents": {
                    "general": {"display_name": display_name, "rooms": rooms, "access": access},
                    "other": {"display_name": "Other"},
                },
                "models": {"default": {"provider": "openai", "id": "test-model"}},
                "matrix_space": {"enabled": False},
            },
        ),
    )


async def _reload_with_bots(
    current_config: Config,
    new_config: Config,
    entities: Iterable[str],
    *,
    on_bot_stop: Callable[[_MultiAgentOrchestrator], None] | None = None,
) -> tuple[_MultiAgentOrchestrator, dict[str, AsyncMock], MagicMock]:
    """Reload a running runtime from one config to another; return it, its first bots, and the whole-index fence."""
    orchestrator = _MultiAgentOrchestrator(runtime_paths_for(current_config), config=current_config)
    orchestrator.running = True
    bots = {
        name: AsyncMock(
            spec=AgentBot,
            agent_name=name,
            running=True,
            pending_response_owner_count=0,
            pending_response_phase_counts={},
            deferred_stop_phase=None,
            deferred_stop_required=False,
        )
        for name in entities
    }
    if on_bot_stop is not None:
        for bot in bots.values():
            bot.stop.side_effect = lambda **_: on_bot_stop(orchestrator)
    install_bots(orchestrator, bots)
    with (
        patch.object(orchestrator.config_reload, "load_config", return_value=published_config_load(new_config)),
        patch.object(orchestrator, "_sync_runtime_support_services", new=AsyncMock()),
        patch.object(orchestrator.fleet, "create", new=AsyncMock()),
        patch.object(orchestrator.agent_reply_membership_sync, "invalidate") as fence_every_room,
    ):
        await orchestrator.config_reload._update_config()
    return orchestrator, bots, fence_every_room


def test_adding_first_room_starts_owner() -> None:
    """A reload that configures the first room starts the owner, and nothing else."""
    plan = build_config_update_plan(
        current_config=_owner_reload_config([]),
        new_config=_owner_reload_config(["lobby"]),
        bots={"general": MagicMock(), "other": MagicMock()},
    )

    assert plan.start == {ROUTER_AGENT_NAME}
    assert (plan.remove, plan.stop) == (frozenset(), frozenset())


@pytest.mark.asyncio
async def test_removing_last_room_stops_owner_without_fencing_other_rooms() -> None:
    """A reload that removes the last room stops the owner, which keeps its rooms, and fences no other room."""
    orchestrator, bots, fence_every_room = await _reload_with_bots(
        _owner_reload_config(["lobby"]),
        _owner_reload_config([]),
        (ROUTER_AGENT_NAME, "general", "other"),
    )

    owner = bots[ROUTER_AGENT_NAME]
    owner.stop.assert_awaited_once()
    owner.leave_rooms.assert_not_awaited()
    assert set(orchestrator.agent_bots) == {"general", "other"}
    bots["other"].stop.assert_not_awaited()
    fence_every_room.assert_not_called()


@pytest.mark.asyncio
async def test_replacing_an_agent_unreadies_only_rooms_it_observes() -> None:
    """A reload that replaces one agent stops only its bot, whose stop unreadies its own rooms; no room is fenced whole."""
    orchestrator, bots, fence_every_room = await _reload_with_bots(
        _owner_reload_config(["lobby"]),
        _owner_reload_config(["lobby"], display_name="Generalist"),
        (ROUTER_AGENT_NAME, "general", "other"),
    )

    bots["general"].stop.assert_awaited_once()
    assert set(orchestrator.agent_bots) == {ROUTER_AGENT_NAME, "other"}
    bots[ROUTER_AGENT_NAME].stop.assert_not_awaited()
    fence_every_room.assert_not_called()


@pytest.mark.asyncio
async def test_startup_embedder_health_uses_policy_reloaded_during_first_sync(tmp_path: Path) -> None:
    """Startup schedules its health probe with the config a reload published while it waited for Matrix."""
    config = _runtime_bound_config(Config(server_emoji={"enabled": True}), tmp_path)
    incoming = config.model_copy(update={"ai_policy": AIPolicyConfig(default="any", purposes={"embedding": []})})
    runtime = _MultiAgentOrchestrator(runtime_paths_for(config), config=config)
    install_bots(runtime, {"general": AsyncMock(spec=AgentBot, agent_name="general", running=False)})

    async def publish_config(_previous: Config, plan: ConfigUpdatePlan) -> bool:
        runtime._publish_config(plan, staged=None)
        return False

    async def reload_during_sync(*_args: object, **_kwargs: object) -> bool:
        assert await runtime.config_reload._update_config() is False
        assert runtime.config is incoming
        return True

    async def stop_after_probe(*_args: object, **_kwargs: object) -> None:
        task = asyncio.current_task()
        assert task is not None
        assert task.get_name() == "embedder_startup_health_check"
        assert runtime._runtime_shutdown_event is not None
        runtime._runtime_shutdown_event.set()

    probe = AsyncMock(side_effect=stop_after_probe)

    def check_health(cfg: Config, runtime_paths: RuntimePaths, *, reason: str) -> Awaitable[None]:
        assert runtime.config_reload._response_admission_apply_lock.locked()
        return probe(cfg, runtime_paths, reason=reason)

    with (
        patch("mindroom.orchestrator.wait_for_matrix_homeserver", new=AsyncMock()),
        patch.object(runtime, "_end_unconfigured_entity_replies", new=AsyncMock()),
        patch.object(runtime, "_start_runtime_support", new=AsyncMock()),
        patch.object(runtime.fleet, "start_sync"),
        patch.object(runtime._startup_maintenance, "start"),
        patch.object(runtime.config_reload, "load_config", return_value=published_config_load(incoming)),
        patch.object(runtime.config_reload, "apply_update_plan", new=publish_config),
        patch.object(runtime, "_wait_for_first_syncs", side_effect=reload_during_sync) as wait_for_sync,
        patch("mindroom.orchestrator.check_embedder_health", new=check_health),
    ):
        await asyncio.wait_for(runtime._start_runtime(), timeout=5)

    wait_for_sync.assert_awaited_once()
    probe.assert_awaited_once_with(incoming, runtime.runtime_paths, reason="startup")
    assert probe.await_args.args[0] is incoming


@pytest.mark.asyncio
@pytest.mark.parametrize("blocked_purpose", ["memory", "embedding", "all"])
async def test_reload_passes_incoming_vector_denial_to_replaced_and_removed_bots(blocked_purpose: str) -> None:
    """Both removal and restart stop their bots before publication, but see the incoming policy."""
    old = _owner_reload_config(["lobby"])
    new = _owner_reload_config(["lobby"], display_name="Generalist")
    new.agents.pop("other")
    new.ai_policy = (
        AIPolicyConfig(default=[])
        if blocked_purpose == "all"
        else AIPolicyConfig.model_validate({"default": "any", "purposes": {blocked_purpose: []}})
    )

    def assert_incoming_policy(runtime: _MultiAgentOrchestrator) -> None:
        assert runtime.config is old
        effective = runtime.effective_policy_config()
        assert effective is new
        assert not is_vector_extraction_allowed(old, effective)

    runtime, bots, _ = await _reload_with_bots(
        old,
        new,
        (ROUTER_AGENT_NAME, "general", "other"),
        on_bot_stop=assert_incoming_policy,
    )

    bots["other"].stop.assert_awaited_once_with(shutdown_intent=ENTITY_REMOVED_SHUTDOWN)
    bots["general"].stop.assert_awaited_once_with(shutdown_intent=CONFIG_RELOAD_SHUTDOWN)
    assert runtime.config is new
    assert runtime.effective_policy_config() is runtime.config


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["queued", "lookup", "retry", "relaxation"])
async def test_completed_vector_memory_obeys_both_policies_during_reload_drain(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stage: str,
) -> None:
    """Drain the real handoff before publication, including lookup and retry already in flight."""
    old = _runtime_bound_config(Config(), tmp_path)
    old.agents = {name: AgentConfig(display_name=name) for name in ("general", "other")}
    old.memory = MemoryConfig.model_validate(
        {
            "backend": "vector",
            "embedder": {"tags": ["trusted"]},
            "llm": {"provider": "openai", "tags": ["extraction"], "config": {"api_key": "test-key"}},
        },
    )
    incoming = old.model_copy(deep=True)
    if stage == "relaxation":
        old.ai_policy = AIPolicyConfig(default="any", purposes={"memory": []})
    elif stage == "lookup":
        incoming.agents["other"].allow_ai_tags = ["extraction"]
    else:
        incoming.ai_policy = AIPolicyConfig(default="any", purposes={"memory": []})

    paths = runtime_paths_for(old)
    runtime = ready_runtime(old, paths)
    user = AgentMatrixUser(
        agent_name="general",
        display_name="General",
        user_id="@general:localhost",
        password=TEST_PASSWORD,
    )
    bot = make_test_agent_bot(user, orchestrator=runtime)
    identity = build_requester_execution_identity(agent_name="general", runtime_paths=paths, requester_id="@a:test")
    queue = bot._response_runner.locked.memory_persistence(
        agent_name=["general", "other"] if stage == "lookup" else "general",
        config=old,
        plugins=config_plugins(old, paths),
        turn_id="turn",
        memory_exposures=None,
        session_id="complete",
        execution_identity=identity,
        prompt="The launch is Friday.",
        thread_history=(),
        user_id=identity.requester_id,
        hook_source=None,
        origin=message_origin(),
    )
    assert queue is not None
    waiting, resume = asyncio.Event(), asyncio.Event()

    async def pause(_delay: float = 0) -> None:
        waiting.set()
        await resume.wait()

    class Embedder(TestMemoryEmbedder):
        async def aembed(self, texts: Sequence[str], *, purpose: EmbeddingPurpose) -> list[list[float]]:
            vectors = await super().aembed(texts, purpose=purpose)
            if stage == "lookup":
                await pause()
            return vectors

    embedder = Embedder()
    wire = Wire(lambda _: httpx.Response(429 if stage == "retry" else 400))
    wire_openai_extraction(monkeypatch, wire)
    monkeypatch.setattr("mindroom.memory.config.create_configured_embedder", lambda *_args, **_kwargs: embedder)
    monkeypatch.setattr(wrapped, "asyncio", SimpleNamespace(sleep=pause))

    async def drain_then_fail(*_args: object, **_kwargs: object) -> None:
        assert runtime.config is old
        assert runtime.effective_policy_config() is incoming
        if stage == "relaxation":
            queue()
        resume.set()
        assert await wait_for_background_tasks(timeout=3, owner=bot._runtime_view)
        msg = "reload failed during drain"
        raise RuntimeError(msg)

    monkeypatch.setattr(runtime.fleet, "stop", drain_then_fail)
    async with wire.client, asyncio.timeout(5):
        if stage != "relaxation":
            queue()
        if stage in {"lookup", "retry"}:
            await waiting.wait()
        with pytest.raises(RuntimeError, match="reload failed during drain"):
            await runtime._apply_config_update_plan(
                old,
                ConfigUpdatePlan(new_config=incoming, stop=frozenset({"general"})),
            )

    assert runtime.effective_policy_config() is runtime.config is old
    assert len(embedder.calls) == int(stage in {"lookup", "retry"})
    assert len(wire.requests) == int(stage == "retry")


@pytest.mark.asyncio
async def test_knowledge_reindex_waits_for_publication_before_using_looser_policy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reindex using the dashboard's incoming config cannot start until the runtime publishes it."""
    docs = tmp_path / "docs"
    docs.mkdir()
    published = Config(
        ai_policy=AIPolicyConfig(default=[]),
        knowledge_bases={"docs": KnowledgeBaseConfig(path=str(docs))},
    )
    incoming = published.model_copy(update={"ai_policy": None})
    paths = test_runtime_paths(tmp_path)
    runtime = _MultiAgentOrchestrator(paths, config=published)
    scheduler = runtime._knowledge_refresh_scheduler
    result = KnowledgeRefreshResult(indexed_count=1, index_published=True, availability=KnowledgeAvailability.READY)
    refresh = AsyncMock(return_value=result)
    monkeypatch.setattr("mindroom.knowledge.refresh_runner.refresh_knowledge_binding_in_subprocess", refresh)

    try:
        with (
            runtime._use_incoming_reload_config(incoming),
            pytest.raises(AIPolicyError, match="AI destinations or policy changed; retry after reload"),
        ):
            await scheduler.refresh_now("docs", config=incoming, runtime_paths=paths, force_reindex=True)
        refresh.assert_not_awaited()
        assert runtime.config is published

        runtime._publish_config(ConfigUpdatePlan(new_config=incoming), staged=None)
        assert await scheduler.refresh_now("docs", config=incoming, runtime_paths=paths, force_reindex=True) is result
        refresh.assert_awaited_once()
        assert refresh.await_args.kwargs["config"] is incoming
    finally:
        await scheduler.shutdown()


@pytest.mark.asyncio
async def test_skill_reviews_are_fenced_before_replaced_and_removed_bots_stop() -> None:
    """The runner's drain must complete, and the fence must stay raised throughout bot teardown."""
    old = _owner_reload_config(["lobby"])
    new = _owner_reload_config(["lobby"], display_name="Generalist")
    del new.agents["other"]

    def assert_fenced(runtime: _MultiAgentOrchestrator) -> None:
        assert runtime.config is old
        assert runtime.skill_reviews._fenced_agents == {"general", "other"}

    runtime, bots, _ = await _reload_with_bots(
        old,
        new,
        (ROUTER_AGENT_NAME, "general", "other"),
        on_bot_stop=assert_fenced,
    )
    bots["general"].stop.assert_awaited_once_with(shutdown_intent=CONFIG_RELOAD_SHUTDOWN)
    bots["other"].stop.assert_awaited_once_with(shutdown_intent=ENTITY_REMOVED_SHUTDOWN)
    assert not runtime.skill_reviews._fenced_agents


@pytest.mark.asyncio
async def test_skill_review_invalidation_runs_immediately_after_config_publish(tmp_path: Path) -> None:
    """The runtime drains stale skill reviewers on the new config before applying other published services."""
    previous = _runtime_bound_config(_owner_reload_config([]), tmp_path)
    previous.agents["general"].skill_learning.enabled = True
    incoming = previous.model_copy(deep=True)
    incoming.agents["general"].skill_learning.enabled = False
    runtime = _MultiAgentOrchestrator(runtime_paths_for(previous), config=previous)
    apply_plugins = AsyncMock()

    async def reload(old: Config, new: Config) -> None:
        assert old is previous
        assert new is incoming
        assert runtime.config is new
        apply_plugins.assert_not_awaited()

    with (
        patch.object(runtime.skill_reviews, "on_config_reload", side_effect=reload) as reviews,
        patch.object(runtime._plugin_lifespans, "apply_published", new=apply_plugins),
        patch.object(runtime, "_sync_runtime_support_services", new=AsyncMock()),
    ):
        await runtime._apply_config_update_plan(previous, ConfigUpdatePlan(new_config=incoming))
    reviews.assert_awaited_once_with(previous, incoming)
    apply_plugins.assert_awaited_once()


@pytest.mark.asyncio
async def test_config_risk_warning_failure_does_not_abort_reload() -> None:
    """The new config finishes applying even if an advisory check fails after the old bot stops."""
    new_config = _owner_reload_config(["lobby"], display_name="Generalist")
    with (
        patch("mindroom.orchestrator.warn_about_config_risks", side_effect=OSError("state unavailable")),
        capture_logs() as logs,
    ):
        orchestrator, bots, _ = await _reload_with_bots(
            _owner_reload_config(["lobby"]),
            new_config,
            (ROUTER_AGENT_NAME, "general", "other"),
        )

    bots["general"].stop.assert_awaited_once()
    assert orchestrator.config is new_config
    assert any(log["event"] == "config_risk_warning_failed" and log["exc_info"] is True for log in logs)
    assert any(log["event"] == "configuration_update_complete" for log in logs)


@pytest.mark.asyncio
async def test_approval_argument_bool_to_int_edit_publishes_reload_and_restarts_active_call(tmp_path: Path) -> None:
    """Changing ``True`` to ``1`` reloads and restarts active calls, while reordering keys does neither."""
    old_config = _runtime_bound_config(
        _owner_reload_config(["lobby"]).model_copy(
            update={
                "calls": _delegated_calls_for("general", model=None, backend="cascaded"),
                "tool_approval": ToolApprovalConfig(
                    rules=[
                        ApprovalRuleConfig(
                            match="run_shell_command",
                            arguments={"dry_run": True},
                            action="require_approval",
                        ),
                    ],
                ),
            },
        ),
        tmp_path,
    )
    new_config = _runtime_bound_config(
        old_config.model_copy(
            update={
                "tool_approval": ToolApprovalConfig(
                    rules=[
                        ApprovalRuleConfig(
                            match="run_shell_command",
                            arguments={"dry_run": 1},
                            action="require_approval",
                        ),
                    ],
                ),
            },
        ),
        tmp_path,
    )

    plan = build_config_update_plan(
        current_config=old_config,
        new_config=new_config,
        bots=_call_bots(("general", "other"), in_call={"general"}),
    )
    assert "general" in plan.restart
    assert "other" not in plan.restart

    live_old = _runtime_bound_config(old_config.model_copy(update={"calls": CallsConfig()}), tmp_path)
    live_new = _runtime_bound_config(new_config.model_copy(update={"calls": CallsConfig()}), tmp_path)
    orchestrator, _, _ = await _reload_with_bots(live_old, live_new, (ROUTER_AGENT_NAME, "general", "other"))
    published_args = orchestrator.config.tool_approval.rules[0].arguments
    assert published_args is not None
    assert type(published_args["dry_run"]) is int
    assert published_args["dry_run"] == 1

    # Reordering argument keys is semantically identical: neither restarts active calls nor publishes a reload.
    ordered_a = _runtime_bound_config(
        old_config.model_copy(
            update={
                "tool_approval": ToolApprovalConfig(
                    rules=[
                        ApprovalRuleConfig(
                            match="run_shell_command",
                            arguments={"a": 1, "b": 2},
                            action="require_approval",
                        ),
                    ],
                ),
            },
        ),
        tmp_path,
    )
    ordered_b = _runtime_bound_config(
        old_config.model_copy(
            update={
                "tool_approval": ToolApprovalConfig(
                    rules=[
                        ApprovalRuleConfig(
                            match="run_shell_command",
                            arguments={"b": 2, "a": 1},
                            action="require_approval",
                        ),
                    ],
                ),
            },
        ),
        tmp_path,
    )
    reorder_plan = build_config_update_plan(
        current_config=ordered_a,
        new_config=ordered_b,
        bots=_call_bots(("general", "other"), in_call={"general"}),
    )
    assert reorder_plan.restart == frozenset()

    live_a = _runtime_bound_config(ordered_a.model_copy(update={"calls": CallsConfig()}), tmp_path)
    live_b = _runtime_bound_config(ordered_b.model_copy(update={"calls": CallsConfig()}), tmp_path)
    reordered_orch = _MultiAgentOrchestrator(runtime_paths_for(live_a), config=live_a)
    reordered_orch.running = True
    with patch.object(reordered_orch.config_reload, "load_config", return_value=published_config_load(live_b)):
        assert await reordered_orch.config_reload._update_config() is False
