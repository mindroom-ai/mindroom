"""Discovery and validation of memory providers without activating storage."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock, call, patch

import nio
import pytest
from typer.testing import CliRunner

from mindroom import logging_config
from mindroom.agents import ensure_default_agent_workspaces
from mindroom.automations.registry import AutomationDefinition
from mindroom.automations.runner import _Chain, _check
from mindroom.cli.main import app
from mindroom.config.automations import PluginAutomation
from mindroom.config.main import Config, ConfigRuntimeValidationError
from mindroom.config.resolution import agent_automations
from mindroom.config.runtime import validate_config_with_runtime
from mindroom.config.worker_projection import worker_config_data
from mindroom.embeddings import embedder_health
from mindroom.headless import HeadlessConfigError, run_turn
from mindroom.headless import validate_config as validate_headless_config
from mindroom.hooks.state import chain_hook_room_state_events_queriers
from mindroom.knowledge.file_memory_knowledge import resolve_agent_file_memory_knowledge
from mindroom.memory import functions as memory
from mindroom.memory.auto_flush import _FlushPlan
from mindroom.memory.contracts import MemoryBackendUnavailableError, MemoryExposure, MemoryPolicyError
from mindroom.memory.entrypoint_snapshots import ConversationRef
from mindroom.memory.runtime import bind_memory, retire_memory
from mindroom.memory.shared import MemoryEntrypointContext
from mindroom.plugin_check import check_plugin
from mindroom.reply_turn.locked_turn import LockedTurns
from mindroom.runtime_resolution import resolve_agent_runtime
from mindroom.startup_errors import PermanentStartupError
from mindroom.tool_system import plugins as plugins_module
from mindroom.tool_system.agent_tools import resolve_agent_tools
from mindroom.tool_system.context_scope import detached_requester_context
from mindroom.tool_system.placement import tool_placement
from mindroom.tool_system.plugin_imports import PluginValidationError
from mindroom.tool_system.plugins import (
    ConfigPlugins,
    config_plugins,
    load_headless_plugins,
    preload_plugins,
    prepare_plugins,
    publish_plugins,
    refresh_plugins,
)
from mindroom.tool_system.runtime_context import DetachedRequesterContext, detached_tool_scope, tool_runtime_context
from mindroom.workspaces import MIND_TEMPLATE_CONTEXT_FILES
from tests.authorization_helpers import isolated_membership_index
from tests.memory_plugin_support import (
    LIFECYCLE_SOURCE,
    memory_events,
    memory_provider,
    memory_turn,
    note_state,
    write_memory_plugin,
)
from tests.runtime_fixture_helpers import test_runtime_paths
from tests.support.config_reload import initialize_from_config_file
from tests.support.turn_inputs import message_origin
from tests.test_headless_mcp_minimal import _config
from tests.test_plugin_lifecycle import _apply_config_change
from tests.test_plugins import _bump_mtime

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from mindroom.tool_system.runtime_context import ToolRuntimeContext


@pytest.mark.parametrize("case", ["missing", "disabled", "no_module", "renamed", "future"])
def test_memory_selector_requires_candidate_declaration(tmp_path: Path, case: str) -> None:
    """Even an overridden global selection needs an enabled and compatible declaration."""
    if case != "missing":
        write_memory_plugin(
            tmp_path / "notes",
            name="other" if case == "renamed" else "notes",
            memory_module=None if case == "no_module" else "memory.py",
            mindroom_plugin_api="1.9999" if case == "future" else "1.67",
        )
    data = {
        "models": {"default": {"provider": "ollama", "id": "local"}},
        "agents": {"writer": {"display_name": "Writer", "memory_backend": "file"}},
        "memory": {"backend": "plugin:notes"},
        "plugins": [{"path": "./notes", "enabled": case != "disabled", "settings": {"key": "private-value"}}],
    }
    with pytest.raises(ConfigRuntimeValidationError, match=r"memory.backend.*plugin:notes") as exc:
        validate_config_with_runtime(data, test_runtime_paths(tmp_path), tolerate_plugin_load_errors=True)
    assert "private-value" not in str(exc.value)


@pytest.mark.parametrize(
    ("agent", "field"),
    [
        ({"agent": {"display_name": "Pet", "memory_backend": "plugin:missing"}}, "agent.memory_backend"),
        (
            {"agent": {"display_name": "Pet"}, "users": {"@a:localhost": {"memory_backend": "plugin:missing"}}},
            "users[@a:localhost].memory_backend",
        ),
    ],
)
def test_unused_memory_override_is_validated(tmp_path: Path, agent: dict[str, object], field: str) -> None:
    """An unused template or per-user choice must not wait until onboarding."""
    with pytest.raises(ConfigRuntimeValidationError, match="plugin:missing") as exc:
        validate_config_with_runtime({"personal_agents": {"pet": agent}}, test_runtime_paths(tmp_path))
    assert f"personal_agents.pet.{field}" in str(exc.value)


def test_config_validate_checks_factory_but_does_not_open_storage(tmp_path: Path) -> None:
    """Only the staged pass imports storage; both CLI checks inspect rather than invoke the factory."""
    root = write_memory_plugin(tmp_path / "notes")
    cfg = tmp_path / "config.yaml"
    cfg.write_text("plugins: [./notes]\nmemory: {backend: 'plugin:notes'}\n")
    args = ["config", "validate", "--path", str(cfg)]
    runner = CliRunner()
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert (root / "imported").exists()
    assert check_plugin(root).name == "notes"
    assert not (root / "opened").exists()
    (root / "memory.py").write_text("async def create_memory_backend(settings): pass\n")
    bad = runner.invoke(app, args)
    assert bad.exit_code == 1
    assert "Issues found:" in bad.output
    assert "plugin:notes" in bad.output
    with pytest.raises(PluginValidationError, match="create_memory_backend"):
        check_plugin(root)


@pytest.mark.parametrize(
    "source",
    [
        "",
        "def create_memory_backend(a, b): pass",
        "async def create_memory_backend(a, *, b): pass",
        "raise ImportError",
    ],
)
def test_memory_factory_failure_skips_whole_plugin(tmp_path: Path, source: str) -> None:
    """Only an unselected optional provider may be skipped."""
    root = write_memory_plugin(tmp_path / "notes", source)
    paths = test_runtime_paths(tmp_path)
    config = Config.model_validate({"plugins": [str(root)]})
    generation = prepare_plugins(config, paths)
    assert not generation.plugins
    assert len(generation.skipped) == 1
    config.plugins[0].required = True
    with pytest.raises(PluginValidationError, match="Required plugin"):
        prepare_plugins(config, paths)
    config.plugins[0].required = False
    config.memory.backend = "plugin:notes"
    for load in (prepare_plugins, load_headless_plugins):
        with pytest.raises(PluginValidationError, match=r"memory.backend.*plugin:notes"):
            load(config, paths)
    config.plugins.clear()
    with pytest.raises(PluginValidationError, match="plugin:notes"):
        load_headless_plugins(config, paths)


@pytest.mark.asyncio
async def test_headless_reports_broken_memory_provider(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A successful manifest check does not hide an actual load failure from the caller."""
    monkeypatch.setattr(logging_config, "_library_logging", False)
    root = write_memory_plugin(tmp_path / "notes", "")
    data = {**_config(memory_backend="plugin:notes"), "plugins": [str(root)]}
    with pytest.raises(HeadlessConfigError, match=r"agents.coder.memory_backend.*plugin:notes"):
        await run_turn(data, agent="coder", prompt="go", storage=tmp_path)


def test_worker_catalog_does_not_load_memory(tmp_path: Path) -> None:
    """The worker receives selectors, not provider settings, factories or the memory tool."""
    root = write_memory_plugin(tmp_path / "notes")
    data = {
        "models": {"default": {"provider": "ollama", "id": "local"}},
        "memory": {"backend": "plugin:notes"},
        "agents": {"writer": {"display_name": "Writer", "memory_backend": "plugin:notes", "worker_tools": ["memory"]}},
        "plugins": [{"path": "./notes", "enabled": True, "settings": {"key": "private-value"}}],
    }
    paths = test_runtime_paths(tmp_path)
    config = validate_config_with_runtime(data, paths)
    assert preload_plugins(config, paths)
    tools = refresh_plugins(config, paths).tools
    assert not (root / "imported").exists()
    agent_tools = resolve_agent_tools(config, "writer", tools)
    placement = tool_placement(paths, tools)
    assert placement.runs_in_worker("memory", agent_tools.facts.worker_tools)
    assert not agent_tools.runs_in_worker("memory", placement)
    projected = worker_config_data(data)
    assert projected["plugins"] == [{"path": "./notes", "enabled": True}]
    projected["plugins"] = []
    runner = replace(paths, process_env={"MINDROOM_SANDBOX_RUNNER_MODE": "true"})
    worker = validate_config_with_runtime(projected, runner)
    assert worker.memory.backend == worker.agents["writer"].memory_backend == "plugin:notes"
    headless = load_headless_plugins(config, paths)
    entry, factory = headless.memory_factories()["notes"]
    assert entry is config.plugins[0]
    assert callable(factory)
    assert (root / "imported").exists()
    assert not (root / "opened").exists()
    assert not refresh_plugins(config, paths).memory_factories()


@pytest.mark.asyncio
async def test_plugin_memory_keeps_the_tool_without_enabling_file_or_embedder_features(tmp_path: Path) -> None:
    """A plugin is neither file memory nor a consumer of MindRoom's shared embedder."""
    root = write_memory_plugin(tmp_path / "notes")
    paths = test_runtime_paths(tmp_path)
    config = validate_headless_config(
        {
            "administrators": ["@owner:localhost"],
            "plugins": [str(root)],
            "models": {"default": {"provider": "ollama", "id": "local"}},
            "defaults": {"automations": [{"name": "dreaming"}, {"name": "prompt_curation"}]},
            "agents": {
                "mind": {
                    "display_name": "Mind",
                    "tools": ["memory"],
                    "context_files": MIND_TEMPLATE_CONTEXT_FILES,
                },
            },
            "memory": {"backend": "plugin:notes", "search": {"mode": "semantic"}, "auto_flush": {"enabled": True}},
        },
        agent="mind",
        storage=paths.storage_root,
    )
    assert "memory" in resolve_agent_tools(config, "mind", load_headless_plugins(config, paths).tools).tool_names
    ensure_default_agent_workspaces(config, paths)
    workspace = resolve_agent_runtime("mind", config, paths, None, create=True).workspace
    assert not (workspace.root / "MEMORY.md").exists()
    assert not any((workspace.root / name).exists() for name in MIND_TEMPLATE_CONTEXT_FILES)
    assert workspace.file_memory_path is None
    assert resolve_agent_file_memory_knowledge("mind", config, paths, None) is None
    flush = _FlushPlan.build(config)
    assert not flush.enabled
    assert not flush.agents

    assert agent_automations(config, "mind") == ()
    entry = PluginAutomation(name="digest", cron="0 12 * * *")
    chain = _Chain("mind:digest", ("mind", None), None, entry, "!room:test")
    check = MagicMock()
    assert _check(config, paths, chain, AutomationDefinition(entry.name, check, requires_file_memory=True)) is None
    check.assert_not_called()

    assert not embedder_health.semantic_embedder_configured(config)
    with patch.object(embedder_health, "probe_embedder", side_effect=AssertionError("unexpected core probe")) as probe:
        await embedder_health.check_embedder_health(config, paths, reason="startup")
    probe.assert_not_called()


def test_headless_memory_source_is_independent_of_tools(tmp_path: Path) -> None:
    """Detect a shared entry point's removal, reintroduction and edits without borrowing unrelated roots."""
    root = write_memory_plugin(tmp_path / "notes", tools_module="memory.py")
    paths = test_runtime_paths(tmp_path)
    config = Config.model_validate({"plugins": [str(root)]})
    first = load_headless_plugins(config, paths).memory_factories()["notes"][1]
    assert load_headless_plugins(config, paths).memory_factories()["notes"][1] is first
    manifest = root / "mindroom.plugin.json"
    manifest.write_text(json.dumps({"name": "notes", "tools_module": "memory.py"}))
    _bump_mtime(manifest)
    assert not load_headless_plugins(config, paths).memory_factories()
    manifest.write_text(json.dumps({"name": "notes", "memory_module": "memory.py"}))
    _bump_mtime(manifest)
    second = load_headless_plugins(config, paths).memory_factories()["notes"][1]
    _bump_mtime(root / "memory.py")
    assert load_headless_plugins(config, paths).memory_factories()["notes"][1] is not second
    assert not load_headless_plugins(Config(), paths).memory_factories()


def _two_providers(tmp_path: Path, **settings: bool) -> Config:
    for name in ("a", "b"):
        write_memory_plugin(tmp_path / name, LIFECYCLE_SOURCE)
    return Config.model_validate(
        {
            "plugins": [{"path": "./a"}, {"path": "./b", "required": True, "settings": settings}],
            "memory": {"backend": "plugin:b"},
            "agents": {"writer": {"display_name": "Writer", "memory_backend": "plugin:a"}},
        },
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failure", "error"),
    [("fail", MemoryBackendUnavailableError), ("missing_return", PluginValidationError)],
)
async def test_failed_binding_unwinds_ready_siblings(tmp_path: Path, failure: str, error: type[Exception]) -> None:
    """Only the candidate releases its references, whether its first instance was fresh or retained."""
    paths = test_runtime_paths(tmp_path)
    config = _two_providers(tmp_path, **{failure: True})
    raw = ConfigPlugins.of(prepare_plugins(config, paths), config, paths)
    with pytest.raises(error, match="plugin:b") as exc:
        await bind_memory(config, raw)
    assert "private-value" not in str(exc.value)
    assert memory_events(tmp_path)[-3:] == ["open:a", "open:b", "close:a"]
    config.memory.backend = "plugin:a"
    first = await bind_memory(config, raw)
    owner = first.generation.memory
    assert owner is not None
    config.memory.backend = "plugin:b"
    with pytest.raises(error, match="plugin:b"):
        await bind_memory(config, first, retain=owner)
    assert owner.backend("a", first)
    assert memory_events(tmp_path)[-2:] == ["open:a", "open:b"]
    await retire_memory(first.generation)


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["update", "delete"])
async def test_required_provider_cannot_inherit_a_mutation_stub(tmp_path: Path, method: str) -> None:
    """An omitted mutation must fail activation, not silently succeed without changing the record."""
    paths = test_runtime_paths(tmp_path)
    config = _two_providers(tmp_path)
    (tmp_path / "b" / "memory.py").write_text(LIFECYCLE_SOURCE.replace(f"{method} = ", ""))
    raw = ConfigPlugins.of(prepare_plugins(config, paths), config, paths)
    # The abstract class fails construction inside the factory, before it can return a provider.
    with pytest.raises(MemoryBackendUnavailableError, match="plugin:b"):
        await bind_memory(config, raw)
    assert memory_events(tmp_path)[-3:] == ["open:a", "open:b", "close:a"]


@pytest.mark.asyncio
async def test_invalid_provider_is_closed_before_ready_siblings(tmp_path: Path) -> None:
    """A closable but incomplete provider is never published or leaked."""
    paths = test_runtime_paths(tmp_path)
    config = _two_providers(tmp_path, invalid=True)
    with pytest.raises(PluginValidationError, match="plugin:b"):
        await bind_memory(config, ConfigPlugins.of(prepare_plugins(config, paths), config, paths))
    assert memory_events(tmp_path)[-4:] == ["open:a", "open:b", "close:b", "close:a"]


@pytest.mark.asyncio
async def test_retirement_drains_the_instance_across_selector_copies(tmp_path: Path) -> None:
    """A borrow outlives two generations without pinning unrelated providers."""
    paths = test_runtime_paths(tmp_path)
    config = _two_providers(tmp_path)
    config.memory.backend = "plugin:a"
    raw = ConfigPlugins.of(prepare_plugins(config, paths), config, paths)
    first = await bind_memory(config, raw)
    original = first.generation.memory
    assert original is not None
    backend = original.backend("a", first)
    changed = config.model_copy(deep=True)
    changed.plugins[0].settings["key"] = "other"
    for view in (
        raw,
        first.for_config(changed, paths),
        first.for_config(config, test_runtime_paths(tmp_path / "other")),
    ):
        with pytest.raises(MemoryBackendUnavailableError):
            original.backend("a", view)
    async with original.borrow("a"):
        config.memory.backend = "plugin:b"
        middle = await bind_memory(config, first, retain=original)
        await retire_memory(first.generation)
        with pytest.raises(MemoryBackendUnavailableError):
            original.backend("a", first)
        with pytest.raises(MemoryBackendUnavailableError):
            async with original.borrow("a"):
                pytest.fail("retired owner accepted a borrow")
        both = middle.generation.memory
        assert both is not None
        assert both.backend("a", middle) is backend
        config.agents["writer"].memory_backend = None
        last = await bind_memory(config, middle, retain=both)
        await retire_memory(middle.generation)
        config.memory.backend = "none"
        empty = await bind_memory(config, last, retain=last.generation.memory)
        assert empty.generation.memory is None
        assert await bind_memory(config, empty) is empty
        await retire_memory(last.generation)
        assert memory_events(tmp_path)[2:] == ["open:a", "open:b", "close:b"]
    assert memory_events(tmp_path)[2:] == ["open:a", "open:b", "close:b", "close:a"]


@pytest.mark.asyncio
@pytest.mark.parametrize("cancellation", ["cancel_child", "cancel_self"])
async def test_retirement_survives_provider_cancellation(tmp_path: Path, cancellation: str) -> None:
    """Cancellation from inside a closer is a close failure, not cancellation of the host."""
    paths = test_runtime_paths(tmp_path)
    config = _two_providers(tmp_path, **{cancellation: True})
    bound = await bind_memory(config, ConfigPlugins.of(prepare_plugins(config, paths), config, paths))
    with patch("mindroom.memory.runtime.logger.warning") as warning:
        await retire_memory(bound.generation)
    warning.assert_called_once_with("Memory provider close failed", plugin="b", error_type="CancelledError")
    assert memory_events(tmp_path)[-2:] == ["close:b", "close:a"]


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["fail_close", "cancel_self"])
async def test_retire_drains_failed_close_on_cancellation(tmp_path: Path, failure: str) -> None:
    """Cancellation waits for even a failing closer and the rest of the stack."""
    paths = test_runtime_paths(tmp_path)
    config = _two_providers(tmp_path, block_close=True, **{failure: True})
    generation = prepare_plugins(config, paths)
    bound = await bind_memory(config, ConfigPlugins.of(generation, config, paths))
    module = next(m for m in generation.modules.values() if vars(m).get("root") == tmp_path / "b")
    task = asyncio.create_task(retire_memory(bound.generation))
    await module.closing.wait()
    assert bound.generation.memory is not None
    assert bound.generation.memory.retired
    task.cancel()
    await asyncio.sleep(0)
    assert not task.done()
    module.release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    await retire_memory(bound.generation)
    assert memory_events(tmp_path)[2:] == ["open:a", "open:b", "close:b", "close:a"]


@pytest.mark.asyncio
async def test_selector_only_reload_publishes_one_copy_without_code_churn(tmp_path: Path) -> None:
    """Selections use installed code until an actual source reload, even with a pending watcher edit."""
    paths = test_runtime_paths(tmp_path)
    for name in ("a", "b"):
        write_memory_plugin(tmp_path / name, LIFECYCLE_SOURCE)
    paths.config_path.write_text(
        "plugins: [./a, ./b]\nmemory: {backend: 'plugin:a'}\n"
        "models: {default: {provider: ollama, id: local}}\n"
        "personal_agents: {pet: {agent: {display_name: Pet, memory_backend: 'plugin:a'}}}\n",
    )
    orchestrator = await initialize_from_config_file(paths)
    try:
        initial = orchestrator.config
        old = config_plugins(initial, paths).generation
        assert old is plugins_module._PUBLISHED is orchestrator._plugin_generation
        assert old.memory is not None
        revision = orchestrator.plugin_watch.revision
        module = next(m for m in old.modules.values() if vars(m).get("root") == tmp_path / "a")
        module.held = asyncio.create_task(asyncio.Event().wait())
        (tmp_path / "a" / "memory.py").write_text(LIFECYCLE_SOURCE + "\nversion = 2\n")
        both = initial.model_copy(deep=True)
        both.memory.backend = "plugin:b"
        await _apply_config_change(orchestrator, initial, both)
        generation = config_plugins(both, paths).generation
        assert generation is plugins_module._PUBLISHED is orchestrator._plugin_generation
        assert generation is not old
        assert generation.plugins is old.plugins
        assert generation.modules is old.modules
        assert generation._hooks is old._hooks
        assert generation._hooks_lock is old._hooks_lock
        assert old.memory.retired
        assert orchestrator.plugin_watch.revision == revision
        assert not module.held.done()
        assert memory_events(tmp_path) == ["import:a", "import:b", "open:a", "open:b"]
        same = both.model_copy(deep=True)
        same.memory.backend = "plugin:a"
        same.personal_agents["pet"].agent.memory_backend = "plugin:b"
        await _apply_config_change(orchestrator, both, same)
        assert config_plugins(same, paths).generation is generation
        one = same.model_copy(deep=True)
        one.memory.backend = "none"
        await _apply_config_change(orchestrator, same, one)
        assert memory_events(tmp_path)[-1] == "close:a"
        none = one.model_copy(deep=True)
        none.personal_agents["pet"].agent.memory_backend = None
        await _apply_config_change(orchestrator, one, none)
        empty = config_plugins(none, paths).generation
        assert empty is plugins_module._PUBLISHED is orchestrator._plugin_generation
        assert empty.memory is None
        assert memory_events(tmp_path)[-1] == "close:b"
    finally:
        await orchestrator.stop()


@pytest.mark.asyncio
async def test_code_reload_and_shutdown_replace_the_exact_serving_owner(tmp_path: Path) -> None:
    """Only a fresh load cancels replaced code's tasks, and shutdown releases the serving copy."""
    paths = test_runtime_paths(tmp_path)
    write_memory_plugin(tmp_path / "a", LIFECYCLE_SOURCE)
    paths.config_path.write_text("plugins: [./a]\nmemory: {backend: 'plugin:a'}\n")
    orchestrator = await initialize_from_config_file(paths)
    try:
        initial = orchestrator.config
        old = config_plugins(initial, paths).generation
        module = next(m for m in old.modules.values() if vars(m).get("root") == tmp_path / "a")
        module.held = asyncio.create_task(asyncio.Event().wait())
        (tmp_path / "a" / "memory.py").write_text(LIFECYCLE_SOURCE + "\nversion = 2\n")
        orchestrator.running = True
        result = await orchestrator.reload_plugins_now(source="test")
        assert result.cancelled_task_count == 1
        assert module.held.cancelled()
        fresh = config_plugins(initial, paths).generation
        assert fresh is plugins_module._PUBLISHED is orchestrator._plugin_generation
        assert fresh.plugins is not old.plugins
        assert memory_events(tmp_path)[-3:] == ["import:a", "open:a", "close:a"]
    finally:
        await orchestrator.stop()
    assert fresh.memory is not None
    assert fresh.memory.stopping
    assert fresh.memory.retired
    assert plugins_module._PUBLISHED is not fresh
    assert memory_events(tmp_path)[-2:] == ["close:a", "close:a"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failure", "error"),
    [("fail", MemoryBackendUnavailableError), ("missing_return", PluginValidationError)],
)
async def test_failed_reload_keeps_published_owner(tmp_path: Path, failure: str, error: type[Exception]) -> None:
    """A failed addition leaves the old view and every bot in place."""
    paths = test_runtime_paths(tmp_path)
    for name in ("a", "b"):
        write_memory_plugin(tmp_path / name, LIFECYCLE_SOURCE)
    paths.config_path.write_text(
        f"plugins:\n  - ./a\n  - path: ./b\n    settings:\n      {failure}: true\nmemory:\n  backend: plugin:a\n",
    )
    orchestrator = await initialize_from_config_file(paths)
    try:
        initial = orchestrator.config
        old = config_plugins(initial, paths).generation
        new = initial.model_copy(deep=True)
        new.memory.backend = "plugin:b"
        with patch.object(orchestrator.fleet, "stop") as stop, pytest.raises(error, match="plugin:b"):
            await _apply_config_change(orchestrator, initial, new)
        stop.assert_not_called()
        assert config_plugins(initial, paths).generation is old is orchestrator._plugin_generation
        assert "close:a" not in memory_events(tmp_path)
    finally:
        await orchestrator.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("factory_body", "error"),
    [
        ("return None", PermanentStartupError),
        ("raise PluginValidationError('private-value')", PermanentStartupError),
        ("raise OSError('private-value')", MemoryBackendUnavailableError),
        ("raise MemoryBackendUnavailableError()", MemoryBackendUnavailableError),
    ],
)
async def test_startup_retries_only_operational_memory_failures(
    tmp_path: Path,
    factory_body: str,
    error: type[Exception],
) -> None:
    """Only invalid contracts or explicit validation failures stop boot retries."""
    paths = test_runtime_paths(tmp_path)
    write_memory_plugin(
        tmp_path / "notes",
        "from mindroom.plugin_api import MemoryBackendUnavailableError\n"
        "from mindroom.tool_system.plugin_imports import PluginValidationError\n"
        f"async def create_memory_backend(settings, runtime_paths):\n    {factory_body}\n",
    )
    paths.config_path.write_text("plugins: [./notes]\nmemory: {backend: 'plugin:notes'}\n")
    with pytest.raises(error, match=r"^Could not activate memory backend plugin:notes$") as exc:
        await initialize_from_config_file(paths)
    if error is PermanentStartupError:
        assert isinstance(exc.value.__cause__, PluginValidationError)


@pytest.mark.asyncio
async def test_cancelled_startup_before_publication_retires_candidate(tmp_path: Path) -> None:
    """Cancelling a later startup step unwinds open providers and leaves publication alone."""
    paths = test_runtime_paths(tmp_path)
    write_memory_plugin(tmp_path / "a", LIFECYCLE_SOURCE)
    paths.config_path.write_text("plugins: [./a]\nmemory: {backend: 'plugin:a'}\n")
    previous = plugins_module._PUBLISHED
    with (
        patch("mindroom.orchestrator.prepare_managed_accounts", side_effect=asyncio.CancelledError),
        pytest.raises(asyncio.CancelledError),
    ):
        await initialize_from_config_file(paths)
    assert plugins_module._PUBLISHED is previous
    assert memory_events(tmp_path) == ["import:a", "open:a", "close:a"]


@pytest.mark.asyncio
async def test_provider_receives_identity_and_method_name_on_every_dispatch(tmp_path: Path) -> None:
    """Policy helpers can use the same context fields across tools, prompts, and completed turns."""
    async with memory_turn(tmp_path, supports_entrypoint_context=True, stores_conversations=True) as turn:
        args = ("general", turn.config, turn.runtime_paths)
        await memory.add_agent_memory("note", *args)
        await memory.search_agent_memories("note", *args)
        [note] = await memory.list_all_agent_memories(*args)
        await memory.get_agent_memory(note["id"], *args)
        await memory.update_agent_memory(note["id"], "edited", *args)
        await memory.delete_agent_memory(note["id"], *args)
        await memory.build_memory_prompt_parts("note", *args)
        ref = ConversationRef((None, None), tmp_path / "snapshot.json")
        await memory.conversation_entrypoint_preamble(*args, None, conversation=ref)
        await memory.store_conversation_memory("hello", "general", "session", turn.config, turn.runtime_paths)
        contexts = [ctx for _, ctx, *_ in memory_provider(turn.plugins).calls]
        assert [ctx.operation for ctx in contexts] == [
            "add",
            "search",
            "list_all",
            "get",
            "update",
            "delete",
            "search",
            "load_entrypoint_context",
            "load_entrypoint_context",
            "store_conversation",
        ]
        assert all(ctx.identity == turn.execution_identity and ctx.caller == "general" for ctx in contexts)


@pytest.mark.asyncio
async def test_plugin_recall_reads_live_state_and_never_warms_a_dynamic_prefix(tmp_path: Path) -> None:
    """A repeated conversation cannot retain a note or a degradation notice in its static prefix."""
    async with memory_turn(tmp_path) as turn:
        backend = memory_provider(turn.plugins)
        backend.read_state = True
        backend.degraded = "partial results"
        ref = ConversationRef((None, None), tmp_path / "snapshot.json")
        args = ("general", turn.config, turn.runtime_paths)
        with patch.object(
            turn.client,
            "room_get_state",
            side_effect=[note_state("first-note"), note_state("second")],
        ) as read:
            first = await memory.build_memory_prompt_parts("q", *args, conversation=ref)
            second = await memory.build_memory_prompt_parts("q", *args, conversation=ref)
            assert await memory.conversation_entrypoint_preamble(*args, None, conversation=ref) == ""
        assert first.session_preamble == second.session_preamble == ""
        assert "first-note" in first.transient_turn_context
        assert "partial results" in first.transient_turn_context
        assert "first-note" not in second.transient_turn_context
        assert "second" in second.transient_turn_context
        assert not ref.snapshot.exists()
        assert read.await_args_list == [call(turn.room_id), call(turn.room_id)]
        assert [op for op, *_ in backend.calls] == ["recall", "recall"]
        assert backend.calls[0][1].identity == turn.execution_identity
        assert backend.calls[0][1].backend == "plugin:notes"
        assert backend.calls[0][1] is not backend.calls[1][1]


@pytest.mark.asyncio
async def test_plugin_prompt_operations_share_a_reply_ledger_not_a_call_context(tmp_path: Path) -> None:
    """Recall and entrypoint loading use one pinned provider but receive fresh operation contexts."""
    async with memory_turn(tmp_path, supports_entrypoint_context=True) as turn:
        backend = memory_provider(turn.plugins)
        exposures: list[MemoryExposure] = []
        with tool_runtime_context(replace(turn, turn_id="reply", _memory_exposures=exposures)):
            await memory.build_memory_prompt_parts("q", "general", turn.config, turn.runtime_paths)

        (first, recall_ctx, *_), (second, entrypoint_ctx) = backend.calls
        assert (first, second) == ("recall", "entrypoint")
        assert recall_ctx is not entrypoint_ctx
        assert recall_ctx._exposures is entrypoint_ctx._exposures is exposures
        assert recall_ctx.turn_id == entrypoint_ctx.turn_id == "reply"
        assert recall_ctx.exposures == entrypoint_ctx.exposures == tuple(exposures)
        assert recall_ctx.room_state_snapshot_querier is turn.hooks.room_state_snapshot_querier
        assert exposures == [MemoryExposure("plugin:notes", "recall"), MemoryExposure("plugin:notes", "entrypoint")]


@pytest.mark.asyncio
async def test_plugin_reader_preserves_empty_fallback_missing_and_transport_failure(tmp_path: Path) -> None:
    """Only Matrix error responses consult the steward. Transport failures are not healthy misses."""
    async with memory_turn(tmp_path) as turn:
        backend = memory_provider(turn.plugins)
        backend.read_state = True
        fallback = AsyncMock(return_value=None)
        reader = chain_hook_room_state_events_queriers(turn.client, fallback)
        hooks = replace(turn.hooks, room_state_events_querier=reader)
        responses = [
            nio.RoomGetStateResponse([], turn.room_id),
            nio.RoomGetStateError("forbidden"),
            OSError("private"),
            asyncio.CancelledError(),
        ]
        args = ("q", "general", turn.config, turn.runtime_paths)
        with (
            tool_runtime_context(replace(turn, hooks=hooks)),
            patch.object(turn.client, "room_get_state", side_effect=responses),
        ):
            await memory.search_agent_memories(*args)
            await memory.search_agent_memories(*args)
            assert backend.states == [{}, None]
            with pytest.raises(MemoryBackendUnavailableError) as error:
                await memory.search_agent_memories(*args)
            assert error.value.__suppress_context__
            assert "private" not in str(error.value)
            with pytest.raises(asyncio.CancelledError):
                await memory.search_agent_memories(*args)
            fallback.assert_awaited_once_with(turn.room_id, "notes")


@pytest.mark.asyncio
async def test_plugin_handoff_never_inherits_ambient_turn_facts(tmp_path: Path) -> None:
    """An explicit source is authoritative even when it has no identity or reader."""
    async with memory_turn(tmp_path, stores_conversations=True) as turn:
        backend = memory_provider(turn.plugins)
        source = memory.MemorySource(turn.plugins, None)
        config, paths = turn.config, turn.runtime_paths
        await memory.add_agent_memory("note", "general", config, paths, source=source)
        ctx = backend.calls[-1][1]
        assert ctx.identity is ctx.requester_id is ctx.session_id is ctx.room_state_events_querier is None
        await memory.store_conversation_memory(
            "hello",
            ["helper", "general"],
            "original",
            config,
            paths,
            user_id="@original:test",
            team_name="team",
            execution_identity=turn.execution_identity,
            source=source,
        )
        op, ctx, messages = backend.calls[-1]
        assert op == "store"
        assert ctx.operation == "store_conversation"
        assert ctx.identity == turn.execution_identity
        assert messages == [{"role": "user", "content": "hello"}]
        assert ctx.caller == ("general", "helper")
        assert ctx.team_name == "team"
        assert (ctx.session_id, ctx.requester_id, ctx.thread_id) == ("original", "@original:test", "$resolved")
        assert ctx.room_state_events_querier is ctx.room_state_snapshot_querier is None
        assert ctx.turn_id is ctx.exposures is None
        detached = DetachedRequesterContext(
            "@detached:test",
            config,
            paths,
            isolated_membership_index(),
            lambda: config,
            None,
            plugins=turn.plugins,
            hooks=turn.hooks,
        )
        with detached_requester_context(detached), detached_tool_scope(None):
            await memory.get_agent_memory("m", "general", config.model_copy(), paths)
        ctx = backend.calls[-1][1]
        assert ctx.turn_id is ctx.exposures is ctx._exposures is None
        assert ctx.room_state_snapshot_querier is turn.hooks.room_state_snapshot_querier
        assert ctx.requester_id == "@detached:test"
        assert ctx.room_id is ctx.session_id is None
        assert ctx.room_state_events_querier is turn.hooks.room_state_events_querier


@pytest.mark.asyncio
async def test_plugin_static_snapshot_tracks_selector_and_compaction(tmp_path: Path) -> None:
    """Providers using one file cannot accidentally reuse each other's cached preambles."""
    async with memory_turn(tmp_path, supports_entrypoint_context=True) as turn:
        path = tmp_path / "shared.md"
        path.write_text("old")
        backend = memory_provider(turn.plugins)
        backend.entrypoint = MemoryEntrypointContext(path, path.read_text())
        ref = ConversationRef((None, None), tmp_path / "snapshots" / "copy.json")
        args = (turn.config, turn.runtime_paths)
        assert (await memory.add_agent_memory("safe note", "general", *args)).status == "created"
        first = await memory.build_memory_prompt_parts("safe note", "general", *args, conversation=ref)
        assert "old" in first.session_preamble
        assert "safe note" in first.transient_turn_context
        assert "safe note" not in first.session_preamble
        path.write_text("old\nnew")
        backend.entrypoint = MemoryEntrypointContext(path, path.read_text())
        assert (
            await memory.conversation_entrypoint_preamble("general", *args, None, conversation=ref)
            == first.session_preamble
        )
        other = memory_provider(turn.plugins, "other")
        other.entrypoint = backend.entrypoint
        assert "new" in await memory.conversation_entrypoint_preamble("other", *args, None, conversation=ref)
        other.entrypoint = MemoryEntrypointContext(path, "old\nnew\nlatest")
        compacted = replace(ref, compaction=("summary", None))
        assert "latest" in await memory.conversation_entrypoint_preamble("other", *args, None, conversation=compacted)
        other.entrypoint = MemoryEntrypointContext(text="unsafe")
        with pytest.raises(MemoryBackendUnavailableError):
            await memory.build_memory_prompt_parts("q", "other", *args, conversation=ref)


@pytest.mark.asyncio
@pytest.mark.parametrize("changed_settings", [False, True])
async def test_retired_primary_rebinds_the_same_selector_only_between_operations(
    tmp_path: Path,
    *,
    changed_settings: bool,
) -> None:
    """A full reload can replace any module, never the implementation halfway through a recall."""
    async with memory_turn(tmp_path, supports_entrypoint_context=True) as turn:
        config, paths = turn.config, turn.runtime_paths
        old = memory_provider(turn.plugins)
        old.read_state = True
        publish_plugins(turn.plugins.generation)
        replacement = config.model_copy(deep=True)
        if changed_settings:
            replacement.plugins[0].settings["capabilities"] = {"stores_conversations": True}
        else:
            module = tmp_path / "other" / "memory.py"
            module.write_text(module.read_text() + "\nversion = 2\n")
        fresh = await bind_memory(
            replacement,
            ConfigPlugins.of(prepare_plugins(replacement, paths), replacement, paths),
        )
        new = memory_provider(fresh)
        try:

            async def reload_during_search(room_id: str) -> nio.RoomGetStateResponse:
                assert room_id == turn.room_id
                publish_plugins(fresh.generation)
                await retire_memory(turn.plugins.generation)
                assert not old.closed
                return note_state("before")

            with patch.object(turn.client, "room_get_state", side_effect=reload_during_search):
                await memory.build_memory_prompt_parts("q", "general", config, paths)
            assert [op for op, *_ in old.calls] == ["recall", "entrypoint"]
            assert old.closed
            assert memory.memory_capabilities("general", config, paths) == new.capabilities
            await memory.get_agent_memory("m", "general", config, paths)
            source = memory.MemorySource(turn.plugins, turn.hooks.room_state_events_querier)
            with tool_runtime_context(None):
                await memory.store_conversation_memory("q", "general", "s", config, paths, source=source)
            assert [op for op, *_ in new.calls] == (["get", "store"] if changed_settings else ["get"])
            assert new.calls[0][1].config is config
            assert new.calls[0][1].room_state_events_querier is turn.hooks.room_state_events_querier
        finally:
            await retire_memory(fresh.generation)


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["removed", "stopping", "wrong_paths", "nonprimary", "detached", "unbound", "active"])
async def test_no_rebind_on_removal_shutdown_other_paths_or_detached_views(tmp_path: Path, case: str) -> None:
    """An open replacement is not by itself authority to use it."""
    async with memory_turn(tmp_path) as turn:
        config, paths = turn.config, turn.runtime_paths
        replacement = config.model_copy(deep=True)
        if case == "removed":
            replacement.memory.backend = "plugin:other"
        generation = prepare_plugins(replacement, paths)
        fresh = await bind_memory(
            replacement,
            ConfigPlugins.of(replace(generation, primary_owned=case != "nonprimary"), replacement, paths),
        )
        assert fresh.generation.memory is not None
        fresh.generation.memory.stopping = case == "stopping"
        publish_plugins(fresh.generation)
        try:
            pinned = turn.plugins
            if case == "active":
                await memory.get_agent_memory("m", "general", config, paths)
                assert len(memory_provider(pinned).calls) == 1
            else:
                await retire_memory(pinned.generation)
                if case == "wrong_paths":
                    paths = test_runtime_paths(tmp_path / "other-runtime")
                if case == "detached":
                    pinned = replace(pinned, generation=replace(pinned.generation, primary_owned=False))
                if case == "unbound":
                    pinned = replace(pinned, generation=generation)
                with tool_runtime_context(replace(turn, plugins=pinned)):
                    with pytest.raises(MemoryBackendUnavailableError):
                        await memory.get_agent_memory("m", "general", config, paths)
                    with pytest.raises(MemoryBackendUnavailableError):
                        memory.memory_capabilities("general", config, paths)
            assert not memory_provider(fresh, "other" if case == "removed" else "notes").calls
        finally:
            await retire_memory(fresh.generation)


def _plugin_handoff(locked: LockedTurns, turn: ToolRuntimeContext, *, team: bool) -> Callable[[], None] | None:
    return locked.memory_persistence(
        agent_name=["helper", "general"] if team else "general",
        team_name="research" if team else None,
        config=turn.config,
        plugins=turn.plugins,
        room_state_events_querier=turn.hooks.room_state_events_querier,
        room_state_snapshot_querier=turn.hooks.room_state_snapshot_querier,
        turn_id="reply",
        memory_exposures=turn._memory_exposures,
        session_id="original-session",
        execution_identity=turn.execution_identity,
        prompt="private prompt",
        thread_history=(),
        user_id="@original:test",
        hook_source=None,
        origin=message_origin(),
    )


@pytest.mark.asyncio
async def test_deferred_save_freezes_at_completion_not_preparation_or_execution(tmp_path: Path) -> None:
    """A background save can read the completed ledger but cannot contribute to it."""
    async with memory_turn(tmp_path, stores_conversations=True) as turn:
        locked = LockedTurns(MagicMock(runtime_paths=turn.runtime_paths))
        locked.deps.runtime.config = turn.config
        ledger: list[MemoryExposure] = []
        queue = _plugin_handoff(locked, replace(turn, _memory_exposures=ledger), team=False)
        assert queue is not None
        expected = (MemoryExposure("plugin:notes", "get"),) * 2
        ledger.extend(expected)
        with patch("mindroom.reply_turn.locked_turn.create_background_task") as schedule:
            queue()
        pending = schedule.call_args.args[0]
        ledger.append(MemoryExposure("plugin:notes", "late"))
        await pending
        [(action, ctx, _)] = memory_provider(turn.plugins).calls
        assert action == "store"
        assert ctx.turn_id == "reply"
        assert ctx._exposures is None
        assert ctx.exposures == expected
        ctx.expose("ignored")
        assert ctx.exposures == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("team", [False, True])
@pytest.mark.parametrize("removed", [False, True])
async def test_completed_plugin_turn_keeps_origin_across_reload(tmp_path: Path, *, team: bool, removed: bool) -> None:
    """Both scheduling and the owned task resolve only the original selector across a full reload."""
    async with memory_turn(tmp_path, stores_conversations=True) as turn:
        paths = turn.runtime_paths
        publish_plugins(turn.plugins.generation)
        locked = LockedTurns(MagicMock(runtime_paths=paths))
        locked.deps.runtime.config = turn.config
        queue = _plugin_handoff(locked, turn, team=team)
        assert queue is not None
        with patch("mindroom.reply_turn.locked_turn.create_background_task") as schedule:
            queue()
        pending = schedule.call_args.args[0]
        live = turn.config.model_copy(deep=True)
        live.memory.backend = "plugin:other"
        if not removed:
            live.agents["other"].memory_backend = "plugin:notes"
        live.plugins[0].settings["version"] = 2
        fresh = await bind_memory(live, ConfigPlugins.of(prepare_plugins(live, paths), live, paths))
        try:
            locked.deps.runtime.config = live
            publish_plugins(fresh.generation)
            await retire_memory(turn.plugins.generation)
            with (
                tool_runtime_context(None),
                patch.object(turn.client, "room_get_state", return_value=note_state("after delivery")),
            ):
                await pending
                assert not memory_provider(fresh, "other").calls
                warning = locked.deps.logger.warning
                if removed:
                    failure = call("memory_persistence_failed", selector="plugin:notes", operation="store_conversation")
                    assert warning.call_args_list == [failure]
                    assert _plugin_handoff(locked, turn, team=team) is None
                    assert warning.call_args_list == [failure, failure]
                    return
                assert _plugin_handoff(locked, turn, team=team) is not None
                warning.assert_not_called()
                [(action, ctx, _)] = memory_provider(fresh).calls
                assert action == "store"
                assert ctx.config is turn.config
                assert ctx.identity == turn.execution_identity
                assert ctx.team_name == ("research" if team else None)
                assert ctx.caller == (("general", "helper") if team else "general")
                assert (ctx.session_id, ctx.requester_id) == ("original-session", "@original:test")
                state = await ctx.query_room_state_events(ctx.room_id, "notes")
                assert state[""].content["note"] == "after delivery"
                assert await ctx.query_room_state_snapshot(ctx.room_id, ["notes"]) == {"notes": state}
        finally:
            await retire_memory(fresh.generation)


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["disabled", "refused", "cancelled"])
async def test_plugin_conversation_save_gates_and_failures(tmp_path: Path, case: str) -> None:
    """A refusal is recorded once without a retry; cancellation is not a refusal."""
    async with memory_turn(tmp_path, stores_conversations=case != "disabled") as turn:
        locked = LockedTurns(MagicMock(runtime_paths=turn.runtime_paths))
        locked.deps.runtime.config = turn.config
        queue = _plugin_handoff(locked, turn, team=True)
        if case == "disabled":
            assert queue is None
            return
        assert queue is not None
        with patch("mindroom.reply_turn.locked_turn.create_background_task") as schedule:
            queue()
        pending = schedule.call_args.args[0]
        provider = memory_provider(turn.plugins)
        if case == "cancelled":
            provider.failure = asyncio.CancelledError()
            with pytest.raises(asyncio.CancelledError):
                await pending
            locked.deps.logger.warning.assert_not_called()
        else:
            provider.failure = MemoryPolicyError()
            await pending
            locked.deps.logger.warning.assert_called_once_with(
                "memory_persistence_failed",
                selector="plugin:notes",
                operation="store_conversation",
            )
        assert len(provider.calls) == 1


@pytest.mark.asyncio
async def test_interleaved_reply_exposures_exclude_detached_and_deferred_work(tmp_path: Path) -> None:
    """Overlapping calls in one conversation must never share a session-level ledger."""
    async with memory_turn(tmp_path) as turn:
        assert turn._memory_exposures is None
        args = ("general", turn.config, turn.runtime_paths)
        barrier = asyncio.Barrier(2)

        async def reply(requester: str) -> list[MemoryExposure]:
            exposures: list[MemoryExposure] = []
            with tool_runtime_context(replace(turn, requester_id=requester, _memory_exposures=exposures)):
                await memory.search_agent_memories("q", *args)
                await barrier.wait()
                if requester == "@first:test":
                    await memory.get_agent_memory("m", *args)
                await memory.add_agent_memory("deferred", *args, source=memory.MemorySource(turn.plugins, None))
                deferred = memory_provider(turn.plugins).calls[-1][1]
                assert deferred._exposures is deferred.exposures is deferred.turn_id is None
            return exposures

        first, second = await asyncio.gather(reply("@first:test"), reply("@second:test"))
        search = MemoryExposure("plugin:notes", "search")
        assert first == [search, MemoryExposure("plugin:notes", "get")]
        assert second == [search]
