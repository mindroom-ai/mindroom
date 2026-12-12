"""Discovery and validation of memory providers without activating storage."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from mindroom import logging_config
from mindroom.cli.main import app
from mindroom.config.main import Config, ConfigRuntimeValidationError
from mindroom.config.runtime import validate_config_with_runtime
from mindroom.config.worker_projection import worker_config_data
from mindroom.headless import HeadlessConfigError, run_turn
from mindroom.memory.contracts import MemoryBackendUnavailableError
from mindroom.memory.runtime import bind_memory, retire_memory
from mindroom.plugin_check import check_plugin
from mindroom.tool_system import plugins as plugins_module
from mindroom.tool_system.agent_tools import resolve_agent_tools
from mindroom.tool_system.placement import tool_placement
from mindroom.tool_system.plugin_imports import PluginValidationError
from mindroom.tool_system.plugins import (
    ConfigPlugins,
    config_plugins,
    load_headless_plugins,
    preload_plugins,
    prepare_plugins,
    refresh_plugins,
)
from tests.memory_plugin_support import LIFECYCLE_SOURCE, memory_events, write_memory_plugin
from tests.runtime_fixture_helpers import test_runtime_paths
from tests.support.config_reload import initialize_from_config_file
from tests.test_headless_mcp_minimal import _config
from tests.test_plugin_lifecycle import _apply_config_change
from tests.test_plugins import _bump_mtime

if TYPE_CHECKING:
    from pathlib import Path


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
            "plugins": [{"path": "./a"}, {"path": "./b", "settings": settings}],
            "memory": {"backend": "plugin:b"},
            "agents": {"writer": {"display_name": "Writer", "memory_backend": "plugin:a"}},
        },
    )


@pytest.mark.asyncio
async def test_failed_binding_unwinds_ready_siblings(tmp_path: Path) -> None:
    """Only the candidate releases its references, whether its first instance was fresh or retained."""
    paths = test_runtime_paths(tmp_path)
    config = _two_providers(tmp_path, fail=True)
    raw = ConfigPlugins.of(prepare_plugins(config, paths), config, paths)
    with pytest.raises(PluginValidationError, match="plugin:b") as exc:
        await bind_memory(config, raw)
    assert "private-value" not in str(exc.value)
    assert memory_events(tmp_path)[-3:] == ["open:a", "open:b", "close:a"]
    config.memory.backend = "plugin:a"
    first = await bind_memory(config, raw)
    owner = first.generation.memory
    assert owner is not None
    config.memory.backend = "plugin:b"
    with pytest.raises(PluginValidationError, match="plugin:b"):
        await bind_memory(config, first, retain=owner)
    assert owner.backend("a", first)
    assert memory_events(tmp_path)[-2:] == ["open:a", "open:b"]
    await retire_memory(first.generation)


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
async def test_retire_drains_failed_close_on_cancellation(tmp_path: Path) -> None:
    """Cancellation waits for even a failing closer and the rest of the stack."""
    paths = test_runtime_paths(tmp_path)
    config = _two_providers(tmp_path, block_close=True, fail_close=True)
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
async def test_failed_reload_keeps_published_owner(tmp_path: Path) -> None:
    """A failed addition leaves the old view and every bot in place."""
    paths = test_runtime_paths(tmp_path)
    for name in ("a", "b"):
        write_memory_plugin(tmp_path / name, LIFECYCLE_SOURCE)
    paths.config_path.write_text("plugins: [./a, {path: ./b, settings: {fail: true}}]\nmemory: {backend: 'plugin:a'}\n")
    orchestrator = await initialize_from_config_file(paths)
    try:
        initial = orchestrator.config
        old = config_plugins(initial, paths).generation
        new = initial.model_copy(deep=True)
        new.memory.backend = "plugin:b"
        with patch.object(orchestrator.fleet, "stop") as stop, pytest.raises(PluginValidationError, match="plugin:b"):
            await _apply_config_change(orchestrator, initial, new)
        stop.assert_not_called()
        assert config_plugins(initial, paths).generation is old is orchestrator._plugin_generation
        assert "close:a" not in memory_events(tmp_path)
    finally:
        await orchestrator.stop()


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
