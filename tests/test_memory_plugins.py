"""Memory plugin discovery, validation, CLI checks and headless/worker boundaries."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from mindroom import logging_config
from mindroom.agents import ensure_default_agent_workspaces
from mindroom.automations.registry import AutomationDefinition
from mindroom.automations.runner import _Chain, _check
from mindroom.cli.main import app
from mindroom.cli.plugin_check import check_plugin
from mindroom.config.automations import PluginAutomation
from mindroom.config.main import Config, ConfigRuntimeValidationError
from mindroom.config.resolution import agent_automations
from mindroom.config.runtime import validate_config_with_runtime
from mindroom.config.worker_projection import worker_config_data
from mindroom.embeddings import embedder_health
from mindroom.embeddings.health_state import semantic_embedder_configured
from mindroom.headless import HeadlessConfigError, run_turn
from mindroom.headless import validate_config as validate_headless_config
from mindroom.knowledge.file_memory_knowledge import resolve_agent_file_memory_knowledge
from mindroom.memory.auto_flush import _FlushPlan
from mindroom.runtime_resolution import resolve_agent_runtime
from mindroom.tool_system.agent_tools import resolve_agent_tools
from mindroom.tool_system.placement import tool_placement
from mindroom.tool_system.plugin_imports import PluginValidationError
from mindroom.tool_system.plugins import load_headless_plugins, preload_plugins, prepare_plugins, refresh_plugins
from mindroom.workspaces import MIND_TEMPLATE_CONTEXT_FILES
from tests.memory_plugin_support import write_memory_plugin
from tests.runtime_fixture_helpers import test_runtime_paths
from tests.test_headless_mcp_minimal import _config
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

    assert not semantic_embedder_configured(config)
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
