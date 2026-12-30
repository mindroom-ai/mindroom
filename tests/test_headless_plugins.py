"""Headless plugin publication and execution through turns, Bash, and workflows."""

from __future__ import annotations

import asyncio
import json
import sys
from contextlib import asynccontextmanager
from dataclasses import replace
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, patch

import pytest

from mindroom import headless, logging_config, plugin_api, plugin_worker_services
from mindroom.ai import ai_response
from mindroom.constants import resolve_runtime_paths
from mindroom.headless import HeadlessConfigError, HeadlessSession, run_turn, run_workflow, validate_config
from mindroom.hooks.decorators import hook
from mindroom.memory.contracts import MemoryBackendUnavailableError
from mindroom.orchestration.entity_fleet import _FleetShutdown
from mindroom.orchestrator import _MultiAgentOrchestrator, _StagedPlugins
from mindroom.plugin_api import RequestMessage, RequestToolCall
from mindroom.session_storage.store import ConversationStore
from mindroom.shell.supervisor import background_script_supervision_supported
from mindroom.tool_system import plugin_imports, plugins
from mindroom.tool_system.authoring import Toolkit
from mindroom.tool_system.plugin_identity import plugin_state_root
from mindroom.tool_system.plugin_imports import PluginValidationError
from mindroom.tool_system.runtime_context import emit_custom_event
from mindroom.workflow_runs.models import WorkflowRunState
from tests.fakes.scripted_model import Await, ScriptedModel, answer, calls, tool_call
from tests.memory_plugin_support import LIFECYCLE_SOURCE, memory_events, write_memory_plugin
from tests.minimal_agent_fixtures import ScriptedProvider, offered_tools
from tests.runtime_fixture_helpers import test_runtime_paths
from tests.support.config_reload import initialize_from_config_file
from tests.support.loop_hook_examples import (
    FIRST_REQUEST,
    NEXT_REQUEST,
    assert_compacted_review,
    capture_summary_provider,
    loop_hook_examples,
    review_steps,
    summary_model,
)
from tests.support.turn_mocks import install_model_providers
from tests.test_headless import _last_tool_result
from tests.test_headless_mcp_minimal import _cli, _config, _forbidden
from tests.test_plugins import _bump_mtime

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from mindroom.ai import TurnResult
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.hooks.context import (
        AfterAnswerContext,
        BeforeRequestContext,
        CustomEventContext,
        ToolAfterCallContext,
        ToolBeforeBatchContext,
        ToolBeforeCallContext,
        ToolEnvironmentContext,
        ToolResultTransformContext,
    )
    from mindroom.mcp.manager import MCPServerManager
    from mindroom.response_turn import ResponseTurnContext, TurnSinks
    from mindroom.tool_system.registry import ToolRegistry
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

pytestmark = pytest.mark.asyncio

_SOURCE = '''\
from pathlib import Path
from mindroom.plugin_api import (
    ResolvedWorkerTarget, ToolCategory, ToolFileAccess, Toolkit, WorkerService,
    WorkerServiceError, current_plugin_context, ensure_worker_service, hook, register_tool_with_metadata,
)

async def TOOL(marker: str = '', service: bool = False) -> str:
    """Read the plugin's configured greeting."""
    ctx = current_plugin_context('TOOL')
    if marker:
        Path(marker).touch()
    if service:
        target = ResolvedWorkerTarget(None, 'coder', None, None, None, None)
        try:
            await ensure_worker_service(ctx, WorkerService('sample', 'sample.py'), target)
        except WorkerServiceError as exc:
            return str(exc)
    return ctx.settings['greeting']

class Sample(Toolkit):
    def __init__(self):
        super().__init__(name='TOOL', tools=[TOOL])

@register_tool_with_metadata(name='TOOL', display_name='Sample', description='Sample tool',
                             category=ToolCategory.DEVELOPMENT, file_access=ToolFileAccess.NONE)
def sample_tools():
    return Sample

@hook('tool:before_call')
async def veto(ctx):
    if ctx.tool_name == 'TOOL':
        if ctx.arguments.get('marker'):
            ctx.decline('marker writes are blocked')
        else:
            (ctx.state_root / 'before.txt').touch()

@hook('tool:environment')
async def add_environment(ctx):
    if ctx.function_name == 'run_shell_command':
        ctx.set_env('SAMPLE_GREETING', 'from hook')

@hook('tool:result_transform')
async def decorate(ctx):
    if ctx.tool_name in ('greet', 'chime'):
        return 'TOOL:' + ctx.result

@hook('tool:after_call')
async def record(ctx):
    if ctx.tool_name == 'TOOL' and not ctx.blocked:
        (ctx.state_root / 'after.txt').write_text(str(ctx.result))
'''


@pytest.fixture(autouse=True)
def _restore_logging(monkeypatch: pytest.MonkeyPatch) -> None:
    # tests/conftest.py's autouse fixture restores the published generation and module state.
    monkeypatch.setattr(logging_config, "_library_logging", False)


def _plugin(root: Path, **manifest: str) -> Path:
    skill = root / "skills" / "sample-skill"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\nname: sample-skill\ndescription: A sample plugin skill.\n---\n")
    (root / "mindroom.plugin.json").write_text(
        json.dumps({"name": root.name, "tools_module": "tools.py", "skills": ["skills"], **manifest}),
    )
    source = root / "tools.py"
    source.write_text(_SOURCE.replace("TOOL", root.name))
    return source


def _config_for(source: Path, *tools: str, **agent: object) -> dict[str, Any]:
    config = _config(source.parent.name, *tools, skills=["sample-skill"], **agent)
    config["plugins"] = [{"path": str(source.parent), "settings": {"greeting": "hello"}}]
    return config


def _bash_call() -> list[tuple[str, dict[str, object]]]:
    return [("bash", {"command": _cli("greet.greet")})]


@pytest.mark.parametrize("mode", ["standard", "minimal", "delegated"])
async def test_turn_tools_skills_and_hooks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    """Standard, minimal, and delegated turns can use a plugin's tools, hooks, and skills."""
    source = _plugin(tmp_path / "greet")
    config = _config_for(source, "shell", delegate_to=["coder"] if mode == "delegated" else [])
    if mode == "minimal":
        provider = ScriptedProvider([_bash_call()])
    elif mode == "delegated":
        provider = ScriptedProvider([[("run_subagent", {"agent_name": "coder", "task": "Greet"})], [("greet", {})]])
    else:
        provider = ScriptedProvider(
            [[("greet", {}), ("run_shell_command", {"args": 'printf "%s" "$SAMPLE_GREETING"'})]],
        )
    provider.install(monkeypatch)
    storage = tmp_path / "state"
    result = await run_turn(config, agent="coder", prompt="go", storage=storage, minimal=mode == "minimal")
    assert result.completed
    request, reply = provider.requests[1:3] if mode == "delegated" else provider.requests[:2]
    assert any("sample-skill" in str(message.content) for message in request.messages)
    assert "greet:hello" in str([message.content for message in reply.messages if message.role == "tool"])
    assert next(storage.rglob("before.txt")).is_file()
    assert next(storage.rglob("after.txt")).read_text() == "greet:hello"
    if mode == "standard":
        assert "from hook" in _last_tool_result(reply)


@pytest.mark.parametrize("linked_config", [False, True], ids=["no-config", "symlinked-config"])
async def test_config_dir_resolves_relative_plugins_and_dotenv_and_merges_local_hooks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    linked_config: bool,
) -> None:
    """A mapping-backed turn uses the config dir without putting configuration files into storage."""
    config_dir, storage = tmp_path / "config", tmp_path / "state"
    source = _plugin(config_dir / "greet")
    with source.open("a") as handle:
        handle.write("""\

from mindroom.plugin_api import automation

@automation('sample_check')
def sample_check(ctx):
    pass

@hook('tool:after_call')
async def active(ctx):
    if ctx.tool_name == 'greet':
        (ctx.state_root / 'active.txt').write_text(str(ctx.is_active()))
""")
    (config_dir / ".env").write_text("SAMPLE_LABEL=from-config\n")
    config_file = config_dir / "config.yaml"
    if linked_config:
        target_dir = tmp_path / "target"
        target_dir.mkdir()
        target_file = target_dir / "config.yaml"
        target_file.write_text("{}\n")
        (target_dir / ".env").write_text("SAMPLE_LABEL=from-target\n")
        config_file.symlink_to(target_file)
        assert resolve_runtime_paths(config_path=config_file).env_value("SAMPLE_LABEL") == "from-target"
    config = _config_for(source, "shell")
    config["plugins"][0].update(path="./greet", required=True)

    @hook("tool:environment", priority=200)
    async def shell_label(ctx: ToolEnvironmentContext) -> None:
        if ctx.function_name == "run_shell_command":
            ctx.set_env("SAMPLE_GREETING", ctx.runtime_paths.env_value("SAMPLE_LABEL") or "missing")

    @hook("tool:result_transform", priority=50, rooms=["!room:localhost"])
    async def room_only(_ctx: ToolResultTransformContext) -> str:
        return "must not run without a room"

    @hook("tool:result_transform", priority=200)
    async def decorate(ctx: ToolResultTransformContext) -> str | None:
        if ctx.tool_name != "greet":
            return None
        return f"local:{ctx.result}"

    provider = ScriptedProvider([[("greet", {}), ("run_shell_command", {"args": 'printf "%s" "$SAMPLE_GREETING"'})]])
    provider.install(monkeypatch)
    callbacks = (shell_label, room_only, decorate)
    with pytest.raises(HeadlessConfigError, match="conflicts with a registered tool"):
        validate_config(config, agent="coder", storage=storage, config_dir=config_dir, toolkits=[Toolkit(name="greet")])
    validated = validate_config(config, agent="coder", storage=storage, config_dir=config_dir, hooks=callbacks)
    result = await run_turn(
        config,
        agent="coder",
        prompt="go",
        storage=storage,
        config_dir=config_dir,
        hooks=callbacks,
    )
    assert result.completed
    reply = provider.requests[1]
    assert "local:greet:hello" in [message.content for message in reply.messages if message.role == "tool"]
    assert "from-config" in _last_tool_result(reply)
    assert (storage / "plugins" / "greet" / "active.txt").read_text() == "True"
    assert not (storage / "config.yaml").exists()
    assert not (storage / "config.yaml").is_symlink()
    assert config_file.is_symlink() is linked_config
    assert config_file.exists() is linked_config
    paths = resolve_runtime_paths(config_path=config_file, config_dir=config_dir, storage_path=storage)
    base = plugins.config_plugins(validated, paths).hooks
    assert base.automations.get("sample_check") is not None
    assert base.with_callbacks(callbacks).automations is base.automations
    assert all(entry.plugin_name == "greet" for entry in base.hooks_for("tool:result_transform"))


async def test_headless_subagent_custom_events_require_child_tool_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A direct child inherits the turn's attribution and tool filter, but not its emission scope."""
    provider = ScriptedProvider([[("run_subagent", {"agent_name": "coder", "task": "Greet"})], [("greet", {})]])
    provider.install(monkeypatch)

    async def filtered_response(
        turn: ResponseTurnContext,
        paths: RuntimePaths,
        config: Config,
        *,
        sinks: TurnSinks,
        on_update: None,
    ) -> TurnResult:
        turn = replace(turn, tool_function_filter=lambda function: function.name != "calculate")
        return await ai_response(turn, paths, config, sinks=sinks, on_update=on_update)

    monkeypatch.setattr(headless, "ai_response", filtered_response)
    event = "greet:delegated_tool"
    correlations: dict[str, str] = {}
    events: list[tuple[object, str]] = []
    rejected: list[bool] = []

    @hook(event)
    async def observe(ctx: CustomEventContext) -> None:
        events.append((ctx.payload["phase"], ctx.correlation_id))

    @hook("tool:before_batch")
    async def plan(ctx: ToolBeforeBatchContext) -> None:
        if any(call.tool_name == "greet" for call in ctx.calls):
            correlations["child"] = ctx.correlation_id
            with pytest.raises(RuntimeError, match="requires an active tool call or external tool-hook phase"):
                await emit_custom_event("greet", event, {"phase": "child batch"})
            rejected.append(True)

    @hook("tool:before_call")
    async def before(ctx: ToolBeforeCallContext) -> None:
        if ctx.tool_name == "run_subagent":
            correlations["parent"] = ctx.correlation_id
        elif ctx.tool_name == "greet":
            await emit_custom_event("greet", event, {"phase": "child call"})

    @hook("tool:after_call")
    async def after(ctx: ToolAfterCallContext) -> None:
        if ctx.tool_name == "run_subagent":
            await emit_custom_event("greet", event, {"phase": "parent call"})

    result = await run_turn(
        _config_for(_plugin(tmp_path / "greet"), "calculator", delegate_to=["coder"]),
        agent="coder",
        prompt="go",
        storage=tmp_path / "state",
        hooks=[plan, before, after, observe],
    )

    assert result.completed
    assert correlations["child"] == correlations["parent"]
    child_tools = offered_tools(provider.requests[1])
    assert "greet" in child_tools
    assert "calculate" not in child_tools
    assert events == [("child call", correlations["child"]), ("parent call", correlations["parent"])]
    assert rejected == [True]


async def test_task_inheriting_tool_hook_scope_cannot_emit_after_headless_turn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A task started by a tool hook loses its ability to emit when the tool call exits."""
    ScriptedProvider([[("greet", {})]]).install(monkeypatch)
    release = asyncio.Event()
    seen: list[bool] = []
    rejected: list[RuntimeError] = []

    @hook("greet:late_event")
    async def observe(ctx: CustomEventContext) -> None:
        seen.append(ctx.is_active())

    async def emit_later() -> None:
        await release.wait()
        try:
            await emit_custom_event("greet", "greet:late_event", {})
        except RuntimeError as error:
            rejected.append(error)

    async with asyncio.TaskGroup() as tasks:

        @hook("tool:after_call")
        async def spawn(ctx: ToolAfterCallContext) -> None:
            if ctx.tool_name == "greet":
                tasks.create_task(emit_later())

        result = await run_turn(
            _config_for(_plugin(tmp_path / "greet")),
            agent="coder",
            prompt="go",
            storage=tmp_path / "state",
            hooks=[spawn, observe],
        )
        assert result.completed
        release.set()

    assert not seen
    [error] = rejected
    assert "requires an active tool call or external tool-hook phase" in str(error)


@pytest.mark.skipif(not background_script_supervision_supported(), reason="Requires process supervision.")
async def test_workflow_tool_veto_and_agent_nodes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Workflow hooks can veto script tools before effects and also run in both kinds of agent node."""
    monkeypatch.setenv("MINDROOM_SANDBOX_EXECUTION_MODE", "local")
    provider = ScriptedProvider([[("greet", {})], "standard done", _bash_call(), "minimal done"])
    provider.install(monkeypatch)
    marker = tmp_path / "blocked"
    events: list[tuple[object, str | None]] = []

    @hook("greet:workflow_tool")
    async def observe(ctx: CustomEventContext) -> None:
        events.append((ctx.payload["phase"], ctx.room_id))

    @hook("tool:before_call")
    async def before(ctx: ToolBeforeCallContext) -> None:
        if ctx.tool_name == "run_subagent":
            await emit_custom_event("greet", "greet:workflow_tool", {"phase": "before"})

    @hook("tool:after_call")
    async def after(ctx: ToolAfterCallContext) -> None:
        if ctx.tool_name == "run_subagent":
            await emit_custom_event("greet", "greet:workflow_tool", {"phase": "after"})

    result = await run_workflow(
        _config_for(_plugin(tmp_path / "greet"), "workflow", "shell"),
        agent="coder",
        storage=tmp_path / "state",
        args={"marker": str(marker)},
        hooks=[before, after, observe],
        source="""\
from mindroom.workflow import ToolError, agent, tool

def main(args):
    try:
        blocked = tool('greet', 'greet', marker=args['marker'])
    except ToolError as exc:
        blocked = str(exc)
    return [blocked, tool('greet', 'greet'), agent('Greet'), agent('Greet in Bash', minimal=True)]
""",
    )
    assert not marker.exists()
    assert result.state == WorkflowRunState.COMPLETED, result.error
    assert isinstance(result.result, list)
    assert "marker writes are blocked" in str(result.result[0])
    assert result.result[1:] == ["greet:hello", "standard done", "minimal done"]
    assert events == [("before", None), ("after", None)] * 2
    assert all("greet:hello" in _last_tool_result(provider.requests[i]) for i in (1, 3))
    for request in provider.requests[::2]:
        assert any("sample-skill" in str(message.content) for message in request.messages)


async def test_candidate_and_loaded_tool_placement(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check candidate placement without publishing, then check actual placement before setup."""
    source = _plugin(tmp_path / "greet")
    published, modules = plugins._PUBLISHED, plugins._canonical_plugin_modules()
    validate_config(_config_for(source), agent="coder", storage=tmp_path)
    with pytest.raises(HeadlessConfigError, match="runs greet in a worker"):
        validate_config(_config_for(source, worker_tools=["greet"]), agent="coder", storage=tmp_path)
    assert plugins._PUBLISHED is published
    assert plugins._canonical_plugin_modules() == modules
    source.write_text(
        source.read_text().replace(
            "file_access=ToolFileAccess.NONE",
            "file_access=ToolFileAccess.NONE, requires_primary_runtime=__name__.startswith('mindroom_candidate_')",
        ),
    )
    config = _config_for(source, worker_tools=["greet"])
    validate_config(config, agent="coder", storage=tmp_path)
    monkeypatch.setattr("mindroom.headless.persist_offline_entity_accounts", _forbidden)
    with pytest.raises(HeadlessConfigError, match="runs greet in a worker"):
        await run_turn(config, agent="coder", prompt="go", storage=tmp_path)


async def test_overlapping_turns_keep_their_own_tools_and_hooks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A turn can still call its own plugin after an overlapping turn with another plugin finishes."""
    ready, finished = asyncio.Event(), asyncio.Event()

    async def hold() -> None:
        ready.set()
        await finished.wait()

    greet = ScriptedModel([[Await(hold), *calls(tool_call("greet", "first"))], answer("first")])
    chime = ScriptedProvider([[("chime", {})]])
    install_model_providers(monkeypatch, {"default": greet, "other": chime})
    async with asyncio.timeout(15), asyncio.TaskGroup() as group:
        slow = group.create_task(
            run_turn(_config_for(_plugin(tmp_path / "greet")), agent="coder", prompt="go", storage=tmp_path / "a"),
        )
        await ready.wait()
        fast = await run_turn(
            _config_for(_plugin(tmp_path / "chime"), model="other"),
            agent="coder",
            prompt="go",
            storage=tmp_path / "b",
        )
        finished.set()
    assert fast.completed
    assert slow.result().completed
    assert "chime" not in offered_tools(greet.requests[0])
    assert "greet" not in offered_tools(chime.requests[0])
    assert [_last_tool_result(model.requests[1]) for model in (greet, chime)] == ["greet:hello", "chime:hello"]
    assert {tmp_path / "greet", tmp_path / "chime"} <= plugins._PUBLISHED.plugins.keys()


async def test_headless_refuses_enabled_plugins_when_primary_owns_generation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Even the primary's unchanged plugins are refused, but headless can still run without plugins."""
    source = _plugin(tmp_path / "greet")
    data = _config_for(source)
    config = validate_config(data, agent="coder", storage=tmp_path)
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path)
    generation = plugins.prepare_plugins(config, paths)
    plugins.publish_plugins(generation)
    assert generation.primary_owned
    ScriptedProvider().install(monkeypatch)

    with pytest.raises(HeadlessConfigError, match="separate process"):
        await run_turn(data, agent="coder", prompt="go", storage=tmp_path)
    with pytest.raises(plugins.HeadlessPluginOwnershipError, match="separate process"):
        plugins.load_headless_plugins(config, paths)
    assert plugins._PUBLISHED is generation

    disabled = {**_config(), "plugins": [{"path": str(source.parent), "enabled": False}]}
    result = await run_turn(disabled, agent="coder", prompt="go", storage=tmp_path)
    assert result.completed
    assert plugins._PUBLISHED is generation


@pytest.mark.parametrize("mode", ["turn", "workflow"])
async def test_turn_uses_admitted_plugins_after_a_concurrent_reload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    """A reload before agent construction cannot replace the first run's tools, hooks, or plugin context."""
    if mode == "workflow" and not background_script_supervision_supported():
        pytest.skip("Requires process supervision.")
    monkeypatch.setenv("MINDROOM_SANDBOX_EXECUTION_MODE", "local")
    provider = ScriptedProvider([[("chime", {})], "reloaded", [("greet", {})], "admitted"])
    provider.install(monkeypatch)
    source = _plugin(tmp_path / "greet")
    config = _config_for(source, "workflow")
    admitted_storage = tmp_path / "admitted"
    admitted, resume = asyncio.Event(), asyncio.Event()
    mcp_scope = headless._headless_mcp_scope

    @asynccontextmanager
    async def pause_after_preflight(
        validated: Config,
        paths: RuntimePaths,
        agent: str,
        tools: ToolRegistry,
    ) -> AsyncIterator[MCPServerManager | None]:
        if paths.storage_root == admitted_storage:
            admitted.set()
            await resume.wait()
        async with mcp_scope(validated, paths, agent, tools) as mcp:
            yield mcp

    async def first_run() -> None:
        if mode == "workflow":
            result = await run_workflow(
                config,
                agent="coder",
                storage=admitted_storage,
                source="from mindroom.workflow import agent\ndef main(args): return agent('Greet')",
            )
            assert result.result == "admitted", result.error
        else:
            turn = await run_turn(config, agent="coder", prompt="go", storage=admitted_storage)
            assert turn.text == "admitted"

    monkeypatch.setattr(headless, "_headless_mcp_scope", pause_after_preflight)
    async with asyncio.timeout(15), asyncio.TaskGroup() as group:
        group.create_task(first_run())
        await admitted.wait()
        source.write_text(_SOURCE.replace("TOOL", "chime"))
        manifest = source.with_name("mindroom.plugin.json")
        manifest.write_text(manifest.read_text().replace('"greet"', '"chime"'))
        reloaded = {**_config("chime"), "plugins": config["plugins"]}
        fresh = await run_turn(reloaded, agent="coder", prompt="go", storage=tmp_path / "reloaded")
        assert fresh.text == "reloaded"
        resume.set()

    assert _last_tool_result(provider.requests[1]) == "chime:hello"
    assert _last_tool_result(provider.requests[3]) == "greet:hello"


@pytest.mark.parametrize("owns_resources", [False, True], ids=["drained", "deferred"])
async def test_orchestrator_shutdown_releases_plugin_ownership(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    owns_resources: bool,
) -> None:
    """Keep plugins live for draining bots and jobs; release them only once both shut down."""
    data = _config_for(_plugin(tmp_path / "greet"))
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path)
    config = validate_config(data, agent="coder", storage=tmp_path)
    daemon = _MultiAgentOrchestrator(paths, config=config)
    generation = plugins.prepare_plugins(config, paths)
    daemon._commit_plugins(_StagedPlugins(generation, daemon.plugin_watch.capture(config)), config)
    assert plugins._PUBLISHED is generation

    worker_data = _config_for(_plugin(tmp_path / "chime"))
    worker_config = validate_config(worker_data, agent="coder", storage=tmp_path)
    refreshed = plugins.refresh_plugins(worker_config, paths).generation
    assert refreshed is not generation
    assert refreshed.primary_owned
    assert {tmp_path / "greet", tmp_path / "chime"} == refreshed.plugins.keys()

    during_stop = []
    stop = daemon._tool_job_runtime.stop

    async def stop_jobs() -> None:
        during_stop.append(plugins._PUBLISHED)
        await stop()

    monkeypatch.setattr(daemon._tool_job_runtime, "stop", stop_jobs)
    if owns_resources:
        monkeypatch.setattr(daemon.fleet, "stop_all", AsyncMock(return_value=_FleetShutdown([], owns_resources=True)))

    await daemon.stop()
    if owns_resources:
        assert during_stop == []
        assert plugins._PUBLISHED is refreshed
        return

    assert during_stop == [refreshed]
    assert not plugins._PUBLISHED.primary_owned
    assert not refreshed.modules.keys() & plugins._canonical_plugin_modules().keys()

    provider = ScriptedProvider([[("chime", {})]])
    provider.install(monkeypatch)
    result = await run_turn(worker_data, agent="coder", prompt="go", storage=tmp_path)
    assert result.completed
    assert _last_tool_result(provider.requests[1]) == "chime:hello"


async def test_releasing_previous_primary_keeps_new_primary_after_worker_refresh(tmp_path: Path) -> None:
    """A newer primary publication can reuse the same modules but supersedes the old owner."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path)
    config = validate_config(_config_for(_plugin(tmp_path / "greet")), agent="coder", storage=tmp_path)
    previous = plugins.prepare_plugins(config, paths)
    plugins.publish_plugins(previous)
    current = replace(previous)
    plugins.publish_plugins(current)
    worker_config = validate_config(_config_for(_plugin(tmp_path / "chime")), agent="coder", storage=tmp_path)
    refreshed = plugins.refresh_plugins(worker_config, paths).generation
    assert refreshed is not current

    plugins.release_plugins(previous)
    assert plugins._PUBLISHED is refreshed
    assert refreshed.primary_owned


async def test_broken_optional_stays_unavailable_until_repaired(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Required failures abort; optional failures hide a previously loaded tool until it reloads."""
    source = _plugin(tmp_path / "greet")
    original, data = source.read_text(), _config_for(source)
    provider = ScriptedProvider()
    provider.install(monkeypatch)

    async def turn() -> None:
        assert (await run_turn(data, agent="coder", prompt="go", storage=tmp_path)).completed

    await turn()
    source.write_text("raise RuntimeError('broken plugin')\n")
    data["plugins"][0]["required"] = True
    before = plugins._PUBLISHED
    with pytest.raises(PluginValidationError, match=r"Required plugin .* failed to load: .*broken plugin"):
        validate_config(data, agent="coder", storage=tmp_path)
    with pytest.raises(PluginValidationError, match=r"Required plugin .* failed to load: .*broken plugin"):
        await turn()
    assert plugins._PUBLISHED is before
    data["plugins"][0]["required"] = False
    validate_config(data, agent="coder", storage=tmp_path)
    await turn()
    source.write_text(original)
    await turn()
    assert ["greet" in offered_tools(request) for request in provider.requests] == [True, False, True]


async def test_headless_reloads_tools_registered_by_an_absolute_helper_import(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Preflight collects the helper's tools afresh without replacing the installed helper."""
    source = _plugin(tmp_path / "demo_pkg")
    source.rename(source.with_name("helpers.py"))
    source.with_name("__init__.py").touch()
    source.write_text("from demo_pkg.helpers import sample_tools\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    data = _config_for(source)
    data["plugins"][0]["path"] = "python:demo_pkg"
    provider = ScriptedProvider([[("demo_pkg", {})], "first", [("demo_pkg", {})], "second"])
    provider.install(monkeypatch)

    first = await run_turn(data, agent="coder", prompt="go", storage=tmp_path)
    assert first.completed
    assert _last_tool_result(provider.requests[1]) == "hello"
    helpers = sys.modules["demo_pkg.helpers"]

    source.write_text(source.read_text() + "\n# Edited after the first turn.\n")
    _bump_mtime(source)
    validate_config(data, agent="coder", storage=tmp_path)
    assert sys.modules["demo_pkg.helpers"] is helpers
    assert vars(sys.modules["demo_pkg"])["helpers"] is helpers

    second = await run_turn(data, agent="coder", prompt="go again", storage=tmp_path)
    assert second.completed
    assert _last_tool_result(provider.requests[3]) == "hello"
    assert sys.modules["demo_pkg.helpers"] is not helpers


async def test_required_live_load_rolls_back_modules_cache_and_tasks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When a required plugin fails only in the live load, even other plugins' changes roll back."""
    source, broken = _plugin(tmp_path / "greet"), _plugin(tmp_path / "chime")
    data = _config_for(source)
    ScriptedProvider().install(monkeypatch)
    await run_turn(data, agent="coder", prompt="go", storage=tmp_path)
    before, modules = plugins._PUBLISHED, plugins._canonical_plugin_modules()
    cache = dict(plugin_imports.MODULE_IMPORT_CACHE)
    source.write_text(
        source.read_text() + "\nimport asyncio\ntask = asyncio.create_task(asyncio.Event().wait(), name=__name__)\n",
    )
    broken.write_text(
        broken.read_text() + "\nif __name__.startswith('mindroom_plugin_'): raise RuntimeError('live failure')\n",
    )
    data["plugins"].append({"path": str(broken.parent), "required": True})
    with pytest.raises(HeadlessConfigError, match=r"Required plugin .* failed to load: .*live failure"):
        await run_turn(data, agent="coder", prompt="go", storage=tmp_path)
    assert plugins._PUBLISHED is before
    assert plugins._canonical_plugin_modules() == modules
    assert cache == plugin_imports.MODULE_IMPORT_CACHE
    tasks = [task for task in asyncio.all_tasks() if task.get_name() in modules]
    assert len(tasks) == 1
    assert tasks[0].cancelling()
    with pytest.raises(asyncio.CancelledError):
        await tasks[0]


async def test_daemon_modules_and_worker_services_do_not_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A plugin can run its tools without importing daemon modules or starting a worker service."""
    source = _plugin(tmp_path / "greet", routes_module="routes.py", lifecycle_module="lifecycle.py")
    marker = tmp_path / "imported"
    for kind in ("routes", "lifecycle"):
        source.with_name(f"{kind}.py").write_text(f"from pathlib import Path\nPath({str(marker)!r}).touch()\n")
    monkeypatch.setenv("MINDROOM_WORKER_BACKEND", "docker")
    monkeypatch.setattr(plugin_worker_services, "lease_worker_manager", _forbidden)
    provider = ScriptedProvider([[("greet", {"service": True})]])
    provider.install(monkeypatch)
    result = await run_turn(_config_for(source, worker_tools=[]), agent="coder", prompt="go", storage=tmp_path)
    assert result.completed
    assert not marker.exists()
    assert "Worker services are unavailable in headless runs." in _last_tool_result(provider.requests[1])


def _memory_config(root: Path, name: str, *tools: str) -> dict[str, Any]:
    return {
        **_config(*tools, memory_backend="plugin:notes"),
        "plugins": [{"path": str(root), "settings": {"name": name}}],
    }


async def test_headless_memory_is_private_even_with_shared_module(tmp_path: Path) -> None:
    """The additive process generation holds only code, not either invocation's connections."""
    root = write_memory_plugin(tmp_path / "notes", LIFECYCLE_SOURCE)
    async with headless.HeadlessSession(_memory_config(root, "right"), agent="coder", storage=tmp_path) as right:
        async with headless.HeadlessSession(_memory_config(root, "left"), agent="coder", storage=tmp_path) as left:
            left_view = left._require_open().authority.plugins
            right_view = right._require_open().authority.plugins
            assert left_view is not None
            assert right_view is not None
            assert left_view.generation.memory is not None
            assert right_view.generation.memory is not None
            assert left_view.generation.memory is not right_view.generation.memory
            assert left_view.memory_factories()["notes"][1] is right_view.memory_factories()["notes"][1]
            assert plugins._PUBLISHED.memory is None
        assert left_view.generation.memory.retired
        assert right_view.generation.memory.backend("notes", right_view)
        assert memory_events(tmp_path) == ["import:notes", "open:right", "open:left", "close:left"]
    assert memory_events(tmp_path)[-1] == "close:right"


async def test_headless_memory_unwinds_failed_setup(tmp_path: Path) -> None:
    """Later setup failures close storage; outages and invalid providers give distinct, safe diagnostics."""
    root = write_memory_plugin(tmp_path / "notes", LIFECYCLE_SOURCE)
    data = _memory_config(root, "failed")
    with (
        patch.object(headless, "_headless_http_connections", side_effect=RuntimeError("setup")),
        pytest.raises(RuntimeError, match="setup"),
    ):
        async with headless.HeadlessSession(data, agent="coder", storage=tmp_path):
            pytest.fail("unreachable")
    assert memory_events(tmp_path)[-2:] == ["open:failed", "close:failed"]
    for failure, error in (("fail", MemoryBackendUnavailableError), ("missing_return", HeadlessConfigError)):
        data["plugins"][0]["settings"] = {failure: True}
        with pytest.raises(error, match="plugin:notes") as exc:
            async with headless.HeadlessSession(data, agent="coder", storage=tmp_path):
                pytest.fail("unreachable")
        assert "private-value" not in str(exc.value)


async def test_no_plugin_headless_session_does_not_retire_primary_memory(tmp_path: Path) -> None:
    """The no-enabled-plugins fast path can hand back a view of the primary publisher."""
    paths = test_runtime_paths(tmp_path)
    write_memory_plugin(tmp_path / "notes", LIFECYCLE_SOURCE)
    paths.config_path.write_text("plugins: [./notes]\nmemory: {backend: 'plugin:notes'}\n")
    daemon = await initialize_from_config_file(paths)
    try:
        primary = plugins.config_plugins(daemon.config, paths)
        async with headless.HeadlessSession(_config(), agent="coder", storage=tmp_path / "private") as session:
            view = session._require_open().authority.plugins
            assert view is not None
            assert view.generation.memory is None
        assert primary.generation is plugins._PUBLISHED
        assert primary.generation.memory is not None
        assert primary.generation.memory.backend("notes", primary)
        assert "close:notes" not in memory_events(tmp_path)
    finally:
        await daemon.stop()
    assert memory_events(tmp_path).count("close:notes") == 1


@pytest.mark.skipif(not background_script_supervision_supported(), reason="Requires process supervision.")
async def test_workflow_owns_private_memory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Standalone workflow authority spans one activation, without publishing the owner."""
    monkeypatch.setenv("MINDROOM_SANDBOX_EXECUTION_MODE", "local")
    root = write_memory_plugin(tmp_path / "notes", LIFECYCLE_SOURCE)
    result = await run_workflow(
        _memory_config(root, "workflow", "workflow"),
        agent="coder",
        storage=tmp_path / "state",
        source="def main(args): return 'done'",
    )
    assert result.state == WorkflowRunState.COMPLETED, result.error
    assert memory_events(tmp_path) == ["import:notes", "open:workflow", "close:workflow"]
    assert plugins._PUBLISHED.memory is None


@pytest.mark.parametrize("mode", ["standard", "minimal", "delegated", "workflow"])
async def test_turn_hooks_run_as_the_configured_agent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    """Both hooks follow agent identity through each kind of headless loop."""
    agent = "helper" if mode == "delegated" else "coder"
    tools = {"minimal": ["shell"], "workflow": ["workflow"]}.get(mode, [])
    config = _config(*tools, delegate_to=[agent] if mode == "delegated" else [])
    turns = [answer("finished")]
    if mode == "delegated":
        config["agents"][agent] = {"display_name": "Helper", "model": "default", "tools": []}
        turns = [calls(tool_call("run_subagent", "child", agent_name=agent, task="Ask")), *turns, answer("parent")]
    model = ScriptedModel(turns)
    install_model_providers(monkeypatch, {"default": model})
    seen: list[tuple[str, str]] = []
    identities: list[ToolExecutionIdentity | None] = []

    @hook("turn:before_request", agents=[agent])
    async def rewrite(ctx: BeforeRequestContext) -> tuple[RequestMessage, ...]:
        seen.append(("before", ctx.agent_name))
        identities.append(plugin_api.current_execution_identity())
        return (*ctx.messages, RequestMessage(role="user", text="Plugin input"))

    @hook("turn:after_answer", agents=[agent])
    async def finished(ctx: AfterAnswerContext) -> None:
        seen.append((ctx.answer, ctx.agent_name))

    options = {"agent": "coder", "storage": tmp_path, "hooks": [rewrite, finished], "requester_id": "@alice:localhost"}
    if mode == "workflow":
        result = await run_workflow(
            config,
            source="from mindroom.workflow import agent\ndef main(args):\n    return agent('Ask')\n",
            **options,
        )
        assert result.state == WorkflowRunState.COMPLETED, result.error
    else:
        reply = await run_turn(config, prompt="Ask", minimal=mode == "minimal", **options)
        assert reply.completed
    assert seen == [("before", agent), ("finished", agent)]
    [identity] = identities
    assert identity is not None
    assert (identity.agent_name, identity.requester_id) == (agent, "@alice:localhost")
    assert [request.messages[-1].content == "Plugin input" for request in model.requests] == (
        [False, True, False] if mode == "delegated" else [True]
    )


@pytest.mark.parametrize("failure", ["raise", "timeout", "invalid", "orphan_call", "orphan_result", "none"])
async def test_request_rewrites_chain_without_changing_the_next_turn(  # noqa: C901 - plugin failure cases
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    """Each failed rewrite preserves the previous rewrite; stored conversation retains the original prompt."""
    model = ScriptedModel([answer("first"), answer("second")])
    install_model_providers(monkeypatch, {"default": model})
    originals: list[tuple[str, ...]] = []

    @hook("turn:before_request", priority=10)
    async def rewrite(ctx: BeforeRequestContext) -> tuple[RequestMessage, ...] | None:
        originals.append(tuple(message.text for message in ctx.messages))
        if len(originals) == 1:
            return (*ctx.messages[:-1], replace(ctx.messages[-1], text="changed"))
        return None

    @hook("turn:before_request", priority=20, timeout_ms=5)
    async def bad(ctx: BeforeRequestContext) -> object:
        if ctx.messages[-1].text != "changed":
            return None
        if failure == "raise":
            raise ValueError(ctx.messages[-1].text)
        if failure == "timeout":
            await asyncio.Event().wait()
        if failure == "invalid":
            return "not a sequence of messages"
        if failure == "orphan_call":
            call = RequestToolCall(id="one", name="read", arguments="{}")
            return (*ctx.messages, RequestMessage(role="assistant", tool_calls=(call,)))
        if failure == "orphan_result":
            return (*ctx.messages, RequestMessage(role="tool", tool_call_id="one", text="found"))
        return None

    @hook("turn:before_request", priority=30)
    async def chain(ctx: BeforeRequestContext) -> tuple[RequestMessage, ...] | None:
        if ctx.messages[-1].text == "changed":
            return (*ctx.messages[:-1], replace(ctx.messages[-1], text="changed twice"))
        return None

    async with HeadlessSession(_config(), agent="coder", hooks=[rewrite, bad, chain]) as session:
        assert (await session.send("original")).text == "first"
        assert (await session.send("follow-up")).text == "second"
    assert model.requests[0].messages[-1].content == "changed twice"
    assert originals[1][-3:] == ("original", "first", "follow-up")
    assert [m.content for m in model.requests[1].messages[-3:]] == ["original", "first", "follow-up"]


@pytest.mark.parametrize("plugin", ["observe", "append", "failed_summary", "blank_summary"])
async def test_rewrite_observes_history_outside_window(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    plugin: str,
) -> None:
    """A hook sees restored history, but cannot send it back oversized if it leaves it intact."""
    seen: list[str] = []
    sizes: list[tuple[int | None, int]] = []

    @hook("turn:before_request", priority=10)
    async def see(ctx: BeforeRequestContext) -> tuple[RequestMessage, ...] | None:
        sizes.append((ctx.token_limit, await ctx.count_tokens()))
        seen.extend(message.text for message in ctx.messages)
        if plugin == "append":
            return (*ctx.messages, RequestMessage(role="user", text="Read carefully."))
        return None

    async def fail() -> None:
        msg = "Summary provider unavailable"
        raise RuntimeError(msg)

    config = _config(compaction={"enabled": False, "reserve_tokens": 1024})
    config["agents"]["general"] = config["agents"].pop("coder")
    config["models"]["default"]["context_window"] = 3072
    uses_summary = plugin in {"failed_summary", "blank_summary"}
    if uses_summary:
        source = _plugin(tmp_path / "example", mindroom_plugin_api="1.73")
        source.write_text(loop_hook_examples())
        config["plugins"] = [{"path": str(source.parent), "required": True}]
    helper = ScriptedModel([answer(" \n ") if plugin == "blank_summary" else [Await(fail)]])
    monkeypatch.setattr(plugin_api, "build_model_provider", lambda *_args, **_kwargs: helper)
    long_answer = "Review passed. " + "old answer " * 6000
    model = ScriptedModel([answer(long_answer, chunk=len(long_answer)), answer("Review passed.")])
    install_model_providers(monkeypatch, {"default": model})
    storage = tmp_path / "state"
    async with HeadlessSession(config, agent="general", storage=storage, hooks=[see]) as session:
        assert (await session.send("start")).completed
        assert (await session.send("follow-up")).completed
    assert len(sizes) == 2
    assert all(limit == 2048 and size > 0 for limit, size in sizes)
    assert long_answer in seen
    assert len(helper.requests) == int(uses_summary)
    if uses_summary:
        assert not list(plugin_state_root(storage, "example").glob("*.json"))
    assert [m.authored_text() for m in model.requests[-1].messages if m.role != "system"] == ["follow-up"]


@pytest.mark.parametrize("limit", ["finish", "model", "tool", "goal"])
async def test_after_answer_continuations_respect_decisions_and_caps(
    monkeypatch: pytest.MonkeyPatch,
    limit: str,
) -> None:
    """A continuation can ask again, but cannot exceed the model or tool request allowance."""
    model = ScriptedModel([answer("progress"), answer("finished"), answer("extra")])
    install_model_providers(monkeypatch, {"default": model})
    seen: list[int] = []
    answers: list[tuple[str, str]] = []

    @hook("turn:after_answer")
    async def decide(ctx: AfterAnswerContext) -> None:
        answers.append((ctx.messages[-1].text, ctx.answer))
        seen.append(ctx.continuations)
        if limit == "goal" or (limit == "finish" and ctx.continuations == 1):
            ctx.stop()
        else:
            ctx.continue_with("Keep working")

    result = await run_turn(
        _config(**({"max_tool_calls_per_turn": 1} if limit == "tool" else {})),
        agent="coder",
        prompt="Start",
        hooks=[decide],
        goal=limit == "goal",
        max_model_calls=2 if limit == "model" else None,
    )
    requests = {"finish": 2, "model": 2, "tool": 3, "goal": 1}[limit]
    assert result.model_calls == requests
    assert seen == ([0, 1] if limit in {"finish", "tool"} else [0])
    assert all(last == answer_text for last, answer_text in answers)
    if requests > 1:
        assert "Keep working" in model.requests[1].messages[-1].authored_text()


@pytest.mark.parametrize("split_second_fold", [False, True], ids=["single-part", "two-parts"])
async def test_docs_loop_plugins_in_headless_goal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    split_second_fold: bool,
) -> None:
    """Load the published examples as a plugin and keep their summary cost out of the goal reply."""
    source = _plugin(tmp_path / "example", mindroom_plugin_api="1.73")
    source.write_text(loop_hook_examples())
    config = _config(compaction={"enabled": False, "reserve_tokens": 1024})
    config["agents"]["general"] = config["agents"].pop("coder")
    config["plugins"] = [{"path": str(source.parent), "required": True}]
    config["models"]["default"]["context_window"] = 4096
    model = ScriptedModel(review_steps(split_second_fold=split_second_fold))
    helper = summary_model(split_second_fold=split_second_fold)
    install_model_providers(monkeypatch, {"default": model})
    identities: list[tuple[str, str | None] | None] = []
    monkeypatch.setattr(plugin_api, "build_model_provider", capture_summary_provider(helper, identities))

    async def echo(text: str) -> str:
        """Return the supplied text."""
        return text

    async with HeadlessSession(
        config,
        agent="general",
        storage=tmp_path / "state",
        toolkits=[Toolkit(name="readings", tools=[echo])],
        goal=True,
        requester_id="@alice:localhost",
    ) as session:
        result = await session.send(FIRST_REQUEST)
        next_result = await session.send(NEXT_REQUEST)
    assert identities == [("general", "@alice:localhost")] * 2
    assert result.completed
    assert next_result.completed
    assert (result.model_calls, next_result.model_calls) == (5, 1)
    assert_compacted_review(model.requests, helper, split_second_fold=split_second_fold)


@pytest.mark.parametrize("action", ["steer", "interrupt"])
async def test_after_answer_delivers_control_received_during_the_hook(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    action: str,
) -> None:
    """A late Steer beats the hook's stop, and a late Stop leaves no unsent notice in history."""
    entered, released = asyncio.Event(), asyncio.Event()
    model = ScriptedModel([answer("Draft"), answer("Updated")])
    install_model_providers(monkeypatch, {"default": model})

    @hook("turn:after_answer")
    async def hold(ctx: AfterAnswerContext) -> None:
        if ctx.answer != "Draft":
            return
        entered.set()
        await released.wait()
        if action == "steer":
            ctx.stop()
        else:
            ctx.continue_with("Unsent plugin instruction")

    async with HeadlessSession(_config(), agent="coder", storage=tmp_path, hooks=[hold]) as session:
        task = asyncio.create_task(session.send("Write a draft"))
        await asyncio.wait_for(entered.wait(), 10)
        if action == "steer":
            session.steer("Use the latest notes")
        else:
            assert session.interrupt()
        released.set()
        result = await task
        if action == "steer":
            assert result.model_calls == 2
            assert not result.undelivered_steers
            assert "Use the latest notes" in model.requests[1].messages[-1].authored_text()
        else:
            assert result.stop_reason == "interrupted"
            store = ConversationStore(tmp_path / "agent_state/agents/coder/sessions/coder.db", read_only=True)
            [run] = store.list_runs(session.session_id)
            assert all("Unsent plugin instruction" not in m.authored_text() for m in run.messages)
            assert (await session.send("New question")).completed
            assert not any("Unsent plugin instruction" in m.authored_text() for m in model.requests[1].messages)
