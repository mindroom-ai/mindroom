"""Invocation-local tools and hooks use the same authority as configured tools."""

from __future__ import annotations

import asyncio
import re
import weakref
from datetime import date
from functools import wraps
from typing import TYPE_CHECKING

import pytest

from mindroom import logging_config
from mindroom.constants import resolve_runtime_paths
from mindroom.headless import HeadlessConfigError, run_turn, run_workflow, validate_config
from mindroom.hooks.decorators import hook
from mindroom.shell.supervisor import background_script_supervision_supported
from mindroom.tool_system import plugins
from mindroom.tool_system.agent_tools import resolve_agent_tools
from mindroom.tool_system.authoring import Toolkit
from mindroom.tool_system.context_scope import current_call
from mindroom.tool_system.runtime_context import current_execution_identity, live_plugins
from mindroom.tool_system.toolkits import configure_toolkit_functions
from mindroom.workflow_runs.models import WorkflowRunState
from tests.minimal_agent_fixtures import ScriptedProvider, offered_tools
from tests.test_headless import _last_tool_result
from tests.test_headless_mcp_minimal import _cli, _config
from tests.test_headless_plugins import _plugin

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from mindroom.hooks.context import (
        ToolAfterCallContext,
        ToolBeforeCallContext,
        ToolResultTransformContext,
    )
    from mindroom.llm.provider import ModelRequest, StreamEvent


@pytest.fixture(autouse=True)
def _restore_logging(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(logging_config, "_library_logging", False)


def test_configured_hook_snapshots_are_interned_only_while_live(tmp_path: Path) -> None:
    """The cache keys only loaded roots and compilation inputs and releases unused snapshots."""
    source = _plugin(tmp_path / "config" / "greet")
    paths = resolve_runtime_paths(config_path=source.parent.parent / "config.yaml", storage_path=tmp_path / "state")
    config = validate_config(_config(), agent="coder", storage=paths.storage_root)
    generation = plugins.PluginGeneration()
    for index in range(3):
        elsewhere = resolve_runtime_paths(config_path=tmp_path / str(index) / "config.yaml")
        assert (
            plugins.ConfigPlugins.of(generation, config, elsewhere).hooks
            is plugins.ConfigPlugins.of(
                generation,
                config,
                paths,
            ).hooks
        )
    assert not generation._hooks

    def configured(
        path: str,
        *,
        greeting: str = "one",
        priority: int = 20,
        alternate: bool = False,
    ) -> plugins.ConfigPlugins:
        other = resolve_runtime_paths(
            config_path=(tmp_path / "other" / "config.yaml") if alternate else paths.config_path,
            storage_path=tmp_path / f"{greeting}-{priority}-{alternate}",
        )
        raw = _config()
        raw["plugins"] = [
            {"path": path, "settings": {"greeting": greeting}, "hooks": {"decorate": {"priority": priority}}},
        ]
        loaded = validate_config(raw, agent="coder", storage=other.storage_root, config_dir=other.config_dir)
        return plugins.load_headless_plugins(loaded, other)

    first = configured("./greet")
    absolute = configured(str(source.parent), alternate=True)
    settings = configured("./greet", greeting="two")
    overrides = configured("./greet", priority=99)
    assert first.generation is absolute.generation is settings.generation is overrides.generation
    assert first.hooks is absolute.hooks
    assert len({id(first.hooks), id(settings.hooks), id(overrides.hooks)}) == 3
    assert len(first.generation._hooks) == 3
    expired = weakref.ref(settings.hooks)
    del settings
    assert expired() is None
    assert len(first.generation._hooks) == 2


def test_hook_snapshots_preserve_nested_python_settings_types(tmp_path: Path) -> None:
    """A date and its ISO string compile into hooks with their original settings."""
    source = _plugin(tmp_path / "greet")
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "state")
    cutoff = date(2026, 12, 4)
    config = _config()

    def configured(value: date | str) -> plugins.ConfigPlugins:
        config["plugins"] = [{"path": str(source.parent), "settings": {"schedule": [{"cutoff": value}]}}]
        validated = validate_config(config, agent="coder", storage=paths.storage_root, config_dir=paths.config_dir)
        return plugins.load_headless_plugins(validated, paths)

    typed = configured(cutoff)
    text = configured(cutoff.isoformat())
    assert typed.generation is text.generation
    assert typed.hooks is not text.hooks
    (typed_hook,) = typed.hooks.hooks_for("tool:result_transform")
    (text_hook,) = text.hooks.hooks_for("tool:result_transform")
    assert typed_hook.settings["schedule"][0]["cutoff"] == cutoff
    assert text_hook.settings["schedule"][0]["cutoff"] == cutoff.isoformat()


def test_borrowed_toolkit_name_cannot_alias_a_configured_tool(tmp_path: Path) -> None:
    """A toolkit alias must not slip past the filters on its canonical name."""
    config = _config()
    config["agents"]["coder"]["tools"] = [{"file": {"include_tools": ["workspace_read"]}}]
    borrowed = _workspace_toolkit("borrowed", "coder", name="file")
    with pytest.raises(HeadlessConfigError, match="'file' is an alias for 'filesystem'"):
        validate_config(config, agent="coder", storage=tmp_path, toolkits=[borrowed])


def _workspace_toolkit(label: str, agent: str, *, name: str = "workspace_api", include_writer: bool = True) -> Toolkit:
    async def workspace_read() -> str:
        """Read the workspace label."""
        call, identity = current_call(), current_execution_identity()
        assert call is not None
        assert call.call_id
        assert call.toolkit == name
        assert identity is not None
        assert identity.channel == "headless"
        assert identity.agent_name == agent
        assert identity.requester_id == "@alice:localhost"
        return f"{label}:{identity.agent_name}"

    async def workspace_write() -> str:
        """Write the workspace label."""
        pytest.fail("a filtered function was called")

    return Toolkit(name=name, tools=[workspace_read, workspace_write] if include_writer else [workspace_read])


def test_an_explicit_toolkit_entry_requires_a_grant_for_that_agent(tmp_path: Path) -> None:
    """A grant to the lead does not satisfy a helper's explicit toolkit entry."""
    config = _config(delegate_to=["helper"])
    config["agents"]["helper"] = {"display_name": "Helper", "tools": ["workspace_api"]}
    grants = {"coder": [_workspace_toolkit("lead", "coder")]}

    with pytest.raises(HeadlessConfigError, match=r"agents\.helper\.tools:.*'workspace_api' is not granted"):
        validate_config(config, agent="coder", storage=tmp_path, toolkits=grants)

    del config["agents"]["helper"]["tools"]
    config["defaults"]["tools"] = ["workspace_api"]
    validate_config(config, agent="coder", storage=tmp_path, toolkits=grants)


@pytest.mark.asyncio
@pytest.mark.parametrize("minimal", [False, True], ids=["standard", "minimal"])
async def test_shared_exclusions_keep_the_narrower_toolkit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    minimal: bool,
) -> None:
    """A shared exclusion is a no-op when that agent's instance does not have the function."""
    config = _config("shell")
    config["defaults"]["tools"] = [{"workspace_api": {"exclude_tools": ["workspace_write"]}}]
    config["agents"]["other"] = {"display_name": "Other"}
    broad = _workspace_toolkit("other", "other")
    narrow = _workspace_toolkit("read-only", "coder", include_writer=False)
    call = ("bash", {"command": _cli("workspace_api.workspace_read")}) if minimal else ("workspace_read", {})
    provider = ScriptedProvider([[call]])
    provider.install(monkeypatch)
    result = await run_turn(
        config,
        agent="coder",
        prompt="Read the label",
        storage=tmp_path,
        toolkits={"coder": [narrow], "other": [broad]},
        minimal=minimal,
    )
    assert result.completed
    assert "read-only:coder" in _last_tool_result(provider.requests[1])


@pytest.mark.parametrize("minimal", [False, True], ids=["standard", "minimal"])
def test_shared_allowlist_must_match_each_agents_toolkit(tmp_path: Path, *, minimal: bool) -> None:
    """A shared include cannot grant a function that only another agent's instance has."""
    config = _config("shell")
    config["defaults"]["tools"] = [{"workspace_api": {"include_tools": ["workspace_read", "workspace_write"]}}]
    config["agents"]["reviewer"] = {"display_name": "Reviewer"}
    grants = {
        "coder": [_workspace_toolkit("read-only", "coder", include_writer=False)],
        "reviewer": [_workspace_toolkit("read-write", "reviewer")],
    }
    with pytest.raises(HeadlessConfigError, match=r"agent 'coder'.*Included tool\(s\).*workspace_write"):
        validate_config(config, agent="coder", storage=tmp_path, toolkits=grants, minimal=minimal)

    config["agents"]["coder"]["tools"].append({"workspace_api": {"include_tools": ["workspace_read"]}})
    validate_config(config, agent="coder", storage=tmp_path, toolkits=grants, minimal=minimal)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["standard", "minimal", "code_mode", "self-copy"])
async def test_the_turn_offers_borrowed_functions_through_its_normal_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    """Both authored filters and a self-copy persona narrow the same borrowed grant."""
    config = _config("shell", "code_mode", delegate_to=["coder"])
    config["agents"]["other"] = {"display_name": "Other"}
    config["defaults"]["tools"] = ["workspace_api"]
    steps = [[("workspace_read", {})]]
    if mode == "minimal":
        steps = [[("bash", {"command": _cli("workspace_api.workspace_read")})]]
    elif mode == "code_mode":
        config["agents"]["coder"]["tools"].append(
            {"workspace_api": {"defer": "code_mode", "include_tools": ["workspace_read"]}},
        )
        steps = [[("code_mode", {"code": "tool('workspace_api.workspace_read')"})]]
    elif mode == "self-copy":
        steps.insert(
            0,
            [
                (
                    "run_subagent",
                    {"task": "Read", "system_prompt": "Read only.", "tools": ["workspace_api.workspace_read"]},
                ),
            ],
        )
    else:
        config["agents"]["coder"]["tools"].append({"workspace_api": {"exclude_tools": ["workspace_write"]}})
    provider = ScriptedProvider(steps)
    provider.install(monkeypatch)
    toolkit = _workspace_toolkit("borrowed", "coder")
    configure_toolkit_functions(toolkit, offered=["workspace_read", "workspace_write"])
    finishing = toolkit.function_finishing
    seen: list[tuple[ToolBeforeCallContext, bool]] = []

    @hook("tool:before_call", agents=["coder"])
    async def remember(ctx: ToolBeforeCallContext) -> None:
        if ctx.tool_name == "workspace_read":
            # A derived config in this authority must still resolve the same local surface.
            derived = live_plugins(ctx.config.model_copy(), ctx.runtime_paths)
            assert derived.tools.local_toolkits["coder"][toolkit.name] is toolkit
            assert derived.hooks.has_hooks("tool:before_call")
            assert toolkit.name not in resolve_agent_tools(ctx.config, "other", derived.tools).tool_names
            seen.append((ctx, ctx.is_active()))

    validate_config(
        config,
        agent="coder",
        storage=tmp_path,
        toolkits=[toolkit],
        hooks=[remember],
        minimal=mode == "minimal",
    )
    assert not seen
    result = await run_turn(
        config,
        agent="coder",
        prompt="go",
        storage=tmp_path,
        toolkits=[toolkit],
        hooks=[remember],
        minimal=mode == "minimal",
    )
    assert result.completed
    reply_index = 2 if mode == "self-copy" else 1
    reply = _last_tool_result(provider.requests[reply_index])
    assert "borrowed:coder" in reply, reply
    if mode != "minimal":
        assert "workspace_write" not in offered_tools(provider.requests[reply_index - 1])
    [(ctx, active)] = seen
    assert active
    assert not ctx.is_active()
    assert toolkit.function_finishing is finishing
    assert toolkit.tool_construction is None


class _ContinueProvider(ScriptedProvider):
    async def stream(self, request: ModelRequest) -> AsyncIterator[StreamEvent]:
        if len(self.requests) == 4:
            subagent_id = re.search(r"Subagent ID: (\w+)", _last_tool_result(request))
            assert subagent_id is not None
            self.steps.insert(0, [("continue_subagent", {"subagent_id": subagent_id[1], "message": "Read again"})])
        async for event in super().stream(request):
            yield event


@pytest.mark.asyncio
async def test_same_toolkit_name_binds_to_the_granted_agent_on_delegation_and_continue(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A follow-up still calls the child's instance, not the lead's instance with the same name."""
    config = _config(delegate_to=["helper"])
    config["agents"]["helper"] = {"display_name": "Helper"}
    read = [("workspace_read", {})]
    provider = _ContinueProvider(
        [read, [("run_subagent", {"agent_name": "helper", "task": "Read"})], read, "child done", read],
    )
    provider.install(monkeypatch)
    result = await run_turn(
        config,
        agent="coder",
        prompt="go",
        storage=tmp_path,
        toolkits={"coder": [_workspace_toolkit("lead", "coder")], "helper": [_workspace_toolkit("child", "helper")]},
    )
    assert result.completed
    assert [_last_tool_result(provider.requests[i]) for i in (1, 3, 6)] == [
        "lead:coder",
        "child:helper",
        "child:helper",
    ]


@pytest.mark.asyncio
async def test_overlapping_turn_and_cancellation_do_not_share_grants_or_hook_lifetimes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A sibling turn cannot use this turn's callbacks or end its retained hook context."""
    config = _config()
    published = plugins._PUBLISHED
    entered, hold = asyncio.Event(), asyncio.Event()
    seen: list[tuple[ToolBeforeCallContext, bool]] = []

    @hook("tool:before_call")
    async def remember(ctx: ToolBeforeCallContext) -> None:
        seen.append((ctx, ctx.is_active()))

    async def workspace_read() -> str:
        """Wait for cancellation."""
        entered.set()
        await hold.wait()
        return "first"

    provider = ScriptedProvider([[("workspace_read", {})], [("workspace_read", {})]])
    provider.install(monkeypatch)
    task = asyncio.create_task(
        run_turn(
            config,
            agent="coder",
            prompt="first",
            storage=tmp_path,
            toolkits=[Toolkit(name="workspace_api", tools=[workspace_read])],
            hooks=[remember],
        ),
    )
    try:
        await asyncio.wait_for(entered.wait(), timeout=10)
        result = await run_turn(
            config,
            agent="coder",
            prompt="second",
            storage=tmp_path,
            toolkits=[_workspace_toolkit("other", "coder")],
        )
        assert result.completed
        assert _last_tool_result(provider.requests[-1]) == "other:coder"
        [(ctx, active)] = seen
        assert active
        assert ctx.is_active()
        assert plugins._PUBLISHED is published
        assert not published._hooks
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert not ctx.is_active()


@pytest.mark.asyncio
@pytest.mark.skipif(not background_script_supervision_supported(), reason="Requires process supervision.")
async def test_workflow_direct_tools_and_agent_nodes_share_the_detached_grants(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Direct broker calls use the owner's instance, while a minimal node uses its own."""
    monkeypatch.setenv("MINDROOM_SANDBOX_EXECUTION_MODE", "local")
    config = _config("workflow", "shell", delegate_to=["helper"])
    config["agents"]["helper"] = {"display_name": "Helper", "tools": ["shell"]}
    toolkits = {"coder": [_workspace_toolkit("owner", "coder")], "helper": [_workspace_toolkit("node", "helper")]}
    provider = ScriptedProvider([[("bash", {"command": _cli("workspace_api.workspace_read")})]])
    provider.install(monkeypatch)
    seen: list[tuple[ToolAfterCallContext, bool]] = []

    @hook("tool:after_call", agents=["helper"])
    async def record_node(ctx: ToolAfterCallContext) -> None:
        if ctx.tool_name == "workspace_read":
            seen.append((ctx, ctx.is_active()))

    @hook("tool:result_transform", agents=["coder"])
    async def transform(ctx: ToolResultTransformContext) -> str | None:
        return f"direct:{ctx.result}" if ctx.tool_name == "workspace_read" else None

    validate_config(config, agent="coder", storage=tmp_path, toolkits=toolkits, workflow=True)
    result = await run_workflow(
        config,
        agent="coder",
        storage=tmp_path,
        toolkits=toolkits,
        hooks=[record_node, transform],
        source="""\
from mindroom.workflow import agent, tool

def main(args):
    return [tool('workspace_api', 'workspace_read'), agent('Read', agent_name='helper', minimal=True)]
""",
    )
    assert result.state == WorkflowRunState.COMPLETED, result.error
    assert result.result == ["direct:owner:coder", "done"]
    assert "node:helper" in _last_tool_result(provider.requests[1])
    [(ctx, active)] = seen
    assert active
    assert not ctx.is_active()


@pytest.mark.asyncio
async def test_invalid_extensions_fail_before_connecting_or_running_callbacks(tmp_path: Path) -> None:
    """Reject bad grants and callback registrations without invoking user code."""

    class Connected(Toolkit):
        requires_connect = True

        def connect(self) -> None:
            pytest.fail("validation connected a borrowed toolkit")

    @hook("tool:before_call")
    async def registered(_ctx: ToolBeforeCallContext) -> None:
        pytest.fail("validation ran a hook")

    @wraps(registered)
    def sync_callback(_ctx: ToolBeforeCallContext) -> None:
        pytest.fail("validation ran a hook")

    async def undecorated(_ctx: ToolBeforeCallContext) -> None:
        pytest.fail("validation ran a hook")

    config = _config("shell", worker_tools=["workspace_api"])
    config["teams"] = {"crew": {"display_name": "Crew", "role": "Work together", "agents": ["coder"]}}
    config["mcp_servers"] = {"disabled": {"enabled": False, "transport": "stdio", "command": "unused"}}
    reserved = _workspace_toolkit("borrowed", "coder", name="agent")
    for options, message in [
        ({"toolkits": [Connected()]}, "requires_connect"),
        ({"toolkits": {"unknown": [Toolkit()]}}, "unknown agent or team"),
        ({"toolkits": {"crew": []}}, "unknown agent or team"),
        ({"toolkits": [object()]}, "must be Toolkit instances"),
        ({"toolkits": [Toolkit(name="")]}, "valid tool name"),
        ({"toolkits": [Toolkit(), Toolkit()]}, "Duplicate in-process toolkit"),
        ({"toolkits": [Toolkit(name="filesystem")]}, "conflicts"),
        ({"toolkits": [Toolkit(name="mcp_disabled")]}, "conflicts"),
        ({"toolkits": [reserved], "minimal": True}, "'agent' conflicts"),
        ({"toolkits": [Toolkit(name="workspace_api")]}, "in a worker"),
        ({"hooks": [undecorated]}, "async callbacks decorated"),
        ({"hooks": [sync_callback]}, "async callbacks decorated"),
        ({"hooks": [registered, registered]}, "Duplicate in-process hook"),
    ]:
        with pytest.raises(HeadlessConfigError, match=message):
            validate_config(config, agent="coder", storage=tmp_path, **options)
    for toolkit, message in [(Connected(), "requires_connect"), (reserved, "'agent' conflicts")]:
        with pytest.raises(HeadlessConfigError, match=message):
            await run_turn(config, agent="coder", prompt="go", storage=tmp_path, toolkits=[toolkit], minimal=True)
