"""Inline subagents honor plugin hooks and gates."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import pytest

from mindroom.approval.placement import scratch_approval_digest
from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.delegation.hooks import before_delegation
from mindroom.delegation.state import RUN_SUBAGENT
from mindroom.hooks.context import HookBindings, ToolAfterCallContext, ToolBeforeCallContext
from mindroom.hooks.decorators import hook
from mindroom.hooks.registry import HookRegistry
from mindroom.hooks.types import EVENT_TOOL_AFTER_CALL, EVENT_TOOL_BEFORE_CALL
from mindroom.tool_system.runtime_context import tool_runtime_context
from tests.delegation_helpers import (
    ScriptedAgents,
    _delegate_runtime_context,
    _runtime_paths,
    inline_delegation_config,
    respond,
)
from tests.fakes.scripted_model import ScriptedModel, answer, calls, tool_call
from tests.identity_helpers import entity_ids
from tests.test_delegation_approval_ownership import _job_stack
from tests.test_delegation_direct_audit import _identity
from tests.test_tool_hooks import _plugin

if TYPE_CHECKING:
    from pathlib import Path


def _leader_and_child(**config: object) -> Config:
    return inline_delegation_config(
        agents={
            "leader": AgentConfig(display_name="Leader", delegate_to=["child"]),
            "child": AgentConfig(display_name="Child", tools=["calculator"]),
        },
        **config,
    )


@pytest.mark.asyncio
async def test_member_subagent_hooks_keep_live_room_capabilities(tmp_path: Path) -> None:
    """A member's hook keeps the surrounding team's Matrix bindings under its own name."""
    observed: list[tuple[str, str | None, bool]] = []

    @hook(EVENT_TOOL_BEFORE_CALL)
    async def before(context: ToolBeforeCallContext) -> None:
        observed.append((context.agent_name, context.session_id, context.room_state_querier is room_state_querier))

    config = Config(agents={"leader": AgentConfig(display_name="Leader")})
    paths = _runtime_paths(tmp_path)
    identity = _identity()
    room_state_querier = AsyncMock()
    context = replace(
        _delegate_runtime_context(config, paths, execution_identity=identity),
        agent_name="coordinating_team",
        hooks=HookBindings(
            registry=HookRegistry.from_plugins([_plugin("member-policy", [before])]),
            room_state_querier=room_state_querier,
        ),
    )
    with tool_runtime_context(context):
        await before_delegation(
            execution_identity=identity,
            arguments={},
            tool_name=RUN_SUBAGENT,
            config=config,
            runtime_paths=paths,
        )
    assert observed == [("leader", identity.session_id, True)]


@pytest.mark.asyncio
async def test_a_delegated_child_s_calls_tell_their_hooks_the_chat_does_not_show_them(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A child's calls read as hidden, as its turn hides them, while its caller's reply shows the delegation call."""
    seen: list[tuple[str, str, bool]] = []

    @hook(EVENT_TOOL_BEFORE_CALL)
    async def before(context: ToolBeforeCallContext) -> None:
        seen.append((context.agent_name, context.tool_name, context.shown))

    config = _leader_and_child()
    paths = _runtime_paths(tmp_path)
    entity_ids(config, paths)
    identity = _identity()
    parent = ScriptedModel(
        [calls(tool_call("run_subagent", "delegate", agent_name="child", task="Add them")), answer("Parent done")],
    )
    child = ScriptedModel([calls(tool_call("calculate", "add", action="add", a=1, b=2)), answer("Child done")])
    ScriptedAgents({"child": child}, by_session={identity.session_id: parent}).install(monkeypatch)
    registry = HookRegistry.from_plugins([_plugin("call-mirror", [before])])

    answered = await respond(
        "leader",
        "Delegate",
        config=config,
        runtime_paths=paths,
        identity=identity,
        run_id="parent-run",
        hook_registry=registry,
    )

    # The reply shows its own delegation call and none of the child's.
    assert answered == "🔧 `run_subagent` [1]\n\nParent done"
    assert seen == [("leader", "run_subagent", True), ("child", "calculate", False)]


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["blocked", "approved", "revoked"])
async def test_a_delegation_job_has_one_before_and_after_hook_across_its_childs_approval(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    outcome: str,
) -> None:
    """The parent's hook pair surrounds the whole call, including any child approval wait."""
    observed: list[tuple[str, str, str | None]] = []
    after_calls: list[ToolAfterCallContext] = []

    @hook(EVENT_TOOL_BEFORE_CALL, agents=["leader"])
    async def before(context: ToolBeforeCallContext) -> None:
        observed.append(("before", context.tool_name, context.session_id))
        context.arguments["task"] = "Not the original task"
        if outcome == "blocked":
            context.decline("Subagents disabled by plugin")

    @hook(EVENT_TOOL_AFTER_CALL, agents=["leader"])
    async def after(context: ToolAfterCallContext) -> None:
        observed.append(("after", context.tool_name, context.session_id))
        after_calls.append(context)

    paths, identity = _runtime_paths(tmp_path), _identity()
    config = _leader_and_child(tool_approval={"rules": [{"match": "calculate", "action": "require_approval"}]})
    config.background_tool_jobs.enabled = True
    entity_ids(config, paths)
    parent = ScriptedModel(
        [
            calls(tool_call("run_subagent", "delegate", agent_name="child", task="Original task")),
            answer("Done"),
        ],
    )
    child = ScriptedModel([calls(tool_call("calculate", "add", action="add", a=1, b=2)), answer("Child done")])
    ScriptedAgents({"leader": parent, "child": child}).install(monkeypatch)
    registry = HookRegistry.from_plugins([_plugin("subagent-lifecycle", [before, after])])
    async with _job_stack(config, paths, monkeypatch, owner=identity) as jobs, asyncio.TaskGroup() as tasks:
        reply = tasks.create_task(
            respond(
                "leader",
                "Delegate",
                config=config,
                runtime_paths=paths,
                identity=identity,
                hook_registry=registry,
            ),
        )
        if outcome != "blocked":
            _, card = await jobs.next_card()
            assert observed == [("before", "run_subagent", identity.session_id)]
            assert card.invoking_agent == "child"
            assert card.call.tool_call_id.endswith(":add")
            arguments = {"action": "add", "a": 1, "b": 2}
            digest = scratch_approval_digest("calculate", arguments, paths, toolkit_name="calculator")
            assert await jobs.manager.background_approval_matches(card.call.owner_id, card.call.tool_call_id, digest)
            assert any("Original task" in str(msg.content) for msg in child.requests[0].messages if msg.role == "user")
            if outcome == "revoked":
                config.agents["leader"].delegate_to = []
            await jobs.decide(card)
        await asyncio.wait_for(reply, 10)
    assert observed == [(phase, "run_subagent", identity.session_id) for phase in ("before", "after")]
    [settled] = after_calls
    assert settled.arguments["task"] == "Original task"
    assert settled.blocked is (outcome == "blocked")
    [result] = [msg for msg in parent.requests[-1].messages if msg.role == "tool"]
    if outcome == "blocked":
        assert "TOOL CALL DECLINED" in str(settled.result)
        assert (result.tool_call_id, result.content, result.tool_call_error) == ("delegate", settled.result, True)
        assert not child.requests
    elif outcome == "approved":
        assert "Child done" in str(settled.result)
        assert len(child.requests) == 2
    else:
        assert "Cannot delegate" in str(result.content)
        assert len(child.requests) == 1
