"""Native subagents preserve plugin gates across durable approval pauses."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import pytest

from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.delegation.hooks import before_delegation
from mindroom.delegation.state import RUN_SUBAGENT
from mindroom.hooks.context import HookBindings, ToolBeforeCallContext
from mindroom.hooks.decorators import hook
from mindroom.hooks.registry import HookRegistry
from mindroom.hooks.types import EVENT_TOOL_BEFORE_CALL
from mindroom.tool_system.runtime_context import tool_runtime_context
from tests.delegation_helpers import (
    ScriptedAgents,
    _delegate_runtime_context,
    _runtime_paths,
    native_delegation_config,
    respond,
)
from tests.fakes.scripted_model import ScriptedModel, answer, calls, tool_call
from tests.identity_helpers import entity_ids
from tests.test_delegation_direct_audit import _identity
from tests.test_tool_hooks import _plugin

if TYPE_CHECKING:
    from pathlib import Path


def _leader_and_child(**config: object) -> Config:
    return native_delegation_config(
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
