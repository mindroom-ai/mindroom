"""Trust-zone enforcement where an agent selects, invokes, and routes tools."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock

import pytest

from mindroom.ai_policy import AIPolicyError, agent_ai_policy_scope, team_ai_policy_scope
from mindroom.approval.tool_approval import BackgroundScriptToolOrigin, ToolApprovalDecision
from mindroom.config.ai_policy import AIPolicyConfig
from mindroom.config.main import Config
from mindroom.hooks.context import HookBindings
from mindroom.message_target import MessageTarget
from mindroom.tool_system.agent_tools import resolve_agent_tools
from mindroom.tool_system.invocation import ToolCall, ToolCallContext
from mindroom.tool_system.metadata import get_tool_by_name
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.sandbox_proxy import runner_config_snapshot
from mindroom.tool_system.tool_function import ToolFunction
from mindroom.tool_system.tool_hooks import build_tool_hook_middleware
from mindroom.tool_system.worker_routing import resolve_worker_target
from tests.authorization_helpers import make_test_tool_runtime_context
from tests.runtime_fixture_helpers import test_runtime_paths

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.asyncio
@pytest.mark.parametrize("reload_stage", ["before_call", "during_approval"])
@pytest.mark.parametrize("tightened", ["agent", "caller"])
async def test_agent_cap_filters_ai_tool_and_revokes_a_retained_call(
    tmp_path: Path,
    tightened: str,
    reload_stage: str,
) -> None:
    """A retained remote tool cannot send after the child or delegating caller tightens its live zone."""
    runtime_paths = test_runtime_paths(tmp_path)
    config = Config.model_validate(
        {
            "agents": {
                "agent": {"display_name": "Agent", "tools": ["jina", "duckduckgo"]},
                "caller": {"display_name": "Caller"},
            },
            "ai_policy": {"default": ["local", "remote"], "tool_tags": {"jina": ["remote"]}},
        },
    )
    live = config
    reloaded = config.model_copy(deep=True)
    reloaded.agents[tightened].allow_ai_tags = ["local"]
    tools = builtin_tool_registry()
    context = make_test_tool_runtime_context(
        agent_name="agent",
        target=MessageTarget.resolve("!room:localhost", None, "$event"),
        requester_id="@user:localhost",
        client=Mock(),
        config=config,
        config_provider=lambda: live,
        runtime_paths=runtime_paths,
        conversation_reader=Mock(),
        relations=Mock(),
    )
    entrypoint = AsyncMock(return_value="sent")
    function = ToolFunction(
        name="jina",
        registered_toolkit="jina",
        description=None,
        parameters={},
        entrypoint=entrypoint,
    )
    call = ToolCall(
        function=function,
        arguments={},
        context=ToolCallContext(run_id="run", session_id="session", user_id=None),
    )

    async def approve(
        _origin: BackgroundScriptToolOrigin,
        _tool_name: str,
        _arguments: dict[str, object],
    ) -> ToolApprovalDecision:
        nonlocal live
        live = reloaded
        return ToolApprovalDecision(approved=True)

    origin = BackgroundScriptToolOrigin("run", "call", context.requester_id, "jina", "jina")
    middleware = build_tool_hook_middleware(HookBindings(), config, runtime_paths, origin, approve)
    assert "jina" in resolve_agent_tools(config, "agent", tools).tool_names
    with team_ai_policy_scope(config, ("caller", "agent")), tool_runtime_context(context):
        if reload_stage == "before_call":
            live = reloaded
        with pytest.raises(AIPolicyError, match=r"tools\.jina is blocked"):
            await middleware(call, entrypoint)
    if tightened == "agent":
        with tool_runtime_context(context), pytest.raises(AIPolicyError, match=r"tools\.jina is blocked"):
            get_tool_by_name(
                "jina",
                runtime_paths,
                tools=tools,
                runtime_config=config,
                worker_target=resolve_worker_target(None, "agent", None),
            )
    entrypoint.assert_not_awaited()
    if tightened == "agent":
        allowed = resolve_agent_tools(live, "agent", tools).tool_names
        assert "jina" not in allowed
        assert "duckduckgo" in allowed


@pytest.mark.parametrize("backend", ["static_runner", "docker"])
def test_worker_snapshot_materializes_the_agent_cap(tmp_path: Path, backend: str) -> None:
    """A worker need not have the primary's in-process scope or a global policy to enforce its agent cap."""
    paths = replace(test_runtime_paths(tmp_path), process_env={"MINDROOM_WORKER_BACKEND": backend})
    config = Config.model_validate({"agents": {"agent": {"display_name": "Agent", "allow_ai_tags": ["local"]}}})
    with agent_ai_policy_scope(config, "agent"):
        snapshot = runner_config_snapshot(paths, config)
    assert snapshot is not None
    assert AIPolicyConfig.model_validate(snapshot["ai_policy"]) == AIPolicyConfig(default=["local"])
    assert config.ai_policy is None
