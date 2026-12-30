"""Approval callers use the verified owner and tolerate scoped manager configurations."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest

from mindroom.agent_loop.model_loop import LoopState
from mindroom.agent_loop.spec import RunContext, UnstoredSession
from mindroom.agent_loop.tools import PlannedCall, ToolBatch
from mindroom.approval.response import plan_approval_calls
from mindroom.approval.tool_approval import evaluate_tool_approval
from mindroom.config.approval import ApprovalRuleConfig
from mindroom.config.runtime import validate_config_with_runtime
from mindroom.event_journal.approval_calls import ApprovalDecision
from mindroom.headless import _headless_mcp_scope
from mindroom.headless_runtime.approvals import InlineApprovals
from mindroom.mcp.config import MCPServerConfig
from mindroom.mcp.manager import MCPServerManager
from mindroom.mcp.toolkit import MindRoomMCPToolkit, mcp_server_manager_scope
from mindroom.tool_system.automation_approval import build_automation_approval_config
from mindroom.tool_system.plugins import config_plugins
from mindroom.tool_system.tool_function import ToolFunction, ToolGate
from tests.mcp.catalog_helpers import catalog_config, serve_annotated_tool, warm_catalog
from tests.runtime_fixture_helpers import test_runtime_paths

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.headless_runtime.approvals import HeadlessApprovalRequest


@pytest.mark.asyncio
@pytest.mark.parametrize("owner", ["mcp_demo", "local_tools"], ids=["actual-mcp", "non-mcp-collision"])
async def test_inline_and_paused_approvals_use_the_owner_with_reachable_server_subset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    owner: str,
) -> None:
    """Both planners honor the reachable MCP catalog, but never for a colliding local tool."""
    paths = test_runtime_paths(tmp_path)
    config = catalog_config(paths)
    config.mcp_servers["unreachable"] = MCPServerConfig(transport="stdio", command="unreachable")
    serve_annotated_tool(monkeypatch)
    tools = config_plugins(config, paths).tools
    asked: list[HeadlessApprovalRequest] = []

    def approve(request: HeadlessApprovalRequest) -> bool:
        asked.append(request)
        return True

    function = ToolFunction(
        name="demo_inspect",
        toolkit=owner,
        registered_toolkit=owner,
        description=None,
        parameters={},
        entrypoint=lambda: "unused",
        gate=ToolGate.POLICY,
    )
    requester = "@alice:example.org"
    state = Mock(spec=LoopState, run=RunContext(run_id="run", session=UnstoredSession("session"), user_id=requester))
    execution = function.planned_execution("call", {})
    batch = ToolBatch(calls=(PlannedCall(function=function, execution=execution),))
    approvals = InlineApprovals(
        config=config,
        paths=paths,
        tools=tools,
        handler=approve,
        timeout=None,
        interrupted=None,
    )
    async with _headless_mcp_scope(config, paths, frozenset({"code"}), tools) as manager:
        assert manager is not None
        assert not manager.is_configured_for(config)
        with mcp_server_manager_scope(manager):
            pause = await plan_approval_calls(
                ((execution, "code"),),
                config=config,
                runtime_paths=paths,
                requester_id=requester,
                toolkit_owners={("code", "demo_inspect"): owner},
                room_id=None,
                thread_id=None,
            )
            planned = await approvals.plan("code", state, batch)
    needs_human = owner != "mcp_demo"
    [call] = pause.calls
    assert call.decision is (None if needs_human else ApprovalDecision.APPROVED)
    assert call.human_approval_required is needs_human
    assert planned.planned[0].execution.requires_confirmation is False
    assert execution.human_approved is needs_human
    assert [(request.toolkit_name, request.requester) for request in asked] == (
        [(owner, requester)] if needs_human else []
    )


@pytest.mark.asyncio
async def test_approval_overlay_keeps_hints_but_changed_server_config_does_not(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The background script policy overlay keeps the hint only for an unchanged server definition."""
    paths = test_runtime_paths(tmp_path)
    config = catalog_config(paths)
    overlay = build_automation_approval_config(
        config,
        function_owners={"demo_inspect": frozenset({"mcp_demo"}), "calculate": frozenset({"calculator"})},
        preapproved_toolkits=frozenset({"calculator"}),
        never_preapprove_toolkits=frozenset(),
    )
    assert overlay.tool_approval.rules[-1] == ApprovalRuleConfig(match="calculate", action="auto_approve")
    manager = MCPServerManager(paths)
    await manager.sync_servers(config, discover=False)
    try:
        await warm_catalog(manager, monkeypatch)
        with mcp_server_manager_scope(manager):
            assert not (
                await evaluate_tool_approval(overlay, paths, "demo_inspect", {}, "code", None, toolkit_name="mcp_demo")
            )[0]
            overlay.mcp_servers = {"demo": config.mcp_servers["demo"].model_copy(update={"command": "different"})}
            assert (
                await evaluate_tool_approval(overlay, paths, "demo_inspect", {}, "code", None, toolkit_name="mcp_demo")
            )[0]
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(("filter_key", "allowed"), [("include_tools", True), ("exclude_tools", False)])
async def test_approval_and_toolkit_share_normalized_filters(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    filter_key: str,
    *,
    allowed: bool,
) -> None:
    """Whitespace-padded per-agent tool filters select the same tools at approval and construction."""
    paths = test_runtime_paths(tmp_path)
    payload = catalog_config(paths).model_dump(mode="json")
    payload["agents"]["code"]["tools"] = [{"mcp_demo": {filter_key: [" inspect "]}}]
    config = validate_config_with_runtime(payload, paths)
    manager = MCPServerManager(paths)
    await manager.sync_servers(config, discover=False)
    try:
        catalog, _ = await warm_catalog(manager, monkeypatch)
        toolkit = MindRoomMCPToolkit(server_id="demo", manager=manager, catalog=catalog, **{filter_key: [" inspect "]})
        assert ("demo_inspect" in toolkit.functions) is allowed
        with mcp_server_manager_scope(manager):
            required, _ = await evaluate_tool_approval(
                config,
                paths,
                "demo_inspect",
                {},
                "code",
                None,
                toolkit_name="mcp_demo",
            )
        assert required is not allowed
    finally:
        await manager.shutdown()
