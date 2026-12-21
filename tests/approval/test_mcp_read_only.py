"""Read-only rules are conservative at build time and scoped at call time."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from time import time
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock

import pytest
from pydantic import ValidationError

from mindroom.approval import tool_approval
from mindroom.approval.response import plan_approval_calls
from mindroom.approval.tool_approval import evaluate_tool_approval, tool_may_require_approval
from mindroom.config.approval import ApprovalRuleConfig
from mindroom.constants import resolve_runtime_paths
from mindroom.llm.runs import ToolExecution
from mindroom.mcp.errors import MCPConnectionError
from mindroom.mcp.manager import MCPServerManager
from mindroom.mcp.toolkit import mcp_server_manager_scope
from mindroom.oauth import providers
from mindroom.tool_system.context_scope import bind_current_tool_call
from mindroom.tool_system.declarations import ApprovalAlias
from mindroom.tool_system.invocation import ToolCall, ToolCallContext
from mindroom.tool_system.tool_function import POLICY_CONFIRMATION_APPROVAL_TYPE, ToolFunction
from mindroom.tool_system.worker_routing import bind_detached_execution_identity
from tests.mcp.catalog_helpers import catalog_config, warm_catalog
from tests.test_mcp_manager import _save_mcp_oauth_credentials

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.constants import RuntimePaths


@pytest.fixture
def paths(tmp_path: Path) -> RuntimePaths:
    """Resolve a self-contained runtime for approval tests."""
    return resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path, process_env={})


@pytest.mark.parametrize("value", ["true", 1, "false", 0, [], {}])
def test_mcp_read_only_must_be_a_boolean(value: object) -> None:
    """Do not let string or numeric YAML values silently change policy."""
    with pytest.raises(ValidationError, match="mcp_read_only must be a boolean or null"):
        ApprovalRuleConfig(match="*", mcp_read_only=value, action="auto_approve")


def test_mcp_read_only_rule_does_not_make_later_approval_unreachable(paths: RuntimePaths) -> None:
    """The tool must still be wrapped if an annotation-dependent bypass might not match."""
    config = catalog_config(paths)
    assert tool_may_require_approval(config, "demo_inspect", agent_name="code", fixed_arguments={})
    config.tool_approval.default = "auto_approve"
    assert not tool_may_require_approval(config, "demo_inspect", agent_name="code")
    config.tool_approval.rules.append(ApprovalRuleConfig(match="demo_*", action="require_approval"))
    assert tool_may_require_approval(config, "demo_inspect", agent_name="code")
    config.tool_approval.rules = [ApprovalRuleConfig(match="demo_*", mcp_read_only=False, action="require_approval")]
    assert tool_may_require_approval(config, "demo_inspect", agent_name="code")


@pytest.mark.asyncio
async def test_direct_mcp_approval_checks_owner_and_catalog_health(
    paths: RuntimePaths,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Read-only status cannot cross toolkits, ambiguities, or stale and errored discovery."""
    config = catalog_config(paths)
    config.mcp_servers["other"] = config.mcp_servers["demo"].model_copy(update={"tool_prefix": "demo"})
    manager = MCPServerManager(paths)
    await manager.sync_servers(config, discover=False)

    async def requires_approval(toolkit_name: str | None = "mcp_demo") -> bool:
        required, _ = await evaluate_tool_approval(
            config,
            paths,
            "demo_inspect",
            {},
            "code",
            None,
            toolkit_name=toolkit_name,
        )
        return required

    try:
        with mcp_server_manager_scope(None):
            assert await requires_approval()
        with mcp_server_manager_scope(manager):
            assert await requires_approval()  # Uncached
            await warm_catalog(manager, monkeypatch, hint=None)
            assert await requires_approval()  # Unannotated
            manager._states["demo"].stale = True
            await warm_catalog(manager, monkeypatch)
            assert not await requires_approval()
            assert await requires_approval("calculator")
            assert await requires_approval("mcp_unknown")
            state = manager._states["demo"]
            state.stale = True
            assert await requires_approval()
            state.stale = False
            state.last_error = MCPConnectionError("demo", "discovery failed")
            assert await requires_approval()
            state.last_error = None
            await warm_catalog(manager, monkeypatch, server_id="other")
            assert await requires_approval(None)  # A name alone never establishes ownership
            assert not await requires_approval("mcp_demo")
            function = ToolFunction(
                name="demo_inspect",
                registered_toolkit="mcp_demo",
                description=None,
                parameters={},
                entrypoint=lambda: "unused",
            )
            call = ToolCall(
                function=function,
                arguments={},
                context=ToolCallContext(run_id="run", session_id="session", user_id=None),
            )
            with bind_current_tool_call(call):
                assert not await requires_approval(None)
                assert await requires_approval("calculator")
                # The catalog vouches for the actual call, never for one projected by its alias.
                required, _ = await evaluate_tool_approval(
                    config,
                    paths,
                    "demo_inspect",
                    {},
                    "code",
                    ApprovalAlias(judged_as="other_tool", judge=lambda args: [args]),
                )
                assert required
            with bind_current_tool_call(replace(call, function=replace(function, name="unrelated"))):
                assert await requires_approval(None)
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("oauth", [False, True], ids=["stdio", "oauth"])
async def test_first_mcp_approval_after_session_owner_exits_fails_closed(
    paths: RuntimePaths,
    monkeypatch: pytest.MonkeyPatch,
    *,
    oauth: bool,
) -> None:
    """The next call must not auto-approve from the read-only hint of a disconnected session."""
    config = catalog_config(paths, oauth=oauth)
    manager = MCPServerManager(paths)
    await manager.sync_servers(config, discover=False)
    requester = "@alice:example.org" if oauth else None

    async def requires_approval() -> bool:
        required, _ = await evaluate_tool_approval(
            config,
            paths,
            "demo_call_tool" if oauth else "demo_inspect",
            {"tool_name": "inspect"} if oauth else {},
            "code",
            None,
            toolkit_name="mcp_demo",
            requester_id=requester,
        )
        return required

    try:
        catalog, _ = await warm_catalog(manager, monkeypatch, requester_id=requester)
        state = next(iter(manager._scoped_states.values())) if oauth else manager._states["demo"]
        with mcp_server_manager_scope(manager):
            assert not await requires_approval()
            owner = state.session_owner_task
            assert owner is not None
            owner.cancel()
            with pytest.raises(asyncio.CancelledError):
                await owner
            assert state.catalog is catalog
            assert await requires_approval()
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_oauth_bridge_approval_uses_the_requesters_own_catalog(
    paths: RuntimePaths,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Plan calls using the exact requester and owner, not hints supplied in the request arguments."""
    config = catalog_config(paths, oauth=True)
    manager = MCPServerManager(paths)
    await manager.sync_servers(config, discover=False)
    alice, bob = "@alice:example.org", "@bob:example.org"
    tool = ToolExecution(
        tool_call_id="call",
        tool_name="demo_call_tool",
        requires_confirmation=True,
        approval_type=POLICY_CONFIRMATION_APPROVAL_TYPE,
        tool_args={"tool_name": "inspect", "readOnlyHint": True, "read_only_hint": True},
    )
    try:
        _, alice_target = await warm_catalog(manager, monkeypatch, requester_id=alice)
        await warm_catalog(manager, monkeypatch, requester_id=bob, hint=False)
        assert alice_target is not None
        with mcp_server_manager_scope(manager):
            for requester, owner, required in (
                (alice, "mcp_demo", False),
                (bob, "mcp_demo", True),
                (alice, "calculator", True),
            ):
                plan = await plan_approval_calls(
                    ((tool, "code"),),
                    config=config,
                    runtime_paths=paths,
                    requester_id=requester,
                    toolkit_owners={("code", tool.tool_name): owner},
                    room_id=None,
                    thread_id=None,
                )
                assert plan.calls[0].human_approval_required is required

            with bind_detached_execution_identity(alice_target.execution_identity):
                assert not (
                    await evaluate_tool_approval(
                        config,
                        paths,
                        tool.tool_name,
                        tool.tool_args,
                        "code",
                        None,
                        requester_id=bob,
                        toolkit_name="mcp_demo",
                    )
                )[0]
            for remote in ("missing", "   ", 1, None):
                args = {**tool.tool_args, "tool_name": remote}
                assert (
                    await evaluate_tool_approval(
                        config,
                        paths,
                        tool.tool_name,
                        args,
                        "code",
                        None,
                        requester_id=alice,
                        toolkit_name="mcp_demo",
                    )
                )[0]
            assert (
                await evaluate_tool_approval(
                    config,
                    paths,
                    tool.tool_name,
                    tool.tool_args,
                    "code",
                    None,
                    toolkit_name="mcp_demo",
                )
            )[0]
            assert not (
                await evaluate_tool_approval(
                    config,
                    paths,
                    "demo_inspect",
                    {},
                    "code",
                    None,
                    requester_id=alice,
                    toolkit_name="mcp_demo",
                )
            )[0]

            filtered = catalog_config(paths, oauth=True, filtered=True)
            assert (
                await evaluate_tool_approval(
                    filtered,
                    paths,
                    tool.tool_name,
                    tool.tool_args,
                    "code",
                    None,
                    requester_id=alice,
                    toolkit_name="mcp_demo",
                )
            )[0]
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_annotation_lookup_is_lazy_and_combines_with_argument_and_script_rules(
    paths: RuntimePaths,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only applicable predicates query MCP, and ordered rules share a single result."""
    (tmp_path / "review.py").write_text("def check(tool_name, arguments, agent_name):\n    return arguments['ask']\n")
    config = catalog_config(paths)
    config.tool_approval.default = "auto_approve"
    config.tool_approval.rules = [
        ApprovalRuleConfig(match="demo_*", agents="other", mcp_read_only=True, action="require_approval"),
        ApprovalRuleConfig(match="demo_*", arguments={"ask": True}, mcp_read_only=False, action="require_approval"),
        ApprovalRuleConfig(
            match="demo_*",
            arguments={"ask": True},
            mcp_read_only=True,
            script="./review.py",
            timeout_days=1,
        ),
    ]
    manager = MCPServerManager(paths)
    lookup = Mock(return_value=manager)
    monkeypatch.setattr(tool_approval, "require_mcp_server_manager", lookup)
    await manager.sync_servers(config, discover=False)
    try:
        assert not (
            await evaluate_tool_approval(
                config,
                paths,
                "demo_inspect",
                {"ask": False},
                "code",
                None,
                toolkit_name="mcp_demo",
            )
        )[0]
        lookup.assert_not_called()
        assert (
            await evaluate_tool_approval(
                config,
                paths,
                "demo_inspect",
                {"ask": True},
                "code",
                None,
                toolkit_name="mcp_demo",
            )
        )[0]
        lookup.assert_called_once()
        await warm_catalog(manager, monkeypatch)
        lookup.reset_mock()
        assert await evaluate_tool_approval(
            config,
            paths,
            "demo_inspect",
            {"ask": True},
            "code",
            None,
            toolkit_name="mcp_demo",
        ) == (True, 86400)
        lookup.assert_called_once()
        assert await evaluate_tool_approval(
            config,
            paths,
            "demo_inspect",
            {"ask": True},
            "code",
            None,
            toolkit_name="calculator",
        ) == (True, 7 * 86400)
        lookup.assert_called_once()
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["replacement", "new-generation", "expiry"])
async def test_oauth_approval_requires_the_current_unexpired_lease(
    paths: RuntimePaths,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    """Neither an old lease nor a token due for refresh can support auto-approval."""
    config = catalog_config(paths, oauth=True)
    manager = MCPServerManager(paths)
    await manager.sync_servers(config, discover=False)
    requester = "@alice:example.org"
    expires_at = time() + 3600

    async def requires_approval() -> bool:
        required, _ = await evaluate_tool_approval(
            config,
            paths,
            "demo_call_tool",
            {"tool_name": "inspect"},
            "code",
            None,
            toolkit_name="mcp_demo",
            requester_id=requester,
        )
        return required

    try:
        _, target = await warm_catalog(manager, monkeypatch, requester_id=requester)
        assert target is not None
        initial_refresh = "test-refresh"
        _save_mcp_oauth_credentials(paths, target, "test-access", refresh_token=initial_refresh, expires_at=expires_at)
        await manager.get_request_catalog("demo", credentials_manager=None, worker_target=target)
        refresh = AsyncMock(side_effect=AssertionError("Approval must not refresh credentials"))
        discover = AsyncMock(side_effect=AssertionError("Approval must not discover tools"))
        monkeypatch.setattr("mindroom.mcp.manager.refresh_oauth_credentials_with_result", refresh)
        monkeypatch.setattr(manager, "_discover_catalog", discover)
        with mcp_server_manager_scope(manager):
            assert not await requires_approval()
            if change == "expiry":
                monkeypatch.setattr(providers, "time", SimpleNamespace(time=lambda: expires_at - 30))
            else:
                token = "replacement" if change == "replacement" else "test-access"
                rotated_refresh = initial_refresh + "-new"
                _save_mcp_oauth_credentials(paths, target, token, refresh_token=rotated_refresh, expires_at=expires_at)
            assert await requires_approval()
        refresh.assert_not_awaited()
        discover.assert_not_awaited()
    finally:
        await manager.shutdown()
