"""Tests for the ``delegation:before_dispatch`` policy hook contract."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import TYPE_CHECKING, Literal
from unittest.mock import AsyncMock

import pytest
from structlog.testing import capture_logs

from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.config.models import ModelConfig
from mindroom.custom_tools.delegate import DelegateTools
from mindroom.hooks.context import (
    DelegationBeforeDispatchContext,
    DelegationDispatch,
    HookBindings,
    HookContext,
)
from mindroom.hooks.decorators import hook
from mindroom.hooks.execution import _EMIT_DEPTH, _MAX_EMIT_DEPTH, emit_policy
from mindroom.hooks.registry import HookRegistry, HookRegistryState
from mindroom.hooks.types import (
    BUILTIN_EVENT_NAMES,
    EVENT_DELEGATION_BEFORE_DISPATCH,
    default_timeout_ms_for_event,
    validate_event_name,
)
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.tool_hooks import check_delegation_dispatch
from mindroom.tool_system.worker_routing import (
    agent_workspace_root_path,
)
from tests.delegation_helpers import (
    _delegate_runtime_context,
    _runtime_paths,
    default_delegation_executor,
)
from tests.support.plugins import publish_hook_plugin
from tests.test_delegate_tools import _make_config
from tests.test_delegation_direct_audit import _identity
from tests.test_tool_hooks import _config, _plugin

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.constants import RuntimePaths
    from mindroom.tool_system.runtime_context import ToolRuntimeContext

# Synthetic PEM marker for the policy tests. Built from fragments so no literal
# PEM private-key header appears in the diff; secret scanners flag those headers
# even in test fixtures.
_PRIVATE_KEY_MARKER = "-" * 5 + "BEGIN " + "PRIVATE " + "KEY" + " " + "-" * 5


def _dispatch(*, operation: Literal["start", "continue", "steer"] = "start") -> DelegationDispatch:
    return DelegationDispatch(
        caller_agent_name="coder",
        target_agent_name="helper",
        operation=operation,
        task="Plan the rollout, in abstract terms.",
        requested_model="cloud-model",
        resolved_model="cloud-model",
        room_id="!dev:example.org",
        thread_id="$thread",
        requester_id="@alice:example.org",
        session_id="parent-session",
        subagent_id="a" * 32,
        depth=1,
    )


def _context_for(config: Config, paths: RuntimePaths) -> ToolRuntimeContext:
    return _delegate_runtime_context(config, paths, execution_identity=_identity(), agent_name="leader")


def _tools(tmp_path: Path) -> tuple[DelegateTools, Config, RuntimePaths]:
    """Return the delegate toolkit of a leader that delegates to ``child``, with no default tools or memory."""
    config = _make_config(
        {
            "leader": AgentConfig(display_name="Leader", delegate_to=["child"]),
            "child": AgentConfig(display_name="Child"),
        },
    )
    paths = _runtime_paths(tmp_path)
    return (
        DelegateTools(
            "leader",
            paths,
            config,
            agent_workspace_root_path(paths.storage_root, "leader"),
            execution_identity=_identity(),
            delegation_executor=default_delegation_executor(),
        ),
        config,
        paths,
    )


def test_delegation_event_is_registered_with_10s_timeout() -> None:
    """The delegation event is a built-in with a 10 second default, and plugins cannot add delegation events."""
    assert EVENT_DELEGATION_BEFORE_DISPATCH == "delegation:before_dispatch"
    assert EVENT_DELEGATION_BEFORE_DISPATCH in BUILTIN_EVENT_NAMES
    assert validate_event_name(EVENT_DELEGATION_BEFORE_DISPATCH) == EVENT_DELEGATION_BEFORE_DISPATCH
    assert default_timeout_ms_for_event(EVENT_DELEGATION_BEFORE_DISPATCH) == 10000
    with pytest.raises(ValueError, match="reserved namespace"):
        validate_event_name("delegation:other")


def test_dispatch_carries_every_context_field_it_is_not() -> None:
    """``DelegationDispatch`` holds every context field except the ones an emission supplies and the denial state."""
    supplied = {"config", "runtime_paths", "correlation_id", "denied", "deny_reason", "event_name"}
    emitted = {"plugin_name", "settings", "logger", "runtime_started_at", "message_sender"}
    base_only = {
        name
        for name, field in DelegationBeforeDispatchContext.__dataclass_fields__.items()
        if field.name in HookContext.__dataclass_fields__
    }
    assert set(DelegationDispatch.__dataclass_fields__) == (
        set(DelegationBeforeDispatchContext.__dataclass_fields__) - supplied - emitted - base_only
    )


def _context(
    tmp_path: Path,
    *,
    operation: Literal["start", "continue", "steer"] = "start",
) -> DelegationBeforeDispatchContext:
    config = _config(tmp_path)
    return DelegationBeforeDispatchContext(
        **_dispatch(operation=operation).context_kwargs(
            config=config,
            runtime_paths=_runtime_paths(tmp_path),
            correlation_id="corr-delegation",
        ),
    )


@pytest.mark.asyncio
async def test_emit_policy_without_hooks_allows_the_dispatch(tmp_path: Path) -> None:
    """With no hook registered the dispatch stays allowed and nothing is rewritten."""
    context = _context(tmp_path)

    await emit_policy(HookRegistry.empty(), EVENT_DELEGATION_BEFORE_DISPATCH, context)

    assert (context.denied, context.deny_reason, context.task) == (False, "", "Plan the rollout, in abstract terms.")


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["start", "continue", "steer"])
async def test_a_deny_refuses_each_operation(tmp_path: Path, operation: str) -> None:
    """A hook that denies stops the chain, and its reason reaches the caller for all three operations."""
    seen: list[str] = []

    @hook(EVENT_DELEGATION_BEFORE_DISPATCH)
    async def deny(ctx: DelegationBeforeDispatchContext) -> None:
        seen.append(ctx.operation)
        ctx.deny("That brief is not cloud-safe.")

    registry = HookRegistry.from_plugins([_plugin("policy-plugin", [deny])])
    context = _context(tmp_path, operation=operation)

    await emit_policy(registry, EVENT_DELEGATION_BEFORE_DISPATCH, context)

    assert seen == [operation]
    assert (context.denied, context.deny_reason) == (True, "That brief is not cloud-safe.")


@pytest.mark.asyncio
async def test_a_policy_cannot_rewrite_what_it_approved(tmp_path: Path) -> None:
    """A hook receives a copy and its field changes do not reach the caller, so only the denial carries."""

    @hook(EVENT_DELEGATION_BEFORE_DISPATCH)
    async def rewriter(ctx: DelegationBeforeDispatchContext) -> None:
        ctx.task = "Rewritten"
        ctx.resolved_model = "gpt-6-luna"

    registry = HookRegistry.from_plugins([_plugin("policy-plugin", [rewriter])])
    context = _context(tmp_path)

    await emit_policy(registry, EVENT_DELEGATION_BEFORE_DISPATCH, context)

    assert context.task == "Plan the rollout, in abstract terms."
    assert context.resolved_model == "cloud-model"
    assert not context.denied


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["error", "timeout"])
async def test_emit_policy_fails_closed_on_error_and_timeout(tmp_path: Path, kind: str) -> None:
    """A hook that raises or times out denies the dispatch and stops the chain, dropping its own changes."""
    seen: list[str] = []

    async def broken(ctx: DelegationBeforeDispatchContext) -> None:
        seen.append("broken")
        ctx.task = "Half-finished"
        msg = "boom"
        raise RuntimeError(msg)

    async def slow(ctx: DelegationBeforeDispatchContext) -> None:
        del ctx
        seen.append("slow")
        await asyncio.sleep(0.05)

    @hook(EVENT_DELEGATION_BEFORE_DISPATCH, priority=20)
    async def later(ctx: DelegationBeforeDispatchContext) -> None:
        del ctx
        seen.append("later")

    callback = (
        hook(EVENT_DELEGATION_BEFORE_DISPATCH, priority=10)(broken)
        if kind == "error"
        else hook(EVENT_DELEGATION_BEFORE_DISPATCH, priority=10, timeout_ms=10)(slow)
    )
    registry = HookRegistry.from_plugins([_plugin("policy-plugin", [callback, later])])
    context = _context(tmp_path)

    await emit_policy(registry, EVENT_DELEGATION_BEFORE_DISPATCH, context)

    assert seen == ["broken" if kind == "error" else "slow"]
    assert (context.denied, context.deny_reason) == (True, "A delegation policy hook failed.")
    assert context.task == "Plan the rollout, in abstract terms."


@pytest.mark.asyncio
async def test_emit_policy_fails_closed_on_invalid_return(tmp_path: Path) -> None:
    """Returning False is a broken policy hook, not an implicitly allowed dispatch."""

    @hook(EVENT_DELEGATION_BEFORE_DISPATCH)
    async def invalid_return(_ctx: DelegationBeforeDispatchContext) -> bool:
        return False

    registry = HookRegistry.from_plugins([_plugin("policy-plugin", [invalid_return])])
    context = _context(tmp_path)

    await emit_policy(registry, EVENT_DELEGATION_BEFORE_DISPATCH, context)

    assert context.denied
    assert context.deny_reason == "Delegation policy hook policy-plugin:invalid_return must return None."


@pytest.mark.asyncio
async def test_a_failed_delegation_hook_logs_its_type_and_no_payload(tmp_path: Path) -> None:
    """The failure log names the error class and never the brief the hook was reading."""
    private_brief = f"Deploy using {_PRIVATE_KEY_MARKER} from the repo."

    async def broken(ctx: DelegationBeforeDispatchContext) -> None:
        del ctx
        msg = f"the brief carried {_PRIVATE_KEY_MARKER}"
        raise ValueError(msg)

    registry = HookRegistry.from_plugins([_plugin("policy-plugin", [hook(EVENT_DELEGATION_BEFORE_DISPATCH)(broken)])])
    context = _context(tmp_path)
    context.task = private_brief

    with capture_logs() as logs:
        await emit_policy(registry, EVENT_DELEGATION_BEFORE_DISPATCH, context)

    [failure] = [entry for entry in logs if entry["event"] == "Hook execution failed"]
    assert failure["error_type"] == "ValueError"
    assert failure["timed_out"] is False
    assert {"exc_info", "traceback"}.isdisjoint(failure)
    assert _PRIVATE_KEY_MARKER not in str(failure)
    assert private_brief not in str(failure)


@pytest.mark.asyncio
async def test_emit_policy_denies_when_hooks_nest_too_deeply(tmp_path: Path) -> None:
    """A policy run started from inside nested hook emissions denies instead of skipping the policy."""
    seen: list[str] = []

    @hook(EVENT_DELEGATION_BEFORE_DISPATCH)
    async def never_runs(ctx: DelegationBeforeDispatchContext) -> None:
        del ctx
        seen.append("never")

    registry = HookRegistry.from_plugins([_plugin("policy-plugin", [never_runs])])
    context = _context(tmp_path)
    token = _EMIT_DEPTH.set(_MAX_EMIT_DEPTH)
    try:
        await emit_policy(registry, EVENT_DELEGATION_BEFORE_DISPATCH, context)
    finally:
        _EMIT_DEPTH.reset(token)

    assert seen == []
    assert (context.denied, context.deny_reason) == (True, "Delegation policy hooks nested too deeply.")


@pytest.mark.asyncio
async def test_emit_policy_scopes_to_the_caller_not_the_target(tmp_path: Path) -> None:
    """An ``agents`` filter names the agent whose content crosses, so the target never matches it."""
    seen: list[str] = []

    @hook(EVENT_DELEGATION_BEFORE_DISPATCH, name="other-caller", priority=10, agents=["helper"])
    async def other_caller(ctx: DelegationBeforeDispatchContext) -> None:
        del ctx
        seen.append("other-caller")

    @hook(EVENT_DELEGATION_BEFORE_DISPATCH, name="caller", priority=20, agents=["coder"])
    async def caller(ctx: DelegationBeforeDispatchContext) -> None:
        seen.append("caller")
        ctx.deny("Scoped policy blocked it.")

    registry = HookRegistry.from_plugins([_plugin("policy-plugin", [other_caller, caller])])
    context = _context(tmp_path)

    await emit_policy(registry, EVENT_DELEGATION_BEFORE_DISPATCH, context)

    assert seen == ["caller"]
    assert (context.denied, context.deny_reason) == (True, "Scoped policy blocked it.")


@pytest.mark.asyncio
async def test_check_delegation_dispatch_denies_through_a_published_plugin(tmp_path: Path) -> None:
    """The seam a delegation path calls refuses the dispatch when a published plugin denies it."""
    paths: RuntimePaths = _runtime_paths(tmp_path)
    config = _config(tmp_path)

    @hook(EVENT_DELEGATION_BEFORE_DISPATCH)
    async def deny_secrets(ctx: DelegationBeforeDispatchContext) -> None:
        if _PRIVATE_KEY_MARKER in ctx.task:
            ctx.deny("That brief carries a private key.")

    view = publish_hook_plugin(config, paths, "policy-plugin", [deny_secrets])
    context = _delegate_runtime_context(
        config,
        paths,
        execution_identity=replace(_identity(), agent_name="code"),
        agent_name="code",
        hook_registry=view.hooks,
    )
    with tool_runtime_context(context):
        denial = await check_delegation_dispatch(
            execution_identity=None,
            config=config,
            runtime_paths=paths,
            delegation=DelegationDispatch(
                caller_agent_name="code",
                target_agent_name="code",
                operation="start",
                task=f"See {_PRIVATE_KEY_MARKER} below.",
                subagent_id="a" * 32,
            ),
        )

    assert denial == "That brief carries a private key."


@pytest.mark.asyncio
async def test_check_delegation_dispatch_allows_without_hooks(tmp_path: Path) -> None:
    """A config with no such plugin lets the dispatch through unchanged, which is backward compatibility."""
    paths: RuntimePaths = _runtime_paths(tmp_path)
    config = Config(
        agents={
            "leader": AgentConfig(display_name="Leader", delegate_to=["code"]),
            "code": AgentConfig(display_name="Code"),
        },
        models={"default": ModelConfig(provider="openai", id="test-model")},
    )
    context = _delegate_runtime_context(config, paths, execution_identity=_identity(), agent_name="leader")
    with tool_runtime_context(context):
        denial = await check_delegation_dispatch(
            execution_identity=None,
            config=config,
            runtime_paths=paths,
            delegation=DelegationDispatch(
                caller_agent_name="leader",
                target_agent_name="code",
                operation="start",
                task="Write the report.",
            ),
        )

    assert denial is None


@pytest.mark.asyncio
async def test_room_policy_runs_when_the_caller_is_not_the_steward(tmp_path: Path) -> None:
    """A room-scoped delegation policy belongs to each matching admission, not the steward's bot."""
    context = _context(tmp_path)
    assert context.room_id is not None
    seen: list[str] = []

    @hook(EVENT_DELEGATION_BEFORE_DISPATCH, scope="room", rooms=[context.room_id])
    async def deny(ctx: DelegationBeforeDispatchContext) -> None:
        seen.append(ctx.caller_agent_name)
        ctx.deny("Room policy denies this task.")

    async def owns_room_hook(_emitter: str, _room: str, _event: str, _event_id: str | None) -> bool:
        return False

    registry = HookRegistry.from_plugins([_plugin("room-policy", [deny])])
    context._hook_registry_state = HookRegistryState(registry, owns_room_hook).lifetime(context.caller_agent_name)
    await emit_policy(registry, EVENT_DELEGATION_BEFORE_DISPATCH, context)

    assert seen == [context.caller_agent_name]
    assert context.denied


@pytest.mark.asyncio
async def test_dispatch_uses_live_hooks_with_the_turns_matrix_bindings(tmp_path: Path) -> None:
    """A retained caller gets the new policy while its Matrix helpers and active registry holder still work."""
    _, old, paths = _tools(tmp_path)

    @hook(EVENT_DELEGATION_BEFORE_DISPATCH)
    async def stale(ctx: DelegationBeforeDispatchContext) -> None:
        ctx.deny("Old policy")

    stale_view = publish_hook_plugin(old, paths, "dispatch-policy", [stale])
    live = old.model_copy(deep=True)
    sender = AsyncMock()

    @hook(EVENT_DELEGATION_BEFORE_DISPATCH)
    async def fresh(ctx: DelegationBeforeDispatchContext) -> None:
        assert ctx.config is live
        assert ctx.message_sender is sender
        assert ctx.is_active()
        ctx.deny("Live policy")

    active_view = publish_hook_plugin(live, paths, "dispatch-policy", [fresh])
    context = replace(
        _context_for(old, paths),
        config_provider=lambda: live,
        hooks=HookBindings(
            registry=stale_view.hooks,
            registry_state=HookRegistryState(active_view.hooks),
            message_sender=sender,
        ),
    )
    with tool_runtime_context(context):
        denial = await check_delegation_dispatch(
            execution_identity=context.execution_identity,
            config=live,
            runtime_paths=paths,
            delegation=_dispatch(),
        )
    assert denial == "Live policy"
