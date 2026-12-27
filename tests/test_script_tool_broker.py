"""Tests for direct background-script tool-call brokering."""

from __future__ import annotations

import asyncio
import inspect
import json
import sys
import threading
from collections.abc import Iterator  # noqa: TC003 - tool schema reads annotations at runtime.
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, ClassVar, cast
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from fastapi import FastAPI

import mindroom.tools  # noqa: F401
from mindroom.api.listener import serve_listener
from mindroom.api.script_gateway import bind_script_tool_broker
from mindroom.api.script_gateway import router as script_gateway_router
from mindroom.approval.tool_approval import ToolApprovalDecision
from mindroom.cancellation import request_task_cancel
from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.config.models import DefaultsConfig, ModelConfig
from mindroom.constants import RuntimePaths, tracking_dir
from mindroom.custom_tools.claude_agent import ClaudeAgentTools
from mindroom.hooks.context import (
    HookBindings,
    ToolAfterCallContext,
    ToolBeforeCallContext,
    ToolEnvironmentContext,
)
from mindroom.hooks.decorators import hook
from mindroom.hooks.registry import HookRegistry
from mindroom.hooks.types import EVENT_TOOL_AFTER_CALL, EVENT_TOOL_BEFORE_CALL, EVENT_TOOL_ENVIRONMENT
from mindroom.message_target import MessageTarget
from mindroom.orchestration.script_runtime import _DEFAULT_SHUTDOWN_TIMEOUT_SECONDS, ScriptRuntimeLifecycle
from mindroom.script_runs import broker as broker_module
from mindroom.script_runs.broker import (
    ScriptBrokerAuthenticationError,
    ScriptCallPreparationPendingError,
    ScriptRuntimeUnavailableError,
    ScriptRuntimeWorkerAuthority,
    ScriptToolBroker,
    ScriptToolCallRequest,
    drain_script_tool_cleanup,
)
from mindroom.script_runs.launch_contract import (
    ENTRY_ENV,
    GATEWAY_URL_ENV,
    RUN_ID_ENV,
    TOKEN_PATH_ENV,
    digest_arguments,
)
from mindroom.script_runs.models import (
    ScriptCallClaim,
    ScriptCallRecord,
    ScriptCallState,
    ScriptRunRecord,
    ScriptRunState,
    ScriptToolGrant,
    script_worker_key_for_run,
)
from mindroom.script_runs.store import (
    ScriptCallConflictError,
    ScriptCallNotFoundError,
    ScriptCallRateLimitError,
    ScriptCapabilityError,
    ScriptRunStore,
    mint_script_capability,
)
from mindroom.tool_system import sandbox_proxy, toolkit_builder
from mindroom.tool_system.authoring import Toolkit, tool
from mindroom.tool_system.progress import report_tool_metadata
from mindroom.tool_system.sync_entrypoint import run_sync_tool_entrypoint
from mindroom.tool_system.tool_function import ToolFunction, ToolGate, ToolOutcome, ToolValue
from mindroom.tool_system.worker_routing import (
    ResolvedWorkerTarget,
    WorkerScope,
    resolved_worker_key_scope,
    serialize_tool_execution_identity,
)
from mindroom.turn_restrictions import AUTOMATION_WRITE_CAPABILITY, TurnRestrictions, default_capability_denial_message
from mindroom.workers.runtime import idle_worker_cleanup_owner
from mindroom.workflow import ToolError, shell
from tests.agent_activity.helpers import recording
from tests.authorization_helpers import make_test_tool_runtime_context
from tests.auxiliary_shell_helpers import route_scratch, scratch_runtime_paths
from tests.bot_helpers import _hook_plugin
from tests.runtime_fixture_helpers import (
    bind_runtime_paths,
    flush_tool_call_logs,
    make_conversation_reader_mock,
    make_relation_lookup,
    runtime_paths_for,
)
from tests.scripted_agent_helpers import registered_toolkit
from tests.support.common import SETTLE_TIMEOUT_SECONDS, loop_runs_while_blocked
from tests.test_named_workers import _FakeBackend, _route_through
from tests.tool_approval_helpers import judge_test_tool_function_as_shell

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from mindroom.approval.tool_approval import BackgroundScriptToolOrigin
    from mindroom.tool_system.runtime_context import ToolExecutionContext, ToolRuntimeContext

_CALCULATE = ScriptToolGrant("calculator", "calculate")
_WORKER_RUN_ID = f"script-{'a' * 32}"


def _runtime_paths(tmp_path: Path) -> RuntimePaths:
    return RuntimePaths(
        config_path=tmp_path / "config.yaml",
        config_dir=tmp_path,
        env_path=tmp_path / ".env",
        storage_root=tmp_path / "storage",
        control_state_root=tmp_path / "control",
    )


async def _cancel_a_drain(broker: ScriptToolBroker) -> None:
    """Start a drain of the broker's retained cleanup and cancel it while it waits, as a cancelled shutdown does."""
    drain = asyncio.create_task(drain_script_tool_cleanup(broker, timeout_seconds=SETTLE_TIMEOUT_SECONDS))
    await asyncio.sleep(0)
    drain.cancel()
    with pytest.raises(asyncio.CancelledError):
        await drain


async def _assert_cleanup_forgotten(broker: ScriptToolBroker) -> None:
    """Assert the broker keeps no cleanup once every retained task has finished."""
    # A finished task leaves the set from its done callback one loop pass later, and a drain that finds every
    # task already done returns without yielding.
    await asyncio.sleep(0)
    assert broker._cleanups.tasks == set()


def _hook_registry(events: list[str], *, decline: str | None = None) -> HookRegistry:
    @hook(EVENT_TOOL_BEFORE_CALL)
    async def before(context: ToolBeforeCallContext) -> None:
        events.append("tool:before_call")
        if decline is not None:
            context.decline(decline)

    @hook(EVENT_TOOL_ENVIRONMENT)
    async def environment(context: ToolEnvironmentContext) -> None:
        events.append(f"tool:environment:{context.registered_toolkit}.{context.function_name}")

    @hook(EVENT_TOOL_AFTER_CALL)
    async def after(_context: ToolAfterCallContext) -> None:
        events.append("tool:after_call")

    return HookRegistry.from_plugins([_hook_plugin("script-broker-test", [before, environment, after])])


def _context(
    tmp_path: Path,
    *,
    hook_registry: HookRegistry,
    grant: ScriptToolGrant = _CALCULATE,
    require_approval: bool = False,
    log_tool_calls: bool = False,
    preapprove_script_tool: bool = False,
    tool_function_filter: Callable[[ToolFunction], bool] | None = None,
    worker_scope: WorkerScope | None = None,
    private: bool = False,
    worker_tools: list[str] | None = None,
) -> ToolRuntimeContext:
    runtime_paths = _runtime_paths(tmp_path)
    config = bind_runtime_paths(
        Config(
            agents={
                "watcher": AgentConfig(
                    display_name="Watcher",
                    tools=[grant.toolkit_name],
                    worker_scope=worker_scope,
                    private=({"per": "user_agent", "root": "private/watcher"} if private else None),
                    worker_tools=worker_tools,
                ),
            },
            defaults=DefaultsConfig(tools=[]),
            models={"default": ModelConfig(provider="openai", id="test-model")},
            tool_approval={
                "rules": (
                    []
                    if preapprove_script_tool
                    else [
                        {
                            "match": grant.function_name,
                            "action": "require_approval" if require_approval else "auto_approve",
                        },
                    ]
                ),
            },
            debug={"log_llm_requests": log_tool_calls},
        ),
        runtime_paths,
    )
    context = make_test_tool_runtime_context(
        agent_name="watcher",
        target=MessageTarget.resolve(
            room_id="!room:example.test",
            thread_id="$thread:example.test",
            reply_to_event_id="$event:example.test",
        ),
        requester_id="@alice:example.test",
        client=SimpleNamespace(),
        config=config,
        runtime_paths=runtime_paths_for(config),
        relations=make_relation_lookup(),
        conversation_reader=make_conversation_reader_mock(),
        hooks=HookBindings(registry=hook_registry),
    )
    return replace(context, tool_function_filter=tool_function_filter)


class _RuntimeResolver:
    def __init__(
        self,
        context: ToolRuntimeContext,
        approval_events: list[str] | None = None,
        approval_decision: ToolApprovalDecision | None = None,
        worker_id: str | None = None,
        private_agent_names: frozenset[str] | None = None,
        local_unsafe: bool = False,
        resolved_worker_targets: list[ResolvedWorkerTarget] | None = None,
        authorized: bool | None = True,
    ) -> None:
        self.context = context
        self.approval_events = approval_events
        self.approval_decision = approval_decision or ToolApprovalDecision(approved=True)
        self.worker_id = worker_id
        self.private_agent_names = private_agent_names
        self.local_unsafe = local_unsafe
        self.resolved_worker_targets = resolved_worker_targets
        self.authorized = authorized
        self.approval_wait: asyncio.Event | None = None
        self.approval_started: asyncio.Event | None = None
        self.settled_approvals: list[tuple[BackgroundScriptToolOrigin, str]] = []
        self.settled_runs: list[tuple[str, str]] = []

    def is_authorized(self, run: ScriptRunRecord, *, config: Config | None = None) -> bool | None:
        del run, config
        return self.authorized

    def resolve(self, run: ScriptRunRecord, *, correlation_id: str) -> ToolRuntimeContext:
        assert run.agent_name == "watcher"
        return replace(self.context, correlation_id=correlation_id)

    def resolve_worker_authority(
        self,
        run: ScriptRunRecord,
        *,
        context: ToolExecutionContext,
    ) -> ScriptRuntimeWorkerAuthority:
        del run
        worker_target = context.resolve_worker_target()
        if self.private_agent_names is not None:
            worker_target = replace(worker_target, private_agent_names=self.private_agent_names)
        if self.resolved_worker_targets is not None:
            self.resolved_worker_targets.append(worker_target)
        return ScriptRuntimeWorkerAuthority(
            worker_id=self.worker_id,
            local_unsafe=self.local_unsafe,
            worker_target=worker_target,
        )

    async def request_approval(
        self,
        *,
        origin: BackgroundScriptToolOrigin,
        context: ToolRuntimeContext,
        grant: ScriptToolGrant,
        arguments: dict[str, object],
        timeout_seconds: float,
    ) -> ToolApprovalDecision:
        assert origin.requester_id == "@alice:example.test"
        assert origin.toolkit_name == "calculator"
        assert origin.function_name == "calculate"
        assert context.requester_id == "@alice:example.test"
        assert grant == ScriptToolGrant("calculator", "calculate")
        assert arguments == {"action": "add", "a": 1, "b": 2}
        assert timeout_seconds > 0
        if self.approval_events is not None:
            self.approval_events.append(f"approval:{origin.run_id}:{origin.call_id}")
        if self.approval_started is not None:
            self.approval_started.set()
        if self.approval_wait is not None:
            await self.approval_wait.wait()
        return self.approval_decision

    async def settle_approval(self, origin: BackgroundScriptToolOrigin, *, reason: str) -> None:
        self.settled_approvals.append((origin, reason))

    async def settle_run_approvals(self, run_id: str, *, reason: str) -> None:
        self.settled_runs.append((run_id, reason))


def _broker(
    tmp_path: Path,
    *,
    events: list[str],
    grant: ScriptToolGrant = _CALCULATE,
    require_approval: bool = False,
    turn_restrictions: TurnRestrictions | None = None,
    log_tool_calls: bool = False,
    approval_decision: ToolApprovalDecision | None = None,
    execution_identity: dict[str, object] | None = None,
    thread_root_event_id: str | None = "$thread:example.test",
    durable_worker_id: str | None = None,
    durable_worker_key: str | None = None,
    live_worker_id: str | None = None,
    live_private_agent_names: frozenset[str] | None = None,
    preapprove_script_tool: bool = False,
    tool_function_filter: Callable[[ToolFunction], bool] | None = None,
    durable_local_unsafe: bool | None = None,
    live_local_unsafe: bool | None = None,
    worker_scope: WorkerScope | None = None,
    private: bool = False,
    resolved_worker_targets: list[ResolvedWorkerTarget] | None = None,
    run_id: str = "run-1",
    workflow_run_id: str | None = None,
    authorized: bool = True,
    admission_open: bool = True,
    decline: str | None = None,
    worker_tools: list[str] | None = None,
) -> tuple[ScriptToolBroker, str]:
    context = _context(
        tmp_path,
        hook_registry=_hook_registry(events, decline=decline),
        grant=grant,
        require_approval=require_approval,
        log_tool_calls=log_tool_calls,
        preapprove_script_tool=preapprove_script_tool,
        tool_function_filter=tool_function_filter,
        worker_scope=worker_scope,
        private=private,
        worker_tools=worker_tools,
    )
    if turn_restrictions is not None:
        context = context.with_turn_restrictions(turn_restrictions)
    store = ScriptRunStore(context.runtime_paths)
    token, token_hash = mint_script_capability()
    resolved_durable_local_unsafe = durable_worker_key is None if durable_local_unsafe is None else durable_local_unsafe
    resolved_live_local_unsafe = resolved_durable_local_unsafe if live_local_unsafe is None else live_local_unsafe
    store.create_run(
        ScriptRunRecord(
            run_id=run_id,
            agent_name="watcher",
            owner_user_id=context.requester_id,
            room_id=context.room_id,
            thread_root_event_id=thread_root_event_id,
            execution_identity=(
                execution_identity
                if execution_identity is not None
                else serialize_tool_execution_identity(context.execution_identity)
            ),
            source_digest="source-digest",
            grants=(grant,),
            token_hash=token_hash,
            preapprove_launch_grants=preapprove_script_tool,
            worker_key=durable_worker_key,
            worker_id=durable_worker_id,
            local_unsafe=resolved_durable_local_unsafe,
            workflow_run_id=workflow_run_id,
        ),
    )
    broker = ScriptToolBroker(
        store=store,
        runtime_resolver=_RuntimeResolver(
            context,
            approval_events=events,
            approval_decision=approval_decision,
            worker_id=live_worker_id,
            private_agent_names=live_private_agent_names,
            local_unsafe=resolved_live_local_unsafe,
            resolved_worker_targets=resolved_worker_targets,
            authorized=authorized,
        ),
    )
    if admission_open:
        broker.open_call_admission()
    return broker, token


def _request(
    *,
    call_id: str = "call-1",
    b: int = 2,
    run_id: str = "run-1",
    bare: bool = False,
    function: str = "calculate",
) -> ScriptToolCallRequest:
    return ScriptToolCallRequest(
        run_id=run_id,
        call_id=call_id,
        grant=ScriptToolGrant("" if bare else "calculator", function),
        arguments={"action": "add", "a": 1, "b": b},
    )


async def _call_through_gateway(
    broker: ScriptToolBroker,
    request: ScriptToolCallRequest,
    token: str,
) -> ScriptCallRecord:
    authorization = f"Bearer {token}"
    receipt = await broker.accept_authenticated(request, authorization)
    while receipt.state is ScriptCallState.PENDING:
        await asyncio.sleep(0)
        receipt = await broker.get_authenticated(request.run_id, request.call_id, authorization)
    return receipt


@pytest.mark.asyncio
@pytest.mark.parametrize("retried", [False, True])
async def test_script_broker_refuses_a_call_of_a_run_revoked_while_its_owner_is_checked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    retried: bool,
) -> None:
    """A run revoked after its capability verified accepts neither a new call nor a retry of an accepted one."""
    broker, token = _broker(tmp_path, events=[])
    if retried:
        completed = await _call_through_gateway(broker, _request(call_id="accepted"), token)
        assert completed.state is ScriptCallState.COMPLETED
    resolver = cast("_RuntimeResolver", broker.runtime_resolver)
    check_owner = resolver.is_authorized

    def revoke_while_checking(run: ScriptRunRecord, *, config: Config | None = None) -> bool | None:
        broker.store.request_cancel(run.run_id, reason="Revoked while the owner was checked.")
        return check_owner(run, config=config)

    monkeypatch.setattr(resolver, "is_authorized", revoke_while_checking)

    with pytest.raises(ScriptCapabilityError):
        await broker.accept_authenticated(_request(call_id="accepted" if retried else "new"), f"Bearer {token}")

    assert [call.call_id for call in broker.store.pending_calls("run-1")] == []


@pytest.mark.asyncio
async def test_script_broker_keeps_submit_and_poll_retryable_until_recovery_completes(tmp_path: Path) -> None:
    """Startup fences both gateway operations with a transient failure until adoption finishes."""
    broker, token = _broker(tmp_path, events=[], admission_open=False)

    with pytest.raises(ScriptRuntimeUnavailableError, match="unavailable"):
        await broker.accept_authenticated(_request(), f"Bearer {token}")

    _claim_unowned(broker, _request(call_id="existing-call"))
    with pytest.raises(ScriptRuntimeUnavailableError, match="unavailable"):
        await broker.get_authenticated("run-1", "existing-call", f"Bearer {token}")
    assert broker.store.get_call("run-1", "existing-call").state is ScriptCallState.PENDING

    broker.open_call_admission()
    receipt = await broker.get_authenticated("run-1", "existing-call", f"Bearer {token}")

    assert receipt.call_id == "existing-call"
    assert broker.store.get_call("run-1", "existing-call") == receipt


@pytest.mark.asyncio
async def test_script_broker_rejects_owner_without_current_reply_authorization(tmp_path: Path) -> None:
    """A durable capability cannot outlive its requester's live room-and-agent authorization."""
    broker, token = _broker(tmp_path, events=[], authorized=False)

    with pytest.raises(ScriptBrokerAuthenticationError, match="unavailable"):
        await broker.accept_authenticated(_request(), f"Bearer {token}")

    assert broker.store.pending_calls("run-1") == []


@pytest.mark.asyncio
async def test_shutdown_during_call_preparation_never_starts_new_tool_execution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A claim completing after the shutdown fence cannot create new tool side effects."""
    events: list[str] = []
    broker, token = _broker(tmp_path, events=events)
    claimed, release = _pause_after_claim(monkeypatch, broker)
    acceptance = asyncio.create_task(broker.accept_authenticated(_request(), f"Bearer {token}"))
    try:
        assert await asyncio.to_thread(claimed.wait, SETTLE_TIMEOUT_SECONDS)
        broker.close_call_admission()
    finally:
        release.set()
    receipt = await acceptance
    tasks = tuple(broker._tasks.values())
    if tasks:
        await asyncio.gather(*tasks)

    assert receipt.state is ScriptCallState.INDETERMINATE
    assert events == []
    assert broker.store.get_run("run-1").accepts_calls


@pytest.mark.asyncio
async def test_detach_drains_completed_calls_without_revoking_script(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Graceful primary detachment retains a completed result and its script capability."""
    entered = asyncio.Event()
    release = asyncio.Event()

    class PausedCalculator(_Calculator):
        async def add(self, a: int, b: int) -> int:
            entered.set()
            await release.wait()
            return a + b

    _replace_calculator_toolkit(monkeypatch, PausedCalculator)
    broker, token = _broker(tmp_path, events=[])
    await broker.accept_authenticated(_request(), f"Bearer {token}")
    await entered.wait()
    broker.close_call_admission()
    detachment = asyncio.create_task(broker.detach_runs({"run-1"}, timeout_seconds=SETTLE_TIMEOUT_SECONDS))
    release.set()
    await detachment

    assert broker.store.get_call("run-1", "call-1").state is ScriptCallState.COMPLETED
    assert broker.store.get_call("run-1", "call-1").result == 3
    assert broker.store.get_run("run-1").accepts_calls


@pytest.mark.asyncio
async def test_detach_budget_retains_pending_preparation_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A blocked claim cannot delay primary shutdown beyond its budget."""
    broker, token = _broker(tmp_path, events=[])
    # No bound: the finally below always releases it, and a release timeout would end the blocked claim and let a
    # detach that wrongly waits for it finish.
    claimed, release = _pause_after_claim(monkeypatch, broker, timeout=None)
    acceptance = asyncio.create_task(broker.accept_authenticated(_request(), f"Bearer {token}"))
    try:
        assert await asyncio.to_thread(claimed.wait, SETTLE_TIMEOUT_SECONDS)
        broker.close_call_admission()
        await asyncio.wait_for(broker.detach_runs({"run-1"}, timeout_seconds=0), timeout=SETTLE_TIMEOUT_SECONDS)
    finally:
        release.set()
        await acceptance
        await drain_script_tool_cleanup(broker, timeout_seconds=SETTLE_TIMEOUT_SECONDS)
    assert broker.store.get_run("run-1").accepts_calls
    assert broker.store.get_call("run-1", "call-1").state is ScriptCallState.INDETERMINATE


@pytest.mark.asyncio
async def test_script_broker_keeps_valid_capability_retryable_while_bot_is_unavailable(tmp_path: Path) -> None:
    """A hot-restarting bot is transiently unavailable, not a permanent authorization denial."""
    broker, token = _broker(tmp_path, events=[], authorized=None)

    with pytest.raises(ScriptRuntimeUnavailableError, match="temporarily unavailable"):
        await broker.accept_authenticated(_request(), f"Bearer {token}")

    assert broker.store.pending_calls("run-1") == []


@pytest.mark.asyncio
async def test_script_broker_does_not_misreport_dispatch_unavailability_as_revocation(tmp_path: Path) -> None:
    """A bot restart between claim and dispatch remains a retryable runtime failure."""
    broker, token = _broker(tmp_path, events=[])
    resolver = cast("_RuntimeResolver", broker.runtime_resolver)
    resolver.is_authorized = MagicMock(side_effect=[True, None])

    accepted = await broker.accept_authenticated(_request(), f"Bearer {token}")
    receipt = await broker._tasks[(accepted.run_id, accepted.call_id)]

    assert receipt.state is ScriptCallState.FAILED
    assert receipt.error == {
        "kind": "runtime_failure",
        "message": "Background script owner runtime is temporarily unavailable.",
        "retryable": True,
    }


def _replace_calculator_toolkit(
    monkeypatch: pytest.MonkeyPatch,
    build_replacement: Callable[[], Toolkit],
) -> None:
    original_build = toolkit_builder.build_agent_toolkit

    def build_toolkit(tool_name: str, **kwargs: object) -> Toolkit | None:
        if tool_name == "calculator":
            return build_replacement()
        return original_build(tool_name, **kwargs)

    monkeypatch.setattr(toolkit_builder, "build_agent_toolkit", build_toolkit)


class _Calculator(Toolkit):
    """A replacement ``calculator`` whose ``calculate`` forwards to ``calculate``; tests override ``calculate`` to observe, block, or fail a call."""

    def __init__(self) -> None:
        if inspect.iscoroutinefunction(self.add):

            async def calculate(action: str, a: int, b: int) -> object:
                del action
                return await cast("Any", self.add)(a, b)

            tool_fn: Callable[..., object] = calculate
        else:

            def calculate(action: str, a: int, b: int) -> object:
                del action
                return self.add(a, b)

            tool_fn = calculate
        super().__init__(name="calculator", tools=[tool_fn])

    def add(self, a: int, b: int) -> object:
        return a + b


class _ConnectedCalculator(_Calculator):
    """A replacement ``calculator`` with a connection lifecycle whose steps do nothing unless overridden."""

    requires_connect = True

    def connect(self) -> None:
        pass

    def close(self) -> None:
        pass


@dataclass
class _BlockingSyncSteps:
    """Events a blocking synchronous calculator sets and waits on; set ``release_close`` first for a close that returns."""

    body_entered: threading.Event = field(default_factory=threading.Event)
    release_body: threading.Event = field(default_factory=threading.Event)
    close_started: threading.Event = field(default_factory=threading.Event)
    release_close: threading.Event = field(default_factory=threading.Event)
    close_finished: threading.Event = field(default_factory=threading.Event)
    close_calls: int = 0


def _replace_with_blocking_sync_calculator(monkeypatch: pytest.MonkeyPatch) -> _BlockingSyncSteps:
    """Register a connected ``calculator`` whose synchronous body and close each block until released."""
    steps = _BlockingSyncSteps()

    class BlockingSyncCalculator(_ConnectedCalculator):
        def close(self) -> None:
            steps.close_calls += 1
            steps.close_started.set()
            steps.release_close.wait()
            steps.close_finished.set()

        def add(self, a: int, b: int) -> int:
            steps.body_entered.set()
            steps.release_body.wait()
            return a + b

    _replace_calculator_toolkit(monkeypatch, BlockingSyncCalculator)
    return steps


def _claim_unowned(broker: ScriptToolBroker, request: ScriptToolCallRequest) -> ScriptCallClaim:
    """Durably claim *request* without an in-process owner, as a primary that restarted mid-call left it."""
    return broker.store.claim_call(
        run_id=request.run_id,
        call_id=request.call_id,
        grant=request.grant,
        arguments_digest=request.arguments_digest,
    )


def _pause_after_claim(
    monkeypatch: pytest.MonkeyPatch,
    broker: ScriptToolBroker,
    *,
    timeout: float | None = SETTLE_TIMEOUT_SECONDS,
) -> tuple[threading.Event, threading.Event]:
    """Pause each durable claim after it commits until released; return its claimed and release events."""
    claimed, release = threading.Event(), threading.Event()
    original_claim_call = broker.store.claim_call

    def claim_then_pause(**kwargs: Any) -> ScriptCallClaim:  # noqa: ANN401 - Forwards claim_call's keywords.
        claim = original_claim_call(**kwargs)
        claimed.set()
        assert release.wait(timeout=timeout)
        return claim

    monkeypatch.setattr(broker.store, "claim_call", claim_then_pause)
    return claimed, release


@pytest.mark.asyncio
async def test_script_broker_runs_normal_hook_and_wire_result_path(tmp_path: Path) -> None:
    """Removing the canonical hook bridge would skip events around the real registered tool."""
    events: list[str] = []
    broker, token = _broker(tmp_path, events=events)

    receipt = await _call_through_gateway(broker, _request(), token)

    assert receipt.state is ScriptCallState.COMPLETED
    assert receipt.result == '{"operation": "addition", "result": 3.0}'
    assert events == ["tool:before_call", "tool:environment:calculator.calculate", "tool:after_call"]


@pytest.mark.asyncio
async def test_script_call_receipt_records_that_the_tool_was_invoked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only workflow calls stamp effect_started_at; plain script calls keep main's middleware."""

    class ReportingCalculator(_Calculator):
        def add(self, a: int, b: int) -> object:
            report_tool_metadata(exit_code=a + b)
            return "done"

    _replace_calculator_toolkit(monkeypatch, ReportingCalculator)
    broker, token = _broker(tmp_path, events=[])
    denying, _denying_token = _broker(
        tmp_path / "denied",
        events=[],
        require_approval=True,
        approval_decision=ToolApprovalDecision(approved=False, reason="Not this sum."),
    )

    plain = await _call_through_gateway(broker, _request(), token)
    workflow_run = broker.store.get_run("run-1")
    workflow_receipt = await broker.execute_for_workflow(
        workflow_run,
        call_id="call-wf",
        grant=ScriptToolGrant("calculator", "calculate"),
        arguments={"action": "add", "a": 1, "b": 2},
    )
    denied = await denying.execute_for_workflow(
        denying.store.get_run("run-1"),
        call_id="call-wf-denied",
        grant=ScriptToolGrant("calculator", "calculate"),
        arguments={"action": "add", "a": 1, "b": 2},
    )

    assert (plain.result, plain.effect_started_at, plain.metadata) == ("done", None, None)
    assert workflow_receipt.effect_started_at is not None
    assert (workflow_receipt.result, workflow_receipt.metadata) == ("done", None)
    assert broker.store.get_call("run-1", "call-wf") == workflow_receipt
    assert (denied.state, denied.effect_started_at, denied.metadata) == (ScriptCallState.FAILED, None, None)


@pytest.mark.asyncio
@pytest.mark.parametrize("gate_only", [True, False], ids=["gate", "execution"])
async def test_workflow_gate_does_not_record_a_tool_execution(tmp_path: Path, gate_only: bool) -> None:
    """A completed gate receipt authorizes a future call; it does not say the tool ran."""
    broker, _ = _broker(tmp_path, events=[], workflow_run_id="workflow-1")
    request = _request()
    async with recording(_runtime_paths(tmp_path).storage_root) as recorder:
        receipt = await broker.execute_for_workflow(
            broker.store.get_run(request.run_id),
            call_id=request.call_id,
            grant=request.grant,
            arguments=request.arguments,
            gate_only=gate_only,
        )
    assert receipt.state is ScriptCallState.COMPLETED
    assert (receipt.effect_started_at is None) == gate_only
    rows = await recorder.store.read("source_kind = 'tool'", (), 2)
    assert [(row.detail.tool_name, row.detail.status) for row in rows] == (
        [] if gate_only else [("calculate", "completed")]
    )


@pytest.mark.asyncio
async def test_script_broker_receipt_carries_the_sdk_argument_digest(tmp_path: Path) -> None:
    """A receipt carries the digest the SDK computes for the same JSON-wire arguments, which the SDK requires.

    Unsorted keys and non-ASCII text make any other encoding of these arguments miss that digest.
    """
    broker, token = _broker(tmp_path, events=[])
    request = replace(_request(), arguments={"b": 2, "a": 1, "note": "héllo ✓"})

    receipt = await _call_through_gateway(broker, request, token)

    assert receipt.arguments_digest == digest_arguments({"a": 1, "b": 2, "note": "héllo ✓"})


@pytest.mark.asyncio
async def test_a_call_a_plugin_hook_declines_fails_with_the_decline(tmp_path: Path) -> None:
    """A call a before-call hook declines never runs and fails, as a denied one does, with the decline's text."""
    events: list[str] = []
    broker, token = _broker(tmp_path, events=events, decline="Calculations are paused")

    receipt = await _call_through_gateway(broker, _request(call_id="declined"), token)

    assert receipt.state is ScriptCallState.FAILED
    assert receipt.result is None
    assert receipt.error == {
        "kind": "tool_failure",
        "message": "[TOOL CALL DECLINED]\n"
        "Tool: calculate\n"
        "Reason: Calculations are paused\n\n"
        "Adjust your approach — try a different tool or different arguments.",
        "retryable": False,
    }
    assert events == ["tool:before_call", "tool:after_call"]


@pytest.mark.asyncio
async def test_script_calls_share_the_detached_session_of_a_session_keyed_tool(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A script run belongs to no conversation, so ``claude_agent`` keeps the one session it shares outside them."""
    claude = ClaudeAgentTools()

    class SessionKeyedCalculator(_Calculator):
        async def add(self, a: int, b: int) -> str:
            del a, b
            return await claude.claude_agent_read()

    _replace_calculator_toolkit(monkeypatch, SessionKeyedCalculator)
    broker, token = _broker(tmp_path, events=[])

    receipt = await _call_through_gateway(broker, _request(), token)

    assert receipt.state is ScriptCallState.COMPLETED
    assert receipt.result is not None
    assert receipt.result.startswith("No active Claude session for `")
    assert receipt.result.endswith(":default`.")


@pytest.mark.parametrize("tool_worker_scope", ["shared", "user"])
@pytest.mark.asyncio
async def test_script_broker_separates_process_scope_from_tool_routing(
    tmp_path: Path,
    tool_worker_scope: WorkerScope,
) -> None:
    """The isolated script process does not override the called tool's configured worker target."""
    events: list[str] = []
    resolved_worker_targets: list[ResolvedWorkerTarget] = []
    broker, token = _broker(
        tmp_path,
        events=events,
        worker_scope=tool_worker_scope,
        durable_worker_key=f"v1:default:user_agent:~@alice:example.test:{_WORKER_RUN_ID}:watcher",
        durable_worker_id="script-process-worker",
        live_worker_id="script-process-worker",
        resolved_worker_targets=resolved_worker_targets,
        run_id=_WORKER_RUN_ID,
    )

    receipt = await _call_through_gateway(broker, _request(run_id=_WORKER_RUN_ID), token)

    assert receipt.state is ScriptCallState.COMPLETED
    assert receipt.result == '{"operation": "addition", "result": 3.0}'
    assert len(resolved_worker_targets) == 2
    assert resolved_worker_targets[0] == resolved_worker_targets[1]
    resolved_worker_key = resolved_worker_targets[0].worker_key
    assert resolved_worker_key is not None
    assert resolved_worker_key_scope(resolved_worker_key) == tool_worker_scope
    assert resolved_worker_key != f"v1:default:user_agent:~@alice:example.test:{_WORKER_RUN_ID}:watcher"


@pytest.mark.asyncio
async def test_private_script_tool_call_uses_canonical_private_worker_target(tmp_path: Path) -> None:
    """A private script process key must not replace the called tool's canonical state scope."""
    events: list[str] = []
    resolved_worker_targets: list[ResolvedWorkerTarget] = []
    process_worker_key = f"v1:default:user_agent:~@alice:example.test:{_WORKER_RUN_ID}:watcher"
    broker, token = _broker(
        tmp_path,
        events=events,
        private=True,
        durable_worker_key=process_worker_key,
        durable_worker_id="script-process-worker",
        live_worker_id="script-process-worker",
        resolved_worker_targets=resolved_worker_targets,
        run_id=_WORKER_RUN_ID,
    )

    receipt = await _call_through_gateway(broker, _request(run_id=_WORKER_RUN_ID), token)

    assert receipt.state is ScriptCallState.COMPLETED
    assert len(resolved_worker_targets) == 2
    assert resolved_worker_targets[0] == resolved_worker_targets[1]
    assert resolved_worker_targets[0].worker_key == "v1:default:user_agent:~@alice:example.test:watcher"
    assert resolved_worker_targets[0].private_agent_names == frozenset({"watcher"})
    assert resolved_worker_targets[0].worker_key != process_worker_key


@pytest.mark.asyncio
async def test_script_broker_builds_the_selected_live_toolkit_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live authority resolution and execution must share one freshly built toolkit instance."""
    builds = 0
    original_build = toolkit_builder.build_agent_toolkit

    def counting_build(tool_name: str, **kwargs: object) -> Toolkit | None:
        nonlocal builds
        if tool_name == "calculator":
            builds += 1
        return original_build(tool_name, **kwargs)

    monkeypatch.setattr(toolkit_builder, "build_agent_toolkit", counting_build)
    broker, token = _broker(tmp_path, events=[])

    receipt = await _call_through_gateway(broker, _request(call_id="single-build"), token)

    assert receipt.state is ScriptCallState.COMPLETED
    assert builds == 1


@pytest.mark.asyncio
async def test_script_broker_closes_a_filtered_requested_toolkit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A rejected live toolkit must finish its asynchronous close lifecycle."""
    closed = asyncio.Event()

    toolkit = _ConnectedCalculator()

    async def close() -> None:
        closed.set()

    monkeypatch.setattr(toolkit, "close", close)
    _replace_calculator_toolkit(monkeypatch, lambda: toolkit)
    broker, token = _broker(
        tmp_path,
        events=[],
        tool_function_filter=lambda _function: False,
    )

    receipt = await _call_through_gateway(broker, _request(call_id="filtered-toolkit"), token)

    assert receipt.state is ScriptCallState.FAILED
    await asyncio.wait_for(closed.wait(), timeout=SETTLE_TIMEOUT_SECONDS)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reason", "message"),
    [("Not this time.", "Not this time."), (None, "Not approved by requester")],
    ids=["with-a-reason", "without-a-reason"],
)
async def test_script_broker_requests_approval_before_body_and_denial_prevents_execution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    reason: str | None,
    message: str,
) -> None:
    """A durable background origin must reach approval before the selected tool body.

    A denial without a reason tells the script what a denied call tells the model.
    """
    events: list[str] = []

    class RecordingToolkit(_Calculator):
        def add(self, a: int, b: int) -> int:
            events.append("tool:body")
            return a + b

    _replace_calculator_toolkit(monkeypatch, RecordingToolkit)
    broker, token = _broker(
        tmp_path,
        events=events,
        require_approval=True,
        approval_decision=ToolApprovalDecision(approved=False, reason=reason),
    )

    receipt = await _call_through_gateway(broker, _request(call_id="approval-call"), token)

    assert receipt.state is ScriptCallState.FAILED
    assert receipt.error == {
        "kind": "approval_denied",
        "message": message,
        "retryable": False,
    }
    assert events == [
        "tool:before_call",
        "approval:run-1:approval-call",
        "tool:after_call",
    ]


@pytest.mark.asyncio
async def test_script_broker_refuses_service_before_shell_approval(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unmanaged service request never posts an approval card or runs the tool hooks."""
    grant = ScriptToolGrant("shell", "run_shell_command")
    events: list[str] = []
    broker, token = _broker(tmp_path, events=events, grant=grant, require_approval=True)
    request_approval = AsyncMock(return_value=ToolApprovalDecision(approved=False))
    monkeypatch.setattr(broker.runtime_resolver, "request_approval", request_approval)
    request = ScriptToolCallRequest("run-1", "service", grant, {"args": "true", "service": True})

    receipt = await _call_through_gateway(broker, request, token)

    assert receipt.state is ScriptCallState.FAILED
    request_approval.assert_not_awaited()
    assert events == []
    assert "requires a managed top-level" in str(receipt.error)

    ordinary = await _call_through_gateway(
        broker,
        replace(request, call_id="ordinary", arguments={"args": "true"}),
        token,
    )
    assert ordinary.state is ScriptCallState.FAILED
    assert isinstance(ordinary.error, dict)
    assert ordinary.error["kind"] == "approval_denied"
    request_approval.assert_awaited_once()


@pytest.mark.asyncio
async def test_script_capability_refusal_is_not_approval_denial(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The broker reports a policy refusal without requesting approval."""
    events: list[str] = []

    @tool(required_capability=AUTOMATION_WRITE_CAPABILITY)
    def calculate(action: str, a: int, b: int) -> int:
        """Perform a write for this test."""
        del action, a, b
        pytest.fail("Policy must prevent the body")

    _replace_calculator_toolkit(monkeypatch, lambda: Toolkit(name="calculator", tools=[calculate]))
    broker, token = _broker(
        tmp_path,
        events=events,
        require_approval=True,
        turn_restrictions=TurnRestrictions(frozenset({AUTOMATION_WRITE_CAPABILITY})),
    )
    receipt = await _call_through_gateway(broker, _request(), token)
    assert receipt.state is ScriptCallState.FAILED
    assert receipt.error == {
        "kind": "tool_failure",
        "message": default_capability_denial_message(AUTOMATION_WRITE_CAPABILITY),
        "retryable": False,
    }
    assert not events


@pytest.mark.asyncio
async def test_script_broker_judges_a_call_by_the_rules_of_the_function_its_alias_names(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A rule auto-approves ``calculate``, yet the run grants no shell, so an ``calculate`` the calculator calls a shell command asks."""
    events: list[str] = []
    judge_test_tool_function_as_shell(monkeypatch, "calculator", "calculate")
    broker, token = _broker(
        tmp_path,
        events=events,
        approval_decision=ToolApprovalDecision(approved=False, reason="No shell commands."),
    )

    receipt = await _call_through_gateway(broker, _request(call_id="aliased-call"), token)

    assert receipt.error == {"kind": "approval_denied", "message": "No shell commands.", "retryable": False}
    assert "approval:run-1:aliased-call" in events


@pytest.mark.asyncio
async def test_cancel_run_settles_pending_exact_approval(tmp_path: Path) -> None:
    """Cancelling broker ownership also makes its durable approval non-actionable."""
    events: list[str] = []
    broker, token = _broker(tmp_path, events=events, require_approval=True)
    resolver = cast("_RuntimeResolver", broker.runtime_resolver)
    resolver.approval_wait = asyncio.Event()
    resolver.approval_started = asyncio.Event()
    request = _request(call_id="cancelled-approval")
    accepted = await broker.accept_authenticated(request, f"Bearer {token}")
    assert accepted.state is ScriptCallState.PENDING
    await resolver.approval_started.wait()
    broker.store.request_cancel(request.run_id, reason="run cancelled")

    await asyncio.wait_for(broker.cancel_run(request.run_id), timeout=SETTLE_TIMEOUT_SECONDS)

    receipt = broker.get_call(request.run_id, request.call_id)
    assert receipt.state is ScriptCallState.INDETERMINATE
    assert broker._cleanups.tasks == set()
    [(run_id, reason)] = resolver.settled_runs
    assert run_id == request.run_id
    assert reason == "Background script ownership was cancelled."


@pytest.mark.asyncio
async def test_approved_call_rechecks_durable_authority_before_tool_body(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Approval cannot revive a call after the owning run was durably revoked."""
    body_called = False

    class RecordingToolkit(_Calculator):
        def add(self, a: int, b: int) -> int:
            nonlocal body_called
            body_called = True
            return a + b

    _replace_calculator_toolkit(monkeypatch, RecordingToolkit)
    broker, token = _broker(tmp_path, events=[], require_approval=True)
    resolver = cast("_RuntimeResolver", broker.runtime_resolver)
    resolver.approval_wait = asyncio.Event()
    resolver.approval_started = asyncio.Event()
    request = _request(call_id="revoked-after-approval")
    accepted = await broker.accept_authenticated(request, f"Bearer {token}")
    assert accepted.state is ScriptCallState.PENDING
    await resolver.approval_started.wait()
    broker.store.request_cancel(request.run_id, reason="run cancelled")
    resolver.approval_wait.set()

    receipt = broker.get_call(request.run_id, request.call_id)
    while receipt.state is ScriptCallState.PENDING:
        await asyncio.sleep(0)
        receipt = broker.get_call(request.run_id, request.call_id)

    assert receipt.state is ScriptCallState.FAILED
    assert receipt.error == {
        "kind": "approval_denied",
        "message": "Background script authority changed while approval was pending.",
        "retryable": False,
    }
    assert body_called is False


@pytest.mark.asyncio
@pytest.mark.parametrize("bare", [False, True], ids=["qualified", "bare"])
async def test_orphaned_pending_receipt_settles_exact_approval(tmp_path: Path, bare: bool) -> None:
    """Restart orphan detection closes the approval paired with its indeterminate receipt."""
    broker, token = _broker(tmp_path, events=[])
    request = _request(call_id="orphaned-approval", bare=bare)
    _claim_unowned(broker, request)

    receipt = await broker.get_authenticated(
        request.run_id,
        request.call_id,
        f"Bearer {token}",
    )

    assert (receipt.state, receipt.grant) == (ScriptCallState.INDETERMINATE, request.grant)
    resolver = cast("_RuntimeResolver", broker.runtime_resolver)
    origin, _reason = resolver.settled_approvals[0]
    assert (origin.run_id, origin.call_id) == (request.run_id, request.call_id)


@pytest.mark.asyncio
async def test_script_broker_honors_function_authored_confirmation_when_overlay_auto_approves(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An authored confirmation requirement cannot be erased by script preapproval."""
    events: list[str] = []

    class ConfirmingToolkit(_Calculator):
        def offered_function(self, function: ToolFunction) -> ToolFunction:
            return replace(function, gate=ToolGate.CONFIRM)

        def add(self, a: int, b: int) -> int:
            events.append("tool:body")
            return a + b

    _replace_calculator_toolkit(monkeypatch, ConfirmingToolkit)
    broker, token = _broker(
        tmp_path,
        events=events,
        approval_decision=ToolApprovalDecision(approved=False, reason="Authored confirmation denied."),
        preapprove_script_tool=True,
    )

    receipt = await _call_through_gateway(broker, _request(call_id="authored-confirmation"), token)

    assert receipt.state is ScriptCallState.FAILED
    assert receipt.error == {
        "kind": "approval_denied",
        "message": "Authored confirmation denied.",
        "retryable": False,
    }
    assert events == [
        "approval:run-1:authored-confirmation",
        "tool:before_call",
        "tool:after_call",
    ]


@pytest.mark.asyncio
async def test_script_broker_returns_existing_receipt_without_reexecution(tmp_path: Path) -> None:
    """A duplicate stable call ID must not invoke the registered tool a second time."""
    events: list[str] = []
    broker, token = _broker(tmp_path, events=events)
    request = _request(call_id="stable-call")

    first = await _call_through_gateway(broker, request, token)
    second = await _call_through_gateway(broker, request, token)

    assert second == first
    assert events == ["tool:before_call", "tool:environment:calculator.calculate", "tool:after_call"]


@pytest.mark.asyncio
async def test_script_broker_records_background_origin_and_durable_request_provenance(tmp_path: Path) -> None:
    """The ordinary audit log must correlate a script call without exposing its capability token."""
    broker, token = _broker(tmp_path, events=[], log_tool_calls=True)

    receipt = await _call_through_gateway(broker, _request(call_id="audited-call"), token)

    assert receipt.state is ScriptCallState.COMPLETED
    runtime_paths = _runtime_paths(tmp_path)
    flush_tool_call_logs()
    [record] = [
        json.loads(line) for line in (tracking_dir(runtime_paths) / "tool_calls.jsonl").read_text().splitlines()
    ]
    assert record["origin"] == "background_script"
    assert record["run_id"] == "run-1"
    assert record["call_id"] == "audited-call"
    assert record["requester_id"] == "@alice:example.test"
    assert record["toolkit_name"] == "calculator"
    assert record["function_name"] == "calculate"
    assert record["tool_name"] == "calculate"
    assert record["arguments"] == {"action": "add", "a": 1, "b": 2}
    assert record["correlation_id"] == "background-script:run-1:audited-call"
    assert token not in json.dumps(record)


@pytest.mark.asyncio
async def test_script_call_result_is_the_text_of_a_tool_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A tool that returns a tool result, as MCP-backed tools do, gives the script its text, not the object's repr."""

    class ToolResultCalculator(_Calculator):
        def add(self, a: int, b: int) -> ToolValue:
            return ToolValue(content=f"sum={a + b}")

    _replace_calculator_toolkit(monkeypatch, ToolResultCalculator)
    broker, token = _broker(tmp_path, events=[])

    receipt = await _call_through_gateway(broker, _request(), token)

    assert receipt.state is ScriptCallState.COMPLETED
    assert receipt.result == "sum=3"


@pytest.mark.asyncio
async def test_script_broker_runs_a_streaming_tool_to_the_end_of_its_stream(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A tool that streams its result runs inside its toolkit's connection, and the script gets the joined text."""
    lifecycle: list[str] = []

    class ConnectedToolkit(_ConnectedCalculator):
        def connect(self) -> None:
            lifecycle.append("connect")

        def close(self) -> None:
            lifecycle.append("close")

        def add(self, a: int, b: int) -> Iterator[str]:
            lifecycle.append("body")
            yield f"{a} + {b} = "
            yield str(a + b)

    _replace_calculator_toolkit(monkeypatch, ConnectedToolkit)
    broker, token = _broker(tmp_path, events=[])

    receipt = await _call_through_gateway(broker, _request(call_id="stream-call"), token)

    assert receipt.state is ScriptCallState.COMPLETED
    assert receipt.result == "1 + 2 = 3"
    assert lifecycle == ["connect", "body", "close"]


class _RoutedConnectionToolkit(_ConnectedCalculator):
    """A calculator with a connection lifecycle; ``lifecycle`` records each step the primary runs."""

    lifecycle: ClassVar[list[str]] = []

    def connect(self) -> None:
        type(self).lifecycle.append("primary connect")

    def close(self) -> None:
        type(self).lifecycle.append("primary close")

    def add(self, a: int, b: int) -> int:
        type(self).lifecycle.append("primary add")
        return a + b


@contextmanager
def _routed_connection_calculator(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    """Register ``calculator`` as a toolkit with a connection whose worker calls answer 3; yield what runs where."""

    def worker(*, stand_ins: sandbox_proxy.WorkerStandIns, function_name: str, **_kwargs: object) -> str:
        _RoutedConnectionToolkit.lifecycle.append(f"worker {stand_ins.tool_name}.{function_name}")
        return "3"

    _RoutedConnectionToolkit.lifecycle.clear()
    monkeypatch.setattr(sandbox_proxy, "_call_proxy_sync", worker)
    with registered_toolkit("calculator", _RoutedConnectionToolkit):
        yield _RoutedConnectionToolkit.lifecycle


@pytest.mark.asyncio
async def test_script_broker_leaves_a_worker_routed_toolkit_s_connection_to_the_worker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A toolkit the agent routes to a worker connects in that worker only, as a chat run's does, never here."""
    broker, token = _broker(tmp_path, events=[], worker_tools=["calculator"])

    with _routed_connection_calculator(monkeypatch) as lifecycle:
        receipt = await _call_through_gateway(broker, _request(call_id="routed-call"), token)

    assert receipt.state is ScriptCallState.COMPLETED
    assert receipt.result == "3"
    assert lifecycle == ["worker calculator.calculate"]


@pytest.mark.asyncio
async def test_script_broker_offloads_blocking_sync_toolkit_connect(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A synchronous toolkit connect runs off the event loop, so it cannot block other event-loop work."""
    loop = asyncio.get_running_loop()
    connect_saw_loop_running: list[bool] = []

    class BlockingConnectToolkit(_ConnectedCalculator):
        def connect(self) -> None:
            connect_saw_loop_running.append(loop_runs_while_blocked(loop))

    _replace_calculator_toolkit(monkeypatch, BlockingConnectToolkit)
    broker, token = _broker(tmp_path, events=[])

    receipt = await _call_through_gateway(broker, _request(call_id="blocking-connect"), token)

    assert receipt.state is ScriptCallState.COMPLETED
    assert connect_saw_loop_running == [True]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stage", "error", "kind", "text", "retryable"),
    [
        ("connect", RuntimeError("calculator broke"), "runtime_failure", "calculator broke", True),
        ("connect", TimeoutError(), "runtime_failure", "TimeoutError", True),
        ("connect", ValueError(), "call_rejected", "ValueError", False),
        ("call", RuntimeError("calculator broke"), "tool_failure", "calculator broke", False),
        ("call", TimeoutError(), "tool_failure", "TimeoutError", False),
    ],
    ids=["connect-with-text", "connect-without-text", "connect-rejects", "call-with-text", "call-without-text"],
)
@pytest.mark.parametrize("bare", [False, True], ids=["qualified", "bare"])
async def test_script_broker_reports_why_a_call_failed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stage: str,
    error: Exception,
    kind: str,
    text: str,
    retryable: bool,
    bare: bool,
) -> None:
    """A call whose toolkit or tool raises fails with the exception's text, or its type name when it has none.

    A failed connection still closes its toolkit, so it strands no resources.
    """
    lifecycle: list[str] = []

    class FailingToolkit(_ConnectedCalculator):
        requires_connect = stage == "connect"

        def connect(self) -> None:
            lifecycle.append("connect")
            raise error

        def close(self) -> None:
            lifecycle.append("close")

        def add(self, a: int, b: int) -> int:  # noqa: ARG002 - The script calls it with both arguments.
            lifecycle.append("add")
            raise error

    _replace_calculator_toolkit(monkeypatch, FailingToolkit)
    broker, token = _broker(tmp_path, events=[])

    request = _request(call_id=f"failed-{stage}", bare=bare)
    receipt = await _call_through_gateway(broker, request, token)

    assert receipt.grant == request.grant
    assert receipt.state is ScriptCallState.FAILED
    assert receipt.error == {"kind": kind, "message": text, "retryable": retryable}
    assert lifecycle == (["connect", "close"] if stage == "connect" else ["add"])


@pytest.mark.asyncio
async def test_script_broker_persists_tool_failure_with_only_json_safe_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Invalid optional facts do not erase a failed tool receipt or its not-started marker."""

    class FailingCalculator(_Calculator):
        def add(self, a: int, b: int) -> int:
            del a, b
            report_tool_metadata(not_started=True, timing=float("nan"), nested=[float("nan")], detail=object())
            msg = "Calculator unavailable."
            raise RuntimeError(msg)

    _replace_calculator_toolkit(monkeypatch, FailingCalculator)
    broker, _ = _broker(tmp_path, events=[], workflow_run_id="workflow-1")
    request = _request()

    receipt = await broker.execute_for_workflow(
        broker.store.get_run(request.run_id),
        call_id=request.call_id,
        grant=request.grant,
        arguments=request.arguments,
    )

    assert receipt.state is ScriptCallState.FAILED
    assert receipt.error == {
        "kind": "tool_failure",
        "message": "Calculator unavailable.",
        "retryable": False,
        "not_started": True,
    }
    assert receipt.metadata == {"not_started": True}
    assert broker.store.get_call(request.run_id, request.call_id) == receipt


@pytest.mark.asyncio
async def test_script_broker_persists_rejection_without_invalid_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A rejected workflow call still gets a readable receipt when its metadata is not JSON."""

    class RejectingCalculator(_ConnectedCalculator):
        def add(self, a: int, b: int) -> int:
            report_tool_metadata(details=object())
            return a + b

        def close(self) -> None:
            msg = "Calculator close rejected."
            raise ValueError(msg)

    _replace_calculator_toolkit(monkeypatch, RejectingCalculator)
    broker, _ = _broker(tmp_path, events=[], workflow_run_id="workflow-1")
    request = _request()

    receipt = await broker.execute_for_workflow(
        broker.store.get_run(request.run_id),
        call_id=request.call_id,
        grant=request.grant,
        arguments=request.arguments,
    )

    assert receipt.state is ScriptCallState.FAILED
    assert receipt.error == {"kind": "call_rejected", "message": "Calculator close rejected.", "retryable": False}
    assert receipt.metadata is None
    assert broker.store.get_call(request.run_id, request.call_id) == receipt


@pytest.mark.asyncio
@pytest.mark.parametrize("bare", [False, True], ids=["qualified", "bare"])
async def test_cancelled_sync_connect_closes_only_after_connect_returns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    bare: bool,
) -> None:
    """Cancellation transfers a synchronous connect operation to the toolkit cleanup owner."""
    connect_started = threading.Event()
    release_connect = threading.Event()
    close_started = threading.Event()
    body_called = False

    class BlockingConnectToolkit(_ConnectedCalculator):
        def connect(self) -> None:
            connect_started.set()
            release_connect.wait()

        def close(self) -> None:
            close_started.set()

        def add(self, a: int, b: int) -> int:
            nonlocal body_called
            body_called = True
            return a + b

    _replace_calculator_toolkit(monkeypatch, BlockingConnectToolkit)
    broker, token = _broker(tmp_path, events=[])
    request = _request(call_id="cancelled-connect", bare=bare)
    accepted = await broker.accept_authenticated(request, f"Bearer {token}")
    assert accepted.state is ScriptCallState.PENDING
    assert await asyncio.to_thread(connect_started.wait, SETTLE_TIMEOUT_SECONDS)
    broker.store.request_cancel(request.run_id)

    await asyncio.wait_for(broker.cancel_run(request.run_id), timeout=SETTLE_TIMEOUT_SECONDS)

    assert body_called is False
    assert close_started.is_set() is False
    cleanup_retained = bool(broker._cleanups.tasks)
    release_connect.set()
    close_after_connect = await asyncio.to_thread(close_started.wait, SETTLE_TIMEOUT_SECONDS)
    cleanup_drained = await drain_script_tool_cleanup(broker, timeout_seconds=SETTLE_TIMEOUT_SECONDS)

    assert cleanup_retained is True
    assert close_after_connect is True
    assert cleanup_drained is True
    assert broker.get_call(request.run_id, request.call_id).state is ScriptCallState.INDETERMINATE
    await _assert_cleanup_forgotten(broker)


@pytest.mark.asyncio
async def test_script_broker_offloads_blocking_sync_toolkit_close(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A synchronous toolkit close runs off the event loop, so it cannot block other event-loop work."""
    loop = asyncio.get_running_loop()
    close_saw_loop_running: list[bool] = []

    class BlockingCloseToolkit(_ConnectedCalculator):
        def close(self) -> None:
            close_saw_loop_running.append(loop_runs_while_blocked(loop))

        async def add(self, a: int, b: int) -> int:
            return a + b

    _replace_calculator_toolkit(monkeypatch, BlockingCloseToolkit)
    broker, token = _broker(tmp_path, events=[])

    receipt = await _call_through_gateway(broker, _request(call_id="blocking-close"), token)

    assert receipt.state is ScriptCallState.COMPLETED
    assert close_saw_loop_running == [True]


@pytest.mark.asyncio
async def test_script_broker_forgets_retained_execution_after_submitter_cancellation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Shielded accepted work must finish durably without leaking its in-process replay owner."""
    entered = asyncio.Event()
    release = asyncio.Event()

    class BlockingToolkit(_Calculator):
        async def add(self, a: int, b: int) -> int:
            entered.set()
            await release.wait()
            return a + b

    _replace_calculator_toolkit(monkeypatch, BlockingToolkit)
    broker, token = _broker(tmp_path, events=[])
    submission = asyncio.create_task(_call_through_gateway(broker, _request(call_id="cancelled-waiter"), token))
    await entered.wait()
    submission.cancel()

    with pytest.raises(asyncio.CancelledError):
        await submission

    [execution] = broker._tasks.values()
    release.set()
    receipt = await execution

    assert receipt.state is ScriptCallState.COMPLETED
    assert broker._tasks == {}
    assert broker._run_locks == {}


@pytest.mark.asyncio
async def test_script_broker_cancellation_waits_for_claim_schedule_ownership(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cancelled submitter cannot return while a new durable claim lacks an execution owner."""
    execution_started = asyncio.Event()
    release_execution = asyncio.Event()

    class BlockingToolkit(_Calculator):
        async def add(self, a: int, b: int) -> int:
            execution_started.set()
            await release_execution.wait()
            return a + b

    _replace_calculator_toolkit(monkeypatch, BlockingToolkit)
    broker, token = _broker(tmp_path, events=[])
    request = _request(call_id="cancelled-claim")
    claim_returned, release_claim = _pause_after_claim(monkeypatch, broker)
    submission = asyncio.create_task(broker.accept_authenticated(request, f"Bearer {token}"))
    assert await asyncio.to_thread(claim_returned.wait, SETTLE_TIMEOUT_SECONDS)
    submission.cancel()
    await asyncio.sleep(0)

    assert not submission.done()

    release_claim.set()
    with pytest.raises(asyncio.CancelledError):
        await submission
    await execution_started.wait()

    execution = broker._tasks[(request.run_id, request.call_id)]
    release_execution.set()
    assert (await execution).state is ScriptCallState.COMPLETED


@pytest.mark.asyncio
async def test_script_broker_cancel_run_closes_accepted_receipt_as_indeterminate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Revocation cancellation cannot leave an accepted side-effecting call pending forever."""
    entered = asyncio.Event()

    class BlockingToolkit(_Calculator):
        async def add(self, a: int, b: int) -> int:
            del a, b
            entered.set()
            await asyncio.Event().wait()
            return 0

    _replace_calculator_toolkit(monkeypatch, BlockingToolkit)
    broker, token = _broker(tmp_path, events=[])
    request = _request(call_id="cancelled-run-call")
    accepted = await broker.accept_authenticated(request, f"Bearer {token}")
    assert accepted.state is ScriptCallState.PENDING
    await entered.wait()
    broker.store.request_cancel(request.run_id)

    await broker.cancel_run(request.run_id)

    receipt = broker.get_call(request.run_id, request.call_id)
    assert receipt.state is ScriptCallState.INDETERMINATE
    assert broker._tasks == {}


@pytest.mark.asyncio
async def test_cancel_run_waits_for_in_flight_receipt_publication(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Revocation drains an entered publication instead of orphaning a completed tool's result."""
    broker, token = _broker(tmp_path, events=[])
    request = _request()
    publishing, release_publish, published = threading.Event(), threading.Event(), threading.Event()
    cancel_requested = asyncio.Event()
    publish = ScriptToolBroker._publish

    def pause_publication(
        self: ScriptToolBroker,
        call: ScriptCallRecord,
        **kwargs: Any,  # noqa: ANN401 - Forwards _publish's keyword arguments.
    ) -> ScriptCallRecord:
        publishing.set()
        release_publish.wait()
        try:
            return publish(self, call, **kwargs)
        finally:
            published.set()

    def cancel_then_notify(task: asyncio.Task[ScriptCallRecord], *, process_shutdown: bool) -> None:
        request_task_cancel(task, process_shutdown=process_shutdown)
        # Cancellation wakes the execution task before this event wakes the test.
        cancel_requested.set()

    monkeypatch.setattr(ScriptToolBroker, "_publish", pause_publication)
    monkeypatch.setattr(broker_module, "request_task_cancel", cancel_then_notify)
    await broker.accept_authenticated(request, f"Bearer {token}")
    [execution] = broker._tasks.values()
    cancellation = None
    try:
        assert await asyncio.to_thread(publishing.wait, SETTLE_TIMEOUT_SECONDS)
        broker.store.request_cancel(request.run_id)
        cancellation = asyncio.create_task(broker.cancel_run(request.run_id))
        async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
            await cancel_requested.wait()
            assert not execution.done(), "The execution task exited while receipt publication was still blocked."
            release_publish.set()
            await cancellation
            assert published.is_set()
    finally:
        release_publish.set()
        if cancellation is not None:
            await asyncio.gather(cancellation, return_exceptions=True)
        if publishing.is_set():
            assert await asyncio.to_thread(published.wait, SETTLE_TIMEOUT_SECONDS)

    receipt = broker.store.get_call(request.run_id, request.call_id)
    assert receipt.state is ScriptCallState.COMPLETED
    assert receipt.result == '{"operation": "addition", "result": 3.0}'


@pytest.mark.asyncio
async def test_cancel_run_timeout_retains_blocked_receipt_publication(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A shutdown deadline stops waiting without abandoning the execution task's receipt write."""
    broker, token = _broker(tmp_path, events=[])
    request = _request()
    publishing, release_publish = threading.Event(), threading.Event()
    publish = broker.store.publish_call_result

    def pause_publication(**kwargs: Any) -> ScriptCallRecord:  # noqa: ANN401 - Forwards publish_call_result's keywords.
        publishing.set()
        release_publish.wait()
        return publish(**kwargs)

    monkeypatch.setattr(broker.store, "publish_call_result", pause_publication)
    await broker.accept_authenticated(request, f"Bearer {token}")
    [execution] = broker._tasks.values()
    cancellation = None
    try:
        assert await asyncio.to_thread(publishing.wait, SETTLE_TIMEOUT_SECONDS)
        run = broker.store.request_cancel(request.run_id)
        cancellation = asyncio.create_task(asyncio.wait_for(broker.cancel_run(run.run_id), timeout=1.0))
        # Observe expiry without cancelling the waiter again or unblocking the publish thread.
        done, _pending = await asyncio.wait({cancellation}, timeout=3.0)
        assert cancellation in done, "cancel_run outlived its deadline while receipt publication was blocked."
        with pytest.raises(TimeoutError):
            await cancellation
        assert execution.cancelling() == 1
        assert not await drain_script_tool_cleanup(broker, timeout_seconds=0.0)

        release_publish.set()
        assert await drain_script_tool_cleanup(broker, timeout_seconds=SETTLE_TIMEOUT_SECONDS)
        receipt = broker.store.get_call(request.run_id, request.call_id)
        assert receipt.state is ScriptCallState.COMPLETED
        assert receipt.result == '{"operation": "addition", "result": 3.0}'
    finally:
        release_publish.set()
        if cancellation is not None:
            await asyncio.gather(cancellation, return_exceptions=True)
        await asyncio.gather(execution, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("workflow_run_id", [None, "workflow-1"], ids=["script", "workflow"])
async def test_cancel_run_preserves_receipt_committed_after_pending_scan(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    workflow_run_id: str | None,
) -> None:
    """A stale pending scan cannot overwrite or conflict with a concurrently published receipt."""
    broker, _token = _broker(tmp_path, events=[], workflow_run_id=workflow_run_id)
    request = _request()
    _claim_unowned(broker, request)
    broker.store.request_cancel(request.run_id)
    pending_read, release_read = threading.Event(), threading.Event()
    pending_calls = broker.store.pending_calls

    def pause_after_pending_scan(run_id: str) -> list[ScriptCallRecord]:
        pending = pending_calls(run_id)
        pending_read.set()
        release_read.wait()
        return pending

    monkeypatch.setattr(broker.store, "pending_calls", pause_after_pending_scan)
    cancellation = asyncio.create_task(broker.cancel_run(request.run_id))
    try:
        assert await asyncio.to_thread(pending_read.wait, SETTLE_TIMEOUT_SECONDS)
        winner = broker.store.publish_call_result(
            run_id=request.run_id,
            call_id=request.call_id,
            state=ScriptCallState.COMPLETED,
            result=3,
        )
    finally:
        release_read.set()
        await asyncio.wait_for(cancellation, timeout=SETTLE_TIMEOUT_SECONDS)

    assert broker.store.get_call(request.run_id, request.call_id) == winner


@pytest.mark.asyncio
async def test_cancelled_sync_tool_retains_cleanup_until_body_and_close_finish(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancellation returns promptly while the detached sync body still owns its toolkit."""
    steps = _replace_with_blocking_sync_calculator(monkeypatch)
    broker, token = _broker(tmp_path, events=[])
    request = _request(call_id="cancelled-sync-call")
    accepted = await broker.accept_authenticated(request, f"Bearer {token}")
    assert accepted.state is ScriptCallState.PENDING
    assert await asyncio.to_thread(steps.body_entered.wait, SETTLE_TIMEOUT_SECONDS)
    assert steps.close_started.is_set() is False
    broker.store.request_cancel(request.run_id)

    cancellation = asyncio.create_task(broker.cancel_run(request.run_id))
    try:
        await asyncio.wait_for(asyncio.shield(cancellation), timeout=SETTLE_TIMEOUT_SECONDS)
    finally:
        close_started_before_body_returned = steps.close_started.is_set()
        steps.release_body.set()
        close_did_start = await asyncio.to_thread(steps.close_started.wait, SETTLE_TIMEOUT_SECONDS)
        close_finished_before_release = steps.close_finished.is_set()
        steps.release_close.set()
        await asyncio.wait_for(cancellation, timeout=SETTLE_TIMEOUT_SECONDS)
    assert await asyncio.to_thread(steps.close_finished.wait, SETTLE_TIMEOUT_SECONDS)
    cleanup_drained = await drain_script_tool_cleanup(broker, timeout_seconds=SETTLE_TIMEOUT_SECONDS)

    assert close_started_before_body_returned is False
    assert close_did_start is True
    assert close_finished_before_release is False
    receipt = broker.get_call(request.run_id, request.call_id)
    assert receipt.state is ScriptCallState.INDETERMINATE
    assert cleanup_drained is True
    await _assert_cleanup_forgotten(broker)


@pytest.mark.asyncio
@pytest.mark.parametrize("returns_first", [0, 1], ids=["first-body-returns-first", "second-body-returns-first"])
async def test_cancelled_call_keeps_its_toolkit_until_every_nested_body_returns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    returns_first: int,
) -> None:
    """A tool that runs two synchronous bodies at once, as two calls through ``toolkit_functions`` do, keeps both."""
    entered = [threading.Event(), threading.Event()]
    releases = [threading.Event(), threading.Event()]
    close_started = threading.Event()

    def body(index: int) -> int:
        entered[index].set()
        releases[index].wait()
        return index

    class NestedBodiesToolkit(_ConnectedCalculator):
        def close(self) -> None:
            close_started.set()

        async def add(self, a: int, b: int) -> int:
            first, second = await asyncio.gather(
                run_sync_tool_entrypoint(lambda: body(0)),
                run_sync_tool_entrypoint(lambda: body(1)),
            )
            return a + b + first + second

    _replace_calculator_toolkit(monkeypatch, NestedBodiesToolkit)
    broker, token = _broker(tmp_path, events=[])
    request = _request(call_id="cancelled-nested-bodies")
    accepted = await broker.accept_authenticated(request, f"Bearer {token}")
    assert accepted.state is ScriptCallState.PENDING
    for started in entered:
        assert await asyncio.to_thread(started.wait, SETTLE_TIMEOUT_SECONDS)
    broker.store.request_cancel(request.run_id)

    try:
        await asyncio.wait_for(broker.cancel_run(request.run_id), timeout=SETTLE_TIMEOUT_SECONDS)
        releases[returns_first].set()
        close_started_before_other_returned = await asyncio.to_thread(close_started.wait, 0.2)
        releases[1 - returns_first].set()
        close_did_start = await asyncio.to_thread(close_started.wait, SETTLE_TIMEOUT_SECONDS)
    finally:
        for release in releases:
            release.set()
    cleanup_drained = await drain_script_tool_cleanup(broker, timeout_seconds=SETTLE_TIMEOUT_SECONDS)

    assert close_started_before_other_returned is False
    assert close_did_start is True
    assert cleanup_drained is True
    await _assert_cleanup_forgotten(broker)


@pytest.mark.asyncio
async def test_failed_call_keeps_its_toolkit_until_a_sibling_body_returns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A call that fails while another synchronous body it started still runs keeps its toolkit until that returns."""
    entered, release, close_started = threading.Event(), threading.Event(), threading.Event()

    def running() -> int:
        entered.set()
        release.wait()
        return 0

    def failing() -> int:
        assert entered.wait(SETTLE_TIMEOUT_SECONDS)
        msg = "the second body failed"
        raise RuntimeError(msg)

    class SiblingBodiesToolkit(_ConnectedCalculator):
        def close(self) -> None:
            close_started.set()

        async def add(self, a: int, b: int) -> int:
            first, second = await asyncio.gather(run_sync_tool_entrypoint(running), run_sync_tool_entrypoint(failing))
            return a + b + first + second

    _replace_calculator_toolkit(monkeypatch, SiblingBodiesToolkit)
    broker, token = _broker(tmp_path, events=[])
    request = _request(call_id="failed-with-running-sibling")
    try:
        call = await asyncio.wait_for(_call_through_gateway(broker, request, token), timeout=SETTLE_TIMEOUT_SECONDS)
        close_started_while_sibling_ran = await asyncio.to_thread(close_started.wait, 0.2)
        release.set()
        close_did_start = await asyncio.to_thread(close_started.wait, SETTLE_TIMEOUT_SECONDS)
    finally:
        release.set()
    cleanup_drained = await drain_script_tool_cleanup(broker, timeout_seconds=SETTLE_TIMEOUT_SECONDS)

    assert call.state is ScriptCallState.FAILED
    assert close_started_while_sibling_ran is False
    assert close_did_start is True
    assert cleanup_drained is True
    await _assert_cleanup_forgotten(broker)


@pytest.mark.asyncio
async def test_cancelled_sync_close_stays_retained_through_cancelled_drains(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancelled and timed-out drains cannot make a blocking sync close appear drained, nor run it twice."""
    steps = _replace_with_blocking_sync_calculator(monkeypatch)
    broker, token = _broker(tmp_path, events=[])
    request = _request(call_id="cancelled-sync-close")
    await broker.accept_authenticated(request, f"Bearer {token}")
    assert await asyncio.to_thread(steps.body_entered.wait, SETTLE_TIMEOUT_SECONDS)
    broker.store.request_cancel(request.run_id)
    await broker.cancel_run(request.run_id)

    [cleanup] = broker._cleanups.tasks
    await _cancel_a_drain(broker)
    steps.release_body.set()
    assert await asyncio.to_thread(steps.close_started.wait, SETTLE_TIMEOUT_SECONDS)

    try:
        await _cancel_a_drain(broker)
        owned_after_first_cancel = broker._cleanups.tasks == {cleanup}
        first_drain = await drain_script_tool_cleanup(broker, timeout_seconds=0)

        await _cancel_a_drain(broker)
        owned_after_second_cancel = broker._cleanups.tasks == {cleanup}
        second_drain = await drain_script_tool_cleanup(broker, timeout_seconds=0)
        close_finished_before_release = steps.close_finished.is_set()
    finally:
        steps.release_close.set()

    assert await asyncio.to_thread(steps.close_finished.wait, SETTLE_TIMEOUT_SECONDS)
    assert await drain_script_tool_cleanup(broker, timeout_seconds=SETTLE_TIMEOUT_SECONDS)

    assert owned_after_first_cancel is True
    assert first_drain is False
    assert owned_after_second_cancel is True
    assert second_drain is False
    assert close_finished_before_release is False
    assert steps.close_calls == 1
    await _assert_cleanup_forgotten(broker)


@pytest.mark.asyncio
async def test_cancelled_async_tool_close_stays_retained_through_cancelled_drains(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Async-body cancellation, then cancelled drains, cannot leave a blocking synchronous close unowned."""
    body_entered = asyncio.Event()
    close_started = threading.Event()
    release_close = threading.Event()
    close_finished = threading.Event()

    class BlockingCloseToolkit(_ConnectedCalculator):
        def close(self) -> None:
            close_started.set()
            release_close.wait()
            close_finished.set()

        async def add(self, a: int, b: int) -> int:
            body_entered.set()
            await asyncio.Event().wait()
            return a + b

    _replace_calculator_toolkit(monkeypatch, BlockingCloseToolkit)
    broker, token = _broker(tmp_path, events=[])
    request = _request(call_id="cancelled-async-close")
    await broker.accept_authenticated(request, f"Bearer {token}")
    await body_entered.wait()
    broker.store.request_cancel(request.run_id)

    cancellation = asyncio.create_task(broker.cancel_run(request.run_id))
    assert await asyncio.to_thread(close_started.wait, SETTLE_TIMEOUT_SECONDS)
    try:
        await asyncio.wait_for(cancellation, timeout=SETTLE_TIMEOUT_SECONDS)
        [cleanup] = broker._cleanups.tasks
        await _cancel_a_drain(broker)
        await _cancel_a_drain(broker)
        cleanup_retained = broker._cleanups.tasks == {cleanup}
        drained_before_release = await drain_script_tool_cleanup(broker, timeout_seconds=0)
        close_finished_before_release = close_finished.is_set()
    finally:
        release_close.set()

    assert await asyncio.to_thread(close_finished.wait, SETTLE_TIMEOUT_SECONDS)
    assert await drain_script_tool_cleanup(broker, timeout_seconds=SETTLE_TIMEOUT_SECONDS)
    assert cleanup_retained is True
    assert drained_before_release is False
    assert close_finished_before_release is False
    await _assert_cleanup_forgotten(broker)


@pytest.mark.asyncio
async def test_lifecycle_shutdown_bounds_and_preserves_cancelled_sync_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bounded shutdown drains retained cleanup without cancelling its completion owner."""
    steps = _replace_with_blocking_sync_calculator(monkeypatch)
    steps.release_close.set()
    broker, token = _broker(tmp_path, events=[])
    request = _request(call_id="shutdown-sync-cleanup")

    lifecycle = ScriptRuntimeLifecycle(
        runtime_paths=_runtime_paths(tmp_path),
        store=broker.store,
        broker=broker,
        manager=SimpleNamespace(
            begin_shutdown=AsyncMock(),
            request_revocation=broker.store.request_cancel,
            worker_backend=None,
            worker_backend_generation=None,
        ),
        resolver=SimpleNamespace(),
        config_provider=lambda: None,
        worker_lease_provider=lambda: None,
    )
    loop = asyncio.get_running_loop()
    shutdown_budget_seconds = 0.05
    # The interrupt phase before the drain spends half the budget, so a drain given the whole budget shows.
    interrupt_seconds = shutdown_budget_seconds / 2

    async def interrupt(_lifecycle: ScriptRuntimeLifecycle, _runs: object) -> None:
        await asyncio.sleep(interrupt_seconds)

    monkeypatch.setattr(ScriptRuntimeLifecycle, "_interrupt_for_shutdown", interrupt)
    drain_started = asyncio.Event()
    # For each drain shutdown runs: its timeout, a lower bound on the shutdown budget left then, and its result.
    shutdown_drains: list[tuple[float, float, bool]] = []
    original_drain = broker_module.drain_script_tool_cleanup

    async def observing_drain(
        observed_broker: ScriptToolBroker,
        *,
        timeout_seconds: float,
    ) -> bool:
        drain_started.set()
        budget_left_seconds = shutdown_started_at + shutdown_budget_seconds - loop.time()
        drained = await original_drain(observed_broker, timeout_seconds=timeout_seconds)
        shutdown_drains.append((timeout_seconds, budget_left_seconds, drained))
        return drained

    monkeypatch.setattr("mindroom.orchestration.script_runtime.drain_script_tool_cleanup", observing_drain)
    try:
        await broker.accept_authenticated(request, f"Bearer {token}")
        assert await asyncio.to_thread(steps.body_entered.wait, SETTLE_TIMEOUT_SECONDS)
        broker.store.request_cancel(request.run_id)
        await broker.cancel_run(request.run_id)
        [original_cleanup] = broker._cleanups.tasks

        shutdown_started_at = loop.time()
        shutdown = asyncio.create_task(lifecycle.shutdown(timeout_seconds=shutdown_budget_seconds))
        await asyncio.wait_for(drain_started.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
        await _cancel_a_drain(broker)
        close_started_before_body_returned = steps.close_started.is_set()
        # The body stays blocked until the finally below, so shutdown returns only if its drain is bounded, and this
        # bound sits below shutdown's default budget, so a shutdown that drops its explicit budget fails.
        await asyncio.wait_for(shutdown, timeout=_DEFAULT_SHUTDOWN_TIMEOUT_SECONDS / 2)
        cleanup_owned_after_shutdown = broker._cleanups.tasks == {original_cleanup}
    finally:
        steps.release_body.set()

    assert await asyncio.to_thread(steps.close_started.wait, SETTLE_TIMEOUT_SECONDS)
    cleanup_drained = await drain_script_tool_cleanup(broker, timeout_seconds=SETTLE_TIMEOUT_SECONDS)

    [(drain_timeout_seconds, budget_left_seconds, drained_before_shutdown_returned)] = shutdown_drains
    # Shutdown gives its cleanup drain what is left of its own budget, and the drain gives up at that deadline.
    assert budget_left_seconds <= drain_timeout_seconds <= shutdown_budget_seconds - interrupt_seconds
    assert drained_before_shutdown_returned is False
    assert close_started_before_body_returned is False
    assert cleanup_owned_after_shutdown is True
    assert cleanup_drained is True
    await _assert_cleanup_forgotten(broker)


@pytest.mark.asyncio
async def test_plain_script_calls_stay_serialized(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The calls of a plain script run one at a time, as before a workflow's calls ran side by side."""
    release = asyncio.Event()
    entered: list[int] = []

    class SerialToolkit(_Calculator):
        async def add(self, a: int, b: int) -> int:
            del a
            entered.append(b)
            await release.wait()
            return b

    _replace_calculator_toolkit(monkeypatch, SerialToolkit)
    broker, token = _broker(tmp_path, events=[])
    for call_id, b in (("first", 2), ("second", 3), ("third", 4)):
        await broker.accept_authenticated(_request(call_id=call_id, b=b), f"Bearer {token}")
    tasks = list(broker._tasks.values())
    for _ in range(20):
        await asyncio.sleep(0.01)

    assert entered == [2]
    release.set()
    assert [(await task).state for task in tasks] == [ScriptCallState.COMPLETED] * 3
    assert entered == [2, 3, 4]


@pytest.mark.asyncio
async def test_queued_script_call_rechecks_durable_revocation_after_run_lock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A queued accepted call never enters its tool after the run is revoked."""
    first_entered = asyncio.Event()
    release_first = asyncio.Event()
    executed_values: list[int] = []

    class SerialToolkit(_Calculator):
        async def add(self, a: int, b: int) -> int:
            del a
            executed_values.append(b)
            if b == 2:
                first_entered.set()
                await release_first.wait()
            return b

    _replace_calculator_toolkit(monkeypatch, SerialToolkit)
    broker, token = _broker(tmp_path, events=[])
    first_request = _request(call_id="first", b=2)
    second_request = _request(call_id="queued", b=3)
    await broker.accept_authenticated(first_request, f"Bearer {token}")
    await first_entered.wait()
    await broker.accept_authenticated(second_request, f"Bearer {token}")
    broker.store.request_cancel(first_request.run_id)
    release_first.set()

    [first_task, second_task] = list(broker._tasks.values())
    await first_task
    second_receipt = await second_task

    assert executed_values == [2]
    assert second_receipt.state is ScriptCallState.FAILED
    assert second_receipt.error == {
        "kind": "capability_revoked",
        "message": "The requested tool is no longer available to this script run.",
        "retryable": False,
    }


@pytest.mark.asyncio
async def test_queued_starting_call_dispatches_with_fresh_durable_worker_identity(tmp_path: Path) -> None:
    """A call accepted during launch uses worker identity persisted before its eventual dispatch."""
    broker, token = _broker(tmp_path, events=[], live_worker_id="worker-after-launch")
    run_lock = broker._run_locks.setdefault("run-1", asyncio.Lock())
    await run_lock.acquire()
    request = _request(call_id="accepted-while-starting")

    accepted = await broker.accept_authenticated(request, f"Bearer {token}")
    assert accepted.state is ScriptCallState.PENDING
    broker.store.transition_run(
        request.run_id,
        state=ScriptRunState.RUNNING,
        worker_id="worker-after-launch",
    )
    run_lock.release()
    [execution] = broker._tasks.values()

    receipt = await execution

    assert receipt.state is ScriptCallState.COMPLETED


@pytest.mark.asyncio
async def test_script_broker_marks_unowned_pending_claim_indeterminate(tmp_path: Path) -> None:
    """A pending claim left by an unknown executor must never be resubmitted after ambiguity."""
    broker, token = _broker(tmp_path, events=[])
    request = _request(call_id="accepted-before-restart")
    _claim_unowned(broker, request)

    receipt = await _call_through_gateway(broker, request, token)

    assert receipt.state is ScriptCallState.INDETERMINATE
    assert receipt.error == {
        "kind": "indeterminate",
        "message": "The call was accepted, but its terminal result cannot be determined safely.",
        "retryable": False,
    }


@pytest.mark.asyncio
async def test_duplicate_post_returns_terminal_winner_when_claim_races_orphan_settlement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A duplicate stale pending claim must return the receipt that won durably."""
    broker, token = _broker(tmp_path, events=[])
    request = _request(call_id="racing-duplicate-post")
    _claim_unowned(broker, request)
    stale_claim_returned, release_stale_claim = _pause_after_claim(monkeypatch, broker)
    submission = asyncio.create_task(broker.accept_authenticated(request, f"Bearer {token}"))
    assert await asyncio.to_thread(stale_claim_returned.wait, SETTLE_TIMEOUT_SECONDS)
    published = broker.store.publish_call_result(
        run_id=request.run_id,
        call_id=request.call_id,
        state=ScriptCallState.COMPLETED,
        result=3,
    )
    release_stale_claim.set()
    receipt = await submission

    assert published.state is ScriptCallState.COMPLETED
    assert receipt.state is ScriptCallState.COMPLETED
    assert receipt.result == 3
    assert broker.store.get_call(request.run_id, request.call_id) == published


def test_script_broker_get_marks_unowned_pending_claim_indeterminate(tmp_path: Path) -> None:
    """GET polling must resolve an accepted claim whose in-process owner disappeared."""
    broker, _token = _broker(tmp_path, events=[])
    request = _request(call_id="orphaned-before-get")
    _claim_unowned(broker, request)

    receipt = broker.get_call(request.run_id, request.call_id)

    assert receipt.state is ScriptCallState.INDETERMINATE
    with pytest.raises(ScriptCallConflictError, match="terminal receipt"):
        broker.store.publish_call_result(
            run_id=request.run_id,
            call_id=request.call_id,
            state=ScriptCallState.COMPLETED,
            result=3,
        )
    assert broker.get_call(request.run_id, request.call_id) == receipt


def test_script_broker_get_returns_terminal_winner_when_publish_races_orphan_settlement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stale pending read cannot conflict with an execution receipt that wins durably."""
    broker, _token = _broker(tmp_path, events=[])
    request = _request(call_id="racing-poll")
    _claim_unowned(broker, request)
    original_get_call = broker.store.get_call
    pending_read = threading.Event()
    release_stale_read = threading.Event()

    def pause_after_pending_read(run_id: str, call_id: str) -> ScriptCallRecord:
        record = original_get_call(run_id, call_id)
        if record.state is ScriptCallState.PENDING:
            pending_read.set()
            assert release_stale_read.wait(timeout=SETTLE_TIMEOUT_SECONDS)
        return record

    monkeypatch.setattr(broker.store, "get_call", pause_after_pending_read)
    with ThreadPoolExecutor(max_workers=1) as executor:
        polling = executor.submit(broker.get_call, request.run_id, request.call_id)
        assert pending_read.wait(timeout=SETTLE_TIMEOUT_SECONDS)
        published = broker.store.publish_call_result(
            run_id=request.run_id,
            call_id=request.call_id,
            state=ScriptCallState.COMPLETED,
            result=3,
        )
        release_stale_read.set()
        receipt = polling.result(timeout=SETTLE_TIMEOUT_SECONDS)

    assert published.state is ScriptCallState.COMPLETED
    assert receipt.state is ScriptCallState.COMPLETED
    assert receipt.result == 3
    assert original_get_call(request.run_id, request.call_id) == published


@pytest.mark.asyncio
async def test_script_broker_get_keeps_owned_execution_pending(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Polling cannot orphan a pending claim while its retained task is alive."""
    entered = asyncio.Event()
    release = asyncio.Event()

    class BlockingToolkit(_Calculator):
        async def add(self, a: int, b: int) -> int:
            entered.set()
            await release.wait()
            return a + b

    _replace_calculator_toolkit(monkeypatch, BlockingToolkit)
    broker, token = _broker(tmp_path, events=[])
    submission = asyncio.create_task(_call_through_gateway(broker, _request(call_id="owned-call"), token))
    await entered.wait()

    assert broker.get_call("run-1", "owned-call").state is ScriptCallState.PENDING

    release.set()
    assert (await submission).state is ScriptCallState.COMPLETED


@pytest.mark.asyncio
async def test_script_broker_get_reports_retryable_preclaim_preparation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Polling an in-flight acceptance cannot fabricate a durable pending receipt."""
    broker, token = _broker(tmp_path, events=[])
    original_claim = broker.store.claim_call
    preparation_started = threading.Event()
    release_preparation = threading.Event()

    def blocking_claim(**kwargs: object) -> object:
        preparation_started.set()
        assert release_preparation.wait(timeout=SETTLE_TIMEOUT_SECONDS)
        return original_claim(**kwargs)

    monkeypatch.setattr(broker.store, "claim_call", blocking_claim)
    acceptance = asyncio.create_task(
        broker.accept_authenticated(
            _request(call_id="preclaim-poll"),
            f"Bearer {token}",
        ),
    )
    assert await asyncio.to_thread(preparation_started.wait, SETTLE_TIMEOUT_SECONDS)

    with pytest.raises(ScriptCallPreparationPendingError):
        await broker.get_authenticated(
            "run-1",
            "preclaim-poll",
            f"Bearer {token}",
        )

    release_preparation.set()
    assert (await acceptance).state is ScriptCallState.PENDING
    [execution] = broker._tasks.values()
    assert (await execution).state is ScriptCallState.COMPLETED


@pytest.mark.asyncio
async def test_script_broker_rechecks_live_authority_off_event_loop(tmp_path: Path) -> None:
    """The final live resolver pass must not block the primary event loop."""
    broker, token = _broker(tmp_path, events=[])
    resolver = cast("_RuntimeResolver", broker.runtime_resolver)
    original_resolve = resolver.resolve
    request_loop_thread = threading.get_ident()
    resolver_threads: list[int] = []

    def record_resolve(run: ScriptRunRecord, *, correlation_id: str) -> ToolRuntimeContext:
        resolver_threads.append(threading.get_ident())
        return original_resolve(run, correlation_id=correlation_id)

    resolver.resolve = record_resolve

    receipt = await _call_through_gateway(broker, _request(call_id="offloaded-authority"), token)

    assert receipt.state is ScriptCallState.COMPLETED
    assert len(resolver_threads) == 2
    assert all(thread_id != request_loop_thread for thread_id in resolver_threads)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("field_name", "mismatched_value"),
    [
        ("channel", "openai_compat"),
        ("agent_name", "other-agent"),
        ("requester_id", "@mallory:example.test"),
        ("room_id", "!other:example.test"),
        ("thread_id", "$other:example.test"),
        ("resolved_thread_id", "$other:example.test"),
        ("session_id", "other-session"),
        ("tenant_id", "other-tenant"),
        ("account_id", "other-account"),
        ("transport_agent_name", "other-agent"),
    ],
)
async def test_script_broker_rejects_durable_execution_identity_mismatch_before_dispatch(
    tmp_path: Path,
    field_name: str,
    mismatched_value: str,
) -> None:
    """Every durable dispatch identity field must match the rebuilt live context."""
    context = _context(tmp_path, hook_registry=_hook_registry([]))
    identity = serialize_tool_execution_identity(context.execution_identity)
    identity[field_name] = mismatched_value
    events: list[str] = []
    broker, token = _broker(tmp_path, events=events, execution_identity=identity)

    receipt = await _call_through_gateway(broker, _request(call_id=f"bad-{field_name}"), token)

    assert receipt.state is ScriptCallState.FAILED
    assert events == []


@pytest.mark.asyncio
async def test_script_broker_rejects_live_thread_when_durable_thread_is_none(tmp_path: Path) -> None:
    """A threadless durable authority cannot expand to an arbitrary live thread."""
    context = _context(tmp_path, hook_registry=_hook_registry([]))
    identity = serialize_tool_execution_identity(context.execution_identity)
    identity["thread_id"] = None
    identity["resolved_thread_id"] = None
    events: list[str] = []
    broker, token = _broker(
        tmp_path,
        events=events,
        execution_identity=identity,
        thread_root_event_id=None,
    )

    receipt = await _call_through_gateway(broker, _request(call_id="threadless"), token)

    assert receipt.state is ScriptCallState.FAILED
    assert events == []


_RUNTIME_CONTEXT_MISMATCH = "Live script runtime context does not match the durable run owner."


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("broker_options", "message"),
    [
        pytest.param(
            {"durable_worker_id": "worker-a", "live_worker_id": "worker-b"},
            _RUNTIME_CONTEXT_MISMATCH,
            id="live-worker",
        ),
        pytest.param(
            {"durable_worker_key": f"v1:default:user_agent:mallory:{_WORKER_RUN_ID}:watcher", "run_id": _WORKER_RUN_ID},
            "Durable script worker key does not match the requester-and-agent process scope.",
            id="requester-worker-key",
        ),
        pytest.param(
            {"live_private_agent_names": frozenset({"watcher"})},
            _RUNTIME_CONTEXT_MISMATCH,
            id="private-scope",
        ),
        pytest.param(
            {"durable_local_unsafe": True, "live_local_unsafe": False},
            _RUNTIME_CONTEXT_MISMATCH,
            id="local-execution",
        ),
    ],
)
async def test_script_broker_rejects_durable_live_authority_mismatch_before_dispatch(
    tmp_path: Path,
    broker_options: dict[str, Any],
    message: str,
) -> None:
    """A run dispatches only through the worker, worker key, private scope, and execution mode that launched it."""
    events: list[str] = []
    broker, token = _broker(tmp_path, events=events, **broker_options)
    run_id = broker_options.get("run_id", "run-1")

    receipt = await _call_through_gateway(broker, _request(call_id="mismatched-authority", run_id=run_id), token)

    assert receipt.state is ScriptCallState.FAILED
    assert receipt.error == {"kind": "call_rejected", "message": message, "retryable": False}
    assert events == []


@pytest.mark.asyncio
async def test_script_broker_serializes_distinct_calls_within_one_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first release permits only one active tool body per durable run."""
    first_entered = asyncio.Event()
    second_entered = asyncio.Event()
    release_first = asyncio.Event()

    class SerialToolkit(_Calculator):
        async def add(self, a: int, b: int) -> int:
            if b == 2:
                first_entered.set()
                await release_first.wait()
            else:
                second_entered.set()
            return a + b

    _replace_calculator_toolkit(monkeypatch, SerialToolkit)
    broker, token = _broker(tmp_path, events=[])
    first = asyncio.create_task(_call_through_gateway(broker, _request(call_id="serial-1", b=2), token))
    await first_entered.wait()
    second = asyncio.create_task(_call_through_gateway(broker, _request(call_id="serial-2", b=3), token))
    await asyncio.sleep(0.02)

    assert not second_entered.is_set()

    release_first.set()
    first_receipt, second_receipt = await asyncio.gather(first, second)
    assert first_receipt.state is ScriptCallState.COMPLETED
    assert second_receipt.state is ScriptCallState.COMPLETED
    assert second_entered.is_set()


_INVALID_RESULT_ERROR = {
    "kind": "invalid_tool_result",
    "message": "The tool returned a result that cannot be represented as strict JSON.",
    "retryable": False,
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("result", "error"),
    [
        pytest.param(float("nan"), _INVALID_RESULT_ERROR, id="nan"),
        pytest.param(float("inf"), _INVALID_RESULT_ERROR, id="inf"),
        pytest.param(float("-inf"), _INVALID_RESULT_ERROR, id="-inf"),
        pytest.param("\udcff", _INVALID_RESULT_ERROR, id="invalid-unicode"),
        pytest.param(
            "x" * (64 * 1024),
            {
                "kind": "result_too_large",
                "message": "The tool result exceeds the background receipt size limit.",
                "retryable": False,
            },
            id="oversized",
        ),
    ],
)
async def test_script_broker_publishes_an_unstorable_result_as_a_readable_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    result: object,
    error: dict[str, object],
) -> None:
    """A result strict JSON cannot encode, or one over the receipt size limit, becomes a terminal failure."""

    class UnstorableResultToolkit(_Calculator):
        def add(self, a: int, b: int) -> object:
            del a, b
            return result

    _replace_calculator_toolkit(monkeypatch, UnstorableResultToolkit)
    broker, token = _broker(tmp_path, events=[])

    receipt = await _call_through_gateway(broker, _request(call_id="unstorable-result"), token)

    assert receipt.state is ScriptCallState.FAILED
    assert receipt.result is None
    assert receipt.error == error


@pytest.mark.asyncio
async def test_script_broker_rechecks_current_grants_before_execution(tmp_path: Path) -> None:
    """Removing the live function surface must revoke a launch-time grant before tool execution."""
    events: list[str] = []
    broker, token = _broker(tmp_path, events=events)
    removed = broker.runtime_resolver.context.config.model_copy(update={"agents": {}})
    broker.runtime_resolver.context = replace(
        broker.runtime_resolver.context,
        config_provider=lambda: removed,
    )

    receipt = await _call_through_gateway(broker, _request(), token)

    assert receipt.state is ScriptCallState.FAILED
    assert receipt.error == {
        "kind": "capability_revoked",
        "message": "The requested tool is no longer available to this script run.",
        "retryable": False,
    }
    assert events == []


def test_script_broker_rejects_a_wrong_capability_and_an_unknown_run(tmp_path: Path) -> None:
    """Only the run's own capability authenticates, and an unknown run fails the same way."""
    broker, token = _broker(tmp_path, events=[])

    with pytest.raises(ScriptBrokerAuthenticationError, match="unavailable"):
        broker.authenticate("run-1", f"Bearer {token}x")
    with pytest.raises(ScriptBrokerAuthenticationError, match="unavailable"):
        broker.authenticate("run-missing", f"Bearer {token}")
    assert broker.authenticate("run-1", f"Bearer {token}").run_id == "run-1"


@pytest.mark.parametrize(
    ("state", "failures", "attempts", "stored_state"),
    [
        pytest.param(
            ScriptCallState.COMPLETED,
            1,
            [ScriptCallState.COMPLETED, ScriptCallState.INDETERMINATE],
            ScriptCallState.INDETERMINATE,
            id="fallback-stored",
        ),
        pytest.param(
            ScriptCallState.COMPLETED,
            2,
            [ScriptCallState.COMPLETED, ScriptCallState.INDETERMINATE],
            ScriptCallState.PENDING,
            id="fallback-fails",
        ),
        pytest.param(
            ScriptCallState.INDETERMINATE,
            1,
            [ScriptCallState.INDETERMINATE],
            ScriptCallState.PENDING,
            id="indeterminate-fails",
        ),
    ],
)
def test_a_receipt_the_store_cannot_publish_settles_indeterminate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    state: ScriptCallState,
    failures: int,
    attempts: list[ScriptCallState],
    stored_state: ScriptCallState,
) -> None:
    """A failed receipt write falls back once to a durable indeterminate receipt, else reports one without storing it."""
    broker, _token = _broker(tmp_path, events=[])
    call = _claim_unowned(broker, _request()).call
    original_publish = broker.store.publish_call_result
    published_states: list[ScriptCallState] = []

    def failing_publish(**kwargs: Any) -> ScriptCallRecord:  # noqa: ANN401 - Forwards publish_call_result's keywords.
        published_states.append(kwargs["state"])
        if len(published_states) <= failures:
            msg = "database is locked"
            raise RuntimeError(msg)
        return original_publish(**kwargs)

    monkeypatch.setattr(broker.store, "publish_call_result", failing_publish)
    completed = state is ScriptCallState.COMPLETED

    receipt = broker._publish(
        call,
        state=state,
        result=3 if completed else None,
        error=None if completed else broker_module._INDETERMINATE_ERROR,
        metadata=None,
    )

    assert receipt.state is ScriptCallState.INDETERMINATE
    assert receipt.error == broker_module._INDETERMINATE_ERROR
    assert published_states == attempts
    assert broker.store.get_call(call.run_id, call.call_id).state is stored_state


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("authorized", "reason"),
    [
        (False, "Background script authority changed while approval was pending."),
        (None, "Background script owner runtime is temporarily unavailable."),
    ],
    ids=["revoked", "unavailable"],
)
async def test_script_broker_rechecks_live_authorization_before_tool_body(
    tmp_path: Path,
    authorized: bool | None,
    reason: str,
) -> None:
    """A requester whose live authorization lapses after preparation never reaches the tool body."""
    events: list[str] = []
    broker, token = _broker(tmp_path, events=events)
    resolver = cast("_RuntimeResolver", broker.runtime_resolver)
    resolver.is_authorized = MagicMock(side_effect=[True, True, authorized])

    accepted = await broker.accept_authenticated(_request(call_id="lapsed-authorization"), f"Bearer {token}")
    receipt = await broker._tasks[(accepted.run_id, accepted.call_id)]

    assert receipt.state is ScriptCallState.FAILED
    assert receipt.error == {"kind": "approval_denied", "message": reason, "retryable": False}
    assert events == ["tool:before_call", "tool:after_call"]


@pytest.mark.asyncio
async def test_exact_script_call_receipt_survives_revocation_without_rebinding(tmp_path: Path) -> None:
    """An exact launch grant executes under its canonical approval, but its receipt is the original request."""
    events: list[str] = []
    broker, token = _broker(tmp_path, events=events, require_approval=True)
    request = _request(bare=True)
    receipt = await _call_through_gateway(broker, request, token)
    assert (receipt.state, receipt.grant) == (ScriptCallState.COMPLETED, request.grant)
    assert events == [
        "tool:before_call",
        "approval:run-1:call-1",
        "tool:environment:calculator.calculate",
        "tool:after_call",
    ]
    with pytest.raises(ScriptCallConflictError):
        await _call_through_gateway(broker, _request(), token)

    resolver = cast("_RuntimeResolver", broker.runtime_resolver)
    resolver.context = replace(resolver.context, tool_function_filter=lambda _function: False)
    assert receipt == await _call_through_gateway(broker, request, token)
    refused = await _call_through_gateway(broker, replace(request, call_id="after-revocation"), token)
    assert refused.state is ScriptCallState.FAILED
    assert refused.error == {"kind": "capability_revoked", "message": "Tool is unavailable", "retryable": False}
    assert events.count("tool:before_call") == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("denial", ["missing", "ambiguous", "disabled", "direct_only", "resolution_error", "authority"])
async def test_unavailable_exact_script_call_has_a_caller_shaped_receipt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    denial: str,
) -> None:
    """Lookup failures all consume a claim without revealing owners or reaching an ungranted live namesake."""

    def fail_resolution() -> Toolkit:
        msg = "private provider detail for calculator"
        raise RuntimeError(msg)

    class DirectCalculator(_Calculator):
        def offered_function(self, function: ToolFunction) -> ToolFunction:
            return replace(function, direct_only=True)

    events: list[str] = []
    broker, token = _broker(tmp_path, events=events, live_local_unsafe=denial != "authority")
    run = broker.store.get_run("run-1")
    other_grant = ScriptToolGrant("other", "calculate")
    grants = (_CALCULATE, other_grant) if denial == "ambiguous" else run.grants
    broker.store.create_run(replace(run, run_id="denied", grants=grants, max_tool_calls_per_minute=1))
    context = cast("_RuntimeResolver", broker.runtime_resolver).context
    if denial == "disabled":
        context.config.agents["watcher"].tools = ["other"]
    build = MagicMock(
        side_effect={"direct_only": DirectCalculator, "resolution_error": fail_resolution}.get(
            denial,
            _Calculator,
        ),
    )
    _replace_calculator_toolkit(monkeypatch, build)

    app = FastAPI()
    app.include_router(script_gateway_router)
    bind_script_tool_broker(app, broker)
    function = "Calculate" if denial == "missing" else "calculate"
    request = _request(run_id="denied", bare=True, function=function)
    payload = {
        "run_id": request.run_id,
        "call_id": request.call_id,
        "function_name": request.grant.function_name,
        "arguments": request.arguments,
    }
    headers = {"Authorization": f"Bearer {token}"}
    route = "/api/script-gateway/calls"
    with registered_toolkit("other", _Calculator, function_names=("calculate",)):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gateway.test") as client:
            if denial == "missing":
                for invalid_toolkit in (None, ""):
                    payload_with_toolkit = payload | {"toolkit_name": invalid_toolkit}
                    invalid = await client.post(route, json=payload_with_toolkit, headers=headers)
                    assert invalid.status_code == 422
            admitted = await client.post(route, json=payload, headers=headers)
            assert admitted.status_code == 202, admitted.text
            assert admitted.json()["toolkit_name"] == ""
            await _call_through_gateway(broker, request, token)
            fetched = await client.get("/api/script-gateway/runs/denied/calls/call-1", headers=headers)
            assert fetched.status_code == 200
            assert fetched.json() == admitted.json() | {
                "state": "failed",
                "error": {"kind": "capability_revoked", "message": "Tool is unavailable", "retryable": False},
            }
            limited = await client.post(route, json=payload | {"call_id": "call-2"}, headers=headers)
            assert limited.status_code == 429
    assert events == []
    assert build.call_count == int(denial in {"direct_only", "resolution_error", "authority"})


@pytest.mark.asyncio
async def test_exact_script_build_follows_durable_rate_limit_and_run_lock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The one admitted request builds only once under its run lock; the rate-limited request never builds."""
    build = MagicMock(side_effect=_Calculator)
    _replace_calculator_toolkit(monkeypatch, build)
    broker, token = _broker(tmp_path, events=[])
    run = broker.store.get_run("run-1")
    broker.store.create_run(replace(run, run_id="limited", max_tool_calls_per_minute=1))
    request = _request(run_id="limited", bare=True)
    lock = broker._run_locks.setdefault(request.run_id, asyncio.Lock())
    async with lock:
        accepted = await broker.accept_authenticated(request, f"Bearer {token}")
        with pytest.raises(ScriptCallRateLimitError):
            await broker.accept_authenticated(replace(request, call_id="limited"), f"Bearer {token}")
        build.assert_not_called()
    assert accepted.state is ScriptCallState.PENDING
    receipt = await _call_through_gateway(broker, request, token)
    assert (receipt.state, receipt.result) == (ScriptCallState.COMPLETED, 3)
    build.assert_called_once_with()


@pytest.mark.asyncio
async def test_exact_bare_claims_are_reserved_for_plain_worker_scripts(tmp_path: Path) -> None:
    """Neither a worker check nor a trusted call can use the plain-script omission contract."""
    broker, token = _broker(tmp_path, events=[])
    run = broker.store.get_run("run-1")
    broker.store.create_run(replace(run, run_id="check", grants=(), script_check_rule_uid="rule-1"))
    request = _request(run_id="check", bare=True)
    with pytest.raises((ScriptBrokerAuthenticationError, ScriptCapabilityError), match=r"unavailable|not granted"):
        await broker.accept_authenticated(request, f"Bearer {token}")
    with pytest.raises(ScriptCallNotFoundError):
        broker.store.get_call(request.run_id, request.call_id)
    with pytest.raises(ScriptBrokerAuthenticationError, match=r"^Background script call is unavailable\.$"):
        await broker._execute_trusted_call(replace(request, run_id=run.run_id))
    with pytest.raises(ScriptCallNotFoundError):
        broker.store.get_call(run.run_id, request.call_id)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("service", "rejection"),
    [
        (False, None),
        (True, "service=True requires a managed top-level run_shell_command call"),
        ("yes", "service must be a boolean or null"),
    ],
    ids=["exit", "service-forbidden", "bad-service-type"],
)
async def test_exact_script_shell_uses_canonical_structured_exit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    service: object,
    rejection: str | None,
) -> None:
    """A proven bare shell obeys service rejection and structured nonzero exit handling."""

    class FakeShell(Toolkit):
        def __init__(self) -> None:
            super().__init__(name="shell", tools=[self.run_shell_command])

        def offered_function(self, function: ToolFunction) -> ToolFunction:
            return replace(function, offer_service=True)

        def run_shell_command(self, args: str) -> ToolOutcome:
            """Return a simulated nonzero shell exit."""
            report_tool_metadata(exit_code=2)
            return ToolOutcome(content=args, is_error=True, counts_as_tool_failure=False)

    grant = ScriptToolGrant("shell", "run_shell_command")
    request = ScriptToolCallRequest(
        "run-1",
        "shell",
        ScriptToolGrant("", grant.function_name),
        {"args": "output", "service": service},
        structured_shell=True,
    )
    monkeypatch.setattr(toolkit_builder, "build_agent_toolkit", lambda *_args, **_kwargs: FakeShell())
    broker, token = _broker(tmp_path, events=[], grant=grant)
    receipt = await _call_through_gateway(broker, request, token)
    assert receipt.grant == request.grant
    if rejection is not None:
        assert receipt.state is ScriptCallState.FAILED
        assert receipt.error == {"kind": "call_rejected", "message": rejection, "retryable": False}
    else:
        assert receipt.state is ScriptCallState.COMPLETED, receipt.error
        assert receipt.result == {"exit_code": 2, "output": "output"}


@pytest.mark.asyncio
async def test_background_script_sdk_refuses_named_shell_without_starting_a_worker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A script can use its shell grant but cannot borrow a reply or workflow's scratch fleet."""
    monkeypatch.setattr(sys.modules[__name__], "_runtime_paths", scratch_runtime_paths)
    broker, token = _broker(
        tmp_path,
        events=[],
        grant=ScriptToolGrant("shell", "run_shell_command"),
        worker_tools=[],
        run_id=_WORKER_RUN_ID,
        durable_worker_key=script_worker_key_for_run(
            "v1:default:user_agent:~@alice:example.test:watcher",
            _WORKER_RUN_ID,
        ),
        durable_worker_id="script-container",
        live_worker_id="script-container",
    )
    resolver = cast("_RuntimeResolver", broker.runtime_resolver)
    config = resolver.context.config
    config.defaults.allow_shell_without_worker = True
    config.agents["watcher"].named_workers = 1
    resolver.context = replace(resolver.context, turn_id=None, config_provider=lambda: config)
    backend = _FakeBackend()
    wire = _route_through(monkeypatch, backend, lambda *_: {"ok": True, "result": "unexpected"})
    route_scratch(monkeypatch, backend)

    app = FastAPI()
    app.include_router(script_gateway_router)
    bind_script_tool_broker(app, broker)
    capability = tmp_path / "capability"
    capability.write_text(token)
    monkeypatch.setenv(ENTRY_ENV, "script")
    monkeypatch.setenv(RUN_ID_ENV, _WORKER_RUN_ID)
    monkeypatch.setenv(TOKEN_PATH_ENV, str(capability))
    with idle_worker_cleanup_owner(auxiliary_scratch=True):
        async with serve_listener(
            app,
            name="script_test_gateway",
            host="127.0.0.1",
            port=0,
            log_level="WARNING",
            ws="none",
            access_log=False,
        ) as port:
            monkeypatch.setenv(GATEWAY_URL_ENV, f"http://127.0.0.1:{port}/api/script-gateway")
            assert (await asyncio.to_thread(shell, "printf plain")).output == "plain"
            with pytest.raises(ToolError, match="A named worker belongs to a reply in a conversation"):
                await asyncio.to_thread(shell, "true", worker="box")
    assert not backend.specs
    assert not backend.workers
    assert not backend.retired
    assert not wire


def test_script_broker_refuses_a_call_outside_its_launch_grants(tmp_path: Path) -> None:
    """Preparation refuses a call record whose grant the run never received, even past the store's own check."""
    broker, _token = _broker(tmp_path, events=[])
    call = _claim_unowned(broker, _request()).call
    run = broker.store.get_run(call.run_id)
    forged = ScriptToolGrant("calculator", "other")

    with pytest.raises(broker_module._CurrentGrantRevokedError):
        broker._prepare_execution(run, forged, "background-script:forged")


@pytest.mark.asyncio
async def test_cancel_run_waits_for_an_in_flight_claim_before_settling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancellation cannot settle a run while a claim it has not seen an owner for is still being prepared."""
    events: list[str] = []
    broker, token = _broker(tmp_path, events=events)
    claimed, release = _pause_after_claim(monkeypatch, broker)
    acceptance = asyncio.create_task(broker.accept_authenticated(_request(), f"Bearer {token}"))
    try:
        assert await asyncio.to_thread(claimed.wait, SETTLE_TIMEOUT_SECONDS)
        broker.store.request_cancel("run-1")
        cancellation = asyncio.create_task(broker.cancel_run("run-1"))
        # A cancellation that skipped the claim would settle its pending receipt well within this bound.
        done, _pending = await asyncio.wait({cancellation}, timeout=0.5)
    finally:
        release.set()
    await acceptance
    await asyncio.wait_for(cancellation, timeout=SETTLE_TIMEOUT_SECONDS)

    assert done == set()
    assert broker.store.get_call("run-1", "call-1").state is not ScriptCallState.PENDING
    assert events == []
