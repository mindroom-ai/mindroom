"""Resolve a headless native tool batch after the plugin planner has declined or staged calls, or leave it paused."""

from __future__ import annotations

import asyncio
import inspect
import time
from collections.abc import Awaitable, Callable
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING, Any, Self

from mindroom.agent_loop.tools import PlannedCall, decline_planned_call
from mindroom.approval.placement import approval_arguments
from mindroom.approval.tool_approval import approval_policy_names, evaluate_tool_approval, toolkit_approval_alias
from mindroom.background_tasks import wait_for_future_until_complete
from mindroom.event_journal.approval_calls import ApprovalCall, ApprovalDecision
from mindroom.llm.runs import RunStatus
from mindroom.logging_config import get_logger
from mindroom.redaction import redact_sensitive_text
from mindroom.tool_system.tool_function import (
    EXPLICIT_CONFIRMATION_APPROVAL_TYPE,
    POLICY_CONFIRMATION_APPROVAL_TYPE,
    ToolGate,
)

if TYPE_CHECKING:
    from mindroom.agent_loop.model_loop import LoopState
    from mindroom.agent_loop.tools import RefusedCall, ToolBatch
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.llm.runs import AnyRunRecord, RunRecord
    from mindroom.tool_system.registry import ToolRegistry

__all__ = [
    "ApprovalHandler",
    "CarriedBudget",
    "HeadlessApprovalDecision",
    "HeadlessApprovalRequest",
    "InlineApprovals",
    "PauseRecord",
    "PausingApprovals",
    "pending_requests",
]

logger = get_logger(__name__)
_DECLINED = "Tool approval declined."
_BY_POLICY, _BY_TOOL = "Tool approval policy requires confirmation.", "The tool requires confirmation."
_PAUSE_RECORD_KEY = "headless_approval"


@dataclass(frozen=True, slots=True)
class HeadlessApprovalRequest:
    """One foreground native call awaiting a decision; arguments are detached from the dispatch."""

    tool_call_id: str
    tool_name: str
    toolkit_name: str | None
    arguments: dict[str, Any]
    agent: str
    session_id: str
    run_id: str | None
    requester: str
    approval_type: str
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class HeadlessApprovalDecision:
    """Approve or decline this dispatch only, optionally explaining a decline to the model."""

    approved: bool
    reason: str | None = None


type _Approval = bool | HeadlessApprovalDecision
type ApprovalHandler = Callable[[HeadlessApprovalRequest], _Approval | Awaitable[_Approval]]


def _settled(call: PlannedCall, decision: bool | str) -> PlannedCall | RefusedCall:
    """Let a call dispatch, saying whether a person approved it, or refuse it with the reason given."""
    if isinstance(decision, str):
        return decline_planned_call(call, decision)
    call.execution.human_approved = decision
    call.execution.requires_confirmation = False
    call.execution.approval_type = None
    return call


async def _cancel_and_drain(*tasks: asyncio.Task[object]) -> None:
    for task in tasks:
        if not task.done():
            task.cancel()
    await wait_for_future_until_complete(asyncio.gather(*tasks, return_exceptions=True))


@dataclass(frozen=True, slots=True)
class InlineApprovals:
    """Bind consent to the current SDK invocation, never to tool names, call IDs, or reusable functions."""

    config: Config
    paths: RuntimePaths
    tools: ToolRegistry
    handler: ApprovalHandler
    timeout: float | None
    interrupted: asyncio.Event | None

    async def _decision(self, agent: str, state: LoopState, call: PlannedCall) -> bool | str:
        execution = call.execution
        name, toolkit = execution.tool_name, call.function.registered_toolkit
        timeout = self.timeout if self.timeout is not None else self.config.tool_approval.timeout_days * 86400
        required = False
        arguments = approval_arguments(name, execution.tool_args, self.paths, toolkit_name=toolkit)
        try:
            if approval_policy_names(self.config, self.tools, toolkit, name):
                required, rule_timeout = await evaluate_tool_approval(
                    self.config,
                    self.paths,
                    name,
                    deepcopy(execution.tool_args or {}),
                    agent,
                    toolkit_approval_alias(self.config, self.tools, toolkit, name),
                    default_timeout_seconds=timeout,
                    requester_id=state.run.user_id,
                    toolkit_name=toolkit,
                )
                timeout = min(timeout, rule_timeout) if self.timeout is not None else rule_timeout
        except Exception:
            return "Tool approval policy could not be evaluated."
        authored = call.function.gate is ToolGate.CONFIRM
        if not authored and not required:
            return False  # Policy permits dispatch but does not confer human approval.
        requester = state.run.user_id
        if requester is None:
            return "Tool approval has no requester."
        return await self._ask(
            HeadlessApprovalRequest(
                tool_call_id=execution.tool_call_id,
                tool_name=name,
                toolkit_name=call.function.toolkit,
                arguments=deepcopy(arguments),
                agent=agent,
                session_id=state.run.session_id,
                run_id=state.run.run_id,
                requester=requester,
                approval_type=execution.approval_type or EXPLICIT_CONFIRMATION_APPROVAL_TYPE,
                reason=_BY_TOOL if authored else _BY_POLICY,
            ),
            timeout,
        )

    async def _ask(self, request: HeadlessApprovalRequest, timeout_seconds: float) -> bool | str:
        async def invoke() -> bool | HeadlessApprovalDecision:
            response = self.handler(request)
            return await response if inspect.isawaitable(response) else response

        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_seconds
        task = asyncio.create_task(invoke())
        try:
            done, _ = await asyncio.wait((task,), timeout=timeout_seconds)
            if not done or loop.time() >= deadline:
                return "Tool approval timed out."
            if task.cancelled():
                return _DECLINED
            decision = task.result()
        except Exception as exc:
            logger.warning("Headless approval callback failed", error_type=type(exc).__name__)
            return "Tool approval callback failed."
        finally:
            await _cancel_and_drain(task)
        return self.normalize(decision)

    @staticmethod
    def normalize(decision: bool | HeadlessApprovalDecision) -> bool | str:
        """Return True for an approval, else what the model reads about the denial; anything malformed is a denial."""
        if decision is True:
            return True
        if not isinstance(decision, HeadlessApprovalDecision):
            return _DECLINED
        reason = decision.reason
        if reason is not None and not isinstance(reason, str):
            return _DECLINED
        if decision.approved is True:
            return True
        if decision.approved is False and reason is not None:
            return redact_sensitive_text(reason[:500].strip(), max_length=500) or _DECLINED
        return _DECLINED

    async def _resolve(self, agent: str, state: LoopState, batch: ToolBatch) -> ToolBatch:
        calls: list[PlannedCall | RefusedCall] = []
        for call in batch.calls:
            if self.interrupted is not None and self.interrupted.is_set():
                break
            if isinstance(call, PlannedCall) and call.execution.requires_confirmation:
                calls.append(_settled(call, await self._decision(agent, state, call)))
            else:
                calls.append(call)
        return replace(batch, calls=tuple(calls))

    async def plan(self, agent: str, state: LoopState, batch: ToolBatch) -> ToolBatch:
        """Interrupts abandon the entire gated batch before dispatch, including previously approved calls."""
        if not any(call.execution.requires_confirmation for call in batch.planned):
            return batch
        if self.interrupted is None:
            return await self._resolve(agent, state, batch)
        resolve = asyncio.create_task(self._resolve(agent, state, batch))
        stop = asyncio.create_task(self.interrupted.wait())
        try:
            await asyncio.wait((resolve, stop), return_when=asyncio.FIRST_COMPLETED)
        finally:
            await _cancel_and_drain(resolve, stop)
        if self.interrupted.is_set():
            reason = "Tool call not executed because the turn was interrupted."
            return replace(
                batch,
                calls=tuple(
                    decline_planned_call(call, reason) if isinstance(call, PlannedCall) else call
                    for call in batch.calls
                ),
            )
        return resolve.result()


@dataclass(frozen=True, slots=True)
class CarriedBudget:
    """The tightest dollar cap of a paused reply, and the spend under it that the paused run does not store itself."""

    max_cost_usd: float
    child_budget_fraction: float
    spent_usd: float
    subagents_usd: float


@dataclass(frozen=True, slots=True)
class PauseRecord:
    """What a paused run stores for its resume, in the same write as the pause.

    ``calls`` are every gated call of the batch; one policy allows is decided already and runs with the resume.
    """

    calls: tuple[ApprovalCall, ...]
    prompt: str
    model_name: str | None
    max_model_calls: int | None
    budget: CarriedBudget | None

    @classmethod
    def of(cls, run: AnyRunRecord) -> Self | None:
        """Read the record of a run that paused in a Python session, or None for any other run."""
        if (stored := (run.metadata or {}).get(_PAUSE_RECORD_KEY)) is None:
            return None
        calls = tuple(
            replace(ApprovalCall(**call), decision=ApprovalDecision(call["decision"]) if call["decision"] else None)
            for call in stored["calls"]
        )
        budget = stored["budget"] and CarriedBudget(**stored["budget"])
        return cls(calls, stored["prompt"], stored["model_name"], stored["max_model_calls"], budget)

    @staticmethod
    def without(metadata: dict[str, Any] | None) -> dict[str, Any]:
        """Return run metadata for a further attempt of the reply, which is not itself waiting for anyone."""
        return {key: value for key, value in (metadata or {}).items() if key != _PAUSE_RECORD_KEY}


@dataclass(frozen=True, slots=True)
class PausingApprovals:
    """Leave a batch gated when a call of it needs a person, so the loop stores the run paused, as it does for a room."""

    config: Config
    paths: RuntimePaths
    timeout: float | None
    prompt: str
    carried_budget: Callable[[AnyRunRecord], CarriedBudget | None]

    async def plan(self, agent: str, state: LoopState, batch: ToolBatch) -> ToolBatch:
        """Run or refuse a batch that needs nobody; otherwise record what a resume must check and change nothing."""
        # The planner's module also publishes cards; only a session that pauses loads that.
        from mindroom.approval.response import plan_approval_calls  # noqa: PLC0415

        gated = [call for call in batch.planned if call.execution.requires_confirmation]
        if not gated:
            return batch
        assert state.run.user_id is not None
        planned = await plan_approval_calls(
            tuple((call.execution, agent) for call in gated),
            config=self.config,
            runtime_paths=self.paths,
            requester_id=state.run.user_id,
            toolkit_owners={
                (agent, call.execution.tool_name): call.function.toolkit for call in gated if call.function.toolkit
            },
            room_id=None,
            thread_id=None,
        )
        if all(call.decision is not None for call in planned.calls):
            answers = {
                call.tool_call_id: False if call.approved else call.reason or _DECLINED for call in planned.calls
            }
            return replace(
                batch,
                calls=tuple(
                    _settled(call, answers[call.execution.tool_call_id])
                    if isinstance(call, PlannedCall) and call.execution.requires_confirmation
                    else call
                    for call in batch.calls
                ),
            )
        latest = float("inf") if self.timeout is None else time.time_ns() + int(self.timeout * 1e9)
        budget = state.model_call_budget
        record = PauseRecord(
            calls=tuple(replace(call, expires_at_ns=int(min(call.expires_at_ns, latest))) for call in planned.calls),
            prompt=self.prompt,
            model_name=state.run.model_name,
            max_model_calls=None if budget is None else budget.limit,
            budget=self.carried_budget(state.record),
        )
        state.record.metadata = {**(state.record.metadata or {}), _PAUSE_RECORD_KEY: asdict(record)}
        return batch


def pending_requests(run: RunRecord, paths: RuntimePaths) -> tuple[HeadlessApprovalRequest, ...]:
    """Return the calls of a paused run that still wait for a person, as its session shows them in any process."""
    record = PauseRecord.of(run)
    if record is None or run.status is not RunStatus.paused:
        return ()
    waiting = {call.tool_call_id: call for call in record.calls if call.decision is None}
    return tuple(
        HeadlessApprovalRequest(
            tool_call_id=tool.tool_call_id,
            tool_name=tool.tool_name,
            toolkit_name=call.toolkit_name,
            arguments=deepcopy(
                approval_arguments(tool.tool_name, tool.tool_args, paths, toolkit_name=call.toolkit_name),
            ),
            agent=call.invoking_agent,
            session_id=run.session_id or "",
            run_id=run.run_id,
            requester=run.user_id or "",
            approval_type=tool.approval_type or EXPLICIT_CONFIRMATION_APPROVAL_TYPE,
            reason=_BY_POLICY if tool.approval_type == POLICY_CONFIRMATION_APPROVAL_TYPE else _BY_TOOL,
        )
        for tool in run.tools or ()
        if tool.is_paused and (call := waiting.get(tool.tool_call_id)) is not None
    )
