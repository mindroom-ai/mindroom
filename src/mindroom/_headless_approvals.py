"""Resolve a headless native tool batch after the plugin planner has declined or staged calls, or leave it paused."""

from __future__ import annotations

import asyncio
import inspect
import time
from collections.abc import Awaitable, Callable
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING, Any, Self

from pydantic import TypeAdapter

from mindroom.agent_loop.tools import PlannedCall, decline_planned_call
from mindroom.approval.placement import approval_arguments, approval_tool_digest
from mindroom.approval.tool_approval import approval_policy_names, evaluate_tool_approval, toolkit_approval_alias
from mindroom.background_tasks import wait_for_future_until_complete
from mindroom.event_journal.approval_calls import ApprovalCall, ApprovalDecision
from mindroom.logging_config import get_logger
from mindroom.redaction import redact_sensitive_text
from mindroom.tool_system.tool_function import EXPLICIT_CONFIRMATION_APPROVAL_TYPE, ToolGate

if TYPE_CHECKING:
    from mindroom.agent_loop.model_loop import LoopState
    from mindroom.agent_loop.tools import RefusedCall, ToolBatch
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.llm.runs import AnyRunRecord
    from mindroom.tool_system.registry import ToolRegistry

__all__ = [
    "PAUSE_RECORD_KEY",
    "ApprovalHandler",
    "HeadlessApprovalDecision",
    "HeadlessApprovalRequest",
    "InlineApprovals",
    "PauseRecord",
    "PausingApprovals",
    "normalized_decision",
]

logger = get_logger(__name__)
_DECLINED = "Tool approval declined."
PAUSE_RECORD_KEY = "headless_approval"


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


# What to ask a person, and for how many seconds.
type _Question = tuple[HeadlessApprovalRequest, float]
type _Approval = bool | HeadlessApprovalDecision
type ApprovalHandler = Callable[[HeadlessApprovalRequest], _Approval | Awaitable[_Approval]]


def normalized_decision(decision: _Approval) -> bool | str:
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


async def _cancel_and_drain(*tasks: asyncio.Task[object]) -> None:
    for task in tasks:
        if not task.done():
            task.cancel()
    await wait_for_future_until_complete(asyncio.gather(*tasks, return_exceptions=True))


def _settled(call: PlannedCall, decision: bool | str) -> PlannedCall | RefusedCall:
    """Let a call dispatch, saying whether a person approved it, or refuse it with the reason given."""
    if isinstance(decision, str):
        return decline_planned_call(call, decision)
    call.execution.human_approved = decision
    call.execution.requires_confirmation = False
    call.execution.approval_type = None
    return call


@dataclass(frozen=True, slots=True)
class _Approvals:
    config: Config
    paths: RuntimePaths
    tools: ToolRegistry
    timeout: float | None

    async def _judge(self, agent: str, state: LoopState, call: PlannedCall) -> bool | str | _Question:
        """Return False if policy permits the call, else a reason to refuse it or a question for a person."""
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
        return (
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
                reason="The tool requires confirmation." if authored else "Tool approval policy requires confirmation.",
            ),
            timeout,
        )


@dataclass(frozen=True, slots=True)
class InlineApprovals(_Approvals):
    """Bind consent to the current SDK invocation, never to tool names, call IDs, or reusable functions."""

    handler: ApprovalHandler
    interrupted: asyncio.Event | None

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
        return normalized_decision(decision)

    async def _resolve(self, agent: str, state: LoopState, batch: ToolBatch) -> ToolBatch:
        calls: list[PlannedCall | RefusedCall] = []
        for call in batch.calls:
            if self.interrupted is not None and self.interrupted.is_set():
                break
            if isinstance(call, PlannedCall) and call.execution.requires_confirmation:
                decision = await self._judge(agent, state, call)
                if isinstance(decision, tuple):
                    decision = await self._ask(*decision)
                calls.append(_settled(call, decision))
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
class PauseRecord:
    """What a paused run stores for its resume, in the same write as the pause."""

    requests: tuple[HeadlessApprovalRequest, ...]
    # Every gated call of the batch; one that policy settled is decided already and is answered with the resume.
    calls: tuple[ApprovalCall, ...]
    prompt: str
    model_name: str | None
    max_model_calls: int | None
    max_cost_usd: float | None
    # Under that cap, without the subagent receipts the run stores: earlier sends count too.
    spent_usd: float

    @classmethod
    def of(cls, run: AnyRunRecord) -> Self | None:
        """Read the record of a run that paused in a Python session, or None for any other run."""
        stored = (run.metadata or {}).get(PAUSE_RECORD_KEY)
        return None if stored is None else TypeAdapter(cls).validate_python(stored)


@dataclass(frozen=True, slots=True)
class PausingApprovals(_Approvals):
    """Leave a batch gated when a call of it needs a person, so the loop stores the run paused, as it does for a room."""

    prompt: str
    spend_under_cap: Callable[[AnyRunRecord], tuple[float | None, float]]

    async def plan(self, agent: str, state: LoopState, batch: ToolBatch) -> ToolBatch:
        """Settle a batch that needs nobody; otherwise change nothing and record what a resume must check."""
        gated = [call for call in batch.planned if call.execution.requires_confirmation]
        answers = {call.execution.tool_call_id: await self._judge(agent, state, call) for call in gated}
        settled = {call_id: answer for call_id, answer in answers.items() if not isinstance(answer, tuple)}
        if len(settled) == len(answers):
            calls = tuple(
                _settled(call, settled[call.execution.tool_call_id])
                if isinstance(call, PlannedCall) and call.execution.requires_confirmation
                else call
                for call in batch.calls
            )
            return replace(batch, calls=calls)
        max_cost_usd, spent_usd = self.spend_under_cap(state.record)
        record = PauseRecord(
            requests=tuple(answer[0] for answer in answers.values() if isinstance(answer, tuple)),
            calls=tuple(self._stored(agent, call, answers[call.execution.tool_call_id]) for call in gated),
            prompt=self.prompt,
            model_name=state.run.model_name,
            max_model_calls=None if state.model_call_budget is None else state.model_call_budget.limit,
            max_cost_usd=max_cost_usd,
            spent_usd=spent_usd,
        )
        state.record.metadata = {**(state.record.metadata or {}), PAUSE_RECORD_KEY: asdict(record)}
        return batch

    def _stored(self, agent: str, call: PlannedCall, answer: bool | str | _Question) -> ApprovalCall:
        tool, toolkit = call.execution, call.function.toolkit
        stored = ApprovalCall(
            tool_call_id=tool.tool_call_id,
            tool_name=tool.tool_name,
            invoking_agent=agent,
            expires_at_ns=0,
            toolkit_name=toolkit,
            arguments_digest=approval_tool_digest(
                tool.tool_name,
                tool.tool_args,
                self.paths,
                toolkit_name=toolkit,
                agent_name=agent,
            ),
        )
        if isinstance(answer, tuple):
            deadline = time.time_ns() + int(answer[1] * 1e9)
            return replace(stored, expires_at_ns=deadline, human_approval_required=True)
        if isinstance(answer, str):
            return replace(stored, decision=ApprovalDecision.DENIED, reason=answer)
        return replace(stored, decision=ApprovalDecision.APPROVED)
