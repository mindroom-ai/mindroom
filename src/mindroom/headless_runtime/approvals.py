"""Resolve a headless native tool batch after the plugin planner has declined or staged calls."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Awaitable, Callable
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from mindroom.agent_loop.tools import PlannedCall, decline_planned_call
from mindroom.approval.placement import approval_arguments
from mindroom.approval.tool_approval import approval_policy_names, evaluate_tool_approval, toolkit_approval_alias
from mindroom.background_tasks import wait_for_future_until_complete
from mindroom.logging_config import get_logger
from mindroom.redaction import redact_sensitive_text
from mindroom.tool_system.tool_function import EXPLICIT_CONFIRMATION_APPROVAL_TYPE, ToolGate

if TYPE_CHECKING:
    from mindroom.agent_loop.model_loop import LoopState
    from mindroom.agent_loop.tools import RefusedCall, ToolBatch
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.tool_system.registry import ToolRegistry

__all__ = ["ApprovalHandler", "HeadlessApprovalDecision", "HeadlessApprovalRequest", "InlineApprovals"]

logger = get_logger("mindroom._headless_approvals")
_DECLINED = "Tool approval declined."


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
                reason="The tool requires confirmation." if authored else "Tool approval policy requires confirmation.",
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
        return self._normalize(decision)

    def _normalize(self, decision: bool | HeadlessApprovalDecision) -> bool | str:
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
                decision = await self._decision(agent, state, call)
                if isinstance(decision, str):
                    calls.append(decline_planned_call(call, decision))
                    continue
                call.execution.human_approved = decision
                call.execution.requires_confirmation = False
                call.execution.approval_type = None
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
