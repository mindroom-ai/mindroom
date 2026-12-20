"""Hidden external calls reuse the native child operation and approval snapshot."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from typing import TYPE_CHECKING

from mindroom.agent_cli.approval import CliApprovalCall
from mindroom.approval.placement import approval_tool_digest
from mindroom.delegation.execution import advance_hidden_delegation_call, refuse_hidden_delegation_call
from mindroom.delegation.state import DELEGATION_FUNCTIONS
from mindroom.event_journal.approval_calls import ApprovalCall, ApprovalDecision
from mindroom.llm.runs import RunStatus
from mindroom.response_turn import PausedAttempt, paused_attempt_from_response
from mindroom.tool_system.tool_function import ToolGate

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from mindroom.constants import RuntimePaths
    from mindroom.delegation.state import ChildResponseRunner
    from mindroom.knowledge.refresh_scheduler import KnowledgeRefreshScheduler
    from mindroom.llm.runs import RunRequirement, ToolExecution
    from mindroom.tool_system.agent_tool_calls import PreparedAgentToolBinding

__all__ = ["advance_cli_delegation", "approval_calls_for_cli_pause", "refuse_cli_delegation"]


def approval_calls_for_cli_pause(
    paused: PausedAttempt,
    agent_name: str,
    resolved: Sequence[RunRequirement],
    runtime_paths: RuntimePaths,
) -> tuple[ApprovalCall, ...]:
    """Return the calls of ``paused`` that a CLI approval decided, each with its ``resolved`` requirement's decision.

    Retain native ownership while the response coordinator owns claim/expiry.
    """
    invoking_agent = paused.approval_agent_name or agent_name
    calls: list[ApprovalCall] = []
    for requirement in resolved:
        tool = requirement.tool_execution
        toolkit = paused.toolkit_owners.get((invoking_agent, tool.tool_name))
        calls.append(
            ApprovalCall(
                tool_call_id=tool.tool_call_id,
                tool_name=tool.tool_name,
                invoking_agent=invoking_agent,
                toolkit_name=toolkit,
                arguments_digest=tool.approved_worker_digest
                or approval_tool_digest(tool.tool_name, tool.tool_args, runtime_paths, toolkit_name=toolkit),
                expires_at_ns=0,
                decision=ApprovalDecision.APPROVED if requirement.confirmation else ApprovalDecision.DENIED,
                reason=tool.confirmation_note,
            ),
        )
    return tuple(calls)


async def advance_cli_delegation(
    binding: PreparedAgentToolBinding,
    requirement: RunRequirement,
    *,
    parent_bash_call_id: str,
    delegation_depth: int,
    refresh_scheduler: KnowledgeRefreshScheduler | None,
    approval_calls: Sequence[ApprovalCall] | None,
    on_event: Callable[[object], None],
    run_child: ChildResponseRunner,
) -> PausedAttempt | ToolExecution:
    """Advance one child, persisting state on the real parent run without resuming it."""
    catalog = binding.catalog
    context = catalog.runtime_context
    response = catalog.record
    tool = requirement.tool_execution
    if response is None or not requirement.needs_external_execution or tool.tool_name not in DELEGATION_FUNCTIONS:
        msg = "CLI delegation requires its exact external call"
        raise ValueError(msg)
    if (
        tool.tool_name != binding.key.function
        or binding.key.toolkit != "delegate"
        or binding.function.gate is not ToolGate.DELEGATION
    ):
        msg = "CLI external call is not owned by the delegate toolkit"
        raise ValueError(msg)
    config = context.current_config if context is not None else catalog.config
    # Same mutation/authorization owner as ordinary prepared dispatch. The parent never resumes, and no hidden
    # requirement enters its provider history.
    with catalog.tool_scope():
        result = await advance_hidden_delegation_call(
            requirement,
            response=response,
            store=catalog.store,
            session=catalog.session,
            agent_name=catalog.agent_name,
            run_child=run_child,
            config=config,
            runtime_paths=catalog.runtime_paths,
            execution_identity=catalog.effective_execution_identity,
            delegation_depth=delegation_depth,
            refresh_scheduler=refresh_scheduler,
            approval_calls=approval_calls,
            on_event=on_event,
        )
    if result is not None:
        return replace(tool, result=result, external_execution_required=False)
    view = deepcopy(response)
    view.status = RunStatus.paused
    paused = paused_attempt_from_response(
        view,
        toolkit_owners={(catalog.agent_name, binding.key.function): binding.approval_toolkit},
    )
    if paused is None:
        msg = "Delegated child paused without supported exact approval requirements"
        raise RuntimeError(msg)
    return replace(
        paused,
        runtime_model_name=catalog.run.model_name,
        cli_call=CliApprovalCall(
            toolkit=binding.approval_toolkit,
            function=binding.key.function,
            arguments=deepcopy(tool.tool_args or {}),
            call_id=tool.tool_call_id,
            parent_bash_call_id=parent_bash_call_id,
            requirements=paused.requirements,
            delegation_pause_id=tool.pause_id,
            delegation_depth=delegation_depth,
        ).to_dict(),
    )


async def refuse_cli_delegation(
    binding: PreparedAgentToolBinding,
    requirement: RunRequirement,
    *,
    reason: str,
    on_event: Callable[[object], None],
) -> bool:
    """Close a live child wait without granting dispatch from a refused catalog."""
    catalog = binding.catalog
    response, pause_id = catalog.record, requirement.tool_execution.pause_id
    if response is None or pause_id is None:
        return False
    context = catalog.runtime_context
    with catalog.tool_scope():
        return await refuse_hidden_delegation_call(
            pause_id,
            response=response,
            store=catalog.store,
            session=catalog.session,
            config=context.current_config if context is not None else catalog.config,
            runtime_paths=catalog.runtime_paths,
            execution_identity=catalog.effective_execution_identity,
            reason=reason,
            on_event=on_event,
        )
