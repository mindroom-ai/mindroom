"""Which calls of a paused run need a person: the approval plan of a paused generation and the publication of its cards."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, cast

from mindroom.approval import manager as approval_manager
from mindroom.approval.placement import approval_card_arguments
from mindroom.approval.tool_approval import (
    evaluate_tool_approval,
    human_gate,
    resolve_tool_approval_approver,
    toolkit_approval_alias,
)
from mindroom.delegation.state import member_slot_id, pending_call_slot
from mindroom.event_journal.approval_calls import ApprovalCall, ApprovalDecision, approval_arguments_digest
from mindroom.message_target import MessageTarget
from mindroom.tool_approval_grants import grant_operation, requires_exact_worker_approval
from mindroom.tool_system.events import tool_markers_match_trace
from mindroom.tool_system.plugins import config_plugins
from mindroom.tool_system.tool_function import (
    EXPLICIT_CONFIRMATION_APPROVAL_TYPE,
    POLICY_CONFIRMATION_APPROVAL_TYPE,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.event_journal.approval_continuations import ApprovalContinuation
    from mindroom.event_journal.approval_store import ApprovalStore
    from mindroom.llm.runs import ToolExecution
    from mindroom.response_turn import PausedAttempt
    from mindroom.tool_approval_grants import ApprovalOperation
    from mindroom.tool_system.registry import ToolRegistry

__all__ = [
    "ApprovalPausePlan",
    "continuation_response_kind",
    "continuation_target",
    "identify_approval_tools",
    "plan_approval_calls",
    "publish_generation",
    "require_ordered_pause_presentation",
    "timed_grant_operation",
]


@dataclass(frozen=True)
class ApprovalPausePlan:
    """One paused generation normalized for persistence and card publication."""

    tools: tuple[ToolExecution, ...]
    calls: tuple[ApprovalCall, ...]
    waiting_text: str | None


def _team_member_ids(state: Mapping[str, object]) -> list[str]:
    """Return the member ids, the members' config names, whose slots the live team document of a pause holds."""
    if state.get("kind") != "team_stream":
        return []
    return [member["id"] for member in cast("list[dict[str, str]]", state["members"])]


def identify_approval_tools(
    paused: PausedAttempt,
    *,
    default_agent_name: str,
) -> tuple[tuple[ToolExecution, str], ...]:
    """Pair each paused call with the agent that invokes it, a team member by its config name."""
    member_ids = _team_member_ids(paused.response_presentation_state)
    owners = {
        requirement.tool_execution.tool_call_id: member_slot_id(member_ids, requirement.member_agent_id)
        for requirement in paused.requirements
        if requirement.member_agent_id
    }
    return tuple(
        (tool, paused.approval_agent_name or owners.get(tool.tool_call_id) or default_agent_name)
        for tool in paused.tools
    )


def require_ordered_pause_presentation(paused: PausedAttempt, *, show_tool_calls: bool) -> None:
    """Reject a visible approval handoff whose pending tools have no ordered anchors.

    The card of a team member's own delegation call, ``member_id:call_id``, is anchored by that call in the member's
    slot.
    """
    if not show_tool_calls:
        return
    unordered = "Approval suspension requires an ordered presentation for every pending tool"
    if not tool_markers_match_trace(paused.response_text, paused.tool_trace):
        raise RuntimeError(unordered)
    requirements_by_call_id = {
        requirement.tool_execution.tool_call_id: requirement for requirement in paused.requirements
    }
    member_ids = _team_member_ids(paused.response_presentation_state)
    for tool in paused.tools:
        call_id = tool.tool_call_id
        requirement = requirements_by_call_id.get(call_id)
        member_id, anchor_id = (None, call_id) if requirement is None else pending_call_slot(requirement, member_ids)
        matches = [
            entry
            for entry in paused.tool_trace
            if entry.type == "tool_call_started" and entry.tool_call_id == anchor_id
        ]
        if not matches:
            raise RuntimeError(unordered)
        # Call ids are unique only within one member's run, so another member's call may share the anchor's id; a member
        # the document holds no slot for has no call in one.
        if sum(entry.member_id == member_id for entry in matches) != 1:
            raise RuntimeError(unordered)


def continuation_response_kind(continuation: ApprovalContinuation) -> str:
    """Return the response kind a continuation's reply answers as: a team's, or an agent's."""
    return "team" if continuation.entity_kind == "team" else "ai"


def continuation_target(continuation: ApprovalContinuation) -> MessageTarget:
    """Return the Matrix conversation target the paused turn answered, which its continuation answers too."""
    return MessageTarget(
        room_id=continuation.room_id,
        source_thread_id=continuation.thread_id,
        resolved_thread_id=continuation.thread_id,
        reply_to_event_id=continuation.reply_to_event_id,
        session_id=continuation.session_id,
    )


async def plan_approval_calls(
    identified: tuple[tuple[ToolExecution, str], ...],
    *,
    config: Config,
    runtime_paths: RuntimePaths,
    requester_id: str,
    toolkit_owners: Mapping[tuple[str, str], str],
    room_id: str | None,
    thread_id: str | None,
) -> ApprovalPausePlan:
    """Evaluate policy once and normalize exact calls with integer deadlines; ``human_gate`` decides what policy gates."""
    approver_id = resolve_tool_approval_approver(config, runtime_paths, requester_id)
    tools = config_plugins(config, runtime_paths).tools
    decisions: dict[str, tuple[ApprovalDecision | None, float, bool, str | None, str]] = {}
    for tool, invoking_agent in identified:
        toolkit_name = toolkit_owners.get((invoking_agent, tool.tool_name))
        arguments, placement_digest = approval_card_arguments(
            tool.tool_name,
            tool.tool_args,
            runtime_paths,
            toolkit_name=toolkit_name,
            agent_name=invoking_agent,
            worker_options=tool.worker_approval_options,
        )
        requires_approval, timeout_seconds = await evaluate_tool_approval(
            config,
            runtime_paths,
            tool.tool_name,
            arguments,
            invoking_agent,
            toolkit_approval_alias(config, tools, toolkit_name, tool.tool_name),
            requester_id=requester_id,
            toolkit_name=toolkit_name,
            arguments_projected=True,
        )
        tool_authored_confirmation = (
            tool.requires_confirmation is True and tool.approval_type != POLICY_CONFIRMATION_APPROVAL_TYPE
        )
        requires_approval = requires_approval or tool_authored_confirmation
        decision, reason = ApprovalDecision.APPROVED, None
        if requires_approval:
            # Read after the awaited policy, so a window that ended meanwhile approves nothing.
            gate = human_gate(
                runtime_paths,
                approver_id=approver_id,
                room_id=room_id,
                thread_id=thread_id,
                allow_auto_approve_window=(
                    tool.approval_type != EXPLICIT_CONFIRMATION_APPROVAL_TYPE
                    and not requires_exact_worker_approval(tool.tool_name, toolkit_name)
                ),
            )
            decision, reason = (
                (None, None)
                if gate is None
                else (ApprovalDecision.APPROVED if gate.approved else ApprovalDecision.DENIED, gate.reason)
            )
        digest = placement_digest or approval_arguments_digest(tool.tool_args)
        decisions[tool.tool_call_id] = (decision, timeout_seconds, requires_approval, reason, digest)
    now = datetime.now(UTC)
    calls = tuple(
        ApprovalCall(
            tool_call_id=tool.tool_call_id,
            tool_name=tool.tool_name,
            invoking_agent=invoking_agent,
            toolkit_name=toolkit_owners.get((invoking_agent, tool.tool_name)),
            arguments_digest=decisions[tool.tool_call_id][4],
            expires_at_ns=int(
                (now + timedelta(seconds=decisions[tool.tool_call_id][1])).timestamp() * 1_000_000_000,
            ),
            decision=decisions[tool.tool_call_id][0],
            reason=decisions[tool.tool_call_id][3],
            human_approval_required=decisions[tool.tool_call_id][2],
        )
        for tool, invoking_agent in identified
    )
    if any(call.toolkit_name is None for call in calls):
        msg = "Paused tool has no configured toolkit origin and cannot support restartable approval"
        raise RuntimeError(msg)
    gated_calls = tuple(call for call in calls if call.decision is None)
    return ApprovalPausePlan(
        tools=tuple(tool for tool, _invoking_agent in identified),
        calls=calls,
        waiting_text=(
            "Waiting for approval: " + ", ".join(f"`{call.tool_name}`" for call in gated_calls) if gated_calls else None
        ),
    )


def timed_grant_operation(
    config: Config,
    tool: ToolExecution,
    call: ApprovalCall,
    *,
    runtime_paths: RuntimePaths | None = None,
    tools: ToolRegistry | None = None,
    agent_name: str | None = None,
    requester_id: str | None = None,
) -> ApprovalOperation | None:
    """Return the operation a timed approval of this call covers; a tool's own confirmation is approved only once."""
    if tool.approval_type != POLICY_CONFIRMATION_APPROVAL_TYPE:
        return None
    resolved_tools = (
        config_plugins(config, runtime_paths).tools if tools is None and runtime_paths is not None else tools
    )
    return grant_operation(
        config,
        call.tool_name,
        dict(tool.tool_args or {}),
        tools=resolved_tools,
        toolkit_name=call.toolkit_name,
        runtime_paths=runtime_paths,
        agent_name=agent_name,
        requester_id=requester_id,
    )


async def _publish_cards(
    continuation: ApprovalContinuation,
    plan: ApprovalPausePlan,
    *,
    config: Config,
    runtime_paths: RuntimePaths,
    store: ApprovalStore,
    target: MessageTarget,
    failure_reason: str,
) -> None:
    """Publish every human-gated card already linked by durable identity."""
    manager = approval_manager.get_approval_store()
    approver = resolve_tool_approval_approver(config, runtime_paths, continuation.requester_id)
    tools = config_plugins(config, runtime_paths).tools
    cards = []
    for index, (tool, call) in enumerate(zip(plan.tools, plan.calls, strict=True)):
        if call.decision is not None:
            continue
        if manager is None or approver is None:
            raise RuntimeError(failure_reason)
        card = await manager.prepare_reply_card(
            approval_id=f"{continuation.approval_id}-{continuation.generation}-{index}",
            continuation_id=continuation.approval_id,
            continuation_generation=continuation.generation,
            entity_name=continuation.entity_name,
            response_event_id=continuation.response_event_id,
            tool_call_id=call.tool_call_id,
            tool_name=call.tool_name,
            toolkit_name=call.toolkit_name,
            arguments=deepcopy(dict(tool.tool_args or {})),
            worker_options=tool.worker_approval_options,
            room_id=target.room_id,
            requester_id=continuation.requester_id,
            approver_user_id=approver,
            expires_at_ns=call.expires_at_ns,
            agent_name=call.invoking_agent,
            thread_id=target.resolved_thread_id,
            grant_operation=timed_grant_operation(
                config,
                tool,
                call,
                runtime_paths=runtime_paths,
                tools=tools,
                agent_name=call.invoking_agent,
                requester_id=continuation.requester_id,
            ),
            explicit_confirmation=tool.approval_type == EXPLICIT_CONFIRMATION_APPROVAL_TYPE,
        )
        if card is None:
            raise RuntimeError(failure_reason)
        if (
            requires_exact_worker_approval(call.tool_name, call.toolkit_name)
            and card.arguments_digest != call.arguments_digest
        ):
            msg = "The named worker placement changed before its approval card was ready; retry the request."
            raise RuntimeError(msg)
        cards.append(card)
    if cards:
        assert manager is not None
        if not await manager.reserve_and_publish(
            continuation_principal_id=store.principal_id,
            continuation_id=continuation.approval_id,
            continuation_generation=continuation.generation,
            cards=tuple(cards),
        ):
            raise RuntimeError(failure_reason)
    elif (
        await store.activate_approval_continuation(
            continuation.approval_id,
            expected_generation=continuation.generation,
        )
        is None
    ):
        raise RuntimeError(failure_reason)


async def publish_generation(
    continuation: ApprovalContinuation,
    plan: ApprovalPausePlan,
    *,
    config: Config,
    runtime_paths: RuntimePaths,
    store: ApprovalStore,
    target: MessageTarget,
    failure_reason: str,
    retry_sources: Callable[[str, tuple[str, ...]], None],
) -> None:
    """Publish every required card of a paused generation, release its lease, and wake it when it is executable."""
    if continuation.state == "waiting":
        await _publish_cards(
            continuation,
            plan,
            config=config,
            runtime_paths=runtime_paths,
            store=store,
            target=target,
            failure_reason=failure_reason,
        )
        refreshed = await store.approval_continuation(continuation.approval_id)
        if refreshed is None:
            raise RuntimeError(failure_reason)
        continuation = refreshed
    if continuation.state == "ready":
        retry_sources(continuation.room_id, continuation.source_event_ids)
