"""Publish and wait for exact tool approvals, then rebuild a detached paused turn."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from dataclasses import replace
from time import time_ns
from typing import TYPE_CHECKING

from mindroom.approval.manager import build_full_event_arguments
from mindroom.approval.placement import approval_card_arguments
from mindroom.approval.response import identify_approval_tools, plan_approval_calls
from mindroom.approval.tool_owners import required_approval_tool_names
from mindroom.background_tasks import run_coroutine_until_complete
from mindroom.redaction import REDACTION_FAILED
from mindroom.response_turn import PausedAnswer, PausedRun, own_approved_calls
from mindroom.tool_system.plugins import config_plugins
from mindroom.turn_model import ModelScope, resolve_turn_model

if TYPE_CHECKING:
    from mindroom.api.run_service import LiveRun
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.event_journal.approval_calls import ApprovalCall
    from mindroom.llm.runs import RunRecord
    from mindroom.response_turn import PausedAttempt
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

__all__ = ["ask_for_approvals", "pending_approval_ids", "resume_approved_turn", "wait_for_approvals"]


async def ask_for_approvals(live: LiveRun, paused: PausedAttempt, config: Config, paths: RuntimePaths) -> None:
    """Store the policy's complete plan without publishing any unreviewable arguments."""
    row = live.row
    assert row.requester_id is not None
    plan = await plan_approval_calls(
        identify_approval_tools(paused, default_agent_name=row.agent),
        config=config,
        runtime_paths=paths,
        requester_id=row.requester_id,
        toolkit_owners=paused.toolkit_owners,
        room_id=None,
        thread_id=None,
    )
    if any(call.decision is None for call in plan.calls):
        await run_coroutine_until_complete(live.shell.close())
    calls = []
    for tool, call in zip(plan.tools, plan.calls, strict=True):
        assert tool.pause_id is not None
        full = None
        if call.decision is None:
            arguments, _ = approval_card_arguments(
                tool.tool_name,
                tool.tool_args,
                paths,
                toolkit_name=call.toolkit_name,
                agent_name=call.invoking_agent,
                worker_options=tool.worker_approval_options,
            )
            full = await asyncio.to_thread(build_full_event_arguments, arguments, {})
            if full == {"__redaction_failed__": REDACTION_FAILED}:
                full = None
        calls.append((replace(call, tool_call_id=tool.pause_id), full))
    async with live.condition:
        live.last_event = await live.store.ask(row.id, row.owner, row.requester_id, calls)
        live.condition.notify_all()


async def wait_for_approvals(live: LiveRun, record: RunRecord) -> tuple[ApprovalCall, ...]:
    """Wait for this pause's durable answers, then restore their provider IDs if the run is still ours."""
    row, ids = live.row, pending_approval_ids(record)
    async with live.condition:
        while True:
            answers = await live.store.approval_answers(row.id, tuple(ids))
            open_calls = (call for call in answers if call.decision is None)
            pending = min(open_calls, key=lambda call: call.expires_at_ns, default=None)
            if pending is None:
                break
            if (delay := (pending.expires_at_ns - time_ns()) / 1e9) > 0:
                with suppress(TimeoutError):
                    await asyncio.wait_for(live.condition.wait(), delay)
            elif await live.decide(pending.tool_call_id, "expired", None, None) != "accepted":
                raise asyncio.CancelledError
        saved = await live.store.get(row.id, row.caller)
        if saved is None or saved.owner != row.owner or saved.cancel_requested or len(answers) != len(ids):
            raise asyncio.CancelledError
    return tuple(replace(call, tool_call_id=ids[call.tool_call_id]) for call in answers)


def pending_approval_ids(record: RunRecord) -> dict[str, str]:
    """Map durable pause IDs to the provider IDs in this particular batch."""
    ids = {}
    for requirement in record.requirements:
        if requirement.needs_confirmation:
            tool = requirement.tool_execution
            assert tool.pause_id is not None
            ids[tool.pause_id] = tool.tool_call_id
    return ids


async def resume_approved_turn(
    record: RunRecord,
    calls: tuple[ApprovalCall, ...],
    config: Config,
    paths: RuntimePaths,
    identity: ToolExecutionIdentity,
    model_name: str | None,
) -> PausedRun:
    """Rebuild the paused turn and check current toolkit access."""
    required = await required_approval_tool_names(
        identity.agent_name,
        own_approved_calls(record, calls),
        config=config,
        runtime_paths=paths,
        tools=config_plugins(config, paths).tools,
        execution_identity=identity,
        delegation_depth=0,
    )
    model = resolve_turn_model(config, paths, ModelScope(entity=identity.agent_name, explicit=model_name), None)
    return PausedRun(
        record=record,
        model=model,
        calls=calls,
        required_tool_names=required,
        answer=PausedAnswer(text=record.content or ""),
        replay_history=True,
        checkpoints=True,
    )
