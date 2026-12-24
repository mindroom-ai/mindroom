"""Publish and wait for exact tool approvals, then rebuild a detached paused turn."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from dataclasses import replace
from datetime import datetime
from functools import partial
from time import time
from typing import TYPE_CHECKING

from mindroom.approval.manager import build_full_event_arguments
from mindroom.approval.placement import approval_card_arguments
from mindroom.approval.response import identify_approval_tools, plan_approval_calls
from mindroom.approval.tool_owners import required_approval_tool_names
from mindroom.event_journal.approval_calls import approval_arguments_digest
from mindroom.history.session_context import create_scope_session_storage
from mindroom.history.types import HistoryScope
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.response_turn import PausedAnswer, PausedRun, own_approved_calls
from mindroom.session_storage.lanes import run_session_storage_operation
from mindroom.tool_system.plugins import config_plugins
from mindroom.turn_model import ModelScope, resolve_turn_model

if TYPE_CHECKING:
    from mindroom.api.run_service import LiveRun
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.response_turn import PausedAttempt
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

__all__ = ["ask_for_approvals", "read_paused_record", "resume_approved_turn", "wait_for_approvals"]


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
    calls = []
    for tool, call in zip(plan.tools, plan.calls, strict=True):
        assert tool.pause_id is not None
        full = None
        if call.decision is None:
            arguments, digest = approval_card_arguments(
                tool.tool_name,
                tool.tool_args,
                paths,
                toolkit_name=call.toolkit_name,
                agent_name=call.invoking_agent,
                worker_options=tool.worker_approval_options,
            )
            if (digest or approval_arguments_digest(arguments)) == call.arguments_digest:
                redacted = build_full_event_arguments(arguments, {})
                full = redacted if redacted is not None and "__redaction_failed__" not in redacted else None
        calls.append((replace(call, tool_call_id=tool.pause_id), full))
    async with live.condition:
        live.last_event = await live.store.ask(row.id, row.owner, row.requester_id, calls)
        live.condition.notify_all()


async def wait_for_approvals(live: LiveRun) -> None:
    """Wait only on the durable deadlines and notifications from the authenticated decision route."""
    async with live.condition:
        while calls := await live.store.open_approvals(live.row.id):
            now = time()
            deadlines = [
                (datetime.fromisoformat(call["expires_at"]).timestamp(), call["approval_id"]) for call in calls
            ]
            for deadline, approval_id in deadlines:
                if deadline <= now:
                    await live.decide(approval_id, "expired", None, None)
            if (delay := min(deadline for deadline, _ in deadlines) - now) > 0:
                with suppress(TimeoutError):
                    await asyncio.wait_for(live.condition.wait(), delay)


def _pending_ids(record: RunRecord) -> dict[str, str]:
    ids = {}
    for requirement in record.requirements:
        if requirement.needs_confirmation:
            tool = requirement.tool_execution
            assert tool.pause_id is not None
            ids[tool.pause_id] = tool.tool_call_id
    return ids


async def read_paused_record(
    live: LiveRun,
    config: Config,
    paths: RuntimePaths,
    identity: ToolExecutionIdentity,
) -> RunRecord | None:
    """Recover only the newest attempt, and only if the whole pause has its journal rows."""
    open_store = partial(
        create_scope_session_storage,
        scope=HistoryScope("agent", identity.agent_name),
        config=config,
        runtime_paths=paths,
        execution_identity=identity,
    )
    records = await run_session_storage_operation(
        open_store,
        lambda store: store.list_runs(live.row.session_id),
        session_id=live.row.session_id,
    )
    if not records or not isinstance(record := records[-1], RunRecord) or record.status is not RunStatus.paused:
        return None
    ids = _pending_ids(record)
    return record if ids and len(await live.store.approval_answers(live.row.id, tuple(ids))) == len(ids) else None


async def resume_approved_turn(
    live: LiveRun,
    record: RunRecord,
    config: Config,
    paths: RuntimePaths,
    identity: ToolExecutionIdentity,
) -> PausedRun:
    """Translate pause IDs back to the provider calls of this attempt and check current toolkit access."""
    ids = _pending_ids(record)
    answers = await live.store.approval_answers(live.row.id, tuple(ids))
    assert len(answers) == len(ids)
    assert all(call.decision is not None for call in answers)
    calls = tuple(replace(call, tool_call_id=ids[call.tool_call_id]) for call in answers)
    required = await required_approval_tool_names(
        identity.agent_name,
        own_approved_calls(record, calls),
        config=config,
        runtime_paths=paths,
        tools=config_plugins(config, paths).tools,
        execution_identity=identity,
        delegation_depth=0,
    )
    return PausedRun(
        record=record,
        model=resolve_turn_model(
            config,
            paths,
            ModelScope(entity=identity.agent_name, explicit=record.model_name),
            None,
        ),
        calls=calls,
        required_tool_names=required,
        answer=PausedAnswer(text=record.content or ""),
        replay_history=True,
        checkpoints=True,
    )
