"""Settle explicit compaction requests without editing results a model has already read."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.history.types import MID_TURN_COMPACTION_QUEUED_TEXT, HistoryScope
from mindroom.history.unread_tool_results import tool_results_handoff
from mindroom.hooks.enrichment import runtime_enrichment_message
from mindroom.llm.messages import COMPACTION_STATUS_KEY, is_compaction_status_message, stable_serialize
from mindroom.llm.runs import TeamRunRecord

if TYPE_CHECKING:
    from collections.abc import Collection, Sequence

    from mindroom.agent_loop.spec import RunContext
    from mindroom.llm.messages import Message
    from mindroom.llm.runs import AnyRunRecord

__all__ = [
    "carry_live_compaction_request",
    "reconcile_orphaned_compaction_results",
    "report_compaction_status",
    "settle_compaction_at_loop_end",
    "take_paused_handoff_marker",
]

# An owner has one coalesced request in its scope, even if no direct tool result names it.
_PAUSED_COMPACTION_KEY = "mindroom_pending_compaction"
_PAUSED_HANDOFF_KEY = "mindroom_paused_after_tool_results_handoff"
_PAUSE_SKIP = "Mid-turn compaction skipped: the run paused before compaction could run."
_END_SKIP = "Mid-turn compaction skipped: the run ended before compaction could run."
_INTERRUPTED_SKIP = "Mid-turn compaction skipped: the run was interrupted before compaction could finish."


def _trailing_tools(messages: Sequence[Message]) -> dict[str, Message]:
    """Find the current batch only, not results from earlier requests or replayed history."""
    trailing: dict[str, Message] = {}
    for message in reversed(messages):
        # A status notice already settled this batch. Its results may have been sent by a summary fork.
        if message.role == "assistant" or message.from_history or is_compaction_status_message(message):
            break
        if message.role == "tool" and message.tool_call_id is not None:
            trailing.setdefault(message.tool_call_id, message)
    return trailing


def _rewrite_results(
    record: AnyRunRecord,
    candidates: dict[str, Message],
    text: str,
    *,
    is_error: bool = False,
) -> bool:
    changed: dict[str, Message] = {}
    for call_id, message in candidates.items():
        if (
            message.tool_name == "compact_context"
            and isinstance(message.content, str)
            and message.content.startswith(MID_TURN_COMPACTION_QUEUED_TEXT)
        ):
            # A job notice may have been acknowledged and appended to the optimistic result.
            message.content = text + message.content.removeprefix(MID_TURN_COMPACTION_QUEUED_TEXT)
            message.tool_call_error = is_error
            changed[call_id] = message
    if not changed:
        return False
    _sync_tool_executions(record, changed)
    return True


def _sync_tool_executions(record: AnyRunRecord, changed: dict[str, Message]) -> None:
    for execution in reversed(record.tools or []):
        if (updated := changed.pop(execution.tool_call_id, None)) is not None:
            execution.result = stable_serialize(updated.content)
            execution.is_error = updated.tool_call_error
        if not changed:
            break


def _append_status(
    messages: list[Message],
    record: AnyRunRecord,
    trailing: dict[str, Message],
    text: str,
    *,
    strict: bool,
) -> None:
    if strict and trailing:
        # Live tool continuations accept only tool results, plus any necessary media follow-up.
        call_id, last = next(iter(trailing.items()))
        if isinstance(last.content, list):
            last.content = [*last.content, {"type": "text", "text": text}]
        else:
            last.content = f"{last.content}\n\n{text}" if last.content else text
        _sync_tool_executions(record, {call_id: last})
    else:
        messages.append(runtime_enrichment_message(COMPACTION_STATUS_KEY, text, event="notice"))


def report_compaction_status(
    messages: list[Message],
    record: AnyRunRecord,
    call_ids: Collection[str],
    text: str,
    *,
    strict: bool,
    is_error: bool = False,
    results_unsent: bool = True,
) -> None:
    """Correct unsent results, or deliver a point-in-time notice to the run owning the fold."""
    trailing = _trailing_tools(messages) if results_unsent else {}
    candidates = {call_id: message for call_id, message in trailing.items() if call_id in call_ids}
    if not _rewrite_results(record, candidates, text, is_error=is_error):
        _append_status(messages, record, trailing, text, strict=strict)


def carry_live_compaction_request(record: AnyRunRecord, run: RunContext, *, resuming: bool) -> None:
    """Only a same-turn resume still has its fold in memory, so it need not report losing it."""
    if resuming and run.compaction_requests and record.metadata is not None:
        record.metadata.pop(_PAUSED_COMPACTION_KEY, None)


def reconcile_orphaned_compaction_results(
    messages: list[Message],
    record: AnyRunRecord,
    active_call_ids: set[str],
    *,
    strict: bool,
    results_unsent: bool = True,
) -> None:
    """Report requests lost across a persisted pause, even if their results were sent by team members."""
    trailing = _trailing_tools(messages) if results_unsent else {}
    candidates = {call_id: message for call_id, message in trailing.items() if call_id not in active_call_ids}
    rewritten = _rewrite_results(record, candidates, _PAUSE_SKIP)
    lost_request = (record.metadata or {}).pop(
        _PAUSED_COMPACTION_KEY,
        False,
    )
    if lost_request and not rewritten:
        _append_status(messages, record, trailing, _PAUSE_SKIP, strict=strict)


def take_paused_handoff_marker(record: AnyRunRecord) -> bool:
    """Consume the marker that a paused request's transient prefix cannot be restored."""
    return (record.metadata or {}).pop(_PAUSED_HANDOFF_KEY, False) is True


def settle_compaction_at_loop_end(
    messages: list[Message],
    record: AnyRunRecord,
    run: RunContext,
    *,
    paused: bool,
    interrupted: bool,
    results_unsent: bool,
) -> None:
    """Remember a pending fold and lost prefix on a pause, or settle work the owner won't request again."""
    if paused and tool_results_handoff(messages, consumed=True) is not None:
        record.metadata = {**(record.metadata or {}), _PAUSED_HANDOFF_KEY: True}
    team = isinstance(record, TeamRunRecord)
    scope = run.history_scope
    if scope is not None and scope.kind == "team" and not team:
        return  # Even a finished member leaves its request queued for its leader.
    if scope is None:
        scope_id = record.team_id if team else record.agent_id
        if not scope_id:
            return
        scope = HistoryScope(kind="team" if team else "agent", scope_id=scope_id)
    requests = run.compaction_requests
    request = requests.get(scope) if requests is not None else None
    if paused:
        if request is not None:
            record.metadata = {**(record.metadata or {}), _PAUSED_COMPACTION_KEY: True}
        return
    if request is not None and request.results_sent:
        results_unsent = False
    reconcile_orphaned_compaction_results(
        messages,
        record,
        set(request.tool_call_ids) if request is not None else set(),
        strict=False,
        results_unsent=results_unsent,
    )
    if request is not None and requests is not None:
        requests.pop(scope)
        report_compaction_status(
            messages,
            record,
            request.tool_call_ids,
            _INTERRUPTED_SKIP if interrupted else _END_SKIP,
            strict=False,
            results_unsent=results_unsent,
        )
