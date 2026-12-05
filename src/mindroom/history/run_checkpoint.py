"""Checkpoints of a running run, and the recovery of a run that ended without finishing.

A run stores its terminal record once, when it ends. Its hooks also save its progress before follow-up requests
and tool dispatch as a cancelled row, which history never replays until recovery.
Recovery turns such a row, or the cancelled row a stop or an orderly shutdown left, into a finished turn that holds the
stored messages as the run sent them. Later requests replay them unchanged, so they extend the interrupted run's
requests and a provider's prompt cache still matches them. A run a restart cut short is recovered once it produced
prose or called a tool; a run its user stopped, once a response of it had begun.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, NamedTuple

from mindroom.agent_loop.model_loop import SendRequest
from mindroom.agent_loop.tools import tool_result_message
from mindroom.ai_run_metadata import merge_usage, prior_usage_by_run
from mindroom.constants import (
    CONTINUED_RUNS_METADATA_KEY,
    LEGACY_COST_ID,
    MATRIX_RESPONSE_EVENT_ID_METADATA_KEY,
    MATRIX_SOURCE_EVENT_REVISIONS_METADATA_KEY,
)
from mindroom.history.interrupted_replay import stored_turn_input
from mindroom.history.run_visibility import is_model_history_visible_run, run_in_scope
from mindroom.llm.messages import Message
from mindroom.llm.runs import RunRecord, RunStatus, ToolExecution
from mindroom.llm.usage import team_run_usage
from mindroom.logging_config import get_logger
from mindroom.owner_run_options import restore_owner_run
from mindroom.session_storage.store import source_event_ids, write_with_session_state
from mindroom.session_storage.summary_rows import folded_tool_call_ids, has_folded_wake
from mindroom.tool_system.events import deserialize_tool_trace, serialize_tool_trace
from mindroom.usage.storage import carry_request_usage

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence

    from mindroom.agent_loop.model_loop import BeforeDispatchHook, BeforeRequestHook, LoopState, RequestDecision
    from mindroom.agent_loop.tools import PlannedCall
    from mindroom.history.types import HistoryScope
    from mindroom.llm.runs import AnyRunRecord
    from mindroom.llm.usage import RunMetrics
    from mindroom.owner_run_options import OwnerRun
    from mindroom.run_storage import RunStorage
    from mindroom.session_storage.store import ConversationStore, SaveOutcome
    from mindroom.session_storage.types import ConversationSession
    from mindroom.tool_system.events import ToolTraceEntry

logger = get_logger(__name__)

# What answers a call that had no result when its run was cut short, so every stored call has an answer.
INTERRUPTED_CALL_RESULT = (
    "Interrupted before this call returned a result, so it may have partly run. "
    "Check whether it took effect before repeating a call with side effects."
)
# What a run its user stopped ends with, after the text of the response the stop cut off, so the model reads why its
# work ends there. It follows everything the run's requests sent, so they still match a provider's prompt cache.
STOPPED_BY_USER_NOTE = "(turn stopped by the user before completion)"
# Set in the metadata of a run recovery finished, which did not end on its own.
_RECOVERED_RUN_KEY = "mindroom_recovered_run"
_CRASH_LOOP_ERROR = "Left out of history: the turn kept being interrupted while it continued from this run."
_COLLECTED_ANSWER_KEY = "mindroom_collected_answer"


class CheckpointHooks(NamedTuple):
    """Checkpoint the accepted work before a request and the tool calls before dispatch."""

    before_request: BeforeRequestHook
    before_dispatch: BeforeDispatchHook


async def save_run_checkpoint(store: ConversationStore, session: ConversationSession, run: AnyRunRecord) -> SaveOutcome:
    """Save ``run``, a copy of a running run nothing else changes, as a cancelled row; storage failures propagate.

    The row is cancelled so that, if the process dies before the run's terminal record replaces it, history skips it
    until recovery finishes it. The run and the session state its tools ran with commit together, without its usage.
    """
    run.status = RunStatus.cancelled
    return await write_with_session_state(
        store,
        session,
        lambda opened, state: opened.save_run(session, run, record_usage=False, state=state),
    )


def checkpoint_hooks(
    storage: RunStorage | None,
    *,
    on_saved: Callable[[AnyRunRecord], Awaitable[None]] | None = None,
) -> CheckpointHooks | None:
    """Return the hooks that checkpoint a run stored in ``storage``, or None for a run that stores no turn.

    The hooks save the run before a tool batch runs, so its row ends in the calls about to take effect, and before
    each further request, so it holds accepted prose or the batch's results, including a subagent's answer the run
    paused for. A checkpoint a reply can do without: a failed save is logged. ``on_saved``, when given, runs after
    each checkpoint whose row is written.
    """
    if storage is None or storage.store is None or storage.usage_kind is not None:
        return None
    store, session = storage.store, storage.session

    async def checkpoint(state: LoopState) -> None:
        # The run's task waits here, so nothing changes the live record and messages the copy shares.
        run = replace(state.record, messages=list(state.history_messages))
        try:
            outcome = await save_run_checkpoint(store, session, run)
        except Exception:
            logger.warning("run_checkpoint_failed", run_id=run.run_id, exc_info=True)
            return
        if outcome == "written" and on_saved is not None:
            await on_saved(run)

    async def before_request(state: LoopState) -> RequestDecision:
        if state.record.tools or (state.record.content or "").strip():
            await checkpoint(state)
        return SendRequest()

    async def before_dispatch(state: LoopState, _planned: Sequence[PlannedCall]) -> None:
        await checkpoint(state)

    return CheckpointHooks(before_request, before_dispatch)


def is_recovered_run(run: AnyRunRecord) -> bool:
    """Return whether recovery finished ``run``, which was cut short and did not complete on its own."""
    return bool((run.metadata or {}).get(_RECOVERED_RUN_KEY))


def recover_interrupted_run(
    store: ConversationStore,
    session: ConversationSession,
    run: AnyRunRecord,
    *,
    stopped: bool = False,
) -> bool:
    """Finish the cancelled top-level ``run`` of ``session`` as a turn history replays; return whether it is one now.

    The turn keeps the run's stored messages exactly, reasoning included, so a later request replays what the run's
    own requests sent. Only what no request could follow changes: the usage a cut-off response left on a message
    without content goes (the run keeps its request's usage), and each call of the last batch that has no result
    message gets one, the result its execution recorded when a sibling finished before the stop, the denial of a call
    its approval denied, else ``INTERRUPTED_CALL_RESULT``. A run that produced no prose and called no tool, not even
    one a mid-turn fold took into the scope's summary, holds no work to keep. Recovery records the run's usage.

    ``stopped`` says the run's user stopped it, so no replay continues it: its turn then ends with one more assistant
    message, the text of the response the stop cut off (``meta.cut_off_text``), which the reply showed, and
    ``STOPPED_BY_USER_NOTE``. A stopped run that called no tool is kept too, once a response of it had begun.
    """
    if run.status is not RunStatus.cancelled or run.parent_run_id is not None:
        return False
    messages = list(run.messages)
    cut_off: list[Message] = []
    while (
        messages and messages[-1].role == "assistant" and not messages[-1].tool_calls and messages[-1].content is None
    ):
        cut_off.append(messages.pop())
    calling = max((index for index, message in enumerate(messages) if message.tool_calls), default=None)
    if (
        calling is None
        and not (run.content or "").strip()
        and not (stopped and cut_off)
        and not folded_tool_call_ids(store, session_id=session.session_id, run_id=run.run_id)
    ):
        return False
    # The batch's results follow its assistant message; a batch cut short stored none of them. A run without one
    # called no tool, or a mid-turn fold took every call into the scope's summary: its messages stay as they are.
    start = end = len(messages) if calling is None else calling + 1
    while end < len(messages) and messages[end].role == "tool":
        end += 1
    answered = {message.tool_call_id for message in messages[start:end]}
    tools = list(run.tools or ())
    # A provider may reuse a call id within one run; the last batch's executions are the last recorded.
    places = {tool.tool_call_id: place for place, tool in enumerate(tools)}
    results = []
    for call in () if calling is None else messages[calling].tool_calls or ():
        call_id = call["id"]
        if call_id in answered:
            continue
        if call_id not in places:
            places[call_id] = len(tools)
            tools.append(ToolExecution(tool_call_id=call_id, tool_name=call["function"]["name"]))
        execution = tools[places[call_id]]
        # A call its approval denied never ran: it is answered with the denial the run recorded.
        denial = execution.confirmation_note if execution.confirmed is False else None
        if execution.result is None and (execution.is_error is None or denial is not None):
            execution = tools[places[call_id]] = replace(
                execution,
                result=denial or INTERRUPTED_CALL_RESULT,
                is_error=True,
                requires_confirmation=None,
                external_execution_required=None,
            )
        results.append(tool_result_message(execution))
    ending = []
    if stopped:
        shown = "".join(message.meta.cut_off_text or "" for message in reversed(cut_off))
        ending = [Message(role="assistant", content=f"{shown.strip()}\n\n{STOPPED_BY_USER_NOTE}".lstrip())]
    recovered = replace(
        run,
        messages=[*messages[:end], *results, *messages[end:], *ending],
        tools=tools,
        status=RunStatus.completed,
        error=None,
        metadata={**(run.metadata or {}), _RECOVERED_RUN_KEY: True},
    )
    carry_request_usage(recovered, cut_off)
    return store.save_run(session, recovered, record_usage=True) == "written"


def recover_stopped_run(
    store: ConversationStore,
    session: ConversationSession,
    run_id: str,
    response_event_id: str | None,
) -> bool:
    """Finish run ``run_id``, of a reply its user stopped, as a turn of its own messages; return whether it is one now.

    That is the stored cancelled run of an agent whose first response had begun (``recover_interrupted_run``), linked
    to the message that shows the reply, so redacting the message removes it. A team's reply shows its members' text,
    which its leader's run does not hold, so a team's run stays as it is, for the turn's own record of what it showed.
    A run that finished before the stop reached it, such as one stopped while its toolkits closed, is its answer and
    stays as it is.
    """
    run = store.get_run(run_id)
    if not isinstance(run, RunRecord):
        return False
    finished = run.status is RunStatus.completed and run.parent_run_id is None
    if not finished and not recover_interrupted_run(store, session, run, stopped=True):
        return False
    if response_event_id is not None:
        link_response_event(store, session.session_id, run_id, response_event_id)
    return True


@dataclass(frozen=True)
class RecoveredAnswer:
    """The run and the collected answer it reached before final delivery hooks or a Matrix write."""

    run: AnyRunRecord
    text: str
    tool_trace: tuple[ToolTraceEntry, ...]
    extra_content: dict[str, Any] | None


def save_collected_answer(
    store: ConversationStore,
    session_id: str,
    run_id: str,
    *,
    reply_id: str,
    delivery_id: str,
    text: str,
    tool_trace: Sequence[ToolTraceEntry],
    extra_content: dict[str, Any] | None,
) -> None:
    """Checkpoint the final draft on its run before delivery, not on intermediate runs that need another attempt."""
    store.patch_run_metadata(
        session_id,
        run_id,
        {
            _COLLECTED_ANSWER_KEY: {
                "reply_id": reply_id,
                "delivery_id": delivery_id,
                "text": text,
                "tool_trace": serialize_tool_trace(tool_trace, include_internal=True),
                "extra_content": extra_content,
            },
        },
    )


def _collected_answer(run: AnyRunRecord, reply: tuple[str, str], source_revisions: object) -> RecoveredAnswer | None:
    """Read a final draft only for the same reply and request, with the same source revisions."""
    metadata = run.metadata or {}
    if (
        run.status is not RunStatus.completed
        or metadata.get(MATRIX_SOURCE_EVENT_REVISIONS_METADATA_KEY) != source_revisions
    ):
        return None
    saved = metadata.get(_COLLECTED_ANSWER_KEY)
    if not isinstance(saved, dict) or (saved.get("reply_id"), saved.get("delivery_id")) != reply:
        return None
    text, trace, extra_content = saved.get("text"), saved.get("tool_trace"), saved.get("extra_content")
    if not isinstance(text, str) or not isinstance(trace, list) or any(not isinstance(entry, dict) for entry in trace):
        return None
    try:
        restored = tuple(deserialize_tool_trace(trace))
    except RuntimeError:
        logger.warning("collected_answer_trace_invalid", run_id=run.run_id, exc_info=True)
        return None
    return RecoveredAnswer(run, text, restored, extra_content if isinstance(extra_content, dict) else None)


class InterruptedTurn(NamedTuple):
    """Unlinked attempts and their usage and metadata, and whether an attempt compacted the runtime wake."""

    attempts: list[str]
    usage: dict[str, RunMetrics]
    ran: dict[str, dict[str, Any] | None]
    prompt_folded: bool = False
    owner_run_fulfilled: bool = False
    model_calls: int = 0
    answer: RecoveredAnswer | None = None


async def wake_was_folded(store: ConversationStore, session_id: str, scope: HistoryScope, ids: Collection[str]) -> bool:
    """Check the stored scope off the event loop before resuming a wake turn."""
    return await asyncio.to_thread(has_folded_wake, store, session_id=session_id, scope_key=scope.key, event_ids=ids)


def recover_interrupted_turn(
    store: ConversationStore,
    session_id: str,
    scope: HistoryScope,
    event_ids: Collection[str],
    *,
    natively: bool,
    owner_run: OwnerRun | None = None,
    reply: tuple[str, str] | None = None,
    source_revisions: object = None,
) -> InterruptedTurn:
    """Recover the runs of ``scope`` cut short while they answered ``event_ids``; return the attempts their replay continues.

    A turn a restart interrupted is replayed, and its replay calls this before it loads history, so its request
    continues from the interrupted attempt's own messages. Without ``natively``, for a turn that keeps being
    interrupted, nothing is recovered and the runs recovered for it earlier leave history as failed runs, so its next
    attempt starts from the conversation before the turn. Either way, every attempt at the turn no answer links yet is
    returned, whatever recovery did with it, so the turn's answer links it (``link_response_event``): a summary can
    hold its work, from its own mid-turn fold or a later compaction, and redacting the answer removes that too.

    The replay's reply reports what those attempts spent with its own: their usage is merged by run id over the
    attempts' rows, a team run's member rows, and the earlier attempts the rows name, without a sum stored without ids.
    If the latest attempt reached final delivery, finish that answer instead of generating it again.
    """
    session = store.load_session(session_id)
    if session is None:
        return InterruptedTurn([], {}, {})
    loaded = {run.run_id for run in session.runs}
    attempts: list[str] = []
    usage: list[Mapping[str, RunMetrics]] = []
    ran: dict[str, dict[str, Any] | None] = {}
    owner_run_fulfilled = False
    model_calls = 0
    answer: RecoveredAnswer | None = None
    prompt_folded = has_folded_wake(store, session_id=session_id, scope_key=scope.key, event_ids=event_ids)
    # The loaded session leaves out the runs a summary covers, so the turn's attempts are read from every stored run.
    runs = store.list_runs(session_id)
    for run in runs:
        if run.parent_run_id is not None or not run_in_scope(run, scope):
            continue
        restored = restore_owner_run(run) if owner_run is not None else None
        # A reaction rerun's rows retain the original sources for redaction, not its synthetic source.
        if (
            restored is not None
            and owner_run is not None
            and restored.option is owner_run.option
            and restored.invocation == owner_run.invocation
        ):
            owner_run_fulfilled |= restored.fulfilled
        elif not source_event_ids(run.metadata).intersection(event_ids):
            continue
        if natively:
            recover_interrupted_run(store, session, run)
        elif is_recovered_run(run) and is_model_history_visible_run(run) and run.run_id in loaded:
            store.save_interrupted_record(session, replace(run, status=RunStatus.error, error=_CRASH_LOOP_ERROR))
        if MATRIX_RESPONSE_EVENT_ID_METADATA_KEY not in (run.metadata or {}):
            attempts.append(run.run_id)
            answer = _collected_answer(run, reply, source_revisions) if reply is not None else None
            # Rows are in log order. Current counts include earlier attempts; older rows only tell us their own spend.
            if run.model_calls is None:
                model_calls += run.model_calls_before_resume
            else:
                model_calls = max(model_calls, run.model_calls)
            prompt_folded = prompt_folded or stored_turn_input(run.messages).prompt_folded
            # A team run's stored member rows are the member runs its usage counts (``team_usage_runs``).
            members = [member for member in runs if member.parent_run_id == run.run_id]
            own = team_run_usage(run.metrics, (member.metrics for member in members))
            usage += [prior_usage_by_run(run.metadata), {} if own is None else {run.run_id: own}]
            ran.update({record.run_id: record.metadata for record in (run, *members)})
    spent = {run_id: used for run_id, used in merge_usage(*usage).items() if run_id != LEGACY_COST_ID}
    return InterruptedTurn(attempts, spent, ran, prompt_folded, owner_run_fulfilled, model_calls, answer)


def link_response_event(store: ConversationStore, session_id: str, run_id: str, response_event_id: str) -> None:
    """Link run ``run_id`` to the Matrix message that shows its answer, and the recovered runs it continued with it.

    The run's metadata names those runs (``CONTINUED_RUNS_METADATA_KEY``). Redacting the message then removes the
    interrupted attempts together with the answer that finished their turn.
    """
    link = {MATRIX_RESPONSE_EVENT_ID_METADATA_KEY: response_event_id}
    store.patch_run_metadata(session_id, run_id, link)
    run = store.get_run(run_id)
    for continued in (run.metadata or {}).get(CONTINUED_RUNS_METADATA_KEY, ()) if run is not None else ():
        store.patch_run_metadata(session_id, continued, link)


__all__ = [
    "INTERRUPTED_CALL_RESULT",
    "STOPPED_BY_USER_NOTE",
    "CheckpointHooks",
    "InterruptedTurn",
    "RecoveredAnswer",
    "checkpoint_hooks",
    "is_recovered_run",
    "link_response_event",
    "recover_interrupted_run",
    "recover_interrupted_turn",
    "recover_stopped_run",
    "save_collected_answer",
    "save_run_checkpoint",
    "wake_was_folded",
]
