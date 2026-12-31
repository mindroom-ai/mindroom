"""Checkpoints of a running run, and the recovery of a run that ended without finishing.

A run stores its terminal record once, when it ends. Its hooks also save its progress as a cancelled row before
follow-up requests, before tool dispatch, and as calls in a batch finish. History never replays this row until recovery.
Recovery turns such a row, or one a stop or a recoverable failure left, into a finished turn that holds the
stored messages as the run sent them, moving any unsent media from the last batch's results to a following user message.
Later requests replay the sent prefix unchanged, so they extend the interrupted run's requests and a provider's
prompt cache still matches them. A run a restart cut short is recovered once it produced prose or called a tool;
a run its user stopped, once a response of it had begun.
"""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from dataclasses import replace
from typing import TYPE_CHECKING, Any, NamedTuple

from mindroom.agent_loop.model_loop import SendRequest
from mindroom.agent_loop.tools import media_follow_up, tool_result_message
from mindroom.history.interrupted_replay import stored_turn_input
from mindroom.history.run_visibility import is_model_history_visible_run, run_in_scope
from mindroom.llm.messages import Message
from mindroom.llm.runs import RunRecord, RunStatus, SettledTool, TeamRunRecord, ToolExecution, joined_texts
from mindroom.logging_config import get_logger
from mindroom.owner_run_options import restore_owner_run
from mindroom.run_metadata_keys import (
    CONTINUED_RUNS_METADATA_KEY,
    LEGACY_COST_ID,
    MATRIX_RESPONSE_EVENT_ID_METADATA_KEY,
)
from mindroom.session_storage.codec import source_event_ids
from mindroom.session_storage.store import write_with_session_state
from mindroom.session_storage.summary_rows import folded_tool_call_ids, has_folded_wake
from mindroom.usage.storage import carry_request_usage
from mindroom.usage.turn import merge_usage, turn_metrics_by_run, with_prior_usage

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Collection, Iterator, Mapping, Sequence

    from mindroom.agent_loop.model_loop import (
        AfterPartialDispatchHook,
        BeforeDispatchHook,
        BeforeRequestHook,
        LoopState,
        RequestDecision,
    )
    from mindroom.agent_loop.tools import PlannedCall
    from mindroom.delegation.cost import SubagentCost
    from mindroom.history.types import HistoryScope
    from mindroom.llm.runs import AnyRunRecord
    from mindroom.llm.usage import RunMetrics
    from mindroom.owner_run_options import OwnerRun
    from mindroom.run_storage import RunStorage
    from mindroom.session_storage.store import ConversationStore, SaveOutcome
    from mindroom.session_storage.types import ConversationSession

logger = get_logger(__name__)

# What answers a call that had no result when its run was cut short, so every stored call has an answer.
INTERRUPTED_CALL_RESULT = (
    "Interrupted before this call returned a result, so it may have partly run. "
    "Check whether it took effect before repeating a call with side effects."
)
# What a run its user stopped ends with, after the text of the response the stop cut off, so the model reads why its
# work ends there. It follows everything the run's requests sent, so they still match a provider's prompt cache.
STOPPED_BY_USER_NOTE = "(turn stopped by the user before completion)"
FAILED_TURN_NOTE = "(turn failed before completion)"
# Set in the metadata of a run recovery finished, which did not end on its own.
_RECOVERED_RUN_KEY = "mindroom_recovered_run"
_CRASH_LOOP_ERROR = "Left out of history: the turn kept being interrupted while it continued from this run."


class CheckpointHooks(NamedTuple):
    """Checkpoint the accepted work before a request and the tool calls before and during dispatch."""

    before_request: BeforeRequestHook
    before_dispatch: BeforeDispatchHook
    after_partial_dispatch: AfterPartialDispatchHook


async def save_run_checkpoint(store: ConversationStore, session: ConversationSession, run: AnyRunRecord) -> SaveOutcome:
    """Save ``run``, a copy of a running run nothing else changes, as a cancelled row; storage failures propagate.

    The row is cancelled so that, if the process dies before the run's terminal record replaces it, history skips it
    until recovery finishes it. The run and the session state its tools ran with commit together, without its usage.
    """
    run.status = RunStatus.cancelled
    run.messages = [message.for_history() for message in run.messages if not message.ephemeral]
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

    The hooks save the run before a tool batch runs, so its row ends in the calls about to take effect, as the calls
    of a batch finish, and before each further request, so it holds settled usage, accepted prose and tool results,
    including a subagent's answer the run paused for. A failed save is logged and the reply can continue.
    ``on_saved``, when given, runs after each checkpoint whose row is written.
    """
    if storage is None or storage.store is None or storage.usage_kind is not None:
        return None
    store, session = storage.store.for_checkpoints(), storage.session

    async def checkpoint(
        state: LoopState,
        results: Sequence[Message] = (),
        *,
        settled: list[tuple[int, SettledTool]] | None = None,
    ) -> None:
        record = state.record
        # The run's task waits here, so nothing changes the messages the copy shares. Siblings can still update
        # their executions and append paused team members while the checkpoint is written.
        run = replace(
            record,
            messages=[*state.history_messages, *results],
            tools=[replace(tool) if isinstance(tool, ToolExecution) else tool for tool in record.tools]
            if record.tools is not None
            else None,
        )
        if isinstance(run, TeamRunRecord):
            run.member_responses = list(run.member_responses)
        try:
            with _checkpoint_tool_rows(record, run, settled):
                outcome = await save_run_checkpoint(store, session, run)
        except Exception:
            logger.warning("run_checkpoint_failed", run_id=run.run_id, exc_info=True)
            return
        if outcome == "written" and on_saved is not None:
            await on_saved(run)

    async def before_request(state: LoopState) -> RequestDecision:
        if (
            state.request_index > 0
            or state.record.tools
            or (state.record.content or "").strip()
            or (isinstance(state.record, RunRecord) and state.record.child_budget_stop is not None)
        ):
            settled = await _prepare_settled_executions(state.record, store)
            await checkpoint(state, settled=settled)
        return SendRequest()

    async def before_dispatch(state: LoopState, _planned: Sequence[PlannedCall]) -> None:
        await checkpoint(state)

    return CheckpointHooks(before_request, before_dispatch, checkpoint)


@contextmanager
def _checkpoint_tool_rows(
    record: AnyRunRecord,
    snapshot: AnyRunRecord,
    settled: list[tuple[int, SettledTool]] | None,
) -> Iterator[None]:
    """Keep a full PostgreSQL encoding only for the first save, not in the run or callback."""
    if not settled:
        yield
        return
    live_tools, snapshot_tools = record.tools, snapshot.tools
    assert live_tools is not None
    assert snapshot_tools is not None
    for i, tool in settled:
        live_tools[i] = replace(tool, checkpoint_row=None) if tool.checkpoint_row is not None else tool
        snapshot_tools[i] = tool
    try:
        yield
    finally:
        for i, _tool in settled:
            snapshot_tools[i] = live_tools[i]
        settled.clear()


async def _prepare_settled_executions(record: AnyRunRecord, store: ConversationStore) -> list[tuple[int, SettledTool]]:
    """Seal the finished versions at the request barrier, after dispatch and unsent-result edits."""
    finished = [
        (i, tool)
        for i, tool in enumerate(record.tools or ())
        if isinstance(tool, ToolExecution)
        and not tool.is_paused
        and (tool.result is not None or tool.is_error is not None or tool.confirmed is False)
    ]
    if not finished:
        return []

    def seal() -> list[tuple[int, SettledTool]]:
        sealed = []
        for i, tool in finished:
            try:
                if (settled := store.settle_tool(tool)) is not None:
                    sealed.append((i, settled))
            except Exception:
                logger.warning("run_checkpoint_tool_seal_failed", tool_call_id=tool.tool_call_id, exc_info=True)
        return sealed

    return await asyncio.to_thread(seal)


def is_recovered_run(run: AnyRunRecord) -> bool:
    """Return whether recovery finished ``run``, which was cut short and did not complete on its own."""
    return bool((run.metadata or {}).get(_RECOVERED_RUN_KEY))


def checkpoint_has_settled_usage(run: AnyRunRecord) -> bool:
    """Return whether an unrecovered checkpoint has usage or observed calls to record separately from history."""
    metrics = run.metrics
    return (
        run.status is RunStatus.cancelled
        and not is_recovered_run(run)
        and (bool(run.provider_calls) or (metrics is not None and (metrics.reported or bool(metrics.details))))
    )


def recover_interrupted_run(
    store: ConversationStore,
    session: ConversationSession,
    run: AnyRunRecord,
) -> bool:
    """Finish the cancelled top-level ``run`` of ``session`` as a turn history replays; return whether it is one now.

    The turn keeps the run's sent messages exactly, reasoning included, so a later request replays what the run's
    own requests sent. Only what no request could follow changes: the usage a cut-off response left on a message
    without content goes (the run keeps its request's usage), and each call of the last batch that has no result
    message gets one, the result its execution recorded when a sibling finished before the stop, the denial of a call
    its approval denied, else ``INTERRUPTED_CALL_RESULT``. Unsent media on the last batch's results moves to a following
    user message. A run that produced no prose and called no tool, not even one a mid-turn fold took into the scope's
    summary, holds no work to keep. Recovery records the run's usage.
    """
    if run.status is not RunStatus.cancelled or run.parent_run_id is not None:
        return False
    return _recover_run_tail(store, session, run, ending_note=None)


def _recover_run_tail(
    store: ConversationStore,
    session: ConversationSession,
    run: AnyRunRecord,
    *,
    ending_note: str | None,
    keep_cut_off_only: bool = False,
) -> bool:
    """Keep the sent prefix, finish its last batch without dispatch, and optionally add an ending."""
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
        and not (keep_cut_off_only and cut_off)
        and not folded_tool_call_ids(store, session_id=session.session_id, run_id=run.run_id)
    ):
        return False
    # A resumed approval can answer a call after a media message from the calls that finished before the pause.
    # Look past that media, but insert any missing results next to the leading results without moving what was sent.
    start = end = len(messages) if calling is None else calling + 1
    while end < len(messages) and messages[end].role == "tool":
        end += 1
    answered = {message.tool_call_id for message in messages[start:] if message.role == "tool"}
    tools = run.editable_tools()
    # A provider may reuse a call id within one run; the last batch's executions are the last recorded.
    places = {tool.tool_call_id: place for place, tool in enumerate(tools)}
    results = [replace(message) for message in messages[start:end]]
    for call in () if calling is None else messages[calling].tool_calls or ():
        call_id = call["id"]
        if call_id in answered:
            continue
        place = places.get(call_id)
        if place is None:
            places[call_id] = place = len(tools)
            tools.append(ToolExecution(tool_call_id=call_id, tool_name=call["function"]["name"]))
        execution = tools[place]
        answer = execution.answer
        if execution.result is None and (execution.is_error is None or answer is not None):
            execution = tools[place] = replace(
                execution,
                result=answer or INTERRUPTED_CALL_RESULT,
                is_error=True,
                requires_confirmation=None,
            )
        results.append(tool_result_message(execution))
    follow_up = [media] if (media := media_follow_up(results)) is not None else []
    ending = []
    if ending_note is not None:
        shown = "".join(message.meta.cut_off_text or "" for message in reversed(cut_off))
        ending = [Message(role="assistant", content=joined_texts((shown, ending_note)))]
    recovered = replace(
        run,
        messages=[*messages[:start], *results, *follow_up, *messages[end:], *ending],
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

    Link the run to the message that shows the reply, so redacting the message removes it. A team's reply shows its
    members' text, which its leader's run does not hold, so a team's run stays as it is. A run that finished before
    the stop reached it, such as one stopped while its toolkits closed, also stays as it is.

    A recovered run ends with an assistant message holding the text the stop cut off (``meta.cut_off_text``) and
    ``STOPPED_BY_USER_NOTE``; no replay continues it. Even a run that called no tool is kept once it responded.
    """
    run = store.get_run(run_id)
    if not isinstance(run, RunRecord) or run.parent_run_id is not None:
        return False
    if run.status is not RunStatus.completed and (
        run.status is not RunStatus.cancelled
        or not _recover_run_tail(store, session, run, ending_note=STOPPED_BY_USER_NOTE, keep_cut_off_only=True)
    ):
        return False
    if response_event_id is not None:
        link_response_event(store, session.session_id, run_id, response_event_id)
    return True


def recover_failed_run(
    store: ConversationStore,
    session: ConversationSession,
    run_id: str,
    response_event_id: str | None,
) -> bool:
    """Keep the native messages of a failed agent turn that produced work, and link its error reply.

    The caller decides which failures are safe to replay. Only history becomes completed; the reply still failed.
    """
    run = store.get_run(run_id)
    if not isinstance(run, RunRecord) or run.parent_run_id is not None or run.status is not RunStatus.error:
        return False
    if not _recover_run_tail(store, session, run, ending_note=FAILED_TURN_NOTE):
        return False
    if response_event_id is not None:
        link_response_event(store, session.session_id, run_id, response_event_id)
    return True


class InterruptedTurn(NamedTuple):
    """Unlinked attempts and their usage and metadata, and whether an attempt compacted the runtime wake."""

    attempts: list[str]
    usage: dict[str, RunMetrics]
    ran: dict[str, dict[str, Any] | None]
    prompt_folded: bool = False
    owner_run: OwnerRun | None = None
    model_calls: int = 0

    def continuation_metadata(self, receipts: SubagentCost) -> dict[str, Any]:
        """Link the attempts the next run continues and carry their receipts and usage into it."""
        metadata = {CONTINUED_RUNS_METADATA_KEY: self.attempts, **receipts.to_metadata()}
        return with_prior_usage(metadata, self.usage) or metadata


async def wake_was_folded(store: ConversationStore, session_id: str, scope: HistoryScope, ids: Collection[str]) -> bool:
    """Check the stored scope off the event loop before resuming a wake turn."""
    return await asyncio.to_thread(has_folded_wake, store, session_id=session_id, scope_key=scope.key, event_ids=ids)


def _recover_interrupted_attempt(
    store: ConversationStore,
    session: ConversationSession,
    run: AnyRunRecord,
    *,
    natively: bool,
) -> bool:
    """Recover a replayable turn, or record the checkpoint's usage without making it visible."""
    if natively and recover_interrupted_run(store, session, run):
        return True
    if checkpoint_has_settled_usage(run):
        store.save_run(session, run, record_usage=True)
    return False


def recover_interrupted_turn(
    store: ConversationStore,
    session_id: str,
    scope: HistoryScope,
    event_ids: Collection[str],
    *,
    natively: bool,
    owner_run_invocation: str | None = None,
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
    """
    session = store.load_session(session_id)
    if session is None:
        return InterruptedTurn([], {}, {})
    loaded = {run.run_id for run in session.runs}
    attempts: list[str] = []
    usage: list[Mapping[str, RunMetrics]] = []
    ran: dict[str, dict[str, Any] | None] = {}
    owner_run = None
    model_calls = 0
    prompt_folded = has_folded_wake(store, session_id=session_id, scope_key=scope.key, event_ids=event_ids)
    # The loaded session leaves out the runs a summary covers, so the turn's attempts are read from every stored run.
    runs = store.list_runs(session_id)
    for run in runs:
        if run.parent_run_id is not None or not run_in_scope(run, scope):
            continue
        restored = restore_owner_run(run) if owner_run_invocation is not None else None
        matches_invocation = restored is not None and restored.invocation == owner_run_invocation
        if matches_invocation:
            assert restored is not None
            owner_run = (
                restored
                if owner_run is None
                else replace(
                    owner_run,
                    fulfilled=owner_run.fulfilled or restored.fulfilled,
                    objective=owner_run.objective or restored.objective,
                    goal_status=owner_run.goal_status if owner_run.fulfilled else restored.goal_status,
                )
            )
        # Reruns can have only the original sources in storage. Source overlap can recover history, not consent.
        if not matches_invocation and not source_event_ids(run.metadata).intersection(event_ids):
            continue
        recovered = _recover_interrupted_attempt(store, session, run, natively=natively)
        was_recovered = is_recovered_run(run)
        if not natively and was_recovered and is_model_history_visible_run(run) and run.run_id in loaded:
            store.save_interrupted_record(session, replace(run, status=RunStatus.error, error=_CRASH_LOOP_ERROR))
        if MATRIX_RESPONSE_EVENT_ID_METADATA_KEY not in (run.metadata or {}):
            attempts.append(run.run_id)
            # An unfinished attempt spends its requests even if it left nothing to recover into history. A goal's
            # stopped proposal is completed, but that invocation still spends its requests before its next attempt.
            if matches_invocation or recovered or was_recovered or run.status is not RunStatus.completed:
                # Current counts include earlier attempts; legacy rows only tell us their own spend.
                if run.model_calls is None:
                    model_calls += run.model_calls_before_resume
                else:
                    model_calls = max(model_calls, run.model_calls)
            prompt_folded = prompt_folded or stored_turn_input(run.messages).prompt_folded
            members = [
                member for member in runs if isinstance(member, RunRecord) and member.parent_run_id == run.run_id
            ]
            usage.append(turn_metrics_by_run(run, member_overrides=members))
            ran.update({record.run_id: record.metadata for record in (run, *members)})
    spent = {run_id: used for run_id, used in merge_usage(*usage).items() if run_id != LEGACY_COST_ID}
    return InterruptedTurn(attempts, spent, ran, prompt_folded, owner_run, model_calls)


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
    "FAILED_TURN_NOTE",
    "INTERRUPTED_CALL_RESULT",
    "STOPPED_BY_USER_NOTE",
    "CheckpointHooks",
    "InterruptedTurn",
    "checkpoint_has_settled_usage",
    "checkpoint_hooks",
    "is_recovered_run",
    "link_response_event",
    "recover_failed_run",
    "recover_interrupted_run",
    "recover_interrupted_turn",
    "recover_stopped_run",
    "save_run_checkpoint",
    "wake_was_folded",
]
