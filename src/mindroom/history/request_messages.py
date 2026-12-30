# Adapted from Agno (https://github.com/agno-agi/agno), Copyright 2025-2026 Agno Inc., Apache License 2.0; modified by MindRoom.
"""Assemble model requests from a scope's stored runs, its compaction summary, and the current turn.

The replay limits keep the newest runs, messages, and tool results of a scope's stored history.
"""

from __future__ import annotations

from collections import deque
from copy import deepcopy
from dataclasses import dataclass, fields, replace
from itertools import islice, takewhile
from types import NoneType
from typing import TYPE_CHECKING, Any

from mindroom.history.message_content import project_history_media_for_replay, with_tool_calls
from mindroom.history.run_visibility import replays_in_scope
from mindroom.history.summary_message import compaction_summary_message, is_scope_summary, summary_follows
from mindroom.history.tool_pruning import apply_pruned_tool_outputs
from mindroom.history.types import history_scope_state_from_metadata
from mindroom.llm.media import Audio, File, Image, Video
from mindroom.llm.message_meta import UNSET, InvalidStamp, MessageMeta, ModelProvenance
from mindroom.llm.messages import (
    Message,
    is_continuation_notice,
    is_media_follow_up,
    is_point_in_time_notice,
    is_queued_notice_message,
)
from mindroom.llm.usage import MessageMetrics, TokenCounts
from mindroom.logging_config import get_logger

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from mindroom.history.types import HistoryScope, ResolvedHistorySettings, ResolvedReplayPlan, ScopeSummary
    from mindroom.llm.runs import AnyRunRecord
    from mindroom.media_inputs import MediaInputs
    from mindroom.session_storage.types import ConversationSession


logger = get_logger(__name__)


@dataclass(frozen=True, kw_only=True)
class TurnMessages:
    """A new turn's input around its prompt.

    ``context`` holds the Matrix messages the scope has not stored yet, sent before the prompt and stored with the run.
    Ephemeral ``transient`` messages precede the prompt and are omitted from stored history. Other turn context
    follows the prompt and is stored there unless the run stopped after a call. Replaying it outside the history
    message limit keeps the request prefix intact for provider caches.
    """

    prompt: Message
    context: tuple[Message, ...] = ()
    transient: tuple[Message, ...] = ()

    def with_history_prompt(self, prompt: str | None) -> TurnMessages:
        """Preserve the raw prompt instead of the augmented message when storing this turn."""
        if prompt is None:
            return self
        return replace(self, prompt=replace(self.prompt, history_content=prompt))

    def in_request_order(self) -> tuple[Message, ...]:
        """Send context, ephemeral instructions, the prompt, then the remaining transient context."""
        return (
            *self.context,
            *(m for m in self.transient if m.ephemeral),
            self.prompt,
            *(m for m in self.transient if not m.ephemeral),
        )


def scope_history_messages(
    runs: Sequence[AnyRunRecord],
    *,
    scope: HistoryScope,
    num_history_runs: int | None = None,
    num_history_messages: int | None = None,
    max_tool_calls_from_history: int | None = None,
    pruned_tool_outputs: Mapping[str, int] | None = None,
) -> list[Message]:
    """Return the stored history one request of ``scope`` replays, oldest first.

    ``runs`` are the session's runs in stored order. Omitted limits keep the whole scope. The run limit applies before
    the message limit, which counts only messages that replay; leading tool results cannot replay without their calls,
    even when a media follow-up precedes them.
    Turn context (``is_turn_context=True``) replays where it was sent, except under a message limit, which counts
    conversation only. Continuation notices, context meters, and compaction status notices stay in place in that window
    without taking a slot, as does the marked stem preceding a scope summary if the window still starts there.
    Each message is a copy marked ``from_history``, so a request never changes a stored run and is never stored again.
    Prompt messages never replay. Tool calls beyond ``max_tool_calls_from_history`` are left out. Tool images replay
    within their budgets, and audio metadata stays so the provider can render a stable omission note.
    """
    return _project_history(
        [run for run in runs if replays_in_scope(run, scope)],
        num_history_runs=num_history_runs,
        num_history_messages=num_history_messages,
        max_tool_calls_from_history=max_tool_calls_from_history,
        pruned_tool_outputs=pruned_tool_outputs,
    )


def _project_history(
    replayed: Sequence[AnyRunRecord],
    *,
    num_history_runs: int | None,
    num_history_messages: int | None,
    max_tool_calls_from_history: int | None,
    pruned_tool_outputs: Mapping[str, int] | None,
) -> list[Message]:
    if num_history_runs is not None:
        if num_history_runs <= 0:
            return []
        replayed = replayed[-num_history_runs:]
    selected = replayable_messages(replayed)
    if num_history_messages is not None:
        conversation = [index for index, message in enumerate(selected) if not message.is_turn_context]
        newest = deque(conversation[-num_history_messages:] if num_history_messages > 0 else ())
        while newest:
            message = selected[newest[0]]
            # A resumed result can follow tool media. The notice text alone could be a user quoting it.
            before_result = len(newest) > 1 and selected[newest[1]].role == "tool"
            if message.role != "tool" and not (before_result and is_media_follow_up(message)):
                break
            newest.popleft()
        keep_stem = num_history_messages > 0 and len(newest) == len(conversation)
        stem = list(takewhile(summary_follows, selected)) if keep_stem else []
        window = selected[max(len(stem), newest[0]) :] if newest else []
        selected = stem
        selected.extend(
            message
            for message in window
            if not message.is_turn_context or is_continuation_notice(message) or is_point_in_time_notice(message)
        )
    history = [_history_copy(message) for message in selected]
    if pruned_tool_outputs:
        history = apply_pruned_tool_outputs(history, pruned_tool_outputs)
    if max_tool_calls_from_history is not None:
        history = filter_tool_calls(history, max_tool_calls_from_history)
    return project_history_media_for_replay(history)


def replayed_history(
    session: ConversationSession | None,
    scope: HistoryScope | None,
    settings: ResolvedHistorySettings,
    plan: ResolvedReplayPlan | None,
) -> tuple[list[Message], ScopeSummary | None]:
    """Return the stored history a request of ``scope`` replays under ``plan``, and the scope summary it follows.

    A request without a scope or session, or whose plan replays nothing, sends its own messages only.
    """
    if plan is not None and not plan.add_history_to_context:
        plan = None
    history: list[Message] = []
    summary = None
    fields = {
        "num_history_runs": plan.num_history_runs if plan is not None else 0,
        "num_history_messages": plan.num_history_messages if plan is not None else 0,
        "max_tool_calls_from_history": settings.max_tool_calls_from_history if plan is not None else 0,
    }
    if session is not None and scope is not None:
        visible = [run for run in session.runs if replays_in_scope(run, scope)]
        fields["available_messages"] = sum(len(run.messages) for run in visible)
        if plan is not None:
            history = _project_history(
                visible,
                num_history_runs=plan.num_history_runs,
                num_history_messages=plan.num_history_messages,
                max_tool_calls_from_history=settings.max_tool_calls_from_history,
                pruned_tool_outputs=history_scope_state_from_metadata(session.metadata).pruned_tool_output_map(),
            )
            summary = session.summary
    logger.info(
        "Persisted history replay materialized",
        selected_messages=len(history),
        **{key: value for key, value in fields.items() if value is not None},
    )
    return history, summary


def replayable_messages(runs: Iterable[AnyRunRecord]) -> list[Message]:
    """Return the stored messages of ``runs``, oldest first; a visible stored run holds no prompt message to leave out.

    The messages are the stored ones, never copies. A request's history and a compaction's input both select their
    messages here, so each counts the same messages against its limits.
    """
    return [message for run in runs for message in run.messages]


def _history_copy(message: Message) -> Message:
    """Return a copy of a stored message marked as replayed history.

    Stored runs are shared by every reader of a session, so the copy shares nothing a request edits in place:
    block-list content is copied deeply because provider formatting may edit those blocks, and every other field is
    only ever replaced.
    """
    if isinstance(message.content, list):
        copied = deepcopy(message)
        copied.from_history = True
        return copied
    return replace(message, from_history=True)


def filter_tool_calls(messages: Sequence[Message], max_tool_calls: int) -> list[Message]:
    """Return ``messages`` keeping only the newest ``max_tool_calls`` tool results and the calls they answer.

    Only results that carry a call id count toward the window. An assistant message keeps only its calls in the window,
    as a copy, and is dropped when it has neither a call nor content left. A media follow-up is dropped when none of
    the immediately preceding batch's results survive. At most ``max_tool_calls`` results need no filtering.
    """
    results = [message for message in messages if message.role == "tool"]
    if len(results) <= max_tool_calls:
        return list(messages)
    kept_ids = set(islice((result.tool_call_id for result in reversed(results) if result.tool_call_id), max_tool_calls))
    filtered: list[Message] = []
    kept_result: bool | None = None
    for message in messages:
        if message.role == "tool":
            kept_result = bool(kept_result or message.tool_call_id in kept_ids)
            if message.tool_call_id in kept_ids:
                filtered.append(message)
        elif message.role == "assistant" and message.tool_calls:
            kept = with_tool_calls(message, [call for call in message.tool_calls if call.get("id") in kept_ids])
            if kept is not None:
                filtered.append(kept)
        elif kept_result is not False or not is_media_follow_up(message):
            filtered.append(message)
        if message.role != "tool":
            kept_result = None
    return filtered


# Compare exact type identities without invoking an unfamiliar type's metaclass.
_REPLAY_SCALARS = {id(cls) for cls in (NoneType, bool, int, float, str, bytes)}
# These are plain slotted dataclasses with no custom copy protocol.
_REPLAY_FIELDS = {
    id(cls): tuple(field.name for field in fields(cls))
    for cls in (
        Message,
        MessageMetrics,
        TokenCounts,
        MessageMeta,
        ModelProvenance,
        InvalidStamp,
        Image,
        Audio,
        File,
        Video,
    )
}


class _UnfamiliarReplayValueError(Exception):
    """A value outside the plain replay graph needs the full copy protocol."""


def _copy_replay_value(value: Any, memo: dict[int, Any]) -> Any:  # noqa: ANN401
    """Copy plain replay data, registering shells before following references."""
    cls = type(value)
    if value is UNSET or id(cls) in _REPLAY_SCALARS:
        return value
    key = id(value)
    if (existing := memo.get(key)) is not None:
        return existing
    if cls is list:
        result: list[Any] = []
        memo[key] = result
        for item in value:
            result.append(_copy_replay_value(item, memo))  # noqa: PERF401 - avoid a generator frame during recursion
        return result
    if cls is dict:
        return _copy_replay_dict(value, memo)
    if cls is tuple:
        # A back-reference through a mutable object may already have completed this tuple.
        items = tuple(_copy_replay_value(item, memo) for item in value)
        unchanged = all(item is original for item, original in zip(items, value, strict=True))
        return value if unchanged else memo.setdefault(key, items)
    if (names := _REPLAY_FIELDS.get(id(cls))) is None:
        raise _UnfamiliarReplayValueError
    record = memo[key] = object.__new__(cls)
    _copy_replay_fields(value, record, names, memo)
    return record


def _copy_replay_dict(value: dict[Any, Any], memo: dict[int, Any]) -> dict[Any, Any]:
    """Copy the entries in order, only when the keys are plain scalars."""
    result: dict[Any, Any] = {}
    memo[id(value)] = result
    for key, item in value.items():
        if id(type(key)) not in _REPLAY_SCALARS:
            raise _UnfamiliarReplayValueError
        result[key] = _copy_replay_value(item, memo)
    return result


def _copy_replay_fields(value: object, record: object, names: tuple[str, ...], memo: dict[int, Any]) -> None:
    """Fill the slots of a registered record, including frozen records with mutable contents."""
    for name in names:
        item = getattr(value, name)
        if id(type(item)) not in _REPLAY_SCALARS:
            item = _copy_replay_value(item, memo)
        object.__setattr__(record, name, item)


def _copy_request_history(history: Sequence[Message]) -> Sequence[Message]:
    """Detach one attempt's replay graph; unfamiliar objects get the ordinary copy protocol for the entire graph."""
    try:
        return _copy_replay_value(history, {})
    except (_UnfamiliarReplayValueError, AttributeError, RecursionError):
        # Drop the partial copy before invoking any custom copy hooks.
        pass
    return deepcopy(history)


def build_request(
    *,
    summary: ScopeSummary | None,
    history: Sequence[Message],
    turn: TurnMessages,
    media: MediaInputs,
) -> list[Message]:
    """Return one attempt's request after its system messages: the scope summary, the replayed history, then the turn.

    ``media`` goes on the turn's prompt. The request holds copies of ``history`` and ``turn``, so provider formatting
    never edits the prepared input a retried attempt reuses. Pass ``summary=None`` when the run replays no stored
    history; a run that replays the summary but no runs passes it with empty ``history``.
    """
    return request_layout(
        summary=summary,
        history=_copy_request_history(history),
        turn=with_media(deepcopy(turn), media),
    )


def with_media(turn: TurnMessages, media: MediaInputs) -> TurnMessages:
    """Return ``turn`` with ``media`` on a copy of its prompt, as every request of the turn sends it."""
    prompt = replace(
        turn.prompt,
        audio=media.audio or None,
        images=media.images or None,
        files=media.files or None,
        videos=media.videos or None,
    )
    return replace(turn, prompt=prompt)


def request_layout(
    *,
    summary: ScopeSummary | str | None,
    history: Sequence[Message],
    turn: TurnMessages | None = None,
) -> list[Message]:
    """Return the messages after a request's system messages, sharing them: the scope summary, history, then the turn.

    It is the layout a request is sized by, which leaves the messages unchanged; a request that is sent takes the
    copies ``build_request`` makes.
    """
    return _with_scope_summary([*history, *(turn.in_request_order() if turn is not None else ())], summary)


def build_resume_request(
    *,
    paused: Sequence[Message],
    summary: ScopeSummary | None,
    history: Sequence[Message],
) -> list[Message]:
    """Return the request that resumes a paused run: its stored system messages, the summary, history, then the rest.

    ``paused`` holds the paused run's stored messages, which never include history copies. Its stored system messages
    are reused, and the turn context the paused request sent (``is_turn_context=True``), such as memory results
    and continuation notices, stays where it was. So when the summary and history replay as they did for the paused request, this request repeats
    that one up to its last assistant turn: a signed reasoning block there stays valid against an unchanged prefix, and
    the provider's prompt cache still matches. A queued-message notice the paused run holds is left out: it told the
    reply that paused about a newer message, and the resume's own hooks decide again whether one waits.
    """
    # LEGACY_COMPAT: Paused runs stored without the context their paused request sent.
    # Legacy format: a paused run whose stored messages, an Agno-layout ``run_data`` row the storage v2 conversion
    # copied or its storage v2 message rows, hold no ``add_to_agent_memory: false`` message, because the run ended
    # without storing its memory results, transient enrichment, job notes, and approval receipt.
    # Last legacy release: v2026.10.611, whose runs stored no such message; replacement: v2026.10.612, whose paused
    # runs store them in place.
    # Handling: such a run resumes from the messages it stored, without that context, as it did before, since nothing
    # stored it to restore; the run it resumes into stores the current shape when it pauses again.
    # Coverage: tests/test_history_request_messages.py::test_a_run_paused_without_its_turn_context_resumes_without_it,
    #   tests/test_approval_resume.py::test_a_paused_approval_resumes_into_a_completed_run
    messages = [
        *(message for message in paused if message.role == "system"),
        *history,
        *(message for message in paused if message.role != "system" and not is_queued_notice_message(message)),
    ]
    return _with_scope_summary(messages, summary)


def _with_scope_summary(messages: list[Message], summary: ScopeSummary | str | None) -> list[Message]:
    """Insert the scope summary after the leading marked turn-start stem, or before history when none is marked.

    A mid-turn scope fold marks its kept prompt and standing context so replay puts the summary before any later
    runtime events. Older rows with only their prompt marked still replay the summary right after that prompt.
    """
    text = summary if isinstance(summary, str) else summary.text if summary is not None else ""
    text = text.strip()
    if not text or any(is_scope_summary(message) for message in messages):
        return messages
    index = next((i for i, message in enumerate(messages) if message.role != "system"), len(messages))
    while index < len(messages) and summary_follows(messages[index]):
        index += 1
    return [*messages[:index], compaction_summary_message(text, run_local=False), *messages[index:]]


__all__ = [
    "TurnMessages",
    "build_request",
    "build_resume_request",
    "filter_tool_calls",
    "replayable_messages",
    "replayed_history",
    "request_layout",
    "scope_history_messages",
    "with_media",
]
