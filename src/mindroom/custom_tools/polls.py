"""Room-context tool for native Matrix polls."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import asdict
from functools import partial
from threading import Lock
from typing import TYPE_CHECKING, ClassVar, Literal

from mindroom.custom_tools.attachment_helpers import (
    explicit_thread_root,
    resolve_context_thread_id,
    resolve_requested_room_id,
    room_access_allowed,
)
from mindroom.custom_tools.matrix_helpers import check_rate_limit
from mindroom.custom_tools.poll_snapshot import load_poll
from mindroom.custom_tools.poll_write import PollToolError, check_requester, read_poll_power, send_poll_event
from mindroom.custom_tools.room_read_history import read_room_history_window
from mindroom.custom_tools.tool_payloads import custom_tool_payload, tool_context_or_error
from mindroom.delegation.lifecycle import running_child_run
from mindroom.matrix.event_types import STABLE_POLL_END_TYPE, STABLE_POLL_START_TYPE, UNSTABLE_POLL_END_TYPE
from mindroom.matrix.message_builder import build_thread_relation
from mindroom.matrix.polls import (
    PollAnswer,
    PollKind,
    PollStart,
    build_poll_edit_content,
    build_poll_end_content,
    build_poll_start_content,
    format_poll_end_summary,
    new_answer_id,
    validate_poll_draft,
)
from mindroom.matrix_identifiers import storable_matrix_id
from mindroom.tool_system.authoring import Toolkit, tool

if TYPE_CHECKING:
    from mindroom.custom_tools.poll_snapshot import LoadedPoll
    from mindroom.tool_system.runtime_context import ToolRuntimeContext

__all__ = ["PollsTools"]

_payload = partial(custom_tool_payload, "polls")


def _poll_draft(
    question: object,
    answers: object,
    kind: str | None,
    max_selections: int | None,
    *,
    original: PollStart | None = None,
) -> PollStart:
    if question is not None and not isinstance(question, str):
        msg = "question must be a string."
        raise ValueError(msg)
    if answers is not None and not isinstance(answers, list):
        msg = "answers must be a list."
        raise ValueError(msg)
    for answer in answers or ():
        if isinstance(answer, str):
            continue
        if not isinstance(answer, dict) or not isinstance(answer.get("text"), str):
            msg = "Each answer must be a string or an object with string text."
            raise ValueError(msg)  # noqa: TRY004 - the tool reports invalid arguments as ValueError.
        if (answer_id := answer.get("id")) is not None and not isinstance(answer_id, str):
            msg = "Answer IDs must be strings."
            raise ValueError(msg)
    base = original or PollStart("", ())
    old_ids = {answer.text.casefold(): answer.id for answer in base.answers}
    explicit_ids = {answer.get("id") for answer in answers or () if isinstance(answer, dict)} if original else set()
    options: list[PollAnswer] = []
    for answer in answers or ():
        text = (answer if isinstance(answer, str) else answer.get("text", "")).strip()
        answer_id = answer.get("id") if original and isinstance(answer, dict) else None
        if answer_id is None:
            previous = old_ids.get(text.casefold())
            answer_id = previous if previous is not None and previous not in explicit_ids else new_answer_id()
        options.append(PollAnswer(answer_id, text))
    poll_kind = PollKind(kind) if kind is not None else base.kind
    limit = max_selections if max_selections is not None else base.max_selections
    draft = PollStart(question or "", tuple(options), poll_kind, limit, base.event_type)
    validate_poll_draft(draft)
    return draft


def _get_fields(poll: LoadedPoll) -> dict[str, object]:
    state = poll.state
    result: dict[str, object] = {
        "event_id": poll.root.event_id,
        "question": state.start.question,
        "answers": [asdict(answer) for answer in state.start.answers],
        "kind": state.start.kind,
        "max_selections": state.start.max_selections,
        "ended": state.ended,
        "end_event_id": state.end_event_id,
        "complete": state.complete,
        "unreadable_count": state.unreadable_count,
    }
    # A complete undisclosed poll can report response presence, not numeric turnout.
    if state.complete:
        result["has_responses"] = state.has_responses
    if state.show_results and state.complete:
        result.update(counts=dict(state.counts), winner_ids=state.winner_ids, total_voters=state.total_voters)
    else:
        result["results_hidden"] = True
    return result


async def _create_poll(
    context: ToolRuntimeContext,
    room_id: str,
    thread_id: str | None,
    draft: PollStart,
) -> dict[str, object]:
    explicit = thread_id not in (None, "room")
    thread_id = resolve_context_thread_id(context, room_id=room_id, thread_id=thread_id, room_timeline_sentinel="room")
    window = None
    if thread_id is not None:
        window = await read_room_history_window(context, room_id, for_requester=context.requester_id is not None)
        if explicit:
            thread_id = await explicit_thread_root(
                context,
                room_id=room_id,
                thread_id=thread_id,
                read_event_info=window.readable_event_info,
            )
    if (
        room_id == context.room_id
        and thread_id == context.resolved_thread_id
        and (running_child_run() is not None or context.is_delegated_child)
    ):
        msg = "Subagents cannot create polls in the inherited conversation. Ask the parent to post the poll."
        raise ValueError(msg)
    relation = None
    if thread_id is not None and window is not None:
        if explicit:
            # Normalization can fall back to the input when an ancestor cannot be read. Do not send to a reply.
            root = await window.readable_event_info(thread_id)
            root_allowed = root is not None and root.can_be_thread_root
        else:
            root_allowed = await window.allows_event(thread_id)  # The inherited root is already canonical.
        if not root_allowed:
            msg = "Thread root is unavailable in the requester's readable room history."
            raise PollToolError(msg)
        latest = await context.conversation_reader.latest_thread_event_id(room_id=room_id, thread_id=thread_id)
        if latest is None or (
            latest != thread_id and not window.is_unrestricted and await window.readable_event_info(latest) is None
        ):
            latest = thread_id
        relation = build_thread_relation(thread_id, latest_thread_event_id=latest)
    content = build_poll_start_content(draft, thread_relation=relation)
    power = await read_poll_power(context.client, room_id)
    event_id = await send_poll_event(context, room_id, draft.event_type, content, power=power)
    return {"event_id": event_id, "thread_id": thread_id, "answers": [asdict(answer) for answer in draft.answers]}


def _require_edit_allowed(context: ToolRuntimeContext, poll: LoadedPoll) -> None:
    state = poll.state
    if (
        poll.root.sender != context.client.user_id
        or state.ended
        or state.has_responses
        or state.unreadable_count
        or state.unreadable_edit
        or not state.complete
    ):
        msg = "Only the poll sender can edit a fully readable, open poll with no responses."
        raise ValueError(msg)


def _require_close_allowed(context: ToolRuntimeContext, poll: LoadedPoll) -> None:
    state, power = poll.state, poll.power
    if not poll.closure_complete or power is None:
        msg = "Cannot close without complete poll history and readable room power levels."
        raise ValueError(msg)
    if state.ended:
        msg = "Poll is already closed."
        raise ValueError(msg)
    client_id = context.client.user_id
    if client_id != poll.root.sender and not power.allows_redaction(client_id):
        msg = "The sending account is not authorized to close this poll."
        raise ValueError(msg)


async def _dispatch(
    context: ToolRuntimeContext,
    room_id: str,
    action: str,
    thread_id: str | None,
    event_id: str | None,
    question: str | None,
    answers: list[str | dict[str, str]] | None,
    kind: str | None,
    max_selections: int | None,
) -> dict[str, object]:
    if action in {"create", "edit", "close"}:
        check_requester(context.requester_id)
    if action == "create":
        if event_id is not None:
            msg = "event_id is not accepted for create."
            raise ValueError(msg)
        return await _create_poll(context, room_id, thread_id, _poll_draft(question, answers, kind, max_selections))
    if action not in {"get", "edit", "close"}:
        msg = "Unsupported poll action."
        raise ValueError(msg)
    if thread_id is not None or (
        action != "edit" and any(value is not None for value in (question, answers, kind, max_selections))
    ):
        msg = "Unexpected fields for this poll action."
        raise ValueError(msg)
    if event_id is None or not event_id.startswith("$") or storable_matrix_id(event_id) is None or len(event_id) < 2:
        msg = "event_id must be a Matrix poll start event ID."
        raise PollToolError(msg)
    poll = await load_poll(context, room_id, event_id, action=action)
    if action == "get":
        return _get_fields(poll)
    if action == "edit":
        _require_edit_allowed(context, poll)
        draft = _poll_draft(question, answers, kind, max_selections, original=poll.state.start)
        event_type = draft.event_type
        content = build_poll_edit_content(event_id, draft)
    else:
        _require_close_allowed(context, poll)
        event_type = STABLE_POLL_END_TYPE if poll.root.event_type == STABLE_POLL_START_TYPE else UNSTABLE_POLL_END_TYPE
        content = build_poll_end_content(event_id, format_poll_end_summary(poll.state), event_type=event_type)
    sent = await send_poll_event(context, room_id, event_type, content, power=poll.power, root=poll.root)
    return {"event_id": sent, "poll_event_id": event_id}


class PollsTools(Toolkit):
    """Read and manage native Matrix polls in room context."""

    _rate_lock = Lock()
    _recent_actions: ClassVar[dict[tuple[str, str, str], deque[float]]] = defaultdict(deque)

    def __init__(self) -> None:
        super().__init__(name="polls")

    @tool(offer_background_after=False, offer_output_path=False)
    async def polls(
        self,
        action: Literal["create", "get", "edit", "close"],
        room_id: str | None = None,
        thread_id: str | None = None,
        event_id: str | None = None,
        question: str | None = None,
        answers: list[str | dict[str, str]] | None = None,
        kind: Literal["disclosed", "undisclosed"] | None = None,
        max_selections: int | None = None,
    ) -> str:
        """Create, read, replace, or close a native Matrix poll. Undisclosed counts stay hidden until close.

        Args:
            action: Poll operation.
            room_id: Target room; defaults to the current room.
            thread_id: For create only; defaults to the current thread. Use "room" for the timeline.
            event_id: Poll start event ID, required for get, edit, and close.
            question: Full question for create or edit.
            answers: 2-10 options for create or edit. Use strings, or {id, text} objects to retain IDs on edit.
            kind: Whether votes are visible before close. Defaults to disclosed on create; unchanged on edit if omitted.
            max_selections: Maximum choices per voter. Defaults to 1 on create; unchanged on edit if omitted.

        """
        context = tool_context_or_error(_payload, "Matrix polls")
        if isinstance(context, str):
            return context
        room, error = await resolve_requested_room_id(context, room_id)
        if room is None or error is not None:
            return _payload("error", message=error or "A Matrix room is required.")
        if not await room_access_allowed(context, room, contact_room_ok=False):
            return _payload("error", message="Not authorized to access the target room.")
        if action != "get":
            limit_error = check_rate_limit(
                lock=self._rate_lock,
                recent_actions=self._recent_actions,
                window_seconds=30,
                max_actions=6,
                tool_name="polls",
                context=context,
                room_id=room,
            )
            if limit_error is not None:
                return _payload("error", action=action, room_id=room, message=limit_error)
        try:
            data = await _dispatch(context, room, action, thread_id, event_id, question, answers, kind, max_selections)
        except (ValueError, PollToolError) as exc:
            return _payload("error", action=action, room_id=room, message=str(exc))
        return _payload("ok", action=action, room_id=room, **data)
