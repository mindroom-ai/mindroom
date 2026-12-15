"""Answer an interactive question from a plugin, exactly as the person typing the option number in its thread would."""

from __future__ import annotations

import html
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal
from uuid import NAMESPACE_URL, uuid5

from mindroom.constants import ORIGINAL_SENDER_KEY, SOURCE_KIND_KEY
from mindroom.dispatch_source import TRUSTED_INTERNAL_RELAY_SOURCE_KIND
from mindroom.event_journal.identity import agent_of_principal, matrix_user_of_principal
from mindroom.requester_identity import (
    equivalent_requester_ids,
    is_human_requester_id,
    resolve_human_requester_alias,
)
from mindroom.tool_system.context_scope import current_tool_call, get_tool_runtime_context

if TYPE_CHECKING:
    import nio

    from mindroom.event_journal.interactive_questions import AnswerableQuestion
    from mindroom.runtime_protocols import OrchestratorRuntime

__all__ = [
    "InteractiveAnswerRefusedError",
    "InteractiveAnswerResult",
    "InteractiveAnswerStatus",
    "answer_interactive_question",
    "bind_interactive_answers",
]

type InteractiveAnswerStatus = Literal["answered", "already_answered", "not_found"]

_RUNTIME: OrchestratorRuntime | None = None


class InteractiveAnswerRefusedError(PermissionError):
    """The answer was refused, and the question is unchanged."""


@dataclass(frozen=True, slots=True)
class InteractiveAnswerResult:
    """What ``answer_interactive_question`` did with an answer it did not refuse."""

    status: InteractiveAnswerStatus


def bind_interactive_answers(runtime: OrchestratorRuntime | None) -> None:
    """Bind the runtime whose questions ``answer_interactive_question`` answers, or unbind it with ``None``."""
    global _RUNTIME
    _RUNTIME = runtime


async def answer_interactive_question(
    question_event_id: str,
    *,
    acting_user_id: str,
    option: int,
) -> InteractiveAnswerResult:
    """Answer one interactive question with option number ``option`` as ``acting_user_id``.

    The answer is posted in the question's thread on the person's behalf, and the agent that asked then answers it
    exactly as if the person had typed the number there.
    The person must be joined to the question's room and allowed to use its agent there, and the question must be
    the only agent's open question in its thread and that agent's oldest there, because a typed number answers each
    agent's oldest one.
    Raises ``InteractiveAnswerRefusedError`` when the answer is refused and ``RuntimeError`` when MindRoom cannot
    answer questions now or the call comes from inside a tool call.
    """
    if get_tool_runtime_context() is not None or current_tool_call() is not None:
        msg = "answer_interactive_question() cannot be called from a tool call"
        raise RuntimeError(msg)
    if type(option) is not int:
        msg = "option must be an int"
        raise TypeError(msg)
    # Imported here so plugin_api stays free of the Matrix client at import.
    from mindroom.matrix.client_delivery import DeliveredMatrixEvent, send_message_outcome  # noqa: PLC0415
    from mindroom.matrix.provenance import UNRESTRICTED_OUTPUT  # noqa: PLC0415

    runtime = _RUNTIME
    if runtime is None:
        msg = "Interactive questions cannot be answered until MindRoom has started"
        raise RuntimeError(msg)
    question = await runtime.event_journal_store().answerable_interactive_question(question_event_id)
    if question is None:
        return InteractiveAnswerResult("not_found")
    requester_id = resolve_human_requester_alias(acting_user_id, runtime.config, runtime.runtime_paths)
    room, client = await _require_access(runtime, question, requester_id)
    if question.answered:
        return InteractiveAnswerResult("already_answered")
    if str(option) not in question.numbered_labels:
        msg = f"This question has no option {option}"
        raise InteractiveAnswerRefusedError(msg)
    if not question.oldest_open:
        msg = (
            "An earlier question from the same agent in this thread is still open, and a typed number answers that one"
        )
        raise InteractiveAnswerRefusedError(msg)
    if question.other_agent_open:
        msg = "Another agent's question in this thread is also open, and a typed number would answer it too"
        raise InteractiveAnswerRefusedError(msg)
    outcome = await send_message_outcome(
        client,
        question.room_id,
        _answer_relay_content(
            question_event_id,
            question,
            option=option,
            requester_id=requester_id,
            display_name=room.user_name(acting_user_id) or acting_user_id,
        ),
        provenance=UNRESTRICTED_OUTPUT,
        # A retry after a lost acknowledgement gets the event the homeserver already accepted.
        transaction_id=str(
            uuid5(NAMESPACE_URL, f"mindroom-interactive-answer:{question_event_id}:{requester_id}:{option}"),
        ),
    )
    if not isinstance(outcome, DeliveredMatrixEvent):
        msg = "The answer could not be sent"
        raise RuntimeError(msg)  # noqa: TRY004 - a delivery failure, not a caller type error
    return InteractiveAnswerResult("answered")


async def _require_access(
    runtime: OrchestratorRuntime,
    question: AnswerableQuestion,
    requester_id: str,
) -> tuple[nio.MatrixRoom, nio.AsyncClient]:
    """Return the room and the client that posts the answer, once the requester may answer there."""
    import nio  # noqa: PLC0415 - keeps the Matrix client off plugin_api import

    from mindroom.authorization import is_sender_allowed_for_responder  # noqa: PLC0415
    from mindroom.matrix.joined_members import read_joined_members  # noqa: PLC0415

    config, runtime_paths = runtime.config, runtime.runtime_paths
    if not is_human_requester_id(requester_id, config, runtime_paths):
        msg = "Only a person can answer an interactive question"
        raise InteractiveAnswerRefusedError(msg)
    # The owner account where it is joined, so the answer reads as posted on the person's behalf.
    poster = runtime.room_poster(question.room_id)
    client = poster.client if poster is not None else None
    room = client.rooms.get(question.room_id) if client is not None else None
    if client is None or room is None:
        msg = "No MindRoom account is running in the question's room"
        raise RuntimeError(msg)
    membership_unavailable = "Could not verify room membership for this question"
    try:
        members = await read_joined_members(client, question.room_id)
    except Exception as exc:
        raise RuntimeError(membership_unavailable) from exc
    if not isinstance(members, nio.JoinedMembersResponse):
        raise RuntimeError(membership_unavailable)  # noqa: TRY004 - homeserver lookup failed, not a caller type error
    requester_ids = equivalent_requester_ids(requester_id, config, runtime_paths)
    if requester_ids.isdisjoint(member.user_id for member in members.members) or not is_sender_allowed_for_responder(
        requester_id,
        agent_of_principal(question.principal_id),
        question.room_id,
        config,
        runtime_paths,
        runtime.agent_reply_memberships,
        require_resolved_membership=True,
    ):
        msg = "This person cannot answer the question in its room"
        raise InteractiveAnswerRefusedError(msg)
    return room, client


def _answer_relay_content(
    question_event_id: str,
    question: AnswerableQuestion,
    *,
    option: int,
    requester_id: str,
    display_name: str,
) -> dict[str, object]:
    """Return the message that answers ``question`` for ``requester_id``: a bare digit, as the person would type."""
    from mindroom.matrix.message_builder import build_message_content  # noqa: PLC0415 - keeps markdown off import

    label = question.numbered_labels[str(option)]
    return build_message_content(
        str(option),
        formatted_body=html.escape(f"{display_name} chose {option}: {label}"),
        mentioned_user_ids=[matrix_user_of_principal(question.principal_id)],
        thread_event_id=question.thread_id,
        # A falling-back reply, so the answer's turn does not also own the question it answers.
        latest_thread_event_id=question_event_id,
        extra_content={
            SOURCE_KIND_KEY: TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
            ORIGINAL_SENDER_KEY: requester_id,
        },
    )
