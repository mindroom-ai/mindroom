"""Answer a live interactive prompt from a trusted plugin on behalf of a human."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from mindroom.logging_config import get_logger
from mindroom.matrix_identifiers import storable_matrix_id
from mindroom.orchestration.plugin_actions import assert_not_in_tool_call, get_plugin_runtime

if TYPE_CHECKING:
    import nio

    from mindroom.bot import AgentBot
    from mindroom.interactive_models import InteractiveSelection
    from mindroom.runtime_protocols import OrchestratorRuntime

__all__ = [
    "InteractiveAnswerRefusedError",
    "InteractiveAnswerResult",
    "InteractiveAnswerStatus",
    "answer_interactive_question",
]

logger = get_logger(__name__)


type InteractiveAnswerStatus = Literal["answered", "already_answered", "not_found"]


class InteractiveAnswerRefusedError(PermissionError):
    """The answer was refused, and the question is unchanged."""


@dataclass(frozen=True, slots=True)
class InteractiveAnswerResult:
    """The outcome of an answer attempt; only the winner receives the selected option."""

    status: InteractiveAnswerStatus
    selected_key: str | None = None
    selected_label: str | None = None
    selected_value: str | None = None


async def answer_interactive_question(
    question_event_id: str,
    option: int | str,
    *,
    acting_user_id: str,
) -> InteractiveAnswerResult:
    """Claim the current question and queue its normal answer turn as an authorized user."""
    from mindroom.requester_identity import canonical_human_requester_id  # noqa: PLC0415
    from mindroom.response_admission import ResponseAdmissionRefusedError  # noqa: PLC0415

    assert_not_in_tool_call("answer_interactive_question")
    _validate_answer(question_event_id, option, acting_user_id)
    runtime = _require_runtime()
    requester = canonical_human_requester_id(acting_user_id, runtime.config, runtime.runtime_paths)
    if requester is None:
        msg = "Only a human requester can answer an interactive question"
        raise InteractiveAnswerRefusedError(msg)
    owner = await runtime.event_journal_store().interactive_question_owner(question_event_id)
    if runtime is not get_plugin_runtime() or not runtime.running:
        msg = "Primary runtime stopped while locating the interactive question"
        raise RuntimeError(msg)
    if owner is None:
        return InteractiveAnswerResult("not_found")
    principal, room_id = owner
    bot = _require_owning_bot(runtime, principal)
    _require_live_client(runtime, bot)
    try:
        async with bot.new_work_admission_fence():
            client = _require_live_client(runtime, bot)
            if room_id not in client.rooms:
                return InteractiveAnswerResult("not_found")
            authorized = await _authorize(
                runtime,
                bot,
                client,
                room_id,
                acting_user_id,
                requester,
            )
            if _require_live_client(runtime, bot) is not client:
                msg = "The interactive question's owning agent changed sessions"
                raise RuntimeError(msg)
            if authorized is None or room_id not in client.rooms:
                return InteractiveAnswerResult("not_found")
            physical_sender, contact_owner, encrypted = authorized
            claimed = await bot.journal_principal().claim_plugin_answer(
                room_id=room_id,
                question_event_id=question_event_id,
                option=option.strip() if isinstance(option, str) else option,
                physical_sender=physical_sender,
                run_requester_id=contact_owner or requester,
                contact_owner_id=contact_owner if contact_owner != requester else None,
            )
            if isinstance(claimed, str):
                return InteractiveAnswerResult(claimed)
            bot.wake_journal_dispatch()
    except ResponseAdmissionRefusedError as error:
        msg = "The interactive question's owning agent is not admitting new work"
        raise RuntimeError(msg) from error
    if contact_owner is None:
        await _send_receipt(client, room_id, physical_sender, claimed, encrypted=encrypted)
    return InteractiveAnswerResult("answered", claimed.selection_key, claimed.selected_label, claimed.selected_value)


def _validate_answer(question_event_id: str, option: int | str, acting_user_id: str) -> None:
    if not isinstance(question_event_id, str) or not isinstance(acting_user_id, str):
        msg = "question_event_id and acting_user_id must be strings"
        raise TypeError(msg)
    if not question_event_id.strip() or storable_matrix_id(question_event_id) is None or not acting_user_id.strip():
        msg = "A storable question_event_id and non-blank acting_user_id are required"
        raise ValueError(msg)
    if type(option) is not int and not isinstance(option, str):
        msg = "option must be an integer index or a string"
        raise TypeError(msg)
    if (isinstance(option, int) and option < 1) or (isinstance(option, str) and not option.strip()):
        msg = "option must be a positive index or a non-blank string"
        raise ValueError(msg)


def _require_runtime() -> OrchestratorRuntime:
    runtime = get_plugin_runtime()
    if runtime is None or not runtime.running:
        msg = "No live primary runtime for interactive answers"
        raise RuntimeError(msg)
    return runtime


def _require_owning_bot(runtime: OrchestratorRuntime, principal: str) -> AgentBot:
    from mindroom.event_journal.identity import agent_of_principal, matrix_user_of_principal  # noqa: PLC0415

    bot = runtime.agent_bots.get(agent_of_principal(principal))
    if bot is None or bot.matrix_id.full_id != matrix_user_of_principal(principal):
        msg = "The interactive question's owning agent is unavailable"
        raise RuntimeError(msg)
    return bot


def _require_live_client(runtime: OrchestratorRuntime, bot: AgentBot) -> nio.AsyncClient:
    client = bot.client
    if (
        runtime is not get_plugin_runtime()
        or not runtime.running
        or runtime.agent_bots.get(bot.agent_name) is not bot
        or not bot.running
        or not bot.accepting_work
        or client is None
    ):
        msg = "The interactive question's owning agent is not running"
        raise RuntimeError(msg)
    return client


async def _authorize(
    runtime: OrchestratorRuntime,
    bot: AgentBot,
    client: nio.AsyncClient,
    room_id: str,
    acting_user_id: str,
    requester: str,
) -> tuple[str, str | None, bool] | None:
    """Authorize an answer without revealing a room one of its parties has left."""
    import aiohttp  # noqa: PLC0415
    import nio  # noqa: PLC0415

    from mindroom.authorization import is_sender_allowed_for_responder  # noqa: PLC0415
    from mindroom.contacts.turns import contact_admission  # noqa: PLC0415
    from mindroom.matrix.joined_members import read_joined_members  # noqa: PLC0415
    from mindroom.matrix.room_power import may_send_event  # noqa: PLC0415
    from mindroom.matrix.room_reconciliation import read_room_send_state  # noqa: PLC0415
    from mindroom.requester_identity import canonical_human_requester_id, equivalent_requester_ids  # noqa: PLC0415

    try:
        response = await read_joined_members(client, room_id)
    except (aiohttp.ClientError, nio.LocalProtocolError, OSError, ValueError) as error:
        msg = "Unable to verify interactive question room membership"
        raise RuntimeError(msg) from error
    if (
        isinstance(response, nio.JoinedMembersError)
        and response.room_id == room_id
        and (
            (response.status_code == "M_FORBIDDEN" and response.http_status in (403, None))
            or (response.status_code == "M_NOT_FOUND" and response.http_status in (404, None))
        )
    ):
        # /joined_members refuses a bot that is no longer in its room. Other errors cannot establish absence.
        return None
    if not isinstance(response, nio.JoinedMembersResponse) or response.room_id != room_id:
        msg = "Unable to verify interactive question room membership"
        raise RuntimeError(msg)
    joined = {member.user_id for member in response.members}
    config, paths = runtime.config, runtime.runtime_paths
    eligible = equivalent_requester_ids(requester, config, paths) & joined
    if bot.matrix_id.full_id not in joined or not eligible:
        return None
    try:
        state = await read_room_send_state(client, room_id)
    except (aiohttp.ClientError, nio.LocalProtocolError, OSError, ValueError) as error:
        msg = "Unable to verify interactive question room send power"
        raise RuntimeError(msg) from error
    if canonical_human_requester_id(acting_user_id, config, paths) != requester:
        msg = "The interactive answer requester changed while checking access"
        raise InteractiveAnswerRefusedError(msg)
    levels = state.events.get(("m.room.power_levels", ""), {})
    encrypted = ("m.room.encryption", "") in state.events
    # Homeservers see encrypted replies as m.room.encrypted, but reactions remain m.reaction.
    physical_sender = next(
        (
            user
            for user in sorted(eligible)
            if canonical_human_requester_id(user, config, paths) == requester
            and (
                may_send_event(levels, user, "m.room.message", creators=state.creators, encrypted=encrypted)
                or may_send_event(levels, user, "m.reaction", creators=state.creators, encrypted=False)
            )
        ),
        None,
    )
    if physical_sender is None:
        msg = "The requester cannot answer interactive prompts in this room"
        raise InteractiveAnswerRefusedError(msg)
    contact = contact_admission(
        config,
        paths,
        room_id=room_id,
        agent_name=bot.agent_name,
        sender_ids=(physical_sender, requester),
    )
    if contact is not None and contact.requester_id is None:
        msg = "The requester cannot start a turn in this contact room"
        raise InteractiveAnswerRefusedError(msg)
    contact_owner = contact.requester_id if contact is not None else None
    if not is_sender_allowed_for_responder(
        contact_owner or requester,
        bot.agent_name,
        room_id,
        config,
        paths,
        runtime.agent_reply_memberships,
        require_resolved_membership=True,
    ):
        msg = "The requester cannot use the answering agent in this room"
        raise InteractiveAnswerRefusedError(msg)
    return physical_sender, contact_owner, encrypted


async def _send_receipt(
    client: nio.AsyncClient,
    room_id: str,
    physical_sender: str,
    selection: InteractiveSelection,
    *,
    encrypted: bool,
) -> None:
    import nio  # noqa: PLC0415

    from mindroom.matrix.client_delivery import send_room_event_result  # noqa: PLC0415
    from mindroom.matrix.message_builder import build_thread_relation  # noqa: PLC0415
    from mindroom.matrix.provenance import UNRESTRICTED_OUTPUT  # noqa: PLC0415

    question = selection.question_event_id
    room = client.rooms.get(room_id)
    if room is None or (encrypted and not room.encrypted):
        # nio chooses the wire encryption from its room cache, which can lag the live state we just read.
        logger.warning("interactive_answer_receipt_room_state_unavailable", question_event_id=question)
        return
    relation = (
        {"m.in_reply_to": {"event_id": question}}
        if selection.thread_id is None
        else build_thread_relation(selection.thread_id, question)
    )
    try:
        response = await send_room_event_result(
            client,
            room_id,
            "m.room.message",
            {
                "msgtype": "m.notice",
                "body": f"{physical_sender} selected {selection.selected_label}.",
                "m.mentions": {},
                "m.relates_to": relation,
            },
            provenance=UNRESTRICTED_OUTPUT,
        )
        if not isinstance(response, nio.RoomSendResponse):
            logger.warning("interactive_answer_receipt_not_delivered", question_event_id=question)
    except Exception:
        logger.exception("interactive_answer_receipt_failed", question_event_id=question)
