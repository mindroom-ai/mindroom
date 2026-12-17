"""Answer a live interactive prompt from a trusted plugin on behalf of a human."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from mindroom.logging_config import get_logger
from mindroom.matrix_identifiers import storable_matrix_id
from mindroom.requester_identity import canonical_human_requester_id, equivalent_requester_ids
from mindroom.tool_system.plugin_actions import assert_not_in_tool_call, get_plugin_runtime, plugin_runtime_is_current

if TYPE_CHECKING:
    from collections.abc import Callable

    import nio

    from mindroom.bot import AgentBot
    from mindroom.config.main import Config
    from mindroom.event_journal.interactive_questions import PluginAnswerClaimResult, QuestionOwner
    from mindroom.interactive_models import InteractiveSelection
    from mindroom.matrix.history_visibility import RoomHistory
    from mindroom.runtime_protocols import OrchestratorRuntime

__all__ = [
    "InteractiveAnswerRefusedError",
    "InteractiveAnswerResult",
    "InteractiveAnswerStatus",
    "answer_interactive_question",
]

logger = get_logger(__name__)
_HISTORY_ERROR = "Unable to verify interactive question room history visibility"
_ADMISSION_CLOSED = "MindRoom is temporarily closed to new interactive answers during runtime replacement"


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


@dataclass(frozen=True, slots=True)
class _AuthorizedAnswer:
    """The authorized sender and requester of one response, and how its receipt can be sent."""

    physical_sender: str
    run_requester: str
    contact_owner: str | None
    encrypted: bool
    allows_timestamp: Callable[[int], bool]


async def answer_interactive_question(
    question_event_id: str,
    option: int | str,
    *,
    acting_user_id: str,
) -> InteractiveAnswerResult:
    """Claim the current question and queue its normal answer turn as an authorized user."""
    assert_not_in_tool_call("answer_interactive_question")
    _validate_answer(question_event_id, option, acting_user_id)
    runtime = get_plugin_runtime()
    if runtime is None or not runtime.running:
        msg = "No live primary runtime for interactive answers"
        raise RuntimeError(msg)
    # Reload waits for its own hooks and plugin lifespans before reopening admission.
    if runtime.response_admission_gate.closed:
        raise RuntimeError(_ADMISSION_CLOSED)
    config = runtime.config
    requester = canonical_human_requester_id(acting_user_id, config, runtime.runtime_paths)
    if requester is None:
        msg = "Only a human requester can answer an interactive question"
        raise InteractiveAnswerRefusedError(msg)
    owner = await runtime.event_journal_store().interactive_question_owner(question_event_id)
    _require_current_runtime(runtime)
    if owner is None:
        return InteractiveAnswerResult("not_found")
    room_id = owner.room_id
    bot = _owning_bot(runtime, owner.principal_id)
    # Until membership is verified, an unavailable bot must look like a missing prompt.
    if bot is None or (client := _live_client(runtime, bot)) is None or room_id not in client.rooms:
        return InteractiveAnswerResult("not_found")
    authorized = await _authorize(runtime, bot, client, owner, question_event_id, acting_user_id, requester)
    _require_current_runtime(runtime)
    if authorized is None or room_id not in client.rooms:
        return InteractiveAnswerResult("not_found")
    _require_synced_client(runtime, bot, client)
    await _repair_answer_history(bot, room_id)
    claimed = await _claim_answer(
        runtime,
        bot,
        client,
        config,
        room_id,
        question_event_id,
        option,
        requester,
        authorized,
    )
    if isinstance(claimed, str):
        return InteractiveAnswerResult(claimed)
    if authorized.contact_owner is None:
        await _send_receipt(client, room_id, authorized.physical_sender, claimed, encrypted=authorized.encrypted)
    return InteractiveAnswerResult("answered", claimed.selection_key, claimed.selected_label, claimed.selected_value)


async def _claim_answer(
    runtime: OrchestratorRuntime,
    bot: AgentBot,
    client: nio.AsyncClient,
    config: Config,
    room_id: str,
    question_event_id: str,
    option: int | str,
    requester: str,
    authorized: _AuthorizedAnswer,
) -> PluginAnswerClaimResult:
    # Pagination does not hold admission open; a replacement can proceed while it runs.
    gate = runtime.response_admission_gate
    if not gate.admit():
        raise RuntimeError(_ADMISSION_CLOSED)
    try:
        _require_synced_client(runtime, bot, client)
        if runtime.config is not config:
            msg = "MindRoom configuration changed while authorizing the interactive answer"
            raise RuntimeError(msg)
        if room_id not in client.rooms:
            return "not_found"
        contact_owner = authorized.contact_owner
        try:
            claimed = await bot.journal_principal().claim_plugin_answer(
                room_id=room_id,
                question_event_id=question_event_id,
                option=option,
                physical_sender=authorized.physical_sender,
                run_requester_id=authorized.run_requester,
                contact_owner_id=contact_owner if contact_owner != requester else None,
                allows_timestamp=authorized.allows_timestamp,
            )
        except asyncio.CancelledError:
            # The journal write may have committed before reporting cancellation.
            bot.wake_journal_dispatch()
            raise
        if not isinstance(claimed, str):
            bot.wake_journal_dispatch()
        return claimed
    finally:
        gate.release()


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


def _require_current_runtime(runtime: OrchestratorRuntime) -> None:
    if not plugin_runtime_is_current(runtime):
        msg = "Primary runtime stopped while answering an interactive question"
        raise RuntimeError(msg)


def _owning_bot(runtime: OrchestratorRuntime, principal: str) -> AgentBot | None:
    from mindroom.event_journal.identity import agent_of_principal, matrix_user_of_principal  # noqa: PLC0415

    bot = runtime.agent_bots.get(agent_of_principal(principal))
    return bot if bot is not None and bot.matrix_id.full_id == matrix_user_of_principal(principal) else None


def _live_client(runtime: OrchestratorRuntime, bot: AgentBot) -> nio.AsyncClient | None:
    _require_current_runtime(runtime)
    if runtime.agent_bots.get(bot.agent_name) is not bot or not bot.running or not bot.accepting_work:
        return None
    return bot.client


def _require_synced_client(runtime: OrchestratorRuntime, bot: AgentBot, client: nio.AsyncClient) -> None:
    if _live_client(runtime, bot) is not client:
        msg = "The interactive question's owning agent changed sessions"
        raise RuntimeError(msg)
    if not bot.first_sync_complete:
        msg = "The interactive question's owning agent has not completed its first sync"
        raise RuntimeError(msg)


async def _repair_answer_history(bot: AgentBot, room_id: str) -> None:
    try:
        await bot.conversation_reader.hydrator.repair_room_history(room_id)
    except Exception:
        # Keep cancellation intact and do not expose Matrix transport details through the plugin API.
        logger.warning("interactive_answer_history_recovery_failed", room_id=room_id)
    else:
        return
    msg = "Unable to complete interactive question room history recovery"
    raise RuntimeError(msg)


def _room_access_lost(response: nio.JoinedMembersError | nio.RoomGetStateError, room_id: str) -> bool:
    return response.room_id == room_id and (
        (response.status_code == "M_FORBIDDEN" and response.http_status in (403, None))
        or (response.status_code == "M_NOT_FOUND" and response.http_status in (404, None))
    )


async def _joined_answerers(
    runtime: OrchestratorRuntime,
    client: nio.AsyncClient,
    room_id: str,
    bot_id: str,
    requester: str,
) -> set[str]:
    import aiohttp  # noqa: PLC0415
    import nio  # noqa: PLC0415

    from mindroom.matrix.joined_members import read_joined_members, require_joined_member_ids  # noqa: PLC0415

    membership_error = "Unable to verify interactive question room membership"
    try:
        response = await read_joined_members(client, room_id)
    except (aiohttp.ClientError, nio.LocalProtocolError, OSError, ValueError) as error:
        raise RuntimeError(membership_error) from error
    if isinstance(response, nio.JoinedMembersError) and _room_access_lost(response, room_id):
        # /joined_members refuses a bot that is no longer in its room. Other errors cannot establish absence.
        return set()
    joined = require_joined_member_ids(response, room_id, error_message=membership_error)
    if bot_id not in joined:
        return set()
    return equivalent_requester_ids(requester, runtime.config, runtime.runtime_paths) & joined


def _history_encrypted(response: nio.RoomGetStateResponse) -> bool:
    if getattr(response, "has_invalid_encryption_state", False) is True:
        raise RuntimeError(_HISTORY_ERROR)
    encrypted = False
    for event in response.events:
        if event["type"] != "m.room.encryption":
            continue
        state_key = event.get("state_key")
        if not isinstance(state_key, str) or not isinstance(event.get("content"), Mapping):
            raise RuntimeError(_HISTORY_ERROR)  # noqa: TRY004 - malformed Matrix state is an operational failure
        if state_key == "":
            encrypted = True
    return encrypted


def _allows_for_room(history: RoomHistory, *, encrypted: bool) -> Callable[[int], bool]:
    if not encrypted:
        return history.allows_timestamp
    # Being able to read ciphertext does not establish access to historical Megolm keys.
    floor = history.since("joined")
    return lambda timestamp_ms: floor is not None and timestamp_ms >= floor


async def _answer_timestamps(
    client: nio.AsyncClient,
    owner: QuestionOwner,
    question_event_id: str,
    *,
    unrestricted: bool,
) -> tuple[int, ...] | None:
    from mindroom.matrix.history_visibility import (  # noqa: PLC0415
        is_valid_history_timestamp,
        read_event_timestamp_result,
    )

    if owner.created_ts is not None and owner.revision_ts is not None:
        return owner.created_ts, owner.revision_ts
    if unrestricted:
        # No event lookup is needed for a pending create in a room with default plaintext shared history.
        return ()
    event_ts = await read_event_timestamp_result(client, owner.room_id, question_event_id)
    if is_valid_history_timestamp(event_ts):
        return (event_ts,)
    if event_ts is None:
        return None
    raise RuntimeError(_HISTORY_ERROR) from (event_ts if isinstance(event_ts, Exception) else None)


async def _authorize(
    runtime: OrchestratorRuntime,
    bot: AgentBot,
    client: nio.AsyncClient,
    owner: QuestionOwner,
    question_event_id: str,
    acting_user_id: str,
    requester: str,
) -> _AuthorizedAnswer | None:
    """Authorize an answer without revealing prompts outside the requester's room history."""
    import aiohttp  # noqa: PLC0415
    import nio  # noqa: PLC0415

    from mindroom.matrix.history_visibility import RoomHistoryState, read_authorization_room_state  # noqa: PLC0415

    room_id = owner.room_id
    bot_id = bot.matrix_id.full_id
    eligible = await _joined_answerers(runtime, client, room_id, bot_id, requester)
    if not eligible:
        return None

    transport_errors = (aiohttp.ClientError, nio.LocalProtocolError, OSError, ValueError)
    try:
        history_response = await read_authorization_room_state(client, room_id)
        history_state = (
            RoomHistoryState.from_response(history_response)
            if isinstance(history_response, nio.RoomGetStateResponse) and history_response.room_id == room_id
            else None
        )
    except (*transport_errors, RuntimeError) as error:
        raise RuntimeError(_HISTORY_ERROR) from error
    if isinstance(history_response, nio.RoomGetStateError) and _room_access_lost(history_response, room_id):
        return None
    if (
        not isinstance(history_response, nio.RoomGetStateResponse)
        or history_state is None
        or history_state.create_event is None
    ):
        # The snapshot needs the create event before we trust the absence of an encryption event.
        raise RuntimeError(_HISTORY_ERROR)
    history_encrypted = _history_encrypted(history_response)
    eligible &= history_state.joined_members.keys()
    if bot_id not in history_state.joined_members or not eligible:
        return None
    timestamps = await _answer_timestamps(
        client,
        owner,
        question_event_id,
        unrestricted=not history_encrypted and history_state.has_initial_visibility,
    )
    if timestamps is None:
        return None
    # An unreadable prompt must look missing even to someone without send power or agent access.
    try:
        readable = {
            candidate: history
            for candidate in sorted(eligible)
            if (history := await history_state.history_for(client, room_id, candidate)) is not None
            and all(map(_allows_for_room(history, encrypted=history_encrypted), timestamps))
        }
    except (*transport_errors, RuntimeError, TypeError, KeyError) as error:
        raise RuntimeError(_HISTORY_ERROR) from error
    if not readable:
        return None
    return await _authorize_sender(
        runtime,
        bot.agent_name,
        client,
        room_id,
        acting_user_id,
        requester,
        readable,
        timestamps,
        history_encrypted,
    )


async def _authorize_sender(
    runtime: OrchestratorRuntime,
    agent_name: str,
    client: nio.AsyncClient,
    room_id: str,
    acting_user_id: str,
    requester: str,
    readable: dict[str, RoomHistory],
    timestamps: tuple[int, ...],
    history_encrypted: bool,
) -> _AuthorizedAnswer | None:
    import aiohttp  # noqa: PLC0415
    import nio  # noqa: PLC0415

    from mindroom.authorization import is_sender_allowed_for_responder  # noqa: PLC0415
    from mindroom.contacts.turns import contact_admission  # noqa: PLC0415
    from mindroom.matrix.room_power import may_send_event  # noqa: PLC0415
    from mindroom.matrix.room_reconciliation import read_room_send_state  # noqa: PLC0415

    try:
        state = await read_room_send_state(client, room_id)
    except (aiohttp.ClientError, nio.LocalProtocolError, OSError, ValueError) as error:
        msg = "Unable to verify interactive question room send power"
        raise RuntimeError(msg) from error
    encrypted = history_encrypted or ("m.room.encryption", "") in state.events
    if encrypted and not history_encrypted:
        readable = {
            candidate: history
            for candidate, history in readable.items()
            if timestamps and all(map(_allows_for_room(history, encrypted=True), timestamps))
        }
        if not readable:
            return None
    config, paths = runtime.config, runtime.runtime_paths
    if canonical_human_requester_id(acting_user_id, config, paths) != requester:
        msg = "The interactive answer requester changed while checking access"
        raise InteractiveAnswerRefusedError(msg)
    levels = state.events.get(("m.room.power_levels", ""), {})
    # Homeservers see encrypted replies as m.room.encrypted, but reactions remain m.reaction.
    reply_event_type = "m.room.encrypted" if encrypted else "m.room.message"
    for physical_sender in readable:
        if canonical_human_requester_id(physical_sender, config, paths) == requester and (
            may_send_event(levels, physical_sender, reply_event_type, creators=state.creators)
            or may_send_event(levels, physical_sender, "m.reaction", creators=state.creators)
        ):
            break
    else:
        msg = "The requester cannot answer interactive prompts in this room"
        raise InteractiveAnswerRefusedError(msg)
    contact = contact_admission(
        config,
        paths,
        room_id=room_id,
        agent_name=agent_name,
        sender_ids=(physical_sender, requester),
    )
    if contact is not None and contact.requester_id is None:
        msg = "The requester cannot start a turn in this contact room"
        raise InteractiveAnswerRefusedError(msg)
    contact_owner = contact.requester_id if contact is not None else None
    run_requester = contact_owner or requester
    if not is_sender_allowed_for_responder(
        run_requester,
        agent_name,
        room_id,
        config,
        paths,
        runtime.agent_reply_memberships,
        require_resolved_membership=True,
    ):
        msg = "The requester cannot use the answering agent in this room"
        raise InteractiveAnswerRefusedError(msg)
    return _AuthorizedAnswer(
        physical_sender,
        run_requester,
        contact_owner,
        encrypted,
        _allows_for_room(readable[physical_sender], encrypted=encrypted),
    )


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
