"""Answer a live interactive prompt from a trusted plugin on behalf of a human."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

from mindroom.logging_config import get_logger
from mindroom.matrix_content_keys import INTERACTIVE_ANSWER_EVENT_TYPE
from mindroom.matrix_identifiers import storable_matrix_id
from mindroom.requester_identity import canonical_human_requester_id, equivalent_requester_ids
from mindroom.tool_system.plugin_actions import assert_not_in_tool_call, get_plugin_runtime, plugin_runtime_is_current

if TYPE_CHECKING:
    from collections.abc import Callable

    import nio

    from mindroom.bot import AgentBot
    from mindroom.config.main import Config
    from mindroom.event_journal.history_recovery import RoomHistoryRecovery
    from mindroom.event_journal.interactive_questions import PluginAnswerClaimResult, QuestionOwner
    from mindroom.matrix.history_visibility import RoomHistory
    from mindroom.matrix.room_reconciliation import RoomStateSnapshot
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
class _AnswerRequest:
    """Validated button request tied to the original and displayed Matrix events."""

    question_event_id: str
    revision_event_id: str
    option: int
    acting_user_id: str
    requester: str


@dataclass(frozen=True, slots=True)
class _RoomEvidence:
    """Pass-local visibility checks and the later send state, never reused across recovery reads."""

    readable: dict[str, Callable[[int], bool]]
    send_state: RoomStateSnapshot
    encrypted: bool


@dataclass(frozen=True, slots=True)
class _AuthorizedAnswer:
    """The journal-facing authority for one answer and its optional receipt."""

    room_id: str
    physical_sender: str
    run_requester_id: str
    contact_owner_id: str | None
    receipt_encryption: bool | None
    allows_timestamp: Callable[[int], bool]
    proven_recovery: RoomHistoryRecovery | None = None


async def answer_interactive_question(
    question_event_id: str,
    option: int,
    *,
    revision_event_id: str,
    acting_user_id: str,
) -> InteractiveAnswerResult:
    """Answer a rendered prompt revision by its one-based button number as an authorized user."""
    assert_not_in_tool_call("answer_interactive_question")
    _validate_answer(question_event_id, option, revision_event_id, acting_user_id)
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
    request = _AnswerRequest(question_event_id, revision_event_id, option, acting_user_id, requester)
    owner = await runtime.event_journal_store().interactive_question_owner(request.question_event_id)
    _require_current_runtime(runtime)
    if owner is None:
        return InteractiveAnswerResult("not_found")
    room_id = owner.room_id
    bot = _owning_bot(runtime, owner.principal_id)
    # Until membership is verified, an unavailable bot must look like a missing prompt.
    if bot is None or (client := _live_client(runtime, bot)) is None or room_id not in client.rooms:
        return InteractiveAnswerResult("not_found")
    authorized = await _authorize_answer(runtime, bot, client, owner, request)
    _require_current_runtime(runtime)
    if authorized is None:
        return InteractiveAnswerResult("not_found")
    claimed = await _claim_answer(runtime, bot, client, config, request, authorized)
    if isinstance(claimed, str):
        return InteractiveAnswerResult(claimed)
    if authorized.receipt_encryption is not None:
        await bot.flush_interactive_answer_receipt(request.revision_event_id)
    return InteractiveAnswerResult("answered", claimed.selection_key, claimed.selected_label, claimed.selected_value)


async def _claim_answer(
    runtime: OrchestratorRuntime,
    bot: AgentBot,
    client: nio.AsyncClient,
    config: Config,
    request: _AnswerRequest,
    authorized: _AuthorizedAnswer,
) -> PluginAnswerClaimResult:
    # Matrix reads do not hold admission open; a replacement can proceed while they run.
    gate = runtime.response_admission_gate
    if not gate.admit():
        raise RuntimeError(_ADMISSION_CLOSED)
    try:
        _require_synced_client(runtime, bot, client)
        if runtime.config is not config:
            msg = "MindRoom configuration changed while authorizing the interactive answer"
            raise RuntimeError(msg)
        if authorized.room_id not in client.rooms:
            return "not_found"
        try:
            claimed = await bot.journal_principal().claim_plugin_answer(
                room_id=authorized.room_id,
                question_event_id=request.question_event_id,
                revision_event_id=request.revision_event_id,
                option=request.option,
                receipt_encryption=authorized.receipt_encryption,
                physical_sender=authorized.physical_sender,
                run_requester_id=authorized.run_requester_id,
                contact_owner_id=authorized.contact_owner_id,
                allows_timestamp=authorized.allows_timestamp,
                proven_recovery=authorized.proven_recovery,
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


def _validate_answer(question_event_id: str, option: int, revision_event_id: str, acting_user_id: str) -> None:
    for name, event_id in (("question_event_id", question_event_id), ("revision_event_id", revision_event_id)):
        if not isinstance(event_id, str):
            msg = f"{name} must be a string"
            raise TypeError(msg)
        if not event_id.strip() or storable_matrix_id(event_id) is None:
            msg = f"{name} must be a storable Matrix event ID"
            raise ValueError(msg)
    if not isinstance(acting_user_id, str):
        msg = "acting_user_id must be a string"
        raise TypeError(msg)
    if not acting_user_id.strip():
        msg = "acting_user_id must not be blank"
        raise ValueError(msg)
    if type(option) is not int:
        msg = "option must be an integer index"
        raise TypeError(msg)
    if option < 1:
        msg = "option must be a positive index"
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


async def _repair_answer_history(bot: AgentBot, room_id: str) -> bool:
    try:
        return await bot.conversation_reader.hydrator.repair_room_history(room_id)
    except Exception:
        # Keep cancellation intact and do not expose Matrix transport details through the plugin API.
        logger.warning("interactive_answer_history_recovery_failed", room_id=room_id)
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


async def _authorize_answer(
    runtime: OrchestratorRuntime,
    bot: AgentBot,
    client: nio.AsyncClient,
    owner: QuestionOwner,
    request: _AnswerRequest,
) -> _AuthorizedAnswer | None:
    config = runtime.config
    room_id = owner.room_id
    authorized = await _authorize(runtime, bot, client, owner, request)
    _require_current_runtime(runtime)
    if authorized is None or room_id not in client.rooms:
        return None
    _require_synced_client(runtime, bot, client)
    repaired = await _repair_answer_history(bot, room_id)
    if repaired:
        refreshed = await runtime.event_journal_store().interactive_question_owner(request.question_event_id)
        if refreshed is None or (refreshed.room_id, refreshed.principal_id) != (room_id, owner.principal_id):
            return None
        owner = refreshed
    intact, recovery, read_matrix = True, None, False
    if owner.revision_event_id == request.revision_event_id:
        intact, recovery, read_matrix = await bot.conversation_reader.hydrator.prove_interactive_prompt(
            room_id,
            request.question_event_id,
            request.revision_event_id,
        )
    if repaired or read_matrix:
        # Both pagination and exact point reads can outlast the requester's access.
        _require_synced_client(runtime, bot, client)
        if runtime.config is not config:
            msg = "MindRoom configuration changed while authorizing the interactive answer"
            raise RuntimeError(msg)
        authorized = await _authorize(runtime, bot, client, owner, request)
    return None if authorized is None or not intact else replace(authorized, proven_recovery=recovery)


async def _read_answer_evidence(
    client: nio.AsyncClient,
    owner: QuestionOwner,
    question_event_id: str,
    bot_id: str,
    joined: set[str],
) -> _RoomEvidence | None:
    import aiohttp  # noqa: PLC0415
    import nio  # noqa: PLC0415

    from mindroom.matrix.history_visibility import (  # noqa: PLC0415
        RoomHistoryState,
        read_authorization_room_state,
        room_state_encrypted,
    )
    from mindroom.matrix.room_reconciliation import read_room_send_state  # noqa: PLC0415

    room_id = owner.room_id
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
    if (history_encrypted := room_state_encrypted(history_response)) is None:
        raise RuntimeError(_HISTORY_ERROR)
    eligible = joined & history_state.joined_members.keys()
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
        histories = {
            candidate: history
            for candidate in sorted(eligible)
            if (history := await history_state.history_for(client, room_id, candidate)) is not None
            and all(map(_allows_for_room(history, encrypted=history_encrypted), timestamps))
        }
    except (*transport_errors, RuntimeError, TypeError, KeyError) as error:
        raise RuntimeError(_HISTORY_ERROR) from error
    if not histories:
        return None

    # Read power after the history walks. Later encryption requires a joined-history cutoff,
    # including timestamps we didn't need for a plaintext pending create.
    try:
        state = await read_room_send_state(client, room_id)
    except transport_errors as error:
        msg = "Unable to verify interactive question room send power"
        raise RuntimeError(msg) from error
    encrypted = history_encrypted or ("m.room.encryption", "") in state.events
    readable = {
        candidate: allows
        for candidate, history in histories.items()
        if (timestamps or not encrypted)
        and all(map(allows := _allows_for_room(history, encrypted=encrypted), timestamps))
    }
    return _RoomEvidence(readable, state, encrypted) if readable else None


async def _authorize(
    runtime: OrchestratorRuntime,
    bot: AgentBot,
    client: nio.AsyncClient,
    owner: QuestionOwner,
    request: _AnswerRequest,
) -> _AuthorizedAnswer | None:
    """Authorize an answer without revealing prompts outside the requester's room history."""
    from mindroom.authorization import is_sender_allowed_for_responder  # noqa: PLC0415
    from mindroom.contacts.turns import contact_admission  # noqa: PLC0415
    from mindroom.matrix.room_power import may_send_event  # noqa: PLC0415

    room_id, requester, bot_id = owner.room_id, request.requester, bot.matrix_id.full_id
    joined = await _joined_answerers(runtime, client, room_id, bot_id, requester)
    if not joined:
        return None
    evidence = await _read_answer_evidence(client, owner, request.question_event_id, bot_id, joined)
    if evidence is None:
        return None
    state, encrypted = evidence.send_state, evidence.encrypted
    config, paths = runtime.config, runtime.runtime_paths
    if canonical_human_requester_id(request.acting_user_id, config, paths) != requester:
        msg = "The interactive answer requester changed while checking access"
        raise InteractiveAnswerRefusedError(msg)
    levels = state.events.get(("m.room.power_levels", ""), {})
    # Homeservers see encrypted replies as m.room.encrypted, but reactions remain m.reaction.
    reply_event_type = "m.room.encrypted" if encrypted else "m.room.message"
    for physical_sender in evidence.readable:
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
        agent_name=bot.agent_name,
        sender_ids=(physical_sender, requester),
    )
    if contact is not None and contact.requester_id is None:
        msg = "The requester cannot start a turn in this contact room"
        raise InteractiveAnswerRefusedError(msg)
    contact_owner = contact.requester_id if contact is not None else None
    run_requester = contact_owner or requester
    if not is_sender_allowed_for_responder(
        run_requester,
        bot.agent_name,
        room_id,
        config,
        paths,
        runtime.agent_reply_memberships,
        require_resolved_membership=True,
    ):
        msg = "The requester cannot use the answering agent in this room"
        raise InteractiveAnswerRefusedError(msg)
    receipt_event_type = "m.room.encrypted" if encrypted else INTERACTIVE_ANSWER_EVENT_TYPE
    if contact is None and not may_send_event(levels, bot_id, receipt_event_type, creators=state.creators):
        msg = "The answering agent cannot publish the interactive answer receipt in this room"
        raise InteractiveAnswerRefusedError(msg)
    return _AuthorizedAnswer(
        room_id=room_id,
        physical_sender=physical_sender,
        run_requester_id=run_requester,
        contact_owner_id=contact_owner if contact_owner != requester else None,
        receipt_encryption=encrypted if contact is None else None,
        allows_timestamp=evidence.readable[physical_sender],
    )
