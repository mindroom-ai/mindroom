"""What the `matrix_user` toolkit writes as the person: messages, files, reactions, edits, redactions, membership, and read state.

Each write sends at most one message event or redaction, so none ends with only a part of it sent.
Each message, file, reaction, edit, and redaction names the agent as its author in the content the send helpers are
given, so the uploaded full text of a long message, which history reads instead of the event, says so too; the client
marks each of them again on the wire. A homeserver may store a redaction with its reason only, and MindRoom does not
read the marker on one: a redaction takes effect as the person's either way. A join, leave, invitation, or new room
carries no marker.
Nothing is sent into an encrypted room, or one whose encryption could not be read: the client has no device, so the
event would go out in plain text.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from http import HTTPStatus
from threading import Lock
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import quote, urlencode
from uuid import uuid4

import nio

from mindroom.agent_activity.recorder import ActivityContext, current_tool_activity_key, record_activity
from mindroom.attachments.storage import filter_attachments_for_context, load_attachment
from mindroom.constants import AGENT_AUTHORED_KEY
from mindroom.custom_tools.attachments import resolve_context_attachment_record
from mindroom.custom_tools.matrix_helpers import check_rate_limit
from mindroom.custom_tools.matrix_user_reads import (
    MATRIX_USER_ID,
    REQUEST_FAILURES,
    MatrixRequestError,
    json_objects,
    matrix_json,
    optional_json,
    read_event,
    redacted,
    request_failure,
    room_encrypted,
    room_needed,
)
from mindroom.custom_tools.react import reaction_key_error
from mindroom.entity_resolution import entity_identity_registry
from mindroom.logging_config import get_logger
from mindroom.matrix.client_delivery import (
    DeliveredMatrixEvent,
    MatrixDeliveryFailureKind,
    build_edit_event_content,
    cached_room,
    send_file_message_outcome,
    send_message_outcome,
)
from mindroom.matrix.mentions import format_message_with_mentions
from mindroom.matrix.message_builder import build_reaction_content
from mindroom.matrix.owner_device_client import OwnerDeviceClient
from mindroom.matrix.provenance import TurnOutput
from mindroom.matrix.room_membership import joined_mention_entity_names, room_membership_is_complete
from mindroom.matrix.state_failures import matrix_error_text

if TYPE_CHECKING:
    from mindroom.attachments.storage import AttachmentRecord
    from mindroom.custom_tools.matrix_user_authority import MatrixUserActor
    from mindroom.matrix.client_delivery import MatrixSendOutcome
    from mindroom.tool_system.runtime_context import ToolRuntimeContext

__all__ = ["MatrixUserWrite", "write_as_person"]

logger = get_logger(__name__)

_MAX_WRITES = 12
_WRITES_WINDOW_SECONDS = 30.0
_RATE_LIMIT_LOCK = Lock()
# Recent writes by agent, requester, and room: the room written to, else the person messaged, else none for a new room.
_RECENT_WRITES: defaultdict[tuple[str, str, str], deque[float]] = defaultdict(deque)
_WRITE_ACTIONS = frozenset({"send", "react", "edit", "redact", "join", "leave", "invite", "create_room", "mark_read"})
_NOTHING_TO_MARK = "The room has no events to mark read."
_ONE_TARGET = "send needs exactly one of room_id and user_id."
_NOTHING_TO_SEND = "send needs message or attachment."
_ONE_EVENT = "send takes message or attachment, not both: send the text and the file as two calls."
_REPLY_NEEDS_TEXT = "A reply (event_id) needs message."
_NOT_A_USER_ID = "user_id is a full Matrix ID such as @bob:example.com."
_NOT_THE_OWNER = "user_id is whom to message or invite, never your owner."
# A homeserver answers ok for a new room whose invitation failed, so create_room invites nobody and invite, whose
# refusal the homeserver states, does it.
_CREATE_INVITES_NOBODY = "create_room invites nobody: make the room first, then invite each person with invite."
_ENCRYPTED = "The room is encrypted. Your owner can turn on encrypted rooms if this deployment allows it."
_ENCRYPTION_UNKNOWN = "Nothing was sent: whether the room is encrypted could not be read"
_ROOM_UNCONFIRMED = (
    "The homeserver did not confirm the room. It may have been made: list your owner's rooms before making it again."
)
_UNCONFIRMED = "The homeserver did not confirm the message. It may have been sent: read the room before sending again."
# The send failures that prove nothing was sent: each is known before the event is requested, or, for one too large,
# is the homeserver's refusal of an event it cannot hold.
_PROVES_NOTHING_SENT = frozenset(
    {
        MatrixDeliveryFailureKind.ENCRYPTION_GUARD,
        MatrixDeliveryFailureKind.UNKNOWN_ENCRYPTION_STATE,
        MatrixDeliveryFailureKind.PAYLOAD_TOO_LARGE,
    },
)


def _user_problem(user_id: str | None) -> str | None:
    return None if user_id is None or MATRIX_USER_ID.fullmatch(user_id) else _NOT_A_USER_ID


@dataclass(frozen=True, slots=True)
class MatrixUserWrite:
    """One write the model asked for, by its arguments; one it left blank is None."""

    action: str
    room_id: str | None = None
    # Whom to message or invite; never whom to act as.
    user_id: str | None = None
    # The text of a send or an edit, or the reason of a redaction.
    message: str | None = None
    event_id: str | None = None
    thread_id: str | None = None
    emoji: str | None = None
    # The ID of the file a send sends in place of a message.
    attachment: str | None = None
    name: str | None = None

    def problem(self) -> str | None:  # noqa: PLR0911 - one guard per action group
        """Return what the arguments lack, or why they are refused, without asking the homeserver anything."""
        if self.action not in _WRITE_ACTIONS:
            return f"Unsupported action {self.action!r}. Expected one of: {', '.join(sorted(_WRITE_ACTIONS))}."
        if self.action == "send":
            return self._send_problem()
        if self.action == "create_room":
            return self._create_room_problem()
        if self.room_id is None:
            return room_needed(self.action)
        needed = {
            "react": {"event_id": self.event_id, "emoji": self.emoji},
            "edit": {"event_id": self.event_id, "message": self.message},
            "redact": {"event_id": self.event_id},
            "invite": {"user_id": self.user_id},
        }.get(self.action, {})
        missing = next((name for name, value in needed.items() if value is None), None)
        if missing is not None:
            return f"{self.action} needs {missing}."
        if self.action == "react":
            # The `react` tool's rule: a reaction acknowledges a message, so it is never a sentence.
            return reaction_key_error(str(self.emoji).strip())
        return _user_problem(self.user_id) if self.action == "invite" else None

    def _create_room_problem(self) -> str | None:
        if self.name is None:
            return "create_room needs name."
        return None if self.user_id is None else _CREATE_INVITES_NOBODY

    def _send_problem(self) -> str | None:
        if (self.room_id is None) == (self.user_id is None):
            return _ONE_TARGET
        if (problem := _user_problem(self.user_id)) is not None:
            return problem
        if self.message is None and self.attachment is None:
            return _NOTHING_TO_SEND
        if self.message is not None and self.attachment is not None:
            return _ONE_EVENT
        return _REPLY_NEEDS_TEXT if self.event_id is not None and self.message is None else None


@dataclass
class _Written:
    """What a write has done so far, for its result and its audit line."""

    room_id: str | None
    event_id: str | None = None


async def write_as_person(
    client: nio.AsyncClient,
    actor: MatrixUserActor,
    turn: ToolRuntimeContext,
    write: MatrixUserWrite,
) -> dict[str, object]:
    """Make ``write`` as the person ``client`` acts as, marked as ``actor``'s agent's, and log one audit line for it.

    ``write`` has no ``problem``. Raises ``MatrixRequestError`` with what the model reads for a refusal or a failed
    request; a transport failure propagates as aiohttp raised it. However the write ends, its line is logged: one that
    was cancelled, or failed as no request does, may have sent something, so it is logged as interrupted, with the
    failure's type alone, and raised again.
    """
    written = _Written(room_id=write.room_id)
    status: Literal["completed", "failed"] = "failed"
    raw_status = None
    try:
        fields = await _write(client, actor, turn, write, written)
    except REQUEST_FAILURES as error:
        _audit(actor, write, written, "error", request_failure(error))
        raise
    except BaseException as error:
        raw_status = "interrupted"
        _audit(actor, write, written, "interrupted", type(error).__name__)
        raise
    else:
        status = "completed"
        _audit(actor, write, written, "ok")
        return fields
    finally:
        key = current_tool_activity_key()
        record_activity(
            turn.config,
            turn.runtime_paths,
            ActivityContext(
                actor.agent_name,
                actor.person_user_id,
                written.room_id,
                write.thread_id if write.action == "send" else None,
                written.event_id or write.event_id,
                (turn.transport_agent_name,) if turn.transport_agent_name else (),
            ),
            "matrix_user_write" if key is None else "tool",
            key or (written.room_id or "", written.event_id or uuid4().hex),
            status,
            "Matrix user write",
            tool_name="matrix_user_write",
            canonical_tool_name="matrix_user_write",
            raw_status=raw_status,
        )


def _audit(
    actor: MatrixUserActor,
    write: MatrixUserWrite,
    written: _Written,
    status: str,
    error: str | None = None,
) -> None:
    logger.warning(
        "matrix_user_write_audit",
        agent=actor.agent_name,
        person=actor.person_user_id,
        room_id=written.room_id,
        action=write.action,
        status=status,
        event_id=written.event_id,
        attachments=int(write.attachment is not None),
        **({} if write.event_id is None else {"target": write.event_id}),
        **({"invited": write.user_id} if write.action == "invite" else {}),
        **({} if error is None else {"error": error}),
    )


async def _write(  # noqa: PLR0911 - one return per action
    client: nio.AsyncClient,
    actor: MatrixUserActor,
    turn: ToolRuntimeContext,
    write: MatrixUserWrite,
    written: _Written,
) -> dict[str, object]:
    if write.user_id == actor.person_user_id:
        raise MatrixRequestError(_NOT_THE_OWNER)
    file = None if write.attachment is None else _turn_file(turn, write.attachment)
    limited = check_rate_limit(
        lock=_RATE_LIMIT_LOCK,
        recent_actions=_RECENT_WRITES,
        window_seconds=_WRITES_WINDOW_SECONDS,
        max_actions=_MAX_WRITES,
        tool_name="matrix_user",
        context=turn,
        room_id=write.room_id or write.user_id or "",
        limit_label="matrix_user writes",
    )
    if limited is not None:
        raise MatrixRequestError(limited)
    marker = {AGENT_AUTHORED_KEY: actor.agent_user_id}
    if write.action == "send":
        return await _send(client, actor, turn, write, written, file, marker)
    if write.action in {"react", "edit", "redact"}:
        return await _event_write(client, actor, turn, write, written, marker)
    if write.action == "create_room":
        written.room_id = await _create_room(client, str(write.name))
        return {"room_id": written.room_id}
    room_id, room = str(write.room_id), quote(str(write.room_id), safe="")
    if write.action == "join":
        joined = await matrix_json(client, "POST", f"/join/{room}", {})
        written.room_id = joined["room_id"] if isinstance(joined.get("room_id"), str) else room_id
        return {"room_id": written.room_id}
    if write.action == "leave":
        await matrix_json(client, "POST", f"/rooms/{room}/leave", {})
        return {"room_id": room_id}
    if write.action == "mark_read":
        return await _mark_read(client, room_id, event_id=write.event_id)
    # The only action left: invite.
    await matrix_json(client, "POST", f"/rooms/{room}/invite", {"user_id": write.user_id})
    return {"room_id": room_id}


def _conversation_file(turn: ToolRuntimeContext, attachment_id: str) -> AttachmentRecord | None:
    """Return the file stored under ``attachment_id`` for the turn's own room and thread, if it is still on disk.

    An approved write runs in a context built anew, which holds the attachments of the owner's message and none that an
    earlier call of the run added, such as a download, which stores its file for exactly this conversation.
    """
    if turn.storage_path is None:
        return None
    stored = load_attachment(turn.storage_path, attachment_id)
    if stored is None or not stored.local_path.is_file():
        return None
    ours, _ = filter_attachments_for_context([stored], room_id=turn.room_id, thread_id=turn.resolved_thread_id)
    return stored if ours else None


def _turn_file(turn: ToolRuntimeContext, attachment_id: str) -> AttachmentRecord:
    """Return the stored file that ``attachment_id`` names, refusing one the turn and its conversation do not hold."""
    record = resolve_context_attachment_record(turn, attachment_id)
    if isinstance(record, str):
        record = _conversation_file(turn, attachment_id) or record
    if isinstance(record, str) and attachment_id.strip() in turn.runtime_media_attachments:
        # The resolver's text for a file held only in memory says it can be sent, as other tools can send one.
        record = f"Attachment {attachment_id} has no stored file and cannot be sent as your owner."
    if isinstance(record, str):
        raise MatrixRequestError(record)
    return record


async def _create_room(client: nio.AsyncClient, name: str) -> str:
    """Make a private room called ``name`` and return its ID, saying that none was made only when a refusal proves it.

    A refusal has a 4xx status. After any other failure the room may exist, and a second request would make another.
    The request is plain: the homeserver's default power levels, as a room the person makes in their own client has.
    """
    body = {"name": name, "preset": "private_chat"}
    try:
        room_id = (await matrix_json(client, "POST", "/createRoom", body)).get("room_id")
    except REQUEST_FAILURES as error:
        status = error.status if isinstance(error, MatrixRequestError) else None
        if status is not None and HTTPStatus.BAD_REQUEST <= status < HTTPStatus.INTERNAL_SERVER_ERROR:
            raise
        raise MatrixRequestError(_ROOM_UNCONFIRMED) from None
    if not isinstance(room_id, str):
        raise MatrixRequestError(_ROOM_UNCONFIRMED)
    return room_id


async def _require_room_encryption(client: nio.AsyncClient, room_id: str) -> None:
    """Refuse unknown encryption state, or encrypted rooms when there is no owner device."""
    if isinstance(client, OwnerDeviceClient):
        try:
            await client.confirm_room_encryption(room_id)
        except nio.LocalProtocolError as error:
            detail = matrix_error_text(str(error), client.access_token).rstrip(".")
            msg = f"{_ENCRYPTION_UNKNOWN} ({detail})."
            raise MatrixRequestError(msg) from None
        except REQUEST_FAILURES:
            msg = f"{_ENCRYPTION_UNKNOWN}."
            raise MatrixRequestError(msg) from None
        return
    try:
        encrypted = await room_encrypted(client, room_id)
    except REQUEST_FAILURES as error:
        msg = f"{_ENCRYPTION_UNKNOWN} ({request_failure(error).rstrip('.')})."
        raise MatrixRequestError(msg) from None
    if encrypted:
        raise MatrixRequestError(_ENCRYPTED)


def _delivered(outcome: MatrixSendOutcome) -> str:
    """Return the ID of the event a send delivered, saying that nothing was sent only when its failure proves it.

    A failure before the request proves it. The homeserver's own refusal, which has a 4xx status, is reported as its
    refusal, in its words: the client repeats a request whose answer was lost, and the homeserver may refuse the
    repeat of one it took, as it does a reaction that is already there. After any other failure the request may have
    reached the homeserver, and a retry is a new transaction: a second message.
    """
    if isinstance(outcome, DeliveredMatrixEvent):
        return outcome.event_id
    why = outcome.detail.rstrip(".")
    if outcome.kind in _PROVES_NOTHING_SENT:
        msg = f"Nothing was sent: {why}."
        raise MatrixRequestError(msg)
    if outcome.status is not None and HTTPStatus.BAD_REQUEST <= outcome.status < HTTPStatus.INTERNAL_SERVER_ERROR:
        msg = f"The homeserver refused it: {why}."
        raise MatrixRequestError(msg)
    raise MatrixRequestError(_UNCONFIRMED)


async def _send(
    client: nio.AsyncClient,
    actor: MatrixUserActor,
    turn: ToolRuntimeContext,
    write: MatrixUserWrite,
    written: _Written,
    file: AttachmentRecord | None,
    marker: dict[str, str],
) -> dict[str, object]:
    """Send one event into the room, or into the person's existing DM with whom ``write`` names."""
    room_id = write.room_id
    if room_id is None:
        room_id = await _direct_room(client, actor.person_user_id, str(write.user_id))
        written.room_id = room_id
    return await _send_into(client, turn, write, written, file, marker, room_id)


async def _allowed_mention_entity_names(
    client: nio.AsyncClient,
    turn: ToolRuntimeContext,
    room_id: str,
    text: str,
) -> frozenset[str]:
    """Scope pills to the destination roster, reading it as the owner when the bot has no complete view."""
    if "@" not in text:
        return frozenset()
    if turn.client is not None:
        room = cached_room(turn.client, room_id)
        if isinstance(room, nio.MatrixRoom) and room_membership_is_complete(room):
            return joined_mention_entity_names(turn.client, room_id, turn.config, turn.runtime_paths) or frozenset()
    try:
        joined = (await matrix_json(client, "GET", f"/rooms/{quote(room_id, safe='')}/joined_members")).get("joined")
    except REQUEST_FAILURES:
        return frozenset()
    if not isinstance(joined, dict) or not all(isinstance(profile, dict) for profile in joined.values()):
        return frozenset()
    registry = entity_identity_registry(turn.config, turn.runtime_paths)
    return frozenset(
        name
        for user_id in joined
        if (name := registry.current_entity_name_for_user_id(user_id, include_router=False)) is not None
    )


async def _send_into(
    client: nio.AsyncClient,
    turn: ToolRuntimeContext,
    write: MatrixUserWrite,
    written: _Written,
    file: AttachmentRecord | None,
    marker: dict[str, str],
    room_id: str,
) -> dict[str, object]:
    """Send one event into ``room_id``: the file, or the text formatted as the agent's own messages are."""
    await _require_room_encryption(client, room_id)
    latest = None if write.thread_id is None else await _newest_in_thread(client, room_id, write.thread_id)
    if write.event_id is not None:
        # The homeserver takes a reply to an event the room does not hold, and no client shows what it answers.
        await read_event(client, room_id, write.event_id)
    if file is not None:
        outcome = await send_file_message_outcome(
            client,
            room_id,
            file.local_path,
            provenance=TurnOutput(turn.turn_restrictions),
            thread_id=write.thread_id,
            latest_thread_event_id=latest,
            filename=file.filename,
            mimetype=file.mime_type,
            extra_content=marker,
        )
        if outcome is None:
            msg = f"Nothing was sent: attachment {file.attachment_id} could not be uploaded."
            raise MatrixRequestError(msg)
        written.event_id = _delivered(outcome)
        return {"room_id": room_id, "event_id": written.event_id}
    text = str(write.message).strip()
    content = format_message_with_mentions(
        turn.config,
        turn.runtime_paths,
        text,
        allowed_entity_names=await _allowed_mention_entity_names(client, turn, room_id, text),
        thread_event_id=write.thread_id,
        reply_to_event_id=write.event_id if write.thread_id is not None else None,
        latest_thread_event_id=latest,
        extra_content=marker,
    )
    if write.event_id is not None and write.thread_id is None:
        # A reply that every client shows as one, not MindRoom's own unquoted kind.
        content["m.relates_to"] = {"m.in_reply_to": {"event_id": write.event_id}}
    # A message too long for one event goes out whole, with its full text uploaded, or not at all.
    outcome = await send_message_outcome(
        client,
        room_id,
        content,
        provenance=TurnOutput(turn.turn_restrictions),
        operation="matrix_user_send",
        sidecar_required=True,
    )
    written.event_id = _delivered(outcome)
    return {"room_id": room_id, "event_id": written.event_id}


async def _event_write(
    client: nio.AsyncClient,
    actor: MatrixUserActor,
    turn: ToolRuntimeContext,
    write: MatrixUserWrite,
    written: _Written,
    marker: dict[str, str],
) -> dict[str, object]:
    """React to an event, edit one of the person's own messages, or redact one of their own messages or reactions."""
    room_id = str(write.room_id)
    if write.action == "redact":
        # A redaction carries no text that encryption would protect.
        event_id = await _target(client, room_id, str(write.event_id), actor.person_user_id, write.action)
        reason = (write.message or "").strip()
        body = {**({"reason": reason} if reason else {}), **marker}
        path = f"/rooms/{quote(room_id, safe='')}/redact/{quote(event_id, safe='')}/{uuid4().hex}"
        redaction = await matrix_json(client, "PUT", path, body)
        if isinstance(redaction.get("event_id"), str):
            written.event_id = redaction["event_id"]
        # The event named may be an edit's replacement, so the result says which event is gone.
        return {"room_id": room_id, "event_id": redaction.get("event_id"), "redacted": event_id}
    await _require_room_encryption(client, room_id)
    event_id = await _target(client, room_id, str(write.event_id), actor.person_user_id, write.action)
    if write.action == "react":
        outcome = await send_message_outcome(
            client,
            room_id,
            {**build_reaction_content(event_id, str(write.emoji).strip()), **marker},
            provenance=TurnOutput(turn.turn_restrictions),
            message_type="m.reaction",
            operation="matrix_user_react",
        )
    else:
        text = str(write.message).strip()
        new_content = format_message_with_mentions(
            turn.config,
            turn.runtime_paths,
            text,
            allowed_entity_names=await _allowed_mention_entity_names(client, turn, room_id, text),
        )
        # ``extra_content`` puts the marker on both layers, as history keeps the edit's replacement content.
        content = build_edit_event_content(
            event_id=event_id,
            new_content=new_content,
            new_text=text,
            extra_content=marker,
        )
        outcome = await send_message_outcome(
            client,
            room_id,
            content,
            provenance=TurnOutput(turn.turn_restrictions),
            operation="matrix_user_edit",
            sidecar_required=True,
        )
    written.event_id = _delivered(outcome)
    # An edit's result names the message it edited, the ID reads list it under. The audit line names the replacement,
    # which is what this write sent.
    return {"room_id": room_id, "event_id": written.event_id if write.action == "react" else event_id}


async def _target(
    client: nio.AsyncClient,
    room_id: str,
    event_id: str,
    person: str,
    action: str,
) -> str:
    """Return the ID of the event that ``action`` on ``event_id`` acts on, refusing one it may not act on.

    An edit's replacement event stands for the message it replaced: clients ignore a reaction to a replacement and a
    replacement of one, and redacting one removes only the edit, so the message shows its earlier text again. Only a
    message's own sender edits it, so a replacement event another account sent stands for no message and is refused. A
    reaction is no replacement, so the person's own reaction is redacted as named. The homeserver takes a change to a
    deleted message, and to an event the room does not hold, such as one of another room, and nobody sees it, so the
    event is read in the room and a deleted one refused. ``react`` may then act on any event; ``edit`` and ``redact``
    only on the person's own message or reaction, never on state such as the events that made a room and set its name,
    topic, and members, many of them the person's own; ``edit`` only on a text message.
    """
    event_id, event = await _named_message(client, room_id, event_id)
    if redacted(event):
        verb = {"react": "reacted to", "edit": "edited", "redact": "redacted"}[action]
        msg = f"{event_id} was deleted, so it cannot be {verb}."
        raise MatrixRequestError(msg)
    if action == "react":
        return event_id
    sender, event_type = event.get("sender"), event.get("type")
    if sender != person:
        msg = f"Only your owner's own events can be changed, and {event_id} was sent by {sender}."
        raise MatrixRequestError(msg)
    if "state_key" in event:
        msg = f"Only messages and reactions can be changed this way, and {event_id} is room state of type {event_type}."
        raise MatrixRequestError(msg)
    if action == "edit":
        if event_type != "m.room.message":
            msg = f"Only messages can be edited, and {event_id} is of type {event_type}."
            raise MatrixRequestError(msg)
        msgtype = content.get("msgtype") if isinstance(content := event.get("content"), dict) else None
        # An edit sends an `m.text` message, which would replace a photo, a file, or an emote with plain text.
        if msgtype != "m.text":
            msg = f"Only text messages can be edited, and {event_id} is a message of type {msgtype}."
            raise MatrixRequestError(msg)
    return event_id


async def _named_message(client: nio.AsyncClient, room_id: str, event_id: str) -> tuple[str, dict[str, Any]]:
    """Return the ID and the event that ``event_id`` names in the room: itself, or the message it is an edit of."""
    event = await read_event(client, room_id, event_id)
    content = event.get("content")
    relation = content.get("m.relates_to") if isinstance(content, dict) else None
    if not isinstance(relation, dict) or relation.get("rel_type") != "m.replace":
        return event_id, event
    replaced = relation.get("event_id")
    if not isinstance(replaced, str):
        return event_id, event
    original = await read_event(client, room_id, replaced)
    if original.get("sender") != event.get("sender"):
        msg = f"{event_id} is no edit of {replaced}: another account sent it."
        raise MatrixRequestError(msg)
    return replaced, original


async def _newest_in_thread(client: nio.AsyncClient, room_id: str, thread_id: str) -> str:
    """Return the newest event of a thread, which a reply that answers none of them follows; its root if it has none.

    Some homeservers answer an empty thread for an event they do not know, and take a reply to it that nobody sees, so
    the root of a thread without replies is read in the room first, as a reaction's target is. A thread's own reply has
    no replies either, and a thread started from it is one no client shows, so it is refused with its thread's root.
    """
    path = f"/rooms/{quote(room_id, safe='')}/relations/{quote(thread_id, safe='')}/m.thread"
    page = await matrix_json(client, "GET", f"{path}?{urlencode({'dir': 'b', 'limit': 1})}", version="v1")
    newest = next(iter(json_objects(page, "chunk")), {}).get("event_id")
    if isinstance(newest, str):
        return newest
    content = (await read_event(client, room_id, thread_id)).get("content")
    relation = content.get("m.relates_to") if isinstance(content, dict) else None
    if isinstance(relation, dict) and relation.get("rel_type") == "m.thread":
        root = relation.get("event_id")
        msg = f"{thread_id} is a reply in the thread {root}: use {root} as thread_id."
        raise MatrixRequestError(msg)
    return thread_id


async def _direct_room(client: nio.AsyncClient, person: str, them: str) -> str:
    """Return the person's DM with ``them``, refusing when they have none: a send never makes one.

    Their DM is the newest room the person's `m.direct` lists for ``them`` whose members, joined or invited, are only the
    two of them.
    """
    direct = await optional_json(client, f"/user/{quote(person, safe='')}/account_data/m.direct") or {}
    listed = direct.get(them)
    for room_id in reversed(listed if isinstance(listed, list) else []):
        if isinstance(room_id, str) and await _only_the_two(client, room_id, person, them):
            return room_id
    msg = (
        f"There is no DM with {them} yet. Your owner can start one in their Matrix client, "
        "or you can make a room with create_room, invite them, and send to that room."
    )
    raise MatrixRequestError(msg)


async def _only_the_two(client: nio.AsyncClient, room_id: str, person: str, them: str) -> bool:
    """Return whether the person is in ``room_id`` and its only other member, joined or invited, is ``them``.

    A room the homeserver does not show the person is not their DM.
    """
    try:
        answer = await matrix_json(client, "GET", f"/rooms/{quote(room_id, safe='')}/members")
    except MatrixRequestError as error:
        if error.status in {HTTPStatus.FORBIDDEN, HTTPStatus.NOT_FOUND}:
            return False
        raise
    memberships = {
        event.get("state_key"): content.get("membership")
        for event in json_objects(answer, "chunk")
        if isinstance(content := event.get("content"), dict)
    }
    present = {user_id for user_id, membership in memberships.items() if membership in {"join", "invite"}}
    return memberships.get(person) == "join" and present == {person, them}


async def _mark_read(client: nio.AsyncClient, room_id: str, *, event_id: str | None) -> dict[str, object]:
    """Mark a room read up to ``event_id``, by default its newest event, and clear the person's marked-unread flag.

    It moves the read marker and a private read receipt, which only the person sees. An event the room does not hold
    moves nothing. The result names the event only when the room's newest was taken.
    """
    room = quote(room_id, safe="")
    if event_id is None:
        newest = await matrix_json(client, "GET", f"/rooms/{room}/messages?{urlencode({'dir': 'b', 'limit': 1})}")
        read_up_to = next(iter(json_objects(newest, "chunk")), {}).get("event_id")
        if not isinstance(read_up_to, str):
            raise MatrixRequestError(_NOTHING_TO_MARK)
    else:
        await read_event(client, room_id, event_id)
        read_up_to = event_id
    markers = {"m.fully_read": read_up_to, "m.read.private": read_up_to}
    await matrix_json(client, "POST", f"/rooms/{room}/read_markers", markers)
    person = quote(client.user_id, safe="")
    try:
        await matrix_json(client, "PUT", f"/user/{person}/rooms/{room}/account_data/m.marked_unread", {"unread": False})
    except REQUEST_FAILURES as error:
        failure = request_failure(error)
        msg = f"The room is read up to {read_up_to}, but clearing its unread mark was not confirmed: {failure}"
        raise MatrixRequestError(msg) from None
    return {} if event_id is not None else {"read_up_to": read_up_to}
