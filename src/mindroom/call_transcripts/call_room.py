"""What MindRoom knows and does in a call's room: its members, who may post there, and the call's messages.

The room is read through its steward's Matrix client and posted to through its poster's, both picked by the runtime.
Concurrent heartbeats share in-flight state reads. Only full-state reads can be reused after completion.
"""

from __future__ import annotations

import asyncio
import re
import time
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import aiohttp
import nio
from fastapi import HTTPException

from mindroom.api.verified_room_state import indexed_external_room_state, verified_create, verified_room_state_events
from mindroom.call_transcripts.access import CallRefusedError, ExternalRoom
from mindroom.call_transcripts.service import external_call_title, iso_time
from mindroom.constants import SKIP_MENTIONS_KEY
from mindroom.logging_config import get_logger
from mindroom.matrix.client_delivery import build_edit_event_content, send_message_result
from mindroom.matrix.message_builder import build_message_content, markdown_to_html
from mindroom.matrix.personal_room_store import PERSONAL_ROOM_OWNERSHIP_EVENT
from mindroom.matrix.provenance import UNRESTRICTED_OUTPUT
from mindroom.matrix.room_power import privileged_creators, send_power_level, user_power_level, valid_power_levels
from mindroom.matrix_content_keys import CALL_CONTENT_KEY, CALL_TRANSCRIPT_CONTENT_KEY
from mindroom.matrix_filtered_state import read_filtered_room_state

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Collection, Iterable

    from mindroom.call_transcripts.hints import NameLookup
    from mindroom.call_transcripts.service import EndedRow, TranscriptMessage
    from mindroom.call_transcripts.store import CallSource

__all__ = ["CallRoom"]

logger = get_logger(__name__)

_CALL_NOTES_CONTENT_KEY = "io.mindroom.call_notes"
_ROW_BODY = "Call started"
# What reading or sending through the client can raise: a network failure, a stopped client, an unreadable answer.
_MATRIX_ERRORS = (nio.exceptions.ProtocolError, OSError, aiohttp.ClientError, ValueError)
# How long one full read of a room's state answers the questions asked about the room.
_STATE_REUSE_SECONDS = 5.0
# A read of a room's state not answered in this long counts as a room that cannot be read.
_STATE_READ_TIMEOUT_SECONDS = 20.0
_MENTION_START = re.compile(r"(?<!\w)@")
_CALL_STATE_TYPES = (
    "m.room.create",
    "m.room.encryption",
    "m.room.member",
    "m.room.power_levels",
    PERSONAL_ROOM_OWNERSHIP_EVENT,
)
_EXTERNAL_STATE_UNAVAILABLE = "External transcription state is unavailable."


@dataclass(frozen=True, slots=True)
class _RoomState:
    """One read of a call room's relevant state, indexed by event type and state key."""

    events: Mapping[tuple[str, str], dict[str, Any]]
    strict_filtered: bool
    hints_verified: bool = False

    def content(self, event_type: str, state_key: str = "") -> Mapping[str, object] | None:
        """Return one state event's content, empty for an absent event and None for malformed content."""
        event = self.events.get((event_type, state_key))
        if event is None:
            return {}
        content = event.get("content")
        return content if isinstance(content, Mapping) else None

    def creators(self) -> frozenset[str]:
        """Return the users the room's version gives unlimited power, which power levels never list."""
        return privileged_creators(self.events.get(("m.room.create", ""), {}))

    def message_type(self) -> str:
        """Return the event type messages are sent as: ``m.room.encrypted`` in an encrypted room."""
        return "m.room.encrypted" if ("m.room.encryption", "") in self.events else "m.room.message"

    def joined(self, user_id: str) -> bool:
        """Whether the sender is currently joined in this snapshot."""
        member = self.content("m.room.member", user_id)
        return member is not None and member.get("membership") == "join"

    def may_post(self, user_id: str) -> bool | None:
        """Whether the room's power levels permit this sender to post."""
        # Without power levels everyone is at level 0, which may post; room version 12 creators are never listed.
        power_levels = self.content("m.room.power_levels")
        if power_levels is None:
            return None
        required = send_power_level(power_levels, self.message_type())
        return None if required is None else user_power_level(power_levels, user_id, self.creators()) >= required


@dataclass(frozen=True, slots=True)
class _StateRead:
    """A read of a room's state that the questions asked while it is recent share."""

    started_at: float
    result: asyncio.Future[_RoomState | None]

    def reusable(self, now: float) -> bool:
        """Return whether it is still in flight, or read the state less than a few seconds ago."""
        if not self.result.done():
            return True
        if self.result.cancelled() or self.result.exception() is not None:
            return False
        state = self.result.result()
        return state is not None and not state.strict_filtered and now - self.started_at < _STATE_REUSE_SECONDS


async def _no_private_assistant(_room_id: str, _owner_user_id: str, _expected_assistant: str | None) -> None:
    """A room reader without the runtime's discovery check has no verified personal destination."""


async def _no_personal_record(_room_id: str) -> bool:
    return False


@dataclass(frozen=True, slots=True)
class CallRoom:
    """The rooms calls are in, as their MindRoom accounts see them; while not ready nothing can be told or posted."""

    ready: Callable[[str], bool]
    """Whether the runtime's accounts can read and post in a room now."""
    reader: Callable[[str], nio.AsyncClient | None]
    """The client that reads a room, its steward's; None for a room no account is in."""
    poster: Callable[[str], nio.AsyncClient | None]
    """The client that posts a room's call messages, its poster's; None for a room no account is in."""
    retitle: Callable[[str, str, str, str], None]
    """Have the room's poster title a thread again now.

    Given the room, the thread's root, and the event ID and body of the message the poster just sent there.
    """
    monotonic: Callable[[], float] = time.monotonic
    """A clock that never jumps, which times how long one read of a room's state is reused."""
    private_assistant: Callable[[str, str, str | None], Awaitable[str | None]] = _no_private_assistant
    has_personal_record: Callable[[str], Awaitable[bool]] = _no_personal_record
    pending_posters: Callable[[str], Iterable[str]] | None = None
    _reads: dict[str, _StateRead] = field(default_factory=dict, init=False, repr=False, compare=False)

    def poster_joined(self, room_id: str) -> bool | None:
        """Return whether an account that posts call messages is joined to the room; None while not ready."""
        return self.poster(room_id) is not None if self.ready(room_id) else None

    async def external_room(self, room_id: str, user_id: str, *, viewer_id: str | None = None) -> ExternalRoom | None:
        """Read fresh external eligibility, including an optional viewer, without the native cache."""
        if not self.ready(room_id) or (client := self.reader(room_id)) is None:
            return None  # Local reader absence does not establish the recorder's membership.
        state = await _read_state(client, room_id, external=True)
        if state is None or not state.joined(client.user_id):
            return None
        joined = state.joined(user_id)
        personal = joined and (
            (PERSONAL_ROOM_OWNERSHIP_EVENT, "") in state.events or await self.has_personal_record(room_id)
        )
        if not self.ready(room_id) or self.reader(room_id) is not client:
            return None
        poster_power = None
        # Check power only after the local election agrees with fresh membership and precedence.
        if (
            (poster := self.poster(room_id)) is not None
            and state.joined(poster.user_id)
            and (
                personal
                or self.pending_posters is None
                or not any(state.joined(user) for user in self.pending_posters(poster.user_id))
            )
        ):
            poster_power = state.may_post(poster.user_id)
        return ExternalRoom(
            joined=joined,
            may_post=state.may_post(user_id),
            poster_may_post=poster_power,
            encrypted=state.message_type() == "m.room.encrypted",
            personal=personal,
            viewer_joined=viewer_id is not None and state.joined(viewer_id),
        )

    async def is_member(self, room_id: str, user_id: str) -> bool | None:
        """Return whether the person is joined to the room; nobody is a member of a room no account is in."""
        joined, _ = await self._membership(room_id, user_id, include_names=False)
        return joined

    async def membership_with_hints(self, room_id: str, user_id: str) -> tuple[bool | None, NameLookup | None]:
        """Authorize using one snapshot; return a joined-only name lookup from that same read when eligible."""
        return await self._membership(room_id, user_id, include_names=True)

    async def _membership(
        self,
        room_id: str,
        user_id: str,
        *,
        include_names: bool,
    ) -> tuple[bool | None, NameLookup | None]:
        if not self.ready(room_id):
            return None, None
        client = self.reader(room_id)
        if client is None:
            return False, None
        state = await self._state(client, room_id)
        if state is None:
            return None, None
        if not state.joined(user_id):
            return False, None
        return True, await self._hint_lookup(client, room_id, user_id, state) if include_names else None

    async def _hint_lookup(
        self,
        client: nio.AsyncClient,
        room_id: str,
        user_id: str,
        state: _RoomState,
    ) -> NameLookup | None:
        if not state.hints_verified or state.message_type() == "m.room.encrypted":
            return None
        try:
            personal = (PERSONAL_ROOM_OWNERSHIP_EVENT, "") in state.events or await self.has_personal_record(room_id)
        except CallRefusedError:
            return None  # Uncertain privacy classification must not block transcription or disclose names.
        synced = client.rooms.get(room_id)
        if not self.ready(room_id) or self.reader(room_id) is not client or (synced is not None and synced.encrypted):
            return None

        def name_for(participant: str) -> str | None:
            if (personal and participant != user_id) or not state.joined(participant):
                return None
            return _display_name(state.content("m.room.member", participant))

        return name_for

    async def may_post(self, room_id: str, user_id: str) -> bool | None:
        """Return whether the person may send the room's message event type, or None when the levels are unreadable."""
        if not self.ready(room_id):
            return None
        client = self.reader(room_id)
        if client is None:
            return False
        state = await self._state(client, room_id)
        return None if state is None else state.may_post(user_id)

    async def poster_may_post(self, room_id: str) -> bool | None:
        """Return whether the room's power levels let its poster send messages; no poster may not."""
        if not self.ready(room_id):
            return None
        client = self.poster(room_id)
        return False if client is None else await self.may_post(room_id, client.user_id)

    async def display_names(self, room_id: str, user_ids: Collection[str]) -> Mapping[str, str | None] | None:
        """Return each person's display name from their membership in the room, None for someone without one.

        None when the room cannot be read, such as while not ready or in a room no account is in.
        """
        client = self.reader(room_id) if self.ready(room_id) else None
        if client is None:
            return None
        state = await self._state(client, room_id)
        if state is None:
            return None
        return {user_id: _display_name(state.content("m.room.member", user_id)) for user_id in user_ids}

    async def post_row(
        self,
        room_id: str,
        call_id: str,
        *,
        source_kind: CallSource = "native",
        app_name: str | None = None,
        validate_send: Callable[[], Awaitable[None]] | None = None,
    ) -> str | None:
        """Post the call's row."""
        external = source_kind == "external"
        body = external_call_title(app_name) if external else _ROW_BODY
        content = _row_content(body, {"call_id": call_id, **_capture_content(source_kind, app_name)})
        return await self._post(
            room_id,
            content,
            transaction_id=f"mindroom-call-{call_id}-row",
            operation="call_row",
            validate_send=validate_send,
        )

    async def edit_row(
        self,
        row: EndedRow,
        *,
        validate_send: Callable[[], Awaitable[None]] | None = None,
    ) -> str | None:
        """Edit the row to give the call's end and length, and in its second edit where the transcript message is.

        Each edit has its own transaction.
        """
        call: dict[str, object] = {
            "call_id": row.call_id,
            "ended_at": iso_time(row.ended_at),
            "duration_seconds": row.duration_seconds,
            **_capture_content(row.source_kind, row.app_name),
        }
        if row.transcript_event_id is not None:
            call["transcript_event_id"] = row.transcript_event_id
        content = _row_content(row.body, call)
        return await self._post(
            row.room_id,
            build_edit_event_content(event_id=row.row_event_id, new_content=content, new_text=row.body),
            transaction_id=f"mindroom-call-{row.call_id}-row-{row.edit}",
            operation="call_row_edit",
            validate_send=validate_send,
        )

    async def post_transcript(
        self,
        message: TranscriptMessage,
        *,
        validate_send: Callable[[], Awaitable[None]] | None = None,
    ) -> str | None:
        """Post the call's message in its row's thread, holding the notes, the transcript and the call's ID.

        A transcript too big for one event is uploaded as a sidecar first, and the message waits while that upload
        fails: sent cut short under the call's transaction, the message could never be replaced by the full one.
        Mentions in the notes ping nobody.
        """
        transcript = message.transcript
        body = _without_mentions(message.body)
        formatted_body = None
        if transcript.source_kind == "external" and transcript.turns:
            # History and later assistant replies read plain text, not the card's structured turns.
            # The card renders the turns separately from the formatted notes.
            formatted_body = markdown_to_html(body)
            body += "\n\nTranscript (Others are unidentified, not the recorder):\n"
            body += _without_mentions(transcript.speaker_lines())
        content = build_message_content(
            body,
            formatted_body=formatted_body,
            thread_event_id=message.row_event_id,
            latest_thread_event_id=message.row_event_id,
            extra_content={
                "msgtype": "m.notice",
                "m.mentions": {},
                SKIP_MENTIONS_KEY: True,
                CALL_TRANSCRIPT_CONTENT_KEY: {
                    "duration_seconds": transcript.duration_seconds,
                    **_capture_content(transcript.source_kind, transcript.app_name),
                    "turns": [
                        {
                            "sender": turn.sender,
                            "text": turn.text,
                            **({"speaker": "others"} if turn.speaker == "others" else {}),
                            **({"remote_speaker": turn.remote_speaker} if turn.remote_speaker is not None else {}),
                            **({"offset_seconds": turn.offset_seconds} if turn.offset_seconds is not None else {}),
                        }
                        for turn in transcript.turns
                    ],
                },
                _CALL_NOTES_CONTENT_KEY: {"call_id": message.call_id},
            },
        )
        return await self._post(
            message.room_id,
            content,
            transaction_id=f"mindroom-call-{message.call_id}-transcript",
            operation="call_transcript",
            sidecar_required=True,
            validate_send=validate_send,
        )

    def title_thread(self, message: TranscriptMessage, event_id: str) -> None:
        """Have the poster retitle the row's thread from the message ``event_id`` it just posted there.

        This runs in the background, as after an agent's replies, and leaves a title someone pinned in place.
        """
        self.retitle(message.room_id, message.row_event_id, event_id, _without_mentions(message.body))

    async def _state(self, client: nio.AsyncClient, room_id: str) -> _RoomState | None:
        """Return the room's state from one read shared by everyone asking while it is recent; None if unreadable.

        A read in flight is joined rather than repeated, and a failed one is never reused. Waiting never cancels the
        read, so a caller that goes away leaves it running for the others.
        """
        now = self.monotonic()
        for stale in [room for room, read in self._reads.items() if not read.reusable(now)]:
            del self._reads[stale]
        read = self._reads.get(room_id)
        if read is None:
            result = asyncio.ensure_future(_read_state(client, room_id))
            read = self._reads[room_id] = _StateRead(now, result)

            def forget_completed(_: asyncio.Future[_RoomState | None]) -> None:
                # Also retrieve failures after the last waiter has gone away.
                if not read.reusable(self.monotonic()) and self._reads.get(room_id) is read:
                    del self._reads[room_id]

            result.add_done_callback(forget_completed)
        await asyncio.wait([read.result])
        return read.result.result()

    async def _post(
        self,
        room_id: str,
        content: dict[str, Any],
        *,
        transaction_id: str,
        operation: str,
        sidecar_required: bool = False,
        validate_send: Callable[[], Awaitable[None]] | None = None,
    ) -> str | None:
        """Send one message through the room poster's client while ready; return its event ID, None if not sent.

        It is a transaction derived from its call, so the same poster sending it again never posts a second one.
        It goes out only if that client is still the room's poster's, checked last before the send, after any upload:
        once call transcripts are off or the poster stopped, a message being prepared is not sent.
        """
        client = self.poster(room_id) if self.ready(room_id) else None
        if client is None:
            return None
        try:
            delivered = await send_message_result(
                client,
                room_id,
                content,
                provenance=UNRESTRICTED_OUTPUT,
                operation=operation,
                transaction_id=transaction_id,
                write_allowed=lambda: self.ready(room_id) and self.poster(room_id) is client,
                sidecar_required=sidecar_required,
                validate_send=validate_send,
            )
        except _MATRIX_ERRORS as error:
            logger.warning("call_transcript_post_failed", room_id=room_id, operation=operation, error=str(error))
            return None
        return None if delivered is None else delivered.event_id


def _capture_content(source_kind: CallSource, app_name: str | None) -> dict[str, object]:
    return {"source": "external", "app_name": app_name} if source_kind == "external" else {}


def _row_content(body: str, call: dict[str, object]) -> dict[str, Any]:
    """Return a row's content: a notice naming its call that starts no agent reply and mentions nobody."""
    return {"msgtype": "m.notice", "body": body, CALL_CONTENT_KEY: call, "m.mentions": {}, SKIP_MENTIONS_KEY: True}


async def _read_state(client: nio.AsyncClient, room_id: str, *, external: bool = False) -> _RoomState | None:
    """Read call-related room state; return None if the homeserver does not answer in time or state is unreadable."""
    try:
        async with asyncio.timeout(_STATE_READ_TIMEOUT_SECONDS):
            response = await read_filtered_room_state(client, room_id, _CALL_STATE_TYPES)
        if external and isinstance(response, nio.RoomGetStateResponse):
            return _external_state(response, room_id, _CALL_STATE_TYPES)
    except (*_MATRIX_ERRORS, HTTPException) as error:
        logger.warning("call_transcript_room_state_unreadable", room_id=room_id, error=str(error))
        return None
    if not isinstance(response, nio.RoomGetStateResponse):
        logger.warning("call_transcript_room_state_unreadable", room_id=room_id, error=str(response))
        return None
    events = {
        (event_type, state_key): event
        for event in response.events
        if isinstance(event_type := event.get("type"), str) and isinstance(state_key := event.get("state_key"), str)
    }
    # Do not change native admission when the state is usable for authorization but not for disclosure.
    state = _RoomState(events, strict_filtered=getattr(response, "is_strict_filtered_state", False) is True)
    if not state.joined(client.user_id) or len(events) != len(response.events):
        return state  # A departed reader can get an old snapshot, even while its local sync still shows the room.
    try:
        verified_room_state_events(response, room_id, _CALL_STATE_TYPES, "Participant state is unavailable.")
    except HTTPException:
        return state
    return replace(state, hints_verified=True)


def _external_state(
    response: nio.RoomGetStateResponse,
    room_id: str,
    types: Collection[str],
) -> _RoomState | None:
    indexed = indexed_external_room_state(response, room_id, types, _EXTERNAL_STATE_UNAVAILABLE)
    version, _ = verified_create(indexed.get(("m.room.create", "")), _EXTERNAL_STATE_UNAVAILABLE)
    state = _RoomState(indexed, strict_filtered=True)  # External reads are never cached.
    levels = state.content("m.room.power_levels")
    return state if levels is not None and valid_power_levels(levels, room_version=version) else None


def _display_name(member: Mapping[str, object] | None) -> str | None:
    name = member.get("displayname") if member is not None else None
    return name if isinstance(name, str) and name.strip() else None


def _without_mentions(text: str) -> str:
    """Return ``text`` with a zero-width space after each ``@`` that starts a word, so no Matrix ID or ``@room`` pings.

    An ``@`` inside a word, as in an email address, cannot start a mention and stays as it is.
    """
    return _MENTION_START.sub("@\u200b", text)
