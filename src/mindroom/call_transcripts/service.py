"""How a call between people runs: who is in it and may act on it, Pause, speech, how it ends, its row and message.

All Matrix and network work goes through what the service is given: the room side (MindRoom's view of the room),
the transcriber and the notes writer. The store runs in a worker thread. A call with an agent is read live from the
agent's own transcript, through the agent's view of its room.
"""

from __future__ import annotations

import asyncio
import math
import sqlite3
import time
from collections import deque
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Literal, Protocol

from mindroom.ai_policy import retained_destination
from mindroom.background_tasks import create_background_task, run_coroutine_until_complete
from mindroom.call_transcripts import access
from mindroom.call_transcripts.access import CallRefusedError
from mindroom.call_transcripts.diarization import REMOTE_PASS_SECONDS, RemoteClip
from mindroom.call_transcripts.external_access import ExternalAccess, ExternalRoomReader
from mindroom.call_transcripts.hints import participant_prompt
from mindroom.call_transcripts.ogg_opus import InvalidOggOpusError, OggOpusTooLongError, ogg_opus_seconds
from mindroom.call_transcripts.remote_speech import RemoteSpeech
from mindroom.call_transcripts.segments import MAX_REMOTE_SPEAKER, validated_segments
from mindroom.call_transcripts.store import StoredLine
from mindroom.logging_config import get_logger
from mindroom.voice.wav import WavError, wav_seconds

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Collection, Iterable, Mapping, Sequence

    from mindroom.call_transcripts.hints import NameLookup
    from mindroom.call_transcripts.segments import SpeechResult
    from mindroom.call_transcripts.store import CallSource, CallTranscriptStore, RowEdit, SpeakerRole, StoredCall
    from mindroom.config.main import Config

__all__ = [
    "MAX_SPEECH_BYTES",
    "AgentCallRoom",
    "Call",
    "CallTranscript",
    "CallTranscriptService",
    "EndedRow",
    "LiveCall",
    "TranscriptMessage",
    "call_minutes",
    "external_call_title",
    "iso_time",
]

logger = get_logger(__name__)

# The longest stretch of speech accepted. MindRoom Chat's speech finder cuts longer talk into stretches of at most 30
# seconds, so a stretch never holds more than 30 seconds of speech before it is sent. Speech-to-text takes much
# longer audio (OpenAI's transcription API takes files up to 25 MB, about 13 minutes of the audio Chat sends), so
# Chat's cut is the limit that binds.
_MAX_SPEECH_SECONDS = 30.0
# The largest stretch accepted, in bytes: 30 seconds of the 16 kHz 16-bit mono audio Chat sends is 960,044 bytes.
MAX_SPEECH_BYTES = 1_000_000
# The most stretches one person sends in a minute. Chat's speech finder rates 96 ms frames, and a stretch holds at
# least 4 frames of speech and the 14 quiet frames that end it, 1.73 seconds in all, so one person talking without a
# break records at most 35 stretches a minute. Chat sends them one at a time, each once the last is transcribed, so
# stretches that queued behind a slow speech-to-text arrive as fast as it answers once it recovers, and Chat retries
# a refused one only once. 240, about seven times that, lets such a queue drain at four a second while still stopping
# a client that sends without end.
_SPEECH_PER_MINUTE = 240
_SPEECH_WINDOW_SECONDS = 60.0
_PRESENCE_SECONDS = 60.0
_CHECK_SECONDS = 15.0
# How long after a call's end its stretches are still taken, and its message waits. Chat gives up on an upload 30
# seconds after it began, its one retry included, so a stretch it began sending before the end arrives by then or never.
_TRANSCRIPT_DELAY_SECONDS = 30.0
# How long a call's Matrix writes wait, after one could not be made, before they are tried again.
_RETRY_SECONDS = 60.0
_NOTES_ATTEMPTS = 2
_SPEAKING_RETRY_AFTER_SECONDS = 3
# How long a person's upload slot is held at most once its audio has arrived. Chat gives up on an upload 30 seconds
# after it began, its one retry included, and then sends the next stretch, so a slot held longer would refuse that
# stretch and its retry, losing it, for a stretch Chat no longer waits on. The slow stretch is still transcribed and
# written. A slot whose audio is still arriving stays held, so nobody has more than one upload's audio arriving at once.
_UPLOAD_SLOT_SECONDS = 25.0
_TRANSCRIBE_TIMEOUT_SECONDS = 60.0
# Notes not written in this long count as failed notes, so a model that never answers holds up no other call for long.
_NOTES_TIMEOUT_SECONDS = 90.0
_MIN_TICK_SECONDS = 1.0
_FORGET_AFTER_SECONDS = 3600.0
# A transcript message still not posted this long after its call ended is given up, and the call's lines deleted; its
# row is no longer posted or edited, and the call is forgotten.
_GIVE_UP_AFTER_SECONDS = 86_400.0

_NOT_IN_CALL = "You are not in this call; join it first."
_RESERVED_REMOTE_NAMES = frozenset({"others", *(f"speaker {label}" for label in range(1, MAX_REMOTE_SPEAKER + 1))})


@dataclass(eq=False, slots=True)
class _UploadSlot:
    """A pending upload; on external calls the source is not known until its form arrives."""

    taken_at: float
    speaker_role: SpeakerRole | None = "self"
    sent: bool = False
    """Whether all of the stretch's audio has arrived."""


@dataclass(frozen=True, slots=True)
class Call:
    """A call, as clients are shown it."""

    id: str
    room_id: str
    row_event_id: str | None
    """The notice the room's poster posts in the room for the call; None until it is up."""
    started_at: float
    ended_at: float | None
    """None while the call is live."""
    members: tuple[str, ...]
    """The people whose apps are in the call now."""
    paused_by: str | None
    """Who paused transcription, None while it is not paused."""
    source_kind: CallSource = "native"
    app_name: str | None = None


@dataclass(frozen=True, slots=True)
class LiveCall:
    """A room's live call, its lines (all, or those after a given one), and the display names of everyone in either."""

    call: Call | None
    lines: tuple[StoredLine, ...]
    names: Mapping[str, str | None]


@dataclass(frozen=True, slots=True)
class _Turn:
    """A run of speech under one attribution in a finished call."""

    sender: str
    text: str
    speaker: Literal["self", "others"] = "self"
    offset_seconds: int | None = None
    remote_speaker: int | None = None


@dataclass(frozen=True, slots=True)
class CallTranscript:
    """A finished call's speech: its turns in order, how long it lasted, and its speakers' display names."""

    call_id: str
    room_id: str
    duration_seconds: int
    turns: tuple[_Turn, ...]
    names: Mapping[str, str | None]
    source_kind: CallSource = "native"
    app_name: str | None = None

    def speaker_lines(self) -> str:
        """Format each turn on one line for the notes model and the plain Matrix body."""
        lines = []
        for turn in self.turns:
            label = " ".join((self.names.get(turn.sender) or turn.sender).split())
            if turn.speaker == "others":
                label = "Others" if turn.remote_speaker is None else f"Speaker {turn.remote_speaker}"
            elif self.source_kind == "external" and label.casefold() in _RESERVED_REMOTE_NAMES:
                label = turn.sender  # Keep the reserved remote labels unambiguous.
            lines.append(f"{label}: {' '.join(turn.text.split())}")
        return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class TranscriptMessage:
    """The single message an ended call leaves in its row's thread, with the notes, or a one-line summary, as its body."""

    room_id: str
    call_id: str
    row_event_id: str
    body: str
    transcript: CallTranscript


@dataclass(frozen=True, slots=True)
class EndedRow:
    """The ended call's row as an edit makes it: the call's length, then also where its transcript message is."""

    room_id: str
    call_id: str
    row_event_id: str
    body: str
    ended_at: float
    duration_seconds: int
    transcript_event_id: str | None
    source_kind: CallSource = "native"
    app_name: str | None = None

    @property
    def edit(self) -> RowEdit:
        """Which of the row's two edits this is: ``ended``, then ``transcript`` once it links the transcript message."""
        return "ended" if self.transcript_event_id is None else "transcript"


class _RoomReader(Protocol):
    """Who is in a room and their display names, as a bot in it reads them."""

    async def is_member(self, room_id: str, user_id: str) -> bool | None:
        """Return whether ``user_id`` is joined to the room, None when the bot cannot tell."""
        ...

    async def display_names(self, room_id: str, user_ids: Collection[str]) -> Mapping[str, str | None] | None:
        """Return each person's display name in the room, None for someone without one; None when it cannot tell."""
        ...


class _CallRoom(_RoomReader, ExternalRoomReader, Protocol):
    """MindRoom's side of the rooms calls are in: each is read through its steward and posted to through its poster."""

    async def membership_with_hints(self, room_id: str, user_id: str) -> tuple[bool | None, NameLookup | None]:
        """Check joined membership and optionally return a verified display-name lookup from that read."""
        ...

    def poster_joined(self, room_id: str) -> bool | None:
        """Return whether an account that posts call messages is joined to the room, None while not ready."""
        ...

    async def may_post(self, room_id: str, user_id: str) -> bool | None:
        """Return whether ``user_id`` may post messages in the room by its power levels, None when it cannot tell."""
        ...

    async def poster_may_post(self, room_id: str) -> bool | None:
        """Return whether the room's poster may post messages by its power levels, None when it cannot tell."""
        ...

    async def post_row(
        self,
        room_id: str,
        call_id: str,
        *,
        source_kind: CallSource = "native",
        app_name: str | None = None,
        validate_send: Callable[[], Awaitable[None]] | None = None,
    ) -> str | None:
        """Post the notice that stands for the call in the room; return its event ID, None when nothing went out."""
        ...

    async def post_transcript(
        self,
        message: TranscriptMessage,
        *,
        validate_send: Callable[[], Awaitable[None]] | None = None,
    ) -> str | None:
        """Post the call's message in its row's thread; return its event ID, None when nothing went out."""
        ...

    async def edit_row(
        self,
        row: EndedRow,
        *,
        validate_send: Callable[[], Awaitable[None]] | None = None,
    ) -> str | None:
        """Replace the row's text with the ended call's; return the edit's event ID, None when nothing went out."""
        ...

    def title_thread(self, message: TranscriptMessage, event_id: str) -> None:
        """Have the row's thread retitled from the message ``event_id``, in the background."""
        ...


class _AgentCall(Protocol):
    """A call between one person and an agent, in progress, as the agent's call manager keeps it."""

    @property
    def id(self) -> str:
        """Names this call; a new call, or the same call rejoined after its media dropped, has a new one."""
        ...

    @property
    def started_at(self) -> float:
        """When the agent could first hear the caller, in seconds since the epoch."""
        ...

    @property
    def caller_id(self) -> str:
        """The person who called the agent."""
        ...

    @property
    def agent_id(self) -> str:
        """The agent's Matrix user ID."""
        ...

    @property
    def agent_display_name(self) -> str:
        """The agent's display name as configured."""
        ...

    @property
    def spoken(self) -> Sequence[tuple[str, str, float]]:
        """What was said so far, in the order it was heard: the speaker's user ID, the text, and when it began."""
        ...


@dataclass(frozen=True, slots=True)
class AgentCallRoom:
    """A room an agent answers calls in, read through that agent, with its call there while it is in one."""

    room_id: str
    room: _RoomReader
    """The room as the agent reads it, so it can be read without call transcripts."""
    call: _AgentCall | None

    async def live(self, user_id: str, *, after: str | None = None) -> LiveCall:
        """Return the agent call as a live call between its caller and the agent, with its lines and their names.

        Only a member of the room may read it, refused as for a call between people, and only its caller sees the
        call: other members could not tell they were heard, so for them the room has none. Its lines are what each
        of them said, those after the line ``after`` if it is one of this call's, and all of them otherwise.
        """
        if not await _is_room_member(self.room, self.room_id, user_id):
            raise CallRefusedError(code="not-found", message=access.NOT_IN_ROOM)
        call = self.call
        if call is None or call.caller_id != user_id:
            return LiveCall(call=None, lines=(), names={})
        heard = next((n for n in range(len(call.spoken), 0, -1) if after == f"{call.id}:{n}"), 0)
        lines = tuple(
            StoredLine(
                id=f"{call.id}:{position}",
                call_id=call.id,
                user_id=speaker,
                said_at=said_at,
                # How long each stretch lasted is not known.
                seconds=0.0,
                kind="speech",
                text=text,
                reason=None,
            )
            for position, (speaker, text, said_at) in enumerate(call.spoken[heard:], start=heard + 1)
        )
        names = await self.room.display_names(self.room_id, {call.caller_id})
        view = Call(
            id=call.id,
            room_id=self.room_id,
            row_event_id=None,
            started_at=call.started_at,
            ended_at=None,
            members=(call.caller_id, call.agent_id),
            paused_by=None,
        )
        return LiveCall(
            call=view,
            lines=lines,
            names={
                call.caller_id: None if names is None else names.get(call.caller_id),
                call.agent_id: call.agent_display_name,
            },
        )


class _Transcriber(Protocol):
    """Speech-to-text for one stretch of a call, recording the usage it causes."""

    async def transcribe(
        self,
        audio: bytes,
        *,
        config: Config,
        call_id: str,
        user_id: str,
        seconds: float,
        mime_type: str = "audio/wav",
        prompt: str | None = None,
        word_times: bool = False,
    ) -> SpeechResult | None:
        """Return what was said in ``audio``, None when it could not be transcribed."""
        ...


class _NotesWriter(Protocol):
    """The operator's notes model."""

    def writes_notes(self) -> bool:
        """Return whether a notes model is set, so notes will be written."""
        ...

    async def write_notes(self, transcript: CallTranscript) -> str | None:
        """Return the call's notes in Markdown, None when no notes model is set; raise when they cannot be written."""
        ...


class CallTranscriptService:
    """Calls between people in rooms while they run, and the message each one leaves after it ends."""

    def __init__(
        self,
        store: CallTranscriptStore,
        room: _CallRoom,
        transcriber: _Transcriber,
        notes: _NotesWriter,
        *,
        config_provider: Callable[[], Config],
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._store = store
        self._room = room
        self._external = ExternalAccess(room, fresh=self._fresh, revoke=self._revoke_external)
        self._transcriber = transcriber
        self._notes = notes
        self._config_provider = config_provider
        self._clock = clock
        self._started_at = clock()
        """When this MindRoom began serving calls, for native restart grace."""
        self._room_locks: dict[str, asyncio.Lock] = {}
        self._uploading: dict[str, list[_UploadSlot]] = {}
        """A person's pending uploads and transcription slots, one per known speaker role."""
        self._speaking: list[str] = []
        """The call of each stretch let in and not yet written."""
        self._recent_speech: dict[str, deque[float]] = {}
        self._settling: dict[str, asyncio.Task[None]] = {}
        """Each call's one task making its Matrix writes, by call, so no call's writes wait for another's."""
        self._written_notes: dict[str, str] = {}
        self._remote_speech = RemoteSpeech()
        self._remote_speaker_passes: set[asyncio.Task[None]] = set()

    def accepts_ogg_opus(self) -> bool:
        """Whether the operator has enabled Ogg/Opus for the currently configured STT endpoint."""
        return self._config_provider().calls.transcripts.ogg_opus_uploads

    async def destination(self, room_id: str, user_id: str) -> bool:
        """Verify one explicit recording destination without admitting a call; return whether it is personal."""
        return await self._external.verify(room_id, user_id) is not None

    async def join(
        self,
        room_id: str,
        user_id: str,
        *,
        source_kind: CallSource = "native",
        app_name: str | None = None,
        personal_only: bool = False,
    ) -> Call:
        """Join or renew a native call, or start an external call only when the room has no active call.

        Only coming in checks that the user may post in the room.
        """
        live = await asyncio.to_thread(self._store.live_call, room_id) if source_kind == "native" else None
        check_in = live if live is not None and live.source_kind == "native" else None
        assert not personal_only or source_kind == "external"
        assistant = None
        if source_kind == "external":
            assistant = await self._external.verify(room_id, user_id, personal_only=personal_only)
            may_post = True  # External admission has already checked both writers.
        else:
            await self._require_member(room_id, user_id, access.NOT_IN_ROOM, call=check_in)
            may_post = await self._room.may_post(room_id, user_id)
        async with self._room_lock(room_id):
            now = self._clock()
            live = await asyncio.to_thread(self._store.live_call, room_id)
            present = {} if live is None else await self._present(live, now)
            if live is not None and not present:
                # Its last app dropped out, so it ended then, though no check has noticed yet: this join starts another.
                self._settle(await self._end(live), now)
            elif live is not None and (source_kind == "external" or live.source_kind == "external"):
                raise CallRefusedError(code="call-in-progress", message="Another call is already in progress here.")
            if user_id not in present:
                access.require_poster(may_post)
            call, started = await asyncio.to_thread(
                self._store.ensure_live_call,
                room_id,
                at=now,
                source_kind=source_kind,
                app_name=app_name,
                owner_user_id=user_id if source_kind == "external" else None,
                private_assistant_user_id=assistant,
            )
            await asyncio.to_thread(self._store.record_presence, call.id, user_id, at=now)
            if started:
                if source_kind == "external":
                    self.configure_remote_speakers(self._config_provider())
                    self._remote_speech.begin(call.id, now)
                logger.info("call_transcript_call_started", room_id=room_id, call_id=call.id)
            self._settle(call, now)
            return _call_view(call, await self._present(call, now))

    async def heartbeat_external(self, room_id: str, user_id: str, call_id: str) -> Call:
        """Renew only this room's live external call while its recorder is still present."""
        call = await asyncio.to_thread(self._store.live_call, room_id)
        if (
            call is None
            or call.id != call_id
            or call.source_kind != "external"
            or call.owner_user_id != user_id
            or user_id not in await self._present(call, self._clock())
        ):
            raise CallRefusedError(code="not-found", message=access.NO_SUCH_CALL)
        await self._external.require(call)
        async with self._room_lock(room_id):
            now = self._clock()
            call = await self._fresh(call_id)
            if call.ended_at is None:
                present = await self._present(call, now)
                if user_id in present:
                    await asyncio.to_thread(self._store.record_presence, call.id, user_id, at=now)
                    self._settle(call, now)
                    return _call_view(call, present)
            raise CallRefusedError(code="not-found", message=access.NO_SUCH_CALL)

    async def leave(self, call_id: str, user_id: str) -> None:
        """Take the person's app out of the call now; when it was the last one in, the call ends.

        A leave from an app that is not in the call changes nothing. Someone who is no longer in the room is taken out,
        then told the call does not exist, as anyone outside the room is. A leave never counts as a check-in: refused
        while the room cannot be read, the person drops out a minute after their app last checked in.
        """
        call = await self._fresh(call_id)
        if call.private_assistant_user_id is not None and call.owner_user_id != user_id:
            raise CallRefusedError(code="not-found", message=access.NO_SUCH_CALL)
        member = await _is_room_member(self._room, call.room_id, user_id)
        if call.source_kind == "native" or call.owner_user_id == user_id:
            await self._leave(call, user_id)
        if not member:
            raise CallRefusedError(code="not-found", message=access.NO_SUCH_CALL)

    async def pause(self, call_id: str, user_id: str, *, paused: bool) -> Call:
        """Pause or resume transcription for everyone in the call; only someone in the call can do either."""
        call, _ = await self._call_for(call_id, user_id)
        async with self._room_lock(call.room_id):
            call = await self._fresh(call_id)
            if call.ended_at is not None:
                raise CallRefusedError(code="forbidden", message="This call has ended.")
            now = self._clock()
            members = await self._present(call, now)
            if user_id not in members:
                raise CallRefusedError(code="forbidden", message=_NOT_IN_CALL)
            await asyncio.to_thread(self._store.set_pause, call.id, user_id if paused else None, at=now)
            return _call_view(await self._fresh(call_id), members)

    async def speech(
        self,
        call_id: str,
        user_id: str,
        *,
        audio: bytes,
        started_at: float,
        speaker_role: SpeakerRole = "self",
    ) -> StoredLine | None:
        """Transcribe one stretch, acknowledging its first persisted line or its gap if speech-to-text fails.

        A stretch speech-to-text heard no words in adds nothing, and returns None. The audio is never written to disk.
        A stretch said before its call ended is still taken for the 30 seconds after the end; one said while
        transcription was paused never is.
        """
        # Keep the upload's opt-ins and STT settings together across awaits.
        config = self._config_provider()
        settings = config.calls.transcripts
        call, name_for = await self._call_for(
            call_id,
            user_id,
            include_names=settings.participant_name_hints,
        )
        if speaker_role == "remote" and call.source_kind != "external":
            raise CallRefusedError(code="invalid", message="Remote speech is only accepted on external calls.")
        seconds, mime_type = _speech_format(audio, allow_ogg=settings.ogg_opus_uploads)
        async with self._room_lock(call.room_id):
            call = await self._fresh(call_id)
            now = self._clock()
            # A stretch has ended by the time it arrives, and none of the call's was said before the call began.
            said_at = max(call.started_at, min(started_at, now - seconds))
            present = await self._admit(call, user_id, said_at=said_at, seconds=seconds, now=now)
            prompt = None
            if name_for is not None:
                # Restart grace keeps a call recoverable without making expired check-ins eligible for disclosure.
                active = frozenset(
                    user for user, checked_in_at in present.items() if now - checked_in_at <= _PRESENCE_SECONDS
                )
                prompt = participant_prompt(user_id, active, name_for)
            self.configure_remote_speakers(self._config_provider())
            word_times = speaker_role == "remote" and self._remote_speech.collects(call.id, now)
            self._speaking.append(call.id)
        try:
            result = await self._transcribe(
                audio,
                config=config,
                call_id=call.id,
                user_id=user_id,
                seconds=seconds,
                mime_type=mime_type,
                prompt=prompt,
                word_times=word_times,
            )
            if result is not None and result.text == "":
                # Speech-to-text heard no words: nothing is missing from the transcript, so there is no gap either.
                return None
            segments = (
                validated_segments(result, seconds=seconds)
                if result is not None and speaker_role == "remote" and call.source_kind == "external"
                else ()
            )
            async with self._room_lock(call.room_id):
                if result is None:
                    logger.warning("call_transcript_stretch_not_transcribed", call_id=call.id, seconds=seconds)
                    write = asyncio.to_thread(
                        self._store.add_gap,
                        call.id,
                        user_id=user_id,
                        said_at=said_at,
                        seconds=seconds,
                        reason="not-transcribed",
                        speaker_role=speaker_role,
                    )
                elif segments:
                    write = asyncio.to_thread(
                        self._store.add_remote_segments,
                        call.id,
                        user_id=user_id,
                        said_at=said_at,
                        segments=segments,
                    )
                else:
                    write = asyncio.to_thread(
                        self._store.add_speech,
                        call.id,
                        user_id=user_id,
                        said_at=said_at,
                        seconds=seconds,
                        text=result.text,
                        speaker_role=speaker_role,
                    )
                line = await run_coroutine_until_complete(write)
                if word_times and line is not None and result is not None and not segments:
                    self.configure_remote_speakers(self._config_provider())
                    self._remote_speech.retain(RemoteClip(line, audio, result.words), self._clock())
        finally:
            # In flight through the whole commit, even if the upload request is cancelled during the write.
            self._speaking.remove(call.id)
        if line is None:
            raise CallRefusedError(code="forbidden", message=access.TOO_LATE)
        return line

    async def reserve_upload(self, call_id: str, user_id: str) -> _UploadSlot:
        """Check call access and bound concurrent form reads before accepting any audio bytes."""
        call, _ = await self._call_for(call_id, user_id)
        now = self._clock()
        await self._require_in_call(call, user_id, now)
        slots = self._uploading.setdefault(user_id, [])
        slots[:] = [slot for slot in slots if _upload_held(slot, now)]
        if call.source_kind == "external":
            # The source may be after the audio in the form. Allow two bounded reads, then enforce one per role.
            if sum(not slot.sent for slot in slots) >= 2:
                raise _upload_busy()
            slot = _UploadSlot(taken_at=now, speaker_role=None)
        else:
            if any(slot.speaker_role == "self" for slot in slots):
                raise _upload_busy()
            slot = _UploadSlot(taken_at=now)
        slots.append(slot)
        return slot

    def upload_received(self, user_id: str, slot: _UploadSlot, speaker_role: SpeakerRole) -> None:
        """Take the external stretch's role slot once its form is read; a native stretch already holds self."""
        if slot.speaker_role is None:
            now = self._clock()
            if any(
                other.speaker_role == speaker_role and _upload_held(other, now) for other in self._uploading[user_id]
            ):
                raise _upload_busy()
            slot.speaker_role = speaker_role
        slot.sent = True

    def release_upload(self, user_id: str, slot: _UploadSlot) -> None:
        """Give back the person's slot without freeing any taken since."""
        slots = self._uploading.get(user_id)
        if slots is not None and slot in slots:
            slots.remove(slot)
            if not slots:
                del self._uploading[user_id]

    async def live(
        self,
        room_id: str,
        user_id: str,
        *,
        after: str | None = None,
        agent_room: AgentCallRoom | None = None,
    ) -> LiveCall:
        """Return the room's live call with its lines, those added after the line ``after`` if given, and names.

        Only a member of the room may read it. A room without a live call between people that an agent answers calls
        in, ``agent_room``, answers with the agent's call instead.
        """
        call = await asyncio.to_thread(self._store.live_call, room_id)
        if call is None and agent_room is not None:
            return await agent_room.live(user_id, after=after)
        viewer_id = None
        if call is not None and call.source_kind == "external":
            viewer_id = None if call.owner_user_id == user_id else user_id
            if viewer_id is None:
                call = await self._external.require(call)
            elif call.private_assistant_user_id is not None:
                raise CallRefusedError(code="not-found", message=access.NO_SUCH_CALL)
        else:
            await self._require_member(room_id, user_id, access.NOT_IN_ROOM)
        if call is None or call.ended_at is not None:
            return LiveCall(call=None, lines=(), names={})
        view = _call_view(call, await self._present(call, self._clock()))
        lines = tuple(await asyncio.to_thread(self._store.lines, call.id, after=after))
        people = {*view.members, *(line.user_id for line in lines)}
        if view.paused_by is not None:
            people.add(view.paused_by)
        names = await self._room.display_names(room_id, people)
        if viewer_id is None:
            fresh = await self._external.require_unrevoked(call)
            if fresh.ended_at is not None:
                return LiveCall(call=None, lines=(), names={})
        elif (await self._external.require(call, viewer_id=viewer_id)).ended_at is not None:
            return LiveCall(call=None, lines=(), names={})
        return LiveCall(call=view, lines=lines, names=dict.fromkeys(people) if names is None else names)

    async def tick(self) -> float:
        """Check every call in the store, reading and writing nothing in Matrix, and start the Matrix writes calls owe.

        Ends live calls nobody is in, gives up transcript messages that can no longer be posted, forgets finished
        calls, and starts each call's writes in its one task, so no slow write holds up another call or the next check.
        Returns the seconds to wait before the next tick: at most 15, less when a transcript message falls due sooner.
        """
        self.configure_remote_speakers(self._config_provider())
        self._remote_speech.expire(self._clock())
        due: list[float] = []
        for call in await asyncio.to_thread(self._store.calls):
            try:
                checked = await self._check(call)
            except Exception:
                logger.exception("call_transcript_check_failed", room_id=call.room_id, call_id=call.id)
                continue
            if checked is not None and (falls_due := self._falls_due_at(checked)) is not None:
                due.append(falls_due)
        now = self._clock()
        await self._forget_finished_calls(now)
        self._forget_quiet_speakers(now)
        return min(_CHECK_SECONDS, max(_MIN_TICK_SECONDS, min(due, default=math.inf) - now))

    async def tick_while_off(self) -> None:
        """Hold the store to the one-day limit while call transcripts are off, reading and writing nothing in Matrix.

        A live call not heard from for a day ends when it last was, and a message not posted a day after its call's end
        is given up, deleting the call's lines; finished calls are forgotten. Nothing else changes, so calls carry on
        once call transcripts are back on. A call that cannot be checked is logged, and the others still are.
        """
        self.configure_remote_speakers(None)
        for call in await asyncio.to_thread(self._store.calls):
            try:
                await self._check_while_off(call)
            except Exception:
                logger.exception("call_transcript_check_failed", room_id=call.room_id, call_id=call.id)
        await self._forget_finished_calls(self._clock())

    async def _check_while_off(self, call: StoredCall) -> None:
        async with self._room_lock(call.room_id):
            now = self._clock()
            fresh = await asyncio.to_thread(self._store.call, call.id)
            if fresh is None:
                return
            if fresh.ended_at is None and now - await self._last_heard(fresh) >= _GIVE_UP_AFTER_SECONDS:
                fresh = await self._end(fresh)
            if _past_a_day(fresh, now):
                await self._finish(fresh, given_up="not-posted-for-a-day")

    async def _forget_finished_calls(self, now: float) -> None:
        await asyncio.to_thread(
            self._store.forget_finished_calls,
            before=now - _FORGET_AFTER_SECONDS,
            ended_before=now - _GIVE_UP_AFTER_SECONDS,
        )

    def configure_remote_speakers(self, config: Config | None) -> None:
        """Invalidate stale optional attempts on config changes or unbind, without cancelling ordinary settlement."""
        if self._remote_speech.configure(config) and self._remote_speaker_passes:
            for task in self._remote_speaker_passes:
                task.cancel()
            # An in-flight pass can itself observe the new config before it would next suspend.
            if asyncio.current_task() in self._remote_speaker_passes:
                raise asyncio.CancelledError

    def cancel_writes(self) -> None:
        """Cancel the calls' Matrix writes in progress at once: each is made after the next start, and posted once."""
        self.configure_remote_speakers(None)
        for task in self._settling.values():
            task.cancel()

    async def stop(self) -> None:
        """Cancel the calls' Matrix writes in progress and wait for them to stop."""
        tasks = list(self._settling.values())
        self.cancel_writes()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def _check(self, call: StoredCall) -> StoredCall | None:
        """End the call if nobody is in it, give up its message if it can no longer be posted, start its Matrix writes.

        Returns the call as it is then, None if it is gone.
        """
        while True:
            async with self._room_lock(call.room_id):
                now = self._clock()
                fresh = await asyncio.to_thread(self._store.call, call.id)
                if fresh is None:
                    return None
                if fresh.ended_at is None:
                    fresh = await self._end_if_empty(fresh, now)
                reason = self._lost_cause(fresh, now)
                task = self._settling.get(fresh.id) if reason is not None or _past_a_day(fresh, now) else None
                if task is None:
                    if reason is not None:
                        await self._finish(fresh, given_up=reason)
                        fresh = await self._fresh(fresh.id)
                    self._settle(fresh, now)
                    return fresh
                task.cancel()
            # Stop the write before giving up, but let any accepted revocation take the lock while it drains.
            await asyncio.gather(task, return_exceptions=True)

    def _lost_cause(self, call: StoredCall, now: float) -> str | None:
        """Return why the ended call's pending message can no longer be posted, None if it still can be."""
        if call.ended_at is None or call.transcript_done_at is not None:
            return None
        if _past_a_day(call, now):
            return "not-posted-for-a-day"
        # External access revokes only from verified room evidence, not a partly running fleet.
        if (
            call.source_kind == "native"
            and self._transcript_due(call, now)
            and self._room.poster_joined(call.room_id) is False
        ):
            return "no-agent-in-room"
        return None

    def _falls_due_at(self, call: StoredCall) -> float | None:
        """Return when the call's pending message is next due for a tick to start it, None if no tick needs to."""
        if (
            call.ended_at is None
            or call.transcript_done_at is not None
            or call.id in self._settling
            or self._room.poster_joined(call.room_id) is not True
        ):
            return None
        return max(call.ended_at + _TRANSCRIPT_DELAY_SECONDS, call.retry_at or 0.0)

    async def _end_if_empty(self, call: StoredCall, now: float) -> StoredCall:
        """End a live call nobody is in, under the room's lock: its pause ends, and its message falls due 30 seconds later.

        It ended when an app in it last checked in or left, never before it started: not when that is noticed, which
        may be hours later after MindRoom was down. Returns the call as it is then.
        """
        if await self._present(call, now):
            return call
        return await self._end(call)

    async def _end(self, call: StoredCall) -> StoredCall:
        """End a live call when it was last heard from; return it ended."""
        ended_at = await self._last_heard(call)
        # Fail closed for audio: the transaction can commit even if its await is cancelled.
        self._remote_speech.end(call.id, ended_at)
        await asyncio.to_thread(self._store.end_call, call.id, at=ended_at)
        logger.info("call_transcript_call_ended", room_id=call.room_id, call_id=call.id)
        return await self._fresh(call.id)

    async def _last_heard(self, call: StoredCall) -> float:
        """Return when an app in the call last checked in or left, never before the call started."""
        presence = await asyncio.to_thread(self._store.presence, call.id)
        return max([call.started_at, *(app.present_at for app in presence.values())])

    async def _present(self, call: StoredCall, now: float) -> dict[str, float]:
        """Return check-in times for apps in the call: checked in within 60 seconds and not left since.

        Native apps get a full minute after service startup; external calls keep their persisted deadline.
        """
        presence = await asyncio.to_thread(self._store.presence, call.id)
        native_grace = call.source_kind == "native" and now - self._started_at <= _PRESENCE_SECONDS
        return {
            user_id: app.present_at
            for user_id, app in presence.items()
            if not app.left and (native_grace or now - app.present_at <= _PRESENCE_SECONDS)
        }

    async def _admit(
        self,
        call: StoredCall,
        user_id: str,
        *,
        said_at: float,
        seconds: float,
        now: float,
    ) -> dict[str, float]:
        """Refuse a stretch the call does not take; otherwise count it against the person's limits.

        Runs under the room's lock. Return the live check-ins observed at admission (empty for ended calls).
        """
        present = await self._require_in_call(call, user_id, now, said_at=said_at)
        if call.ended_at is None and call.paused_since is not None:
            raise CallRefusedError(code="paused", message="Transcription is paused.")
        if call.ended_at is not None and said_at >= call.ended_at:
            raise CallRefusedError(code="forbidden", message="That was said after the call ended.")
        # The external recorder owns both capture and pause; transport delay is not speech.
        # Native participants can have clocks behind the person who paused the call.
        audio_end = said_at + seconds
        if await asyncio.to_thread(
            self._store.overlaps_pause,
            call.id,
            start=said_at,
            end=audio_end if call.source_kind == "external" else max(now, audio_end),
        ):
            raise CallRefusedError(code="paused", message="That was said while transcription was paused.")
        self._count_speech(user_id, now)
        return present

    async def _require_in_call(
        self,
        call: StoredCall,
        user_id: str,
        now: float,
        *,
        said_at: float | None = None,
    ) -> dict[str, float]:
        """Take speech from someone whose app is in the live call, or was in the ended call, for 30 seconds after its end.

        From someone who left the ended call before it ended, only a stretch ``said_at`` before they left. The
        transcript message is begun no sooner, so a retry of its post sends just what the first attempt did.
        """
        if call.ended_at is None:
            present = await self._present(call, now)
            if user_id not in present:
                raise CallRefusedError(code="forbidden", message=_NOT_IN_CALL)
            return present
        if call.transcript_done_at is not None or now >= call.ended_at + _TRANSCRIPT_DELAY_SECONDS:
            raise CallRefusedError(code="forbidden", message=access.TOO_LATE)
        if (app := (await asyncio.to_thread(self._store.presence, call.id)).get(user_id)) is None:
            raise CallRefusedError(code="forbidden", message="You were not in this call.")
        if said_at is not None and app.left and said_at >= app.present_at:
            raise CallRefusedError(code="forbidden", message="That was said after you left the call.")
        return {}

    def _count_speech(self, user_id: str, now: float) -> None:
        """Refuse a person's stretch past their 240 a minute; otherwise count it."""
        recent = self._recent_speech.setdefault(user_id, deque())
        while recent and recent[0] <= now - _SPEECH_WINDOW_SECONDS:
            recent.popleft()
        if len(recent) >= _SPEECH_PER_MINUTE:
            raise CallRefusedError(
                code="too-many-requests",
                message=f"You sent {_SPEECH_PER_MINUTE} stretches of speech in the last minute.",
                retry_after=max(1, math.ceil(recent[0] + _SPEECH_WINDOW_SECONDS - now)),
            )
        recent.append(now)

    async def _transcribe(
        self,
        audio: bytes,
        *,
        config: Config,
        call_id: str,
        user_id: str,
        seconds: float,
        mime_type: str,
        prompt: str | None = None,
        word_times: bool = False,
    ) -> SpeechResult | None:
        """Transcribe a stretch, giving up after 60 seconds so a stuck speech service cannot hold back the call."""
        try:
            async with asyncio.timeout(_TRANSCRIBE_TIMEOUT_SECONDS):
                # The route stays pinned, but the STT policy check must use permissions in force at send time.
                if (live := self._config_provider()) is not config:
                    stt = retained_destination(config.voice.stt, live.voice.stt)
                    voice = config.voice.model_copy(update={"stt": stt})
                    config = config.model_copy(update={"ai_policy": live.ai_policy, "voice": voice})
                return await self._transcriber.transcribe(
                    audio,
                    config=config,
                    call_id=call_id,
                    user_id=user_id,
                    seconds=seconds,
                    mime_type=mime_type,
                    prompt=prompt,
                    word_times=word_times,
                )
        except TimeoutError:
            logger.warning("call_transcript_transcription_timed_out", call_id=call_id, seconds=seconds)
            return None

    def _forget_quiet_speakers(self, now: float) -> None:
        """Drop the speech counts of people who sent nothing for a minute."""
        quiet_since = now - _SPEECH_WINDOW_SECONDS
        for user_id in [user_id for user_id, recent in self._recent_speech.items() if recent[-1] <= quiet_since]:
            del self._recent_speech[user_id]

    def _settle(self, call: StoredCall, now: float) -> None:
        """Start the call's Matrix writes in a task of its own, unless none are owed, can be made now, or one is running."""
        if call.id not in self._settling and self._can_settle(call, now):
            task = create_background_task(self._settle_now(call.id), name="call_transcript_settle")
            self._settling[call.id] = task
            # Once done, even cancelled before it first ran, so the call's writes can start again.
            task.add_done_callback(lambda _: self._settling.pop(call.id, None))

    def _can_settle(self, call: StoredCall, now: float) -> bool:
        """Return whether the room's poster can make Matrix writes the call owes now: its row, its due message, a row edit.

        Nothing is owed a day after the call's end, and nothing is tried while the writes wait after a failure.
        """
        if (
            call.privacy_revoked
            or self._room.poster_joined(call.room_id) is not True
            or (call.retry_at is not None and call.retry_at > now)
            or _past_a_day(call, now)
        ):
            return False
        return call.row_event_id is None or self._transcript_due(call, now) or _owed_row_edit(call, now) is not None

    async def _settle_now(self, call_id: str) -> None:
        """Make the call's Matrix writes one at a time, in order.

        Post the row first, then the end edit and transcript, followed by the edit linking the transcript.
        For external calls, do not hold the due transcript for an end edit. Retry with the same transactions.
        """
        call: StoredCall | None = None
        attempt_at: float | None = None
        try:
            while (call := await asyncio.to_thread(self._store.call, call_id)) is not None:
                attempt_at = self._clock()
                if not self._can_settle(call, attempt_at):
                    return
                await self._settle_step(call, attempt_at)
        except CallRefusedError as refusal:
            self._remote_speech.discard(call_id)
            assert call is not None
            if refusal.code == "unavailable":
                await self._postpone(call, reason="external-destination-unavailable", attempt_at=attempt_at)
            else:
                self._written_notes.pop(call_id, None)
        except Exception:
            self._remote_speech.discard(call_id)
            logger.exception("call_transcript_write_failed", call_id=call_id)
            if call is not None:
                await self._postpone(call, reason="error", attempt_at=attempt_at)

    async def _settle_step(self, call: StoredCall, attempt_at: float) -> None:
        """Make the first Matrix write the call owes, or hold its writes a minute if it cannot be made.

        External writes recheck eligibility at send. For native calls, a poster who may not post gives up a due
        message before notes or upload, and holds the other writes.
        """
        if call.source_kind == "native" and await self._room.poster_may_post(call.room_id) is False:
            if self._transcript_due(call, self._clock()):
                await self._finish(call, given_up="poster-may-not-post")
            else:
                await self._postpone(call, reason="poster-may-not-post")
        elif call.row_event_id is None:
            event_id = await self._room.post_row(
                call.room_id,
                call.id,
                source_kind=call.source_kind,
                app_name=call.app_name,
                validate_send=self._external.send_check(call),
            )
            if event_id is None:
                await self._postpone(call, reason="row-not-posted")
            else:
                await asyncio.to_thread(self._store.set_row_event_id, call.id, event_id)
        elif (row := _owed_row_edit(call, attempt_at)) is not None:
            if await self._room.edit_row(row, validate_send=self._external.send_check(call)) is None:
                await self._postpone(call, reason="row-not-edited", attempt_at=attempt_at)
            else:
                await asyncio.to_thread(self._store.record_row_edit, call.id, row.edit)
        else:
            await self._post_transcript(call)

    def _transcript_due(self, call: StoredCall, now: float) -> bool:
        """Return whether the ended call's message is due: 30 seconds after the end, with none of its speech in flight."""
        return (
            call.ended_at is not None
            and call.transcript_done_at is None
            and now >= call.ended_at + _TRANSCRIPT_DELAY_SECONDS
            and call.id not in self._speaking
        )

    async def _post_transcript(self, call: StoredCall) -> None:
        """Post the ended call's one message in its row's thread, with notes while they can be had, or hold it a minute.

        A call in which people spoke but none of it could be transcribed posts a message that says so, without turns.
        """
        assert call.ended_at is not None
        assert call.row_event_id is not None
        # Due and read under the room's lock, so every stretch let in before then has its line written first.
        async with self._room_lock(call.room_id):
            if not self._transcript_due(call, self._clock()):
                return
            lines = await asyncio.to_thread(self._store.lines, call.id)
        external = call.source_kind == "external"
        if external:
            lines = await self._with_remote_speakers(call, lines)
        duration = round(call.ended_at - call.started_at)
        turns = _turns(lines, started_at=call.started_at if external else None, duration=duration)
        if not turns and all(line.reason != "not-transcribed" for line in lines):
            await self._finish(call)
            return
        notes = self._written_notes.get(call.id)
        writes_notes = (
            bool(turns) and notes is None and call.notes_failures < _NOTES_ATTEMPTS and self._notes.writes_notes()
        )
        speakers = {turn.sender for turn in turns if turn.speaker == "self"}
        names = (
            await self._room.display_names(call.room_id, speakers) if speakers and (writes_notes or external) else {}
        )
        # Notes wait for display names; the plain transcript can fall back to the sender ID.
        if writes_notes:
            await self._external.require_unrevoked(call)
            if names is None:
                await self._postpone(call, reason="names-unreadable")
                return
        transcript = CallTranscript(
            call_id=call.id,
            room_id=call.room_id,
            duration_seconds=duration,
            turns=turns,
            names=names or {},
            source_kind=call.source_kind,
            app_name=call.app_name,
        )
        if writes_notes:
            try:
                async with asyncio.timeout(_NOTES_TIMEOUT_SECONDS):
                    notes = await self._notes.write_notes(transcript)
            except Exception:
                logger.exception("call_transcript_notes_failed", room_id=call.room_id, call_id=call.id)
                await asyncio.to_thread(self._store.count_failed_notes, call.id)
                if call.notes_failures + 1 < _NOTES_ATTEMPTS:
                    await self._postpone(call, reason="notes-failed")
                    return
            if notes is not None:
                self._written_notes[call.id] = notes
        message = TranscriptMessage(
            room_id=call.room_id,
            call_id=call.id,
            row_event_id=call.row_event_id,
            body=notes if notes is not None else _summary(transcript),
            transcript=transcript,
        )
        await self._post_message(call, message, with_notes=notes is not None)

    async def _with_remote_speakers(self, call: StoredCall, lines: list[StoredLine]) -> list[StoredLine]:
        """Authorize external settlement, scoping lifecycle cancellation to the optional pre-notes attempt."""
        self.configure_remote_speakers(self._config_provider())
        if not self._remote_speech.collects(call.id, self._clock()):
            await self._external.require(call)
            return lines
        # Cover both Matrix checks, not just inference: invalidation is not a failed write.
        owner = asyncio.current_task()
        assert owner is not None
        self._remote_speaker_passes.add(owner)
        try:
            return await self._run_remote_speaker_pass(call, lines)
        finally:
            self._remote_speaker_passes.discard(owner)

    async def _run_remote_speaker_pass(self, call: StoredCall, lines: list[StoredLine]) -> list[StoredLine]:
        """Authorize external settlement, with a bounded optional speaker pass outside the room lock."""
        assert call.ended_at is not None
        loop = asyncio.get_running_loop()
        deadline = loop.time() + REMOTE_PASS_SECONDS
        splits = None
        try:
            await self._external.require(call, deadline=deadline)
            async with asyncio.timeout_at(deadline):
                # A config published during preflight invalidates the old capture before infer can consume it.
                self.configure_remote_speakers(self._config_provider())
                splits = await self._remote_speech.infer(call.id, lines, self._clock)
            if splits is None:
                return lines  # No inference ran; the preflight already authorized ordinary publication.
        except TimeoutError:
            pass
        except CallRefusedError as refusal:
            if refusal.code != "unavailable":
                raise
        finally:
            self._remote_speech.discard(call.id)

        # The ordinary pre-notes authorization also rechecks the audience after inference, even on fallback.
        await self._external.require(call)
        if not splits or loop.time() >= deadline:
            return lines
        try:
            async with asyncio.timeout_at(deadline) as budget, self._room_lock(call.room_id):
                self.configure_remote_speakers(self._config_provider())
                fresh = await self._external.require_unrevoked(call)
                if not self._transcript_due(fresh, self._clock()) or _past_a_day(fresh, self._clock()):
                    return lines
                # The bounded transaction owns its deadline once started, so a successful commit always supplies
                # the lines used for the first send. Lifecycle cancellation still drains it without sending.
                store_deadline = time.monotonic() + (deadline - loop.time())
                budget.reschedule(None)
                updated = await run_coroutine_until_complete(
                    asyncio.to_thread(
                        self._store.replace_remote_speech,
                        call.id,
                        ended_at=call.ended_at,
                        originals=lines,
                        splits=splits,
                        deadline=store_deadline,
                    ),
                )
                return lines if updated is None else updated
        except TimeoutError:
            pass
        except sqlite3.Error:
            logger.warning("call_remote_speaker_write_failed")
        return lines

    async def _post_message(self, call: StoredCall, message: TranscriptMessage, *, with_notes: bool) -> None:
        """Post the call's message and finish it, or hold it a minute; notes then title the row's thread."""
        if _past_a_day(call, self._clock()):
            return  # A tick gives the message up.

        await self._external.require_unrevoked(call)
        validate_send = self._external.send_check(call, transcript=True)
        if validate_send is not None:
            # Notes can outlast eligibility; check before Matrix can prepare a media sidecar.
            await validate_send()
        event_id = await self._room.post_transcript(message, validate_send=validate_send)
        if event_id is None:
            await self._postpone(call, reason="transcript-not-posted")
            return
        turns = len(message.transcript.turns)
        # An external capture's diagnostic is not a saved transcript, but sending it still completes the call.
        linked_event_id = event_id if turns or call.source_kind == "native" else None
        await self._finish(call, event_id=linked_event_id, with_notes=with_notes, turns=turns)
        if with_notes and call.private_assistant_user_id is None:
            await self._external.require_unrevoked(call)
            # The notes say what the call was about; until then the thread is titled by its row: "Call ended".
            self._room.title_thread(message, event_id)

    async def _postpone(self, call: StoredCall, *, reason: str, attempt_at: float | None = None) -> None:
        """Hold a failed write a minute, but do not let an early external end edit delay the transcript."""
        until = self._clock() + _RETRY_SECONDS
        if (
            call.source_kind == "external"
            and call.row_event_id is not None
            and call.transcript_done_at is None
            and call.ended_at is not None
            and attempt_at is not None
            and attempt_at < (due := call.ended_at + _TRANSCRIPT_DELAY_SECONDS)
        ):
            until = min(until, due)
        await asyncio.to_thread(self._store.postpone, call.id, until=until)
        logger.warning("call_transcript_postponed", room_id=call.room_id, call_id=call.id, reason=reason)

    async def _finish(
        self,
        call: StoredCall,
        *,
        event_id: str | None = None,
        given_up: str | None = None,
        revoke_privacy: bool = False,
        **details: object,
    ) -> None:
        """Finish the ended call's transcript message, deleting its lines, and log it once with how long people spoke.

        ``event_id`` is the transcript linked from the row, if any; ``given_up`` explains a delivery abandoned.
        Once begun it is completed, its log included, though its task is cancelled meanwhile.
        """
        self._remote_speech.discard(call.id)

        async def finish() -> None:
            speech_seconds = await asyncio.to_thread(
                self._store.finish_transcript,
                call.id,
                at=self._clock(),
                event_id=event_id,
                revoke_privacy=revoke_privacy,
            )
            self._written_notes.pop(call.id, None)
            if speech_seconds is None:
                return
            fields = {"room_id": call.room_id, "call_id": call.id, "speech_seconds": speech_seconds, **details}
            if given_up is None:
                logger.info("call_transcript_finished", event_id=event_id, **fields)
            else:
                logger.warning("call_transcript_given_up", reason=given_up, **fields)

        await run_coroutine_until_complete(finish())

    async def _revoke_external(self, call: StoredCall) -> None:
        """Finish a revoked capture durably under the room lock, even after Stop."""
        # Once loss of access is confirmed, recording that decision is no longer optional.
        if (owner := asyncio.current_task()) is not None:
            self._remote_speaker_passes.discard(owner)

        async def revoke() -> None:
            async with self._room_lock(call.room_id):
                await self._finish(call, given_up="external-destination-changed", revoke_privacy=True)

        await run_coroutine_until_complete(revoke())

    async def _call_for(
        self,
        call_id: str,
        user_id: str,
        *,
        include_names: bool = False,
    ) -> tuple[StoredCall, NameLookup | None]:
        """Return the authorized call, taking the destination only from the call itself."""
        call = await self._fresh(call_id)
        name_for = None
        if call.source_kind == "native":
            name_for = await self._require_member(
                call.room_id,
                user_id,
                access.NO_SUCH_CALL,
                call=call,
                include_names=include_names and call.ended_at is None,
            )
        elif user_id == call.owner_user_id:
            call = await self._external.require(call)
            await self._check_in(call, user_id)
        else:
            if call.private_assistant_user_id is not None:
                raise CallRefusedError(code="not-found", message=access.NO_SUCH_CALL)
            await self._require_member(call.room_id, user_id, access.NO_SUCH_CALL)
            raise CallRefusedError(code="forbidden", message=_NOT_IN_CALL)
        return call, name_for

    async def _fresh(self, call_id: str) -> StoredCall:
        call = await asyncio.to_thread(self._store.call, call_id)
        if call is None:
            raise CallRefusedError(code="not-found", message=access.NO_SUCH_CALL)
        return call

    async def _require_member(
        self,
        room_id: str,
        user_id: str,
        not_found: str,
        *,
        call: StoredCall | None = None,
        include_names: bool = False,
    ) -> NameLookup | None:
        """Refuse someone not joined to the room (``not-found``), or anyone while the room cannot be checked.

        Someone whose app is in the live ``call`` is checked in first, so a room that cannot be read for a while, as
        while a bot restarts or the homeserver is down, never counts them out; once it can be read, someone no
        longer joined to it leaves the call.
        """
        in_call = call is not None and await self._check_in(call, user_id)
        name_for = None
        if include_names:
            joined, name_for = await self._room.membership_with_hints(room_id, user_id)
            if joined is None:
                raise CallRefusedError(code="unavailable", message=access.UNREADABLE)
        else:
            joined = await _is_room_member(self._room, room_id, user_id)
        if not joined:
            if call is not None and in_call:
                await self._leave(call, user_id)
            raise CallRefusedError(code="not-found", message=not_found)
        return name_for

    async def _check_in(self, call: StoredCall, user_id: str) -> bool:
        """Record a check-in from someone whose app is in the live call; return whether it is."""
        async with self._room_lock(call.room_id):
            fresh = await asyncio.to_thread(self._store.call, call.id)
            now = self._clock()
            if fresh is None or fresh.ended_at is not None or user_id not in await self._present(fresh, now):
                return False
            await asyncio.to_thread(self._store.record_presence, call.id, user_id, at=now)
            return True

    async def _leave(self, call: StoredCall, user_id: str) -> None:
        """Take the person's app out of a live call at once; the last one out ends it.

        An app not in the call, never or no longer, records no leave, so a late one cannot move the call's end. An
        ending edits the row at once, in the call's own task.
        """
        async with self._room_lock(call.room_id):
            call = await self._fresh(call.id)
            if call.ended_at is not None:
                return
            now = self._clock()
            if user_id in await self._present(call, now):
                await asyncio.to_thread(self._store.record_presence, call.id, user_id, at=now, left=True)
            self._settle(await self._end_if_empty(call, now), now)

    def _room_lock(self, room_id: str) -> asyncio.Lock:
        return self._room_locks.setdefault(room_id, asyncio.Lock())


async def _is_room_member(room: _RoomReader, room_id: str, user_id: str) -> bool:
    """Return whether the person is joined to the room, refusing anyone while the room cannot be checked."""
    member = await room.is_member(room_id, user_id)
    if member is None:
        raise CallRefusedError(code="unavailable", message=access.UNREADABLE)
    return member


def _speech_format(audio: bytes, *, allow_ogg: bool) -> tuple[float, str]:
    """Validate the bytes and return their playable duration and canonical MIME, ignoring multipart claims."""
    if len(audio) > MAX_SPEECH_BYTES:
        raise CallRefusedError(code="too-large", message=f"The audio is larger than {MAX_SPEECH_BYTES:,} bytes.")
    too_long = f"The audio is longer than {_MAX_SPEECH_SECONDS:g} seconds."
    try:
        if audio.startswith(b"OggS"):
            seconds = ogg_opus_seconds(audio)
            if not allow_ogg:
                raise CallRefusedError(code="unsupported-audio", message="Ogg/Opus uploads are disabled. Send WAV.")
            return seconds, "audio/ogg"
        seconds = wav_seconds(audio)
    except OggOpusTooLongError as error:
        raise CallRefusedError(code="too-large", message=too_long) from error
    except (WavError, InvalidOggOpusError) as error:
        raise CallRefusedError(code="invalid", message=str(error)) from error
    if seconds > _MAX_SPEECH_SECONDS:
        raise CallRefusedError(code="too-large", message=too_long)
    return seconds, "audio/wav"


def _past_a_day(call: StoredCall, now: float) -> bool:
    """Return whether the call ended a day or more ago, after which none of its Matrix writes is made."""
    return call.ended_at is not None and now - call.ended_at >= _GIVE_UP_AFTER_SECONDS


def _call_view(call: StoredCall, members: Iterable[str]) -> Call:
    return Call(
        id=call.id,
        room_id=call.room_id,
        row_event_id=call.row_event_id,
        started_at=call.started_at,
        ended_at=call.ended_at,
        members=tuple(sorted(members)),
        paused_by=call.paused_by,
        source_kind=call.source_kind,
        app_name=call.app_name,
    )


def _upload_held(slot: _UploadSlot, now: float) -> bool:
    return not slot.sent or now - slot.taken_at < _UPLOAD_SLOT_SECONDS


def _upload_busy() -> CallRefusedError:
    return CallRefusedError(
        code="too-many-requests",
        message="Your previous stretch of speech is still being sent.",
        retry_after=_SPEAKING_RETRY_AFTER_SECONDS,
    )


def _turns(lines: Sequence[StoredLine], *, started_at: float | None, duration: int) -> tuple[_Turn, ...]:
    """Return speech in runs of the same sender, role, and remote speaker label; gaps break a run.

    Lines are taken in the order they were said, ties in the order they were added.
    """
    turns: list[_Turn] = []
    previous: tuple[str, SpeakerRole, int | None] | None = None
    for line in sorted(lines, key=lambda line: line.said_at):
        if line.kind != "speech" or line.text is None:
            previous = None
            continue
        key = (line.user_id, line.speaker_role, line.remote_speaker)
        if previous == key:
            turns[-1] = replace(turns[-1], text=f"{turns[-1].text} {line.text}")
        else:
            turns.append(
                _Turn(
                    sender=line.user_id,
                    text=line.text,
                    speaker="others" if line.speaker_role == "remote" else "self",
                    offset_seconds=None
                    if started_at is None
                    else min(duration, max(0, int(line.said_at - started_at))),
                    remote_speaker=line.remote_speaker,
                ),
            )
        previous = key
    return tuple(turns)


def _summary(transcript: CallTranscript) -> str:
    """Return the message's body without notes: the call's length, and that nothing could be transcribed if so."""
    title = "External call" if transcript.source_kind == "external" else "Call"
    summary = f"{title} · {call_minutes(transcript.duration_seconds)} min"
    return summary if transcript.turns else f"{summary}. Nothing could be transcribed."


def external_call_title(app_name: str | None) -> str:
    """Name an external call without requiring an app name."""
    return f"Call in {app_name}" if app_name else "External call"


def call_minutes(duration_seconds: int) -> int:
    """Return a call's length in whole minutes, at least one, as its row, its message and its notes say it."""
    return max(1, round(duration_seconds / 60))


def _owed_row_edit(call: StoredCall, now: float) -> EndedRow | None:
    """Return the next edit, yielding to pending external speech once its settlement window opens."""
    if call.ended_at is None or call.row_event_id is None or call.row_edit == "transcript":
        return None
    if (
        call.source_kind == "external"
        and call.transcript_done_at is None
        and now >= (call.ended_at + _TRANSCRIPT_DELAY_SECONDS)
    ):
        return None
    duration_seconds = round(call.ended_at - call.started_at)
    title = external_call_title(call.app_name) if call.source_kind == "external" else "Call ended"
    row = EndedRow(
        room_id=call.room_id,
        call_id=call.id,
        row_event_id=call.row_event_id,
        body=f"{title} · {call_minutes(duration_seconds)} min",
        ended_at=call.ended_at,
        duration_seconds=duration_seconds,
        transcript_event_id=call.transcript_event_id,
        source_kind=call.source_kind,
        app_name=call.app_name,
    )
    return None if row.edit == call.row_edit else row


def iso_time(seconds: float) -> str:
    """Return a time in seconds since the epoch as ISO 8601 in UTC, to the millisecond, as clients read calls' times."""
    return datetime.fromtimestamp(seconds, UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")
