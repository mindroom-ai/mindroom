"""Tests for the rules of a call between people, with fakes for the room, the transcriber and the notes writer."""

from __future__ import annotations

import asyncio
import io
import threading
import time
import wave
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, cast

import pytest
from structlog.testing import capture_logs

from mindroom.call_transcripts import service as service_module
from mindroom.call_transcripts.access import CallRefusedError, ExternalRoom
from mindroom.call_transcripts.notes import ModelNotesWriter
from mindroom.call_transcripts.segments import SpeechResult, SpeechSegment
from mindroom.call_transcripts.service import (
    AgentCallRoom,
    Call,
    CallTranscript,
    CallTranscriptService,
    EndedRow,
    LiveCall,
    TranscriptMessage,
    _Turn,
)
from mindroom.call_transcripts.store import CallTranscriptStore
from mindroom.config.main import Config
from tests.runtime_fixture_helpers import test_runtime_paths

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Collection
    from pathlib import Path

    from mindroom.call_transcripts.hints import NameLookup
    from mindroom.call_transcripts.store import CallSource, StoredLine

ROOM = "!room:example.org"
OTHER_ROOM = "!other:example.org"
THIRD_ROOM = "!third:example.org"
ANN = "@ann:example.org"
BOB = "@bob:example.org"
CAROL = "@carol:example.org"
OUTSIDER = "@eve:example.org"
AGENT = "@mindroom_helper:example.org"
START = 1_000.0
# How long after a call's end its stretches are still taken and its message waits.
DELAY = 30


def _wav(seconds: float = 2.0, *, rate: int = 16_000) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(rate)
        writer.writeframes(b"\x00" * (int(seconds * rate) * 2))
    return buffer.getvalue()


class FakeClock:
    """Seconds since the epoch that only move when a test moves them."""

    def __init__(self) -> None:
        self.now = START

    def __call__(self) -> float:
        """Return the current time."""
        return self.now

    def advance(self, seconds: float) -> None:
        """Move time forward."""
        self.now += seconds


@dataclass
class FakeRoom:
    """The router's view of the rooms: who is in them, who may post, and what it posted."""

    members: set[str] = field(default_factory=lambda: {ANN, BOB, CAROL})
    posters: set[str] = field(default_factory=lambda: {ANN, BOB, CAROL})
    names: dict[str, str] = field(default_factory=lambda: {ANN: "Ann", BOB: "Bob"})
    readable: bool = True
    personal_assistant: str = AGENT
    known_personal: bool = False
    pending_invite: bool = False
    encrypted: bool = False
    ready: bool = True
    router_in_room: bool = True
    router_posts: bool = True  # While False, the homeserver refuses the router's rows, edits and messages.
    failed_transcript_posts: int = 0
    lost_row_answers: int = 0
    failing_edits: bool = False
    crashing_edits: int = 0
    crashing_rooms: set[str] = field(default_factory=set)
    on_read: Callable[[], None] | None = None
    gated_rooms: set[str] | None = None  # The rooms whose row posts and edits wait for their gates; all while None.
    row_gate: asyncio.Event | None = None
    row_started: asyncio.Event = field(default_factory=asyncio.Event)
    row_attempts: int = 0
    rows: list[tuple[str, str]] = field(default_factory=list)
    names_gate: asyncio.Event | None = None
    names_started: asyncio.Event = field(default_factory=asyncio.Event)
    transcript_gate: asyncio.Event | None = None
    transcript_answer_gate: asyncio.Event | None = None
    transcript_sent: asyncio.Event = field(default_factory=asyncio.Event)
    transcript_started: asyncio.Event = field(default_factory=asyncio.Event)
    transcripts: list[TranscriptMessage] = field(default_factory=list)
    edit_gate: asyncio.Event | None = None
    edit_started: asyncio.Event = field(default_factory=asyncio.Event)
    row_edits: list[EndedRow] = field(default_factory=list)
    titled: list[tuple[TranscriptMessage, str]] = field(default_factory=list)

    def _read(self) -> None:
        if self.on_read is not None:
            self.on_read()

    def poster_joined(self, room_id: str) -> bool | None:
        """Answer from ``router_in_room`` while the router is ready."""
        del room_id
        return self.router_in_room if self.ready else None

    async def is_member(self, room_id: str, user_id: str) -> bool | None:
        """Answer from ``members``, or not at all while the room is unreadable."""
        del room_id
        return user_id in self.members if self.readable else None

    async def membership_with_hints(self, room_id: str, user_id: str) -> tuple[bool | None, None]:
        """The fake can authorize uploads but has no verified name evidence."""
        return await self.is_member(room_id, user_id), None

    async def may_post(self, room_id: str, user_id: str) -> bool | None:
        """Answer from ``posters``, or not at all while the room is unreadable."""
        del room_id
        self._read()
        return user_id in self.posters if self.readable else None

    async def private_assistant(
        self,
        room_id: str,
        owner_user_id: str,
        _expected_assistant: str | None,
        /,
    ) -> str | None:
        """Recognize only the intact personal pair; unreadable rooms are not evidence of drift."""
        if not self.readable:
            raise CallRefusedError(code="unavailable", message="Private room unavailable.")
        return (
            self.personal_assistant
            if room_id == ROOM and not self.pending_invite and self.members == {owner_user_id, self.personal_assistant}
            else None
        )

    async def display_names(self, room_id: str, user_ids: Collection[str]) -> dict[str, str | None] | None:
        """Return the names known for ``user_ids``, or nothing while the room cannot be read or the router is away."""
        del room_id
        self.names_started.set()
        if self.names_gate is not None:
            await self.names_gate.wait()
        if not (self.readable and self.ready):
            return None
        return {user_id: self.names.get(user_id) for user_id in user_ids}

    async def poster_may_post(self, room_id: str) -> bool | None:
        """Answer from ``router_posts``, or not at all while the room is unreadable or the router is away."""
        del room_id
        return self.router_posts if self.readable and self.ready else None

    async def external_room(self, room_id: str, user_id: str, *, viewer_id: str | None = None) -> ExternalRoom | None:
        """Fake the authoritative room snapshot used at external permission checks."""
        if not self.readable or not self.ready:
            return None
        return ExternalRoom(
            joined=user_id in self.members,
            may_post=user_id in self.posters,
            poster_may_post=self.router_posts and self.router_in_room,
            encrypted=self.encrypted,
            personal=room_id == ROOM and self.known_personal,
            viewer_joined=viewer_id is not None and viewer_id in self.members,
        )

    def _gated(self, room_id: str) -> bool:
        return self.gated_rooms is None or room_id in self.gated_rooms

    async def post_row(
        self,
        room_id: str,
        call_id: str,
        *,
        source_kind: CallSource = "native",
        app_name: str | None = None,
        validate_send: Callable[[], Awaitable[None]] | None = None,
    ) -> str | None:
        """Post a row while the router is ready and may post, after ``row_gate`` opens; posting again finds the one posted.

        The first ``lost_row_answers`` posts reach the room, but their answers are lost.
        """
        del source_kind, app_name
        self.row_attempts += 1
        self.row_started.set()
        await asyncio.sleep(0)
        if self.row_gate is not None and self._gated(room_id):
            await self.row_gate.wait()
        if not self.ready or not self.router_posts:
            return None
        if validate_send is not None:
            await validate_send()
        if (room_id, call_id) not in self.rows:
            self.rows.append((room_id, call_id))
        if self.lost_row_answers:
            self.lost_row_answers -= 1
            return None
        return f"$row-{self.rows.index((room_id, call_id)) + 1}"

    async def post_transcript(
        self,
        message: TranscriptMessage,
        *,
        validate_send: Callable[[], Awaitable[None]] | None = None,
    ) -> str | None:
        """Post the message while the router is ready and may post, after ``transcript_gate`` opens and failures asked for.

        Crash for ``crashing_rooms``.
        """
        self.transcript_started.set()
        await asyncio.sleep(0)
        if self.transcript_gate is not None:
            await self.transcript_gate.wait()
        if message.room_id in self.crashing_rooms:
            msg = "A bug in the room side."
            raise RuntimeError(msg)
        if not self.ready or not self.router_posts:
            return None
        if self.failed_transcript_posts:
            self.failed_transcript_posts -= 1
            return None
        if validate_send is not None:
            await validate_send()
        self.transcripts.append(message)
        event_id = f"$transcript-{len(self.transcripts)}"
        self.transcript_sent.set()
        if self.transcript_answer_gate is not None:
            await self.transcript_answer_gate.wait()
        return event_id

    def title_thread(self, message: TranscriptMessage, event_id: str) -> None:
        """Record the posted message the row's thread is to be titled from."""
        self.titled.append((message, event_id))

    async def edit_row(
        self,
        row: EndedRow,
        *,
        validate_send: Callable[[], Awaitable[None]] | None = None,
    ) -> str | None:
        """Edit the row while the router is ready and may post, after ``edit_gate`` opens; the first ``crashing_edits`` crash."""
        self.edit_started.set()
        await asyncio.sleep(0)
        if self.crashing_edits:
            self.crashing_edits -= 1
            msg = "A bug in the room side."
            raise RuntimeError(msg)
        if self.edit_gate is not None and self._gated(row.room_id):
            await self.edit_gate.wait()
        if not self.ready or not self.router_posts or self.failing_edits:
            return None
        if validate_send is not None:
            await validate_send()
        self.row_edits.append(row)
        return f"$edit-{len(self.row_edits)}"


@dataclass(frozen=True)
class FakeAgentCall:
    """A call between Ann and an agent in progress, as the agent's call manager keeps it."""

    spoken: tuple[tuple[str, str, float], ...] = ()
    id: str = "agentcall"
    started_at: float = START
    caller_id: str = ANN
    agent_id: str = AGENT
    agent_display_name: str = "Helper"


@dataclass
class FakeTranscriber:
    """Speech-to-text that answers ``text``, optionally waiting at ``gate`` first."""

    text: str | None = "Hello there"
    segments: tuple[SpeechSegment, ...] = ()
    gate: asyncio.Event | None = None
    started: asyncio.Event = field(default_factory=asyncio.Event)
    requests: list[tuple[str, str, float]] = field(default_factory=list)
    audio_types: list[str] = field(default_factory=list)
    prompts: list[str | None] = field(default_factory=list)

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
        """Record the request and answer ``text``."""
        del config, word_times
        assert audio.startswith({"audio/wav": b"RIFF", "audio/ogg": b"OggS"}[mime_type])
        self.requests.append((call_id, user_id, seconds))
        self.audio_types.append(mime_type)
        self.prompts.append(prompt)
        self.started.set()
        if self.gate is not None:
            await self.gate.wait()
        return None if self.text is None else SpeechResult(self.text, self.segments)


@dataclass
class FakeNotes:
    """A notes model that writes ``markdown``, or fails while ``failing`` and for calls in ``failing_rooms``."""

    markdown: str | None = "## About\nThe launch."
    failing: bool = False
    failing_rooms: set[str] = field(default_factory=set)
    gate: asyncio.Event | None = None
    gated_rooms: set[str] | None = None  # The rooms whose notes wait for ``gate``; all while None.
    started: asyncio.Event = field(default_factory=asyncio.Event)
    transcripts: list[CallTranscript] = field(default_factory=list)

    def writes_notes(self) -> bool:
        """Write notes unless ``markdown`` is None, as without a notes model."""
        return self.markdown is not None

    async def write_notes(self, transcript: CallTranscript) -> str | None:
        """Record the transcript and answer ``markdown`` once ``gate`` opens, or fail."""
        self.transcripts.append(transcript)
        self.started.set()
        await asyncio.sleep(0)
        if self.gate is not None and (self.gated_rooms is None or transcript.room_id in self.gated_rooms):
            await self.gate.wait()
        if self.failing or transcript.room_id in self.failing_rooms:
            msg = "The notes model did not answer."
            raise RuntimeError(msg)
        return self.markdown


@dataclass
class World:
    """One service over a real store and fakes for everything it talks to."""

    tmp_path: Path
    clock: FakeClock = field(default_factory=FakeClock)
    room: FakeRoom = field(default_factory=FakeRoom)
    transcriber: FakeTranscriber = field(default_factory=FakeTranscriber)
    notes: FakeNotes = field(default_factory=FakeNotes)
    config: Config = field(default_factory=Config)
    service: CallTranscriptService = field(init=False)

    def __post_init__(self) -> None:
        """Start the service."""
        self.service = self.restart()

    @property
    def store(self) -> CallTranscriptStore:
        """Open the store the service writes, to read what it wrote."""
        return CallTranscriptStore(self.tmp_path)

    def restart(self) -> CallTranscriptService:
        """Start MindRoom again on the same storage: everything kept in memory is gone."""
        self.service = CallTranscriptService(
            CallTranscriptStore(self.tmp_path),
            self.room,
            self.transcriber,
            self.notes,
            config_provider=lambda: self.config,
            clock=self.clock,
        )
        self.service.configure_remote_speakers(self.config)
        return self.service

    def publish_config(self, config: Config) -> None:
        """Publish settings explicitly, as the bound runtime does."""
        self.config = config
        self.service.configure_remote_speakers(config)

    async def tick(self) -> float:
        """Run one check, then let the Matrix writes it started finish; return the check's wait."""
        wait = await self.service.tick()
        await self.settled()
        return wait

    async def settled(self, *, besides: Collection[str] = ()) -> None:
        """Let the calls' Matrix writes in progress finish, but those of the calls ``besides``."""
        await asyncio.gather(*(task for call_id, task in self.service._settling.items() if call_id not in besides))

    async def say(self, call_id: str, user_id: str, *, ago: float = 3.0, seconds: float = 2.0) -> StoredLine:
        """Upload a stretch of ``seconds`` that began ``ago`` seconds before now, which speech-to-text hears words in."""
        line = await self.service.speech(
            call_id,
            user_id,
            audio=_wav(seconds),
            started_at=self.clock.now - ago,
        )
        assert line is not None
        return line

    async def end_by_leaving(self, *user_ids: str) -> str:
        """Start a call with ``user_ids``, let each say something, and have them all leave; return the call's id.

        The Matrix writes the joins and the end started are made before time moves on.
        """
        call = await self.service.join(ROOM, user_ids[0])
        for user_id in user_ids[1:]:
            await self.service.join(ROOM, user_id)
        self.clock.advance(5)
        for user_id in user_ids:
            await self.say(call.id, user_id)
            self.clock.advance(5)
        for user_id in user_ids:
            await self.service.leave(call.id, user_id)
        await self.settled()
        return call.id


@pytest.fixture
def world(tmp_path: Path) -> World:
    """Give each test a fresh world."""
    return World(tmp_path)


async def _refused(code: str, operation: Callable[[], Awaitable[object]]) -> CallRefusedError:
    with pytest.raises(CallRefusedError) as refused:
        await operation()
    assert refused.value.code == code
    return refused.value


# A call


@pytest.mark.asyncio
async def test_two_people_starting_at_once_get_the_same_call(world: World) -> None:
    """A room has at most one live call, and one row, however the joins interleave."""
    ann_call, bob_call = await asyncio.gather(world.service.join(ROOM, ANN), world.service.join(ROOM, BOB))
    other = await world.service.join(OTHER_ROOM, CAROL)
    await world.settled()

    assert ann_call.id == bob_call.id
    assert other.id != ann_call.id
    assert sorted(room_id for room_id, _ in world.room.rows) == [OTHER_ROOM, ROOM]
    live = await world.service.join(ROOM, ANN)
    assert live.id == ann_call.id
    assert live.members == (ANN, BOB)
    assert live.room_id == ROOM


# Who is in it


@pytest.mark.asyncio
async def test_an_app_is_in_the_call_while_it_checks_in_at_least_every_60_seconds(world: World) -> None:
    """Joining is also the heartbeat; an app silent for more than 60 seconds is out."""
    call = await world.service.join(ROOM, ANN)
    await world.service.join(ROOM, BOB)

    world.clock.advance(40)
    await world.service.join(ROOM, BOB)
    world.clock.advance(20)
    await world.tick()
    assert (await world.service.live(ROOM, BOB)).call == Call(
        id=call.id,
        room_id=ROOM,
        row_event_id="$row-1",
        started_at=START,
        ended_at=None,
        members=(ANN, BOB),
        paused_by=None,
    )

    world.clock.advance(1)
    await world.tick()
    live = (await world.service.live(ROOM, BOB)).call
    assert live is not None
    assert live.members == (BOB,)


@pytest.mark.asyncio
async def test_any_request_from_an_app_to_the_call_is_a_check_in(world: World) -> None:
    """Speech and Pause keep a person in the call as a heartbeat does."""
    call = await world.service.join(ROOM, ANN)
    await world.service.join(ROOM, BOB)

    world.clock.advance(50)
    await world.say(call.id, ANN)
    await world.service.pause(call.id, BOB, paused=False)
    world.clock.advance(50)
    await world.tick()

    live = (await world.service.live(ROOM, ANN)).call
    assert live is not None
    assert live.members == (ANN, BOB)
    world.clock.advance(11)
    await world.tick()
    assert (await world.service.live(ROOM, ANN)).call is None


@pytest.mark.asyncio
async def test_an_app_that_leaves_is_out_at_once(world: World) -> None:
    """Leaving takes the person out of the call immediately, not 60 seconds later."""
    call = await world.service.join(ROOM, ANN)
    await world.service.join(ROOM, BOB)
    world.clock.advance(5)

    await world.service.leave(call.id, ANN)

    live = (await world.service.live(ROOM, BOB)).call
    assert live is not None
    assert live.members == (BOB,)
    await _refused("forbidden", lambda: world.say(call.id, ANN))


@pytest.mark.asyncio
async def test_a_leave_from_an_app_that_already_dropped_out_does_not_move_the_end(world: World) -> None:
    """Ann's app dropped out at the start; her leave long after Bob's last check-in ends the call at that check-in."""
    call = await world.service.join(ROOM, ANN)
    await world.service.join(ROOM, BOB)
    for _ in range(2):
        world.clock.advance(50)
        await world.service.join(ROOM, BOB)
    world.clock.advance(61)

    await world.service.leave(call.id, ANN)

    ended = world.store.call(call.id)
    assert ended is not None
    assert ended.ended_at == START + 100
    ann = world.store.presence(call.id)[ANN]
    assert (ann.present_at, ann.left) == (START, False)


@pytest.mark.asyncio
async def test_a_join_after_every_app_dropped_out_starts_a_new_call(world: World) -> None:
    """A call ends when its last app drops out, though no check noticed it yet: a join after that starts another call."""
    old = await world.service.join(ROOM, ANN)
    await world.service.join(ROOM, BOB)
    await world.settled()
    world.clock.advance(61)

    new = await world.service.join(ROOM, CAROL)
    await world.settled()

    assert new.id != old.id
    assert new.members == (CAROL,)
    ended = world.store.call(old.id)
    assert ended is not None
    assert ended.ended_at == START
    assert world.room.rows == [(ROOM, old.id), (ROOM, new.id)]
    assert [edit.call_id for edit in world.room.row_edits] == [old.id]


@pytest.mark.asyncio
async def test_a_restart_does_not_end_a_call_whose_apps_check_in_again(world: World) -> None:
    """Presence is kept on disk, and apps get a full 60 seconds after a restart to check in again."""
    call = await world.service.join(ROOM, ANN)
    world.clock.advance(90)

    world.restart()
    await world.tick()
    world.clock.advance(30)
    await world.tick()
    again = await world.service.join(ROOM, ANN)

    assert again.id == call.id
    assert again.members == (ANN,)
    world.clock.advance(61)
    await world.tick()
    assert (await world.service.live(ROOM, ANN)).call is None


@pytest.mark.asyncio
async def test_restart_grace_excludes_expired_hints(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    """Share only the returning app's name on the first upload, although both people are still in the room."""

    async def membership_with_hints(room_id: str, user_id: str) -> tuple[bool | None, NameLookup]:
        return await world.room.is_member(room_id, user_id), {ANN: "Ann", BOB: "Bob"}.get

    monkeypatch.setattr(world.room, "membership_with_hints", membership_with_hints)
    world.config.calls.transcripts.participant_name_hints = True
    call = await world.service.join(ROOM, ANN)
    await world.service.join(ROOM, BOB)
    await world.settled()
    world.clock.advance(90)
    world.restart()

    resumed = await world.service.join(ROOM, ANN)
    assert resumed.id == call.id
    assert BOB in resumed.members  # Restart grace still applies to call recovery.
    await world.say(call.id, ANN)
    assert world.transcriber.prompts == ["Ann"]


@pytest.mark.asyncio
async def test_external_presence_expires_from_persisted_heartbeat_across_restart(world: World) -> None:
    """Restarting shortly before the recorder's deadline gives the app no new time to check in."""
    call = await world.service.join(ROOM, ANN, source_kind="external")
    await world.settled()
    world.clock.advance(59)
    world.restart()
    world.clock.advance(2)

    await _refused("forbidden", lambda: world.say(call.id, ANN))
    assert world.transcriber.requests == []
    world.room.readable = False
    await _refused("not-found", lambda: world.service.heartbeat_external(ROOM, ANN, call.id))
    world.room.readable = True
    replacement = await world.service.join(ROOM, ANN, source_kind="external")
    assert replacement.id != call.id
    assert replacement.members == (ANN,)
    await world.settled()


@pytest.mark.asyncio
@pytest.mark.parametrize("personal_only", [False, True], ids=["shared", "private"])
@pytest.mark.parametrize("last_activity", ["speech", "pause"])
async def test_interrupted_external_capture_keeps_turn_offsets_after_expiry(
    world: World,
    *,
    personal_only: bool,
    last_activity: str,
) -> None:
    """Only authorized, active app requests advance the persisted end time used for turn offsets."""
    if personal_only:
        world.room.members = {ANN, AGENT}
    call = await world.service.join(ROOM, ANN, source_kind="external", personal_only=personal_only)
    await world.settled()
    world.clock.advance(10)
    await world.say(call.id, ANN)
    world.clock.advance(10)
    await world.service.speech(call.id, ANN, audio=_wav(), started_at=world.clock() - 3, speaker_role="remote")
    if last_activity == "pause":
        world.clock.advance(5)
        await world.service.pause(call.id, ANN, paused=True)
    last_heard = world.clock()

    world.clock.advance(1)
    await _refused(
        "not-found" if personal_only else "forbidden",
        lambda: world.service.pause(call.id, BOB, paused=True),
    )
    world.restart()
    world.clock.advance(60)
    await _refused("forbidden", lambda: world.service.pause(call.id, ANN, paused=False))
    await world.tick()

    [message] = world.room.transcripts
    assert [turn.offset_seconds for turn in message.transcript.turns] == [7, 17]
    assert message.transcript.duration_seconds == last_heard - START
    assert (ended := world.store.call(call.id)) is not None
    assert ended.ended_at == last_heard
    assert set(world.store.presence(call.id)) == {ANN}


@pytest.mark.asyncio
@pytest.mark.parametrize("revoked", [False, True], ids=["left", "revoked"])
async def test_inactive_private_capture_cannot_refresh_presence(world: World, *, revoked: bool) -> None:
    """Leaving ends the owner's presence, and a failing privacy check does not renew it."""
    world.room.members = {ANN, AGENT}
    call = await world.service.join(ROOM, ANN, source_kind="external", personal_only=True)
    await world.settled()
    world.clock.advance(5)
    if revoked:
        world.room.pending_invite = True
        await _refused("forbidden", lambda: world.service.pause(call.id, ANN, paused=True))
        assert world.store.presence(call.id)[ANN].present_at == START
    else:
        await world.service.leave(call.id, ANN)
        assert world.store.presence(call.id)[ANN].left
    presence = world.store.presence(call.id)
    world.clock.advance(5)
    await _refused("not-found" if revoked else "forbidden", lambda: world.service.pause(call.id, ANN, paused=True))
    assert world.store.presence(call.id) == presence
    await world.settled()


@pytest.mark.asyncio
async def test_a_room_that_cannot_be_read_for_a_while_ends_no_call(world: World) -> None:
    """Heartbeats from people in the call count while the room cannot be read, though they answer unavailable."""
    call = await world.service.join(ROOM, ANN)
    await world.service.join(ROOM, BOB)
    world.room.readable = False
    for step in range(6):
        world.clock.advance(15)
        if step % 2:
            await _refused("unavailable", lambda: world.service.join(ROOM, ANN))
            await _refused("unavailable", lambda: world.service.join(ROOM, BOB))
        await world.tick()
    await _refused("unavailable", lambda: world.service.join(ROOM, CAROL))

    world.room.readable = True
    again = await world.service.join(ROOM, ANN)

    assert world.clock.now == START + 90
    assert (again.id, again.ended_at, again.members) == (call.id, None, (ANN, BOB))
    stored = world.store.call(call.id)
    assert stored is not None
    assert stored.ended_at is None


@pytest.mark.asyncio
async def test_a_leave_refused_while_the_room_cannot_be_read_keeps_nobody_in_the_call(world: World) -> None:
    """A leave is never a check-in: one answered unavailable leaves the person to drop out 60 seconds after their last."""
    call = await world.service.join(ROOM, ANN)
    await world.service.join(ROOM, BOB)
    world.clock.advance(50)
    world.room.readable = False
    await _refused("unavailable", lambda: world.service.join(ROOM, BOB))
    await _refused("unavailable", lambda: world.service.leave(call.id, ANN))

    world.clock.advance(15)
    await world.tick()
    world.room.readable = True

    live = (await world.service.live(ROOM, BOB)).call
    assert live is not None
    assert live.members == (BOB,)


@pytest.mark.asyncio
async def test_someone_removed_from_the_room_is_out_of_the_call_at_their_next_request_it_can_tell(
    world: World,
) -> None:
    """While the room cannot be read a removed person stays in; once it can, their heartbeat answers 404 and they leave."""
    call = await world.service.join(ROOM, ANN)
    await world.service.join(ROOM, BOB)
    world.room.members.discard(BOB)
    world.room.readable = False
    world.clock.advance(20)
    await _refused("unavailable", lambda: world.service.join(ROOM, BOB))

    world.room.readable = True
    await _refused("not-found", lambda: world.service.join(ROOM, BOB))

    live = (await world.service.live(ROOM, ANN)).call
    assert live is not None
    assert (live.id, live.members) == (call.id, (ANN,))
    world.room.members.discard(ANN)
    await _refused("not-found", lambda: world.say(call.id, ANN))
    await world.settled()
    stored = world.store.call(call.id)
    assert stored is not None
    assert stored.ended_at == START + 20
    assert [edit.call_id for edit in world.room.row_edits] == [call.id]


@pytest.mark.asyncio
async def test_someone_removed_from_the_room_who_leaves_is_out_at_once(world: World) -> None:
    """A leave from someone no longer in the room answers 404, as to anyone outside it, and takes them out at once."""
    call = await world.service.join(ROOM, ANN)
    await world.service.join(ROOM, BOB)
    world.clock.advance(5)
    world.room.members.discard(BOB)

    await _refused("not-found", lambda: world.service.leave(call.id, BOB))

    live = (await world.service.live(ROOM, ANN)).call
    assert live is not None
    assert live.members == (ANN,)
    world.clock.advance(5)
    world.room.members.discard(ANN)
    await _refused("not-found", lambda: world.service.leave(call.id, ANN))
    stored = world.store.call(call.id)
    assert stored is not None
    assert stored.ended_at == START + 10


# Ending


@pytest.mark.asyncio
async def test_the_call_ends_when_the_last_person_leaves(world: World) -> None:
    """Leaving checks at once whether anyone is still in; the last one out ends the call."""
    call = await world.service.join(ROOM, ANN)
    await world.service.join(ROOM, BOB)
    world.clock.advance(30)
    await world.service.leave(call.id, ANN)
    assert (await world.service.live(ROOM, BOB)).call is not None

    await world.service.leave(call.id, BOB)

    assert (await world.service.live(ROOM, BOB)).call is None
    ended = world.store.call(call.id)
    assert ended is not None
    assert ended.ended_at == START + 30
    await world.service.leave(call.id, BOB)


@pytest.mark.asyncio
async def test_a_call_ends_when_its_last_app_was_last_heard_from_not_when_that_is_noticed(world: World) -> None:
    """A two-minute call that MindRoom only finds empty after three hours down lasted two minutes, everywhere."""
    call = await world.service.join(ROOM, ANN)
    await world.service.join(ROOM, BOB)
    world.clock.advance(60)
    await world.service.join(ROOM, BOB)
    await world.say(call.id, ANN)
    await world.service.leave(call.id, ANN)
    world.clock.advance(60)
    await world.service.join(ROOM, BOB)
    world.clock.advance(3 * 3600)

    world.restart()
    await world.tick()
    world.clock.advance(61)
    await world.tick()
    world.clock.advance(DELAY)
    await world.tick()

    stored = world.store.call(call.id)
    assert stored is not None
    assert stored.ended_at == START + 120
    ended, with_transcript = world.room.row_edits
    assert (ended.body, ended.ended_at, ended.duration_seconds) == ("Call ended · 2 min", START + 120, 120)
    assert with_transcript == replace(ended, transcript_event_id="$transcript-1")
    [message] = world.room.transcripts
    assert message.transcript.duration_seconds == 120
    assert world.notes.transcripts[0].duration_seconds == 120


@pytest.mark.asyncio
async def test_a_live_call_is_checked_every_15_seconds(world: World) -> None:
    """The check runs at most 15 seconds apart, sooner when a transcript message falls due."""
    assert await world.tick() == 15
    call_id = await world.end_by_leaving(ANN)

    assert await world.tick() == 15
    world.clock.advance(DELAY - 10)
    assert await world.tick() == 10
    world.clock.advance(10)
    assert await world.tick() == 15
    assert len(world.room.transcripts) == 1
    assert world.room.transcripts[0].call_id == call_id


# The row


@pytest.mark.asyncio
async def test_the_row_is_posted_when_the_call_starts(world: World) -> None:
    """The router posts the call's row once, as the call starts, and the call carries its event ID from then on."""
    call = await world.service.join(ROOM, ANN)
    await world.service.join(ROOM, BOB)
    await world.settled()

    assert world.room.rows == [(ROOM, call.id)]
    assert call.row_event_id is None
    assert (await world.service.join(ROOM, ANN)).row_event_id == "$row-1"
    stored = world.store.call(call.id)
    assert stored is not None
    assert stored.row_event_id == "$row-1"


@pytest.mark.asyncio
async def test_the_row_is_posted_once_the_router_is_ready(world: World) -> None:
    """A call started while the router is not ready gets its row on a later check."""
    world.room.ready = False
    call = await world.service.join(ROOM, ANN)
    await world.tick()
    assert call.row_event_id is None
    assert world.room.rows == []

    world.room.ready = True
    await world.tick()

    assert world.room.rows == [(ROOM, call.id)]
    live = (await world.service.live(ROOM, ANN)).call
    assert live is not None
    assert live.row_event_id == "$row-1"
    await world.tick()
    assert world.room.rows == [(ROOM, call.id)]


@pytest.mark.asyncio
async def test_the_row_is_edited_when_the_call_ends_and_again_once_its_transcript_is_posted(world: World) -> None:
    """The end says how long the call lasted at once; the transcript message adds where to find it."""
    call = await world.service.join(ROOM, ANN)
    world.clock.advance(60)
    await world.say(call.id, ANN)
    world.clock.advance(60)
    await world.service.leave(call.id, ANN)
    await world.settled()

    ended = EndedRow(
        room_id=ROOM,
        call_id=call.id,
        row_event_id="$row-1",
        body="Call ended · 2 min",
        ended_at=START + 120,
        duration_seconds=120,
        transcript_event_id=None,
    )
    assert world.room.row_edits == [ended]
    world.clock.advance(DELAY)
    await world.tick()

    assert len(world.room.transcripts) == 1
    assert world.room.row_edits == [ended, replace(ended, transcript_event_id="$transcript-1")]
    world.restart()
    world.clock.advance(120)
    await world.tick()
    assert len(world.room.row_edits) == 2


@pytest.mark.asyncio
async def test_the_row_of_a_call_without_speech_is_edited_only_for_its_end(world: World) -> None:
    """With nothing to post, the edit for the end is the row's last."""
    call = await world.service.join(ROOM, ANN)
    world.clock.advance(30)
    await world.service.leave(call.id, ANN)
    world.clock.advance(DELAY)
    await world.tick()
    world.clock.advance(60)
    await world.tick()

    [ended] = world.room.row_edits
    assert (ended.body, ended.duration_seconds, ended.transcript_event_id) == ("Call ended · 1 min", 30, None)
    assert world.room.transcripts == []


@pytest.mark.asyncio
async def test_a_failed_row_edit_is_retried_by_the_loop_a_minute_later(world: World) -> None:
    """An edit that could not be sent is tried again by a check a minute later, after a restart too, and sent once."""
    call = await world.service.join(ROOM, ANN)
    world.room.failing_edits = True
    world.clock.advance(30)
    await world.service.leave(call.id, ANN)
    await world.settled()
    world.room.failing_edits = False

    world.clock.advance(15)
    await world.tick()
    assert world.room.row_edits == []
    world.clock.advance(44)
    world.restart()
    await world.tick()
    assert world.room.row_edits == []
    world.clock.advance(1)
    await world.tick()
    world.clock.advance(60)
    await world.tick()

    [ended] = world.room.row_edits
    assert ended.call_id == call.id
    assert ended.transcript_event_id is None


@pytest.mark.asyncio
async def test_a_row_edit_owed_for_hours_is_still_made_and_given_up_only_a_day_after_the_end(world: World) -> None:
    """A finished call is kept while its row cannot be edited, so the row never stays live; a day after its end it goes."""
    world.room.failing_edits = True
    first = await world.end_by_leaving(ANN)
    for _ in range(3):
        world.clock.advance(3600)
        await world.tick()

    world.room.failing_edits = False
    world.clock.advance(60)
    await world.tick()
    assert [(edit.call_id, edit.transcript_event_id) for edit in world.room.row_edits] == [
        (first, None),
        (first, "$transcript-1"),
    ]

    world.room.failing_edits = True
    second = await world.end_by_leaving(BOB)
    world.clock.advance(86_370)
    await world.tick()
    world.room.failing_edits = False
    world.clock.advance(60)
    await world.tick()
    assert world.store.call(second) is not None
    world.clock.advance(3601)
    await world.tick()
    assert world.store.call(second) is None
    assert [edit.call_id for edit in world.room.row_edits] == [first, first]
    assert [message.call_id for message in world.room.transcripts] == [first]


@pytest.mark.asyncio
async def test_a_row_posted_after_the_end_is_edited_for_the_end_and_then_its_transcript(world: World) -> None:
    """A row that only goes up when the transcript message is due says the call ended before the message is posted."""
    world.room.ready = False
    call_id = await world.end_by_leaving(ANN)
    world.clock.advance(DELAY)
    await world.tick()

    world.room.ready = True
    world.clock.advance(60)
    await world.tick()

    assert world.room.rows == [(ROOM, call_id)]
    assert [(edit.row_event_id, edit.transcript_event_id) for edit in world.room.row_edits] == [
        ("$row-1", None),
        ("$row-1", "$transcript-1"),
    ]


@pytest.mark.asyncio
async def test_an_edit_for_the_end_is_never_sent_after_the_one_with_the_transcript(world: World) -> None:
    """A call's writes go one at a time: the transcript message waits for the row's edit for the end, then edits it."""
    call = await world.service.join(ROOM, ANN)
    world.clock.advance(5)
    await world.say(call.id, ANN)
    world.room.edit_gate = asyncio.Event()
    await world.service.leave(call.id, ANN)
    await world.room.edit_started.wait()
    world.clock.advance(DELAY)
    await world.service.tick()
    assert world.room.transcripts == []

    world.room.edit_gate.set()
    await world.tick()

    assert len(world.room.transcripts) == 1
    assert [edit.transcript_event_id for edit in world.room.row_edits] == [None, "$transcript-1"]


@pytest.mark.asyncio
async def test_a_row_says_its_call_ended_before_the_message_is_written(world: World) -> None:
    """An edit for the end still owed when the message falls due is made first: the row never shows a live call meanwhile."""
    world.room.failing_edits = True
    call_id = await world.end_by_leaving(ANN)
    world.room.failing_edits = False
    world.notes.gate = asyncio.Event()
    world.clock.advance(60)

    await world.service.tick()
    await world.notes.started.wait()

    assert [(edit.call_id, edit.transcript_event_id) for edit in world.room.row_edits] == [(call_id, None)]
    world.notes.gate.set()
    await world.settled()
    assert [edit.transcript_event_id for edit in world.room.row_edits] == [None, "$transcript-1"]


@pytest.mark.asyncio
@pytest.mark.parametrize("early_edit", [False, True], ids=["restart-when-due", "early-edit-rejected"])
async def test_due_external_transcript_is_not_blocked_by_a_rejected_end_edit(world: World, *, early_edit: bool) -> None:
    """A successor that cannot edit the root can still deliver speech in its thread, on time."""
    call = await world.service.join(ROOM, ANN, source_kind="external")
    world.clock.advance(5)
    await world.say(call.id, ANN)
    await world.settled()
    world.room.failing_edits = True
    # No poster is available to attempt an early edit in the restart case.
    world.room.ready = early_edit
    await world.service.leave(call.id, ANN)
    await world.settled()
    assert world.room.edit_started.is_set() is early_edit
    world.room.ready = True
    world.restart()
    world.clock.advance(DELAY)
    await world.tick()

    [message] = world.room.transcripts
    assert (message.call_id, message.row_event_id) == (call.id, "$row-1")
    assert world.room.row_edits == []
    world.clock.advance(61)
    await world.tick()
    assert world.room.transcripts == [message]


@pytest.mark.asyncio
async def test_a_slow_row_write_holds_up_no_other_call_or_the_loop(world: World) -> None:
    """While one call's row takes minutes to post, checks go on and other calls get their rows and edits."""
    world.room.ready = False
    slow = await world.service.join(ROOM, ANN)
    other = await world.service.join(OTHER_ROOM, BOB)
    quiet = await world.service.join(THIRD_ROOM, CAROL)
    world.clock.advance(40)
    await world.service.join(ROOM, ANN)
    await world.service.join(OTHER_ROOM, BOB)
    world.clock.advance(21)
    world.room.ready = True
    world.room.row_gate = asyncio.Event()
    world.room.gated_rooms = {ROOM}

    async with asyncio.timeout(5):
        await world.service.tick()
        await world.settled(besides={slow.id})

    assert sorted(world.room.rows) == sorted([(OTHER_ROOM, other.id), (THIRD_ROOM, quiet.id)])
    ended = world.store.call(quiet.id)
    assert ended is not None
    assert ended.ended_at == START
    assert [edit.call_id for edit in world.room.row_edits] == [quiet.id]
    world.room.row_gate.set()
    await world.tick()
    assert (ROOM, slow.id) in world.room.rows


@pytest.mark.asyncio
async def test_a_row_whose_answer_was_lost_is_found_again_and_edited_though_nobody_spoke(world: World) -> None:
    """Posting the row again finds the one already up, and a call without speech still gets its end before it goes."""
    world.room.lost_row_answers = 1
    call = await world.service.join(ROOM, ANN)
    await world.settled()
    world.clock.advance(5)
    await world.service.leave(call.id, ANN)
    for _ in range(10):
        world.clock.advance(15)
        await world.tick()

    assert world.room.rows == [(ROOM, call.id)]
    [ended] = world.room.row_edits
    assert (ended.row_event_id, ended.body, ended.transcript_event_id) == ("$row-1", "Call ended · 1 min", None)
    assert world.room.transcripts == []
    world.clock.advance(3600)
    await world.tick()
    assert world.store.call(call.id) is None


# The transcript message


@pytest.mark.asyncio
async def test_the_transcript_message_is_posted_30_seconds_after_the_end(world: World) -> None:
    """The message goes in the row's thread with the notes, the speech as turns, and the call's length."""
    call = await world.service.join(ROOM, ANN)
    await world.service.join(ROOM, BOB)
    world.clock.advance(50)
    world.transcriber.text = "Let's ship on Friday."
    await world.say(call.id, ANN, ago=10)
    world.transcriber.text = None
    await world.say(call.id, BOB, ago=8)
    world.transcriber.text = "I'll write the release notes."
    await world.say(call.id, BOB, ago=4)
    await world.service.pause(call.id, ANN, paused=True)
    world.clock.advance(30)
    await world.service.leave(call.id, ANN)
    await world.service.leave(call.id, BOB)

    world.clock.advance(DELAY - 1)
    await world.tick()
    assert world.room.transcripts == []
    world.clock.advance(1)
    await world.tick()

    assert world.room.transcripts == [
        TranscriptMessage(
            room_id=ROOM,
            call_id=call.id,
            row_event_id="$row-1",
            body="## About\nThe launch.",
            transcript=CallTranscript(
                call_id=call.id,
                room_id=ROOM,
                duration_seconds=80,
                turns=(
                    _Turn(sender=ANN, text="Let's ship on Friday."),
                    _Turn(sender=BOB, text="I'll write the release notes."),
                ),
                names={ANN: "Ann", BOB: "Bob"},
            ),
        ),
    ]
    assert world.notes.transcripts == [world.room.transcripts[0].transcript]
    assert world.store.lines(call.id) == []
    # The notes say what the call was about, so the row's thread is titled from them, once.
    assert world.room.titled == [(world.room.transcripts[0], "$transcript-1")]
    world.clock.advance(120)
    await world.tick()
    assert len(world.room.transcripts) == 1
    assert len(world.room.titled) == 1


@pytest.mark.asyncio
async def test_consecutive_stretches_of_one_speaker_are_one_turn(world: World) -> None:
    """A speaker's stretches in a row read as one turn; another speaker or a gap starts a new one."""
    call = await world.service.join(ROOM, ANN)
    await world.service.join(ROOM, BOB)
    world.clock.advance(60)
    for user_id, text, ago in [(ANN, "One.", 50), (ANN, "Two.", 45), (BOB, "Three.", 40), (ANN, "Four.", 35)]:
        world.transcriber.text = text
        await world.say(call.id, user_id, ago=ago)
    await world.service.pause(call.id, BOB, paused=True)
    await world.service.pause(call.id, BOB, paused=False)
    world.clock.advance(5)
    world.transcriber.text = "Five."
    await world.say(call.id, ANN, ago=2, seconds=1)
    await world.service.leave(call.id, ANN)
    await world.service.leave(call.id, BOB)
    world.clock.advance(DELAY)

    await world.tick()

    [message] = world.room.transcripts
    assert message.transcript.turns == (
        _Turn(sender=ANN, text="One. Two."),
        _Turn(sender=BOB, text="Three."),
        _Turn(sender=ANN, text="Four."),
        _Turn(sender=ANN, text="Five."),
    )


@pytest.mark.asyncio
async def test_without_a_notes_model_the_message_says_how_long_the_call_was(world: World) -> None:
    """No notes model: the body is a one-line summary of the call's length."""
    world.notes.markdown = None
    call = await world.service.join(ROOM, ANN)
    for _ in range(36):
        world.clock.advance(20)
        await world.service.join(ROOM, ANN)
    await world.say(call.id, ANN)
    await world.service.leave(call.id, ANN)
    world.clock.advance(DELAY)

    await world.tick()

    [message] = world.room.transcripts
    assert message.body == "Call · 12 min"
    assert message.transcript.duration_seconds == 720
    # Its length alone is no title.
    assert world.room.titled == []


@pytest.mark.asyncio
async def test_policy_denied_notes_do_not_hold_or_retry_transcript_delivery(world: World) -> None:
    """A call can be transcribed and delivered on time when its configured notes model is denied."""
    config = Config.model_validate(
        {
            "models": {"notes": {"provider": "openai", "id": "notes-model"}},
            "calls": {"transcripts": {"enabled": True, "notes_model": "notes"}},
            "ai_policy": {"default": "any", "purposes": {"summary": []}},
        },
    )
    writer = ModelNotesWriter(lambda: config, test_runtime_paths(world.tmp_path))
    world.service = CallTranscriptService(
        world.store,
        world.room,
        world.transcriber,
        writer,
        config_provider=lambda: config,
        clock=world.clock,
    )
    call_id = await world.end_by_leaving(ANN)
    world.clock.advance(DELAY)

    await world.tick()

    [message] = world.room.transcripts
    assert message.body == "Call · 1 min"
    assert message.transcript.turns
    assert message.transcript.names == {}
    assert world.room.titled == []
    stored = world.store.call(call_id)
    assert stored is not None
    assert stored.transcript_done_at == world.clock.now
    assert stored.notes_failures == 0
    assert stored.retry_at is None


@pytest.mark.asyncio
async def test_a_call_with_no_speech_posts_nothing(world: World) -> None:
    """Without words heard, a pause alone included, there is no message, and the call's lines still go."""
    call = await world.service.join(ROOM, ANN)
    world.clock.advance(30)
    world.transcriber.text = ""
    assert await world.service.speech(call.id, ANN, audio=_wav(), started_at=world.clock.now - 3) is None
    await world.service.pause(call.id, ANN, paused=True)
    await world.service.leave(call.id, ANN)
    world.clock.advance(DELAY)

    await world.tick()

    assert world.room.transcripts == []
    assert world.notes.transcripts == []
    assert world.store.lines(call.id) == []
    stored = world.store.call(call.id)
    assert stored is not None
    assert stored.transcript_done_at == START + 30 + DELAY


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["native", "external"])
async def test_a_call_whose_every_stretch_failed_to_transcribe_says_so(world: World, source: CallSource) -> None:
    """The diagnostic goes out once, but doesn't mark an external recording as saved."""
    world.transcriber.text = None
    call = await world.service.join(ROOM, ANN, source_kind=source)
    world.clock.advance(5)
    await world.say(call.id, ANN)
    await world.service.leave(call.id, ANN)
    await world.settled()
    world.clock.advance(DELAY)
    await world.tick()
    world.restart()
    await world.tick()

    [message] = world.room.transcripts
    expected_title = "Call" if source == "native" else "External call"
    assert message.body == f"{expected_title} · 1 min. Nothing could be transcribed."
    assert message.transcript.turns == ()
    assert world.notes.transcripts == world.room.titled == []
    assert world.store.lines(call.id) == []
    stored = world.store.call(call.id)
    assert stored is not None
    assert stored.transcript_done_at is not None
    expected = [None, "$transcript-1"] if source == "native" else [None]
    assert [edit.transcript_event_id for edit in world.room.row_edits] == expected
    assert stored.transcript_event_id == expected[-1]


@pytest.mark.asyncio
async def test_failed_notes_are_retried_once_after_60_seconds_then_the_transcript_goes_without_them(
    world: World,
) -> None:
    """Notes that fail twice leave the transcript with the one-line summary instead."""
    world.notes.failing = True
    await world.end_by_leaving(ANN)
    world.clock.advance(DELAY)

    await world.tick()
    assert world.room.transcripts == []
    world.clock.advance(59)
    await world.tick()
    assert world.room.transcripts == []
    world.clock.advance(1)
    await world.tick()

    [message] = world.room.transcripts
    assert message.body == "Call · 1 min"
    assert len(world.notes.transcripts) == 2


@pytest.mark.asyncio
async def test_notes_that_failed_twice_are_not_asked_for_again_while_posts_fail(world: World) -> None:
    """The second failed notes attempt counts too, so posts that keep failing after it never ask for notes again."""
    world.notes.failing = True
    world.room.failed_transcript_posts = 4
    await world.end_by_leaving(ANN)
    world.clock.advance(DELAY)

    await world.tick()
    for _ in range(5):
        world.clock.advance(60)
        await world.tick()

    [message] = world.room.transcripts
    assert message.body == "Call · 1 min"
    assert len(world.notes.transcripts) == 2


@pytest.mark.asyncio
async def test_notes_that_never_come_count_as_failed_notes(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    """A notes model that does not answer within 90 seconds fails that attempt, so it holds up no other call for long."""
    monkeypatch.setattr(service_module, "_NOTES_TIMEOUT_SECONDS", 0.01)
    world.notes.gate = asyncio.Event()
    await world.end_by_leaving(ANN)
    world.clock.advance(DELAY)

    await world.tick()
    assert world.room.transcripts == []
    world.clock.advance(60)
    await world.tick()

    [message] = world.room.transcripts
    assert message.body == "Call · 1 min"
    assert len(world.notes.transcripts) == 2


@pytest.mark.asyncio
async def test_notes_that_fail_once_are_used_when_the_retry_works(world: World) -> None:
    """The one retry writes the notes again and posts them."""
    world.notes.failing = True
    await world.end_by_leaving(ANN)
    world.clock.advance(DELAY)
    await world.tick()

    world.notes.failing = False
    world.clock.advance(60)
    await world.tick()

    [message] = world.room.transcripts
    assert message.body == "## About\nThe launch."


@pytest.mark.parametrize("failure", ["row-edit-crashes", "post-fails"])
@pytest.mark.asyncio
async def test_only_failed_notes_use_up_the_notes_attempts(world: World, failure: str) -> None:
    """Other writes that fail, as expected or not, leave the notes both attempts, after a restart too."""
    if failure == "row-edit-crashes":
        world.room.crashing_edits = 2
    else:
        world.room.failed_transcript_posts = 2
    await world.end_by_leaving(ANN)
    world.clock.advance(DELAY)
    await world.tick()
    world.clock.advance(60)
    await world.tick()
    assert world.room.transcripts == []

    world.restart()
    world.clock.advance(60)
    await world.tick()

    [message] = world.room.transcripts
    assert message.body == "## About\nThe launch."


@pytest.mark.asyncio
async def test_a_failed_post_is_retried_after_60_seconds_with_the_notes_already_written(world: World) -> None:
    """A post that fails is tried again a minute later, without asking the notes model twice."""
    world.room.failed_transcript_posts = 1
    await world.end_by_leaving(ANN)
    world.clock.advance(DELAY)
    await world.tick()
    assert world.room.transcripts == []

    world.clock.advance(60)
    await world.tick()

    [message] = world.room.transcripts
    assert message.body == "## About\nThe launch."
    assert len(world.notes.transcripts) == 1


@pytest.mark.asyncio
async def test_a_router_not_ready_at_the_end_still_gets_its_row_and_transcript_posted(world: World) -> None:
    """However long the router is away, the row and then the transcript message are posted once it is back."""
    world.room.ready = False
    call_id = await world.end_by_leaving(ANN, BOB)
    for _ in range(5):
        world.clock.advance(60)
        await world.tick()
    assert world.room.rows == []
    assert world.room.transcripts == []

    world.room.ready = True
    world.clock.advance(60)
    await world.tick()
    world.clock.advance(60)
    await world.tick()

    assert world.room.rows == [(ROOM, call_id)]
    [message] = world.room.transcripts
    assert message.row_event_id == "$row-1"
    assert message.body == "## About\nThe launch."
    assert len(world.notes.transcripts) == 1
    assert [turn.sender for turn in message.transcript.turns] == [ANN, BOB]


@pytest.mark.asyncio
async def test_notes_wait_until_the_room_can_be_read_so_they_name_people_by_name(world: World) -> None:
    """Notes are not written while names cannot be read, which uses up none of their attempts; then they are."""
    world.room.ready = False
    await world.end_by_leaving(ANN, BOB)
    for _ in range(5):
        world.clock.advance(60)
        await world.tick()
    assert world.notes.transcripts == []

    world.room.ready = True
    world.clock.advance(60)
    await world.tick()

    [transcript] = world.notes.transcripts
    assert transcript.names == {ANN: "Ann", BOB: "Bob"}
    [message] = world.room.transcripts
    assert message.body == "## About\nThe launch."


@pytest.mark.asyncio
async def test_without_a_notes_model_the_message_does_not_wait_for_names(world: World) -> None:
    """Only notes name people, so without a notes model a room whose names cannot be read holds nothing up."""
    world.notes.markdown = None
    await world.end_by_leaving(ANN)
    world.room.readable = False
    world.clock.advance(DELAY)

    await world.tick()

    [message] = world.room.transcripts
    assert message.body == "Call · 1 min"


@pytest.mark.asyncio
async def test_a_message_still_not_posted_a_day_after_its_call_is_given_up(world: World) -> None:
    """A room the router cannot read for a day gets no message, and the call's lines are not kept any longer."""
    call_id = await world.end_by_leaving(ANN)
    world.room.readable = False
    world.clock.advance(DELAY)
    await world.tick()
    world.clock.advance(86_390 - DELAY)
    await world.tick()
    assert world.store.lines(call_id) != []

    world.clock.advance(60)
    await world.tick()
    world.room.readable = True
    world.clock.advance(60)
    await world.tick()

    assert world.room.transcripts == []
    assert world.store.lines(call_id) == []
    stored = world.store.call(call_id)
    assert stored is not None
    assert (stored.transcript_done_at, stored.transcript_event_id) == (START + 86_460, None)


@pytest.mark.asyncio
async def test_a_message_not_posted_within_a_day_of_the_end_is_given_up_before_any_attempt(world: World) -> None:
    """After MindRoom was down for over a day, no notes are written and nothing is posted; the lines go at once."""
    ended = await world.end_by_leaving(ANN)
    live = await world.service.join(OTHER_ROOM, BOB)
    world.clock.advance(5)
    await world.say(live.id, BOB)
    world.clock.advance(86_400)

    world.restart()
    await world.tick()
    assert world.store.lines(ended) == []
    world.clock.advance(61)
    await world.tick()
    world.clock.advance(DELAY)
    await world.tick()

    assert world.room.transcripts == []
    assert world.notes.transcripts == []
    for call_id, ended_at in ((ended, START + 10), (live.id, START + 15)):
        stored = world.store.call(call_id)
        assert stored is not None
        assert (stored.ended_at, stored.transcript_event_id) == (ended_at, None)
        assert stored.transcript_done_at is not None
        assert world.store.lines(call_id) == []


@pytest.mark.asyncio
async def test_a_post_still_under_way_a_day_after_the_end_is_stopped_and_its_message_given_up(world: World) -> None:
    """A post that stalls, as an upload can, is stopped once the day is up: the lines go, and nothing is posted later."""
    world.room.transcript_gate = asyncio.Event()
    call_id = await world.end_by_leaving(ANN)
    world.clock.advance(DELAY)
    await world.service.tick()
    await world.room.transcript_started.wait()
    world.clock.advance(86_400)

    await world.service.tick()
    world.room.transcript_gate.set()
    await world.settled()

    assert world.room.transcripts == []
    assert world.store.lines(call_id) == []
    stored = world.store.call(call_id)
    assert stored is not None
    assert (stored.transcript_done_at, stored.transcript_event_id) == (START + 10 + DELAY + 86_400, None)


@pytest.mark.asyncio
async def test_a_row_edit_still_under_way_a_day_after_the_end_is_stopped_though_the_message_was_posted(
    world: World,
) -> None:
    """The day's cutoff stops every write still under way, the row's edit for a posted message too, so none lands later."""
    await world.end_by_leaving(ANN)
    world.room.edit_gate = asyncio.Event()
    world.room.edit_started = asyncio.Event()
    world.clock.advance(DELAY)
    await world.service.tick()
    await world.room.edit_started.wait()
    world.clock.advance(86_400)

    await world.service.tick()
    world.room.edit_gate.set()
    await world.settled()

    assert len(world.room.transcripts) == 1
    assert [edit.transcript_event_id for edit in world.room.row_edits] == [None]


@pytest.mark.asyncio
async def test_notes_written_after_the_day_is_up_are_not_posted(world: World) -> None:
    """Each write checks the day first: notes that come back after it leave the message to be given up, not posted."""
    world.notes.gate = asyncio.Event()
    call_id = await world.end_by_leaving(ANN)
    world.clock.advance(DELAY)
    await world.service.tick()
    await world.notes.started.wait()
    world.clock.advance(86_400)

    world.notes.gate.set()
    await world.settled()
    assert world.room.transcripts == []
    await world.tick()

    assert world.room.transcripts == []
    assert world.store.lines(call_id) == []


@pytest.mark.asyncio
async def test_while_off_only_a_day_without_word_ends_a_call_or_gives_up_its_message_and_nothing_goes_to_matrix(
    world: World,
) -> None:
    """Off, a call not heard from for a day ends then, and a message not posted a day after its call's end goes."""
    pending = await world.end_by_leaving(ANN)
    live = await world.service.join(OTHER_ROOM, BOB)
    world.clock.advance(5)
    await world.say(live.id, BOB)
    await world.settled()
    sent = (list(world.room.rows), list(world.room.row_edits), list(world.room.transcripts))
    world.clock.advance(86_395)

    await world.service.tick_while_off()

    given_up = world.store.call(pending)
    assert given_up is not None
    assert (given_up.transcript_done_at, given_up.transcript_event_id) == (world.clock.now, None)
    assert world.store.lines(pending) == []
    still_live = world.store.call(live.id)
    assert still_live is not None
    assert still_live.ended_at is None
    assert len(world.store.lines(live.id)) == 1
    world.clock.advance(5)
    await world.service.tick_while_off()
    ended = world.store.call(live.id)
    assert ended is not None
    assert (ended.ended_at, ended.transcript_done_at) == (START + 15, world.clock.now)
    assert world.store.lines(live.id) == []
    assert (world.room.rows, world.room.row_edits, world.room.transcripts) == sent


@pytest.mark.asyncio
async def test_off_for_less_than_a_day_changes_nothing_and_back_on_calls_carry_on(world: World) -> None:
    """Off, every call stays as it was; back on, a call nobody checks in to ends at its last check-in, and each message posts."""
    pending = await world.end_by_leaving(ANN)
    live = await world.service.join(OTHER_ROOM, BOB)
    world.clock.advance(5)
    await world.say(live.id, BOB)
    await world.settled()
    kept = (world.store.calls(), world.store.lines(pending), world.store.lines(live.id))
    world.clock.advance(3_600)

    await world.service.tick_while_off()

    assert (world.store.calls(), world.store.lines(pending), world.store.lines(live.id)) == kept
    assert world.room.transcripts == []
    await world.tick()
    ended = world.store.call(live.id)
    assert ended is not None
    assert ended.ended_at == START + 15
    assert sorted(message.call_id for message in world.room.transcripts) == sorted([pending, live.id])


@pytest.mark.asyncio
async def test_while_off_a_call_that_cannot_be_checked_holds_up_no_other(
    world: World,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A call whose check fails is logged, and the calls after it are still held to the day."""
    first = await world.end_by_leaving(ANN)
    second = await world.service.join(OTHER_ROOM, BOB)
    await world.say(second.id, BOB)
    await world.service.leave(second.id, BOB)
    await world.settled()
    world.clock.advance(86_400)
    real_finish = CallTranscriptStore.finish_transcript

    def finish(
        store: CallTranscriptStore,
        call_id: str,
        *,
        at: float,
        event_id: str | None = None,
        revoke_privacy: bool = False,
    ) -> float | None:
        if call_id == first:
            msg = "disk I/O error"
            raise OSError(msg)
        return real_finish(store, call_id, at=at, event_id=event_id, revoke_privacy=revoke_privacy)

    monkeypatch.setattr(CallTranscriptStore, "finish_transcript", finish)
    with capture_logs() as logs:
        await world.service.tick_while_off()

    assert [log["call_id"] for log in logs if log["event"] == "call_transcript_check_failed"] == [first]
    stored = world.store.call(second.id)
    assert stored is not None
    assert stored.transcript_done_at == world.clock.now
    assert world.store.lines(second.id) == []
    assert world.store.lines(first) != []


@pytest.mark.asyncio
async def test_the_message_of_a_call_in_a_room_the_router_left_is_given_up(world: World) -> None:
    """Once the router is no longer in the room, the message is not written or posted, and its lines are deleted."""
    call_id = await world.end_by_leaving(ANN, BOB)
    world.room.router_in_room = False
    world.clock.advance(DELAY)

    await world.tick()

    assert world.room.transcripts == []
    assert world.notes.transcripts == []
    assert world.store.lines(call_id) == []
    stored = world.store.call(call_id)
    assert stored is not None
    assert stored.transcript_done_at is not None
    assert stored.transcript_event_id is None


@pytest.mark.asyncio
async def test_the_message_of_a_call_in_a_room_the_router_may_not_post_in_is_given_up(world: World) -> None:
    """A message the router may not post is given up as soon as it is due: no notes, no upload, its lines deleted."""
    call_id = await world.end_by_leaving(ANN, BOB)
    world.room.router_posts = False
    world.clock.advance(DELAY)

    await world.tick()

    assert world.room.transcripts == []
    assert world.notes.transcripts == []
    assert world.store.lines(call_id) == []
    stored = world.store.call(call_id)
    assert stored is not None
    assert (stored.transcript_done_at, stored.transcript_event_id) == (world.clock.now, None)


@pytest.mark.asyncio
async def test_a_router_that_may_never_post_sends_nothing_and_gives_up_the_message_once_due(world: World) -> None:
    """Without permission to post, no row is tried while the call runs, and the message is given up once it falls due."""
    world.room.router_posts = False
    call = await world.service.join(ROOM, ANN)
    world.clock.advance(5)
    await world.say(call.id, ANN)
    await world.service.leave(call.id, ANN)
    await world.settled()
    assert world.store.lines(call.id) != []

    with capture_logs() as logs:
        for _ in range(4):
            world.clock.advance(15)
            await world.tick()

    assert (world.room.row_attempts, world.room.edit_started.is_set()) == (0, False)
    assert (world.room.rows, world.room.row_edits, world.room.transcripts, world.notes.transcripts) == ([], [], [], [])
    assert world.store.lines(call.id) == []
    stored = world.store.call(call.id)
    assert stored is not None
    assert (stored.transcript_done_at, stored.transcript_event_id) == (START + 65, None)
    assert [log["reason"] for log in logs if log["event"] == "call_transcript_given_up"] == ["poster-may-not-post"]


@pytest.mark.asyncio
async def test_a_router_that_may_no_longer_post_by_the_end_sends_no_edit_and_gives_up_the_message(world: World) -> None:
    """Permission lost during the call: the end's edit is not tried, and the message is given up once it falls due."""
    call = await world.service.join(ROOM, ANN)
    await world.settled()
    assert world.room.rows == [(ROOM, call.id)]
    world.clock.advance(5)
    await world.say(call.id, ANN)
    world.room.router_posts = False
    await world.service.leave(call.id, ANN)
    await world.settled()

    with capture_logs() as logs:
        for _ in range(4):
            world.clock.advance(15)
            await world.tick()

    assert (world.room.edit_started.is_set(), world.room.row_edits, world.room.transcripts) == (False, [], [])
    assert world.notes.transcripts == []
    assert world.store.lines(call.id) == []
    stored = world.store.call(call.id)
    assert stored is not None
    assert (stored.transcript_done_at, stored.transcript_event_id, stored.row_edit) == (START + 65, None, None)
    assert [log["reason"] for log in logs if log["event"] == "call_transcript_given_up"] == ["poster-may-not-post"]


@pytest.mark.asyncio
async def test_every_call_logs_how_long_people_spoke_once_its_lines_are_deleted(world: World) -> None:
    """Posted, with nothing to post, or given up, each call logs its seconds of speech once, as its lines go."""
    with capture_logs() as logs:
        posted = await world.end_by_leaving(ANN)
        world.clock.advance(DELAY)
        await world.tick()
        silent = await world.service.join(ROOM, BOB)
        await world.service.pause(silent.id, BOB, paused=True)
        world.clock.advance(5)
        await world.service.leave(silent.id, BOB)
        world.clock.advance(DELAY)
        await world.tick()
        world.room.router_in_room = False
        given_up = await world.end_by_leaving(ANN, BOB)
        world.clock.advance(DELAY)
        await world.tick()

    assert [(log["event"], log["call_id"], log["speech_seconds"]) for log in logs if "speech_seconds" in log] == [
        ("call_transcript_finished", posted, 2.0),
        ("call_transcript_finished", silent.id, 0.0),
        ("call_transcript_given_up", given_up, 4.0),
    ]


@pytest.mark.asyncio
async def test_the_live_call_reads_without_names_while_they_cannot_be_read(world: World) -> None:
    """A live call whose names cannot be read is still answered, with no name for anyone."""
    await world.service.join(ROOM, ANN)
    world.room.ready = False

    live = await world.service.live(ROOM, ANN)

    assert live.names == {ANN: None}


@pytest.mark.asyncio
async def test_the_transcript_message_is_posted_once(world: World) -> None:
    """Checks running together post it once, and a restart after posting does not post it again."""
    await world.end_by_leaving(ANN)
    world.clock.advance(DELAY)

    await asyncio.gather(world.tick(), world.tick())
    world.restart()
    world.clock.advance(300)
    await world.tick()

    assert len(world.room.transcripts) == 1


@pytest.mark.asyncio
async def test_a_transcript_due_before_a_restart_is_posted_after_it(world: World) -> None:
    """What was said is on disk, so the message survives a restart before it was posted."""
    call_id = await world.end_by_leaving(ANN)
    world.restart()
    world.clock.advance(DELAY)

    await world.tick()

    [message] = world.room.transcripts
    assert message.call_id == call_id
    assert message.transcript.turns == (_Turn(sender=ANN, text="Hello there"),)


@pytest.mark.asyncio
async def test_destination_personal_audience_change_is_not_an_explicit_shared_choice(world: World) -> None:
    """An invited third party cannot turn a recognized personal destination into a shared one."""
    world.room.known_personal = True
    world.room.members = {ANN, AGENT}
    assert await world.service.destination(ROOM, ANN) is True
    world.room.members.add(BOB)

    await _refused("forbidden", lambda: world.service.destination(ROOM, ANN))
    await _refused("forbidden", lambda: world.service.join(ROOM, ANN, source_kind="external", personal_only=True))
    await _refused("forbidden", lambda: world.service.join(ROOM, ANN, source_kind="external"))
    assert world.store.live_call(ROOM) is None


@pytest.mark.asyncio
async def test_destination_does_not_admit_a_call_after_the_room_changes(world: World) -> None:
    """Enabling encryption after a successful preflight is still caught at admission."""
    assert await world.service.destination(ROOM, ANN) is False
    world.room.encrypted = True
    await _refused("forbidden", lambda: world.service.destination(ROOM, ANN))
    await _refused("forbidden", lambda: world.service.join(ROOM, ANN, source_kind="external"))
    assert world.store.live_call(ROOM) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", ["reserve", "heartbeat", "live", "delivery"])
@pytest.mark.parametrize("change", ["encrypted", "owner-post", "poster-post", "personal", "owner-left"])
async def test_shared_capture_requires_ongoing_eligibility(world: World, entry: str, change: str) -> None:
    """A confirmed loss at any boundary ends capture and discards its text, even if access is restored."""
    call = await world.service.join(ROOM, ANN, source_kind="external")
    world.clock.advance(5)
    await world.say(call.id, ANN)
    if entry == "delivery":
        await world.service.leave(call.id, ANN)
    await world.settled()
    original_room = replace(world.room)
    if change == "encrypted":
        world.room.encrypted = True
    elif change == "owner-post":
        world.room.posters = {BOB}
    elif change == "poster-post":
        world.room.router_posts = False
    elif change == "personal":
        world.room.known_personal = True
    else:
        world.room.members = {BOB}

    refusal = "not-found" if change == "owner-left" else "forbidden"
    if entry == "reserve":
        await _refused(refusal, lambda: world.service.reserve_upload(call.id, ANN))
    elif entry == "heartbeat":
        await _refused(refusal, lambda: world.service.heartbeat_external(ROOM, ANN, call.id))
    elif entry == "live":
        await _refused(refusal, lambda: world.service.live(ROOM, ANN))
    else:
        world.clock.advance(DELAY)
        await world.tick()

    stored = world.store.call(call.id)
    assert stored is not None
    assert stored.privacy_revoked
    assert stored.ended_at is not None
    assert world.store.lines(call.id) == []
    world.room = original_room
    world.restart()
    world.clock.advance(DELAY)
    await world.tick()
    assert world.room.transcripts == world.room.titled == []
    assert world.notes.transcripts == []


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["guest", "replacement", "unavailable", "shared-unavailable"])
async def test_external_delivery_revalidates_destination_after_restart(world: World, change: str) -> None:
    """A restart cannot turn personal consent into shared consent, even with an otherwise valid new assistant."""
    unavailable = change.endswith("unavailable")
    personal = change != "shared-unavailable"
    if not personal:
        world.notes.markdown = None  # Without notes, unreadable names alone cannot delay a shared transcript.
    world.room.members = {ANN, AGENT}
    call = await world.service.join(ROOM, ANN, source_kind="external", personal_only=personal)
    world.clock.advance(5)
    await world.say(call.id, ANN)
    await world.service.leave(call.id, ANN)
    await world.settled()
    world.restart()
    if change == "guest":
        world.room.members.add(BOB)
    elif change == "replacement":
        world.room.personal_assistant = CAROL
        world.room.members = {ANN, CAROL}
    else:
        world.room.readable = False
    world.clock.advance(DELAY)
    await world.tick()

    assert world.room.transcripts == world.room.titled == []
    assert world.notes.transcripts == []
    assert bool(world.store.lines(call.id)) == unavailable
    world.room.members = {ANN, AGENT}
    world.room.personal_assistant = AGENT
    world.room.readable = True
    world.clock.advance(61)
    await world.tick()
    assert [message.call_id for message in world.room.transcripts] == ([call.id] if unavailable else [])
    assert [edit.transcript_event_id for edit in world.room.row_edits if edit.transcript_event_id] == (
        ["$transcript-1"] if unavailable else []
    )
    assert world.room.titled == []  # A delayed retitle must not expose private notes.


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["guest", "guest-seen-by-heartbeat", "unavailable"])
async def test_personal_row_retry_requires_the_original_private_audience(world: World, change: str) -> None:
    """A failed row send retries after an outage, never after the private audience is known to have changed."""
    world.room.members = {ANN, AGENT}
    world.room.row_gate = asyncio.Event()
    call = await world.service.join(ROOM, ANN, source_kind="external", app_name="Example Call", personal_only=True)
    await world.room.row_started.wait()
    world.room.router_posts = False
    world.room.row_gate.set()
    await world.settled()
    assert world.room.row_attempts == 1
    assert world.room.rows == []
    world.room.router_posts = True
    world.clock.advance(5)
    await world.say(call.id, ANN)

    if change == "unavailable":
        world.room.readable = False
    else:
        world.room.members.add(BOB)
        if change == "guest-seen-by-heartbeat":
            await _refused("forbidden", lambda: world.service.heartbeat_external(ROOM, ANN, call.id))
            assert world.store.lines(call.id) == []
            world.room.members.remove(BOB)  # Consent does not return with the original audience.
    world.restart()
    world.clock.advance(55)
    await world.tick()

    assert world.room.rows == []
    assert bool(world.store.lines(call.id)) == (change == "unavailable")
    world.room.readable = True
    world.room.members = {ANN, AGENT}
    world.restart()
    world.clock.advance(61)
    await world.tick()
    assert world.room.rows == ([(ROOM, call.id)] if change == "unavailable" else [])


@pytest.mark.asyncio
async def test_personal_row_edit_rechecks_after_post_preparation(world: World) -> None:
    """A row already posted to the private pair isn't edited into a wider audience."""
    world.room.members = {ANN, AGENT}
    call = await world.service.join(ROOM, ANN, source_kind="external", app_name="Example Call", personal_only=True)
    await world.settled()
    assert world.room.rows == [(ROOM, call.id)]
    world.room.edit_gate = asyncio.Event()
    await world.service.leave(call.id, ANN)
    await world.room.edit_started.wait()
    world.room.members.add(BOB)
    world.room.edit_gate.set()
    await world.settled()

    assert world.room.row_edits == []
    world.room.members.remove(BOB)
    world.restart()
    world.clock.advance(61)
    await world.tick()
    assert world.room.row_edits == []


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["posting-power", "private-guest", "unavailable"])
async def test_external_delivery_rechecks_before_preparation_after_notes(world: World, change: str) -> None:
    """A change during notes must not hand content to Matrix, even without another API request."""
    private = change == "private-guest"
    world.room.members = {ANN, AGENT}
    call = await world.service.join(ROOM, ANN, source_kind="external", personal_only=private)
    world.clock.advance(5)
    await world.say(call.id, ANN)
    await world.service.leave(call.id, ANN)
    await world.settled()
    release = world.notes.gate = asyncio.Event()
    world.clock.advance(DELAY)
    await world.service.tick()
    try:
        async with asyncio.timeout(5):
            await world.notes.started.wait()
        if private:
            world.room.members.add(BOB)
        elif change == "posting-power":
            world.room.posters.remove(ANN)
        else:
            world.room.readable = False
    finally:
        release.set()
        await world.settled()

    assert not world.room.transcript_started.is_set()  # The Matrix adapter can upload media as soon as it starts.
    assert world.room.transcripts == world.room.titled == []
    stored = world.store.call(call.id)
    assert stored is not None
    assert stored.transcript_event_id is None
    assert [edit.transcript_event_id for edit in world.room.row_edits] == [None]
    unavailable = change == "unavailable"
    assert stored.privacy_revoked is not unavailable
    assert (stored.retry_at is not None) is unavailable
    assert bool(world.store.lines(call.id)) is unavailable

    world.room.members = {ANN, AGENT}
    world.room.posters.add(ANN)
    world.room.readable = True
    world.clock.advance(61)
    await world.tick()
    assert [message.call_id for message in world.room.transcripts] == ([call.id] if unavailable else [])
    assert [edit.transcript_event_id for edit in world.room.row_edits] == (
        [None, "$transcript-1"] if unavailable else [None]
    )
    assert [event_id for _, event_id in world.room.titled] == (["$transcript-1"] if unavailable else [])
    assert len(world.notes.transcripts) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("personal", [True, False])
async def test_external_delivery_rechecks_after_post_preparation(world: World, personal: bool) -> None:
    """Changing the room while a message is prepared must prevent sending the prepared speech and notes."""
    world.room.members = {ANN, AGENT}
    call = await world.service.join(ROOM, ANN, source_kind="external", personal_only=personal)
    world.clock.advance(5)
    await world.say(call.id, ANN)
    await world.service.leave(call.id, ANN)
    await world.settled()
    world.room.transcript_gate = asyncio.Event()
    world.clock.advance(DELAY)
    await world.service.tick()
    await world.room.transcript_started.wait()
    if personal:
        world.room.members.add(BOB)
    else:
        world.room.encrypted = True
    world.room.transcript_gate.set()
    await world.settled()

    assert world.room.transcripts == world.room.titled == []
    assert world.store.lines(call.id) == []


@pytest.mark.asyncio
async def test_revoked_capture_restarts_without_repairing_its_already_posted_row(world: World) -> None:
    """Losing only the recorder's write power ends capture without authorizing a Matrix close, even after restart."""
    call = await world.service.join(ROOM, ANN, source_kind="external")
    await world.settled()
    world.clock.advance(5)
    await world.say(call.id, ANN)
    assert world.room.rows == [(ROOM, call.id)]

    world.room.posters.remove(ANN)
    await _refused("forbidden", lambda: world.service.heartbeat_external(ROOM, ANN, call.id))
    world.room.posters.add(ANN)
    world.restart()
    await _refused("not-found", lambda: world.service.reserve_upload(call.id, ANN))
    world.clock.advance(2 * DELAY + 1)
    await world.tick()

    stored = world.store.call(call.id)
    assert stored is not None
    assert stored.privacy_revoked
    assert stored.ended_at == stored.transcript_done_at == START + 5
    assert stored.row_event_id == "$row-1"
    assert (stored.row_edit, stored.transcript_event_id, stored.retry_at) == (None, None, None)
    assert world.room.row_attempts == 1
    assert not world.room.edit_started.is_set()
    assert not world.room.transcript_started.is_set()
    assert world.room.transcripts == world.room.titled == world.notes.transcripts == []
    assert world.store.lines(call.id) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("pending", ["names", "notes", "send-answer"])
async def test_revocation_blocks_deferred_content_after_an_await(world: World, pending: str) -> None:
    """A late upload request observes revocation even when Stop has already started the final transcript."""
    call = await world.service.join(ROOM, ANN, source_kind="external")
    world.clock.advance(5)
    await world.say(call.id, ANN)
    await world.service.leave(call.id, ANN)
    await world.settled()
    world.clock.advance(DELAY)
    release = asyncio.Event()
    if pending == "names":
        world.room.names_gate = release
        started = world.room.names_started
    elif pending == "notes":
        world.notes.gate = release
        started = world.notes.started
    else:
        world.room.transcript_answer_gate = release
        started = world.room.transcript_sent

    await world.service.tick()
    try:
        async with asyncio.timeout(5):
            await started.wait()
            world.room.posters.remove(ANN)
            await _refused("forbidden", lambda: world.service.reserve_upload(call.id, ANN))
            world.room.posters.add(ANN)  # Only the durable decision can deny the next action.
    finally:
        release.set()
        await world.settled()

    stored = world.store.call(call.id)
    assert stored is not None
    assert stored.privacy_revoked
    assert (stored.row_edit, stored.transcript_event_id, stored.retry_at) == ("ended", None, None)
    assert world.store.lines(call.id) == []
    assert bool(world.notes.transcripts) == (pending != "names")
    # No call to the Matrix adapter means it cannot prepare or upload a sidecar.
    assert world.room.transcript_started.is_set() == (pending == "send-answer")
    assert [message.call_id for message in world.room.transcripts] == ([call.id] if pending == "send-answer" else [])
    assert world.room.titled == []
    assert [edit.transcript_event_id for edit in world.room.row_edits] == [None]


# Pause


@pytest.mark.asyncio
async def test_anyone_in_the_call_pauses_for_everyone_and_anyone_resumes(world: World) -> None:
    """While paused, everyone's speech is refused, including a stretch said before the pause but arriving during it."""
    call = await world.service.join(ROOM, ANN)
    await world.service.join(ROOM, BOB)
    world.clock.advance(30)

    paused = await world.service.pause(call.id, ANN, paused=True)
    assert paused.paused_by == ANN
    await _refused("paused", lambda: world.say(call.id, BOB, ago=20))
    await _refused("paused", lambda: world.say(call.id, ANN, ago=20))

    world.clock.advance(10)
    resumed = await world.service.pause(call.id, BOB, paused=False)
    assert resumed.paused_by is None
    world.clock.advance(5)
    line = await world.say(call.id, BOB, ago=3)
    assert line.kind == "speech"


@pytest.mark.asyncio
async def test_each_pause_shows_once_as_a_gap_under_whoever_paused(world: World) -> None:
    """Pausing a paused call changes nothing; resuming writes one gap from when the pause began."""
    call = await world.service.join(ROOM, ANN)
    await world.service.join(ROOM, BOB)
    world.clock.advance(30)

    await world.service.pause(call.id, ANN, paused=True)
    world.clock.advance(5)
    again = await world.service.pause(call.id, BOB, paused=True)
    world.clock.advance(5)
    await world.service.pause(call.id, BOB, paused=False)
    await world.service.pause(call.id, ANN, paused=False)

    assert again.paused_by == ANN
    [gap] = world.store.lines(call.id)
    assert (gap.user_id, gap.said_at, gap.seconds, gap.kind, gap.reason) == (ANN, START + 30, 10.0, "gap", "paused")


@pytest.mark.asyncio
async def test_a_stretch_that_overlapped_a_pause_is_refused_whenever_it_arrives(world: World) -> None:
    """Speech said during any part of a pause never gets in, even uploaded after it; speech after it does."""
    call = await world.service.join(ROOM, ANN)
    await world.service.join(ROOM, BOB)
    world.clock.advance(28)
    before = await world.say(call.id, BOB, ago=1, seconds=1)
    world.clock.advance(2)
    await world.service.pause(call.id, ANN, paused=True)
    world.clock.advance(10)
    await world.service.pause(call.id, ANN, paused=False)
    world.clock.advance(20)
    await world.service.join(ROOM, BOB)

    await _refused("paused", lambda: world.say(call.id, BOB, ago=31, seconds=2))
    await _refused("paused", lambda: world.say(call.id, BOB, ago=25, seconds=2))
    await _refused("paused", lambda: world.say(call.id, BOB, ago=21, seconds=2))
    await _refused("paused", lambda: world.say(call.id, BOB, ago=33, seconds=2))
    after = await world.say(call.id, BOB, ago=19, seconds=2)

    assert (before.kind, after.kind) == ("speech", "speech")
    await world.service.leave(call.id, ANN)
    await world.service.leave(call.id, BOB)
    await _refused("paused", lambda: world.say(call.id, BOB, ago=25, seconds=2))


@pytest.mark.asyncio
async def test_external_pause_history_survives_a_restart(world: World) -> None:
    """No uploads during an active pause; after restart only audio overlapping either gap is refused."""
    call = await world.service.join(ROOM, ANN, source_kind="external")
    await world.settled()
    world.clock.advance(30)
    await world.service.pause(call.id, ANN, paused=True)
    await _refused("paused", lambda: world.say(call.id, ANN, ago=10))  # [20, 22) predates the open pause.
    world.clock.advance(10)
    await world.service.pause(call.id, ANN, paused=False)
    world.clock.advance(5)
    await world.service.pause(call.id, ANN, paused=True)
    world.clock.advance(5)
    await world.service.pause(call.id, ANN, paused=False)
    world.restart()
    world.clock.advance(5)

    await _refused("paused", lambda: world.say(call.id, ANN, ago=16))  # [39, 41) crosses the first pause.
    await _refused("paused", lambda: world.say(call.id, ANN, ago=11))  # [44, 46) crosses the second pause.
    assert world.transcriber.requests == []
    between = await world.say(call.id, ANN, ago=15)
    assert (between.kind, between.said_at, between.seconds) == ("speech", START + 40, 2)


@pytest.mark.asyncio
async def test_external_pre_pause_speech_respects_the_post_end_window(world: World) -> None:
    """Pre-pause audio can arrive after leaving, but not at the 30-second deadline."""
    call = await world.service.join(ROOM, ANN, source_kind="external")
    world.clock.advance(30)
    await world.service.pause(call.id, ANN, paused=True)
    world.clock.advance(10)
    await world.service.pause(call.id, ANN, paused=False)
    world.clock.advance(5)
    await world.service.leave(call.id, ANN)
    await world.settled()
    world.clock.advance(5)

    late = await world.say(call.id, ANN, ago=30)
    assert late.said_at == START + 20
    await _refused("forbidden", lambda: world.say(call.id, ANN, ago=5))  # At the call's end.
    world.clock.advance(DELAY - 5)
    await _refused("forbidden", lambda: world.say(call.id, ANN, ago=55))  # Same pre-pause clip.
    assert world.transcriber.requests == [(call.id, ANN, 2.0)]


@pytest.mark.asyncio
async def test_a_pause_lasts_until_someone_resumes_or_the_call_ends(world: World) -> None:
    """Whoever paused leaving or dropping out changes nothing; the end of the call ends the pause with its gap."""
    call = await world.service.join(ROOM, ANN)
    await world.service.join(ROOM, BOB)
    await world.service.pause(call.id, ANN, paused=True)
    world.clock.advance(10)
    await world.service.leave(call.id, ANN)
    for _ in range(4):
        world.clock.advance(20)
        await world.service.join(ROOM, BOB)
    await world.tick()

    live = await world.service.live(ROOM, BOB)
    assert live.call is not None
    assert (live.call.members, live.call.paused_by) == ((BOB,), ANN)
    assert live.names == {ANN: "Ann", BOB: "Bob"}
    await _refused("paused", lambda: world.say(call.id, BOB, ago=1, seconds=0.5))

    await world.service.leave(call.id, BOB)

    [gap] = world.store.lines(call.id)
    assert (gap.user_id, gap.reason, gap.said_at, gap.seconds) == (ANN, "paused", START, 90.0)
    stored = world.store.call(call.id)
    assert stored is not None
    assert stored.paused_by is None


@pytest.mark.asyncio
async def test_a_pause_survives_a_restart_and_shows_once(world: World) -> None:
    """After a restart speech is still refused while paused, and resuming writes the one gap from its start."""
    call = await world.service.join(ROOM, ANN)
    await world.service.join(ROOM, BOB)
    world.clock.advance(10)
    await world.service.pause(call.id, ANN, paused=True)
    world.clock.advance(10)

    world.restart()
    await _refused("paused", lambda: world.say(call.id, BOB, ago=2))
    live = await world.service.live(ROOM, BOB)
    assert live.call is not None
    assert live.call.paused_by == ANN
    world.clock.advance(10)
    await world.service.pause(call.id, ANN, paused=False)
    await world.service.pause(call.id, ANN, paused=False)

    lines = (await world.service.live(ROOM, BOB)).lines
    assert [(line.reason, line.said_at, line.seconds) for line in lines] == [("paused", START + 10, 20.0)]


@pytest.mark.asyncio
async def test_only_someone_in_the_call_can_pause_or_resume_it(world: World) -> None:
    """A room member whose app is not in the call can do neither, and an ended call cannot be paused."""
    call = await world.service.join(ROOM, ANN)
    await world.service.pause(call.id, ANN, paused=True)

    await _refused("forbidden", lambda: world.service.pause(call.id, CAROL, paused=False))
    await _refused("forbidden", lambda: world.service.pause(call.id, CAROL, paused=True))

    live = (await world.service.live(ROOM, ANN)).call
    assert live is not None
    assert (live.members, live.paused_by) == ((ANN,), ANN)
    await world.service.leave(call.id, ANN)
    await _refused("forbidden", lambda: world.service.pause(call.id, ANN, paused=True))
    await _refused("forbidden", lambda: world.service.pause(call.id, ANN, paused=False))


# Speech


@pytest.mark.asyncio
async def test_speech_from_someone_in_the_call_becomes_a_line(world: World) -> None:
    """A stretch is transcribed under its speaker, timed by when it was said and its header's length."""
    call = await world.service.join(ROOM, ANN)
    world.clock.advance(30)
    world.transcriber.segments = (SpeechSegment(500, 1500, "Hello there", 1),)  # Ignored on a native call.

    line = await world.say(call.id, ANN, ago=5, seconds=2.5)

    assert (line.call_id, line.user_id, line.said_at, line.seconds, line.kind, line.text, line.reason) == (
        call.id,
        ANN,
        START + 25,
        2.5,
        "speech",
        "Hello there",
        None,
    )
    assert line.remote_speaker is None
    assert world.transcriber.requests == [(call.id, ANN, 2.5)]
    assert world.store.lines(call.id) == [line]


@pytest.mark.asyncio
async def test_a_stretch_is_never_placed_after_it_arrived_or_before_the_call(world: World) -> None:
    """A device clock ahead or behind cannot move a stretch past its arrival or before the call began."""
    call = await world.service.join(ROOM, ANN)
    world.clock.advance(30)

    ahead = await world.say(call.id, ANN, ago=-10, seconds=2)
    behind = await world.say(call.id, ANN, ago=3_600, seconds=2)

    assert ahead.said_at == START + 28
    assert behind.said_at == START


@pytest.mark.asyncio
async def test_speech_from_someone_not_in_the_call_is_refused(world: World) -> None:
    """Only a person whose app is in the call may add speech to it."""
    call = await world.service.join(ROOM, ANN)
    await world.service.join(ROOM, BOB)

    await _refused("forbidden", lambda: world.say(call.id, CAROL))
    await world.service.leave(call.id, BOB)
    await _refused("forbidden", lambda: world.say(call.id, BOB))
    world.clock.advance(61)
    await _refused("forbidden", lambda: world.say(call.id, ANN))
    assert world.transcriber.requests == []


@pytest.mark.parametrize(
    ("audio", "code"),
    [
        (_wav(30.5), "too-large"),
        (_wav(16, rate=48_000), "too-large"),
        (b"OggS" + b"\x00" * 100, "invalid"),
        (b"", "invalid"),
    ],
    ids=["longer-than-30s", "larger-than-1MB", "not-wav", "empty"],
)
@pytest.mark.asyncio
async def test_speech_must_be_a_wav_of_at_most_30_seconds_and_1_mb(world: World, audio: bytes, code: str) -> None:
    """Audio that is too long, too big or not a 16-bit mono WAV is refused before anything is transcribed."""
    call = await world.service.join(ROOM, ANN)
    world.clock.advance(40)

    await _refused(code, lambda: world.service.speech(call.id, ANN, audio=audio, started_at=world.clock.now - 31))

    assert world.transcriber.requests == []
    line = await world.say(call.id, ANN, ago=30, seconds=30)
    assert line.seconds == 30.0


@pytest.mark.asyncio
async def test_one_upload_at_a_time_per_person(world: World) -> None:
    """A second upload while the first is being transcribed is refused with when to try again."""
    world.transcriber.gate = asyncio.Event()
    call = await world.service.join(ROOM, ANN)
    await world.service.join(ROOM, BOB)
    world.clock.advance(30)
    reserved = await world.service.reserve_upload(call.id, ANN)
    reserved.sent = True
    first = asyncio.create_task(world.say(call.id, ANN))
    await world.transcriber.started.wait()

    refused = await _refused("too-many-requests", lambda: world.service.reserve_upload(call.id, ANN))
    assert refused.retry_after == 3
    await world.service.reserve_upload(call.id, BOB)
    world.transcriber.gate.set()

    assert (await first).user_id == ANN
    world.service.release_upload(ANN, reserved)
    await world.service.reserve_upload(call.id, ANN)


@pytest.mark.asyncio
async def test_an_upload_slot_is_free_again_25_seconds_after_it_was_taken(world: World) -> None:
    """Chat gives up on an upload after 30 seconds, so a slot held 25 seconds is taken by the person's next stretch.

    The stretch still being transcribed is written once it is, and giving its slot back frees none taken since.
    """
    world.transcriber.gate = asyncio.Event()
    call = await world.service.join(ROOM, ANN)
    world.clock.advance(30)
    stuck = await world.service.reserve_upload(call.id, ANN)
    stuck.sent = True
    first = asyncio.create_task(world.say(call.id, ANN))
    await world.transcriber.started.wait()

    world.clock.advance(24.9)
    await _refused("too-many-requests", lambda: world.service.reserve_upload(call.id, ANN))
    world.clock.advance(0.1)
    taken = await world.service.reserve_upload(call.id, ANN)
    taken.sent = True
    second = asyncio.create_task(world.say(call.id, ANN))
    world.transcriber.gate.set()
    lines = await asyncio.gather(first, second)
    world.service.release_upload(ANN, stuck)

    assert [line.text for line in lines] == ["Hello there", "Hello there"]
    await _refused("too-many-requests", lambda: world.service.reserve_upload(call.id, ANN))
    world.service.release_upload(ANN, taken)
    await world.service.reserve_upload(call.id, ANN)


@pytest.mark.asyncio
async def test_the_message_waits_for_each_of_a_persons_stretches_in_flight(world: World) -> None:
    """With two of one person's stretches in flight, the first one written still leaves the message waiting."""
    call = await world.service.join(ROOM, ANN)
    world.clock.advance(10)
    first_gate = world.transcriber.gate = asyncio.Event()
    first = asyncio.create_task(world.say(call.id, ANN))
    await world.transcriber.started.wait()
    world.transcriber.started.clear()
    second_gate = world.transcriber.gate = asyncio.Event()
    second = asyncio.create_task(world.say(call.id, ANN))
    await world.transcriber.started.wait()

    first_gate.set()
    await first
    await world.service.leave(call.id, ANN)
    world.clock.advance(DELAY)
    await world.tick()
    assert world.room.transcripts == []
    second_gate.set()
    await second
    await world.tick()

    [message] = world.room.transcripts
    assert message.transcript.turns == (_Turn(sender=ANN, text="Hello there Hello there"),)


@pytest.mark.asyncio
async def test_at_most_240_stretches_a_minute_per_person(world: World) -> None:
    """The 241st stretch within a minute is refused until the oldest of them is a minute old."""
    call = await world.service.join(ROOM, ANN)
    world.clock.advance(30)
    for _ in range(240):
        await world.say(call.id, ANN, ago=1, seconds=0.25)
        world.clock.advance(0.125)

    refused = await _refused("too-many-requests", lambda: world.say(call.id, ANN, ago=1, seconds=0.25))
    assert refused.retry_after == 30
    await world.service.join(ROOM, BOB)
    assert (await world.say(call.id, BOB, ago=1, seconds=0.25)).kind == "speech"
    world.clock.advance(29)
    refused = await _refused("too-many-requests", lambda: world.say(call.id, ANN, ago=1, seconds=0.25))
    assert refused.retry_after == 1
    world.clock.advance(1)
    assert (await world.say(call.id, ANN, ago=1, seconds=0.25)).kind == "speech"


@pytest.mark.asyncio
async def test_a_stretch_that_fails_to_transcribe_becomes_a_gap(world: World) -> None:
    """Speech-to-text failing leaves a "not transcribed" gap where the stretch was, and the call goes on."""
    world.transcriber.text = None
    call = await world.service.join(ROOM, ANN)
    world.clock.advance(30)

    gap = await world.say(call.id, ANN, ago=4, seconds=3)

    assert (gap.user_id, gap.said_at, gap.seconds, gap.kind, gap.text, gap.reason) == (
        ANN,
        START + 26,
        3.0,
        "gap",
        None,
        "not-transcribed",
    )
    world.transcriber.text = "Still here."
    assert (await world.say(call.id, ANN, ago=1, seconds=0.5)).text == "Still here."


@pytest.mark.asyncio
async def test_a_stretch_in_which_speech_to_text_heard_no_words_adds_nothing(world: World) -> None:
    """No words is not a failure: no line and no gap is written, and the call goes on."""
    world.transcriber.text = ""
    call = await world.service.join(ROOM, ANN)
    world.clock.advance(30)

    nothing = await world.service.speech(call.id, ANN, audio=_wav(1.0), started_at=world.clock.now - 2)

    assert nothing is None
    assert world.store.lines(call.id) == []
    world.transcriber.text = "Still here."
    assert (await world.say(call.id, ANN, ago=1, seconds=0.5)).text == "Still here."


# Late speech


@pytest.mark.asyncio
async def test_speech_said_before_the_end_is_accepted_until_the_transcript_is_posted(world: World) -> None:
    """A late upload of a stretch said in the call joins the transcript; one said after the end never does."""
    call = await world.service.join(ROOM, ANN)
    await world.service.join(ROOM, BOB)
    world.clock.advance(60)
    await world.service.leave(call.id, ANN)
    await world.service.leave(call.id, BOB)
    world.clock.advance(10)

    world.transcriber.text = "Said just before the end."
    late = await world.say(call.id, ANN, ago=12, seconds=2)
    await _refused("forbidden", lambda: world.say(call.id, ANN, ago=9, seconds=2))
    await _refused("forbidden", lambda: world.say(call.id, CAROL, ago=12, seconds=2))
    world.clock.advance(DELAY - 10)
    await world.tick()
    await _refused("forbidden", lambda: world.say(call.id, BOB, ago=DELAY + 5, seconds=2))

    assert late.said_at == START + 58
    [message] = world.room.transcripts
    assert message.transcript.turns == (_Turn(sender=ANN, text="Said just before the end."),)


@pytest.mark.asyncio
async def test_late_speech_from_someone_who_left_before_the_end_is_taken_only_if_said_before_they_left(
    world: World,
) -> None:
    """After the end, a stretch from someone who had left counts only if they began it before leaving."""
    call = await world.service.join(ROOM, ANN)
    await world.service.join(ROOM, BOB)
    world.clock.advance(5)
    await world.service.leave(call.id, ANN)
    world.clock.advance(50)
    await world.service.leave(call.id, BOB)
    world.clock.advance(5)

    await _refused("forbidden", lambda: world.say(call.id, ANN, ago=10))
    late = await world.say(call.id, ANN, ago=57)

    assert late.said_at == START + 3


@pytest.mark.asyncio
async def test_late_speech_is_taken_for_30_seconds_after_the_end_whatever_the_posting_state(world: World) -> None:
    """A late stretch gets in only within 30 seconds of the end, so a retried post repeats exactly its first attempt."""
    world.notes.markdown = None
    world.room.failed_transcript_posts = 1
    call = await world.service.join(ROOM, ANN)
    world.clock.advance(60)
    await world.service.leave(call.id, ANN)
    world.clock.advance(DELAY - 1)
    assert (await world.say(call.id, ANN, ago=DELAY + 1)).said_at == START + 58

    world.clock.advance(1)
    refused = await _refused("forbidden", lambda: world.say(call.id, ANN, ago=DELAY + 2))
    await world.tick()
    assert world.room.transcripts == []
    await _refused("forbidden", lambda: world.say(call.id, ANN, ago=DELAY + 3))
    world.clock.advance(60)
    await world.tick()

    assert refused.message == "It is too late to add to this call's transcript."
    [message] = world.room.transcripts
    assert message.transcript.turns == (_Turn(sender=ANN, text="Hello there"),)


@pytest.mark.asyncio
async def test_the_transcript_waits_for_a_stretch_still_being_transcribed(world: World) -> None:
    """A stretch from the call still at speech-to-text when the message falls due is not left out."""
    call = await world.service.join(ROOM, ANN)
    world.clock.advance(60)
    await world.service.leave(call.id, ANN)
    await world.settled()
    world.transcriber.gate = asyncio.Event()
    world.clock.advance(DELAY - 5)
    upload = asyncio.create_task(world.say(call.id, ANN, ago=DELAY - 3, seconds=1))
    await world.transcriber.started.wait()
    world.clock.advance(5)

    assert await world.tick() == 1
    assert world.room.transcripts == []
    world.transcriber.gate.set()
    await upload
    await world.tick()

    [message] = world.room.transcripts
    assert message.transcript.turns == (_Turn(sender=ANN, text="Hello there"),)


@pytest.mark.asyncio
async def test_external_call_can_end_during_remote_transcription_without_losing_the_batch(world: World) -> None:
    """Inference does not hold the room lock, but finalization waits for all admitted speech."""
    call = await world.service.join(ROOM, ANN, source_kind="external")
    await world.settled()
    world.clock.advance(10)
    world.transcriber.gate = asyncio.Event()
    world.transcriber.segments = (SpeechSegment(0, 1000, "Hello", 1), SpeechSegment(1000, 2000, "there", 2))
    upload = asyncio.create_task(
        world.service.speech(call.id, ANN, audio=_wav(), started_at=START + 6, speaker_role="remote"),
    )
    try:
        await world.transcriber.started.wait()
        await world.service.leave(call.id, ANN)
        world.clock.advance(DELAY)
        await world.tick()
        assert world.room.transcripts == []
    finally:
        world.transcriber.gate.set()
        await upload
    await world.tick()
    [message] = world.room.transcripts
    assert [(turn.text, turn.remote_speaker, turn.offset_seconds) for turn in message.transcript.turns] == [
        ("Hello", 1, 6),
        ("there", 2, 7),
    ]


@pytest.mark.parametrize("slow", ["overlaps_pause", "add_speech"], ids=["being-let-in", "being-written"])
@pytest.mark.asyncio
async def test_a_stretch_still_being_let_in_or_written_when_the_message_falls_due_is_in_it(
    world: World,
    slow: str,
) -> None:
    """A stretch let in before the message fell due is in it, though the store is slow to let it in or write it."""
    loop = asyncio.get_running_loop()
    storing = asyncio.Event()

    class SlowStore(CallTranscriptStore):
        def __getattribute__(self, name: str) -> object:
            """Make the ``slow`` method take half a second, as on a slow disk."""
            attribute = super().__getattribute__(name)
            if name != slow:
                return attribute

            def slowly(*args: object, **kwargs: object) -> object:
                loop.call_soon_threadsafe(storing.set)
                time.sleep(0.5)
                return attribute(*args, **kwargs)

            return slowly

    world.service = CallTranscriptService(
        SlowStore(world.tmp_path),
        world.room,
        world.transcriber,
        world.notes,
        config_provider=lambda: world.config,
        clock=world.clock,
    )
    call = await world.service.join(ROOM, ANN)
    await world.settled()
    world.clock.advance(60)
    world.room.edit_gate = asyncio.Event()
    await world.service.leave(call.id, ANN)
    await world.room.edit_started.wait()
    world.clock.advance(DELAY - 1)
    upload = asyncio.create_task(world.say(call.id, ANN, ago=DELAY + 1, seconds=1))
    await storing.wait()
    world.clock.advance(1)

    world.room.edit_gate.set()
    late = await upload
    await world.tick()

    [message] = world.room.transcripts
    assert message.transcript.turns == (_Turn(sender=ANN, text="Hello there"),)
    assert late.said_at == START + 58


# Who may do what


@pytest.mark.asyncio
async def test_starting_or_joining_needs_permission_to_post_but_a_heartbeat_does_not(world: World) -> None:
    """Power levels are checked for someone coming in, not for someone already in the call."""
    world.room.posters = {ANN}
    await _refused("forbidden", lambda: world.service.join(ROOM, BOB))
    assert world.store.live_call(ROOM) is None

    call = await world.service.join(ROOM, ANN)
    world.room.posters = set()
    world.clock.advance(20)
    assert (await world.service.join(ROOM, ANN)).id == call.id
    await _refused("forbidden", lambda: world.service.join(ROOM, BOB))

    world.clock.advance(61)
    await _refused("forbidden", lambda: world.service.join(ROOM, ANN))


@pytest.mark.asyncio
async def test_people_outside_the_room_cannot_read_or_act_on_its_call(world: World) -> None:
    """A call's room comes from the call; to anyone outside it the call does not exist."""
    call = await world.service.join(ROOM, ANN)
    world.room.posters.add(OUTSIDER)

    await _refused("not-found", lambda: world.service.join(ROOM, OUTSIDER))
    await _refused("not-found", lambda: world.service.live(ROOM, OUTSIDER))
    await _refused("not-found", lambda: world.service.leave(call.id, OUTSIDER))
    await _refused("not-found", lambda: world.service.pause(call.id, OUTSIDER, paused=True))
    await _refused("not-found", lambda: world.say(call.id, OUTSIDER))
    for operation in (
        lambda: world.service.leave("unknown", ANN),
        lambda: world.service.pause("unknown", ANN, paused=False),
        lambda: world.say("unknown", ANN),
    ):
        await _refused("not-found", operation)

    world.room.members.discard(ANN)
    await _refused("not-found", lambda: world.say(call.id, ANN))
    assert world.transcriber.requests == []


@pytest.mark.asyncio
async def test_a_room_whose_membership_cannot_be_read_is_unavailable(world: World) -> None:
    """When the router cannot tell who is in the room, requests are refused as unavailable, not forbidden."""
    call = await world.service.join(ROOM, ANN)
    world.room.readable = False

    await _refused("unavailable", lambda: world.service.join(ROOM, ANN))
    await _refused("unavailable", lambda: world.say(call.id, ANN))
    await _refused("unavailable", lambda: world.service.live(ROOM, ANN))


# The live call


@pytest.mark.asyncio
async def test_the_live_call_has_its_lines_and_everyones_names(world: World) -> None:
    """Reading the live call gives the call, its lines in the order they were added, and everyone's names."""
    assert (await world.service.live(ROOM, CAROL)).call is None
    call = await world.service.join(ROOM, ANN)
    await world.service.join(ROOM, BOB)
    world.clock.advance(30)
    second = await world.say(call.id, BOB, ago=3)
    first = await world.say(call.id, ANN, ago=10)
    await world.service.pause(call.id, BOB, paused=True)
    await world.service.leave(call.id, BOB)

    live = await world.service.live(ROOM, CAROL)

    assert live.call is not None
    assert (live.call.id, live.call.members, live.call.paused_by) == (call.id, (ANN,), BOB)
    assert live.lines == (second, first)
    assert live.names == {ANN: "Ann", BOB: "Bob"}


@pytest.mark.asyncio
async def test_a_poll_gets_only_the_lines_added_after_the_last_it_has(world: World) -> None:
    """With ``after``, the live call has only the lines added since, whenever they were said."""
    call = await world.service.join(ROOM, ANN)
    await world.service.join(ROOM, BOB)
    world.clock.advance(30)
    first = await world.say(call.id, ANN, ago=3)
    late = await world.say(call.id, BOB, ago=20)

    assert (await world.service.live(ROOM, ANN, after=first.id)).lines == (late,)
    newer = await world.service.live(ROOM, ANN, after=late.id)
    assert newer.lines == ()
    assert newer.names == {ANN: "Ann", BOB: "Bob"}
    assert (await world.service.live(ROOM, ANN, after="unknown")).lines == (first, late)


@pytest.mark.asyncio
async def test_the_store_is_used_off_the_event_loop(world: World) -> None:
    """Every store call runs in a worker thread, so a slow disk never blocks the event loop."""
    loop_thread = threading.get_ident()
    threads: set[int] = set()

    class WatchedStore(CallTranscriptStore):
        def __getattribute__(self, name: str) -> object:
            """Note the thread each public method is called on."""
            attribute = super().__getattribute__(name)
            if callable(attribute) and not name.startswith("_"):

                def watched(*args: object, **kwargs: object) -> object:
                    threads.add(threading.get_ident())
                    return attribute(*args, **kwargs)

                return watched
            return attribute

    world.service = CallTranscriptService(
        WatchedStore(world.tmp_path),
        world.room,
        world.transcriber,
        world.notes,
        config_provider=lambda: world.config,
        clock=world.clock,
    )
    call = await world.service.join(ROOM, ANN)
    await world.say(call.id, ANN)
    await world.service.pause(call.id, ANN, paused=True)
    await world.service.live(ROOM, ANN)
    await world.service.leave(call.id, ANN)
    world.clock.advance(DELAY)
    await world.tick()

    assert threads
    assert loop_thread not in threads
    assert len(world.room.transcripts) == 1


@pytest.mark.asyncio
async def test_someone_never_in_the_call_cannot_add_to_it_by_leaving_it(world: World) -> None:
    """A room member who may not post records nothing by leaving, so they cannot add late speech either."""
    world.room.posters = {ANN}
    call = await world.service.join(ROOM, ANN)
    world.clock.advance(10)
    await world.say(call.id, ANN)

    await world.service.leave(call.id, CAROL)
    assert CAROL not in world.store.presence(call.id)
    await world.service.leave(call.id, ANN)
    world.clock.advance(5)
    await _refused("forbidden", lambda: world.say(call.id, CAROL, ago=8))
    world.clock.advance(DELAY - 5)
    await world.tick()

    [message] = world.room.transcripts
    assert [turn.sender for turn in message.transcript.turns] == [ANN]


@pytest.mark.asyncio
async def test_someone_only_in_a_later_call_cannot_add_late_speech_to_an_earlier_one(world: World) -> None:
    """Late speech comes only from people whose apps were in that call, not from the room's next call."""
    call = await world.service.join(ROOM, ANN)
    world.clock.advance(10)
    await world.service.leave(call.id, ANN)
    world.clock.advance(2)
    later = await world.service.join(ROOM, BOB)

    assert later.id != call.id
    await _refused("forbidden", lambda: world.say(call.id, BOB, ago=5))
    assert (await world.say(call.id, ANN, ago=5)).call_id == call.id


@pytest.mark.asyncio
async def test_a_stretch_from_a_clock_behind_that_arrives_after_a_pause_is_refused(world: World) -> None:
    """A device clock a second behind cannot place a stretch said during a short pause before it."""
    call = await world.service.join(ROOM, ANN)
    await world.service.join(ROOM, BOB)
    world.clock.advance(30.5)
    await world.service.pause(call.id, ANN, paused=True)
    world.clock.advance(0.75)
    await world.service.pause(call.id, ANN, paused=False)
    world.clock.advance(0.25)

    # Said from START + 30 to + 31 by the server's clock; Bob's device, a second behind, says it began at + 29.
    await _refused(
        "paused",
        lambda: world.service.speech(call.id, BOB, audio=_wav(1.0), started_at=START + 29),
    )


@pytest.mark.asyncio
async def test_a_slow_row_post_does_not_hold_up_heartbeats_or_end_the_call(world: World) -> None:
    """While the router takes minutes to post the row, heartbeats and checks go on and nothing is posted twice."""
    world.room.row_gate = asyncio.Event()
    first = await world.service.join(ROOM, ANN)
    await world.room.row_started.wait()

    async with asyncio.timeout(5):
        for _ in range(5):
            world.clock.advance(20)
            heartbeat = await world.service.join(ROOM, ANN)
            await world.service.join(ROOM, BOB)
            await world.service.tick()

    assert (heartbeat.id, heartbeat.ended_at, heartbeat.row_event_id) == (first.id, None, None)
    assert [call.id for call in world.store.calls()] == [first.id]
    assert world.room.row_attempts == 1
    world.room.row_gate.set()
    await world.settled()
    assert (await world.service.join(ROOM, ANN)).row_event_id == "$row-1"
    assert world.room.rows == [(ROOM, first.id)]


@pytest.mark.asyncio
async def test_notes_failing_in_any_way_for_one_call_hold_back_only_that_call(world: World) -> None:
    """Any error from the notes writer is a notes failure: retried once a minute later, then posted without notes."""
    world.notes.failing_rooms = {ROOM}
    first = await world.service.join(ROOM, ANN)
    second = await world.service.join(OTHER_ROOM, BOB)
    world.clock.advance(10)
    await world.say(first.id, ANN)
    await world.say(second.id, BOB)
    await world.service.leave(first.id, ANN)
    await world.service.leave(second.id, BOB)
    world.clock.advance(DELAY)

    await world.tick()

    assert [message.call_id for message in world.room.transcripts] == [second.id]
    world.clock.advance(60)
    await world.tick()
    assert [message.call_id for message in world.room.transcripts] == [second.id, first.id]
    assert world.room.transcripts[1].body == "Call · 1 min"
    assert len(world.notes.transcripts) == 3


@pytest.mark.asyncio
async def test_a_slow_transcript_message_holds_up_no_other_call_or_check(world: World) -> None:
    """While one call's notes take their time, other calls' messages are posted and live calls are still checked."""
    world.notes.gate = asyncio.Event()
    world.notes.gated_rooms = {ROOM}
    slow = await world.service.join(ROOM, ANN)
    quick = await world.service.join(OTHER_ROOM, BOB)
    world.clock.advance(10)
    await world.say(slow.id, ANN)
    await world.say(quick.id, BOB)
    await world.service.leave(slow.id, ANN)
    await world.service.leave(quick.id, BOB)
    live = await world.service.join(THIRD_ROOM, CAROL)
    world.clock.advance(DELAY)

    async with asyncio.timeout(5):
        await world.service.tick()
        if (posting := world.service._settling.get(quick.id)) is not None:
            await posting
        world.clock.advance(41)
        await world.service.tick()

    assert [message.call_id for message in world.room.transcripts] == [quick.id]
    ended = world.store.call(live.id)
    assert ended is not None
    assert ended.ended_at == START + 10
    world.notes.gate.set()
    await world.tick()
    assert [message.call_id for message in world.room.transcripts] == [quick.id, slow.id]


@pytest.mark.asyncio
async def test_stopping_cancels_the_messages_being_posted_and_a_restart_posts_them_once(world: World) -> None:
    """A message whose notes are still being written when MindRoom stops is posted after the next start."""
    world.notes.gate = asyncio.Event()
    call_id = await world.end_by_leaving(ANN)
    world.clock.advance(DELAY)
    await world.service.tick()
    [posting] = world.service._settling.values()
    await world.notes.started.wait()

    await world.service.stop()

    assert posting.cancelled()
    assert world.room.transcripts == []
    world.notes.gate.set()
    world.restart()
    await world.tick()
    [message] = world.room.transcripts
    assert message.call_id == call_id


@pytest.mark.asyncio
async def test_a_finish_under_way_when_its_writes_are_cancelled_is_completed_and_logged(
    world: World,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Switched off while the posted message is being recorded, the record still logs the speech and drops the notes."""
    recording = threading.Event()
    recorded = threading.Event()
    finish_transcript = CallTranscriptStore.finish_transcript

    def slow_finish_transcript(store: CallTranscriptStore, call_id: str, **kwargs: object) -> float | None:
        recording.set()
        recorded.wait(5)
        return finish_transcript(store, call_id, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(CallTranscriptStore, "finish_transcript", slow_finish_transcript)
    call_id = await world.end_by_leaving(ANN)
    world.clock.advance(DELAY)

    with capture_logs() as logs:
        await world.service.tick()
        [writing] = world.service._settling.values()
        await asyncio.to_thread(recording.wait, 5)
        world.service.cancel_writes()
        recorded.set()
        await asyncio.wait([writing])

    assert writing.cancelled()
    assert len(world.room.transcripts) == 1
    assert world.service._written_notes == {}
    [finished] = [log for log in logs if log["event"] == "call_transcript_finished"]
    assert (finished["call_id"], finished["speech_seconds"]) == (call_id, 2.0)


@pytest.mark.asyncio
async def test_writes_cancelled_before_they_began_are_made_at_the_next_check(world: World) -> None:
    """Writes cancelled before their task first ran, as when call transcripts go off at once, start again later."""
    joining = asyncio.create_task(world.service.join(ROOM, ANN))
    # Looking every turn of the event loop sees the join's task for the row before that task's first turn.
    while not world.service._settling and not joining.done():  # noqa: ASYNC110
        await asyncio.sleep(0)
    [writing] = world.service._settling.values()
    world.service.cancel_writes()
    call = await joining
    await asyncio.wait([writing])

    assert writing.cancelled()
    assert world.room.row_attempts == 0
    assert world.service._settling == {}
    await world.tick()
    assert world.room.rows == [(ROOM, call.id)]


@pytest.mark.asyncio
async def test_one_failing_call_does_not_stop_the_others(world: World) -> None:
    """A bug while posting one call's message leaves it to the retry rules; other calls' messages still go."""
    world.room.crashing_rooms = {ROOM}
    first = await world.service.join(ROOM, ANN)
    second = await world.service.join(OTHER_ROOM, BOB)
    world.clock.advance(10)
    await world.say(first.id, ANN)
    await world.say(second.id, BOB)
    await world.service.leave(first.id, ANN)
    await world.service.leave(second.id, BOB)
    world.clock.advance(DELAY)

    await world.tick()

    assert [message.call_id for message in world.room.transcripts] == [second.id]
    world.room.crashing_rooms = set()
    world.clock.advance(59)
    await world.tick()
    assert len(world.room.transcripts) == 1
    world.clock.advance(1)
    await world.tick()
    assert [message.call_id for message in world.room.transcripts] == [second.id, first.id]


@pytest.mark.asyncio
async def test_a_stuck_transcription_becomes_a_gap_and_does_not_hold_back_the_message(
    world: World,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Speech-to-text that never answers times out into a "not transcribed" gap, and the message still goes."""
    monkeypatch.setattr(service_module, "_TRANSCRIBE_TIMEOUT_SECONDS", 0.01)
    call = await world.service.join(ROOM, ANN)
    world.clock.advance(10)
    await world.say(call.id, ANN)
    world.transcriber.gate = asyncio.Event()

    gap = await world.say(call.id, ANN, ago=1, seconds=0.5)
    await world.service.leave(call.id, ANN)
    world.clock.advance(DELAY)
    await world.tick()

    assert (gap.kind, gap.reason) == ("gap", "not-transcribed")
    [message] = world.room.transcripts
    assert message.transcript.turns == (_Turn(sender=ANN, text="Hello there"),)


@pytest.mark.asyncio
async def test_a_heartbeat_checks_in_before_the_room_is_read(world: World) -> None:
    """A slow read of the room never drops someone out of the call, so their heartbeat needs no permission to post."""
    call = await world.service.join(ROOM, ANN)
    world.clock.advance(60)
    world.room.posters = set()
    world.room.on_read = lambda: world.clock.advance(1)

    again = await world.service.join(ROOM, ANN)

    assert (again.id, again.members) == (call.id, (ANN,))


# A call with an agent

EXCHANGE = ((ANN, "Book the train", START + 5), (AGENT, "Booked", START + 9), (ANN, "Thanks", START + 12))


@pytest.mark.asyncio
async def test_an_agent_call_reads_as_a_live_call_between_its_caller_and_the_agent(world: World) -> None:
    """What each said is a speech line under their ID, read through the agent's view of the room, not the router's."""
    world.room.ready = False
    agent_room = AgentCallRoom(room_id=ROOM, room=FakeRoom(), call=FakeAgentCall(spoken=EXCHANGE[:2]))

    live = await world.service.live(ROOM, ANN, agent_room=agent_room)

    assert live.call == Call(
        id="agentcall",
        room_id=ROOM,
        row_event_id=None,
        started_at=START,
        ended_at=None,
        members=(ANN, AGENT),
        paused_by=None,
    )
    assert [(line.id, line.call_id, line.user_id, line.said_at, line.seconds, line.kind) for line in live.lines] == [
        ("agentcall:1", "agentcall", ANN, START + 5, 0.0, "speech"),
        ("agentcall:2", "agentcall", AGENT, START + 9, 0.0, "speech"),
    ]
    assert [line.text for line in live.lines] == ["Book the train", "Booked"]
    assert live.names == {ANN: "Ann", AGENT: "Helper"}


@pytest.mark.asyncio
async def test_a_poll_of_an_agent_call_gets_only_what_was_said_since_its_last_line() -> None:
    """With ``after`` one of the call's lines, only later ones come; a line of another call gets them all."""
    agent_room = AgentCallRoom(room_id=ROOM, room=FakeRoom(), call=FakeAgentCall(spoken=EXCHANGE))

    first, *rest = (await agent_room.live(ANN)).lines

    assert (await agent_room.live(ANN, after=first.id)).lines == tuple(rest)
    assert (await agent_room.live(ANN, after=rest[-1].id)).lines == ()
    for other in (
        "othercall:1",
        "agentcall:x",
        "agentcall:",
        "agentcall:99",
        "agentcall:01",
        "agentcall:" + "9" * 5000,
        "unknown",
    ):
        assert len((await agent_room.live(ANN, after=other)).lines) == len(EXCHANGE)


@pytest.mark.asyncio
@pytest.mark.parametrize("call", [FakeAgentCall(spoken=EXCHANGE), None])
async def test_only_a_member_of_the_room_reads_its_agent_call(call: FakeAgentCall | None) -> None:
    """Someone outside the room is told they are not in it, and nobody is answered while the room cannot be read."""
    view = FakeRoom()
    agent_room = AgentCallRoom(room_id=ROOM, room=view, call=call)

    await _refused("not-found", lambda: agent_room.live(OUTSIDER))
    view.readable = False
    await _refused("unavailable", lambda: agent_room.live(ANN))


@pytest.mark.asyncio
async def test_only_the_caller_sees_their_agent_call(world: World) -> None:
    """Another member of the room is not shown the call, since the caller could not tell they were heard."""
    agent_room = AgentCallRoom(room_id=ROOM, room=FakeRoom(), call=FakeAgentCall(spoken=EXCHANGE))

    assert await agent_room.live(BOB) == LiveCall(call=None, lines=(), names={})
    assert await world.service.live(ROOM, BOB, agent_room=agent_room) == LiveCall(call=None, lines=(), names={})


@pytest.mark.asyncio
async def test_a_room_whose_agent_is_in_no_call_has_no_live_call(world: World) -> None:
    """Once the agent's call ends, its room reads as having no live call, as after a call between people."""
    agent_room = AgentCallRoom(room_id=ROOM, room=FakeRoom(), call=None)

    assert await world.service.live(ROOM, ANN, agent_room=agent_room) == LiveCall(call=None, lines=(), names={})


@pytest.mark.asyncio
async def test_a_live_call_between_people_comes_before_an_agent_call(world: World) -> None:
    """While people are in a call in the room, that call is read; once it ends, the agent's call is."""
    agent_room = AgentCallRoom(room_id=ROOM, room=FakeRoom(), call=FakeAgentCall(spoken=EXCHANGE))
    call = await world.service.join(ROOM, BOB)

    people = await world.service.live(ROOM, ANN, agent_room=agent_room)
    await world.service.leave(call.id, BOB)
    agent = await world.service.live(ROOM, ANN, agent_room=agent_room)

    assert people.call is not None
    assert people.call.id == call.id
    assert agent.call is not None
    assert agent.call.id == "agentcall"


@pytest.mark.asyncio
async def test_external_roles_share_one_speech_budget(world: World) -> None:
    """The shared budget counts uploads, not lanes or the number of rows an upload adds."""
    call = await world.service.join(ROOM, ANN, source_kind="external")
    world.clock.advance(10)
    audio = _wav(0.25)
    world.transcriber.segments = (SpeechSegment(0, 100, "Hello", 1), SpeechSegment(100, 250, "there", 2))
    for n in range(240):
        await world.service.speech(
            call.id,
            ANN,
            audio=audio,
            started_at=world.clock.now - 1,
            speaker_role="remote" if n % 2 else "self",
        )
    for role in ("self", "remote"):
        with pytest.raises(CallRefusedError) as refused:
            await world.service.speech(call.id, ANN, audio=audio, started_at=world.clock.now - 1, speaker_role=role)
        assert refused.value.code == "too-many-requests"
    assert len(world.transcriber.requests) == 240
    lines = world.store.lines(call.id)
    assert len(lines) == 360
    assert sum(line.seconds for line in lines) == pytest.approx(60.0)


@pytest.mark.asyncio
@pytest.mark.parametrize("label", [None, True, 0, 17, "2", 2.0])
async def test_unknown_remote_label_keeps_valid_segments(world: World, label: object) -> None:
    """An invalid label is omitted without throwing away otherwise valid spans or words."""
    call = await world.service.join(ROOM, ANN, source_kind="external")
    world.clock.advance(10)
    world.transcriber.text = "Hello\n there"
    world.transcriber.segments = (
        SpeechSegment(0, 500, " Hello ", cast("int | None", label)),
        SpeechSegment(1000, 2000, "there", 16),
    )
    await world.service.speech(call.id, ANN, audio=_wav(), started_at=START + 5, speaker_role="remote")
    assert [(line.text, line.remote_speaker, line.seconds) for line in world.store.lines(call.id)] == [
        ("Hello", None, 0.5),
        ("there", 16, 1.0),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("text", "segments"),
    [
        ("Hello there", (SpeechSegment(-1, 2000, "Hello there", 1),)),
        ("Hello there", (SpeechSegment(10, 10, "Hello there", 1),)),
        ("Hello there", (SpeechSegment(0, 1000, "Hello", 1), SpeechSegment(1000, 1000, "there"))),
        ("Hello there", (SpeechSegment(0, 2001, "Hello there", 1),)),
        ("Hello there", (SpeechSegment(500, 1000, "Hello", 1), SpeechSegment(0, 500, "there", 2))),
        ("Hello there", (SpeechSegment(0, 1000, "Hello", 1), SpeechSegment(999, 1500, "there", 2))),
        ("Hello", (SpeechSegment(0, 1000, "Hello", 1), SpeechSegment(1000, 2000, "  ", 2))),
        ("Hello there", (SpeechSegment(0, 2000, "Hello", 1),)),
        ("Hello there", (SpeechSegment(0, 2000, "there Hello", 1),)),
        (" ".join(["word"] * 65), tuple(SpeechSegment(i * 10, (i + 1) * 10, "word", 1) for i in range(65))),
    ],
    ids=[
        "negative",
        "empty-span",
        "empty-anonymous-span",
        "past-audio",
        "unordered",
        "overlap",
        "blank",
        "partial",
        "mismatch",
        "too-many",
    ],
)
async def test_bad_remote_split_keeps_one_full_others_line(
    world: World,
    text: str,
    segments: tuple[SpeechSegment, ...],
) -> None:
    """Bad splits neither lose nor duplicate words from the original result."""
    call = await world.service.join(ROOM, ANN, source_kind="external")
    world.clock.advance(10)
    world.transcriber.text, world.transcriber.segments = text, segments
    first = await world.service.speech(call.id, ANN, audio=_wav(), started_at=START + 6, speaker_role="remote")
    [line] = world.store.lines(call.id)
    assert first == line
    assert (line.text, line.remote_speaker, line.speaker_role, line.seconds) == (text, None, "remote", 2.0)
