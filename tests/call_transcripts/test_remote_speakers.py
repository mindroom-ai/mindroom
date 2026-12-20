"""Exercise final-only anonymous speaker attribution through real call admission and settlement."""

from __future__ import annotations

import asyncio
import sqlite3
import threading
from contextlib import closing
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import pytest

from mindroom.call_transcripts import diarization
from mindroom.call_transcripts.access import CallRefusedError, ExternalRoom
from mindroom.call_transcripts.segments import SpeechResult
from mindroom.call_transcripts.service import LiveCall
from mindroom.call_transcripts.store import CallTranscriptStore
from mindroom.config.main import Config
from mindroom.voice.word_times import transcription_words
from tests.call_transcripts.test_service import ANN, BOB, DELAY, OTHER_ROOM, ROOM, START, FakeTranscriber, World, _wav

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.call_transcripts.store import StoredLine


def _config(model: str | None = "/local/model", *, enabled: bool = True) -> Config:
    return Config.model_validate({"calls": {"transcripts": {"enabled": enabled, "nemotron_model_dir": model}}})


@dataclass
class _TimedSTT(FakeTranscriber):
    seen: list[bool] = field(default_factory=list)
    timings: list[tuple[float, float]] | None = None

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
        self.seen.append(word_times)
        plain = await super().transcribe(
            audio,
            config=config,
            call_id=call_id,
            user_id=user_id,
            seconds=seconds,
            mime_type=mime_type,
            prompt=prompt,
        )
        if plain is None or not word_times:
            return plain
        tokens = plain.text.split()
        timings = self.timings or [(index * 4 + 0.16, index * 4 + 0.9) for index in range(len(tokens))]
        words = [{"word": word, "start": start, "end": end} for word, (start, end) in zip(tokens, timings, strict=True)]
        return SpeechResult(plain.text, words=transcription_words(plain.text, {"words": words}, seconds))


@dataclass
class _Worker:
    calls: list[list[bytes]] = field(default_factory=list)
    started: asyncio.Event = field(default_factory=asyncio.Event)
    stopped: asyncio.Event = field(default_factory=asyncio.Event)
    gate: asyncio.Event | None = None
    fail: bool = False

    async def run(self, _path: Path, chunks: list[diarization._AudioChunk]) -> bytes | None:
        self.calls.append([chunk.audio for chunk in chunks])
        self.started.set()
        try:
            if self.gate is not None:
                await self.gate.wait()
            if self.fail:
                return None
            return b"\x07" * 50 + (b"\x04" * 50 + b"\x07" * 50 if chunks[0].samples == 192_000 else b"")
        finally:
            self.stopped.set()


@pytest.fixture
def meeting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[World, _TimedSTT, _Worker]:
    """Use a real store and service with a deterministic anonymous frame track in place of the worker process."""
    stt = _TimedSTT(text="Hello!")
    worker = _Worker()
    monkeypatch.setattr(diarization, "_run_worker", worker.run)
    return World(tmp_path, transcriber=stt, config=_config()), stt, worker


async def _remote_speech(world: World, call_id: str, *, seconds: float = 4, owner: str = ANN) -> StoredLine:
    line = await world.service.speech(
        call_id,
        owner,
        audio=_wav(seconds),
        started_at=world.clock() - seconds - 1,
        speaker_role="remote",
    )
    assert line is not None
    return line


@pytest.mark.asyncio
async def test_late_remote_speakers_are_final_only_and_stable_after_restart(  # noqa: PLR0915
    meeting: tuple[World, _TimedSTT, _Worker],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep live text and mic untouched; settle late speech before notes, and retry the persisted G1 split."""
    world, stt, worker = meeting
    call = await world.service.join(ROOM, ANN, source_kind="external")
    world.clock.advance(5)
    stt.text = "Mic."
    mic = await world.say(call.id, ANN)
    await world.service.pause(call.id, ANN, paused=True)
    world.clock.advance(5)
    with pytest.raises(CallRefusedError, match="paused"):
        await _remote_speech(world, call.id)
    await world.service.pause(call.id, ANN, paused=False)
    world.clock.advance(14)
    live_reading, release = threading.Event(), threading.Event()
    read_lines = CallTranscriptStore.lines

    def delayed_read(store: CallTranscriptStore, call_id: str, *, after: str | None = None) -> list[StoredLine]:
        if after == mic.id:
            live_reading.set()
            assert release.wait(10)
        return read_lines(store, call_id, after=after)

    monkeypatch.setattr(CallTranscriptStore, "lines", delayed_read)
    poll = asyncio.create_task(world.service.live(ROOM, ANN, after=mic.id))
    try:
        assert await asyncio.to_thread(live_reading.wait, 5)
        await world.service.leave(call.id, ANN)
        stt.text = "Hello, Second? Back!"
        late = await _remote_speech(world, call.id, seconds=12)
        assert (late.remote_speaker, late.text) == (None, stt.text)
        assert not worker.calls
        assert stt.seen == [False, True]
        world.room.failed_transcript_posts = 1
        world.clock.advance(DELAY - 1)
        await world.tick()
        assert not worker.calls
        world.clock.advance(1)
        await world.tick()
        assert worker.calls == [[_wav(12)]]
        [notes] = world.notes.transcripts
        assert [(t.remote_speaker, t.text) for t in notes.turns] == [
            (None, "Mic."),
            (1, "Hello,"),
            (2, "Second?"),
            (1, "Back!"),
        ]
        assert not world.room.transcripts
        persisted = world.store.lines(call.id)
        assert persisted[0] == mic
        assert persisted[1].reason == "paused"
        assert persisted[2].id == late.id
        assert [line.remote_speaker for line in persisted[2:]] == [1, 2, 1]
        release.set()
        assert await poll == LiveCall(call=None, lines=(), names={})
        await world.service.stop()
        world.restart()
        world.clock.advance(60)
        await world.tick()
        [posted] = world.room.transcripts
        assert posted.transcript == notes
        assert world.store.lines(call.id) == []
        assert len(worker.calls) == 1
    finally:
        release.set()
        await poll
        await world.service.stop()


@pytest.mark.asyncio
async def test_zero_duration_word_keeps_touching_confident_neighbors(
    meeting: tuple[World, _TimedSTT, _Worker],
) -> None:
    """Persist an anonymous boundary without using any of the adjacent measured speech for it."""
    world, stt, _ = meeting
    call = await world.service.join(ROOM, ANN, source_kind="external")
    world.clock.advance(6)
    stt.text = "Go, go? Home!"
    stt.timings = [(0.08, 0.48), (0.48, 0.48), (0.48, 1.2)]
    original = await _remote_speech(world, call.id)
    await world.service.leave(call.id, ANN)
    await world.settled()
    world.room.failed_transcript_posts = 1
    world.clock.advance(DELAY)
    await world.tick()

    first, boundary, last = world.store.lines(call.id)
    assert first.said_at == original.said_at
    assert boundary.said_at == last.said_at == original.said_at + 0.48
    assert first.seconds > 0
    assert boundary.seconds == 0
    assert last.seconds > 0
    [notes] = world.notes.transcripts
    assert [(turn.remote_speaker, turn.text) for turn in notes.turns] == [(1, "Go,"), (None, "go?"), (1, "Home!")]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    ["solo", "default", "failed", "restart", "expiry", "overflow", "duration", "clip-count", "missing-line", "native"],
)
async def test_missing_or_failed_remote_evidence_posts_the_original_speech(
    meeting: tuple[World, _TimedSTT, _Worker],
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    """Neither lack of a configured model nor loss of coverage causes a gap or a diarization retry."""
    world, stt, worker = meeting
    if case == "default":
        world.config = _config(None)
    if case == "failed":
        worker.fail = True
    if case == "overflow":
        monkeypatch.setattr("mindroom.call_transcripts.remote_speech._CALL_BYTES", 100)
    if case == "duration":
        monkeypatch.setattr("mindroom.call_transcripts.remote_speech.MAX_MEDIA_SECONDS", 3)
    if case == "clip-count":
        monkeypatch.setattr("mindroom.call_transcripts.remote_speech.MAX_CLIPS", 0)
    if case == "native":
        call = await world.service.join(ROOM, ANN)
        world.clock.advance(6)
        await world.say(call.id, ANN)
    else:
        call = await world.service.join(ROOM, ANN, source_kind="external")
        world.clock.advance(6)
        await _remote_speech(world, call.id)
    if case == "missing-line":
        world.store.add_speech(call.id, user_id=ANN, said_at=START, seconds=1, text="Old!", speaker_role="remote")
    await world.service.leave(call.id, ANN)
    await world.settled()
    if case == "restart":
        await world.service.stop()
        world.restart()
    if case == "expiry":
        world.room.ready = False
        world.clock.advance(120)
        await world.tick()
        world.room.ready = True
    world.clock.advance(DELAY)
    await world.tick()
    [message] = world.room.transcripts
    [turn] = message.transcript.turns
    assert turn.text == ("Old! Hello!" if case == "missing-line" else "Hello!")
    assert turn.remote_speaker == (1 if case == "solo" else None)
    assert len(worker.calls) == (case in {"solo", "failed"})
    assert stt.seen == [case not in {"default", "native"}]


@pytest.mark.asyncio
@pytest.mark.parametrize("event", ["reload", "disable", "revoke", "recheck", "timeout", "stop"])
async def test_inflight_attribution_is_fenced_by_lifecycle_and_fresh_privacy(
    meeting: tuple[World, _TimedSTT, _Worker],
    monkeypatch: pytest.MonkeyPatch,
    event: str,
) -> None:
    """Cancel local work on loss of eligibility, and never send a private capture after audience drift."""
    world, _, worker = meeting
    world.room.known_personal = True
    world.room.members = {ANN, world.room.personal_assistant}
    call = await world.service.join(ROOM, ANN, source_kind="external", personal_only=True)
    world.clock.advance(6)
    await _remote_speech(world, call.id)
    await world.service.leave(call.id, ANN)
    await world.settled()
    if event == "timeout":
        monkeypatch.setattr("mindroom.call_transcripts.service.REMOTE_PASS_SECONDS", 0.15)
    worker.gate = asyncio.Event()
    world.clock.advance(DELAY)
    await world.service.tick()
    await asyncio.wait_for(worker.started.wait(), 5)
    try:
        if event in {"revoke", "recheck", "timeout"}:
            world.room.members.add(BOB)
            if event == "revoke":
                with pytest.raises(CallRefusedError, match="private assistant"):
                    await _remote_speech(world, call.id)
            elif event == "recheck":
                worker.gate.set()
        elif event == "reload":
            world.config = _config("/replacement/model")
            world.service.configure_remote_speakers(world.config)
        elif event == "disable":
            world.config = _config(enabled=False)
            world.service.cancel_writes()
            await world.service.tick_while_off()
        else:
            await world.service.stop()
        await asyncio.wait_for(worker.stopped.wait(), 5)
        await asyncio.gather(*world.service._settling.values(), return_exceptions=True)
        assert len(worker.calls) == 1
        if event in {"revoke", "recheck", "timeout"}:
            assert not world.room.transcripts
            assert not world.notes.transcripts
            assert world.store.lines(call.id) == []
        else:
            world.config = _config()
            await world.tick()
            [message] = world.room.transcripts
            assert [turn.remote_speaker for turn in message.transcript.turns] == [None]
    finally:
        worker.gate.set()
        await world.service.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("cap", [False, True])
async def test_other_calls_do_not_queue_and_running_media_counts_against_the_global_limit(
    meeting: tuple[World, _TimedSTT, _Worker],
    monkeypatch: pytest.MonkeyPatch,
    *,
    cap: bool,
) -> None:
    """One room's inference cannot block another call, or allow buffered audio to exceed the cap."""
    world, _, worker = meeting
    if cap:
        monkeypatch.setattr("mindroom.call_transcripts.remote_speech._TOTAL_BYTES", len(_wav(4)) + 1500)
    first = await world.service.join(ROOM, ANN, source_kind="external")
    world.clock.advance(6)
    await _remote_speech(world, first.id)
    await world.service.leave(first.id, ANN)
    await world.settled()
    worker.gate = asyncio.Event()
    world.clock.advance(DELAY)
    await world.service.tick()
    await asyncio.wait_for(worker.started.wait(), 5)
    try:
        second = await world.service.join(OTHER_ROOM, BOB, source_kind="external")
        world.clock.advance(6)
        await _remote_speech(world, second.id, owner=BOB)
        await world.service.leave(second.id, BOB)
        await world.settled(besides=[first.id])
        if cap:
            worker.gate.set()
            await world.settled()
        world.clock.advance(DELAY)
        await world.service.tick()
        await world.settled(besides=[first.id])
        [message] = [message for message in world.room.transcripts if message.call_id == second.id]
        assert [turn.remote_speaker for turn in message.transcript.turns] == [None]
        assert len(worker.calls) == 1
    finally:
        worker.gate.set()
        await world.service.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("slow_check", ["before-worker", "after-worker"])
async def test_pass_adds_only_a_bounded_preflight_to_ordinary_authorization(
    meeting: tuple[World, _TimedSTT, _Worker],
    monkeypatch: pytest.MonkeyPatch,
    slow_check: str,
) -> None:
    """A slow read uses the optional budget or authorizes notes, but never adds a second check after the pass."""
    world, _, worker = meeting
    pre_notes_checks = 0
    slow_check_completed = False
    external_room = world.room.external_room

    async def slow(room_id: str, user_id: str, *, viewer_id: str | None = None) -> ExternalRoom | None:
        nonlocal pre_notes_checks, slow_check_completed
        if not world.notes.started.is_set():
            pre_notes_checks += 1
            if pre_notes_checks == (1 if slow_check == "before-worker" else 2):
                await asyncio.sleep(0.25)
                slow_check_completed = True
        return await external_room(room_id, user_id, viewer_id=viewer_id)

    call = await world.service.join(ROOM, ANN, source_kind="external")
    world.clock.advance(6)
    await _remote_speech(world, call.id)
    await world.service.leave(call.id, ANN)
    await world.settled()
    monkeypatch.setattr(world.room, "external_room", slow)
    monkeypatch.setattr("mindroom.call_transcripts.service.REMOTE_PASS_SECONDS", 0.15)
    world.clock.advance(DELAY)
    await asyncio.wait_for(world.tick(), 5)
    assert pre_notes_checks == 2
    assert slow_check_completed == (slow_check == "after-worker")
    assert worker.stopped.is_set() == (slow_check == "after-worker")
    [message] = world.room.transcripts
    assert [turn.remote_speaker for turn in message.transcript.turns] == [None]


@pytest.mark.asyncio
async def test_model_removed_during_preflight_never_starts_worker(
    meeting: tuple[World, _TimedSTT, _Worker],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A published model-only change fences retained audio even before the runtime rebinds."""
    world, _, worker = meeting
    call = await world.service.join(ROOM, ANN, source_kind="external")
    world.clock.advance(6)
    await _remote_speech(world, call.id)
    await world.service.leave(call.id, ANN)
    await world.settled()

    checking, release = asyncio.Event(), asyncio.Event()
    external_room = world.room.external_room

    async def gated(room_id: str, user_id: str, *, viewer_id: str | None = None) -> ExternalRoom | None:
        checking.set()
        await release.wait()
        return await external_room(room_id, user_id, viewer_id=viewer_id)

    monkeypatch.setattr(world.room, "external_room", gated)
    world.clock.advance(DELAY)
    await world.service.tick()
    try:
        await asyncio.wait_for(checking.wait(), 5)
        world.config = _config(None)
        release.set()
        await asyncio.wait_for(world.settled(), 5)
        assert not worker.started.is_set()
        [message] = world.room.transcripts
        [turn] = message.transcript.turns
        assert turn.text == "Hello!"
        assert turn.remote_speaker is None
    finally:
        release.set()
        await world.service.stop()


@pytest.mark.asyncio
async def test_optional_split_write_failure_rolls_back_and_keeps_original_text(
    meeting: tuple[World, _TimedSTT, _Worker],
) -> None:
    """A fault inserting a later split rolls back the first update too, before ordinary posting."""
    world, stt, worker = meeting
    call = await world.service.join(ROOM, ANN, source_kind="external")
    world.clock.advance(14)
    stt.text = "Hello, Second? Back!"
    original = await _remote_speech(world, call.id, seconds=12)
    with closing(sqlite3.connect(world.store.path)) as db:
        db.execute(
            "CREATE TRIGGER reject_split BEFORE INSERT ON lines WHEN NEW.remote_speaker IS NOT NULL "
            "BEGIN SELECT RAISE(ABORT, 'synthetic write failure'); END",
        )
    await world.service.leave(call.id, ANN)
    await world.settled()
    world.clock.advance(DELAY)
    world.room.failed_transcript_posts = 1
    await world.tick()
    assert len(worker.calls) == 1
    assert world.store.lines(call.id) == [original]
    [notes] = world.notes.transcripts
    assert [(turn.remote_speaker, turn.text) for turn in notes.turns] == [(None, stt.text)]
    world.clock.advance(60)
    await world.tick()
    [message] = world.room.transcripts
    assert message.transcript == notes
    assert len(worker.calls) == 1
