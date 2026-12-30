"""Exercise final-only anonymous speaker attribution through real call admission and settlement."""

from __future__ import annotations

import asyncio
import sqlite3
import threading
from contextlib import closing
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any
from unittest.mock import Mock

import pytest

from mindroom.call_transcripts import diarization, service, store
from mindroom.call_transcripts.access import CallRefusedError, ExternalRoom
from mindroom.call_transcripts.nemotron import Nemotron
from mindroom.call_transcripts.segments import SpeechResult
from mindroom.call_transcripts.service import LiveCall
from mindroom.call_transcripts.store import CallTranscriptStore
from mindroom.config.main import Config
from mindroom.orchestration.config_updates import ConfigUpdatePlan
from mindroom.orchestrator import _MultiAgentOrchestrator
from mindroom.voice.word_times import transcription_words
from tests.call_transcripts.test_service import ANN, BOB, DELAY, OTHER_ROOM, ROOM, START, FakeTranscriber, World, _wav
from tests.runtime_fixture_helpers import test_runtime_paths

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path
    from typing import Literal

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
class _Provider:
    calls: list[list[diarization.DiarizationClip]] = field(default_factory=list)
    started: asyncio.Event = field(default_factory=asyncio.Event)
    stopped: asyncio.Event = field(default_factory=asyncio.Event)
    gate: asyncio.Event | None = None
    fail: bool = False

    async def run(self, clips: Sequence[diarization.DiarizationClip]) -> list[tuple[int, ...]] | None:
        self.calls.append(list(clips))
        self.started.set()
        try:
            if self.gate is not None:
                await self.gate.wait()
            if self.fail:
                return None
            return [(1, 2, 1) if len(clip.words) == 3 else (1,) * len(clip.words) for clip in clips]
        finally:
            self.stopped.set()


class _ObservedLock(asyncio.Lock):
    """Signal when an acquisition reaches the real room lock while another task holds it."""

    def __init__(self) -> None:
        super().__init__()
        self.waiting = asyncio.Event()

    async def acquire(self) -> Literal[True]:
        """Keep normal lock ordering while exposing when a waiter queues."""
        if self.locked():
            self.waiting.set()
        return await super().acquire()


@pytest.fixture
def meeting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[World, _TimedSTT, _Provider]:
    """Use a real store and service with a frame-free detector behind the published selection."""
    stt = _TimedSTT(text="Hello!")
    provider = _Provider()
    monkeypatch.setattr(Nemotron, "__call__", lambda _, clips: provider.run(clips))
    return World(tmp_path, transcriber=stt, config=_config()), stt, provider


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


async def _ended_remote_call(world: World, *, seconds: float = 4, personal_only: bool = False) -> StoredLine:
    call = await world.service.join(ROOM, ANN, source_kind="external", personal_only=personal_only)
    world.clock.advance(seconds + 2)
    original = await _remote_speech(world, call.id, seconds=seconds)
    await world.service.leave(call.id, ANN)
    await world.settled()
    return original


@pytest.mark.asyncio
async def test_late_remote_speakers_are_final_only_and_stable_after_restart(  # noqa: PLR0915
    meeting: tuple[World, _TimedSTT, _Provider],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep live text and mic untouched; settle late speech before notes, and retry the persisted speaker-labeled split."""
    world, stt, provider = meeting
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
        stt.timings = [(0.16341, 0.90123), (4.16123, 4.90654), (8.16456, 8.90321)]
        late = await _remote_speech(world, call.id, seconds=12)
        assert (late.remote_speaker, late.text) == (None, stt.text)
        assert not provider.calls
        assert stt.seen == [False, True]
        world.publish_config(world.config)  # An equivalent publication must not retire the capture.
        world.room.failed_transcript_posts = 1
        world.clock.advance(DELAY - 1)
        await world.tick()
        assert not provider.calls
        world.clock.advance(1)
        await world.tick()
        assert provider.calls == [[diarization.DiarizationClip(_wav(12), 12, 0.0, tuple(stt.timings))]]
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
        assert len(provider.calls) == 1
    finally:
        release.set()
        await poll
        await world.service.stop()


@pytest.mark.asyncio
async def test_zero_duration_word_keeps_touching_confident_neighbors(
    meeting: tuple[World, _TimedSTT, _Provider],
) -> None:
    """Persist an anonymous boundary without using any of the adjacent measured speech for it."""
    world, stt, _ = meeting
    stt.text = "Go, go? Home!"
    stt.timings = [(0.08, 0.48), (0.48, 0.48), (0.48, 1.2)]
    original = await _ended_remote_call(world)
    world.room.failed_transcript_posts = 1
    world.clock.advance(DELAY)
    await world.tick()

    first, boundary, last = world.store.lines(original.call_id)
    assert first.id == original.id
    assert first.said_at == original.said_at
    assert boundary.said_at == last.said_at == original.said_at + 0.48
    assert first.seconds > 0
    assert boundary.seconds == 0
    assert last.seconds > 0
    [notes] = world.notes.transcripts
    assert [(turn.remote_speaker, turn.text) for turn in notes.turns] == [(1, "Go,"), (None, "go?"), (1, "Home!")]


@pytest.mark.asyncio
async def test_a_trailing_untimed_word_precedes_the_joined_upload_after_restart(
    meeting: tuple[World, _TimedSTT, _Provider],
) -> None:
    """Keep the first clip's zero-width tail ahead of the next clip at the same timestamp."""
    world, stt, provider = meeting
    call = await world.service.join(ROOM, ANN, source_kind="external")
    world.clock.advance(5)
    stt.text, stt.timings = "Go, now.", [(3.6, 4), (4, 4)]
    first = await _remote_speech(world, call.id)
    world.clock.advance(5)
    stt.text, stt.timings = "Next.", [(0.08, 0.48)]
    second = await _remote_speech(world, call.id, seconds=5)
    assert second.said_at == first.said_at + first.seconds
    await world.service.leave(call.id, ANN)
    await world.settled()
    world.room.failed_transcript_posts = 1
    world.clock.advance(DELAY)
    await world.tick()
    assert not world.room.transcripts
    await world.service.stop()
    world.restart()
    world.clock.advance(60)
    await world.tick()
    [message] = world.room.transcripts
    assert [(turn.remote_speaker, turn.text) for turn in message.transcript.turns] == [
        (1, "Go,"),
        (None, "now."),
        (1, "Next."),
    ]
    assert len(provider.calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    ["solo", "default", "failed", "restart", "expiry", "overflow", "duration", "clip-count", "missing-line", "native"],
)
async def test_missing_or_failed_remote_evidence_posts_the_original_speech(
    meeting: tuple[World, _TimedSTT, _Provider],
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    """Neither lack of a configured model nor loss of coverage causes a gap or a diarization retry."""
    world, stt, provider = meeting
    if case == "default":
        world.publish_config(_config(None))
    if case == "failed":
        provider.fail = True
    if case == "overflow":
        monkeypatch.setattr("mindroom.call_transcripts.remote_speech._CALL_BYTES", 100)
    if case == "duration":
        monkeypatch.setattr(world.service._remote_speech, "_max_media_seconds", 3)
    if case == "clip-count":
        monkeypatch.setattr(world.service._remote_speech, "_max_clips", 0)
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
    assert len(provider.calls) == (case in {"solo", "failed"})
    assert stt.seen == [case not in {"default", "native"}]


@pytest.mark.asyncio
@pytest.mark.parametrize("event", ["reload", "model-change", "disable", "revoke", "recheck", "timeout", "stop"])
async def test_inflight_attribution_is_fenced_by_lifecycle_and_fresh_privacy(
    meeting: tuple[World, _TimedSTT, _Provider],
    monkeypatch: pytest.MonkeyPatch,
    event: str,
) -> None:
    """Cancel local work on loss of eligibility, and never send a private capture after audience drift."""
    world, _, provider = meeting
    world.room.known_personal = True
    world.room.members = {ANN, world.room.personal_assistant}
    call_id = (await _ended_remote_call(world, personal_only=True)).call_id
    if event == "timeout":
        monkeypatch.setattr(service, "_REMOTE_PASS_SECONDS", 0.15)
    provider.gate = asyncio.Event()
    world.clock.advance(DELAY)
    await world.service.tick()
    await asyncio.wait_for(provider.started.wait(), 5)
    try:
        if event in {"revoke", "recheck", "timeout"}:
            world.room.members.add(BOB)
            if event == "revoke":
                with pytest.raises(CallRefusedError, match="private assistant"):
                    await _remote_speech(world, call_id)
            elif event == "recheck":
                provider.gate.set()
        elif event == "reload":
            world.publish_config(_config("/replacement/model"))
        elif event == "model-change":
            world.config.calls.transcripts.nemotron_model_dir = "/replacement/model"
            world.publish_config(world.config)
        elif event == "disable":
            world.config = _config(enabled=False)
            world.service.cancel_writes()
            await world.service.tick_while_off()
        else:
            await world.service.stop()
        await asyncio.wait_for(provider.stopped.wait(), 5)
        await asyncio.gather(*world.service._settling.values(), return_exceptions=True)
        assert len(provider.calls) == 1
        if event in {"revoke", "recheck", "timeout"}:
            assert not world.room.transcripts
            assert not world.notes.transcripts
            assert world.store.lines(call_id) == []
        else:
            world.publish_config(_config())
            await world.tick()
            [message] = world.room.transcripts
            assert [turn.remote_speaker for turn in message.transcript.turns] == [None]
    finally:
        provider.gate.set()
        await world.service.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("interrupt", ["disable", "day-cutoff"])
async def test_confirmed_revocation_survives_cancellation_waiting_for_room_lock(
    meeting: tuple[World, _TimedSTT, _Provider],
    monkeypatch: pytest.MonkeyPatch,
    interrupt: str,
) -> None:
    """A confirmed audience change must be recorded even while disable or expiry stops settlement."""
    world, _, provider = meeting
    world.room.known_personal = True
    world.room.members = {ANN, world.room.personal_assistant}
    call_id = (await _ended_remote_call(world, personal_only=True)).call_id
    ended = await world.service._fresh(call_id)
    lock = _ObservedLock()
    monkeypatch.setitem(world.service._room_locks, ROOM, lock)
    provider.gate = asyncio.Event()
    world.clock.advance(DELAY)
    await world.service.tick()
    [settling] = world.service._settling.values()
    try:
        async with asyncio.timeout(5):
            await provider.started.wait()
            async with lock:
                if interrupt == "day-cutoff":
                    world.clock.advance(86_400)
                    # Queue expiry before revocation: it must not drain a lock waiter while holding that lock.
                    checking = asyncio.create_task(world.service._check(ended))
                    await lock.waiting.wait()
                    lock.waiting.clear()
                else:
                    checking = None
                world.room.members.add(BOB)
                provider.gate.set()
                await lock.waiting.wait()
                if interrupt == "disable":
                    orchestrator = _MultiAgentOrchestrator(
                        runtime_paths=test_runtime_paths(world.tmp_path),
                        config=world.config,
                    )
                    orchestrator._call_transcripts_runtime._service = world.service
                    world.config = _config(enabled=False)
                    orchestrator._publish_config(ConfigUpdatePlan(new_config=world.config), None)
            await asyncio.wait([settling])
            if checking is not None:
                await checking
        stored = world.store.call(call_id)
        assert stored is not None
        assert stored.privacy_revoked
        assert world.store.lines(call_id) == []

        world.room.members.remove(BOB)
        world.publish_config(_config())
        await world.tick()
        assert world.notes.transcripts == world.room.transcripts == []
    finally:
        provider.gate.set()
        await world.service.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("cap", [False, True])
async def test_other_calls_do_not_queue_and_running_media_counts_against_the_global_limit(
    meeting: tuple[World, _TimedSTT, _Provider],
    monkeypatch: pytest.MonkeyPatch,
    *,
    cap: bool,
) -> None:
    """One room's inference cannot block another call, or allow buffered audio to exceed the cap."""
    world, _, provider = meeting
    if cap:
        monkeypatch.setattr("mindroom.call_transcripts.remote_speech._TOTAL_BYTES", len(_wav(4)) + 1500)
    first_id = (await _ended_remote_call(world)).call_id
    provider.gate = asyncio.Event()
    world.clock.advance(DELAY)
    await world.service.tick()
    await asyncio.wait_for(provider.started.wait(), 5)
    try:
        second = await world.service.join(OTHER_ROOM, BOB, source_kind="external")
        world.clock.advance(6)
        await _remote_speech(world, second.id, owner=BOB)
        await world.service.leave(second.id, BOB)
        await world.settled(besides=[first_id])
        if cap:
            provider.gate.set()
            await world.settled()
        world.clock.advance(DELAY)
        await world.service.tick()
        await world.settled(besides=[first_id])
        [message] = [message for message in world.room.transcripts if message.call_id == second.id]
        assert [turn.remote_speaker for turn in message.transcript.turns] == [None]
        assert len(provider.calls) == 1
    finally:
        provider.gate.set()
        await world.service.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("timed", [True, False], ids=["timed", "untimed"])
async def test_unavailable_destination_defers_settlement_without_retrying_inline(
    meeting: tuple[World, _TimedSTT, _Provider],
    monkeypatch: pytest.MonkeyPatch,
    *,
    timed: bool,
) -> None:
    """An unavailable Matrix read postpones even an opted-in call before spending on inference or notes."""
    world, stt, provider = meeting
    if not timed:
        stt.timings = [(0.16, 5)]  # Out of bounds for the four-second upload; no usable word timing.
    original = await _ended_remote_call(world)
    remote = world.service._remote_speech
    assert bool(remote._pending[original.call_id].clips[original.id].words) == timed
    external_room = world.room.external_room
    retained_on_read: list[bool] = []

    async def fail_once(room_id: str, user_id: str, *, viewer_id: str | None = None) -> ExternalRoom | None:
        retained_on_read.append(original.call_id in remote._pending)
        if len(retained_on_read) == 1:
            return None
        return await external_room(room_id, user_id, viewer_id=viewer_id)

    monkeypatch.setattr(world.room, "external_room", fail_once)
    world.clock.advance(DELAY)
    await world.tick()
    assert len(retained_on_read) == 1
    assert retained_on_read == [timed]
    assert not provider.calls
    assert not world.notes.transcripts
    assert not world.room.transcripts
    assert remote._used == 0
    stored = world.store.call(original.call_id)
    assert stored is not None
    assert stored.retry_at == world.clock() + 60

    world.clock.advance(59)
    await world.tick()
    assert retained_on_read == [timed]
    world.clock.advance(1)
    await world.tick()
    [message] = world.room.transcripts
    [notes] = world.notes.transcripts
    assert message.transcript == notes
    assert [(turn.remote_speaker, turn.text) for turn in message.transcript.turns] == [(None, original.text)]
    assert not provider.calls


@pytest.mark.asyncio
@pytest.mark.parametrize("slow_check", ["before-provider", "after-provider"])
async def test_pass_adds_only_a_bounded_preflight_to_ordinary_authorization(
    meeting: tuple[World, _TimedSTT, _Provider],
    monkeypatch: pytest.MonkeyPatch,
    slow_check: str,
) -> None:
    """A slow read uses the optional budget or authorizes notes, but never adds a second check after the pass."""
    world, _, provider = meeting
    pre_notes_checks = 0
    slow_check_completed = False
    external_room = world.room.external_room
    loop = asyncio.get_running_loop()
    real_time = loop.time
    offset = 0.0

    async def slow(room_id: str, user_id: str, *, viewer_id: str | None = None) -> ExternalRoom | None:
        nonlocal offset, pre_notes_checks, slow_check_completed
        if not world.notes.started.is_set():
            pre_notes_checks += 1
            if pre_notes_checks == (1 if slow_check == "before-provider" else 2):
                offset = service._REMOTE_PASS_SECONDS + 1
                outer.reschedule(real_deadline + offset)  # Keep the test's real-time guard unchanged.
                if slow_check == "before-provider":
                    await asyncio.Event().wait()  # Only the preflight timeout can end this read.
                slow_check_completed = True
        return await external_room(room_id, user_id, viewer_id=viewer_id)

    await _ended_remote_call(world)
    monkeypatch.setattr(world.room, "external_room", slow)
    world.clock.advance(DELAY)
    real_deadline = real_time() + 5
    with monkeypatch.context() as time_patch:
        time_patch.setattr(loop, "time", lambda: real_time() + offset)
        async with asyncio.timeout_at(real_deadline) as outer:
            await world.tick()
    assert pre_notes_checks == 2
    assert slow_check_completed == (slow_check == "after-provider")
    assert provider.stopped.is_set() == (slow_check == "after-provider")
    [message] = world.room.transcripts
    assert [turn.remote_speaker for turn in message.transcript.turns] == [None]


@pytest.mark.asyncio
async def test_model_removed_during_preflight_never_starts_worker(
    meeting: tuple[World, _TimedSTT, _Provider],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A published model-only change fences retained audio even before the runtime rebinds."""
    world, _, provider = meeting
    await _ended_remote_call(world)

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
        [settling] = world.service._settling.values()
        world.publish_config(_config(None))
        release.set()
        await asyncio.wait_for(asyncio.wait([settling]), 5)
        assert not provider.started.is_set()
        assert not world.room.transcripts
        await world.tick()
        [message] = world.room.transcripts
        [turn] = message.transcript.turns
        assert turn.text == "Hello!"
        assert turn.remote_speaker is None
    finally:
        release.set()
        await world.service.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["pack", "provider", "unchanged"])
async def test_published_config_controls_gated_speaker_work_before_rebinding(  # noqa: PLR0915
    meeting: tuple[World, _TimedSTT, _Provider],
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
) -> None:
    """Run config publication while the pass is gated, without allowing a tick or runtime rebind to cancel it."""
    world, _, provider = meeting
    orchestrator = _MultiAgentOrchestrator(runtime_paths=test_runtime_paths(world.tmp_path), config=world.config)
    runtime = orchestrator._call_transcripts_runtime
    runtime._service = world.service
    parked = asyncio.Event()

    async def park(_: float) -> None:
        parked.set()
        await asyncio.Event().wait()

    runtime.sleep = park
    pack_started, pack_release = asyncio.Event(), threading.Event()
    loop = asyncio.get_running_loop()
    pack = diarization._pack

    def gated_pack(
        clips: Sequence[diarization.RemoteClip],
    ) -> tuple[list[diarization.DiarizationClip], list[diarization.RemoteClip | None]]:
        loop.call_soon_threadsafe(pack_started.set)
        assert pack_release.wait(5)
        return pack(clips)

    if phase == "pack":
        monkeypatch.setattr(diarization, "_pack", gated_pack)
    provider.gate = asyncio.Event()
    runtime.bind_if_ready(world.config, {"router": Mock(running=True)})
    try:
        await asyncio.wait_for(parked.wait(), 5)
        assert runtime._bound
        original = await _ended_remote_call(world)
        world.clock.advance(DELAY)
        await world.service.tick()
        await asyncio.wait_for((pack_started if phase == "pack" else provider.started).wait(), 5)
        [settling] = world.service._settling.values()

        lease = world.service._remote_speech.lease
        assert lease is not None
        assert not lease.is_set()
        orchestrator._publish_config(ConfigUpdatePlan(new_config=world.config), None)
        assert world.service._remote_speech.lease is lease
        assert not lease.is_set()

        if phase == "unchanged":
            world.room.failed_transcript_posts = 1  # Keep the saved split available to check before retry.
            provider.gate.set()
        else:
            world.config = _config(None)
            orchestrator._publish_config(ConfigUpdatePlan(new_config=world.config), None)
            assert lease.is_set()
            pack_release.set()
            if phase == "provider":
                await asyncio.wait_for(provider.stopped.wait(), 2)
        await asyncio.wait_for(asyncio.wait([settling]), 5)
        assert provider.started.is_set() == (phase != "pack")
        assert not world.room.transcripts
        expected_label = 1 if phase == "unchanged" else None
        if phase == "unchanged":
            assert [line.remote_speaker for line in world.store.lines(original.call_id)] == [expected_label]
            world.clock.advance(60)
        await world.tick()
        [message] = world.room.transcripts
        assert [(turn.remote_speaker, turn.text) for turn in message.transcript.turns] == [(expected_label, "Hello!")]
    finally:
        pack_release.set()
        await runtime.stop()


@pytest.mark.asyncio
async def test_cancelled_leave_expires_audio_even_without_a_poster(
    meeting: tuple[World, _TimedSTT, _Provider],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cancelled await cannot leave a committed call end on its live audio deadline."""
    world, _, provider = meeting
    call = await world.service.join(ROOM, ANN, source_kind="external")
    world.clock.advance(6)
    await _remote_speech(world, call.id)
    await world.settled()
    world.room.ready = False

    entered, finished, release = asyncio.Event(), asyncio.Event(), threading.Event()
    loop = asyncio.get_running_loop()
    end_call = CallTranscriptStore.end_call

    def gated_end(store: CallTranscriptStore, call_id: str, *, at: float) -> bool:
        loop.call_soon_threadsafe(entered.set)
        try:
            assert release.wait(5)
            return end_call(store, call_id, at=at)
        finally:
            loop.call_soon_threadsafe(finished.set)

    monkeypatch.setattr(CallTranscriptStore, "end_call", gated_end)
    leave = asyncio.create_task(world.service.leave(call.id, ANN))
    try:
        await asyncio.wait_for(entered.wait(), 5)
        leave.cancel()
        with pytest.raises(asyncio.CancelledError):
            await leave
    finally:
        release.set()
    await asyncio.wait_for(finished.wait(), 5)
    ended = world.store.call(call.id)
    assert ended is not None
    assert ended.ended_at == world.clock()

    world.clock.advance(91)
    remote = world.service._remote_speech
    assert call.id in remote._pending
    assert remote._used > 0
    await world.tick()
    assert call.id not in remote._pending
    assert remote._used == 0
    assert not world.room.transcripts
    assert not provider.started.is_set()
    world.room.ready = True
    await world.tick()

    assert not provider.started.is_set()
    [message] = world.room.transcripts
    assert [(turn.remote_speaker, turn.text) for turn in message.transcript.turns] == [(None, "Hello!")]


@pytest.mark.asyncio
@pytest.mark.parametrize("expiry", ["timer", "wall-clock"])
async def test_heartbeat_ended_capture_cannot_outlive_retention_between_ticks(
    meeting: tuple[World, _TimedSTT, _Provider],
    monkeypatch: pytest.MonkeyPatch,
    expiry: str,
) -> None:
    """Cancel a blocked provider at the retention deadline and reject its result if the wall clock passed expiry."""
    world, _, provider = meeting
    call = await world.service.join(ROOM, ANN, source_kind="external")
    world.clock.advance(6)
    await _remote_speech(world, call.id)
    await world.settled()
    last_heard = world.store.presence(call.id)[ANN].present_at
    if expiry == "timer":
        monkeypatch.setattr("mindroom.call_transcripts.remote_speech._ENDED_RETENTION", 75.0)
    world.clock.advance(last_heard + 74 - world.clock())
    provider.gate = asyncio.Event()
    await world.service.tick()
    try:
        await asyncio.wait_for(provider.started.wait(), 5)
        if expiry == "wall-clock":
            world.clock.advance(17)
            provider.gate.set()
        await asyncio.wait_for(provider.stopped.wait(), 3)
        await asyncio.wait_for(world.settled(), 5)
        [message] = world.room.transcripts
        assert [(turn.remote_speaker, turn.text) for turn in message.transcript.turns] == [(None, "Hello!")]
    finally:
        provider.gate.set()
        await world.service.stop()


@pytest.mark.asyncio
async def test_optional_split_write_failure_rolls_back_and_keeps_original_text(
    meeting: tuple[World, _TimedSTT, _Provider],
) -> None:
    """A fault inserting a later split rolls back the first update too, before ordinary posting."""
    world, stt, provider = meeting
    call = await world.service.join(ROOM, ANN, source_kind="external")
    world.clock.advance(14)
    stt.text = "Hello, Second? Back!"
    original = await _remote_speech(world, call.id, seconds=12)
    with closing(sqlite3.connect(world.store.path)) as db:
        db.execute(
            "CREATE TRIGGER reject_split BEFORE INSERT ON lines WHEN NEW.remote_speaker = 2 "
            "BEGIN SELECT RAISE(ABORT, 'synthetic write failure'); END",
        )
    await world.service.leave(call.id, ANN)
    await world.settled()
    world.clock.advance(DELAY)
    world.room.failed_transcript_posts = 1
    await world.tick()
    assert len(provider.calls) == 1
    assert world.store.lines(call.id) == [original]
    [notes] = world.notes.transcripts
    assert [(turn.remote_speaker, turn.text) for turn in notes.turns] == [(None, stt.text)]
    world.clock.advance(60)
    await world.tick()
    [message] = world.room.transcripts
    assert message.transcript == notes
    assert len(provider.calls) == 1


@pytest.mark.asyncio
async def test_cancelled_upload_keeps_the_clip_for_its_committed_line(
    meeting: tuple[World, _TimedSTT, _Provider],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A lost upload response must not leave a hole in the media for the committed transcript."""
    world, _, _ = meeting
    call = await world.service.join(ROOM, ANN, source_kind="external")
    world.clock.advance(6)
    committed, release = asyncio.Event(), threading.Event()
    loop = asyncio.get_running_loop()
    add_speech = CallTranscriptStore.add_speech

    def hold_ack(self: CallTranscriptStore, call_id: str, **kwargs: Any) -> StoredLine | None:  # noqa: ANN401
        line = add_speech(self, call_id, **kwargs)
        loop.call_soon_threadsafe(committed.set)
        assert release.wait(5)
        return line

    with monkeypatch.context() as patch:
        patch.setattr(CallTranscriptStore, "add_speech", hold_ack)
        upload = asyncio.create_task(_remote_speech(world, call.id))
        try:
            await asyncio.wait_for(committed.wait(), 5)
            upload.cancel()
        finally:
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await upload
    world.clock.advance(6)
    await _remote_speech(world, call.id, seconds=5)
    await world.service.leave(call.id, ANN)
    await world.settled()
    world.clock.advance(DELAY)
    await world.tick()
    [message] = world.room.transcripts
    assert [(turn.remote_speaker, turn.text) for turn in message.transcript.turns] == [(1, "Hello! Hello!")]


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["queued", "in-transaction", "committed"])
async def test_invalidated_split_write_preserves_only_accepted_rows(
    meeting: tuple[World, _TimedSTT, _Provider],
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
) -> None:
    """A retired lease vetoes writes before commit, but cancellation cannot undo an accepted commit."""
    world, stt, _ = meeting
    stt.text = "Hello, Second? Back!"
    original = await _ended_remote_call(world, seconds=12)
    world.clock.advance(DELAY)
    waiting, release = asyncio.Event(), threading.Event()
    loop = asyncio.get_running_loop()
    replace_remote = CallTranscriptStore.replace_remote_speech
    insert_line = store._insert_line

    def gate() -> None:
        loop.call_soon_threadsafe(waiting.set)
        assert release.wait(5)

    def replace_at_gate(self: CallTranscriptStore, call_id: str, **kwargs: Any) -> list[StoredLine] | None:  # noqa: ANN401
        if phase == "queued":
            gate()
        lines = replace_remote(self, call_id, **kwargs)
        if phase == "committed":
            gate()
        return lines

    def insert_at_gate(connection: sqlite3.Connection, line: StoredLine) -> bool:
        inserted = insert_line(connection, line)
        if line.id == original.id and line.remote_speaker is not None:
            gate()
        return inserted

    monkeypatch.setattr(CallTranscriptStore, "replace_remote_speech", replace_at_gate)
    if phase == "in-transaction":
        monkeypatch.setattr(store, "_insert_line", insert_at_gate)
    await world.service.tick()
    [settling] = world.service._settling.values()
    try:
        await asyncio.wait_for(waiting.wait(), 5)
        world.service.configure_remote_speakers(None)
    finally:
        release.set()
        await asyncio.gather(settling, return_exceptions=True)
    assert not world.room.transcripts
    durable = world.store.lines(original.call_id)
    if phase == "committed":
        assert [line.remote_speaker for line in durable] == [1, 2, 1]
        assert durable[0].id == original.id
    else:
        assert durable == [original]
    world.room.failed_transcript_posts = 1  # Keep rows available to check their IDs after ordinary settlement.
    await world.tick()
    assert world.store.lines(original.call_id) == durable
    [notes] = world.notes.transcripts
    assert [turn.remote_speaker for turn in notes.turns] == [line.remote_speaker for line in durable]
