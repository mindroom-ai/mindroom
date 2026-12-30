"""Synthetic clips and frame tracks exercise the local worker boundary and conservative projection."""

from __future__ import annotations

import asyncio
import fcntl
import io
import os
import signal
import struct
import sys
import wave
from contextlib import suppress
from pathlib import Path

import pytest

from mindroom.call_transcripts import diarization, nemotron_worker
from mindroom.call_transcripts.diarization import RemoteClip, attribute_remote
from mindroom.call_transcripts.ogg_opus import ogg_opus_seconds
from mindroom.call_transcripts.store import StoredLine
from mindroom.voice.word_times import transcription_words
from tests.call_transcripts.test_ogg_opus import _many_packets


def _clip(
    key: str,
    at: float,
    text: str,
    *times: tuple[str, float, float],
    audio: bytes | None = None,
    seconds: float = 4,
) -> RemoteClip:
    line = StoredLine(key, "call", "owner", at, seconds, "speech", text, None, "remote")
    words = [{"word": word, "start": start, "end": end} for word, start, end in times]
    aligned = transcription_words(text, {"words": words}, seconds)
    return RemoteClip(line, key.encode() if audio is None else audio, aligned)


@pytest.mark.asyncio
@pytest.mark.parametrize("interference", [nemotron_worker.OVERLAP, 2], ids=["overlap", "competitor"])
async def test_off_phase_activity_vetoes_a_short_word(
    monkeypatch: pytest.MonkeyPatch,
    interference: int,
) -> None:
    """One 10 ms rival frame is enough even when the rest of the short word is exclusive."""
    clip = _clip("a", 0, "Before word? After.", ("Before", 0.2, 0.4), ("word", 1.01, 1.06), ("After", 2, 2.2))

    async def frames(_model: Path, _chunks: list[diarization._AudioChunk]) -> bytes:
        # Match the worker's output length on either frame grid. The old 80 ms stride misses 1.02 s.
        native = bytes([7] * 102 + [interference] + [7] * 297)
        return native[:: nemotron_worker.FRAME_SAMPLES // 160]

    monkeypatch.setattr(diarization, "_run_worker", frames)
    result = await attribute_remote(Path("/model"), [clip])
    assert [(segment.remote_speaker, segment.text) for segment in result["a"]] == [
        (1, "Before"),
        (None, "word?"),
        (1, "After."),
    ]


@pytest.mark.asyncio
async def test_projects_only_words_with_exclusive_evidence_and_keeps_joined_media(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Time ordering, joins, punctuation, overlap and absence of timings all matter at the worker seam."""
    first = _clip("a", 10, "Hello, untimed there!", ("Hello", 0.08, 0.48), ("there", 1, 1.2))
    second = _clip("b", 14.04, "Now? Overlap. Weak.", ("Now", 0.1, 0.5), ("Overlap", 1, 1.28), ("Weak", 2, 2.4))
    third = _clip("c", 1e12, "Back.", ("Back", 0.2, 0.5))

    async def frames(_model: Path, clips: list[diarization._AudioChunk]) -> bytes:
        assert clips == [
            diarization._AudioChunk(b"a", 64_000, 0),
            diarization._AudioChunk(b"b", 64_000, 0),
            diarization._AudioChunk(b"c", 64_000, 1280),
        ]
        # First and last are channel 7, with a rival in "there"; middle is channel 2 with overlap and silence.
        first_track = bytes([7] * 104 + [2] * 8 + [7] * 288)
        second_track = bytes([2] * 104 + [9] * 24 + [2] * 72 + [0] * 48 + [2] * 152)
        return first_track + second_track + bytes(8) + b"\x07" * 400

    monkeypatch.setattr(diarization, "_run_worker", frames)
    output = await attribute_remote(Path("/model"), [third, first, second])
    assert {key: [(s.remote_speaker, s.text) for s in result] for key, result in output.items()} == {
        "a": [(1, "Hello,"), (None, "untimed there!")],
        "b": [(2, "Now?"), (None, "Overlap. Weak.")],
        "c": [(1, "Back.")],
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("boundary", [nemotron_worker.OVERLAP, 2])
async def test_a_shared_frame_can_veto_attribution_at_either_side_of_a_join(
    monkeypatch: pytest.MonkeyPatch,
    boundary: int,
) -> None:
    """A boundary word can have enough exclusive evidence yet still intersect overlap or a rival channel."""
    first = _clip("a", 0, "Intro tail.", ("Intro", 0.08, 0.48), ("tail", 3.8, 4.031), seconds=4.032)
    second = _clip("b", 4.032, "Edge. Next.", ("Edge", 0.001, 0.29), ("Next", 0.5, 1))

    async def frames(_model: Path, chunks: list[diarization._AudioChunk]) -> bytes:
        assert chunks[1].separator == 0
        return bytes([7] * 403 + [boundary] + [7] * 399)

    monkeypatch.setattr(diarization, "_run_worker", frames)
    output = await attribute_remote(Path("/model"), [first, second])
    assert {key: [(s.remote_speaker, s.text) for s in result] for key, result in output.items()} == {
        "a": [(1, "Intro"), (None, "tail.")],
        "b": [(None, "Edge."), (1, "Next.")],
    }


def test_shared_frame_gives_neither_clip_positive_support() -> None:
    """Even an exclusive hop cannot support a word inside the part of a frame shared with another clip."""
    first = _clip("a", 0, "Intro tail.", ("Intro", 0.1, 0.4), ("tail", 4.026, 4.032), seconds=4.032)
    second = _clip("b", 4.032, "Edge. Next.", ("Edge", 0.001, 0.009), ("Next", 0.5, 1))
    _, placements = diarization._pack([first, second])
    result = diarization._project(b"\x07" * 803, placements)
    assert {key: [(s.remote_speaker, s.text) for s in segments] for key, segments in result.items()} == {
        "a": [(1, "Intro"), (None, "tail.")],
        "b": [(None, "Edge."), (1, "Next.")],
    }


@pytest.mark.asyncio
async def test_replay_cannot_supply_extra_evidence_or_get_its_own_label(monkeypatch: pytest.MonkeyPatch) -> None:
    """A replay does not promote a channel with 299 hops; a distinct channel with exactly 300 survives."""
    a = _clip("a", 0, "Hi.", ("Hi", 0.1, 0.5), audio=b"same")
    replay = _clip("b", 4, "Hi.", ("Hi", 0.1, 0.5), audio=b"same")
    c = _clip("c", 8, "Yes! Short?", ("Yes", 0.1, 0.5), ("Short", 3.8, 3.98))

    async def frames(_model: Path, clips: list[diarization._AudioChunk]) -> bytes:
        assert [clip.audio for clip in clips] == [b"same", b"c"]
        return bytes([1] * 279 + [0] * 129 + [3] * 300 + [0] * 80 + [1] * 20)

    monkeypatch.setattr(diarization, "_run_worker", frames)
    output = await attribute_remote(Path("/model"), [a, replay, c])
    assert list(output) == ["c"]
    assert [(s.remote_speaker, s.text) for s in output["c"]] == [(1, "Yes!"), (None, "Short?")]


def test_worker_decodes_synthetic_wav_and_trimmed_ogg_in_memory() -> None:
    """One second in each admitted format gives exactly 16,000 mono samples, not encoder padding."""
    pytest.importorskip("av")
    pytest.importorskip("numpy")
    stream = io.BytesIO()
    with wave.open(stream, "wb") as writer:
        writer.setparams((1, 2, 16_000, 0, "NONE", "not compressed"))
        writer.writeframes(bytes(32_000))
    wav = stream.getvalue()
    opus = _many_packets(count=51, final=48_312)
    assert ogg_opus_seconds(opus) == 1
    for audio in (wav, opus):
        decoded = nemotron_worker._decode(audio, 16_000)
        assert decoded.shape == (16_000,)
        with pytest.raises(ValueError, match="duration"):
            nemotron_worker._decode(audio, 15_000)


@pytest.mark.parametrize("separator", [160, 1280])
def test_worker_accepts_80_ms_separator_not_a_single_hop(monkeypatch: pytest.MonkeyPatch, separator: int) -> None:
    """The worker's audio framing still uses 80 ms separators, independent of the output hop."""
    pytest.importorskip("av")
    pytest.importorskip("numpy")
    opus = _many_packets(count=51, final=48_312)
    packet = nemotron_worker.HEADER.pack(len(opus), 16_000, separator) + opus
    with io.TextIOWrapper(io.BytesIO(packet)) as source:
        monkeypatch.setattr(sys, "stdin", source)
        if separator == 1280:
            assert nemotron_worker._read_audio().shape == (17_280,)
        else:
            with pytest.raises(ValueError, match="extent"):
                nemotron_worker._read_audio()


def test_worker_scores_all_valid_logits_and_rejects_a_nonprefix_mask() -> None:
    """Use real tensors without model artifacts, accelerator, or a mandatory torch dependency."""
    torch = pytest.importorskip("torch")
    logits = torch.full((1, 12, 8), -10.0)
    logits[0, :, 6] = 10.0
    logits[0, 1, 1] = -0.5  # Above the competitor threshold but below the exclusive threshold.
    logits[0, 5, 6] = -10.0
    logits[0, 5, 1] = 10.0
    logits[0, 9, 6] = 0.0  # One active channel, but below the exclusive threshold.
    mask = torch.tensor([[True] * 11 + [False]])
    assert nemotron_worker._score_frames(logits, mask, 11) == bytes([7, 9, 7, 7, 7, 2, 7, 7, 7, 0, 7])
    mask[0, 1] = False
    mask[0, -1] = True  # Right number of valid rows, but not a prefix.
    with pytest.raises(ValueError, match="Unexpected Nemotron output"):
        nemotron_worker._score_frames(logits, mask, 11)


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["timeout", "cancel-during-launch", "oversized", "invalid-channel", "valid-long"])
async def test_worker_deadline_and_cancellation_reap_the_child(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    action: str,
) -> None:
    """Use a lightweight real process to prove framing, bounded reply, launch cancellation and reaping."""
    create = asyncio.create_subprocess_exec
    launched = asyncio.Event()
    release = asyncio.Event()
    processes: list[asyncio.subprocess.Process] = []
    chunks = [diarization._AudioChunk(b"audio", 1280, 0)]
    if action == "valid-long":
        chunks = [diarization._AudioChunk(b"audio", 480_000, 0)] * 119
        chunks.append(diarization._AudioChunk(b"audio", 480_000, 1280))
    payload = b"".join(struct.pack("!III", len(c.audio), c.samples, c.separator) + c.audio for c in chunks)
    check = f"import sys, time; assert sys.stdin.buffer.read() == {payload!r}; "
    script = (
        check
        + {
            "timeout": "time.sleep(30)",
            "cancel-during-launch": "time.sleep(30)",
            "oversized": "sys.stdout.buffer.write(bytes(200000))",
            "invalid-channel": "sys.stdout.buffer.write(bytes(7) + bytes([10]))",
            "valid-long": "sys.stdout.buffer.write(bytes([1]) * 360_008)",
        }[action]
    )
    stand_in = tmp_path / "worker.py"
    stand_in.write_text(script, encoding="utf-8")
    monkeypatch.setattr(diarization, "_WORKER", stand_in)

    async def spawn(
        *argv: str,
        env: dict[str, str],
        stdin: int,
        stdout: int,
        stderr: int,
        start_new_session: bool,
    ) -> asyncio.subprocess.Process:
        assert argv[:2] == (sys.executable, "-I")
        assert argv[-1] == "/model"
        assert env["HF_HUB_OFFLINE"] == "1"
        process = await create(
            *argv,
            env=env,
            stdin=stdin,
            stdout=stdout,
            stderr=stderr,
            start_new_session=start_new_session,
        )
        processes.append(process)
        launched.set()
        if action == "cancel-during-launch":
            await release.wait()
        return process

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    task = asyncio.create_task(diarization._run_worker(Path("/model"), chunks))
    await launched.wait()
    if action == "cancel-during-launch":
        task.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
    elif action == "timeout":
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(task, timeout=0.1)
    else:
        assert await task == (b"\x01" * 360_008 if action == "valid-long" else None)
    [process] = processes
    assert process.returncode is not None


@pytest.mark.asyncio
async def test_worker_exits_after_parent_only_sigkill_even_after_eof(tmp_path: Path) -> None:
    """The real launcher must stop the worker even after it has consumed the entire audio pipe."""
    worker = tmp_path / "worker.py"
    witness = tmp_path / "worker.lock"
    witness.touch()
    worker.write_text(
        "import fcntl, os, sys, time\n"
        "assert sys.stdin.buffer.read().endswith(b'synthetic audio')\n"
        "with open(sys.argv[1], 'w') as witness:\n"
        "    fcntl.flock(witness, fcntl.LOCK_EX)\n"
        "    print(os.getpid(), file=witness, flush=True)\n"
        "    time.sleep(30)\n",
        encoding="utf-8",
    )
    parent = await asyncio.create_subprocess_exec(
        sys.executable,
        "-I",
        "-B",
        "-c",
        "import asyncio, sys; from pathlib import Path; from mindroom.call_transcripts import diarization as d; "
        "d._WORKER = Path(sys.argv[1]); "
        "asyncio.run(d._run_worker(Path(sys.argv[2]), [d._AudioChunk(b'synthetic audio', 1280, 0)]))",
        str(worker),
        str(witness),
    )
    pid = None
    with witness.open(encoding="utf-8") as held:

        def exited() -> bool:
            try:
                fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return False
            return True

        try:
            async with asyncio.timeout(5):
                while not (ready := witness.read_text(encoding="utf-8").strip()):  # noqa: ASYNC110 - local witness
                    await asyncio.sleep(0.01)
                pid = int(ready)
            parent.kill()  # Kill only the serving process, not its worker or group.
            assert await asyncio.wait_for(parent.wait(), 5) == -signal.SIGKILL

            async with asyncio.timeout(2):
                while not exited():  # noqa: ASYNC110 - process exit releases the witness lock
                    await asyncio.sleep(0.01)
        finally:
            if parent.returncode is None:
                parent.kill()
                await asyncio.wait_for(parent.wait(), 5)
            if pid is not None and not exited():
                with suppress(ProcessLookupError):
                    os.kill(pid, signal.SIGKILL)
