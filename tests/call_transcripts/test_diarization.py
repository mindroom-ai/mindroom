"""Synthetic clips and frame tracks exercise the local worker boundary and conservative projection."""

from __future__ import annotations

import asyncio
import io
import struct
import sys
import wave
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
async def test_projects_only_words_with_exclusive_evidence_and_keeps_joined_media(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Time ordering, joins, punctuation, overlap and absence of timings all matter at the worker seam."""
    first = _clip("a", 10, "Hello, untimed there!", ("Hello", 0.08, 0.48), ("there", 1, 1.2))
    second = _clip("b", 14, "Now? Overlap. Weak.", ("Now", 0.1, 0.5), ("Overlap", 1, 1.28), ("Weak", 2, 2.4))
    third = _clip("c", 1e12, "Back.", ("Back", 0.2, 0.5))

    async def frames(_model: Path, clips: list[diarization._AudioChunk]) -> bytes:
        assert clips == [
            diarization._AudioChunk(b"a", 64_000, 0),
            diarization._AudioChunk(b"b", 64_000, 0),
            diarization._AudioChunk(b"c", 64_000, 1280),
        ]
        # First and last are channel 7, with a rival in "there"; middle is channel 2 with overlap and silence.
        return bytes([7] * 13 + [2] + [7] * 36 + [2] * 13 + [9] * 3 + [2] * 9 + [0] * 6 + [2] * 19 + [0] + [7] * 50)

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
    first = _clip("a", 0, "Intro tail.", ("Intro", 0.08, 0.48), ("tail", 3.8, 4.02), seconds=4.032)
    second = _clip("b", 4.032, "Edge. Next.", ("Edge", 0.01, 0.29), ("Next", 0.5, 1))

    async def frames(_model: Path, chunks: list[diarization._AudioChunk]) -> bytes:
        assert chunks[1].separator == 0
        return bytes([7] * 50 + [boundary] + [7] * 49)

    monkeypatch.setattr(diarization, "_run_worker", frames)
    output = await attribute_remote(Path("/model"), [first, second])
    assert {key: [(s.remote_speaker, s.text) for s in result] for key, result in output.items()} == {
        "a": [(1, "Intro"), (None, "tail.")],
        "b": [(None, "Edge."), (1, "Next.")],
    }


@pytest.mark.asyncio
async def test_replay_cannot_supply_extra_evidence_or_get_its_own_label(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two copies of a two-second channel do not promote it; a distinct well-supported channel survives."""
    a = _clip("a", 0, "Hi.", ("Hi", 0.1, 0.5), audio=b"same")
    replay = _clip("b", 4, "Hi.", ("Hi", 0.1, 0.5), audio=b"same")
    c = _clip("c", 8, "Yes! Short?", ("Yes", 0.1, 0.5), ("Short", 3.7, 3.9))

    async def frames(_model: Path, clips: list[diarization._AudioChunk]) -> bytes:
        assert [clip.audio for clip in clips] == [b"same", b"c"]
        return bytes([1] * 25 + [0] * 26 + [3] * 45 + [1] * 5)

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


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["timeout", "cancel-during-launch", "oversized", "valid"])
async def test_worker_deadline_and_cancellation_reap_the_child(monkeypatch: pytest.MonkeyPatch, action: str) -> None:
    """Use a lightweight real process to prove framing, bounded reply, launch cancellation and reaping."""
    create = asyncio.create_subprocess_exec
    launched = asyncio.Event()
    release = asyncio.Event()
    processes: list[asyncio.subprocess.Process] = []
    payload = struct.pack("!III", 5, 1280, 0) + b"audio"
    check = f"import sys, time; assert sys.stdin.buffer.read() == {payload!r}; "
    script = (
        check
        + {
            "timeout": "time.sleep(30)",
            "cancel-during-launch": "time.sleep(30)",
            "oversized": "sys.stdout.buffer.write(bytes(200000))",
            "valid": "sys.stdout.buffer.write(bytes([1]))",
        }[action]
    )

    async def spawn(
        *argv: str,
        env: dict[str, str],
        stdin: int,
        stdout: int,
        stderr: int,
    ) -> asyncio.subprocess.Process:
        assert argv[:2] == (sys.executable, "-I")
        assert argv[-1] == "/model"
        assert env["HF_HUB_OFFLINE"] == "1"
        process = await create(sys.executable, "-I", "-c", script, env=env, stdin=stdin, stdout=stdout, stderr=stderr)
        processes.append(process)
        launched.set()
        if action == "cancel-during-launch":
            await release.wait()
        return process

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    task = asyncio.create_task(diarization._run_worker(Path("/model"), [diarization._AudioChunk(b"audio", 1280, 0)]))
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
        assert await task == (b"\x01" if action == "valid" else None)
    [process] = processes
    assert process.returncode is not None
