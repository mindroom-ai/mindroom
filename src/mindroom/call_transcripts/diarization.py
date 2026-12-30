"""Run one local diarization pass; project exclusive frame evidence onto timed original text."""

from __future__ import annotations

import asyncio
import hashlib
import math
import os
import signal
import sys
from collections import Counter
from contextlib import suppress
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING

from mindroom.background_tasks import run_blocking_until_complete, run_coroutine_until_complete
from mindroom.call_transcripts.nemotron_worker import FRAME_SAMPLES, HEADER, OVERLAP, RATE, SEPARATOR_SAMPLES
from mindroom.call_transcripts.segments import SpeechResult, SpeechSegment, validated_segments
from mindroom.voice.word_times import speech_tokens

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mindroom.call_transcripts.store import StoredLine
    from mindroom.voice.word_times import SpeechWord

__all__ = ["REMOTE_PASS_SECONDS", "RemoteClip", "attribute_remote"]

REMOTE_PASS_SECONDS = 40.0
_MIN_EVIDENCE_FRAMES = math.ceil(3 * RATE / FRAME_SAMPLES)
_CHILD_ENV = {
    "CUDA_VISIBLE_DEVICES": "",
    "HF_HUB_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}
_WORKER = Path(__file__).with_name("nemotron_worker.py").absolute()
_WATCHDOG = _WORKER.parents[1] / "shell" / "parent_death_exec.py"


@dataclass(frozen=True, slots=True)
class RemoteClip:
    """One committed unlabeled remote line and its ephemeral audio and word estimates."""

    line: StoredLine
    audio: bytes
    words: tuple[SpeechWord, ...]


@dataclass(frozen=True, slots=True)
class _AudioChunk:
    """The complete input to the local worker for one clip, without transcript or call metadata."""

    audio: bytes
    samples: int
    separator: int


@dataclass(frozen=True, slots=True)
class _Placement:
    clip: RemoteClip
    first: int
    last: int
    replayed: bool


async def attribute_remote(model_dir: Path, clips: Sequence[RemoteClip]) -> dict[str, tuple[SpeechSegment, ...]]:
    """Project the worker output under the caller's pass and retention deadlines."""
    chunks, placements = await run_blocking_until_complete(_pack, clips)
    if not any(placed.clip.words and not placed.replayed for placed in placements):
        return {}
    frames = await _run_worker(model_dir, chunks)
    if frames is None:
        return {}
    return await run_blocking_until_complete(_project, frames, placements)


def _pack(clips: Sequence[RemoteClip]) -> tuple[list[_AudioChunk], list[_Placement]]:
    ordered = sorted(clips, key=lambda clip: clip.line.said_at)
    digests = [hashlib.sha256(clip.audio).digest() for clip in ordered]
    duplicates = Counter(digests)
    packed, placements, seen = [], [], set()
    cursor, last_end = 0, None
    for clip, digest in zip(ordered, digests, strict=True):
        if digest in seen or (samples := round(clip.line.seconds * RATE)) == 0:
            continue
        seen.add(digest)
        separator = (
            SEPARATOR_SAMPLES
            if last_end is not None and clip.line.said_at - last_end >= SEPARATOR_SAMPLES / RATE
            else 0
        )
        first = cursor + separator
        cursor = first + samples
        packed.append(_AudioChunk(clip.audio, samples, separator))
        placements.append(_Placement(clip, first, cursor, duplicates[digest] > 1))
        end = clip.line.said_at + clip.line.seconds
        last_end = end if last_end is None else max(last_end, end)
    return packed, placements


async def _run_worker(model_dir: Path, chunks: Sequence[_AudioChunk]) -> bytes | None:
    length = sum(chunk.samples + chunk.separator for chunk in chunks) // FRAME_SAMPLES
    launch = asyncio.create_task(
        asyncio.create_subprocess_exec(
            sys.executable,
            "-I",
            "-B",
            str(_WATCHDOG),
            str(os.getpid()),
            sys.executable,
            "-I",
            "-B",
            str(_WORKER),
            str(model_dir),
            env=_CHILD_ENV,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            start_new_session=True,
        ),
    )
    try:
        worker = await asyncio.shield(launch)
        assert worker.stdin is not None
        assert worker.stdout is not None
        for chunk in chunks:
            worker.stdin.write(HEADER.pack(len(chunk.audio), chunk.samples, chunk.separator))
            worker.stdin.write(chunk.audio)
            await worker.stdin.drain()
        worker.stdin.close()
        frames = await worker.stdout.readexactly(length)
        if await worker.stdout.read(1) or await worker.wait() or max(frames, default=0) > OVERLAP:
            return None
    except (OSError, asyncio.IncompleteReadError):
        return None
    else:
        return frames
    finally:
        # Cancellation can land before subprocess creation returns its handle. Own it through kill and pipe drain.
        await run_coroutine_until_complete(_reap(launch))


async def _reap(launch: asyncio.Task[asyncio.subprocess.Process]) -> None:
    with suppress(OSError):
        worker = await launch
        with suppress(ProcessLookupError):
            # The watchdog was launched as the leader of this dedicated process group.
            if worker.returncode is None and os.getpgid(worker.pid) == worker.pid:
                os.killpg(worker.pid, signal.SIGKILL)
        if worker.stdin is not None:
            worker.stdin.close()
        await worker.communicate()


def _project(frames: bytes, placements: Sequence[_Placement]) -> dict[str, tuple[SpeechSegment, ...]]:
    # Shared frames can veto a word but cannot supply positive support to either clip.
    support = Counter(
        channel
        for placed in placements
        for channel in frames[math.ceil(placed.first / FRAME_SAMPLES) : placed.last // FRAME_SAMPLES]
        if 0 < channel < OVERLAP
    )
    labels = {channel: i for i, channel in enumerate((k for k, n in support.items() if n >= _MIN_EVIDENCE_FRAMES), 1)}
    result = {}
    for placed in placements:
        if not placed.replayed and placed.clip.words and (segments := _split_words(placed, frames, labels)):
            result[placed.clip.line.id] = segments
    return result


def _word_label(word: SpeechWord, frames: bytes, placed: _Placement, labels: dict[int, int]) -> int | None:
    start = placed.first + round(word.start * RATE)
    end = placed.first + round(word.end * RATE)
    good = channel = 0
    for cell in range(start // FRAME_SAMPLES, min(len(frames), math.ceil(end / FRAME_SAMPLES))):
        current = frames[cell]
        if current == OVERLAP or (current and channel and current != channel):
            return None
        if current:
            channel = current
            left, right = cell * FRAME_SAMPLES, (cell + 1) * FRAME_SAMPLES
            if placed.first <= left and right <= placed.last:
                good += min(end, right) - max(start, left)
    return labels.get(channel) if end > start and 5 * good >= 4 * (end - start) else None


def _split_words(placed: _Placement, frames: bytes, labels: dict[int, int]) -> tuple[SpeechSegment, ...]:
    text = placed.clip.line.text
    assert text is not None
    words = {word.first: word for word in placed.clip.words}
    marks: list[tuple[int, float, int | None]] = []
    previous_end = 0.0
    for token in speech_tokens(text):
        word = words.get(token.start())
        label = None if word is None else _word_label(word, frames, placed, labels)
        if not marks:
            marks.append((0, 0.0, label))
        elif label != marks[-1][2]:
            # An untimed run can have no measured space between its confidently timed neighbors.
            marks.append((token.start(), previous_end if word is None else word.start, label))
        if word is not None:
            previous_end = word.end
    seconds = placed.clip.line.seconds
    endpoint = seconds * 1000
    if endpoint / 1000 > seconds:
        endpoint = math.nextafter(endpoint, 0)
    segments = tuple(
        SpeechSegment(min(start * 1000, endpoint), min(end * 1000, endpoint), text[first:index].rstrip(), label)
        for (first, start, label), (index, end, _) in pairwise([*marks, (len(text), seconds, None)])
    )
    if not any(segment.remote_speaker is not None for segment in segments):
        return ()
    # The existing renderer joins lines with one space. Abstain rather than changing whitespace at an unusual split.
    if " ".join(segment.text for segment in segments) != text:
        return ()
    return validated_segments(SpeechResult(text, segments), seconds=seconds, allow_untimed=True)
