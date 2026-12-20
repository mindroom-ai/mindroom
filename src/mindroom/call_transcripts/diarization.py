"""Run one local diarization pass; project exclusive frame evidence onto timed original text."""

from __future__ import annotations

import asyncio
import hashlib
import math
import sys
from collections import Counter
from contextlib import suppress
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING

from mindroom.background_tasks import run_blocking_until_complete, run_coroutine_until_complete
from mindroom.call_transcripts.nemotron_worker import FRAME_SAMPLES, HEADER, OVERLAP, RATE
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
    """Return validated splits, leaving all other lines unchanged; the single deadline includes worker launch."""
    try:
        async with asyncio.timeout(REMOTE_PASS_SECONDS):
            chunks, placements = await run_blocking_until_complete(_pack, clips)
            if not any(placed.clip.words and not placed.replayed for placed in placements):
                return {}
            frames = await _run_worker(model_dir, chunks)
            if frames is None:
                return {}
            return await run_blocking_until_complete(_project, frames, placements)
    except TimeoutError:
        return {}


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
            FRAME_SAMPLES if last_end is not None and clip.line.said_at - last_end >= FRAME_SAMPLES / RATE else 0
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
            str(_WORKER),
            str(model_dir),
            env=_CHILD_ENV,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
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
        if await worker.stdout.read(1) or await worker.wait() or any(frame > OVERLAP for frame in frames):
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
            if worker.returncode is None:
                worker.kill()
        if worker.stdin is not None:
            worker.stdin.close()
        await worker.communicate()


def _project(frames: bytes, placements: Sequence[_Placement]) -> dict[str, tuple[SpeechSegment, ...]]:
    # Discard cells straddling a clip edge (including padding); never borrow the adjacent clip's evidence.
    split = [(p, frames[math.ceil(p.first / FRAME_SAMPLES) : p.last // FRAME_SAMPLES]) for p in placements]
    support = Counter(channel for _, cells in split for channel in cells if 0 < channel < OVERLAP)
    labels = {channel: i for i, channel in enumerate((k for k, n in support.items() if n >= _MIN_EVIDENCE_FRAMES), 1)}
    result = {}
    for placed, cells in split:
        if not placed.replayed and placed.clip.words and (segments := _split_words(placed, cells, labels)):
            result[placed.clip.line.id] = segments
    return result


def _word_label(word: SpeechWord, cells: bytes, origin: int, labels: dict[int, int]) -> int | None:
    start, end = origin + round(word.start * RATE), origin + round(word.end * RATE)
    good = channel = 0
    for cell in range(max(0, start // FRAME_SAMPLES), min(len(cells), math.ceil(end / FRAME_SAMPLES))):
        current = cells[cell]
        if current == OVERLAP or (current and channel and current != channel):
            return None
        if current:
            channel = current
            good += min(end, (cell + 1) * FRAME_SAMPLES) - max(start, cell * FRAME_SAMPLES)
    return labels.get(channel) if end > start and 5 * good >= 4 * (end - start) else None


def _split_words(placed: _Placement, cells: bytes, labels: dict[int, int]) -> tuple[SpeechSegment, ...]:  # noqa: C901
    text = placed.clip.line.text
    assert text is not None
    words = {word.first: word for word in placed.clip.words}
    origin = placed.first % FRAME_SAMPLES
    if origin:
        origin -= FRAME_SAMPLES
    marks: list[tuple[int, float, int | None]] = []
    previous_end = 0.0
    for token in speech_tokens(text):
        word = words.get(token.start())
        label = None if word is None else _word_label(word, cells, origin, labels)
        if not marks:
            marks.append((0, 0.0, label))
        elif label != marks[-1][2]:
            at = previous_end if word is None else word.start
            if at > marks[-1][1]:
                marks.append((token.start(), at, label))
            else:
                # No measured space for the intervening text; leave the whole inseparable stretch anonymous.
                index, start, _ = marks.pop()
                if not marks or marks[-1][2] is not None:
                    marks.append((index, start, None))
        if word is not None:
            previous_end = word.end
    seconds = placed.clip.line.seconds
    endpoint = seconds * 1000
    if endpoint / 1000 > seconds:
        endpoint = math.nextafter(endpoint, 0)
    segments = tuple(
        SpeechSegment(start * 1000, end * 1000 if index < len(text) else endpoint, text[first:index].rstrip(), label)
        for (first, start, label), (index, end, _) in pairwise([*marks, (len(text), seconds, None)])
    )
    if not any(segment.remote_speaker is not None for segment in segments):
        return ()
    # The existing renderer joins lines with one space. Abstain rather than changing whitespace at an unusual split.
    if " ".join(segment.text for segment in segments) != text:
        return ()
    return validated_segments(SpeechResult(text, segments), seconds=seconds)
