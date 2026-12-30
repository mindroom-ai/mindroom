"""Anonymous word evidence from the fixed offline Nemotron worker."""

from __future__ import annotations

import asyncio
import math
import os
import signal
import sys
from collections import Counter
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from mindroom.background_tasks import run_blocking_until_complete, run_coroutine_until_complete
from mindroom.call_transcripts.nemotron_worker import (
    FRAME_SAMPLES,
    HEADER,
    MAX_CLIPS,
    MAX_MEDIA_SECONDS,
    OVERLAP,
    RATE,
    SEPARATOR_SAMPLES,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mindroom.call_transcripts.diarization import DiarizationClip

__all__ = ["Nemotron"]

_MIN_EVIDENCE_FRAMES = math.ceil(3 * RATE / FRAME_SAMPLES)
_MAX_OUTPUT_FRAMES = (MAX_MEDIA_SECONDS * RATE + MAX_CLIPS * SEPARATOR_SAMPLES) // FRAME_SAMPLES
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
class Nemotron:
    """The immutable selection of pinned local model artifacts for one config binding."""

    model_dir: str

    async def __call__(self, clips: Sequence[DiarizationClip]) -> list[tuple[int | None, ...]] | None:
        """Pack the worker input and project its exclusive frame evidence onto word times only."""
        chunks, placements = await run_blocking_until_complete(_pack, clips)
        frames = await _run_worker(Path(self.model_dir), chunks)
        if frames is None:
            return None
        return await run_blocking_until_complete(_label_words, frames, clips, placements)


@dataclass(frozen=True, slots=True)
class _AudioChunk:
    """The complete input to the local worker for one clip, without transcript or call metadata."""

    audio: bytes
    samples: int
    separator: int


def _pack(clips: Sequence[DiarizationClip]) -> tuple[list[_AudioChunk], list[tuple[int, int]]]:
    packed, placements = [], []
    cursor = 0
    for clip in clips:
        samples = round(clip.seconds * RATE)
        separator = SEPARATOR_SAMPLES if clip.gap >= SEPARATOR_SAMPLES / RATE else 0
        first = cursor + separator
        cursor = first + samples
        packed.append(_AudioChunk(clip.audio, samples, separator))
        placements.append((first, cursor))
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
        # Bound the pipe read by the child's protocol as well as requiring the exact geometry for this job.
        frames = await worker.stdout.readexactly(min(length, _MAX_OUTPUT_FRAMES))
        if len(frames) != length:
            return None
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


def _label_words(
    frames: bytes,
    clips: Sequence[DiarizationClip],
    placements: Sequence[tuple[int, int]],
) -> list[tuple[int | None, ...]]:
    # Shared frames can veto a word but cannot supply positive support to either clip.
    support = Counter(
        channel
        for first, last in placements
        for channel in frames[math.ceil(first / FRAME_SAMPLES) : last // FRAME_SAMPLES]
        if 0 < channel < OVERLAP
    )
    labels = {channel: i for i, channel in enumerate((k for k, n in support.items() if n >= _MIN_EVIDENCE_FRAMES), 1)}
    return [
        tuple(_word_label(word, frames, placed, labels) for word in clip.words)
        for clip, placed in zip(clips, placements, strict=True)
    ]


def _word_label(
    word: tuple[float, float],
    frames: bytes,
    placed: tuple[int, int],
    labels: dict[int, int],
) -> int | None:
    first, last = placed
    start = first + round(word[0] * RATE)
    end = first + round(word[1] * RATE)
    good = channel = 0
    for cell in range(start // FRAME_SAMPLES, min(len(frames), math.ceil(end / FRAME_SAMPLES))):
        current = frames[cell]
        if current == OVERLAP or (current and channel and current != channel):
            return None
        if current:
            channel = current
            left, right = cell * FRAME_SAMPLES, (cell + 1) * FRAME_SAMPLES
            if first <= left and right <= last:
                good += min(end, right) - max(start, left)
    return labels.get(channel) if end > start and 5 * good >= 4 * (end - start) else None
