"""Anonymous word evidence from the fixed offline Nemotron worker."""

from __future__ import annotations

import asyncio
import math
import os
import signal
import sys
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

from mindroom.background_tasks import run_blocking_until_complete, run_coroutine_until_complete
from mindroom.call_transcripts.nemotron_worker import (
    CHANNELS,
    FRAME_SAMPLES,
    HEADER,
    MAX_CLIPS,
    MAX_MEDIA_SECONDS,
    RATE,
    SEPARATOR_SAMPLES,
)
from mindroom.logging_config import get_logger

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mindroom.call_transcripts.diarization import DiarizationClip

__all__ = ["Nemotron"]

logger = get_logger(__name__)

# Chosen on six public recordings that are not in the held-out comparison; nearby values perform alike.
_SWITCH_COST = 1.0
_PAUSE_DISCOUNT = 15.0  # Per second of silence before a word, because people mostly change turns at pauses.
_SCORE_FLOOR = 0.02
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
# NumPy and PyTorch need the loader paths of the parent where the system has no standard library directory.
_LOADER_ENV = ("LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH", "NIX_LD_LIBRARY_PATH")
_WORKER = Path(__file__).with_name("nemotron_worker.py").absolute()
_WATCHDOG = _WORKER.parents[1] / "shell" / "parent_death_exec.py"


@dataclass(frozen=True, slots=True)
class Nemotron:
    """The immutable selection of pinned local model artifacts for one config binding."""

    MAX_CLIPS: ClassVar[int] = MAX_CLIPS
    MAX_MEDIA_SECONDS: ClassVar[int] = MAX_MEDIA_SECONDS
    model_dir: str

    async def __call__(self, clips: Sequence[DiarizationClip]) -> list[tuple[int | None, ...]] | None:
        """Pack the worker input and give every timed word its most likely voice."""
        chunks, placements = await run_blocking_until_complete(_pack, clips)
        scores = await _run_worker(Path(self.model_dir), chunks)
        if scores is None:
            # Never log the worker's own errors, which may include data from the audio or its processing.
            logger.warning("call_remote_speaker_worker_failed")
            return None
        return await run_blocking_until_complete(_label_words, scores, clips, placements)


@dataclass(frozen=True, slots=True)
class _AudioChunk:
    """The complete input to the local worker for one clip, without transcript or call metadata."""

    audio: bytes
    samples: int
    separator: int


def _pack(clips: Sequence[DiarizationClip]) -> tuple[list[_AudioChunk], list[int]]:
    """Join the clips, and return where each one starts in samples."""
    packed, placements = [], []
    cursor = 0
    for clip in clips:
        samples = round(clip.seconds * RATE)
        separator = SEPARATOR_SAMPLES if clip.gap >= SEPARATOR_SAMPLES / RATE else 0
        first = cursor + separator
        cursor = first + samples
        packed.append(_AudioChunk(clip.audio, samples, separator))
        placements.append(first)
    return packed, placements


async def _run_worker(model_dir: Path, chunks: Sequence[_AudioChunk]) -> bytes | None:
    length = sum(chunk.samples + chunk.separator for chunk in chunks) // FRAME_SAMPLES
    if not chunks or length > _MAX_OUTPUT_FRAMES:
        return None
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
            env=_CHILD_ENV | {name: os.environ[name] for name in _LOADER_ENV if name in os.environ},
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
        scores = await worker.stdout.readexactly(length * CHANNELS)
        if await worker.stdout.read(1) or await worker.wait():
            return None
    except (OSError, asyncio.IncompleteReadError):
        return None
    else:
        return scores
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
    scores: bytes,
    clips: Sequence[DiarizationClip],
    placements: Sequence[int],
) -> list[tuple[int | None, ...]]:
    """Find the likeliest sequence of voices, where changing voice costs less after a pause.

    Every word gets the best guess, also during overlap. Withholding uncertain guesses made saved transcripts worse.
    """
    if max(scores, default=0) < 128:  # No voice was ever more likely than not.
        return [(None,) * len(clip.words) for clip in clips]
    tracks = [scores[channel::CHANNELS] for channel in range(CHANNELS)]
    totals = [0.0] * CHANNELS
    origins: list[list[int]] = []
    covered = spoken = 0.0  # Seconds in the meeting; packing shortens the silence between clips.
    for clip, first in zip(clips, placements, strict=True):
        begins = covered + clip.gap
        covered = max(covered, begins + clip.seconds)
        for start, end in clip.words:
            switch = _SWITCH_COST / (1 + _PAUSE_DISCOUNT * max(0.0, begins + start - spoken))
            spoken = max(spoken, begins + end)
            leader = max(range(CHANNELS), key=totals.__getitem__)
            origins.append([c if totals[c] >= totals[leader] - switch else leader for c in range(CHANNELS)])
            weight = 5 * min(max(end - start, 0.08), 0.6)
            frame = min(int((first + start * RATE) // FRAME_SAMPLES), len(tracks[0]) - 1)
            stop = max(frame + 1, math.ceil((first + end * RATE) / FRAME_SAMPLES))
            heard = [track[frame:stop] for track in tracks]
            totals = [
                max(totals[c], totals[leader] - switch)
                + weight * math.log(max(sum(heard[c]) / (255 * len(heard[c])), _SCORE_FLOOR))
                for c in range(CHANNELS)
            ]
    voice = max(range(CHANNELS), key=totals.__getitem__)
    path = []
    for origin in reversed(origins):
        path.append(voice)
        voice = origin[voice]
    path.reverse()
    numbers = {channel: number for number, channel in enumerate(dict.fromkeys(path), 1)}
    labels = iter(path)
    return [tuple(numbers[next(labels)] for _ in clip.words) for clip in clips]
