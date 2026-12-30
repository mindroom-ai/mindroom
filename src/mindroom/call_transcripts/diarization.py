"""Prepare unique media and project anonymous word labels onto the original transcript."""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING

from mindroom.background_tasks import run_blocking_until_complete
from mindroom.call_transcripts.segments import MAX_REMOTE_SPEAKER, SpeechResult, SpeechSegment, validated_segments
from mindroom.voice.word_times import speech_tokens

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence

    from mindroom.call_transcripts.store import StoredLine
    from mindroom.voice.word_times import SpeechWord

__all__ = ["REMOTE_PASS_SECONDS", "DiarizationClip", "DiarizationProvider", "RemoteClip", "attribute_remote"]

REMOTE_PASS_SECONDS = 40.0
# Exclude uploads too short to yield one playable sample at the 16 kHz speech resolution.
_MIN_CLIP_SECONDS = 1 / 32_000


@dataclass(frozen=True, slots=True)
class DiarizationClip:
    """Unique audio, its duration, gap from preceding coverage, and clip-relative word times in seconds."""

    audio: bytes
    seconds: float
    gap: float
    words: tuple[tuple[float, float], ...]


# One row per clip, one anonymous label or abstention per supplied word. None means no result for the batch.
type DiarizationProvider = Callable[[Sequence[DiarizationClip]], Awaitable[Sequence[Sequence[int | None]] | None]]


@dataclass(frozen=True, slots=True)
class RemoteClip:
    """One committed unlabeled remote line and its ephemeral audio and word estimates."""

    line: StoredLine
    audio: bytes
    words: tuple[SpeechWord, ...]


async def attribute_remote(
    provider: DiarizationProvider,
    clips: Sequence[RemoteClip],
) -> dict[str, tuple[SpeechSegment, ...]]:
    """Project the detector's word labels under the caller's pass and retention deadlines."""
    batch, originals = await run_blocking_until_complete(_pack, clips)
    if not any(originals):
        return {}
    labels = await provider(batch)
    if labels is None or len(labels) != len(batch):
        return {}
    return await run_blocking_until_complete(_project, labels, originals)


def _pack(clips: Sequence[RemoteClip]) -> tuple[list[DiarizationClip], list[RemoteClip | None]]:
    ordered = sorted(clips, key=lambda clip: clip.line.said_at)
    digests = [hashlib.sha256(clip.audio).digest() for clip in ordered]
    duplicates = Counter(digests)
    batch, originals, seen = [], [], set()
    last_end = None
    for clip, digest in zip(ordered, digests, strict=True):
        at, seconds = clip.line.said_at, clip.line.seconds
        if digest in seen or seconds <= _MIN_CLIP_SECONDS:
            continue
        seen.add(digest)
        projectable = bool(clip.words) and duplicates[digest] == 1
        words = tuple((word.start, word.end) for word in clip.words) if projectable else ()
        # Compute the actual gap before rebasing or rounding, including when prior clips overlap.
        batch.append(DiarizationClip(clip.audio, seconds, 0.0 if last_end is None else at - last_end, words))
        originals.append(clip if projectable else None)
        end = at + seconds
        last_end = end if last_end is None else max(last_end, end)
    return batch, originals


def _project(
    labels: Sequence[Sequence[int | None]],
    originals: Sequence[RemoteClip | None],
) -> dict[str, tuple[SpeechSegment, ...]]:
    result = {}
    for row, clip in zip(labels, originals, strict=True):
        if clip is None or len(row) != len(clip.words):
            continue
        if any(label is not None and (type(label) is not int or not 1 <= label <= MAX_REMOTE_SPEAKER) for label in row):
            continue
        if segments := _split_words(clip, row):
            result[clip.line.id] = segments
    return result


def _split_words(clip: RemoteClip, labels: Sequence[int | None]) -> tuple[SpeechSegment, ...]:
    text = clip.line.text
    assert text is not None
    words = {word.first: (word, label) for word, label in zip(clip.words, labels, strict=True)}
    marks: list[tuple[int, float, int | None]] = []
    previous_end = 0.0
    for token in speech_tokens(text):
        word, label = words.get(token.start(), (None, None))
        if not marks:
            marks.append((0, 0.0, label))
        elif label != marks[-1][2]:
            # An untimed run can have no measured space between its confidently timed neighbors.
            marks.append((token.start(), previous_end if word is None else word.start, label))
        if word is not None:
            previous_end = word.end
    seconds = clip.line.seconds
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
