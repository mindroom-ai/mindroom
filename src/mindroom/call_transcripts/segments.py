"""The text of one call upload and optional timed estimates for its remote speech."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mindroom.voice.word_times import SpeechWord

__all__ = ["MAX_REMOTE_SPEAKER", "SpeechResult", "SpeechSegment", "validated_segments"]

MAX_REMOTE_SPEAKER = 16
_MAX_SEGMENTS = 64


@dataclass(frozen=True, slots=True)
class SpeechSegment:
    """One stretch with millisecond offsets relative to the validated upload, not the call."""

    start_ms: float
    end_ms: float
    text: str
    remote_speaker: int | None = None
    """An anonymous estimate within one recorder's remote audio for this call, never an identity."""


@dataclass(frozen=True, slots=True)
class SpeechResult:
    """The full transcript text, optionally divided into timed remote segments."""

    text: str
    segments: tuple[SpeechSegment, ...] = ()
    words: tuple[SpeechWord, ...] = ()


def validated_segments(
    result: SpeechResult,
    *,
    seconds: float,
    allow_untimed: bool = False,
) -> tuple[SpeechSegment, ...]:
    """Validate a remote split; an empty tuple tells the caller to keep the whole plain line.

    Timing, text, or count errors make the entire split unusable. A bad label only loses that label.
    Only a locally projected split may keep an unlabeled segment with no measured duration.
    """
    if not 0 < len(result.segments) <= _MAX_SEGMENTS:
        return ()
    segments = []
    words: list[str] = []
    previous_end = 0.0
    # Bound offsets before converting to seconds, where the playable endpoint can be compared without rounding it down.
    upper_ms = math.ceil(seconds * 1000.0)
    for segment in result.segments:
        start, end = segment.start_ms, segment.end_ms
        if not (
            isinstance(start, int | float)
            and isinstance(end, int | float)
            and not isinstance(start, bool)
            and not isinstance(end, bool)
            and previous_end <= start <= end <= upper_ms
            and (start < end or (allow_untimed and segment.remote_speaker is None))
            and end / 1000.0 <= seconds
        ):
            return ()
        if not isinstance(segment.text, str) or not (text := segment.text.strip()):
            return ()
        words.extend(text.split())
        label = segment.remote_speaker
        if isinstance(label, bool) or not isinstance(label, int) or not 1 <= label <= MAX_REMOTE_SPEAKER:
            label = None
        segments.append(replace(segment, text=text, remote_speaker=label))
        previous_end = end
    return tuple(segments) if words == result.text.split() else ()
