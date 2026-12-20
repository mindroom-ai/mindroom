"""Conservative alignment of Whisper word timings to the original transcript tokens."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping

__all__ = ["SpeechWord", "speech_tokens", "transcription_words"]

_TOKEN = re.compile(r"\S+")
_MAX_WORDS = 1024


@dataclass(frozen=True, slots=True)
class SpeechWord:
    """Character bounds in the original text and seconds in the validated upload."""

    first: int
    last: int
    start: float
    end: float


def speech_tokens(text: str) -> Iterator[re.Match[str]]:
    """Token boundary candidates; punctuation attached to a token remains in that token."""
    return _TOKEN.finditer(text)


def _word_key(token: str) -> str:
    left, right = 0, len(token)
    while left < right and unicodedata.category(token[left]).startswith("P"):
        left += 1
    while left < right and unicodedata.category(token[right - 1]).startswith("P"):
        right -= 1
    return unicodedata.normalize("NFC", token[left:right]).casefold()


def _matches(keys: Iterable[tuple[int, str]], targets: Iterable[str]) -> list[int]:
    """Find earliest matches in the supplied direction in one scan, or reject the inconsistent sequence."""
    remaining = iter(keys)
    matches = []
    for target in targets:
        index = next((index for index, key in remaining if key == target), None)
        if index is None:
            return []
        matches.append(index)
    return matches


def _nested_words(segments: object) -> list[object]:
    """Read native faster-whisper word lists in response order, ignoring segment-level estimates."""
    if not isinstance(segments, list) or len(segments) > _MAX_WORDS:
        return []
    words: list[object] = []
    for segment in segments:
        if not isinstance(segment, dict):
            return []
        entries = segment.get("words")
        if not isinstance(entries, list) or len(words) + len(entries) > _MAX_WORDS:
            return []
        words.extend(entries)
    return words


def transcription_words(text: str, response: Mapping[str, object], seconds: float) -> tuple[SpeechWord, ...]:
    """Keep bounded, monotonic estimates only where every valid alignment picks the same token."""
    words = response["words"] if "words" in response else _nested_words(response.get("segments"))
    if not isinstance(words, list) or not 0 < len(words) <= _MAX_WORDS or len(text) > 32_768:
        return ()
    targets: list[str] = []
    times: list[tuple[float, float]] = []
    previous = 0.0
    for entry in words:
        if not isinstance(entry, dict):
            return ()
        word, start, end = entry.get("word"), entry.get("start"), entry.get("end")
        if not (
            isinstance(word, str)
            and len(word) <= 256
            and isinstance(start, int | float)
            and isinstance(end, int | float)
            and not isinstance(start, bool)
            and not isinstance(end, bool)
            and previous <= start <= end <= seconds
        ):
            return ()
        tokens = word.split()
        if len(tokens) != 1 or not (key := _word_key(tokens[0])):
            return ()
        targets.append(key)
        times.append((float(start), float(end)))
        previous = end
    tokens = list(speech_tokens(text))
    keys = [(i, _word_key(match[0])) for i, match in enumerate(tokens)]
    first = _matches(keys, targets)
    if not first:
        return ()
    last = reversed(_matches(reversed(keys), reversed(targets)))
    # Zero-length entries can disambiguate repeated tokens but cannot provide speaker evidence.
    return tuple(
        SpeechWord(*tokens[i].span(), start, end)
        for i, j, (start, end) in zip(first, last, times, strict=True)
        if i == j and start < end
    )
