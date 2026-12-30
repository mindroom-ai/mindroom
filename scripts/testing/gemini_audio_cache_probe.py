"""Prepare or score a synthetic OpenRouter Gemini audio/cache comparison without network access."""

from __future__ import annotations

import argparse
import base64
import io
import json
import struct
import sys
import wave
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

_CASES = ("text", "voice-retained", "voice-omitted", "cache-control")
_SYSTEM = {"role": "system", "content": "This is a synthetic cache comparison. Use the supplied tool for lookups."}
_TOOL = {
    "type": "function",
    "function": {
        "name": "read_sample",
        "description": "Read an invented sample.",
        "parameters": {"type": "object", "properties": {"index": {"type": "integer"}}, "required": ["index"]},
    },
}
_PADDING = "The quick brown fox jumps over the lazy dog. " * 6000


def _audio_part() -> dict[str, object]:
    # Half a second of generated PCM test tone; no recordings or media files.
    frames = (struct.pack("<h", 1024) * 20 + struct.pack("<h", -1024) * 20) * 200
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setparams((1, 2, 16_000, 0, "NONE", "not compressed"))
        wav.writeframes(frames)
    return {
        "type": "input_audio",
        "input_audio": {"data": base64.b64encode(buffer.getvalue()).decode(), "format": "wav"},
    }


def _tool_exchange(index: int) -> tuple[dict[str, object], dict[str, object]]:
    call_id = f"call_{index}"
    return (
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": "read_sample", "arguments": json.dumps({"index": index})},
                },
            ],
        },
        {"role": "tool", "tool_call_id": call_id, "content": json.dumps({"result": f"Synthetic sample {index}."})},
    )


def _prepare(series: str, model: str, upstream: str, count: int) -> Iterator[dict[str, object]]:
    audio = _audio_part()
    for case in _CASES:
        # A different early namespace avoids warming a later arm with a prior arm's corpus.
        header = {"type": "text", "text": f"Synthetic series {series}, case {case}. Read the sample."}
        padding: dict[str, object] = {"type": "text", "text": _PADDING}
        if case == "cache-control":
            padding["cache_control"] = {"type": "ephemeral"}
        history: list[dict[str, object]] = []
        for position in range(1, count + 1):
            parts = [header]
            if case == "voice-retained" or (case == "voice-omitted" and position == 1):
                parts.append(audio)
            elif case == "voice-omitted":
                parts.append({"type": "text", "text": "Earlier audio omitted. Its transcript is synthetic sample."})
            yield {
                "series": series,
                "case": case,
                "sequence": position,
                "position": position,
                "body": {
                    "model": model,
                    "provider": {"only": [upstream], "allow_fallbacks": False, "require_parameters": True},
                    "tools": [_TOOL],
                    "messages": [_SYSTEM, {"role": "user", "content": [*parts, padding]}, *history],
                    "max_tokens": 128,
                    "stream": False,
                },
            }
            history.extend(_tool_exchange(position))


def _object(value: object) -> dict[str, object]:
    return cast("dict[str, object]", value) if isinstance(value, dict) else {}


def _token_count(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _has_cache_control(value: object) -> bool:
    if isinstance(value, dict):
        return "cache_control" in value or any(_has_cache_control(item) for item in value.values())
    return isinstance(value, list) and any(_has_cache_control(item) for item in value)


@dataclass(frozen=True, slots=True)
class _Observation:
    series: str
    case: str
    sequence: int
    position: int
    sent_at: datetime
    model: str
    options: dict[str, object]
    messages: list[object]
    upstream: str | None
    prompt_tokens: int | None
    cached_tokens: int | None
    cache_write_tokens: int | None


def _observe(line: str) -> _Observation:
    row = _object(json.loads(line))
    series, case, timestamp = row.get("series"), row.get("case"), row.get("sent_at")
    sequence, position = _token_count(row.get("sequence")), _token_count(row.get("position"))
    options = _object(row.get("body")).copy()
    messages, model = options.pop("messages", None), options.get("model")
    if (
        not isinstance(series, str)
        or not series.strip()
        or not isinstance(case, str)
        or case not in _CASES
        or sequence is None
        or position is None
        or not 1 <= position <= sequence
        or not isinstance(timestamp, str)
        or not isinstance(model, str)
        or not model.startswith("google/gemini-")
        or not isinstance(messages, list)
        or not messages
    ):
        msg = "expected a synthetic request row with series, case, sequence, position, sent_at and a Gemini body"
        raise ValueError(msg)
    sent_at = datetime.fromisoformat(timestamp)
    if sent_at.tzinfo is None:
        msg = "sent_at requires a UTC offset"
        raise ValueError(msg)
    if (_has_cache_control(options) or _has_cache_control(messages)) != (case == "cache-control"):
        msg = "cache_control markers belong only in the cache-control case, which requires one"
        raise ValueError(msg)
    response = _object(row.get("response"))
    upstream = response.get("provider")
    usage = _object(response.get("usage"))
    details = _object(usage.get("prompt_tokens_details"))
    return _Observation(
        series,
        case,
        sequence,
        position,
        sent_at,
        model,
        options,
        messages,
        upstream.strip() if isinstance(upstream, str) and upstream.strip() else None,
        _token_count(usage.get("prompt_tokens")),
        _token_count(details.get("cached_tokens")),
        _token_count(details.get("cache_write_tokens")),
    )


def _outcome(previous: _Observation, current: _Observation) -> str:
    if current.sequence != previous.sequence + 1:
        return "gap"
    if not 0 <= (current.sent_at - previous.sent_at).total_seconds() <= 300:
        return "outside-window"
    if current.options != previous.options or not (
        len(current.messages) > len(previous.messages)
        and current.messages[: len(previous.messages)] == previous.messages
    ):
        return "prefix-changed"
    if previous.upstream is None or current.upstream is None:
        return "upstream-unknown"
    if current.upstream != previous.upstream:
        return "upstream-changed"
    read_outcome = "miss" if current.cached_tokens == 0 else "hit"
    return "usage-unknown" if current.cached_tokens is None else read_outcome


def _score(lines: Iterable[str]) -> dict[str, object]:
    rows = sorted(
        (_observe(line) for line in lines if line.strip()),
        key=lambda row: (row.series, row.case, row.sequence),
    )
    implicit: list[dict[str, object]] = []
    explicit: list[dict[str, object]] = []
    buckets: dict[tuple[str, str, str, str], Counter[str]] = defaultdict(Counter)
    previous: _Observation | None = None
    for row in rows:
        call = {
            "series": row.series,
            "case": row.case,
            "sequence": row.sequence,
            "position": row.position,
            "model": row.model,
            "upstream": row.upstream,
            "prompt_tokens": row.prompt_tokens,
        }
        if previous is not None and (row.series, row.case) != (previous.series, previous.case):
            previous = None
        if previous is not None and row.sequence == previous.sequence:
            msg = "duplicate sequence in a series and case"
            raise ValueError(msg)
        if row.case == "cache-control":
            explicit.append({**call, "cache_write_tokens": row.cache_write_tokens})
        else:
            outcome = "start" if previous is None else _outcome(previous, row)
            implicit.append({**call, "cached_tokens": row.cached_tokens, "outcome": outcome})
            if row.upstream is not None and outcome in {"hit", "miss", "usage-unknown"}:
                position = "1" if row.position == 1 else "2+"
                buckets[(row.model, row.upstream, row.case, position)][outcome] += 1
        previous = row
    return {
        "observed_upstreams": sorted({row.upstream for row in rows if row.upstream is not None}),
        "implicit": {
            "calls": implicit,
            "buckets": [
                {
                    "model": model,
                    "upstream": upstream,
                    "case": case,
                    "position": position,
                    "hits": counts["hit"],
                    "misses": counts["miss"],
                    "usage_unknown": counts["usage-unknown"],
                    "miss_rate": counts["miss"] / measured if (measured := counts["hit"] + counts["miss"]) else None,
                }
                for (model, upstream, case, position), counts in sorted(buckets.items())
            ],
        },
        "explicit": {"calls": explicit},
    }


def main() -> None:
    """Emit synthetic request JSONL or score an explicitly supplied synthetic capture from stdin."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Emit trial requests as JSONL; do not send them")
    prepare.add_argument("--series", required=True, help="Unique synthetic trial label")
    prepare.add_argument("--model", required=True, help="OpenRouter Gemini model (google/gemini-…)")
    prepare.add_argument("--upstream", required=True, help="One OpenRouter upstream routing slug")
    prepare.add_argument("--requests", type=int, choices=range(3, 6), default=4, help="Requests per case (default: 4)")
    commands.add_parser("score", help="Score synthetic request rows annotated with sent_at and response, from stdin")
    args = parser.parse_args()
    if args.command == "prepare":
        if not args.series.strip() or not args.upstream.strip() or not args.model.startswith("google/gemini-"):
            prepare.error("expected a trial label, an upstream routing slug, and a google/gemini- model")
        for row in _prepare(args.series, args.model, args.upstream, args.requests):
            print(json.dumps(row, separators=(",", ":")))
    else:
        try:
            print(json.dumps(_score(sys.stdin), indent=2))
        except ValueError as exc:
            parser.error(str(exc))


if __name__ == "__main__":
    main()
