"""Offline caller-facing tests for the synthetic Gemini audio cache comparison."""

from __future__ import annotations

import base64
import io
import json
import subprocess
import sys
import unittest
import wave
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Sequence

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts/testing/gemini_audio_cache_probe.py"
_MODEL = "google/gemini-synthetic"
_ROUTE = {"only": ["vertex-synthetic"], "allow_fallbacks": False, "require_parameters": True}
_EPOCH = datetime(2000, 1, 1, tzinfo=UTC)


def _run(*args: str, rows: Sequence[dict[str, Any]] = ()) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(_SCRIPT), *args],
        input="".join(json.dumps(row) + "\n" for row in rows),
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )


def _prepare(*args: str) -> subprocess.CompletedProcess[str]:
    return _run("prepare", "--model", _MODEL, "--upstream", "vertex-synthetic", "--series", "trial-a", *args)


def _observed(
    case: str,
    sequence: int,
    *,
    position: int | None = None,
    elapsed: int | None = None,
    tools: str = "stable",
    upstream: str | None = "Synthetic Vertex",
    details: dict[str, object] | None = None,
) -> dict[str, Any]:
    response: dict[str, object] = {"provider": upstream, "usage": {"prompt_tokens": 60_001}}
    if details is not None:
        response["usage"] = {"prompt_tokens": 60_001, "prompt_tokens_details": details}
    if case == "cache-control":
        system = [{"type": "text", "text": "stable", "cache_control": {"type": "ephemeral"}}]
    else:
        system = "stable"
    return {
        "series": "trial-a",
        "case": case,
        "sequence": sequence,
        "position": sequence if position is None else position,
        "sent_at": (_EPOCH + timedelta(seconds=sequence if elapsed is None else elapsed)).isoformat(),
        "body": {
            "model": _MODEL,
            "provider": _ROUTE,
            "tools": [{"function": {"name": tools}}],
            "messages": [{"role": "system", "content": system}]
            + [{"role": "user", "content": f"message {index}"} for index in range(sequence)],
        },
        "response": response,
    }


class TestGeminiAudioCacheProbe(unittest.TestCase):
    """Exercise the offline CLI with synthetic wire requests and responses."""

    def test_prepare_isolates_cases_and_grows_the_tool_loop(self) -> None:
        """Only omission replaces early audio, and only the explicit case sends a cache marker."""
        for count in (3, 5):
            with self.subTest(count=count):
                result = _prepare("--requests", str(count))
                assert result.returncode == 0, result.stderr
                rows = [json.loads(line) for line in result.stdout.splitlines()]
                assert len(rows) == 4 * count
                cases = {case: [row for row in rows if row["case"] == case] for case in {row["case"] for row in rows}}
                assert set(cases) == {"text", "voice-retained", "voice-omitted", "cache-control"}
                text_body = cases["text"][0]["body"]
                namespaces = set()
                for case, arm in cases.items():
                    assert (
                        [row["sequence"] for row in arm]
                        == [row["position"] for row in arm]
                        == list(
                            range(1, count + 1),
                        )
                    )
                    for index, row in enumerate(arm):
                        body = row["body"]
                        messages = body["messages"]
                        early = messages[1]["content"]
                        namespaces.add(early[0]["text"])
                        assert 50_000 < len(early[-1]["text"].split()) < 70_000
                        assert body["provider"] == _ROUTE
                        assert body["model"] == _MODEL
                        assert body["tools"] == text_body["tools"]
                        assert messages[0] == text_body["messages"][0]
                        assert ("cache_control" in early[-1]) == (case == "cache-control")
                        audio = [part for part in early if part["type"] == "input_audio"]
                        assert bool(audio) == (case == "voice-retained" or (case == "voice-omitted" and index == 0))
                        if audio:
                            with wave.open(io.BytesIO(base64.b64decode(audio[0]["input_audio"]["data"]))) as wav:
                                assert wav.getnframes() > 0
                        if index:
                            previous = arm[index - 1]["body"]["messages"]
                            assert [message["role"] for message in messages[-2:]] == ["assistant", "tool"]
                            assert (messages[:-2] == previous) == (case != "voice-omitted" or index > 1)
                assert len(namespaces) == 4

    def test_prepared_omission_is_changed_once_then_an_extension(self) -> None:
        """Feed a generated series through the scorer with canned route and usage observations."""
        prepared = _prepare("--requests", "3")
        assert prepared.returncode == 0, prepared.stderr
        rows = [json.loads(line) for line in prepared.stdout.splitlines()]
        for row in rows:
            row["sent_at"] = (_EPOCH + timedelta(seconds=row["sequence"])).isoformat()
            row["response"] = {"provider": "Synthetic Vertex", "usage": {"prompt_tokens_details": {"cached_tokens": 0}}}
        scored = _run("score", rows=rows)
        assert scored.returncode == 0, scored.stderr
        report = json.loads(scored.stdout)
        outcomes = {
            case: [row["outcome"] for row in report["implicit"]["calls"] if row["case"] == case]
            for case in ("text", "voice-retained", "voice-omitted")
        }
        assert outcomes == {
            "text": ["start", "miss", "miss"],
            "voice-retained": ["start", "miss", "miss"],
            "voice-omitted": ["start", "prefix-changed", "miss"],
        }
        assert all(row["cache_write_tokens"] is None for row in report["explicit"]["calls"])

    def test_score_reports_position_buckets_and_separates_unknowns_and_writes(self) -> None:
        """Use only verified five-minute extensions with known read counters for the miss rate."""
        rows = [
            _observed("text", 1, details={"cached_tokens": 0}),
            _observed("text", 2, elapsed=301, details={"cached_tokens": 0}),
            _observed("text", 3, position=1, details={"cached_tokens": 58_000}, elapsed=302),
            _observed("voice-retained", 1),
            _observed("voice-retained", 2, details={"cached_tokens": 0}),
            _observed("voice-retained", 3),
            _observed("voice-retained", 4, details={"cached_tokens": 59_000}),
            _observed("cache-control", 1, details={"cached_tokens": 0, "cache_write_tokens": 52_000}),
            _observed("cache-control", 2, details={"cached_tokens": 52_000, "cache_write_tokens": 0}),
            _observed("cache-control", 3, details={"cached_tokens": 0}),
        ]
        result = _run("score", rows=rows[::-1])
        assert result.returncode == 0, result.stderr
        report = json.loads(result.stdout)
        by_bucket = {(row["case"], row["position"]): row for row in report["implicit"]["buckets"]}
        assert set(by_bucket) == {("text", "1"), ("text", "2+"), ("voice-retained", "2+")}
        assert by_bucket[("text", "1")]["miss_rate"] == 0.0
        assert by_bucket[("text", "2+")]["miss_rate"] == 1.0  # Exactly 300 seconds is in-window.
        voice = by_bucket[("voice-retained", "2+")]
        assert (voice["hits"], voice["misses"], voice["usage_unknown"], voice["miss_rate"]) == (1, 1, 1, 0.5)
        voice_calls = [row for row in report["implicit"]["calls"] if row["case"] == "voice-retained"]
        assert [row["cached_tokens"] for row in voice_calls] == [None, 0, None, 59_000]
        assert [row["cache_write_tokens"] for row in report["explicit"]["calls"]] == [52_000, 0, None]

    def test_score_excludes_changed_prefix_unverified_route_expired_and_missing_steps(self) -> None:
        """Do not treat zero usage on an incomparable pair as a miss."""
        zero = {"cached_tokens": 0}
        rows = [
            _observed("voice-omitted", 1, details=zero),
            _observed("voice-omitted", 2, tools="changed", details=zero),
            _observed("voice-omitted", 3, tools="changed", elapsed=303, details=zero),
            _observed("voice-omitted", 4, tools="changed", elapsed=304, upstream="Another upstream", details=zero),
            _observed("voice-omitted", 5, tools="changed", elapsed=305, upstream=None, details=zero),
            _observed("voice-omitted", 7, tools="changed", elapsed=306, details=zero),
        ]
        result = _run("score", rows=rows)
        assert result.returncode == 0, result.stderr
        report = json.loads(result.stdout)
        assert report["observed_upstreams"] == ["Another upstream", "Synthetic Vertex"]
        assert [row["outcome"] for row in report["implicit"]["calls"]] == [
            "start",
            "prefix-changed",
            "outside-window",
            "upstream-changed",
            "upstream-unknown",
            "gap",
        ]
        assert report["implicit"]["buckets"] == []

    def test_requires_explicit_mode_and_bounded_request_count(self) -> None:
        """Invoking the CLI without arguments never starts a comparison."""
        missing_mode = _run()
        assert missing_mode.returncode == 2
        assert "command" in missing_mode.stderr
        assert _prepare("--requests", "6").returncode == 2

    def test_cannot_mix_marked_requests_into_the_implicit_arms(self) -> None:
        """Reject mislabeled observations rather than counting them as implicit misses."""
        row = _observed("cache-control", 1)
        row["case"] = "text"
        result = _run("score", rows=[row])
        assert result.returncode == 2
        assert "cache_control markers belong only" in result.stderr
