"""Ollama reasoning: the native ``thinking`` field streams as reasoning, and ``think`` is a typed setting."""

from __future__ import annotations

from itertools import count
from time import monotonic
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from mindroom.llm.messages import Message
from mindroom.llm.provider import ModelRequest, ReasoningDelta, TextDelta, UsageReported
from tests.providers.bare_adapter import completed, patch_turn_clock
from tests.providers.gemini_ollama_support import ollama_ndjson, run_adapter
from tests.providers.golden_support import hide_provider_environment

if TYPE_CHECKING:
    from pathlib import Path


_OLLAMA = {"provider": "ollama", "id": "qwen3.8:27b", "host": "http://ollama.test:11434"}
_REQUEST = ModelRequest(messages=[Message(role="user", content="Hi")])


@pytest.fixture(autouse=True)
def _isolated_provider_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    hide_provider_environment(monkeypatch)


def _chunk(*, done: bool = False, **message: str) -> dict[str, Any]:
    chunk: dict[str, Any] = {
        "model": _OLLAMA["id"],
        "created_at": "2026-10-20T00:00:00Z",
        "done": done,
        "message": {"role": "assistant", "content": "", **message},
    }
    if done:
        chunk.update({"done_reason": "stop", "prompt_eval_count": 7, "eval_count": 5})
    return chunk


@pytest.mark.asyncio
async def test_ollama_streams_native_thinking_as_reasoning(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Native thinking streams apart from the answer, and provider decode timing wins over stream timing."""
    clock = count(monotonic() + 1, 1.0)
    monkeypatch.setattr("mindroom.providers.assistant_turn.time", SimpleNamespace(monotonic=clock.__next__))
    reply = ollama_ndjson(
        _chunk(thinking="Plan"),
        _chunk(thinking=" first."),
        _chunk(content="Hi"),
        _chunk(content=" there"),
        {**_chunk(done=True), "eval_duration": 250_000_000},
    )

    _, events = await run_adapter(_OLLAMA, _REQUEST, tmp_path, reply)

    turn = completed(events)
    assert (turn.message.content, turn.message.reasoning_content) == ("Hi there", "Plan first.")
    assert "".join(event.text for event in events if isinstance(event, ReasoningDelta)) == "Plan first."
    assert "".join(event.text for event in events if isinstance(event, TextDelta)) == "Hi there"
    assert (turn.message.metrics.decode_duration, turn.message.metrics.decode_output_tokens) == (0.25, 5)
    [partial] = [event.usage for event in events if isinstance(event, UsageReported) and not event.final]
    assert (partial.decode_duration, partial.decode_output_tokens) == (None, 0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("chunks", "tokens", "duration_ns"),
    [(1, 5, 250_000_000), (2, 1, 250_000_000), (2, 5, 40_000_000)],
    ids=["one-chunk", "one-token", "below-50ms"],
)
async def test_ollama_does_not_publish_ineligible_native_decode_timing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    chunks: int,
    tokens: int,
    duration_ns: int,
) -> None:
    """Eligibility applies even when the server measures generation, and only final usage can publish the rate."""
    patch_turn_clock(monkeypatch, 0, *([0.25] if chunks == 2 else []), 1)
    done = {**_chunk(done=True, content="Hi."), "eval_count": tokens, "eval_duration": duration_ns}
    reply = ollama_ndjson(*([_chunk(content="Well, ")] if chunks == 2 else []), done)

    _, events = await run_adapter(_OLLAMA, _REQUEST, tmp_path, reply)

    reports = [event.usage for event in events if isinstance(event, UsageReported)]
    assert len(reports) == 2
    for metrics in [*reports, completed(events).message.metrics]:
        assert (metrics.decode_duration, metrics.decode_output_tokens) == (None, 0)


@pytest.mark.asyncio
@pytest.mark.parametrize("think", [True, False, "high"])
async def test_ollama_think_setting_reaches_the_chat_request(tmp_path: Path, think: bool | str) -> None:
    """``extra_kwargs.think`` is sent as authored: on or off, or an effort level for models that take one."""
    config = {**_OLLAMA, "extra_kwargs": {"think": think}}

    request, _ = await run_adapter(config, _REQUEST, tmp_path, ollama_ndjson(_chunk(done=True)))

    assert request["body"]["think"] == think


@pytest.mark.asyncio
async def test_ollama_sends_no_think_setting_unless_one_is_set(tmp_path: Path) -> None:
    """Without ``think``, the model thinks or not as Ollama decides for it."""
    request, _ = await run_adapter(_OLLAMA, _REQUEST, tmp_path, ollama_ndjson(_chunk(done=True)))

    assert "think" not in request["body"]
