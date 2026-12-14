"""Ollama reasoning: the native ``thinking`` field streams as reasoning, and ``think`` is a typed setting."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from mindroom.ai_run_metadata import ReplyUsage
from mindroom.llm.messages import Message
from mindroom.llm.provider import ModelRequest, ReasoningDelta, TextDelta, UsageReported
from mindroom.llm.usage import RunMetrics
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
@pytest.mark.parametrize(
    "parts",
    [
        [{"thinking": "Plan."}, {"content": "Hi."}],
        [{"thinking": "Plan.", "content": "Hi."}],
        [{"content": "<think>Plan.</think>Hi."}],
    ],
    ids=["two-chunks", "one-native-chunk", "one-inline-chunk"],
)
async def test_ollama_thinking_and_text_need_distinct_chunks_for_native_decode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    parts: list[dict[str, str]],
) -> None:
    """Native timing wins over stream timing only when output arrives in multiple chunks."""
    patch_turn_clock(monkeypatch, 0, 1, 2)
    reply = ollama_ndjson(
        *(_chunk(**part) for part in parts[:-1]),
        {**_chunk(done=True, **parts[-1]), "eval_duration": 250_000_000},
    )

    _, events = await run_adapter(_OLLAMA, _REQUEST, tmp_path, reply)

    turn = completed(events)
    assert (turn.message.content, turn.message.reasoning_content) == ("Hi.", "Plan.")
    assert [event for event in events if isinstance(event, ReasoningDelta | TextDelta)] == [
        ReasoningDelta("Plan."),
        TextDelta("Hi."),
    ]
    metrics = turn.message.metrics
    split = len(parts) == 2
    assert (metrics.decode_duration, metrics.decode_output_tokens) == ((0.25, 5) if split else (None, 0))
    [partial] = [event.usage for event in events if isinstance(event, UsageReported) and not event.final]
    assert (partial.decode_duration, partial.decode_output_tokens) == (None, 0)
    run = RunMetrics()
    run.add(metrics, model_id=_OLLAMA["id"], provider="Ollama")
    published = ReplyUsage.of(run, provider="Ollama", configured_provider="ollama", model_id=_OLLAMA["id"]).to_wire()
    if split:
        assert published["output_tokens_per_second"] == "20"
    else:
        assert "output_tokens_per_second" not in published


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
