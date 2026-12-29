"""The request-log settings and the per-request context callers bind around a run."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import pytest
from pydantic import ValidationError

from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config, dashboard_config_schema
from mindroom.config.models import DebugConfig
from mindroom.llm.request_context import RequestAttribution, current_llm_request_log_context, json_safe
from mindroom.response_turn import build_llm_request_log_context, stream_with_llm_request_log_context
from mindroom.run_metadata_keys import MATRIX_SOURCE_EVENT_IDS_METADATA_KEY, MATRIX_SOURCE_EVENT_PROMPTS_METADATA_KEY


def test_debug_config_parses() -> None:
    """Debug config should parse both explicit and default request logging settings."""
    config = Config.model_validate(
        {
            "models": {"default": {"provider": "openai", "id": "test-model"}},
            "debug": {
                "log_llm_requests": True,
                "llm_request_log_dir": "custom-logs",
                "llm_request_log_retention_days": 30,
            },
        },
    )
    same_settings = DebugConfig(
        log_llm_requests=True,
        llm_request_log_dir="custom-logs",
        llm_request_log_retention_days=30,
    )
    assert config.debug == same_settings
    assert DebugConfig().llm_request_log_retention_days == 14
    assert DebugConfig(llm_request_log_retention_days=0).llm_request_log_retention_days == 0
    assert (
        Config.model_validate({"models": {"default": {"provider": "openai", "id": "test-model"}}}).debug
        == DebugConfig()
    )


def test_agent_debug_opt_out_serializes_only_when_explicit() -> None:
    """Omission and null keep existing config dumps and the hashes computed from them."""
    agent = AgentConfig(display_name="Demo")
    assert "log_llm_requests" not in agent.model_dump()
    for flag in (None, True, False):
        updated = AgentConfig.model_validate({"display_name": "Demo", "log_llm_requests": flag})
        expected = {} if flag is None else {"log_llm_requests": flag}
        assert updated.model_dump() == agent.model_dump() | expected


def test_debug_policy_generation_is_internal_to_the_snapshot() -> None:
    """Log ordering is assigned eagerly and copied without changing config identity or dashboard fields."""
    older, newer = DebugConfig(), DebugConfig()
    assert older == newer
    assert newer.llm_request_log_policy_generation > older.llm_request_log_policy_generation
    assert older.model_copy().llm_request_log_policy_generation == older.llm_request_log_policy_generation
    key = "llm_request_log_policy_generation"
    assert key not in older.model_dump()
    assert key not in dashboard_config_schema()["$defs"]["DebugConfig"]["properties"]


@pytest.mark.parametrize("value", [-1, True, False, "7", 7.0])
def test_debug_config_rejects_invalid_retention_days(value: object) -> None:
    """Retention accepts only nonnegative integers, not booleans, strings, or floats."""
    with pytest.raises(ValidationError, match="llm_request_log_retention_days"):
        DebugConfig.model_validate({"llm_request_log_retention_days": value})


def test_json_safe_gives_every_value_a_json_view() -> None:
    """Keys become text, other sequences lists, bytes base64, dataclasses dicts, and unknown values their repr."""

    @dataclass
    class Part:
        kind: str
        data: bytes

    class Mode(StrEnum):
        FAST = "fast"

    class UnhashableType(type):
        __hash__ = None

    class Opaque(metaclass=UnhashableType):
        def __repr__(self) -> str:
            return "<opaque>"

    value = {
        "text": "hi",
        7: 2.5,
        (1, 2): Mode.FAST,
        None: [False, ("a", frozenset({"b"}))],
        "part": Part(kind="image", data=b"\x00\x01"),
        "nested": {"list": [1, {"raw": b"ab"}], "other": Opaque()},
    }

    assert json_safe(value) == {
        "text": "hi",
        "7": 2.5,
        "(1, 2)": "fast",
        "None": [False, ["a", ["b"]]],
        "part": {"kind": "image", "data": "AAE="},
        "nested": {"list": [1, {"raw": "YWI="}], "other": "<opaque>"},
    }


def test_request_context_names_each_source_event_once() -> None:
    """A coalesced turn lists the reply target first, then each other source event and its prompt."""
    context = build_llm_request_log_context(
        RequestAttribution(
            agent_id="assistant",
            session_id="session-1",
            room_id="!room:localhost",
            thread_id=None,
            reply_to_event_id="$reply",
            requester_id="@user:localhost",
            correlation_id="corr-1",
        ),
        prompt="Hi",
        model_prompt=None,
        full_prompt="System. Hi",
        metadata={
            MATRIX_SOURCE_EVENT_IDS_METADATA_KEY: ["$first", "$reply", "", 7, "$first"],
            MATRIX_SOURCE_EVENT_PROMPTS_METADATA_KEY: {"$first": "First", "$reply": "Hi", "": "dropped", "$bad": 1},
        },
    )

    assert context == {
        "agent_id": "assistant",
        "session_id": "session-1",
        "correlation_id": "corr-1",
        "current_turn_prompt": "Hi",
        "full_prompt": "System. Hi",
        "room_id": "!room:localhost",
        "reply_to_event_id": "$reply",
        "requester_id": "@user:localhost",
        "source_event_ids": ["$reply", "$first"],
        "source_event_prompts": {"$first": "First", "$reply": "Hi"},
    }


class _PlainAsyncIterator:
    """Async iterator without aclose(), valid under the AsyncIterator contract."""

    def __init__(self, values: list[str]) -> None:
        self._values = values
        self.contexts: list[dict[str, object]] = []

    def __aiter__(self) -> _PlainAsyncIterator:
        return self

    async def __anext__(self) -> str:
        if not self._values:
            raise StopAsyncIteration
        self.contexts.append(current_llm_request_log_context())
        return self._values.pop(0)


@pytest.mark.asyncio
async def test_stream_with_llm_request_log_context_accepts_plain_async_iterator() -> None:
    """Request-log stream binding should not require an aclose method."""
    source = _PlainAsyncIterator(["one", "two"])

    items = [
        item async for item in stream_with_llm_request_log_context(source, request_context={"correlation_id": "corr-1"})
    ]

    assert items == ["one", "two"]
    assert source.contexts == [{"correlation_id": "corr-1"}, {"correlation_id": "corr-1"}]
