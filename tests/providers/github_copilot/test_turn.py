"""Validate external tool handoffs against the installed SDK's parsed events."""
# ruff: noqa: D103

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import TYPE_CHECKING
from uuid import uuid4

import pytest
from copilot.session_events import SessionEvent

from mindroom.llm.errors import ProviderError
from mindroom.llm.provider import ModelIdentity, ToolCallReady, TurnCompleted
from mindroom.providers.assistant_turn import TurnTimer
from mindroom.providers.github_copilot.turn import read_step

if TYPE_CHECKING:
    from mindroom.llm.provider import StreamEvent

_IDENTITY = ModelIdentity(provider="GitHub Copilot", id="test-model")


def _event(kind: str, **data: object) -> SessionEvent:
    return SessionEvent.from_dict({"type": kind, "id": str(uuid4()), "timestamp": "2026-01-01T00:00:00Z", "data": data})


def _assistant(*calls: dict[str, object]) -> SessionEvent:
    return _event("assistant.message", messageId="message", content="", toolRequests=list(calls))


def _call(name: str) -> dict[str, object]:
    return {"name": name, "toolCallId": "call-1", "arguments": {"a": 1, "b": 2}}


def _external(name: str, arguments: object) -> SessionEvent:
    return _event(
        "external_tool.requested",
        requestId="request-1",
        sessionId="session",
        toolCallId="call-1",
        toolName=name,
        arguments=arguments,
    )


async def _handoff(*events: SessionEvent) -> list[StreamEvent]:
    queue: asyncio.Queue[SessionEvent | Exception] = asyncio.Queue()
    for event in events:
        queue.put_nowait(event)
    session = SimpleNamespace(queue=queue, names={"search": "search"}, provider=_IDENTITY.provider)
    async with asyncio.timeout(1):
        return [event async for event in read_step(session, _IDENTITY, TurnTimer())]


@pytest.mark.asyncio
async def test_external_request_accepts_different_json_spelling() -> None:
    events = await _handoff(_external("search", '{"b":2,"a":1}'), _assistant(_call("search")))

    [queued] = [event.call for event in events if isinstance(event, ToolCallReady)]
    assert queued["function"]["name"] == "search"
    assert isinstance(events[-1], TurnCompleted)
    assert events[-1].stop_reason == "tool_use"


@pytest.mark.asyncio
async def test_external_request_cannot_replace_announced_arguments() -> None:
    with pytest.raises(ProviderError, match="did not match"):
        await _handoff(_assistant(_call("search")), _external("search", {"a": 2, "b": 2}))


@pytest.mark.asyncio
async def test_repeated_unoffered_batches_fail_without_waiting_for_idle() -> None:
    with pytest.raises(ProviderError, match="did not offer"):
        await _handoff(*[_assistant(_call("unknown")) for _ in range(3)])
