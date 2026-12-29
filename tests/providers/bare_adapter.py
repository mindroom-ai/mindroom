"""Inspect model providers and their streams in tests."""

from __future__ import annotations

from math import ceil
from time import monotonic
from types import SimpleNamespace
from typing import TYPE_CHECKING

from mindroom.llm.provider import TurnCompleted
from mindroom.providers.pipeline.wrapped import WrappedProvider

if TYPE_CHECKING:
    import pytest

    from mindroom.llm.provider import ModelProvider, ModelRequest, StreamEvent


def bare_adapter(provider: ModelProvider) -> ModelProvider:
    """Return the adapter inside the pipeline stages the registry put around it.

    Production reads everything it needs through the ``ModelProvider`` contract; only tests that assert a route's
    settings, wire, or adapter class unwrap the pipeline.
    """
    while isinstance(provider, WrappedProvider):
        provider = provider.inner
    return provider


async def drain(provider: ModelProvider, request: ModelRequest) -> list[StreamEvent]:
    """Collect every event from a provider's stream."""
    return [event async for event in provider.stream(request)]


async def drain_into(events: list[StreamEvent], provider: ModelProvider, request: ModelRequest) -> None:
    """Append events as they arrive, keeping those a failing stream yielded before the failure."""
    async for event in provider.stream(request):
        events.append(event)  # noqa: PERF401


def completed(events: list[StreamEvent]) -> TurnCompleted:
    """Return the completion, asserting it was the last event."""
    turn = events[-1]
    assert isinstance(turn, TurnCompleted)
    return turn


def turn_clock_origin() -> float:
    """Leave room for TurnTimer.started, which still uses the real monotonic clock."""
    # Whole seconds keep dyadic offsets exact even when float spacing doubles at a power of two.
    return float(ceil(monotonic()) + 1)


def patch_turn_clock(monkeypatch: pytest.MonkeyPatch, *offsets: float) -> None:
    """Give chunk arrivals, standalone output and turn completion fixed times without affecting the event loop."""
    first = turn_clock_origin()
    clock = iter(first + offset for offset in offsets)
    monkeypatch.setattr("mindroom.providers.assistant_turn.time", SimpleNamespace(monotonic=clock.__next__))
