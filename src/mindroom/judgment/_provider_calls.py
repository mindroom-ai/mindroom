"""Capture attempts in the evaluation that owns them, even when it never returns an answer."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING

from mindroom.llm.provider import ProviderCallSink

if TYPE_CHECKING:
    from collections.abc import Iterator

    from mindroom.llm.usage import ProviderCall

__all__ = ["capture_provider_calls", "current_provider_call_sink"]

current_provider_call_sink: ContextVar[ProviderCallSink | None] = ContextVar("judgment_calls", default=None)


@contextmanager
def capture_provider_calls() -> Iterator[list[ProviderCall]]:
    """Give this evaluation its own recorder without attaching it to a response run."""
    calls: list[ProviderCall] = []
    token = current_provider_call_sink.set(ProviderCallSink(record=calls.append))
    try:
        yield calls
    finally:
        current_provider_call_sink.reset(token)
