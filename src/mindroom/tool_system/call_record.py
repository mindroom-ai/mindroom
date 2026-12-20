"""The record each tool call leaves before it runs, which a reply a restart interrupted reads back."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from mindroom.tool_system.tool_function import ToolOutcome

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterator, Mapping

    from mindroom.tool_system.tool_function import ToolFunction

__all__ = [
    "MEMORY_WRITE_ACTIONS",
    "is_memory_write",
    "record_call",
    "record_memory_write_proposal",
    "recording_tool_call_summaries",
    "recording_tool_calls",
    "tool_call_summary",
    "tool_call_summary_only",
]


class _ToolCallRecorder(Protocol):
    """Records tool calls where the work that made them keeps its durable state."""

    async def memory_write_proposed(self) -> None:
        """Record a fresh memory write proposal without its arguments, even when it cannot run."""
        ...

    async def started(self, tool_name: str, args: Mapping[str, object], /) -> str | None:
        """Record a call before the tool runs; return its id, or ``None`` when nothing records it.

        Raises ``asyncio.CancelledError`` when the work the call belongs to was stopped or ended, so the tool never runs.
        """
        ...

    async def finished(self, call_id: str, tool_name: str, args: Mapping[str, object], result: object, /) -> None:
        """Record how a call ended; never raises, since the call already ran.

        ``result`` is what the call returned, a failed ``ToolOutcome`` when it answered its own failure, or the
        exception it raised.
        """
        ...


_recorder: ContextVar[_ToolCallRecorder | None] = ContextVar("mindroom_tool_call_recorder", default=None)


MEMORY_WRITE_ACTIONS = ("add", "update", "delete")


def is_memory_write(function: ToolFunction, arguments: Mapping[str, object]) -> bool:
    """Identify a write action of the canonical memory tool."""
    return (
        function.registered_toolkit == "memory"
        and function.name == "memory"
        and arguments.get("action") in MEMORY_WRITE_ACTIONS
    )


async def record_memory_write_proposal() -> None:
    """Notify the reply recorder at fresh proposal admission, not when a call actually starts."""
    if (recorder := _recorder.get()) is not None:
        await recorder.memory_write_proposed()


@contextmanager
def recording_tool_calls(recorder: _ToolCallRecorder | None) -> Iterator[None]:
    """Record every tool call made in this context, child tasks included; ``None`` records none of them."""
    token = _recorder.set(recorder)
    try:
        yield
    finally:
        _recorder.reset(token)


def tool_call_summary(*, failed: bool, label: str | None = None) -> str:
    """Return summary-only text shared by reply and operator records."""
    if label is None:
        recorder = _recorder.get()
        label = recorder.label if isinstance(recorder, _SummaryRecorder) else "Nested"
    return f"{label} tool call {'failed' if failed else 'completed'}."


@dataclass(frozen=True, slots=True)
class _SummaryRecorder:
    recorder: _ToolCallRecorder | None
    label: str = "Nested"

    async def memory_write_proposed(self) -> None:
        if self.recorder is not None:
            await self.recorder.memory_write_proposed()

    async def started(self, tool_name: str, _args: Mapping[str, object]) -> str | None:
        # Keep the real recorder's Stop check before the call enters its body.
        return await self.recorder.started(tool_name, {}) if self.recorder is not None else None

    async def finished(self, call_id: str, tool_name: str, _args: Mapping[str, object], result: object) -> None:
        assert self.recorder is not None  # Only a recorder that returned a call ID is finished.
        failed = isinstance(result, BaseException) or (isinstance(result, ToolOutcome) and result.is_error)
        summary = ToolOutcome(content=tool_call_summary(failed=failed, label=self.label), is_error=failed)
        await self.recorder.finished(call_id, tool_name, {}, summary)


def tool_call_summary_only() -> bool:
    """Return whether even operator tracking must omit this call's payloads."""
    return isinstance(_recorder.get(), _SummaryRecorder)


@contextmanager
def recording_tool_call_summaries(label: str = "Nested") -> Iterator[None]:
    """Keep names, Stop checks, and outcome status, without retaining arguments or results."""
    with recording_tool_calls(_SummaryRecorder(_recorder.get(), label)):
        yield


async def _ignore_result(_result: object) -> None:
    """Finish a call that left no durable record."""


async def record_call(tool_name: str, args: Mapping[str, object]) -> Callable[[object], Awaitable[None]]:
    """Record a call for the current work before its tool runs and return the callback that records its result.

    The work's record then names the call, and, as for any recorded call, a Stop committed first raises
    ``asyncio.CancelledError`` here so the call never starts.
    """
    recorder = _recorder.get()
    if recorder is None or (record_id := await recorder.started(tool_name, args)) is None:
        return _ignore_result

    async def finished(result: object) -> None:
        await recorder.finished(record_id, tool_name, args, result)

    return finished
