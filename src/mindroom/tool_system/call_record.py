"""The record each tool call leaves before it runs, which a reply a restart interrupted reads back."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from mindroom.tool_system.tool_function import ToolOutcome

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterator, Mapping


class _ToolCallRecorder(Protocol):
    """Records tool calls where the work that made them keeps its durable state."""

    async def started(self, tool_name: str, args: Mapping[str, object]) -> str | None:
        """Record a call before the tool runs; return its id, or ``None`` when nothing records it.

        Raises ``asyncio.CancelledError`` when the work the call belongs to was stopped or ended, so the tool never runs.
        """
        ...

    async def finished(self, call_id: str, tool_name: str, args: Mapping[str, object], result: object) -> None:
        """Record how a call ended; never raises, since the call already ran.

        ``result`` is what the call returned, a failed ``ToolOutcome`` when it answered its own failure, or the
        exception it raised.
        """
        ...


_recorder: ContextVar[_ToolCallRecorder | None] = ContextVar("mindroom_tool_call_recorder", default=None)


def tool_call_recorder() -> _ToolCallRecorder | None:
    """Return the recorder of the work the current task runs tools for, if any."""
    return _recorder.get()


@contextmanager
def recording_tool_calls(recorder: _ToolCallRecorder | None) -> Iterator[None]:
    """Record every tool call made in this context, child tasks included; ``None`` records none of them."""
    token = _recorder.set(recorder)
    try:
        yield
    finally:
        _recorder.reset(token)


def tool_call_summary(*, failed: bool) -> str:
    """Return summary-only text shared by reply and operator records."""
    return "Code Mode tool call failed." if failed else "Code Mode tool call completed."


@dataclass(frozen=True, slots=True)
class _SummaryRecorder:
    recorder: _ToolCallRecorder | None

    async def started(self, tool_name: str, args: Mapping[str, object]) -> str | None:
        del args
        # Keep the real recorder's Stop check before the call enters its body.
        return None if self.recorder is None else await self.recorder.started(tool_name, {})

    async def finished(self, call_id: str, tool_name: str, args: Mapping[str, object], result: object) -> None:
        del args
        if self.recorder is not None:
            failed = isinstance(result, BaseException) or (isinstance(result, ToolOutcome) and result.is_error)
            summary = ToolOutcome(content=tool_call_summary(failed=failed), is_error=failed)
            await self.recorder.finished(call_id, tool_name, {}, summary)


def tool_call_summary_only() -> bool:
    """Return whether even operator tracking must omit this call's payloads."""
    return isinstance(tool_call_recorder(), _SummaryRecorder)


@contextmanager
def recording_tool_call_summaries() -> Iterator[None]:
    """Keep names, Stop checks, and outcome status, without retaining the guest's arguments or results."""
    with recording_tool_calls(_SummaryRecorder(tool_call_recorder())):
        yield


async def record_call(tool_name: str, args: Mapping[str, object]) -> Callable[[object], Awaitable[None]]:
    """Record a call whose tool then runs outside this work's recording, as a background job does; return its finish.

    The work's record then names the call, and, as for any recorded call, a Stop committed first raises
    ``asyncio.CancelledError`` here so the call never starts.
    """
    recorder = _recorder.get()
    record_id = None if recorder is None else await recorder.started(tool_name, args)

    async def finished(result: object) -> None:
        if recorder is not None and record_id is not None:
            await recorder.finished(record_id, tool_name, args, result)

    return finished
