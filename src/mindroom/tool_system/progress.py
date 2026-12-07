"""Live progress text that a running tool call reports to whatever owns the call.

A dispatched call and a background job mask the latest report before showing it in live reply frames and job
summaries, respectively; a sandbox runner forwards it to the primary. Reports are retained whole within the
redaction scan budget and withheld above it. The listener is bound to the call's context, which tool offloading
copies into its threads; a thread a tool starts itself must capture ``report_tool_progress`` from that context.
A call reports structured facts about its result, such as a command's exit status, the same way.
"""

from __future__ import annotations

import asyncio
import re
import threading
from contextlib import asynccontextmanager, contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING

from mindroom.constants import REDACTION_MAX_TEXT_INPUT_CHARS
from mindroom.redaction import REDACTED, REDACTION_FAILED, redact_sensitive_text

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Iterator

__all__ = [
    "OUTPUT_WRITE_STARTED",
    "OUTPUT_WRITE_TRACKING_HEADER",
    "LatestProgress",
    "append_bounded_text",
    "display_progress",
    "note_tool_output_write",
    "output_write_tracking_headers",
    "report_tool_metadata",
    "report_tool_progress",
    "shown_progress",
    "structured_result_requested",
    "structured_tool_result",
    "tool_progress_reporter",
    "tool_progress_through",
    "track_tool_output_writes",
]

# A live reply shows this much of a running call's output.
_SHOWN_PROGRESS_CHARS = 1000
_REPORTER: ContextVar[Callable[[str], None] | None] = ContextVar("tool_progress_reporter", default=None)
_RESULT_METADATA: ContextVar[dict[str, object] | None] = ContextVar("tool_result_metadata", default=None)


# Reported by the runner separately from the model-visible output, which hooks may replace.
OUTPUT_WRITE_STARTED = "output_write_started"
OUTPUT_WRITE_TRACKING_HEADER = "x-mindroom-track-output-writes"


@dataclass(slots=True)
class _OutputWrites:
    started: bool = False


_OUTPUT_WRITES: ContextVar[_OutputWrites | None] = ContextVar("tool_output_writes", default=None)


@contextmanager
def track_tool_output_writes(*, enabled: bool) -> Iterator[_OutputWrites]:
    """Observe an output-file write, including one started by a thread or a nested call."""
    writes = _OutputWrites()
    if not enabled:
        yield writes
        return
    token = _OUTPUT_WRITES.set(writes)
    try:
        yield writes
    finally:
        _OUTPUT_WRITES.reset(token)
        if writes.started:
            note_tool_output_write()


def output_write_tracking_headers() -> dict[str, str]:
    """Opt into a separate worker receipt fact only where the caller needs replay proof."""
    return {OUTPUT_WRITE_TRACKING_HEADER: "1"} if _OUTPUT_WRITES.get() is not None else {}


def note_tool_output_write() -> None:
    """Record that an output write may have begun, regardless of how the call finishes."""
    if (writes := _OUTPUT_WRITES.get()) is not None:
        writes.started = True


def append_bounded_text(previous: str | None, delta: str) -> str | None:
    """Append intact text within the scan budget; None withholds this run and all its later deltas."""
    if previous is None or len(previous) + len(delta) > REDACTION_MAX_TEXT_INPUT_CHARS:
        return None
    return previous + delta


def _bounded_report(text: str) -> str:
    return text if len(text) <= REDACTION_MAX_TEXT_INPUT_CHARS else REDACTION_FAILED


# Bare bearer phrases can preserve prose words in general redaction, but a repeated prompt is ambiguous.
_REPEATED_BEARER_LABEL = re.compile(r"\bbearer(?:[ \t]++token)?[ \t]*+\r[ \t\r]*+bearer[ \t]", re.IGNORECASE)


def _collapse_carriage_returns(text: str) -> str:
    return "\n".join(line.rstrip("\r").rsplit("\r", 1)[-1] for line in text.split("\n"))


def shown_progress(text: str, *, limit: int = _SHOWN_PROGRESS_CHARS) -> str:
    """Mask intact output and resolve carriage-return redraws before keeping the visible tail."""
    redacted = redact_sensitive_text(text)
    if "\r" in redacted:
        collapsed = _collapse_carriage_returns(redacted)
        if collapsed != redact_sensitive_text(_collapse_carriage_returns(text)) or _REPEATED_BEARER_LABEL.search(text):
            return REDACTED
        redacted = collapsed
    return redacted[-limit:]


class LatestProgress:
    """One bounded latest report from any thread; an optional loop-owned reader takes it on notification."""

    def __init__(self, loop: asyncio.AbstractEventLoop | None = None) -> None:
        self._loop = loop
        self._lock = threading.Lock()
        self._text: str | None = None
        self._sealed = False
        self._wake_scheduled = False
        self.changed = asyncio.Event() if loop is not None else None

    def report(self, text: str) -> None:
        """Replace the latest value, waking the reader only when the slot first becomes pending."""
        with self._lock:
            self._drop_if_loop_closed()
            if self._sealed:
                return
            wake = self._text is None and not self._wake_scheduled
            self._text = _bounded_report(text)
            if self._loop is not None and wake:
                try:
                    self._loop.call_soon_threadsafe(self._wake)
                except RuntimeError:  # The loop closed before it could accept this report.
                    self._text, self._sealed = None, True
                else:
                    self._wake_scheduled = True

    def _drop_if_loop_closed(self) -> None:
        if self._loop is not None and self._loop.is_closed():
            self._text, self._sealed = None, True

    def _wake(self) -> None:
        with self._lock:
            self._wake_scheduled = False
            if self._text is not None and self.changed is not None:
                self.changed.set()

    def read(self) -> str | None:
        """Read the latest report without consuming it."""
        with self._lock:
            self._drop_if_loop_closed()
            return self._text

    def take(self) -> str | None:
        """Consume the latest report and clear its notification on the reader's loop."""
        with self._lock:
            self._drop_if_loop_closed()
            text, self._text = self._text, None
            if self.changed is not None:
                self.changed.clear()
            return text

    def seal(self) -> None:
        """Stop accepting reports while preserving the final value; wake any waiting reader on its loop."""
        with self._lock:
            self._sealed = True
            if self.changed is not None:
                self.changed.set()


@asynccontextmanager
async def display_progress(
    deliver: Callable[[str], None],
    *,
    limit: int = _SHOWN_PROGRESS_CHARS,
    interval: float = 0,
) -> AsyncIterator[Callable[[str], None]]:
    """Own one serial off-loop display reader, draining its final report before a successful exit."""
    loop = asyncio.get_running_loop()
    slot = LatestProgress(loop)
    changed = slot.changed
    assert changed is not None
    closed = False
    aborted = False

    async def read() -> None:
        due = loop.time()
        while True:
            if not closed:
                await changed.wait()
                # Keep replacing the pending report during the throttle window. Only closure shortens it.
                while not closed and loop.time() < due:
                    changed.clear()
                    with suppress(TimeoutError):
                        async with asyncio.timeout_at(due):
                            await changed.wait()
            text = slot.take()
            if text is not None:
                shown = await asyncio.to_thread(shown_progress, text, limit=limit)
                if not aborted:
                    deliver(shown)
                due = loop.time() + interval
            elif closed:
                return

    reader = asyncio.create_task(read(), name="tool-progress-display")
    try:
        yield slot.report
        closed = True
        slot.seal()
        # Route cancellation through the same cleanup even while draining, before cancelling the reader.
        await asyncio.shield(reader)
    except BaseException:
        aborted = True
        slot.seal()
        reader.cancel()
        await asyncio.gather(reader, return_exceptions=True)
        raise
    finally:
        slot.take()


def report_tool_progress(text: str) -> None:
    """Report the call's latest progress, replacing the previous report; nothing happens when nobody listens."""
    reporter = _REPORTER.get()
    if reporter is not None:
        reporter(text)


@contextmanager
def tool_progress_through(change: Callable[[str], str]) -> Iterator[None]:
    """Pass the progress of tool calls run in this context through ``change`` before its listener receives it."""
    listener = _REPORTER.get()
    if listener is None:
        yield
        return
    token = _REPORTER.set(lambda text: listener(change(text)))
    try:
        yield
    finally:
        _REPORTER.reset(token)


@contextmanager
def tool_progress_reporter(
    reporter: Callable[[str], None],
    *,
    forward: bool = False,
) -> Iterator[None]:
    """Receive the progress of tool calls run in this context; the reporter may be called from any thread.

    Keep reports whole within the redaction budget so listeners can mask credentials before taking a visible tail.
    Replace reports over that budget with ``REDACTION_FAILED`` rather than cutting away credential context.
    With ``forward``, the shadowed reporter receives the original report so its own filters can see it intact.
    """
    shadowed = _REPORTER.get() if forward else None

    def report(text: str) -> None:
        reporter(_bounded_report(text))
        if shadowed is not None:
            shadowed(text)

    token = _REPORTER.set(report)
    try:
        yield
    finally:
        _REPORTER.reset(token)


def report_tool_metadata(**metadata: object) -> None:
    """Report structured facts about the call's result; nothing happens outside ``structured_tool_result``."""
    collected = _RESULT_METADATA.get()
    if collected is not None:
        collected.update(metadata)


def structured_result_requested() -> bool:
    """Whether the call's caller stores its result itself, so the result must reach it whole."""
    return _RESULT_METADATA.get() is not None


@contextmanager
def structured_tool_result(*, enabled: bool = True) -> Iterator[dict[str, object]]:
    """Run tool calls whose caller stores each result: it arrives whole, and what the tool reports is collected.

    No result is saved to a workspace file by size, and a call a worker runs reports its facts across the wire.
    Pass ``enabled=False`` to mask an inherited structured result request for a nested call.
    """
    collected: dict[str, object] = {}
    token = _RESULT_METADATA.set(collected if enabled else None)
    try:
        yield collected
    finally:
        _RESULT_METADATA.reset(token)
