"""Live progress text that a running tool call reports to whatever owns the call.

A dispatched call and a background job mask the latest report before showing it in live reply frames and job
summaries, respectively; a sandbox runner forwards it to the primary. Reports reach tool code through the call's
context, which tool offloading copies into its threads; a thread a tool starts itself must capture
``report_tool_progress`` from that context.
A call reports structured facts about its result, such as a command's exit status, the same way.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING

from mindroom.constants import REDACTION_MAX_TEXT_INPUT_CHARS
from mindroom.redaction import REDACTION_FAILED, redact_sensitive_text

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

__all__ = [
    "OUTPUT_WRITE_STARTED",
    "OUTPUT_WRITE_TRACKING_HEADER",
    "cap_progress",
    "cap_report",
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

# Enough for the last screenful of output, small enough to show in every job summary.
_MAX_PROGRESS_CHARS = 2000
# A live reply shows this much of a running call's output.
_SHOWN_PROGRESS_CHARS = 1000
# Bound the text listeners retain. A report that needs clipping is redacted before any context is lost.
_REPORT_WINDOW_CHARS = 8000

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


def cap_progress(text: str) -> str:
    """Mask credentials in a report before keeping the latest characters for a job summary."""
    return redact_sensitive_text(text)[-_MAX_PROGRESS_CHARS:]


def shown_progress(text: str, *, limit: int = _SHOWN_PROGRESS_CHARS) -> str:
    """Mask credentials in a report and keep the latest characters the caller can show.

    Oversized reports are already masked before they are clipped for listeners.
    """
    return redact_sensitive_text(text)[-limit:]


def cap_report(text: str) -> str:
    """Leave reports that fit alone; mask credentials before clipping larger ones."""
    if len(text) <= _REPORT_WINDOW_CHARS:
        return text
    return redact_sensitive_text(text)[-_REPORT_WINDOW_CHARS:]


def report_tool_progress(text: str) -> None:
    """Report the call's latest progress, replacing the previous report; nothing happens when nobody listens.

    Progress filters see the whole report before it is bounded. Oversized reports are masked before the first cut;
    ``cap_progress`` and ``shown_progress`` mask reports before taking the visible tail.
    """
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
    relay: bool = False,
) -> Iterator[None]:
    """Receive the progress of tool calls run in this context; the reporter may be called from any thread.

    A worker ``relay`` preserves the full report within the redaction budget for the primary's exact-secret filter.
    With ``forward``, the shadowed reporter receives the original report so its own filters can see it intact.
    """
    shadowed = _REPORTER.get() if forward else None

    def report(text: str) -> None:
        if relay:
            reporter(text if len(text) <= REDACTION_MAX_TEXT_INPUT_CHARS else REDACTION_FAILED)
        else:
            reporter(cap_report(text))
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
