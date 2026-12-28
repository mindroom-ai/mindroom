"""Feed hidden events into the ordinary response stream before presentation."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, cast

from mindroom.llm.events import ToolCallOrigin, ToolCompleted, ToolStarted
from mindroom.tool_system.context_bound_streams import callback_event_stream, closing_async_stream

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Iterator

    from mindroom.tool_system.agent_tool_calls import AgentToolCallStep

__all__ = [
    "cli_call_excluded_from_reply",
    "discard_pending_cli_handoff",
    "emit_cli_suspension",
    "emit_cli_tool_event",
    "managed_shell_events",
    "stream_cli_events",
]

_SINK: ContextVar[Callable[[object], None] | None] = ContextVar("cli_tool_event_sink", default=None)


@dataclass
class _ShellForwarder:
    """One managed invocation's forwarding into its original reply stream."""

    sink: Callable[[object], None] | None
    job_id: str
    parent_bash_call_id: str
    pending: dict[str, ToolStarted] = field(default_factory=dict)
    sealed: bool = False
    handoffs: tuple[ToolCompleted, ...] = ()

    def forward(self, event: ToolStarted | ToolCompleted) -> None:
        if self.sealed or self.sink is None:
            return
        call_id = event.call.tool_call_id
        if isinstance(event, ToolStarted):
            self.pending[call_id] = event
        else:
            self.pending.pop(call_id, None)
        self.sink(event)

    def seal(self) -> None:
        if self.sealed:
            return
        self.sealed = True
        # Native CLI windows have their own IDs; the handoff closes under the shell call the reply shows.
        self.handoffs = tuple(
            ToolCompleted(
                replace(start.call, background_job_id=self.job_id),
                origin=ToolCallOrigin(
                    self.parent_bash_call_id,
                    start.origin.toolkit_name if start.origin is not None else None,
                ),
            )
            for start in self.pending.values()
        )
        self.pending.clear()
        if self.sink is not None:
            for event in self.handoffs:
                self.sink(event)


_SHELL_FORWARDER: ContextVar[_ShellForwarder | None] = ContextVar("cli_shell_forwarder", default=None)


@contextmanager
def managed_shell_events(job_id: str, parent_bash_call_id: str) -> Iterator[_ShellForwarder]:
    """Give the admitted shell (and its CLI window) a revocable path to this reply's event sink."""
    forwarder = _ShellForwarder(_SINK.get(), job_id, parent_bash_call_id)
    token = _SHELL_FORWARDER.set(forwarder)
    try:
        yield forwarder
    finally:
        _SHELL_FORWARDER.reset(token)


def cli_call_excluded_from_reply() -> bool:
    """Whether this shell has already handed off its observation in the inherited reply."""
    forwarder = _SHELL_FORWARDER.get()
    return forwarder is not None and forwarder.sealed and forwarder.sink is _SINK.get()


def discard_pending_cli_handoff(call_id: str) -> None:
    """A settled CLI call cannot hand off, even if it emitted no terminal event."""
    forwarder = _SHELL_FORWARDER.get()
    if forwarder is not None and forwarder.sink is _SINK.get():
        forwarder.pending.pop(call_id, None)


@dataclass(frozen=True)
class _CliSuspension:
    error: BaseException


def emit_cli_suspension(error: BaseException) -> None:
    """Leave the run through the response stream even when its tool runner catches errors."""
    sink = _SINK.get()
    if sink is not None and not cli_call_excluded_from_reply():
        sink(_CliSuspension(error))


def emit_cli_tool_event(event: AgentToolCallStep, parent: str | None) -> None:
    """Publish trusted inner audit events, excluding the canonical outer shell alias."""
    if event.call.tool_call_id == parent:
        return
    if (sink := _SINK.get()) is not None:
        cls = ToolStarted if event.kind == "started" else ToolCompleted
        update = cls(event.call, origin=ToolCallOrigin(parent, event.key.toolkit))
        forwarder = _SHELL_FORWARDER.get()
        if forwarder is not None and forwarder.sink is sink:
            forwarder.forward(update)
        else:
            sink(update)


async def stream_cli_events[EventT](
    source: AsyncIterator[EventT],
) -> AsyncIterator[EventT | ToolStarted | ToolCompleted]:
    """Merge the run's own events with the hidden calls' tool events, which may start before tool preparation.

    The existing attempt and presentation consumers remain the only trace owners.
    """

    async def produce(on_event: Callable[[object], None]) -> None:
        token = _SINK.set(on_event)
        try:
            async with closing_async_stream(source):
                async for event in source:
                    on_event(event)
        finally:
            _SINK.reset(token)

    events = callback_event_stream(produce)
    async with closing_async_stream(events):
        async for event in events:
            if isinstance(event, _CliSuspension):
                raise event.error
            if event is not None:
                # The sink receives only the source's events and the hidden calls' ToolStarted and ToolCompleted.
                yield cast("EventT | ToolStarted | ToolCompleted", event)
