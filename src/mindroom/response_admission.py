"""Shared global gate deciding when responses may enter a runtime replacement.

Config reloads and MCP catalog replacements must not hand new responses to
entities they are about to stop and recreate. ``ConfigReloadLifecycle``
serializes those flows behind one admission owner, waits up to 600 seconds for
active responses to drain, and then force-applies if the runtime never becomes
idle. A config reload that restarts nothing and changes no reply-authorization
input skips that wait and closes admission only for its apply. MCP
notifications schedule their replacement asynchronously so the triggering
admitted tool call can release its own slot first.

Matrix reply surfaces reserve admission before their final authorization check
and keep it through direct side effects or the response-runner handoff. This
prevents a policy reload from committing between a reply authorization decision
and the response it permits.

The gate closes admission for exactly the apply window, but the applier never
holds it while running the plan. Applying stops bots, and stopping a bot drains
its detached responses, which would otherwise wait on the very gate the
applier holds.

Scope: the gate covers Matrix-driven response lifecycles plus requester-driven
voice operations and external-trigger delivery. Direct agent-run entry points
that bypass Matrix response policy, such as the OpenAI-compatible API in
``mindroom.api.openai_compat``, remain outside it.

Every state transition is deliberately synchronous. No critical section here
contains an ``await``, so the single-threaded event loop cannot interleave one
transition against another and a lock would add nothing. ``wait_until_open``
only observes the event published by those transitions. Keeping ``release``
synchronous matters on cancellation, where an ``await`` could itself be
interrupted and permanently leak a slot, wedging replacement admission.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Iterator

    from mindroom.response_activity import ActiveResponseIdentity

__all__ = ["ResponseAdmissionGate", "ResponseAdmissionRefusedError", "admitted_response_decision"]


class ResponseAdmissionRefusedError(Exception):
    """Raised when a response waiting through replacement loses its runtime.

    Deliberately not an ``asyncio.CancelledError``. The response never entered
    its lifecycle, so replacement-runtime replay must see a failed callback
    instead of expected shutdown noise.
    """

    def __init__(self) -> None:
        super().__init__("Runtime replacement is restarting this entity")


@dataclass
class ResponseAdmissionGate:
    """Track in-flight responses and close admission while a replacement runs."""

    response_identities: set[ActiveResponseIdentity] = field(default_factory=set, init=False, repr=False)
    _in_flight_response_count: int = field(default=0, init=False)
    _preemptible: set[Callable[[], None]] = field(default_factory=set, init=False, repr=False)
    _closed: bool = field(default=False, init=False)
    # Startup keeps admission closed until it publishes, across any replacement that applies meanwhile.
    startup_hold: bool = field(default=False, init=False)
    _open_event: asyncio.Event = field(default_factory=asyncio.Event, init=False, repr=False)
    _replacement_drained: asyncio.Event = field(default_factory=asyncio.Event, init=False, repr=False)

    def __post_init__(self) -> None:
        """Publish the initially open state to response waiters."""
        self._open_event.set()
        self._replacement_drained.set()

    @contextmanager
    def defer_idle_work(self) -> Iterator[None]:
        """Pause new idle work through a serialized replacement, even while foreground admission stays open."""
        self._replacement_drained.clear()
        try:
            yield
        finally:
            self._replacement_drained.set()

    @property
    def can_start_idle_work(self) -> bool:
        """Whether admission is open and no replacement is draining."""
        return not self._closed and self._replacement_drained.is_set()

    async def wait_for_idle_work(self) -> None:
        """Wait for the replacement or startup hold to finish before the idle worker takes another candidate."""
        while not self.can_start_idle_work:
            await self._replacement_drained.wait()
            await self._open_event.wait()

    @property
    def in_flight_response_count(self) -> int:
        """Return the number of admitted response-planning or lifecycle slots."""
        return self._in_flight_response_count

    @property
    def closed(self) -> bool:
        """Return whether admission is currently closed for a replacement."""
        return self._closed

    def admit(self, *, preempt: Callable[[], None] | None = None) -> bool:
        """Reserve one response slot, or return False during replacement."""
        if self._closed:
            return False
        self._in_flight_response_count += 1
        if preempt is not None:
            self._preemptible.add(preempt)
        return True

    def release(self, *, preempt: Callable[[], None] | None = None) -> None:
        """Release one previously admitted response slot."""
        assert self._in_flight_response_count > 0, "release() without a matching admit()"
        self._in_flight_response_count -= 1
        if preempt is not None:
            self._preemptible.remove(preempt)

    def close_if_idle(self) -> bool:
        """Ask preemptible work to yield, then close admission once all slots are released."""
        for preempt in self._preemptible:
            preempt()
        if (self._closed and not self.startup_hold) or self._in_flight_response_count > 0:
            return False
        self._closed = True
        self._open_event.clear()
        return True

    def close(self) -> None:
        """Close admission regardless of in-flight responses, for a forced apply."""
        for preempt in self._preemptible:
            preempt()
        self._closed = True
        self._open_event.clear()

    def reopen(self) -> None:
        """Reopen admission after a replacement finishes, unless startup still holds it closed."""
        if self.startup_hold:
            return
        self._closed = False
        self._open_event.set()

    async def wait_until_open(self) -> None:
        """Wait until runtime replacement reopens response admission."""
        await self._open_event.wait()


@asynccontextmanager
async def admitted_response_decision(
    gate: ResponseAdmissionGate,
    wait_for_admission_or_shutdown: Callable[[], Awaitable[bool]],
    *,
    wait: bool = True,
    on_deferred: Callable[[], None] | None = None,
    on_refused: Callable[[], None] | None = None,
) -> AsyncIterator[None]:
    """Reserve replacement admission around one final authorization decision and its effects."""
    deferred = False
    while not gate.admit():
        if not wait:
            raise ResponseAdmissionRefusedError
        if not deferred and on_deferred is not None:
            on_deferred()
        deferred = True
        if not await wait_for_admission_or_shutdown():
            if on_refused is not None:
                on_refused()
            raise ResponseAdmissionRefusedError
    try:
        yield
    finally:
        gate.release()
