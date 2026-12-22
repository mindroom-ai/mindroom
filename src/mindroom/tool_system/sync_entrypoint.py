"""Offload synchronous tool bodies and track their completion for the call's resource owner."""

from __future__ import annotations

import asyncio
import threading
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from concurrent.futures import Executor

__all__ = [
    "SyncToolCompletionTracker",
    "current_sync_tool_completion",
    "run_sync_tool_entrypoint",
    "track_sync_tool_completion",
]

_ToolResult = Any


@dataclass(slots=True)
class _StartClaim:
    """Decide, once, whether a leaf's real work began before its call was cancelled."""

    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    _started: bool = field(default=False, init=False)
    _cancelled_before_start: bool = field(default=False, init=False)

    def claim_start(self) -> bool:
        """Atomically claim actual entrypoint start against request cancellation."""
        with self._lock:
            if self._cancelled_before_start:
                return False
            self._started = True
            return True

    def cancel_before_start(self) -> bool:
        """Return whether cancellation won before the entrypoint began."""
        with self._lock:
            if self._started:
                return False
            self._cancelled_before_start = True
            return True


@dataclass(slots=True)
class SyncToolCompletionTracker:
    """Expose the context-bound synchronous leaf tasks of one tool call to its resource owner.

    The call's own synchronous entrypoint is a leaf, and so is each synchronous body or worker request that its code
    starts through other tools' callables, such as a plugin calling ``toolkit_functions``; they all share the call's
    executor and its owner.
    The owner's ``executor`` takes precedence over the call's executor; without either, the loop's default runs it.
    An owner that supplies an executor also runs and retains the blocking call an async
    entrypoint offloads, such as a worker proxy request, so its capacity covers that thread.
    The owner makes it on its own event loop, the only one its leaves may start from.
    """

    executor: Executor | None = None
    _loop: asyncio.AbstractEventLoop = field(default_factory=asyncio.get_running_loop, init=False, repr=False)
    _leaves: list[tuple[_StartClaim, asyncio.Task[_ToolResult]]] = field(
        default_factory=list,
        init=False,
        repr=False,
    )
    _settled: bool = field(default=False, init=False, repr=False)

    def _track(self, claim: _StartClaim, task: asyncio.Task[_ToolResult]) -> None:
        """Hold one leaf for the owner, or keep it from ever starting once the owner has settled the call."""
        if not self._settled:
            self._leaves.append((claim, task))
        elif claim.cancel_before_start():
            task.cancel()

    def settle(self) -> list[asyncio.Task[_ToolResult]]:
        """End the call for its owner: no leaf starts from now on, and return the ones whose entrypoint began.

        Every owner calls this on every way its call ends, then waits for or retains what it returns.
        """
        self._settled = True
        started: list[asyncio.Task[_ToolResult]] = []
        for claim, task in self._leaves:
            if claim.cancel_before_start():
                task.cancel()
            else:
                started.append(task)
        return started


_SYNC_TOOL_COMPLETION_TRACKER: ContextVar[SyncToolCompletionTracker | None] = ContextVar(
    "mindroom_sync_tool_completion_tracker",
    default=None,
)


@contextmanager
def track_sync_tool_completion(tracker: SyncToolCompletionTracker | None) -> Iterator[None]:
    """Bind synchronous leaf completion ownership to one tool call."""
    token = _SYNC_TOOL_COMPLETION_TRACKER.set(tracker)
    try:
        yield
    finally:
        _SYNC_TOOL_COMPLETION_TRACKER.reset(token)


def current_sync_tool_completion() -> SyncToolCompletionTracker | None:
    """Return the current call's completion owner, if any."""
    return _SYNC_TOOL_COMPLETION_TRACKER.get()


async def run_sync_tool_entrypoint(
    call: Callable[[], _ToolResult],
    *,
    cancellation_boundary: Callable[[], asyncio.Future[None] | None] | None = None,
    executor: Executor | None = None,
) -> _ToolResult:
    """Run one synchronous tool call off the event loop, retained by any completion owner.

    An owner's dedicated executor takes precedence over the supplied executor.
    An explicit ``cancellation_boundary`` must prevent new owned work and return any owned work still settling.
    Only after that future (if any) completes may the owner stop tracking the call on cancellation.
    """
    tracker = current_sync_tool_completion()
    if tracker is not None and tracker._loop is not asyncio.get_running_loop():
        # Code that runs its own event loop, as with asyncio.run, would start work its owner cannot hold.
        msg = (
            "A tool call cannot run a nested tool call on an event loop of its own; "
            "await it from the tool's async body."
        )
        raise RuntimeError(msg)
    claim = _StartClaim()

    def invoke() -> _ToolResult:
        if not claim.claim_start():
            raise asyncio.CancelledError
        return call()

    async def offload() -> _ToolResult:
        pool = tracker.executor if tracker is not None and tracker.executor is not None else executor
        return await asyncio.get_running_loop().run_in_executor(pool, copy_context().run, invoke)

    task = asyncio.create_task(offload(), name="sync-tool-entrypoint")
    if tracker is None:
        return await task
    tracker._track(claim, task)
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        if claim.cancel_before_start():
            task.cancel()
        elif cancellation_boundary is not None:
            # The call fences further owned work, and gives any work already dispatched a chance to settle.
            if boundary := cancellation_boundary():
                boundary.add_done_callback(lambda _: task.cancel())
            else:
                task.cancel()
        raise
