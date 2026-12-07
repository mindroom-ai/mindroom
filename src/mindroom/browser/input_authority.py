"""Optional desktop authority at the driver handoff; server browser operations have no guard."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

__all__ = [
    "BROWSER_INPUT_GUARD",
    "CDP_ACTION_TIMEOUT_SECONDS",
    "INPUT_RELEASE_TIMEOUT_SECONDS",
    "BrowserInputDeniedError",
    "BrowserInputGuard",
    "check_browser_input",
    "dispatch_atomic_browser_gesture",
    "dispatch_browser_input",
    "mark_browser_dispatch",
]

CDP_ACTION_TIMEOUT_SECONDS = 30.0
INPUT_RELEASE_TIMEOUT_SECONDS = 2.0


class BrowserInputDeniedError(RuntimeError):
    """The action's authority no longer permits fresh browser input."""


@dataclass(slots=True)
class BrowserInputGuard:
    """Per-command authority inherited by child tasks, including parked input."""

    check: Callable[[], None]
    stopping: Callable[[], bool]
    park: Callable[[asyncio.Task[object]], None]
    dispatches: int = 0
    target_is_current: Callable[[], bool] | None = None
    check_deadline: Callable[[], None] | None = None
    document_is_current: Callable[[], bool] | None = None

    def _check_fresh(self) -> None:
        """Check authority and the original command deadline for fresh work."""
        self.check()
        if self.check_deadline is not None:
            self.check_deadline()

    def mark_dispatch(self, *, dialog_only: bool = False) -> None:
        """Check the owner's permission in the task about to send input."""
        self._check_fresh()
        self._record_dispatch(dialog_only=dialog_only)

    def _record_dispatch(self, *, dialog_only: bool) -> None:
        if self.target_is_current is not None and not self.target_is_current():
            msg = "Browser extension target detached before dispatch. Refresh the tab list before continuing."
            raise BrowserInputDeniedError(msg)
        if not dialog_only and self.document_is_current is not None and not self.document_is_current():
            msg = "Browser document changed before dispatch. Refresh the tab snapshot before continuing."
            raise BrowserInputDeniedError(msg)
        self.dispatches += 1

    def may_answer_dialog(self) -> bool:
        """A one-shot answer outlives its arming command, but not its original grant or target."""
        try:
            self.check()
            self._record_dispatch(dialog_only=True)
        except (BrowserInputDeniedError, asyncio.CancelledError):
            return False
        return True


BROWSER_INPUT_GUARD: ContextVar[BrowserInputGuard | None] = ContextVar("desktop_browser_input_guard", default=None)


def check_browser_input() -> None:
    """Check before starting additional preparation without recording that input was sent."""
    if (guard := BROWSER_INPUT_GUARD.get()) is not None:
        guard._check_fresh()


def mark_browser_dispatch(*, dialog_only: bool = False) -> None:
    """Check and record an about-to-send mutation, without an intervening await."""
    if (guard := BROWSER_INPUT_GUARD.get()) is not None:
        guard.mark_dispatch(dialog_only=dialog_only)


async def dispatch_browser_input[**P, T](call: Callable[P, Awaitable[T]], /, *args: P.args, **kwargs: P.kwargs) -> T:
    """Hand fresh input to the driver only while the command's owner permits it."""
    mark_browser_dispatch()
    return await call(*args, **kwargs)


async def dispatch_atomic_browser_gesture[T](
    action: Callable[[], Awaitable[T]],
    *,
    timeout: float = CDP_ACTION_TIMEOUT_SECONDS,  # noqa: ASYNC109 - bound the shielded child, not the caller
) -> T:
    """Authorize one gesture at handoff, then let its bounded press/release sequence finish."""
    if BROWSER_INPUT_GUARD.get() is None:
        return await action()
    started = False

    async def run() -> T:
        nonlocal started
        mark_browser_dispatch()
        started = True
        token = BROWSER_INPUT_GUARD.set(None)
        try:
            return await asyncio.wait_for(action(), timeout=timeout)
        finally:
            BROWSER_INPUT_GUARD.reset(token)

    task = asyncio.create_task(run(), name="atomic_browser_gesture")
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        if task.cancelled() and (owner := asyncio.current_task()) is not None and not owner.cancelling():
            return task.result()  # shield drops a child's cancellation reason (including Esc).
        task.add_done_callback(_consume_gesture_result)
        if not started:
            task.cancel()  # Nothing was sent; do not start input after caller cancellation.
        # Keep the tab lane and any scoped CDP session alive through the release on first cancellation.
        with suppress(asyncio.CancelledError, Exception):
            await asyncio.shield(task)
        raise


def _consume_gesture_result(task: asyncio.Task[object]) -> None:
    if not task.cancelled():
        task.exception()
