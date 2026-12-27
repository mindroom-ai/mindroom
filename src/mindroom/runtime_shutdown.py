"""Typed runtime shutdown intent shared by sync, bot, and response drains, and the closers orderly shutdown awaits."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from mindroom.logging_config import get_logger

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable

    from mindroom.cancellation import TaskCancelSource

__all__ = [
    "CONFIG_RELOAD_SHUTDOWN",
    "ENTITY_REMOVED_SHUTDOWN",
    "GENERIC_SHUTDOWN",
    "ORDERLY_SHUTDOWN",
    "RESPONSE_FINALIZATION_TIMEOUT_SECONDS",
    "SYNC_RESTART_SHUTDOWN",
    "SYNC_SHUTDOWN_PREPARATION_TIMEOUT_SECONDS",
    "ResponseShutdownTimeoutError",
    "RestartReasonCategory",
    "RuntimeShutdownIntent",
    "ShutdownBudget",
    "StopReason",
    "begin_process_shutdown",
    "close_at_process_shutdown",
    "gather_shutdown_phase",
    "restart_reason_category_for",
    "run_fenced_shutdown_closers",
    "run_process_shutdown_closers",
]

logger = get_logger(__name__)

StopReason = Literal["restart", "entity_removed", "shutdown"]

SYNC_SHUTDOWN_PREPARATION_TIMEOUT_SECONDS = 5.0
RESPONSE_FINALIZATION_TIMEOUT_SECONDS = 15.0


async def gather_shutdown_phase(
    *awaitables: Awaitable[object],
) -> tuple[list[object], asyncio.CancelledError | None]:
    """Gather and finish one ownership-release phase if its caller is cancelled."""
    phase = asyncio.gather(*awaitables, return_exceptions=True)
    try:
        return list(await asyncio.shield(phase)), None
    except asyncio.CancelledError as cancellation:
        return list(await phase), cancellation


_FENCED_SHUTDOWN_CLOSERS: list[tuple[Callable[[], None], Callable[[], Awaitable[object]]]] = []
_PROCESS_SHUTDOWN_CLOSERS: list[Callable[[], Awaitable[object]]] = []


def close_at_process_shutdown(
    closer: Callable[[], Awaitable[object]],
    *,
    begin: Callable[[], None] | None = None,
) -> None:
    """Drain fenced resources before stopping the runtime; other closers run after its agents stop."""
    if begin is None:
        _PROCESS_SHUTDOWN_CLOSERS.append(closer)
    else:
        _FENCED_SHUTDOWN_CLOSERS.append((begin, closer))


def begin_process_shutdown() -> None:
    """Synchronously close admission for resources drained later."""
    for fence, _ in _FENCED_SHUTDOWN_CLOSERS:
        fence()


async def run_fenced_shutdown_closers() -> None:
    """Drain resources whose admission closed at shutdown entry."""
    await _run_closers(closer for _, closer in _FENCED_SHUTDOWN_CLOSERS)


async def run_process_shutdown_closers() -> None:
    """Close the remaining resources after the runtime stops."""
    await _run_closers(_PROCESS_SHUTDOWN_CLOSERS)


async def _run_closers(closers: Iterable[Callable[[], Awaitable[object]]]) -> None:
    for closer in closers:
        try:
            await closer()
        except Exception:
            logger.exception("Process shutdown closer failed")


class ResponseShutdownTimeoutError(RuntimeError):
    """Raised when a response still owns runtime resources after bounded cleanup."""


# One taxonomy for the `restart_reason_category` field that the sync supervisor and
# the bot response runtime both log, so the two emitters cannot drift into
# describing the same lifecycle event differently.
RestartReasonCategory = Literal[
    "first_sync_timeout",
    "sync_activity_timeout",
    "cache_write_grace_exhausted",
    "watchdog_stall",
    "sync_failure",
    "session_poisoned",
    "unexpected_sync_return",
    "config_reload",
    "agent_shutdown",
    "process_shutdown",
]

_STOP_REASON_CATEGORIES: dict[StopReason | None, RestartReasonCategory] = {
    "restart": "config_reload",
    "entity_removed": "agent_shutdown",
    "shutdown": "process_shutdown",
    None: "agent_shutdown",
}


@dataclass(frozen=True)
class RuntimeShutdownIntent:
    """One lifecycle shutdown decision made at the runtime boundary."""

    stop_reason: StopReason | None
    cancel_source: TaskCancelSource | None = None
    # A config reload, rather than another refresh, replaces the entity.
    config_reload: bool = False

    @property
    def hands_off_unfinished_work(self) -> bool:
        """Return whether a successor runtime resumes the work this shutdown cancels.

        The next process replays a process shutdown's unfinished turns, and the
        replacement runtime replays a replaced entity's, so cancelled work must
        stay pending rather than settle as interrupted.
        """
        return self.stop_reason in {"shutdown", "restart"}


@dataclass(frozen=True)
class ShutdownBudget:
    """One monotonic deadline shared by sequential shutdown stages."""

    deadline_monotonic: float

    @classmethod
    def start(cls, timeout_seconds: float) -> ShutdownBudget:
        """Start a budget that expires after ``timeout_seconds``."""
        return cls(deadline_monotonic=time.monotonic() + max(0.0, timeout_seconds))

    def remaining_seconds(self) -> float:
        """Return the non-negative time remaining before the deadline."""
        return max(0.0, self.deadline_monotonic - time.monotonic())

    def per_window_seconds(self, *, windows: int) -> float:
        """Divide the remaining budget across a fixed number of wait windows."""
        if windows <= 0:
            message = "shutdown budget windows must be positive"
            raise ValueError(message)
        return self.remaining_seconds() / windows


GENERIC_SHUTDOWN = RuntimeShutdownIntent(stop_reason=None, cancel_source=None)
ORDERLY_SHUTDOWN = RuntimeShutdownIntent(stop_reason="shutdown", cancel_source=None)
ENTITY_REMOVED_SHUTDOWN = RuntimeShutdownIntent(stop_reason="entity_removed", cancel_source=None)
SYNC_RESTART_SHUTDOWN = RuntimeShutdownIntent(stop_reason="restart", cancel_source="sync_restart")
CONFIG_RELOAD_SHUTDOWN = RuntimeShutdownIntent(stop_reason="restart", cancel_source="sync_restart", config_reload=True)


def restart_reason_category_for(shutdown_intent: RuntimeShutdownIntent) -> RestartReasonCategory:
    """Return the log category describing why one response runtime is shutting down."""
    return _STOP_REASON_CATEGORIES[shutdown_intent.stop_reason]
