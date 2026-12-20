"""Request-local state for durable turn recovery."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator

__all__ = ["live_turn_source", "turn_dispatch_recovery_active", "turn_dispatch_recovery_scope"]

_TURN_DISPATCH_RECOVERY_ACTIVE: ContextVar[bool] = ContextVar(
    "turn_dispatch_recovery_active",
    default=False,
)
_LIVE_TURN_SOURCE: ContextVar[tuple[str, str] | None] = ContextVar("live_turn_source", default=None)


def live_turn_source() -> tuple[str, str] | None:
    """Return the current callback's positively proven live (room, event)."""
    return _LIVE_TURN_SOURCE.get()


def turn_dispatch_recovery_active() -> bool:
    """Return whether the current callback is replaying durable turn work."""
    return _TURN_DISPATCH_RECOVERY_ACTIVE.get()


@contextmanager
def turn_dispatch_recovery_scope(*, active: bool, live_source: tuple[str, str] | None = None) -> Iterator[None]:
    """Bind durable turn recovery state to the current async context."""
    token = _TURN_DISPATCH_RECOVERY_ACTIVE.set(active)
    live_token = _LIVE_TURN_SOURCE.set(live_source)
    try:
        yield
    finally:
        _LIVE_TURN_SOURCE.reset(live_token)
        _TURN_DISPATCH_RECOVERY_ACTIVE.reset(token)
