"""Public values and callback-local authority for an admitted authored turn."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterator, Sequence

    from mindroom.providers.isolated import IsolatedModelRoute

__all__ = ["AuthoredReply", "AuthoredTurn", "IsolatedCompletionError", "authored_callback"]


class IsolatedCompletionError(RuntimeError):
    """A one-shot completion was unavailable, refused, or failed without exposing provider data."""


@dataclass(frozen=True, slots=True)
class AuthoredReply:
    """Public text to settle as the turn's answer instead of running the ordinary model."""

    text: str


@dataclass(frozen=True, slots=True, kw_only=True)
class AuthoredTurn:
    """Original human text and a callback-local completion capability, not a model prompt or tool identity."""

    turn_id: str
    author_id: str
    source_event_id: str
    server_timestamp_ms: int
    revision: tuple[int, str]
    text: str = field(repr=False)
    agent_name: str
    agent_user_id: str
    model_name: str
    room_id: str
    thread_id: str | None
    _check: Callable[[], Awaitable[bool]] = field(repr=False, compare=False)
    _route: Callable[[], IsolatedModelRoute | None] = field(repr=False, compare=False)
    _complete: Callable[[IsolatedModelRoute, str, Sequence[str], Callable[[], Awaitable[bool]]], Awaitable[str]] = (
        field(
            repr=False,
            compare=False,
        )
    )

    async def source_is_current(self) -> bool:
        """Check the exact source and requester again while this callback is active."""
        return self._active() and await self._check()

    def model_route(self) -> IsolatedModelRoute | None:
        """Return the live supported route for this turn's budgeted model, if still available."""
        return self._route() if self._active() else None

    async def complete(
        self,
        prompt: str,
        *,
        route: IsolatedModelRoute,
        authorize: Callable[[], Awaitable[bool]],
        instructions: Sequence[str] = (),
    ) -> str:
        """Recheck the approved route and the plugin's live authorization before sending once."""
        if self._active():
            return await self._complete(route, prompt, instructions, authorize)
        msg = "The isolated completion capability is not active."
        raise IsolatedCompletionError(msg)

    def _active(self) -> bool:
        current = _CURRENT_AUTHORED.get()
        return current is not None and current[0] is self and current[1] is asyncio.current_task()


_CURRENT_AUTHORED: ContextVar[tuple[AuthoredTurn, asyncio.Task[object] | None] | None] = ContextVar(
    "current_authored_turn",
    default=None,
)


@contextmanager
def authored_callback(turn: AuthoredTurn | None) -> Iterator[None]:
    """Bind the capability to the callback task, not child tasks or later work."""
    token = _CURRENT_AUTHORED.set(None if turn is None else (turn, asyncio.current_task()))
    try:
        yield
    finally:
        _CURRENT_AUTHORED.reset(token)
