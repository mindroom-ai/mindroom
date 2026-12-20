"""Public values and callback-local authority for an admitted authored turn."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from inspect import iscoroutine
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
    mention_user_ids: tuple[str, ...] | None = None
    span_id: str | None = None
    _check: Callable[[], Awaitable[bool]] = field(repr=False, compare=False)
    _authority: Callable[[], bool] = field(repr=False, compare=False)
    _route: Callable[[], IsolatedModelRoute | None] = field(repr=False, compare=False)
    _complete: Callable[
        [IsolatedModelRoute, str, Sequence[str], Callable[[], Awaitable[Callable[[], bool] | None]]],
        Awaitable[str],
    ] = field(repr=False, compare=False)

    async def source_is_current(self) -> bool:
        """Check the exact source and requester again while this callback is active."""
        return self._active() and await self._check()

    def capture_authority(self) -> Callable[[], bool] | None:
        """Capture a callback-local veto for observed changes, safe to check in an inherited worker context."""
        scope = self._scope()
        if scope is None or not self._authority():
            return None

        def current() -> bool:
            turn, task = scope.turn, scope.task
            return (
                _CURRENT_AUTHORED.get() is scope
                and turn is not None
                and not (task is not None and task.cancelling())
                and turn._authority()
                and scope.turn is turn
            )

        return current

    def model_route(self) -> IsolatedModelRoute | None:
        """Return the live supported route for this turn's budgeted model, if still available."""
        return self._route() if self._active() else None

    async def complete(
        self,
        prompt: str,
        *,
        route: IsolatedModelRoute,
        authorize: Callable[[], Awaitable[Callable[[], bool] | None]],
        instructions: Sequence[str] = (),
    ) -> str:
        """Send once with live proof and return text only after the provider confirms a normal end."""
        if not self._active():
            msg = "The isolated completion capability is not active."
            raise IsolatedCompletionError(msg)
        task = asyncio.current_task()
        if task is not None and task.cancelling():
            raise asyncio.CancelledError

        async def prove() -> Callable[[], bool] | None:
            try:
                predicate = await authorize()
            except (Exception, SystemExit):
                return None
            if not callable(predicate):
                return None

            def confirm() -> bool:
                if not self._active():
                    return False
                try:
                    allowed: object = predicate()
                    if iscoroutine(allowed):
                        allowed.close()  # Refuse an accidental async predicate without an unawaited-coroutine warning.
                except (Exception, SystemExit):
                    return False
                return allowed is True

            return confirm

        return await self._complete(route, prompt, instructions, prove)

    def _active(self) -> bool:
        return self._scope() is not None

    def _scope(self) -> _AuthoredCallback | None:
        scope = _CURRENT_AUTHORED.get()
        if scope is None or scope.turn is not self:
            return None
        try:
            return scope if scope.task is asyncio.current_task() else None
        except RuntimeError:  # A worker can check an issued veto but cannot capture a fresh one.
            return None


@dataclass(slots=True)
class _AuthoredCallback:
    turn: AuthoredTurn | None
    task: asyncio.Task[object] | None


_CURRENT_AUTHORED: ContextVar[_AuthoredCallback | None] = ContextVar("current_authored_turn", default=None)


@contextmanager
def authored_callback(turn: AuthoredTurn | None) -> Iterator[None]:
    """Bind the capability to the callback task, not child tasks or later work."""
    scope = None if turn is None else _AuthoredCallback(turn, asyncio.current_task())
    token = _CURRENT_AUTHORED.set(scope)
    try:
        yield
    finally:
        if scope is not None:
            scope.turn = None
            scope.task = None
        _CURRENT_AUTHORED.reset(token)
