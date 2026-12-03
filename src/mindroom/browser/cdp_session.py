"""Reusable per-tab Playwright ``CDPSession`` lifecycle and detach recovery helpers."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from playwright.async_api import CDPSession, Page

CDP_DETACH_TIMEOUT_SECONDS = 2.0
CDP_FAST_DETACH_TIMEOUT_SECONDS = 0.2
_RELEASE_OBJECT_TIMEOUT_SECONDS = 1.0

_SESSION_DETACH_MARKERS = (
    "session closed",
    "session detached",
    "session with given id not found",
    "target closed",
    "target crashed",
    "page crashed",
    "has been closed",
    "browser has disconnected",
    "connection closed",
    "debugger is not attached",
    "detached from target",
    "websocket is not connected",
    "websocket is closed",
)

_BACKGROUND_DETACH_TASKS: set[asyncio.Task[None]] = set()


def is_session_detach_error(exc: BaseException) -> bool:
    """Return whether ``exc`` indicates a dead CDP session/target rather than a DOM, JS, or navigation error."""
    if isinstance(exc, asyncio.CancelledError | TimeoutError):
        return False
    lower = str(exc).lower()
    return any(marker in lower for marker in _SESSION_DETACH_MARKERS)


def _start_detach_task(
    cdp: CDPSession,
    *,
    timeout_s: float | None = None,
) -> asyncio.Task[None] | None:
    """Schedule one bounded background ``cdp.detach()`` task when an event loop is running."""
    resolved = CDP_DETACH_TIMEOUT_SECONDS if timeout_s is None else timeout_s

    async def _do_detach() -> None:
        with suppress(Exception):
            await asyncio.wait_for(cdp.detach(), timeout=resolved)

    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return None
    task = loop.create_task(_do_detach())
    _BACKGROUND_DETACH_TASKS.add(task)
    task.add_done_callback(_BACKGROUND_DETACH_TASKS.discard)
    return task


async def detach_cdp_session(
    cdp: CDPSession,
    *,
    fast: bool = False,
    timeout_s: float | None = None,
) -> None:
    """Detach ``cdp`` with a bounded wait; on timeout let cleanup finish asynchronously."""
    resolved_timeout = CDP_DETACH_TIMEOUT_SECONDS if timeout_s is None else timeout_s
    task = _start_detach_task(cdp, timeout_s=resolved_timeout)
    if task is None:
        return
    wait_s = min(CDP_FAST_DETACH_TIMEOUT_SECONDS, resolved_timeout) if fast else resolved_timeout
    with suppress(TimeoutError, Exception):
        await asyncio.wait_for(asyncio.shield(task), timeout=wait_s)


async def release_remote_object(
    cdp: CDPSession,
    object_id: str | None,
    *,
    timeout_s: float = _RELEASE_OBJECT_TIMEOUT_SECONDS,
) -> None:
    """Release a V8 remote object handle best-effort so warm CDP sessions never leak handles."""
    if not object_id:
        return
    with suppress(Exception):
        await asyncio.wait_for(cdp.send("Runtime.releaseObject", {"objectId": object_id}), timeout=timeout_s)


class WarmCDPSession:
    """Lazy, reusable per-tab Playwright ``CDPSession`` with automatic detach recovery."""

    def __init__(self, page: Page) -> None:
        self._page = page
        self._session: CDPSession | None = None
        self._closed = False
        self._lock = asyncio.Lock()

    def _clear_session(self, expected: CDPSession | None = None) -> CDPSession | None:
        if expected is not None and self._session is not expected:
            return None
        session = self._session
        self._session = None
        return session

    async def acquire(self, *, timeout_s: float) -> tuple[CDPSession, bool]:
        """Return ``(session, reused)``, lazily opening one per-page ``CDPSession``."""
        if self._closed:
            msg = "Warm CDP session is closed"
            raise RuntimeError(msg)
        is_closed = getattr(self._page, "is_closed", None)
        if callable(is_closed) and is_closed():
            self._clear_session()
            msg = "Target page, context or browser has been closed"
            raise RuntimeError(msg)
        async with self._lock:
            if self._closed:
                msg = "Warm CDP session is closed"
                raise RuntimeError(msg)
            if self._session is not None:
                return self._session, True
            new_cdp_session = getattr(getattr(self._page, "context", None), "new_cdp_session", None)
            if new_cdp_session is None or not callable(new_cdp_session):
                msg = "CDP session creation is unavailable on this page"
                raise RuntimeError(msg)
            session: CDPSession = await asyncio.wait_for(new_cdp_session(self._page), timeout=timeout_s)
            if self._closed:
                await detach_cdp_session(session, fast=True)
                msg = "Warm CDP session is closed"
                raise RuntimeError(msg)
            on = getattr(session, "on", None)
            if callable(on):
                with suppress(Exception):
                    on("close", lambda _=None, expected=session: self._clear_session(expected))
            self._session = session
            return session, False

    async def run[T](
        self,
        operation: Callable[[CDPSession], Awaitable[T]],
        *,
        timeout_s: float | Callable[[], float],
        retry_on_detach: bool = True,
        can_retry: Callable[[], bool] | None = None,
    ) -> T:
        """Run ``operation`` on this warm session, invalidating on timeout/detach and optionally retrying once."""
        for attempt in range(2):
            effective_timeout = float(timeout_s) if isinstance(timeout_s, int | float) else timeout_s()
            session, reused = await self.acquire(timeout_s=effective_timeout)
            try:
                return await operation(session)
            except TimeoutError:
                if self._clear_session(expected=session) is not None:
                    await detach_cdp_session(session, fast=True)
                raise
            except Exception as exc:
                if is_session_detach_error(exc):
                    if self._clear_session(expected=session) is not None:
                        await detach_cdp_session(session, fast=True)
                    if retry_on_detach and reused and attempt == 0 and (can_retry is None or can_retry()):
                        continue
                raise
        msg = "Failed to acquire warm CDP session"
        raise RuntimeError(msg)

    async def invalidate(self, *, fast: bool = False) -> None:
        """Drop and detach any cached session so the next ``acquire()`` opens a fresh one."""
        if (session := self._clear_session()) is not None:
            await detach_cdp_session(session, fast=fast)

    async def close(self, *, fast: bool = False) -> None:
        """Permanently close this holder and detach any cached session."""
        self._closed = True
        await self.invalidate(fast=fast)

    def schedule_close(self, *, fast: bool = False) -> None:
        """Synchronously close this holder and schedule bounded background detach when an event loop is running."""
        self._closed = True
        if (session := self._clear_session()) is not None:
            _start_detach_task(session, timeout_s=CDP_FAST_DETACH_TIMEOUT_SECONDS if fast else None)


__all__ = [
    "CDP_DETACH_TIMEOUT_SECONDS",
    "CDP_FAST_DETACH_TIMEOUT_SECONDS",
    "WarmCDPSession",
    "detach_cdp_session",
    "is_session_detach_error",
    "release_remote_object",
]
