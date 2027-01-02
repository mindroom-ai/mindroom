"""Bound live CLI processes and retain only sessions that can continue an answer."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from contextvars import Context
from dataclasses import dataclass, field
from functools import partial
from time import monotonic
from typing import TYPE_CHECKING

from mindroom.background_tasks import create_background_task, wait_for_background_tasks, wait_for_future_until_complete
from mindroom.llm.errors import ProviderError, ProviderUnavailable
from mindroom.runtime_shutdown import close_at_process_shutdown

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable
    from pathlib import Path

__all__ = ["SWEEP_INTERVAL_SECONDS", "LiveProcess", "SessionRegistry", "temporary_storage_live_sessions"]

SWEEP_INTERVAL_SECONDS = 60.0

# A resting session is keyed by conversation, answered request, and pending tool call IDs.
type _RestKey = tuple[str, str, tuple[str, ...]]


@dataclass(eq=False, slots=True, kw_only=True)
class LiveProcess:
    """A session with registry-owned resting time and teardown task."""

    rested_at: float = field(default=0.0, init=False)
    _closing: asyncio.Task[None] | None = field(default=None, init=False, repr=False)
    _owner: _OwnedSessions | None = field(default=None, init=False, repr=False)

    @property
    def reusable(self) -> bool:
        """Whether the registry may offer this process to a continuation."""
        return True

    @property
    def closed(self) -> bool:
        """Whether teardown has ended, successfully or not."""
        return self._closing is not None and self._closing.done()

    async def close(self) -> None:
        """Release the provider's process and its resources within a bounded time."""
        raise NotImplementedError


type _OwnedSessions = dict[LiveProcess, Callable[[], asyncio.Future[None]]]
_OWNED_BY_ROOT: dict[Path, _OwnedSessions] = {}


@asynccontextmanager
async def temporary_storage_live_sessions(storage_root: Path) -> AsyncIterator[None]:
    """Drain live sessions opened in this scope before releasing the invocation's storage root."""
    owned: _OwnedSessions = {}
    _OWNED_BY_ROOT[storage_root] = owned
    try:
        yield
    finally:
        try:
            await wait_for_future_until_complete(
                asyncio.gather(*(retire() for retire in tuple(owned.values())), return_exceptions=True),
            )
        finally:
            del _OWNED_BY_ROOT[storage_root]


class SessionRegistry[Session: LiveProcess]:
    """Keep a separate process cap for each CLI, including processes starting or closing."""

    def __init__(self, route: str, label: str, *, parked_ttl_seconds: float = 30 * 60.0) -> None:
        self._route = route
        self._label = label
        self.max_processes = 8  # CLI processes each need hundreds of MB.
        self.idle_ttl_seconds = 5 * 60.0
        self.parked_ttl_seconds = parked_ttl_seconds
        self.live: set[Session] = set()
        self.resting: dict[_RestKey, Session] = {}
        self._exiting: set[Session] = set()
        self._slots = 0
        self._sweep: asyncio.Task[None] | None = None
        self._shutting_down = False
        close_at_process_shutdown(self.close_all)

    async def open(
        self,
        provider: str,
        launch: Callable[[], Awaitable[Session | None]],
        *,
        storage_root: Path,
        replaces: Session | None = None,
    ) -> Session | None:
        """Start in a reserved slot; a preflight returns None after closing its own process."""
        owned = _OWNED_BY_ROOT.get(storage_root)
        exiting = self._reserve(provider, replaces)
        launching = False

        async def begin_launch() -> Session | None:
            nonlocal launching
            launching = True
            return await launch()

        task = create_background_task(
            self._launch(provider, begin_launch, exiting, owned),
            name=f"{self._route}_start",
            owner=self,
            context=Context(),
            log_exceptions=False,
        )

        def stop_waiting() -> None:
            if exiting is not None and not launching:
                task.cancel()

        try:
            if owned is not None:
                return await wait_for_future_until_complete(task, on_cancel=stop_waiting)
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            stop_waiting()
            # Provider startup may allocate a process on a worker thread and cannot be interrupted safely.
            if owned is None:
                task.add_done_callback(self._abandon, context=Context())
            else:
                self._abandon(task)  # Startup has finished; the storage owner will also await retirement.
            raise

    def _abandon(self, task: asyncio.Task[Session | None]) -> None:
        if not task.cancelled() and task.exception() is None and (session := task.result()) is not None:
            self.retire(session)

    async def _launch(
        self,
        provider: str,
        launch: Callable[[], Awaitable[Session | None]],
        exiting: Session | None,
        owned: _OwnedSessions | None,
    ) -> Session | None:
        session = None
        try:
            if exiting is not None:
                await asyncio.shield(self._retire(exiting, transfer=True))
            session = await launch()
            if session is not None:
                if self._shutting_down:
                    msg = f"MindRoom is shutting down its {self._label} processes."
                    raise ProviderUnavailable(msg, provider=provider)
                self.live.add(session)
                if owned is not None:
                    session._owner = owned
                    owned[session] = partial(self.retire, session)
            return session
        finally:
            if session not in self.live:
                try:
                    if session is not None:
                        await session.close()
                finally:
                    if exiting is None or exiting.closed:
                        self._slots -= 1
                    else:  # Cancelled while waiting, so the process that is still closing keeps its slot.
                        self._exiting.add(exiting)

    def _reserve(self, provider: str, replaces: Session | None) -> Session | None:
        if self._shutting_down:
            msg = f"MindRoom is shutting down its {self._label} processes."
            raise ProviderUnavailable(msg, provider=provider)
        if replaces is not None and replaces in self.live:
            exiting = replaces
        elif self._slots < self.max_processes:
            self._slots += 1
            return None
        elif self._exiting:
            exiting = self._exiting.pop()
        elif self.resting:
            # Never evict a session in use. Prefer idle to parked, then the one resting longest.
            key = min(self.resting, key=lambda key: (bool(key[2]), self.resting[key].rested_at))
            exiting = self.resting[key]
        else:
            msg = f"MindRoom reached its limit of {self.max_processes} {self._label} processes. Try again shortly."
            raise ProviderUnavailable(msg, provider=provider)
        self._retire(exiting, transfer=True)
        return exiting

    def claim(self, key: _RestKey, *, require_unexpired: bool = False) -> Session | None:
        """Take a resting process for exclusive use by one request."""
        session = self.resting.pop(key, None)
        if session is not None and (not session.reusable or (require_unexpired and self._expired(key, session))):
            self.retire(session)
            return None
        return session

    def rest(self, key: _RestKey, session: Session, *, restore: bool = False) -> None:
        """Keep a session for the next request; a key with pending calls is parked."""
        if session not in self.live or not session.reusable:
            self.retire(session)
            return
        if restore and (key in self.resting or self._expired(key, session)):
            self.retire(session)
            return
        self._forget_rest(session)
        if (replaced := self.resting.get(key)) is not None:
            self.retire(replaced)
        if not restore:
            session.rested_at = monotonic()
        self.resting[key] = session
        if self._sweep is None or self._sweep.done():
            self._sweep = create_background_task(self._sweep_expired(), name=f"{self._route}_sweep", context=Context())

    def supersede(self, conversation: str, held: set[str], session: Session | None) -> Session | None:
        """Retire this conversation's idle sessions and those waiting on any held call.

        Return the session to replace: ``session`` if given, else the first of those, which stays open.
        """
        keys = [key for key in self.resting if key[0] == conversation and (not key[2] or held.intersection(key[2]))]
        stale = [self.resting.pop(key) for key in keys]
        if session is None and stale:
            session = stale.pop(0)
        for other in stale:
            self.retire(other)
        return session

    def retire(self, session: Session, *, error: BaseException | None = None) -> asyncio.Future[None]:
        """Close a process once; its slot can be reserved by a start waiting for the close."""
        retirement = asyncio.shield(self._retire(session, transfer=False))
        if isinstance(error, ProviderError):
            error.session_retirement = retirement
        return retirement

    def _forget_rest(self, session: Session) -> None:
        for key in [key for key, resting in self.resting.items() if resting is session]:
            del self.resting[key]

    def _retire(self, session: Session, *, transfer: bool) -> asyncio.Task[None]:
        if session._closing is None:
            self._forget_rest(session)
            self.live.remove(session)
            if not transfer:
                self._exiting.add(session)

            async def close() -> None:
                try:
                    await session.close()
                finally:
                    if session._owner is not None:
                        del session._owner[session]
                        session._owner = None
                    # If a start took this slot, only that start can release it.
                    if session in self._exiting:
                        self._exiting.remove(session)
                        self._slots -= 1

            session._closing = create_background_task(
                close(),
                name=f"{self._route}_close",
                owner=self,
                context=Context(),
            )
        return session._closing

    def _expired(self, key: _RestKey, session: Session) -> bool:
        ttl = self.parked_ttl_seconds if key[2] else self.idle_ttl_seconds
        return monotonic() - session.rested_at >= ttl

    async def close_expired(self) -> None:
        """Close resting processes that reached their time to live."""
        closing = [self.retire(session) for key, session in list(self.resting.items()) if self._expired(key, session)]
        await asyncio.gather(*closing)

    async def close_all(self) -> None:
        """Close live processes and finish cleaning up pending starts at process shutdown."""
        self._shutting_down = True
        try:
            if self._sweep is not None:
                self._sweep.cancel()
                await asyncio.gather(self._sweep, return_exceptions=True)
                self._sweep = None
            for session in list(self.live):
                self.retire(session)
            await wait_for_background_tasks(owner=self)
        finally:
            self._shutting_down = False

    async def _sweep_expired(self) -> None:
        while self.resting:
            await asyncio.sleep(SWEEP_INTERVAL_SECONDS)
            await self.close_expired()
