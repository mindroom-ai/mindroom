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

    async def close(self) -> None:
        """Release the provider's process and its resources."""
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
        self._handoffs: dict[Session, str] = {}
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
        conversation: str | None = None,
    ) -> Session | None:
        """Start in a reserved slot; a preflight returns None after closing its own process."""
        owned = _OWNED_BY_ROOT.get(storage_root)
        freed = self._reserve(provider, replaces, conversation)
        task = create_background_task(
            self._launch(provider, launch, freed, owned),
            name=f"{self._route}_start",
            owner=self,
            context=Context(),
            log_exceptions=False,
        )
        try:
            if owned is not None:
                return await wait_for_future_until_complete(task)
            return await asyncio.shield(task)
        except asyncio.CancelledError:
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
        freed: asyncio.Future[None] | None,
        owned: _OwnedSessions | None,
    ) -> Session | None:
        session = None
        try:
            if freed is not None:
                await freed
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
                    self._slots -= 1

    def _reserve(
        self,
        provider: str,
        replaces: Session | None,
        conversation: str | None,
    ) -> asyncio.Future[None] | None:
        if self._shutting_down:
            msg = f"MindRoom is shutting down its {self._label} processes."
            raise ProviderUnavailable(msg, provider=provider)
        if replaces is not None and replaces in self.live:
            return self._retire(replaces, transfer=True)
        if self._slots >= self.max_processes:
            for session, owner in self._handoffs.items():
                if owner == conversation:
                    return self._retire(session, transfer=True)
            if not self.resting:
                msg = f"MindRoom reached its limit of {self.max_processes} {self._label} processes. Try again shortly."
                raise ProviderUnavailable(msg, provider=provider)
            # Never evict a session in use. Prefer idle to parked, then the one resting longest.
            key = min(self.resting, key=lambda key: (bool(key[2]), self.resting[key].rested_at))
            return self._retire(self.resting[key], transfer=True)
        self._slots += 1
        return None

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

    def retire(
        self,
        session: Session,
        *,
        error: BaseException | None = None,
        conversation: str | None = None,
    ) -> asyncio.Future[None]:
        """Close a process once; the given conversation may inherit its slot while it exits."""
        retirement = self._retire(session, transfer=False, conversation=conversation)
        if isinstance(error, ProviderError):
            error.session_retirement = retirement
        return retirement

    def _forget_rest(self, session: Session) -> None:
        for key in [key for key, resting in self.resting.items() if resting is session]:
            del self.resting[key]

    def _retire(
        self,
        session: Session,
        *,
        transfer: bool,
        conversation: str | None = None,
    ) -> asyncio.Future[None]:
        if transfer:
            self._handoffs.pop(session, None)
        if session._closing is None:
            self._forget_rest(session)
            self.live.remove(session)
            if conversation is not None:
                self._handoffs[session] = conversation

            async def close() -> None:
                try:
                    await session.close()
                finally:
                    if session._owner is not None:
                        del session._owner[session]
                        session._owner = None
                    # A claimed handoff now belongs to the startup waiting for this close.
                    if not transfer and (conversation is None or self._handoffs.pop(session, None) is not None):
                        self._slots -= 1

            session._closing = create_background_task(
                close(),
                name=f"{self._route}_close",
                owner=self,
                context=Context(),
            )
        return asyncio.shield(session._closing)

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
