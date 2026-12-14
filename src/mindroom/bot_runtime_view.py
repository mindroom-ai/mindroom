"""Shared live runtime state exposed to extracted bot collaborators."""

from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import TYPE_CHECKING, Protocol

from mindroom.response_admission import ResponseAdmissionRefusedError, admitted_response_decision

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable
    from contextlib import AbstractAsyncContextManager

    import nio

    from mindroom.agent_reply_membership import AgentReplyMembershipIndex
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.response_admission import ResponseAdmissionGate
    from mindroom.runtime_protocols import OrchestratorRuntime

__all__ = ["BotRuntimeState", "BotRuntimeView", "RunPhase"]


class RunPhase(Enum):
    """Which work one bot generation accepts."""

    # New responses and callbacks run.
    ACCEPTING = auto()
    # Work waiting for admission is refused while owned responses drain; a new sync loop may reopen admission.
    DRAINING = auto()
    # Entity removal drains the same work but never reopens, even while Matrix sync is still running to leave rooms.
    RETIRING = auto()
    # Orderly process shutdown: nothing new starts, not even an inbox response, and nothing reopens.
    SHUTTING_DOWN = auto()


class BotRuntimeView(Protocol):
    """Live mutable bot state that extracted collaborators may consult."""

    @property
    def client(self) -> nio.AsyncClient | None: ...  # noqa: D102

    @property
    def config(self) -> Config: ...  # noqa: D102

    @property
    def runtime_paths(self) -> RuntimePaths: ...  # noqa: D102

    @property
    def agent_reply_memberships(self) -> AgentReplyMembershipIndex: ...  # noqa: D102

    @property
    def orchestrator(self) -> OrchestratorRuntime: ...  # noqa: D102

    @property
    def response_admission_gate(self) -> ResponseAdmissionGate: ...  # noqa: D102

    @property
    def runtime_started_at(self) -> float: ...  # noqa: D102

    @property
    def phase(self) -> RunPhase: ...  # noqa: D102

    @property
    def accepting_work(self) -> bool: ...  # noqa: D102

    def admission_fence(self) -> AbstractAsyncContextManager[None]: ...  # noqa: D102

    async def wait_for_admission_or_shutdown(self, ready: Awaitable[object] | None = None) -> bool: ...  # noqa: D102


@dataclass
class BotRuntimeState:
    """One bot generation's runtime state, reading what the orchestrator shares through the orchestrator itself."""

    orchestrator: OrchestratorRuntime
    client: nio.AsyncClient | None = None
    runtime_started_at: float = field(default_factory=time.time)
    phase: RunPhase = field(default=RunPhase.ACCEPTING, init=False)
    # Separate from the work phase: replacement and shutdown latch the Matrix source closed, but removal needs
    # a live source and admission pump until it has left rooms.
    ingestion_quiesced: bool = field(default=False, init=False)
    # Set whenever the phase is not ACCEPTING, to wake responses waiting for admission.
    _stopping: asyncio.Event = field(default_factory=asyncio.Event, init=False, repr=False)

    @property
    def config(self) -> Config:
        """Return the config the runtime published last."""
        return self.orchestrator.config

    @property
    def runtime_paths(self) -> RuntimePaths:
        """Return the runtime's paths."""
        return self.orchestrator.runtime_paths

    @property
    def agent_reply_memberships(self) -> AgentReplyMembershipIndex:
        """Return the runtime's one room-membership reply-grant index."""
        return self.orchestrator.agent_reply_memberships

    @property
    def response_admission_gate(self) -> ResponseAdmissionGate:
        """Return the runtime's one gate deciding when responses may enter a replacement."""
        return self.orchestrator.response_admission_gate

    def mark_runtime_started(self) -> None:
        """Record the runtime start time for this bot start."""
        self.runtime_started_at = time.time()

    def begin_draining(self, *, retiring: bool = False) -> None:
        """Refuse work waiting for admission, permanently for an entity being removed."""
        if retiring and self.phase in (RunPhase.ACCEPTING, RunPhase.DRAINING):
            self.phase = RunPhase.RETIRING
        elif self.phase is RunPhase.ACCEPTING:
            self.phase = RunPhase.DRAINING
        self._stopping.set()

    def begin_process_shutdown(self) -> None:
        """Close this generation for good: nothing new starts and no sync loop reopens it."""
        self.phase = RunPhase.SHUTTING_DOWN
        self.ingestion_quiesced = True
        self._stopping.set()

    def quiesce_ingestion(self) -> None:
        """Latch admission closed across the drains of a stop that is about to happen."""
        self.ingestion_quiesced = True

    def resume(self) -> bool:
        """Accept work again for a fresh sync loop unless removal, shutdown, or ingestion quiesce closed it."""
        if self.ingestion_quiesced or self.phase in (RunPhase.RETIRING, RunPhase.SHUTTING_DOWN):
            return False
        self.phase = RunPhase.ACCEPTING
        self._stopping.clear()
        return True

    async def wait_for_admission_or_shutdown(self, ready: Awaitable[object] | None = None) -> bool:
        """Wait for admission (or its prerequisite) unless this generation stops accepting work."""
        ready_task = asyncio.ensure_future(self.response_admission_gate.wait_until_open() if ready is None else ready)
        stopping = asyncio.create_task(self._stopping.wait())
        try:
            await asyncio.wait((ready_task, stopping), return_when=asyncio.FIRST_COMPLETED)
            return self.phase is RunPhase.ACCEPTING
        finally:
            for task in (ready_task, stopping):
                if not task.done():
                    task.cancel()
            await asyncio.gather(ready_task, stopping, return_exceptions=True)

    @property
    def accepting_work(self) -> bool:
        """Return whether this generation still accepts new work."""
        return self.phase is RunPhase.ACCEPTING and not self.ingestion_quiesced

    @asynccontextmanager
    async def new_work_admission_fence(self, *, wait: bool = True) -> AsyncIterator[None]:
        """Require a live, accepting generation after taking the replacement slot."""
        async with self.admission_fence(wait=wait):
            if not self.accepting_work:
                raise ResponseAdmissionRefusedError
            yield

    def admission_fence(self, *, wait: bool = True) -> AbstractAsyncContextManager[None]:
        """Reserve runtime-replacement admission around one authorization decision and the effects it permits."""
        return admitted_response_decision(self.response_admission_gate, self.wait_for_admission_or_shutdown, wait=wait)
