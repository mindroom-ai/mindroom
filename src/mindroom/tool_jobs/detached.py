"""Private, turn-bounded workflow job capability for a headless lead."""

from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack, contextmanager, suppress
from pathlib import Path
from tempfile import TemporaryDirectory, gettempdir
from typing import TYPE_CHECKING
from uuid import uuid4

from mindroom.background_tasks import wait_for_future_until_complete
from mindroom.delegation.lifecycle import running_child_run
from mindroom.event_journal.store import EventJournalStore
from mindroom.tool_jobs.control import job_owns_execution
from mindroom.tool_jobs.runtime import DETACHED_WORKFLOW_ADMISSION, JobAccessError, ManagedJobToolkit, ToolJobRuntime
from mindroom.tool_system.agent_tool_calls import cli_dispatch_active
from mindroom.tool_system.context_scope import get_detached_requester_context, get_tool_runtime_context

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator

    from mindroom.constants import RuntimePaths
    from mindroom.tool_jobs.runtime import BackgroundJob, JobGrant
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity


__all__ = ["DetachedJobTurn", "DetachedSessionJobs", "ManagedWorkflowToolkit", "current_detached_job_turn"]


async def _no_retained_cleanup(_job: BackgroundJob) -> None:
    """The operation owns its workflow and finishes tearing it down before settling."""


def _deny_execution(*_: object) -> None:
    msg = "Detached workflow jobs do not authorize tool execution."
    raise JobAccessError(msg)


class ManagedWorkflowToolkit(ManagedJobToolkit):
    """Identify the framework's workflow adapter without importing the workflow engine into admission."""


class DetachedSessionJobs:
    """One open session's journal and notice ledger, shared by its sequential sends."""

    def __init__(
        self,
        stack: AsyncExitStack,
        lead: ToolExecutionIdentity,
        *,
        outside: Callable[[], tuple[Path, ...]],
    ) -> None:
        self.lead = lead
        self.runtime: ToolJobRuntime | None = None
        self._stack = stack
        self._outside = outside
        self._allocation = asyncio.Lock()
        self.noticed: set[str] = set()
        self.reserved: set[str] = set()

    async def runtime_for_admission(self) -> ToolJobRuntime:
        """Allocate the private journal once, only when a managed call actually needs it."""
        async with self._allocation:
            if self.runtime is None:
                async with AsyncExitStack() as allocation:
                    directory = self._private_directory(allocation)
                    journal = EventJournalStore.open_sqlite(directory / "jobs.sqlite3")
                    allocation.push_async_callback(journal.close)
                    store = journal.tool_jobs(uuid4().hex)
                    await store.take_ownership()
                    runtime = ToolJobRuntime(
                        store,
                        grant=self._grant,
                        authorize_execution=_deny_execution,
                        cancel=_no_retained_cleanup,
                    )
                    allocation.push_async_callback(runtime.shutdown)
                    self._stack.push_async_callback(allocation.pop_all().aclose)
                    self.runtime = runtime
            return self.runtime

    def _private_directory(self, stack: AsyncExitStack) -> Path:
        outside = tuple(root.resolve() for root in self._outside())
        candidates = [Path("/var/tmp"), Path.home()]  # noqa: S108 - mkdtemp uses mode 0700.
        with suppress(OSError):
            candidates.insert(0, Path(gettempdir()))
        for candidate in dict.fromkeys(candidates):
            try:
                parent = candidate.resolve()
                if all(not parent.is_relative_to(root) for root in outside):
                    return Path(stack.enter_context(TemporaryDirectory(prefix="mindroom-headless-jobs-", dir=parent)))
            except OSError:
                continue
        msg = "Headless workflow jobs require a writable temporary directory outside the workspace and workdir."
        raise JobAccessError(msg)

    def _grant(self, job: BackgroundJob) -> JobGrant:
        # This is also a read grant; never tie it to a particular send's admission gate.
        return (
            "allowed"
            if (
                job.owner == self.lead
                and job.depth == 0
                and job.kind == job.toolkit_name == "workflow"
                and DETACHED_WORKFLOW_ADMISSION in job.adapter
            )
            else "denied"
        )

    def _is_unnoticed(self, job: BackgroundJob) -> bool:
        return job.job_id not in self.noticed and job.job_id not in self.reserved

    def has_unnoticed(self, jobs: Iterable[BackgroundJob]) -> bool:
        """Check for an eligible notice without reserving or delivering it."""
        return any(map(self._is_unnoticed, jobs))

    def reserve_notices(self, jobs: Iterable[BackgroundJob]) -> tuple[BackgroundJob, ...]:
        """Reserve eligible notices for a model request or explicit cancellation result."""
        fresh = tuple(filter(self._is_unnoticed, jobs))
        self.reserved.update(job.job_id for job in fresh)
        return fresh

    def finish_notices(self, jobs: Iterable[BackgroundJob], *, delivered: bool) -> None:
        """Commit delivered IDs or make an unsent notice eligible again."""
        ids = {job.job_id for job in jobs}
        if delivered:
            self.noticed.update(ids)
        self.reserved.difference_update(ids)
        if ids and not delivered and self.runtime is not None:
            self.runtime.signal_endings()


class DetachedJobTurn:
    """One send's admission barrier and early release signal, never reopened after freeze."""

    def __init__(self, session: DetachedSessionJobs, correlation_id: str) -> None:
        self.session = session
        self.correlation_id = correlation_id
        self.frozen = False
        self.closed = False
        self.released = asyncio.Event()
        self.binding_released = asyncio.Event()
        self._drain: asyncio.Task[None] | None = None
        self._admissions = 0
        self._idle = asyncio.Event()
        self._idle.set()

    @property
    def lead(self) -> ToolExecutionIdentity:
        """Return the session's canonical execution identity."""
        return self.session.lead

    @contextmanager
    def admission(self) -> Iterator[None]:
        """Register in-flight preparation until durable acceptance has registered or unwound."""
        if self.frozen:
            msg = "This headless send no longer accepts background jobs."
            raise JobAccessError(msg)
        self._admissions += 1
        self._idle.clear()
        try:
            yield
        finally:
            self._admissions -= 1
            if not self._admissions:
                self._idle.set()

    def release_for_steering(self) -> None:
        """Let a live send move on from setup as well as any ordinary job wait."""
        if not self.frozen:
            self.binding_released.set()
        self.released.set()

    def freeze(self) -> None:
        """Stop admitting work and release all the send's waiters immediately."""
        self.frozen = True
        # An interrupted send does not hand off an unbound ID; cancellation settles the binding wait.
        self.binding_released.clear()
        self.released.set()

    def stop(self) -> None:
        """Freeze now and start an independently owned drain (including during a public wait)."""
        self.freeze()
        if self._drain is None:
            self._drain = asyncio.create_task(self._close_turn(), name="headless-turn-jobs-drain")

    async def close_turn(self) -> None:
        """Join admission and owned work without quiescing the session runtime."""
        self.stop()
        assert self._drain is not None
        await wait_for_future_until_complete(self._drain)

    async def _close_turn(self) -> None:
        try:
            await self._idle.wait()
            if self.session.runtime is not None:
                await self.session.runtime.cancel_and_drain_owned(owner=self.lead, depth=0)
        finally:
            self.closed = True


def current_detached_job_turn(
    paths: RuntimePaths,
    owner: ToolExecutionIdentity | None,
    *,
    depth: int,
) -> DetachedJobTurn | None:
    """Resolve only the exact headless lead in its live, non-nested invocation."""
    authority = get_detached_requester_context()
    if (
        authority is None
        or (turn := authority.job_host) is None
        or turn.closed
        or owner is None
        or owner.channel != "headless"
        or owner != turn.lead
        or paths != authority.runtime_paths
        or get_tool_runtime_context() is not None
        or depth != 0
        or running_child_run() is not None
        or job_owns_execution()
        or cli_dispatch_active()
    ):
        return None
    return turn
