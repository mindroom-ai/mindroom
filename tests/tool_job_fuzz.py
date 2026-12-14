"""Generated tool job lifecycles checked against invariants that must hold on every path.

Execution, approval waits, cancellation, revocation, result consumption, failed saves, orderly restart, and crash
recovery interleave at await boundaries.
Blocking work runs inline, so an idle event loop marks the end of each step and a crash lands between two awaits.
The oracle keeps the facts a caller observed and the outcome precedence the runtime documents, not its bookkeeping.
"""

from __future__ import annotations

import asyncio
from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import pytest

from mindroom.event_journal.tool_jobs import TERMINAL_STATUSES
from mindroom.tool_jobs.control import job_stopped_by_shutdown
from mindroom.tool_jobs.results import ToolResultPayload, encode_result_payload
from mindroom.tool_jobs.runtime import (
    BackgroundJob,
    BackgroundOutcome,
    JobClaim,
    _ended_room_key,
    _follow_up_candidate_key,
    _parse_saved_job,
)
from tests.tool_job_helpers import (
    cancel_settled,
    intercept_job_saves,
    job_owner,
    pending_outcomes,
    tool_job_journal,
    tool_job_runtime,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from pathlib import Path

    from tests.tool_job_helpers import ProcessRuntime

type Finish = Literal["completed", "failed", "raise", "self_cancel"]
type Cleanup = Literal["none", "completed", "failed", "cancelled", "raise", "park", "classify"]
type _Cause = Literal["cancel", "shutdown", "restart"]

_RESTARTED = (
    "A runtime restart interrupted this call before it returned a result. If it has side effects, they may already "
    "have happened, so do not run it again; a read-only call can run again to get its result."
)
_SHUT_DOWN = (
    "A runtime shutdown interrupted this call before it returned a result. If it has side effects, they may already "
    "have happened, so do not run it again; a read-only call can run again to get its result."
)
_CLASSIFIED = "Interrupted by a shutdown or restart."
# Loop iterations one step may take before it counts as livelocked.
_IDLE_ROUNDS = 10_000
_LONG_RESULT = "x" * 600
# Steps that act on the whole runtime; every other step needs its job to exist, except the one that starts it.
_RUNTIME_ACTIONS = frozenset({"restart", "crash", "crash_shutdown", "fail_write", "die_on_write"})


@dataclass(frozen=True)
class Script:
    """What one admission of an operation does: its own outcome, and how it meets cancellation."""

    finish: Finish = "completed"
    # Parks until an explicit release instead of finishing at once.
    block: bool = False
    # Waits for its approval cards while parked, as a paused background child does.
    approval: bool = False
    # Cancelled while parked, it parks again until released, then re-raises or completes anyway.
    stubborn: bool = False
    unwind_completes: bool = False
    payload: bool = False


@dataclass(frozen=True)
class Action:
    """A printable, shrinkable step; it names a job slot, never state an earlier step created."""

    kind: Literal[
        "start",
        "release",
        "wait",
        "ack",
        "drop",
        "cancel",
        "revoke",
        "restart",
        "crash",
        "crash_shutdown",
        "fail_write",
        "die_on_write",
    ]
    job: int = 0
    script: Script = Script()
    # The adapter cleanup every settlement of a started job runs.
    cleanup: Cleanup = "none"
    # A save fault lets this many eligible saves land first.
    skip: int = 0


@dataclass
class _Admission:
    script: Script
    gate: asyncio.Event = field(default_factory=asyncio.Event)
    executions: int = 0
    # The status the operation itself produced, when it produced one.
    exit: str | None = None


@dataclass
class _Claim:
    claim: JobClaim
    epoch: int
    # Whether the wait that returned it saw a ready outcome, which only then may be consumed.
    ready: bool


@dataclass
class _Job:
    cleanup: Cleanup
    cleanup_gate: asyncio.Event = field(default_factory=asyncio.Event)
    observed: BackgroundJob | None = None
    consumed: bool = False
    # What stopped the job, in order; the first cause stands.
    causes: list[_Cause] = field(default_factory=list)


class JobFuzzRunner:
    """Drive one real runtime incarnation after another over the same storage, checking every step."""

    def __init__(self, root: Path) -> None:
        self._root = root
        self._epoch = 0
        self._recovering = False
        self._crashing = False
        self._baseline = asyncio.all_tasks()
        # Each Cancel call with the number of injected faults before it, which may explain its failure.
        self._cancels: list[tuple[asyncio.Task[BackgroundJob], int]] = []
        # An armed save fault: the next save fails once, or kills the process.
        self._fault: Literal["fail", "die"] | None = None
        self._skip = 0
        self._faults = 0
        self._dead = False
        # The job a revocation step is taking the grant from, denied only for that step's pass.
        self._revoking: str | None = None
        self._patch = pytest.MonkeyPatch()
        intercept_job_saves(self._patch, before=self._save)
        # Reads what the processes saved, as the next process will find it.
        self._saved = tool_job_journal(root)
        self.runtime: ProcessRuntime
        self.jobs: dict[str, _Job] = {}
        self.admissions: dict[str, _Admission] = {}
        self.claims: dict[str, _Claim] = {}
        self.violations: list[str] = []

    async def open(self) -> None:
        """Start the first process."""
        self.runtime = await self._open()

    async def _open(self) -> ProcessRuntime:
        return await tool_job_runtime(
            self._root,
            grant=lambda job: "denied" if job.job_id == self._revoking else "allowed",
            cancel=self._cleanup,
        )

    async def run(self, actions: list[Action]) -> None:
        """Apply each step, then settle everything and check that an orderly restart changes nothing."""
        for action in actions:
            await self.step(action)
        await self.finish()

    async def step(self, action: Action) -> None:
        """Apply one step, let every task it woke run to a standstill, then check every invariant."""
        job_id = f"job{action.job}"
        faults = self._faults
        if action.kind in _RUNTIME_ACTIONS or action.kind == "start" or job_id in self.jobs:
            try:
                await getattr(self, f"_{action.kind}")(action, job_id)
            except (OSError, ExceptionGroup):
                # An injected save fault surfaces through whichever runtime call it interrupted.
                if self._faults == faults:
                    raise
        await self._idle()
        if self._dead:
            await self._lose_process()
        elif self._faults > faults:
            await self._resync()
        await self.check()

    async def finish(self) -> None:
        """Release all parked work: every job must settle; then an orderly restart must change nothing."""
        self._fault = None
        self._release_all()
        await self._idle()
        await self.check()
        for job_id, entry in self.runtime._entries.items():
            assert entry.job.status in TERMINAL_STATUSES, (job_id, entry.job.status)
            assert entry.task is None or entry.task.done(), job_id
            assert entry.drain is None, job_id
        await self._restart()
        await self.check()

    async def close(self) -> None:
        """End every task this example started and release storage, even after a failed check."""
        self._crashing = True
        self._release_all()
        await self._end_tasks()
        self._patch.undo()
        await self.runtime.close_journal()
        await self._saved.close()

    def _save(self, _job: dict[str, Any], _payload: object) -> None:
        """Let a save land unless an armed fault fails it or the process already died."""
        if self._recovering or (not self._dead and self._fault is None):
            return
        if not self._dead and self._skip:
            self._skip -= 1
            return
        self._faults += 1
        self._dead = self._dead or self._fault == "die"
        self._fault = None
        msg = "process died" if self._dead else "disk full"
        raise OSError(msg)

    async def _saved_jobs(self) -> dict[str, BackgroundJob]:
        return {saved.job_id: _parse_saved_job(saved) for saved in await self._saved.tool_jobs("reader").load_all()}

    async def _cleanup(self, job: BackgroundJob) -> BackgroundOutcome | None:
        model = self.jobs[job.job_id]
        if model.cleanup == "park" and not self._recovering:
            await model.cleanup_gate.wait()
        if model.cleanup == "raise":
            msg = "cleanup failed"
            raise RuntimeError(msg)
        if model.cleanup == "classify":
            # Like a native child, record whether a shutdown or restart stopped it rather than a cancellation.
            return BackgroundOutcome("interrupted", _CLASSIFIED) if job_stopped_by_shutdown() else None
        if model.cleanup in {"none", "park"}:
            return None
        return BackgroundOutcome(model.cleanup, f"cleanup {model.cleanup}")

    def _operation(self, job_id: str, script: Script) -> Callable[[], Awaitable[BackgroundOutcome]]:
        admission = self.admissions[job_id] = _Admission(script)

        async def awaiting(*, awaiting: bool) -> None:
            try:
                await self.runtime.set_awaiting_approval(job_id, awaiting=awaiting)
            except OSError:
                # A failed status save fails the operation, which the runtime settles as failed.
                admission.exit = "failed"
                raise

        async def operation() -> BackgroundOutcome:
            admission.executions += 1
            if script.approval:
                await awaiting(awaiting=True)
            if script.block or script.approval:
                try:
                    await admission.gate.wait()
                except asyncio.CancelledError:
                    if not script.stubborn or self._crashing:
                        raise
                    await admission.gate.wait()
                    if not script.unwind_completes:
                        raise
                    admission.exit = "completed"
                    return BackgroundOutcome("completed", "Finished while unwinding")
            if script.approval:
                await awaiting(awaiting=False)
            return _finish(admission)

        return operation

    def _refused(self, job_id: str) -> Callable[[], Awaitable[BackgroundOutcome]]:
        async def operation() -> BackgroundOutcome:
            self.violations.append(f"{job_id}: a refused start ran")
            return BackgroundOutcome("failed", "refused start ran")

        return operation

    def _current(self, job_id: str) -> BackgroundJob:
        return self.runtime._entries[job_id].job

    @staticmethod
    def _is_cold(job: BackgroundJob) -> bool:
        return job.status in TERMINAL_STATUSES and job.consumed

    def _hot(self, job_id: str) -> BackgroundJob | None:
        entry = self.runtime._entries.get(job_id)
        return None if entry is None else entry.job

    def _cause(self, job_id: str, cause: _Cause) -> None:
        """Record why work stopped while it still ran."""
        if (job := self._hot(job_id)) is not None and job.status not in TERMINAL_STATUSES:
            self.jobs[job_id].causes.append(cause)

    async def _start(self, action: Action, job_id: str) -> None:
        options = {"tool_name": "tool", "depth": 0, "adapter": {}, "owner": job_owner()}
        if job_id in self.jobs:
            with pytest.raises(ValueError, match="already exists"):
                await self.runtime.start(job_id, operation=self._refused(job_id), **options)
            return
        self.jobs[job_id] = _Job(action.cleanup)
        _, claim = await self.runtime.start(job_id, operation=self._operation(job_id, action.script), **options)
        assert claim is not None
        self.claims[job_id] = _Claim(claim, self._epoch, ready=False)

    async def _release(self, _action: Action, job_id: str) -> None:
        if (admission := self.admissions.get(job_id)) is not None:
            admission.gate.set()
        self.jobs[job_id].cleanup_gate.set()

    def _release_all(self) -> None:
        for admission in self.admissions.values():
            admission.gate.set()
        for model in self.jobs.values():
            model.cleanup_gate.set()

    async def _wait(self, _action: Action, job_id: str) -> None:
        held = self.claims.get(job_id)
        result = await self.runtime.wait(
            job_id,
            owner=job_owner(),
            depth=0,
            timeout=0,
            claim=None if held is None else held.claim,
        )
        if result.job.status in TERMINAL_STATUSES:
            # The only waiter always gets the outcome's claim.
            assert result.claim is not None
            self.claims[job_id] = _Claim(result.claim, self._epoch, ready=True)
        else:
            assert result.claim is None
            self.claims.pop(job_id, None)

    async def _ack(self, _action: Action, job_id: str) -> None:
        held = self.claims.get(job_id)
        if held is None or not held.ready:
            return
        del self.claims[job_id]
        if held.epoch != self._epoch:
            # A claim from an earlier process consumes nothing.
            with pytest.raises(ValueError, match="no longer belongs"):
                await self.runtime.acknowledge_wait(job_id, held.claim)
            return
        await self.runtime.acknowledge_wait(job_id, held.claim)
        self.jobs[job_id].consumed = True

    async def _drop(self, _action: Action, job_id: str) -> None:
        if (held := self.claims.pop(job_id, None)) is not None:
            await self.runtime.release_wait(job_id, held.claim)

    async def _cancel(self, _action: Action, job_id: str) -> None:
        self._cause(job_id, "cancel")
        task = asyncio.create_task(cancel_settled(self.runtime, job_id, owner=job_owner(), depth=0))
        self._cancels.append((task, self._faults))

    async def _fail_write(self, action: Action, _job_id: str) -> None:
        self._fault, self._skip = "fail", action.skip

    async def _die_on_write(self, action: Action, _job_id: str) -> None:
        self._fault, self._skip = "die", action.skip

    async def _revoke(self, _action: Action, job_id: str) -> None:
        self._cause(job_id, "cancel")
        self._revoking = job_id
        try:
            await self.runtime.cancel_revoked()
        finally:
            self._revoking = None

    async def _restart(self, action: Action | None = None, _job_id: str | None = None) -> None:
        """Shut down in order, then recover."""
        for owner in self.jobs:
            self._cause(owner, "shutdown")
        faults = self._faults
        shutdown = asyncio.create_task(self.runtime.shutdown())
        await self._idle()
        if action is not None and action.kind == "crash_shutdown":
            await self._lose_process()
            return
        self._release_all()
        await self._idle()
        assert shutdown.done()
        if shutdown.exception() is not None:
            # A failed save stopped shutdown from settling everything; what it did not save is lost as in a crash.
            assert self._faults > faults, shutdown.exception()
            await self._lose_process()
            return
        await self._reopen()

    async def _crash_shutdown(self, action: Action, job_id: str) -> None:
        await self._restart(action, job_id)

    async def _crash(self, _action: Action | None = None, _job_id: str | None = None) -> None:
        await self._lose_process()

    async def _lose_process(self) -> None:
        """Lose the process between two awaits: no task runs again, and only saved state survives."""
        snapshots = await self._saved_jobs()
        for job_id, model in list(self.jobs.items()):
            saved = snapshots.get(job_id)
            if saved is None:
                # Its admission save never landed, so no process ever owned it.
                self._forget(job_id)
                continue
            # Observation resumes from what was saved; memory a failed save never wrote is gone.
            model.observed = saved
            if saved.status not in TERMINAL_STATUSES:
                # A shutdown under way left nothing durable; a saved cancellation did.
                cancelled = saved.status == "cancel_requested"
                model.causes = ["cancel", "restart"] if cancelled else ["restart"]
                # So did an outcome execution stopped with but no settlement saved.
                if (admission := self.admissions.get(job_id)) is not None:
                    admission.exit = None
        self._crashing = True
        await self._end_tasks()
        self._crashing, self._dead, self._fault = False, False, None
        await self._reopen()
        await self._resync()

    def _forget(self, job_id: str) -> None:
        del self.jobs[job_id]
        self.claims.pop(job_id, None)
        self.admissions.pop(job_id, None)

    async def _resync(self) -> None:
        """After a failed save, keep what the runtime holds: a step it did not accept changed nothing."""
        snapshots = await self._saved_jobs()
        for job_id in list(self.jobs):
            entry = self.runtime._entries.get(job_id)
            if entry is None:
                if (cold := snapshots.get(job_id)) is not None and self._is_cold(cold):
                    self.jobs[job_id].consumed = True
                    continue
                self._forget(job_id)
                continue
            job, model = entry.job, self.jobs[job_id]
            model.consumed = job.consumed
            if job.status in {"running", "awaiting_approval"}:
                # A cancellation that took effect would have saved its request.
                model.causes = [cause for cause in model.causes if cause != "cancel"]
            if (claim := entry.claim) is not None:
                self.claims[job_id] = _Claim(claim, self._epoch, ready=job.status in TERMINAL_STATUSES)

    async def _end_tasks(self) -> None:
        current = asyncio.current_task()
        while pending := [
            task
            for task in asyncio.all_tasks()
            if task not in self._baseline and task is not current and not task.done()
        ]:
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
        self._cancels.clear()

    async def _reopen(self) -> None:
        """Recover a fresh incarnation: no operation reruns, and ready work keeps its exact saved state."""
        saved = await self._saved_jobs()
        executions = {key: admission.executions for key, admission in self.admissions.items()}
        self._epoch += 1
        # The previous process is gone, and so is its connection.
        await self.runtime.close_journal()
        self.runtime = await self._open()
        self._recovering = True
        try:
            await self.runtime.recover()
        finally:
            self._recovering = False
        assert {key: admission.executions for key, admission in self.admissions.items()} == executions
        assert set(saved) == set(self.jobs)
        restored_saved = await self._saved_jobs()
        for job_id, before in saved.items():
            if (after := self._hot(job_id)) is None:
                assert self._is_cold(before), job_id
                after = restored_saved[job_id]
            if before.status in TERMINAL_STATUSES:
                assert after == before, job_id
            else:
                assert after.status in TERMINAL_STATUSES, (job_id, after.status)

    async def _idle(self) -> None:
        """Yield until no task is runnable; with blocking work inline, every waiter then awaits a test gate."""
        loop = asyncio.get_running_loop()
        for _ in range(_IDLE_ROUNDS):
            await asyncio.sleep(0)
            if not loop._ready:  # type: ignore[attr-defined]
                return
        msg = "Tool job runtime never became idle"
        raise AssertionError(msg)

    async def check(self) -> None:
        """Compare memory, saved state, outcomes, and discovery with what callers observed."""
        assert not self.violations, self.violations
        snapshots = await self._saved_jobs()
        entries = self.runtime._entries
        for job_id, entry in entries.items():
            job = entry.job
            if entry.saved:
                assert snapshots[job_id] == job, job_id
            self._observe(job)
        for job_id, cold in snapshots.items():
            if job_id not in entries:
                assert self._is_cold(cold), job_id
                self._observe(cold)
        # A payload is saved with its outcome, which a failed later save cannot take back.
        payloads = {job_id for job_id in snapshots if await self._saved.tool_jobs("reader").load_payload(job_id)}
        saved_payloads = {
            job_id
            for job_id, job in snapshots.items()
            if (job_id not in entries or entries[job_id].saved) and job.has_result_payload
        }
        known_payloads = {
            job_id
            for job_id, job in {**snapshots, **{jid: entry.job for jid, entry in entries.items()}}.items()
            if job.has_result_payload
        }
        assert saved_payloads <= payloads <= known_payloads, payloads
        for admission in self.admissions.values():
            assert admission.executions <= 1
        for task, faults in [item for item in self._cancels if item[0].done()]:
            self._cancels.remove((task, faults))
            if task.cancelled():
                continue
            if task.exception() is None:
                assert task.result().status in TERMINAL_STATUSES
            else:
                assert self._faults > faults, task.exception()
        pending = {job.job_id for job in pending_outcomes(self.runtime)}
        assert pending == {job_id for job_id in self.jobs if self._pending(job_id)}
        self._check_indexes()

    def _check_indexes(self) -> None:
        entries = self.runtime._entries
        assert set(self.runtime._live) == {jid for jid, e in entries.items() if e.job.status not in TERMINAL_STATUSES}
        assert self.runtime._claimed == {jid for jid, e in entries.items() if e.claim is not None}
        expected_rooms = Counter(k for e in entries.values() if (k := _ended_room_key(e.job)) is not None)
        assert self.runtime._ended_room_counts == dict(expected_rooms)
        expected_cands: dict[object, set[str]] = {}
        for jid, entry in entries.items():
            if (cand_key := _follow_up_candidate_key(entry.job)) is not None:
                expected_cands.setdefault(cand_key, set()).add(jid)
        assert {k: set(v) for k, v in self.runtime._follow_up_candidates.items()} == expected_cands
        assert set(self.runtime._follow_up_revisions) == set(expected_cands)

    def _pending(self, job_id: str) -> bool:
        if (job := self._hot(job_id)) is None:
            assert self.jobs[job_id].consumed
            return False
        model, held = self.jobs[job_id], self.claims.get(job_id)
        claimed = held is not None and held.epoch == self._epoch
        return job.status in TERMINAL_STATUSES and not model.consumed and not claimed

    def _observe(self, job: BackgroundJob) -> None:
        model = self.jobs[job.job_id]
        previous, model.observed = model.observed, job
        assert job.consumed == model.consumed, job.job_id
        if previous is not None:
            _check_transition(previous, job)
        if job.status in TERMINAL_STATUSES and (previous is None or previous.status not in TERMINAL_STATUSES):
            reason = job.result if job.status == "interrupted" else None
            assert (job.status, reason) == self._expected(job.job_id), job.job_id

    def _expected(self, job_id: str) -> tuple[str, str | None]:
        """The documented outcome precedence for one settled job."""
        model = self.jobs[job_id]
        admission = self.admissions.get(job_id)
        exit_status = None if admission is None else admission.exit
        causes = model.causes
        if not causes:
            assert exit_status in TERMINAL_STATUSES, (job_id, exit_status)
            return exit_status, None
        # A cleanup that completed or failed outranks what execution stopped with.
        decided = {"completed": "completed", "failed": "failed", "raise": "failed"}.get(model.cleanup)
        if decided is not None:
            return decided, None
        if exit_status in TERMINAL_STATUSES:
            return exit_status, None
        if model.cleanup == "cancelled" or causes[0] == "cancel":
            return "cancelled", None
        if model.cleanup == "classify":
            return "interrupted", _CLASSIFIED
        return "interrupted", _SHUT_DOWN if causes[0] == "shutdown" else _RESTARTED


def _check_transition(previous: BackgroundJob, job: BackgroundJob) -> None:
    if previous.status == "cancel_requested":
        assert job.status == "cancel_requested" or job.status in TERMINAL_STATUSES, job.job_id
    if previous.status in TERMINAL_STATUSES:
        # A settled outcome never changes again.
        assert (job.status, job.result) == (previous.status, previous.result), job.job_id


def _finish(admission: _Admission) -> BackgroundOutcome:
    finish = admission.script.finish
    if finish == "raise":
        admission.exit = "failed"
        msg = "operation failed"
        raise RuntimeError(msg)
    if finish == "self_cancel":
        admission.exit = "cancelled"
        raise asyncio.CancelledError
    admission.exit = finish
    if not admission.script.payload:
        return BackgroundOutcome(finish, finish)
    return BackgroundOutcome(finish, _LONG_RESULT, result_payload=encode_result_payload(ToolResultPayload(finish)))
