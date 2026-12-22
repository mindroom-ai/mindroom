"""Build the workflow engine on the script runtime and tie its life to the orchestrator's."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from functools import partial
from threading import Lock
from time import monotonic
from typing import TYPE_CHECKING

from mindroom.authorization import ReplyMembershipPendingError
from mindroom.constants import runtime_matrix_homeserver
from mindroom.event_journal.models import AdmissionResult
from mindroom.logging_config import get_logger
from mindroom.script_runs.models import utc_timestamp
from mindroom.tool_jobs.conversation_key import ConversationKey
from mindroom.tool_jobs.follow_ups import workflow_control_follow_up_id
from mindroom.tool_jobs.instances import get_background_runtime
from mindroom.tool_jobs.runtime import undelivered_workflow_jobs, workflow_job_admission, workflow_job_standing
from mindroom.tool_system.agent_tools import room_turn_offers
from mindroom.tool_system.worker_routing import parse_tool_execution_identity_payload
from mindroom.workflow_runs.agent_nodes import AgentRuntime
from mindroom.workflow_runs.engine import WorkflowEngine
from mindroom.workflow_runs.recovery import recover_runs
from mindroom.workflow_runs.start import workflow_limits
from mindroom.workflow_runs.store import open_workflow_run_store
from mindroom.workflow_runs.view import RunViews

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    import nio

    from mindroom.config.main import Config
    from mindroom.event_journal.store import EventJournalStore
    from mindroom.orchestration.script_runtime import ScriptRuntimeLifecycle
    from mindroom.workflow_runs.engine import ResumeAccess
    from mindroom.workflow_runs.models import ControlDecision, WorkflowRun

__all__ = ["WorkflowRuntimeLifecycle", "build_workflow_runtime"]

logger = get_logger(__name__)

_AMENDMENT_OUTCOMES = {
    "applied": "applied to future steps; this does not mean those steps have run",
    "rejected": "rejected; the original script was not replaced by this proposal",
    "overtaken": "overtaken by the run ending before the proposal could apply",
}
_SKIP_OUTCOMES = {
    "skipped": "skipped with a proved clean stop",
    "completed": "not skipped: an answer won the race and was kept",
    "indeterminate": "indeterminate: the reviewer may have had effects; do not assume a clean skip or undo",
    "failed": "failed rather than cleanly skipped",
    "cancelled": "cancelled without a confirmed clean skip",
}


def _control_text(decision: ControlDecision) -> str:
    """Render only internal correlation and fixed text, not the details a workflow stored."""
    if decision.node_seq is None:
        return f"Workflow {decision.run_id}, amendment {decision.op_id}: {_AMENDMENT_OUTCOMES[decision.outcome]}."
    return (
        f"Workflow {decision.run_id}, skip {decision.op_id} (reviewer n{decision.node_seq}, attempt {decision.attempt}): "
        f"{_SKIP_OUTCOMES[decision.outcome]}."
    )


@dataclass(slots=True)
class _OffloadSpan:
    op: str
    submitted_at: float = field(default_factory=monotonic)
    started_at: float | None = None
    finished_at: float | None = None
    timed_out: bool = False


@dataclass(slots=True)
class _MaintenancePass:
    phase: str = "recover"
    started_at: float = field(default_factory=monotonic)
    _active: _OffloadSpan | None = None  # Only accessed on the event loop.
    _lock: Lock = field(default_factory=Lock)

    async def offload[T](self, op: str, operation: Callable[[], T], /) -> T:
        span = self._active = _OffloadSpan(op)

        def worker() -> T:
            with self._lock:
                started = span.started_at = monotonic()
            try:
                return operation()
            finally:
                with self._lock:
                    finished = span.finished_at = monotonic()
                    timed_out = span.timed_out
                if timed_out:
                    with suppress(Exception):
                        logger.warning(
                            "workflow_maintenance_offload_finished_after_timeout",
                            op=span.op,
                            queue_wait_ms=(started - span.submitted_at) * 1000,
                            exec_ms=(finished - started) * 1000,
                            total_ms=(finished - span.submitted_at) * 1000,
                        )

        # Retain the span on cancellation so the timeout handler can see it.
        try:
            result = await asyncio.to_thread(worker)
        except Exception:
            self._active = None
            raise
        self._active = None
        return result

    def log_timeout(self, budget_seconds: float) -> None:
        span = self._active
        with self._lock:
            now = monotonic()
            started = span.started_at if span is not None else None
            finished = span.finished_at if span is not None else None
            if span is not None:
                span.timed_out = True
        queue_until = started if started is not None else now
        exec_until = finished if finished is not None else now
        logger.exception(
            "workflow_maintenance_pass_failed",
            phase=self.phase,
            budget_seconds=budget_seconds,
            elapsed_ms=(now - self.started_at) * 1000,
            offload_op=span.op if span is not None else None,
            worker_started=started is not None,
            queue_wait_ms=None if span is None else (queue_until - span.submitted_at) * 1000,
            worker_elapsed_ms=None if started is None else (exec_until - started) * 1000,
        )


@dataclass(slots=True)
class WorkflowRuntimeLifecycle:
    """The one process-local workflow engine, and when it follows the script runtime's passes."""

    engine: WorkflowEngine
    script_runtime: ScriptRuntimeLifecycle
    # What shows the runs in their rooms; None shows nothing.
    views: RunViews | None = None
    reply_open: Callable[[str, str, str], Awaitable[bool]] | None = None

    async def start(self) -> None:
        """Follow each pass of the script runtime, which records the attempts that ended, and show the runs."""
        self.engine.live_control_authorized = self._live_control_authorized
        self.engine.owner_access = self._access
        self.engine.owner_limits = workflow_limits
        self.engine.agents = self._agents
        self.engine.served_by = self._served_by
        self.script_runtime.after_reconcile = self._maintain
        self.script_runtime.reconcile_workflow_controls = self._handoff_control_decisions
        loop = asyncio.get_running_loop()

        def wake_controls() -> None:
            loop.call_soon_threadsafe(self.wake_control_feedback)

        self.engine.store.on_control_decision = wake_controls
        # The script maintenance owner may already have finished its startup pass before we attached.
        self.wake_control_feedback()
        if self.views is not None:
            await self.views.start()

    def wake_control_feedback(self) -> None:
        """Ask the existing maintenance loop to retry pending feedback without waiting for a full pass."""
        self.script_runtime.workflow_control_changed.set()

    async def _maintain(self) -> None:
        """Settle the runs whose attempts ended, then delete the runs that ended before the script runtime's retention.

        A run that a restart, a reload or a lost worker interrupted gets its next attempt here: the first pass after
        a start comes once the script runtime retired the attempts it inherited and the job runtime holds its jobs.
        The script runtime prunes its own runs after this, inside the same pass, so this gets half of the pass's time,
        and an error or a timeout here is logged and waits for the next pass.
        """
        trace = _MaintenancePass()
        budget_seconds = self.script_runtime.pass_timeout_seconds / 2
        try:
            async with asyncio.timeout(budget_seconds):
                paths = self.script_runtime.runtime_paths
                standing, admission = partial(workflow_job_standing, paths), partial(workflow_job_admission, paths)
                await recover_runs(self.engine, standing, admission, reply_open=self.reply_open, offload=trace.offload)
                trace.phase = "control_feedback"
                await self._handoff_control_decisions()
                trace.phase = "prune"
                cutoff = datetime.now(UTC) - timedelta(seconds=self.script_runtime.retention_seconds)
                # A report that a job has not saved as its own end is kept, also while nobody can say which those are.
                undelivered = undelivered_workflow_jobs(paths)
                prune = partial(self.engine.store.prune, utc_timestamp(cutoff), undelivered, keep_headless=True)
                await trace.offload("prune", prune)
        except TimeoutError:
            trace.log_timeout(budget_seconds)
        except Exception:
            logger.exception(
                "workflow_maintenance_pass_failed",
                phase=trace.phase,
                elapsed_ms=(monotonic() - trace.started_at) * 1000,
            )

    async def _handoff_control_decisions(self) -> None:
        """Move committed decisions to the reply journal; keep unavailable or fenced admissions for retry."""
        store = self.engine.store
        for decision in await asyncio.to_thread(store.pending_control_decisions):
            run = await asyncio.to_thread(store.get_run, decision.run_id)
            if await self._handoff_control_decision(run, decision):
                await asyncio.to_thread(store.retire_control_decision, decision)

    async def _handoff_control_decision(self, run: WorkflowRun, decision: ControlDecision) -> bool:
        """Return whether the original controller's decision is admitted or definitively ineligible."""
        config = self.script_runtime.config_provider()
        if config is None:
            return False
        try:
            identity = parse_tool_execution_identity_payload(run.execution_identity)
        except TypeError:
            return True  # No saved Matrix controller to address.
        if (
            identity.channel != "matrix"
            or identity.recipient != run.agent_name
            or (identity.requester_id, identity.room_id, identity.resolved_thread_id)
            != (run.owner_user_id, run.room_id, run.thread_root_event_id)
            or run.agent_name not in config.agents
            or not room_turn_offers(config, run.agent_name, "workflow", include_code_mode_only=False)
        ):
            return True
        resolver = self.script_runtime.resolver
        try:
            authorized = resolver.is_authorized(run, config=config, require_resolved_membership=True)
        except ReplyMembershipPendingError:
            authorized = None
        if authorized is not True:
            return authorized is False
        bot = resolver.serving_bot(run, config)
        if bot is None or bot.agent_name != identity.recipient:
            return False
        key = ConversationKey(
            recipient=identity.recipient,
            room_id=run.room_id,
            thread_id=run.thread_root_event_id,
            requester_id=run.owner_user_id,
            silent=False,
        )
        result = await bot.admit_job_follow_up(
            key,
            workflow_control_follow_up_id(run.run_id, decision.op_id),
            workflow_control=_control_text(decision),
            turn_restrictions=run.turn_restrictions,
        )
        return result in (AdmissionResult.ADMITTED, AdmissionResult.DUPLICATE)

    def _agents(self) -> AgentRuntime | None:
        """Return the job runtime agent turns run on with the live configuration, or None while either is missing."""
        paths, config = self.script_runtime.runtime_paths, self.script_runtime.config_provider()
        jobs = get_background_runtime(paths)
        return None if jobs is None or config is None else AgentRuntime(jobs, config, paths)

    def _served_by(self, run: WorkflowRun) -> str | None:
        """Return the name of the running bot that serves a run: the team's for a run of its member, as it posts."""
        bot = self.script_runtime.resolver.serving_bot(run)
        return None if bot is None else bot.agent_name

    def _live_control_authorized(self, run: WorkflowRun, config: Config) -> bool:
        """Check published Matrix access without resolving a context or waiting on the loop from the writer."""
        return self.script_runtime.resolver.is_authorized(run, config=config) is True

    def _access(self, run: WorkflowRun) -> ResumeAccess:
        """Return what the next attempt of a run starts with, from its saved owner's live runtime.

        The run saves its owner as its attempts do, so the script runtime's resolver answers for it, also before a
        first attempt: access that cannot be checked yet, while the owner's bot is not running, has not finished its
        first sync or room membership is still loading, is pending, and access that is gone is revoked. An agent
        that the live configuration no longer has, or no longer gives the `workflow` toolkit, is revoked whatever
        its bot does, and so is a run in a room its synced bot is no longer in.
        """
        resolver = self.script_runtime.resolver
        config = self.script_runtime.config_provider()
        if config is not None and (
            run.agent_name not in config.agents
            or "workflow" not in config.resolve_agent(run.agent_name).tools.tool_names
        ):
            return "revoked"
        try:
            # The same answer every call of the run's attempts gets: the bot that serves the run in its room, and the
            # requester's access to the run's agent.
            authorized = resolver.is_authorized(run, require_resolved_membership=True)
            if authorized is None:
                return "pending"
            if authorized:
                return resolver.resolve(run, correlation_id=f"workflow:{run.run_id}")
        except ValueError:
            # The saved identity names another owner than the run's: nothing confirms the access.
            logger.warning("workflow_resume_owner_unresolved", run_id=run.run_id, exc_info=True)
        except RuntimeError:
            return "pending"
        return "revoked"

    async def shutdown(self) -> None:
        """Stop following the script runtime and stop the engine's tasks; saved handles keep what was in flight."""
        self.script_runtime.after_reconcile = None
        self.script_runtime.reconcile_workflow_controls = None
        self.engine.store.on_control_decision = None
        if self.views is not None:
            await self.views.close()
        await self.engine.close()

    async def close_store(self) -> None:
        """Release the store after the job runtime has quiesced its workflow jobs."""
        await self.engine.close_store()


def build_workflow_runtime(
    script_runtime: ScriptRuntimeLifecycle,
    *,
    journal_provider: Callable[[], EventJournalStore],
    reply_open: Callable[[str, str, str], Awaitable[bool]] | None = None,
) -> WorkflowRuntimeLifecycle:
    """Construct the workflow store, beside the script store, and the engine on the script runtime's manager and broker."""
    store = open_workflow_run_store(script_runtime.runtime_paths, config=script_runtime.config_provider())

    async def load_job_adapter_field(job_id: str, key: str) -> object:
        return await journal_provider().load_tool_job_adapter_field(job_id, key)

    engine = WorkflowEngine(
        store,
        script_runtime.manager,
        script_runtime.broker,
        runtime_paths=script_runtime.runtime_paths,
        load_job_adapter_field=load_job_adapter_field,
    )

    def client(account: str) -> nio.AsyncClient | None:
        """Return the client the bot of *account* has now, as the account's sub-agent frames are sent with."""
        bot = script_runtime.resolver.bot_provider(account)
        return None if bot is None else bot.client

    def live_frames() -> bool:
        config = script_runtime.config_provider()
        return config is not None and config.defaults.streaming.live_frames

    homeserver_url = runtime_matrix_homeserver(script_runtime.runtime_paths)
    views = RunViews(engine, client=client, homeserver_url=homeserver_url, live_frames=live_frames)
    return WorkflowRuntimeLifecycle(engine=engine, script_runtime=script_runtime, views=views, reply_open=reply_open)
