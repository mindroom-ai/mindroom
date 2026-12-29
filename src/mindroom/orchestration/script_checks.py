"""Orchestration bridge and fixed stdlib bootstrap for scheduled script_check triggers."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import time
import uuid
from dataclasses import dataclass, field
from sqlite3 import OperationalError
from typing import TYPE_CHECKING, Any, cast

import nio
from aiohttp import ClientError

from mindroom.authorization import ReplyMembershipPendingError, is_sender_allowed_for_agent_reply_in_room
from mindroom.background_tasks import run_coroutine_until_complete
from mindroom.cancellation import current_task_is_process_shutdown, request_task_cancel
from mindroom.logging_config import get_logger
from mindroom.reactive_triggers.models import ReactiveTriggerRecord, ScriptCheckCheckpoint, ScriptCheckSourceSpec
from mindroom.reactive_triggers.monty_check import (
    MontyScriptCheckError,
    MontyScriptCheckUnavailableError,
    run_monty_script_check,
)
from mindroom.reactive_triggers.script_check import (
    SCRIPT_CHECK_BOOTSTRAP_SOURCE,
    check_script_check_access,
    read_owner_joined,
    sanitize_script_check_output_excerpt,
)
from mindroom.reactive_triggers.script_check_health import classify_script_check_error_code
from mindroom.reactive_triggers.script_check_poller import ScriptCheckTickOutcome, ScriptCheckTickRunner
from mindroom.script_runs.manager import (
    ScriptRunManager,
    ScriptRunManagerError,
    ScriptRuntimeNotReadyError,
    workflow_placement,
)
from mindroom.script_runs.models import TERMINAL_SCRIPT_RUN_STATES, ScriptRunRecord, ScriptRunState
from mindroom.script_runs.reasons import (
    MAX_RUNTIME_EXCEEDED,
    OWNER_CANCELLATION,
    PROCESS_EXIT_OBSERVED,
    RUNTIME_SHUTDOWN,
)
from mindroom.script_runs.store import ScriptRunNotFoundError, ScriptRunStoreError, mint_script_capability
from mindroom.tool_system.runtime_context import with_derived_turn_restrictions
from mindroom.tool_system.worker_routing import (
    ToolExecutionIdentity,
    parse_tool_execution_identity_payload,
    serialize_tool_execution_identity,
)
from mindroom.turn_restrictions import UNATTENDED_TURN_RESTRICTIONS
from mindroom.workers.backend import WorkerStartTimeoutError, worker_startup_timeout_seconds

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from typing import Literal

    from mindroom.agent_reply_membership import AgentReplyMembershipIndex
    from mindroom.bot import AgentBot
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.script_runs.broker import ScriptCheckTickSlot, ScriptToolBroker
    from mindroom.tool_system.runtime_context import ToolRuntimeContext

__all__ = ["build_script_check_tick_runner", "script_check_launch_timeout_seconds"]

logger = get_logger(__name__)

_PREPARE_TIMEOUT_SECONDS = 15.0
_LAUNCH_TIMEOUT_SECONDS = 60.0
_RECONCILE_POLL_SECONDS = 0.25
_EXIT_GRACE_SECONDS = 2.0
_EXIT_GRACE_POLL_SECONDS = 0.05
_CLEANUP_TASK_TIMEOUT_SECONDS = 30.0
_STOP_DRAIN_TIMEOUT_SECONDS = 5.0


def script_check_launch_timeout_seconds(backend: object) -> float:
    """Return the launch watchdog budget, including startup when placed on a worker backend."""
    return _LAUNCH_TIMEOUT_SECONDS + (worker_startup_timeout_seconds(backend) or 0.0)


def _is_clean_exit(final: ScriptRunRecord | None) -> bool:
    return (
        final is not None
        and final.exit_code == 0
        and (
            final.state is ScriptRunState.EXITED
            or (final.finished_at is not None and final.cancellation_reason == PROCESS_EXIT_OBSERVED)
        )
    )


def _source_bot_ready(bot: AgentBot) -> bool:
    return bot.running and bot.accepting_work and bot.first_sync_complete


def _consume_detached_launch_exception(task: asyncio.Task[ScriptRunRecord]) -> None:
    if not task.cancelled() and (exc := task.exception()) is not None:
        run_id = task.get_name().removeprefix("script_check_launch_")
        log = logger.debug if isinstance(exc, (ScriptRunManagerError, ScriptRunStoreError)) else logger.warning
        log("script_check detached launch failed", run_id=run_id, exc_info=exc)


async def _retire_and_prune(
    manager: ScriptRunManager,
    run_id: str,
    *,
    reason: str | None,
    launch_task: asyncio.Task[ScriptRunRecord] | None = None,
) -> None:
    async def _run() -> None:
        if launch_task is not None:
            await asyncio.wait({launch_task})
        try:
            if reason is not None:
                with contextlib.suppress(ScriptRunNotFoundError):
                    await manager.revoke(run_id, reason=reason)
            final = await manager.reconcile_durable(run_id=run_id)
        except (ScriptRunManagerError, ScriptRunNotFoundError, ScriptRunStoreError):
            return
        if final.state in TERMINAL_SCRIPT_RUN_STATES and final.finished_at is not None:
            with contextlib.suppress(ScriptRunStoreError, OSError):
                await asyncio.to_thread(
                    manager.store.prune_terminal_run,
                    final.run_id,
                    finished_before=final.finished_at,
                )

    try:
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(_run(), timeout=_CLEANUP_TASK_TIMEOUT_SECONDS)
    except asyncio.CancelledError:
        if launch_task is not None:
            launch_task.cancel()
        raise


def _failed_tick(
    code: str,
    message: str | None,
    *,
    run_id: str,
    status: Literal["error", "unauthorized"] = "error",
) -> ScriptCheckTickOutcome:
    return ScriptCheckTickOutcome(status=status, run_id=run_id, error_code=code, error_message=message)


def _evaluate_outcome(
    run_id: str,
    slot: ScriptCheckTickSlot,
    final: ScriptRunRecord | None,
    *,
    timed_out: bool,
) -> ScriptCheckTickOutcome:
    # Approval evaluation failures outrank guest errors; ordinary denials still veto a successful check.
    error_code = (
        "timeout"
        if timed_out or (final is not None and final.cancellation_reason == MAX_RUNTIME_EXCEEDED)
        else "process_exited_without_result"
        if not slot.submitted
        else "approval_evaluation_failed"
        if slot.approval_evaluation_error is not None
        else (slot.tool_error_code or classify_script_check_error_code(slot.error))
        if slot.error is not None
        else "approval_required"
        if slot.approval_denied
        else "tool_denied"
        if slot.tool_denied
        else None
        if _is_clean_exit(final)
        else "nonzero_exit"
    )
    if error_code is not None:
        raw_error = slot.error
        if error_code in {"approval_required", "tool_denied"}:
            raw_error = raw_error or slot.denial_error
        elif error_code == "approval_evaluation_failed":
            raw_error = slot.approval_evaluation_error
        elif error_code == "timeout":
            raw_error = raw_error or "Script check exceeded its time limit."
        elif error_code in {"process_exited_without_result", "nonzero_exit"} and final is not None:
            # Nonzero exits may record an exact copy of the worker output as the error.
            distinct_error = final.error if final.error and final.error != final.output else None
            raw_error = raw_error or distinct_error or sanitize_script_check_output_excerpt(final.output)
        return _failed_tick(error_code, raw_error, run_id=run_id)
    return ScriptCheckTickOutcome(
        status="ok",
        run_id=run_id,
        result=slot.result,
        state=cast("dict[str, Any]", slot.state) if slot.state_changed and slot.state is not None else None,
    )


async def _poll_exit(
    manager: ScriptRunManager,
    run_id: str,
    *,
    deadline: float,
    poll_interval: float,
    done_event: asyncio.Event | None = None,
) -> ScriptRunRecord | None:
    while (remaining := deadline - time.monotonic()) > 0:
        if done_event is not None:
            if done_event.is_set():
                return None
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(done_event.wait(), timeout=min(poll_interval, remaining))
            if done_event.is_set() or (remaining := deadline - time.monotonic()) <= 0:
                return None
        observed: ScriptRunRecord | None = None
        with contextlib.suppress(ScriptRunManagerError, TimeoutError):
            observed = await asyncio.wait_for(manager.observe_process_exit(run_id), timeout=remaining)
        if observed is not None:
            return observed
        if done_event is None and (remaining := deadline - time.monotonic()) > 0:
            await asyncio.sleep(min(poll_interval, remaining))
    return None


@dataclass(slots=True)
class _ScriptCheckRunner:
    runtime_paths: RuntimePaths
    bots: Callable[[], Mapping[str, AgentBot]]
    memberships: AgentReplyMembershipIndex
    manager_provider: Callable[[], ScriptRunManager | None]
    broker: ScriptToolBroker
    _cleanup_tasks: set[asyncio.Task[object]] = field(default_factory=set, init=False, repr=False)

    def _schedule_cleanup(
        self,
        manager: ScriptRunManager,
        run_id: str,
        *,
        reason: str | None = None,
        launch_task: asyncio.Task[ScriptRunRecord] | None = None,
    ) -> None:
        task: asyncio.Task[object] = asyncio.create_task(
            _retire_and_prune(manager, run_id, reason=reason, launch_task=launch_task),
            name=f"script_check_cleanup_{run_id}",
        )
        self._cleanup_tasks.add(task)
        task.add_done_callback(self._cleanup_tasks.discard)

    async def _revoke_and_cleanup(
        self,
        manager: ScriptRunManager,
        run_id: str,
        *,
        reason: str,
        launch_task: asyncio.Task[ScriptRunRecord] | None = None,
    ) -> None:
        # The launch can outlive the tick, even if its retirement task never starts.
        if launch_task is not None:
            launch_task.add_done_callback(_consume_detached_launch_exception)
        if current_task_is_process_shutdown():
            # Interrupt the launch request, but leave process and broker cleanup to ScriptRuntimeLifecycle.
            if launch_task is not None:
                request_task_cancel(launch_task, process_shutdown=True)
            return
        with contextlib.suppress(ScriptRunNotFoundError, ScriptRunStoreError):
            await asyncio.to_thread(manager.request_revocation, run_id, reason=reason)
        with contextlib.suppress(Exception):
            await self.broker.cancel_run(run_id)
        if launch_task is not None:
            launch_task.cancel()
        self._schedule_cleanup(manager, run_id, reason=reason, launch_task=launch_task)

    async def stop(self, *, drain_cleanup: bool = True) -> None:
        """Drain cleanup, or cancel it so process shutdown can reconcile the script runs itself."""
        if not (tasks := set(self._cleanup_tasks)):
            return
        if drain_cleanup:
            _, tasks = await asyncio.wait(tasks, timeout=_STOP_DRAIN_TIMEOUT_SECONDS)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    @staticmethod
    def _parse_identity(
        rule: ReactiveTriggerRecord,
        source_spec: ScriptCheckSourceSpec,
        checkpoint: ScriptCheckCheckpoint,
    ) -> ToolExecutionIdentity | ScriptCheckTickOutcome:
        try:
            identity = parse_tool_execution_identity_payload(
                cast("Mapping[str, Any]", checkpoint.identity_json),
                error_prefix="script_check execution_identity",
            )
        except (TypeError, ValueError):
            return ScriptCheckTickOutcome(status="unauthorized", error_code="invalid_identity")
        if (
            identity.channel != "matrix"
            or identity.agent_name != source_spec.agent
            or identity.recipient != source_spec.agent
            or identity.requester_id != rule.owner_user_id
            or identity.room_id != source_spec.room_id
            or identity.session_id is None
        ):
            return ScriptCheckTickOutcome(status="unauthorized", error_code="identity_mismatch")
        return identity

    @staticmethod
    def _rebuild_context(
        rule: ReactiveTriggerRecord,
        identity: ToolExecutionIdentity,
        agent_bot: AgentBot,
        run_id: str,
    ) -> ToolRuntimeContext | ScriptCheckTickOutcome:
        context = agent_bot.tool_runtime_support.context_for_identity(
            identity,
            correlation_id=f"script-check:{rule.trigger_id}:{run_id}",
        )
        if context is None:
            return ScriptCheckTickOutcome(status="deferred", error_code="runtime_unavailable")
        if context.execution_identity.resolved_thread_id != identity.resolved_thread_id:
            return ScriptCheckTickOutcome(status="unauthorized", error_code="identity_mismatch")
        return with_derived_turn_restrictions(context, UNATTENDED_TURN_RESTRICTIONS)

    def _source_bot_current(self, bot: AgentBot, config: Config) -> bool:
        return self.bots().get(bot.agent_name) is bot and bot.config is config and _source_bot_ready(bot)

    async def _check_room_access(
        self,
        rule: ReactiveTriggerRecord,
        source_spec: ScriptCheckSourceSpec,
        agent_bot: AgentBot,
        config: Config,
    ) -> ScriptCheckTickOutcome | None:
        room_id = source_spec.room_id
        client = agent_bot.client
        sliding = config.matrix_sync.mode == "sliding"
        # A restored Sliding room is not a current observation, even if nio reports it ready.
        if (
            client is None
            or (observed_room := client.rooms.get(room_id)) is None
            or (sliding and not await agent_bot.has_initial_room_state(room_id))
        ):
            if (
                client is not None
                and sliding
                and await agent_bot.is_room_retained(room_id)
                and room_id in (await agent_bot.current_joined_room_ids() or ())
                and (room_id not in client.rooms or not await agent_bot.has_initial_room_state(room_id))
                and self._source_bot_current(agent_bot, config)
                and agent_bot.client is client
            ):
                await agent_bot.ensure_sliding_room_subscription(room_id)
            return ScriptCheckTickOutcome(status="deferred", error_code="source_room_state_unreadable")
        if not await agent_bot.is_room_retained(room_id):
            return ScriptCheckTickOutcome(status="deferred", error_code="source_room_retention_unconfirmed")
        joined = await read_owner_joined(
            client,
            room_id,
            owner_user_id=rule.owner_user_id,
            config=config,
            runtime_paths=self.runtime_paths,
        )
        if (
            joined is None
            or (sliding and not await agent_bot.has_initial_room_state(room_id))
            or agent_bot.client is not client
            or client.rooms.get(room_id) is not observed_room
        ):
            return ScriptCheckTickOutcome(status="deferred", error_code="source_room_state_unreadable")
        if not joined:
            return ScriptCheckTickOutcome(status="unauthorized", error_code="source_room_not_joined")
        try:
            allowed = is_sender_allowed_for_agent_reply_in_room(
                rule.owner_user_id,
                source_spec.agent,
                config,
                room_id,
                self.runtime_paths,
                self.memberships,
                require_resolved_membership=True,
                observed_room=observed_room,
            )
        except ReplyMembershipPendingError:
            return ScriptCheckTickOutcome(status="deferred", error_code="runtime_unavailable")
        return None if allowed else ScriptCheckTickOutcome(status="unauthorized", error_code="owner_not_authorized")

    async def _prepare(
        self,
        rule: ReactiveTriggerRecord,
        checkpoint: ScriptCheckCheckpoint,
        config: Config,
        run_id: str,
    ) -> tuple[ScriptRunManager, ToolRuntimeContext, ScriptCheckSourceSpec] | ScriptCheckTickOutcome:
        if not isinstance(rule.source, ScriptCheckSourceSpec):
            return ScriptCheckTickOutcome(status="error", error_code="invalid_source_spec")
        source_spec = rule.source
        parsed = self._parse_identity(rule, source_spec, checkpoint)
        if isinstance(parsed, ScriptCheckTickOutcome):
            return parsed
        if failure := check_script_check_access(
            config,
            self.runtime_paths,
            source_spec.agent,
            owner_user_id=rule.owner_user_id,
            require_placement=source_spec.requires_placement,
        ):
            return _failed_tick(failure.code, failure.message, run_id=run_id, status="unauthorized")
        manager, agent_bot = self.manager_provider(), self.bots().get(source_spec.agent)
        if manager is None or agent_bot is None or agent_bot.client is None or not _source_bot_ready(agent_bot):
            return ScriptCheckTickOutcome(status="deferred", error_code="runtime_unavailable")
        try:
            room_err = await self._check_room_access(rule, source_spec, agent_bot, config)
        except (TimeoutError, ClientError, nio.LocalProtocolError, OperationalError):
            # Transient room I/O before launch is not a script failure.
            room_err = ScriptCheckTickOutcome(status="deferred", error_code="source_room_state_unreadable")
        if not self._source_bot_current(agent_bot, config):
            room_err = ScriptCheckTickOutcome(status="deferred", error_code="runtime_unavailable")
        if room_err is not None:
            return room_err
        rebuilt = self._rebuild_context(rule, parsed, agent_bot, run_id)
        return rebuilt if isinstance(rebuilt, ScriptCheckTickOutcome) else (manager, rebuilt, source_spec)

    async def _run_monty_tick(
        self,
        manager: ScriptRunManager,
        run: ScriptRunRecord,
        slot: ScriptCheckTickSlot,
    ) -> ScriptCheckTickOutcome:
        run_id = run.run_id
        if hashlib.sha256(slot.source.encode("utf-8")).hexdigest() != run.source_digest:
            return _failed_tick("script_error", "script_check source digest mismatch.", run_id=run_id)
        try:
            await manager.create_in_process_run(run)
        except ScriptRuntimeNotReadyError:
            return ScriptCheckTickOutcome(status="deferred", run_id=run_id, error_code="runtime_unavailable")
        except ScriptRunManagerError as exc:
            return _failed_tick("launch_failed", str(exc), run_id=run_id)
        except asyncio.CancelledError:
            # The admitted write may have committed before propagating cancellation.
            self._schedule_cleanup(manager, run_id, reason=OWNER_CANCELLATION)
            raise
        try:
            try:
                output = await run_monty_script_check(run, slot.source, slot.initial_state, self.broker)
            except MontyScriptCheckUnavailableError as exc:
                return _failed_tick("monty_unavailable", str(exc), run_id=run_id)
            except MontyScriptCheckError as exc:
                slot.error = str(exc)
                slot.tool_error_code = exc.tool_error_code
            else:
                slot.result = output["result"]
                slot.state = cast("dict[str, object]", output["state"])
                slot.state_changed = output["state_changed"] is True
            slot.submitted = True
            # Finish saving the observed exit before cancellation can schedule retirement.
            final = await run_coroutine_until_complete(
                asyncio.to_thread(
                    manager.store.record_process_exit,
                    run_id,
                    exit_code=0 if slot.error is None else 1,
                    error=None,
                    output="",
                    cancellation_reason=PROCESS_EXIT_OBSERVED,
                ),
            )
            return _evaluate_outcome(run_id, slot, final, timed_out=False)
        except TimeoutError:
            return _evaluate_outcome(run_id, slot, None, timed_out=True)
        finally:
            # Revocation also cancels any broker call still running after the guest timeout or cancellation.
            # For a recorded exit, reconciliation preserves the observed result instead.
            self._schedule_cleanup(manager, run_id, reason=OWNER_CANCELLATION)

    async def _launch_tick(
        self,
        manager: ScriptRunManager,
        context: ToolRuntimeContext,
        rule: ReactiveTriggerRecord,
        run_id: str,
        *,
        timeout_seconds: int,
    ) -> ScriptCheckTickOutcome | None:
        backend = manager.worker_backend
        if backend is not None and workflow_placement(context.config, context.runtime_paths) != "worker":
            backend = None
        launch_timeout = script_check_launch_timeout_seconds(backend)
        # The process manager persists the rebuilt context's derived restrictions.
        launch_task: asyncio.Task[ScriptRunRecord] = asyncio.create_task(
            manager.run(
                context,
                source=SCRIPT_CHECK_BOOTSTRAP_SOURCE,
                run_id=run_id,
                script_check_rule_uid=rule.rule_uid,
                max_runtime_seconds=timeout_seconds,
            ),
            name=f"script_check_launch_{run_id}",
        )
        try:
            done, _ = await asyncio.wait({launch_task}, timeout=launch_timeout)
        except asyncio.CancelledError:
            await self._revoke_and_cleanup(manager, run_id, reason=RUNTIME_SHUTDOWN, launch_task=launch_task)
            raise
        if not done:
            await self._revoke_and_cleanup(manager, run_id, reason=MAX_RUNTIME_EXCEEDED, launch_task=launch_task)
            return _failed_tick("launch_timeout", "Script check worker launch timed out.", run_id=run_id)
        try:
            await launch_task
        except ScriptRuntimeNotReadyError:
            return ScriptCheckTickOutcome(status="deferred", run_id=run_id, error_code="runtime_unavailable")
        except ScriptRunManagerError as exc:
            await self._revoke_and_cleanup(manager, run_id, reason=OWNER_CANCELLATION)
            code = "launch_timeout" if isinstance(exc.__cause__, WorkerStartTimeoutError) else "launch_failed"
            return _failed_tick(code, str(exc), run_id=run_id)
        return None

    async def _wait_for_tick(
        self,
        manager: ScriptRunManager,
        run_id: str,
        slot: ScriptCheckTickSlot,
        *,
        deadline: float,
    ) -> tuple[ScriptRunRecord | None, bool]:
        observed = await _poll_exit(
            manager,
            run_id,
            deadline=deadline,
            poll_interval=_RECONCILE_POLL_SECONDS,
            done_event=slot.done,
        )
        if slot.done.is_set():
            grace = time.monotonic() + _EXIT_GRACE_SECONDS
            observed = await _poll_exit(manager, run_id, deadline=grace, poll_interval=_EXIT_GRACE_POLL_SECONDS)
        if observed is not None:
            self._schedule_cleanup(manager, run_id)
            return observed, False
        await self._revoke_and_cleanup(manager, run_id, reason=MAX_RUNTIME_EXCEEDED)
        return None, True

    async def __call__(
        self,
        rule: ReactiveTriggerRecord,
        checkpoint: ScriptCheckCheckpoint,
        config: Config,
        _now: float,
    ) -> ScriptCheckTickOutcome:
        run_id = f"script-{uuid.uuid4().hex}"
        timeout_seconds = config.triggers.script_check_timeout_seconds
        prepare_timeout_seconds = min(_PREPARE_TIMEOUT_SECONDS, float(timeout_seconds))
        try:
            prepared = await asyncio.wait_for(
                self._prepare(rule, checkpoint, config, run_id),
                timeout=prepare_timeout_seconds,
            )
        except TimeoutError:
            logger.warning(
                "script_check preparation timed out",
                trigger_id=rule.trigger_id,
                run_id=run_id,
                timeout_seconds=prepare_timeout_seconds,
            )
            return ScriptCheckTickOutcome(
                status="deferred",
                run_id=run_id,
                error_code="prepare_timeout",
                error_message="Script check preparation timed out.",
            )
        if isinstance(prepared, ScriptCheckTickOutcome):
            return prepared
        manager, context, source_spec = prepared
        with self.broker.check_tick(
            run_id,
            source=checkpoint.source_utf8,
            source_digest=source_spec.source_digest,
            initial_state=dict(checkpoint.state),
        ) as slot:
            if source_spec.runtime == "monty":
                return await self._run_monty_tick(
                    manager,
                    ScriptRunRecord(
                        run_id=run_id,
                        agent_name=context.agent_name,
                        owner_user_id=context.requester_id,
                        room_id=context.room_id,
                        thread_root_event_id=context.resolved_thread_id,
                        execution_identity=serialize_tool_execution_identity(context.execution_identity),
                        source_digest=source_spec.source_digest,
                        grants=(),
                        token_hash=mint_script_capability()[1],
                        script_check_rule_uid=rule.rule_uid,
                        max_runtime_seconds=timeout_seconds,
                        runtime="monty",
                        turn_restrictions=context.turn_restrictions,
                    ),
                    slot,
                )
            if launch_err := await self._launch_tick(manager, context, rule, run_id, timeout_seconds=timeout_seconds):
                return launch_err
            try:
                exec_deadline = time.monotonic() + float(timeout_seconds)
                final, timed_out = await self._wait_for_tick(manager, run_id, slot, deadline=exec_deadline)
            except asyncio.CancelledError:
                await self._revoke_and_cleanup(manager, run_id, reason=RUNTIME_SHUTDOWN)
                raise
        return _evaluate_outcome(run_id, slot, final, timed_out=timed_out)


def build_script_check_tick_runner(
    *,
    runtime_paths: RuntimePaths,
    bots: Callable[[], Mapping[str, AgentBot]],
    memberships: AgentReplyMembershipIndex,
    manager_provider: Callable[[], ScriptRunManager | None],
    broker: ScriptToolBroker,
) -> ScriptCheckTickRunner:
    """Build the orchestration tick runner bridging ScriptCheckPoller into ScriptRunManager."""
    return _ScriptCheckRunner(
        runtime_paths=runtime_paths,
        bots=bots,
        memberships=memberships,
        manager_provider=manager_provider,
        broker=broker,
    )
