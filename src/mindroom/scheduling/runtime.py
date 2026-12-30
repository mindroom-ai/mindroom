"""The one owner of scheduled-task runners: which bot runs each task, and when its runner may use that bot.

Each task has one owner bot, decided once when the task is saved and stored
with it, so every bot that restores a room agrees on it. A runner holds no
Matrix client: each Matrix operation borrows the owner's live bot, so a runner
waits through its owner's restarts and never uses a client that a stop closed.
"""

from __future__ import annotations

import asyncio
import sys
import weakref
from contextlib import asynccontextmanager, contextmanager, nullcontext
from contextvars import Context
from dataclasses import dataclass, field
from datetime import UTC, datetime
from sqlite3 import OperationalError
from typing import TYPE_CHECKING

import nio
from aiohttp import ClientError

from mindroom.approval import manager as approval_manager
from mindroom.authorization import discover_responders_from_cached_room
from mindroom.constants import ROUTER_AGENT_NAME
from mindroom.entity_resolution import entity_identity_registry, owner_matrix_id
from mindroom.event_journal.identity import agent_of_principal, journal_principal_id, matrix_user_of_principal
from mindroom.event_journal.models import EventKind
from mindroom.failure_text import failure_text
from mindroom.legacy_thread_tags import prepare_thread_tag_upgrade
from mindroom.logging_config import bound_log_context, get_logger
from mindroom.matrix.mentions import parse_mentions_in_text
from mindroom.matrix.room_membership import cached_joined_member_ids
from mindroom.matrix_content_keys import (
    SCHEDULED_SLOT_EVENT_TYPE,
    SCHEDULED_TASK_EVENT_TYPE,
    SCHEDULED_TASK_EVENT_TYPES,
)
from mindroom.matrix_filtered_state import read_filtered_room_state
from mindroom.message_target import MessageTarget
from mindroom.requester_identity import equivalent_requester_ids
from mindroom.room_steward import room_steward, room_steward_from_state
from mindroom.runtime_shutdown import SYNC_SHUTDOWN_PREPARATION_TIMEOUT_SECONDS
from mindroom.scheduling import executor as scheduling_executor
from mindroom.scheduling.errors import ScheduledTaskStateReadError, ScheduledTaskStorageError, SchedulingError
from mindroom.scheduling.legacy_schedules import upgrade_scheduled_task
from mindroom.scheduling.ownership import legacy_router_task_candidates, room_from_state
from mindroom.scheduling.recurring_schedule import (
    RecurringCheckpointUnavailableError,
    complete_recurring_occurrence,
    plan_recurring_occurrence,
)
from mindroom.scheduling.slots import migrated_slot_id, schedule_address
from mindroom.scheduling.tasks import (
    SCHEDULE_CANCELLED_REASON,
    get_scheduled_task,
    persist_scheduled_task_state,
    scheduled_call_workflow_digest,
    scheduled_cron_timezone,
    scheduled_task_state_lock,
    task_records,
    withdraw_scheduled_call,
)
from mindroom.thread_utils import analyze_message_mentions

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Collection, Coroutine, Iterator, Mapping
    from typing import Literal

    from mindroom.bot import AgentBot
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.entity_resolution import EntityIdentityRegistry
    from mindroom.event_journal.journal_rows import QueuedScheduledWake
    from mindroom.event_journal.models import RoomMembershipPosition
    from mindroom.event_journal.scheduled_approvals import ScheduledApprovalArmState
    from mindroom.event_journal.store import EventJournalStore
    from mindroom.hooks.registry import HookRegistryLifetime
    from mindroom.scheduling.recurring_schedule import RecurringOccurrence
    from mindroom.scheduling.tasks import ScheduledTaskRecord, ScheduledWorkflow

__all__ = ["ScheduledTaskRuntime"]

logger = get_logger(__name__)


# How often a runner checks whether its owner runs again.
_OWNER_POLL_INTERVAL_SECONDS = 1.0
# How long a one-time task's final status write is retried, which covers a restart of the bot it goes through.
_STATUS_WRITE_RETRY_SECONDS = 180.0
# How often a running task re-reads its persisted state for edits and cancellations.
_TASK_STATE_POLL_INTERVAL_SECONDS = 30
# A missed one-time task older than this is marked failed instead of run when its room is restored.
_MISSED_TASK_MAX_AGE_SECONDS = 86400
# Reason shown on a scheduled tool call's approval card when its trigger never went out.
_SCHEDULE_UNSENT_REASON = "Scheduled task did not run."
_OWNER_REMOVED_REASON = "Schedule failed because its agent was removed."
_RESTORE_IO_ERRORS = (ClientError, OSError, nio.LocalProtocolError)


def _journal_operational_errors() -> tuple[type[Exception], ...]:
    # PostgreSQL's optional driver is already loaded if the bound store raised one of its errors.
    if "psycopg" in sys.modules:
        from psycopg import OperationalError as PostgresOperationalError  # noqa: PLC0415

        return (OperationalError, PostgresOperationalError)
    return (OperationalError,)


def _ancient(workflow: ScheduledWorkflow) -> bool:
    return (
        workflow.schedule_type == "once"
        and workflow.execute_at is not None
        and (datetime.now(UTC) - workflow.execute_at).total_seconds() > _MISSED_TASK_MAX_AGE_SECONDS
    )


@dataclass
class ScheduledTaskRuntime:
    """Own every scheduled-task runner in the process and gate each runner's use of its owner bot."""

    runtime_paths: RuntimePaths
    config_provider: Callable[[], Config]
    bots: Callable[[], Mapping[str, AgentBot]]
    # The hook registry schedule:fired hooks run under; runners outlive their owners' restarts, so it ends with this
    # runtime's stop rather than with any bot generation.
    hooks: HookRegistryLifetime
    event_journal: Callable[[], EventJournalStore] | None = None
    _runners: dict[str, tuple[_TaskRunner, asyncio.Task[None]]] = field(default_factory=dict, init=False)
    _recoveries: dict[asyncio.Task[None], AgentBot] = field(default_factory=dict, init=False)
    # Bots that are stopping; a replacement bot is a new object and is never fenced.
    _fenced: weakref.WeakSet[AgentBot] = field(default_factory=weakref.WeakSet, init=False)
    _in_flight: dict[AgentBot, int] = field(default_factory=dict, init=False)
    _operation_ended: asyncio.Event = field(default_factory=asyncio.Event, init=False)
    _stopping: bool = field(default=False, init=False)

    def _paired_runner(
        self,
        room_id: str,
        task_id: str,
        legacy_id: str | None,
    ) -> tuple[_TaskRunner, asyncio.Task[None]] | None:
        if legacy_id is None and schedule_address(task_id)[0] != SCHEDULED_TASK_EVENT_TYPE:
            return None
        pair = self._runners.get(legacy_id or migrated_slot_id(room_id, task_id))
        if pair is not None and (pair[0].room_id, pair[0].execution_id) == (room_id, legacy_id or task_id):
            return pair
        return None

    def _start_runner(
        self,
        owner: str,
        task_id: str,
        workflow: ScheduledWorkflow,
        *,
        handoff: bool = False,
        legacy_id: str | None = None,
        source_owner: str | None = None,
    ) -> bool:
        """Start one runner; a ready router heir may replace one that never borrowed its bot."""
        if self._stopping or not workflow.room_id:
            return False
        paired = self._paired_runner(workflow.room_id, task_id, legacy_id)
        if paired is not None and not paired[1].done():
            return False
        running = self._runners.get(task_id)
        if running is not None and not running[1].done():
            waiting, ready = self._ready_bot(running[0].owner) is None, self._ready_bot(owner) is not None
            same_task = handoff and running[0].room_id == workflow.room_id
            if running[0].owner == owner or running[0].used_owner or not (same_task and waiting and ready):
                logger.debug("Scheduled task already running; skipping duplicate start", task_id=task_id)
                return False
            running[1].cancel()
        runner = _TaskRunner(self, owner, workflow.room_id, task_id, legacy_id, source_owner)
        run = runner.run_once(workflow) if workflow.schedule_type == "once" else runner.run_cron(workflow)
        # A schedule outlives the tool call that creates it, and a turn's contextvars hold its Agent and tools.
        self._runners[task_id] = (runner, asyncio.create_task(run, name=f"scheduled_task_{task_id}", context=Context()))
        return True

    def start_new_task(self, task_id: str, workflow: ScheduledWorkflow, *, owner_id: str) -> None:
        """Start a just-saved task's runner under the owner stored with it."""
        owner = entity_identity_registry(self.config_provider(), self.runtime_paths).current_entity_name_for_user_id(
            owner_id,
        )
        if owner is None:
            logger.error("scheduled_task_owner_unconfigured", task_id=task_id, owner_id=owner_id)
            return
        self._start_runner(owner, task_id, workflow)

    def cancel_runner(self, room_id: str, task_id: str, legacy_id: str | None) -> None:
        """Cancel the runner of this exact generation, even when it started at the other address."""
        running = self._paired_runner(room_id, task_id, legacy_id) or self._runners.get(task_id)
        if running is not None and running[0].room_id == room_id:
            self._runners.pop(running[0].task_id)
            running[1].cancel()

    def queue_room_recovery(self, bot: AgentBot, rooms: Collection[str], *, epoch: int | None = None) -> None:
        """Recover schedules off setup and ingestion, from cleanup's kept rooms or an exact reported join."""
        if not rooms or self._stopping or bot in self._fenced or not bot.accepting_work:
            return

        async def recover() -> None:
            for room_id in sorted(rooms):
                await self._restore(bot, room_id, detached=True, epoch=epoch)

        self._queue_recovery(bot, recover(), "schedule_recovery")

    def _queue_recovery(self, bot: AgentBot, work: Coroutine[object, object, None], name: str) -> None:
        task = bot.create_owned_task(work, name=f"{name}:{bot.agent_name}")
        self._recoveries[task] = bot
        task.add_done_callback(self._recoveries.pop)

    # LEGACY_COMPAT: Aggregate thread tag state (format and last release in legacy_thread_tags.py).
    # Handling: Reuse room recovery's cancellation, without adding tag state to schedule reads.
    # Coverage: tests/test_legacy_thread_tags.py.
    def queue_thread_tag_upgrade(
        self,
        bot: AgentBot,
        room_id: str,
        *,
        snapshot: nio.RoomGetStateResponse | None = None,
        admitted: Callable[[], Awaitable[bool]] | None = None,
    ) -> None:
        """Queue legacy tag recovery independently of trigger restoration."""
        client = bot.client
        if client is None or self._stopping or bot in self._fenced or not bot.accepting_work:
            return

        async def still_admitted() -> bool:
            if admitted is not None:
                return await admitted() and bot.client is client
            position = await bot.journal_principal().ingestion_membership_position(room_id)
            return bot.client is client and await self._current_recovery(bot, position, None)

        work = prepare_thread_tag_upgrade(
            client,
            room_id,
            self.config_provider,
            self.runtime_paths,
            still_admitted,
            watched_tags=bot.orchestrator.reactive_triggers.watched_thread_tags,
            snapshot=snapshot,
        )
        if work is not None:
            self._queue_recovery(bot, work, "legacy_thread_tag_upgrade")

    async def _current_recovery(
        self,
        bot: AgentBot,
        position: RoomMembershipPosition | None,
        epoch: int | None,
        *,
        request_rejoin: str | None = None,
    ) -> bool:
        if not bot.running or not bot.accepting_work or bot in self._fenced or self._stopping:
            return False
        # Only a room positively kept by cleanup can be recovered without a journal position.
        if position is None:
            return epoch is None
        if request_rejoin is not None and epoch is None and position.membership == "leave":
            await bot.ensure_kept_sliding_room_subscription(request_rejoin)
        return position.membership == "join" and (epoch is None or position.membership_epoch == epoch)

    async def restore_room(
        self,
        bot: AgentBot,
        room_id: str,
        *,
        on_full_state: Callable[[nio.RoomGetStateResponse], None] | None = None,
    ) -> int:
        """Restore after a validated join, sharing the snapshot if the state read fell back to full state."""
        return await self._restore(bot, room_id, on_full_state=on_full_state)

    async def _restore(  # noqa: C901
        self,
        bot: AgentBot,
        room_id: str,
        *,
        detached: bool = False,
        epoch: int | None = None,
        on_full_state: Callable[[nio.RoomGetStateResponse], None] | None = None,
    ) -> int:
        client = bot.client
        if self._stopping or client is None or bot in self._fenced:
            return 0
        try:
            with self._tracked(bot):
                principal = bot.journal_principal() if detached else None
                if principal is not None:
                    position = await principal.ingestion_membership_position(room_id)
                    if not await self._current_recovery(bot, position, epoch, request_rejoin=room_id):
                        return 0
                    if position is not None:
                        epoch = position.membership_epoch
                response = await read_filtered_room_state(
                    client,
                    room_id,
                    (
                        "m.room.create",
                        "m.room.member",
                        "m.room.power_levels",
                        "m.room.encryption",
                        *SCHEDULED_TASK_EVENT_TYPES,
                    ),
                )
                if not isinstance(response, nio.RoomGetStateResponse):
                    logger.warning("scheduled_task_room_state_unread", room_id=room_id, error=str(response))
                    return 0
                if principal is not None and not await self._current_recovery(
                    bot,
                    await principal.ingestion_membership_position(room_id),
                    epoch,
                ):
                    return 0

                async def admits_upgrade() -> bool:
                    try:
                        if detached and not await bot.is_room_retained(room_id):
                            return False
                    except _RESTORE_IO_ERRORS:
                        logger.warning("schedule_upgrade_admission_failed", room_id=room_id, exc_info=True)
                        return False
                    position = await principal.ingestion_membership_position(room_id) if principal is not None else None
                    return await self._current_recovery(bot, position, epoch)

                restored = await self._restore_tasks(bot, client, room_id, response, admits_upgrade)
                # The strict reader marks its response; a full-state fallback already includes tags.
                snapshot = None if getattr(response, "is_strict_filtered_state", False) is True else response
                if bot.client is client:
                    if detached:
                        self.queue_thread_tag_upgrade(bot, room_id, snapshot=snapshot, admitted=admits_upgrade)
                    elif snapshot is not None and on_full_state is not None:
                        on_full_state(snapshot)
        except Exception:
            logger.exception("scheduled_task_restore_failed", agent=bot.agent_name, room_id=room_id)
            return 0
        if restored > 0:
            logger.info("restored_scheduled_tasks", agent=bot.agent_name, room_id=room_id, restored_task_count=restored)
        return restored

    async def _restore_tasks(
        self,
        bot: AgentBot,
        client: nio.AsyncClient,
        room_id: str,
        response: nio.RoomGetStateResponse,
        admitted: Callable[[], Awaitable[bool]],
    ) -> int:
        tasks = task_records(room_id, response, self.runtime_paths, include_claimed_sources=True)
        if not tasks:
            return 0
        registry = entity_identity_registry(self.config_provider(), self.runtime_paths)
        room = room_from_state(room_id, client.user_id, response.events)
        restored = 0
        for task in tasks:
            try:
                restored += await self._restore_task(bot, client, room, task, registry, admitted)
            except Exception:
                logger.warning("schedule_restore_task_failed", room_id=room_id, task_id=task.task_id, exc_info=True)
        return restored

    async def _restore_task(  # noqa: C901, PLR0911
        self,
        bot: AgentBot,
        client: nio.AsyncClient,
        room: nio.MatrixRoom,
        snapshot: ScheduledTaskRecord,
        registry: EntityIdentityRegistry,
        admitted: Callable[[], Awaitable[bool]],
    ) -> bool:
        room_id, task_id = snapshot.room_id, snapshot.task_id
        legacy = schedule_address(task_id)[0] == SCHEDULED_TASK_EVENT_TYPE
        ancient = not legacy and _ancient(snapshot.workflow)
        task = snapshot
        async with scheduled_task_state_lock(client, room_id, task_id) if legacy or ancient else nullcontext():
            if legacy:
                router = owner_matrix_id(self.runtime_paths)
                started = False
                executor: AgentBot | None = None

                async def adopt_source(current: ScheduledTaskRecord) -> str | None:
                    nonlocal started, executor
                    handoff = current.owner_id == router
                    owner = registry.current_entity_name_for_user_id(current.owner_id or "")
                    candidate = (
                        await self._router_heir(bot, room, current, registry)
                        if handoff
                        else await self._retained_executor(owner, room, bot)
                    )
                    if candidate is None or not await admitted():
                        return None
                    if not self._live_executor(candidate) or candidate in self._fenced:
                        return None
                    executor = candidate
                    assert executor.client is not None
                    # The source is authoritative now. Removal must see its runner even if publication is cancelled.
                    if _ancient(current.workflow):
                        return executor.client.user_id
                    started = self._restore_runner(executor.agent_name, current, handoff=handoff)
                    # An unsynced router heir is provisional: a later room read may elect a ready replacement.
                    if handoff and self._ready_bot(executor.agent_name) is not executor:
                        return None
                    return executor.client.user_id if started else None

                running = self._runners.get(task_id)
                with self.lend_client(room_id, client, snapshot=room) as writer:
                    current = await upgrade_scheduled_task(
                        client,
                        snapshot,
                        self.runtime_paths,
                        adopt_source=adopt_source,
                        writer=writer,
                        publish=running is None or running[1].done() or running[0].room_id != room_id,
                        admitted=admitted,
                    )
                if started or current is None or current.status != "pending":
                    return started
                task = current
                if executor is not None and _ancient(task.workflow):
                    if task.task_id == task_id:
                        # An unobserved PUT can already have moved the task. Fail only freshly verified current state.
                        latest = await get_scheduled_task(client, room_id, task_id, self.runtime_paths)
                        if latest is None or latest.status != "pending":
                            return False
                        if not _same_task_version(task, latest) or not await admitted():
                            return False
                        task = latest
                    await self._fail_ancient(client, room, task)
                    return False
            elif ancient:
                current = await _get_pending_task_record(client, room_id, task_id, self.runtime_paths)
                if current is None:
                    return False
                task = current

            owner_id = task.owner_id or ""
            owner = registry.current_entity_name_for_user_id(owner_id)
            if owner is not None:
                if legacy and task.task_id == task_id:
                    return False  # Only adopt_source can start an unclaimed legacy task.
                if owner != bot.agent_name and (not legacy or await self._retained_executor(owner, room) is None):
                    return False
                if (ancient or legacy) and _ancient(task.workflow):
                    await self._fail_ancient(client, room, task)
                    return False
                return self._restore_runner(owner, task)

        await self._fail_owner_removed_task(
            bot,
            room_id,
            task.task_id,
            owner_id,
            admitted=admitted if legacy else None,
            snapshot=room,
        )
        return False

    def _restore_runner(self, owner: str, task: ScheduledTaskRecord, *, handoff: bool = False) -> bool:
        workflow = task.workflow
        if not (workflow.execute_at if workflow.schedule_type == "once" else workflow.cron_schedule):
            logger.warning("skipping_incomplete_scheduled_task", task_id=task.task_id)
            return False
        if workflow.execute_at is not None and workflow.execute_at <= datetime.now(UTC):
            logger.warning("Restored missed one-time task", task_id=task.task_id)
        return self._start_runner(
            owner,
            task.task_id,
            workflow,
            handoff=handoff,
            legacy_id=task.legacy_id,
            source_owner=task.owner_id if schedule_address(task.task_id)[0] == SCHEDULED_TASK_EVENT_TYPE else None,
        )

    async def _fail_ancient(self, client: nio.AsyncClient, room: nio.MatrixRoom, task: ScheduledTaskRecord) -> None:
        room_id, task_id = task.room_id, task.task_id
        running = self._runners.get(task_id) or self._paired_runner(room_id, task_id, task.legacy_id)
        logger.warning("Skipping ancient missed task", task_id=task_id)
        if running is None or running[1].done() or running[0].room_id != room_id:
            with self.lend_client(room_id, client, snapshot=room) as writer:
                if writer is not None:
                    await _save_task_status(client, task, "failed", writers=self, writer=writer)

    async def _router_heir(
        self,
        bot: AgentBot,
        room: nio.MatrixRoom,
        task: ScheduledTaskRecord,
        registry: EntityIdentityRegistry,
    ) -> AgentBot | None:
        router_id = task.owner_id
        # LEGACY_COMPAT: Router-owned dedicated schedules.
        # Legacy format: The stored or inferred owner is the router.
        # Last legacy release: v2026.11.490; v2026.11.491 stores the saving bot as owner.
        # Handling: Keep the room's original election; only a future one-shot may skip an unavailable heir.
        # Coverage: tests/test_legacy_schedules.py, tests/test_scheduled_task_runtime.py.
        agent_ids = sorted(
            matrix_id.full_id for matrix_id in registry.current_ids.values() if matrix_id.full_id != router_id
        )
        workflow = task.workflow
        mentioned = parse_mentions_in_text(workflow.message, self.config_provider(), self.runtime_paths)[1]
        preferred = list(dict.fromkeys([*(user_id for user_id in mentioned if user_id in agent_ids), *agent_ids]))
        future = (
            workflow.schedule_type == "once"
            and workflow.execute_at is not None
            and workflow.execute_at > datetime.now(UTC)
        )
        for user_id in legacy_router_task_candidates(room, workflow, agent_ids=preferred):
            owner = registry.current_entity_name_for_user_id(user_id)
            executor = await self._retained_executor(owner, room, bot)
            if executor is not None:
                return executor
            if not future:
                break  # An unavailable first candidate can still own a prepared delivery.
        logger.warning("scheduled_task_of_router_skipped", room_id=room.room_id, task_id=task.task_id)
        return None

    def _live_executor(self, bot: AgentBot) -> bool:
        return self.bots().get(bot.agent_name) is bot and bot.client is not None and bot.running and bot.accepting_work

    async def _retained_executor(
        self,
        owner: str | None,
        room: nio.MatrixRoom,
        restorer: AgentBot | None = None,
    ) -> AgentBot | None:
        bot = self.bots().get(owner or "")
        if bot is None or not self._live_executor(bot) or bot in self._fenced:
            return None
        if bot is not restorer:
            assert bot.client is not None
            user_id = bot.client.user_id
            joined = user_id in room.users and user_id not in room.invited_users
            if not joined or not await bot.is_room_retained(room.room_id):
                return None
        return bot if self._live_executor(bot) and bot not in self._fenced else None

    async def fail_removed(self, entity_names: set[str]) -> None:
        """Fail tasks for the successfully prepared removal batch, while its bots still have their clients.

        A removed entity's tasks are never handed to another bot: each of its
        runners ends, and its task is marked failed while the removed bot says
        so where the task posts. The reload waits here with response admission
        closed, so the tasks settle concurrently within the stop budget; a
        homeserver that stalls past it leaves the rest pending or failed without
        their notice.
        """
        removed = [runner for runner, _task in self._runners.values() if runner.owner in entity_names]
        cancelled = [self._runners.pop(runner.task_id)[1] for runner in removed]
        for task in cancelled:
            task.cancel()
        await asyncio.gather(*cancelled, return_exceptions=True)
        prepared = {name: bot for name, bot in self.bots().items() if name in entity_names}
        settling = []
        for runner in removed:
            bot = prepared.get(runner.owner)
            if bot is None or not bot.running or bot.client is None:
                logger.warning(
                    "scheduled_task_of_removed_owner_left_pending",
                    owner=runner.owner,
                    task_id=runner.task_id,
                )
                continue
            settling.append(
                self._fail_owner_removed_task(bot, runner.room_id, runner.task_id, runner.owner, prepared=prepared),
            )
        try:
            async with asyncio.timeout(SYNC_SHUTDOWN_PREPARATION_TIMEOUT_SECONDS):
                await asyncio.gather(*settling)
        except TimeoutError:
            logger.warning(
                "scheduled_tasks_of_removed_owner_unsettled",
                owners=sorted(entity_names),
                timeout_seconds=SYNC_SHUTDOWN_PREPARATION_TIMEOUT_SECONDS,
            )

    async def _fail_owner_removed_task(
        self,
        bot: AgentBot,
        room_id: str,
        task_id: str,
        owner: str,
        *,
        prepared: Mapping[str, AgentBot] | None = None,
        admitted: Callable[[], Awaitable[bool]] | None = None,
        snapshot: nio.MatrixRoom | None = None,
    ) -> None:
        """Mark one pending task failed because its owner was removed, and say so where it posts; log any failure."""
        client = bot.client
        assert client is not None
        try:
            async with scheduled_task_state_lock(client, room_id, task_id):
                task = await _get_pending_task_record(client, room_id, task_id, self.runtime_paths, resolve_legacy=True)
                if task is None or (admitted is not None and not await admitted()):
                    return
                expected = client.user_id if prepared is not None else owner
                if task.owner_id != expected and (prepared is None or task.task_id != task_id):
                    return
                event_type, _ = schedule_address(task.task_id)
                if snapshot is not None and event_type == SCHEDULED_SLOT_EVENT_TYPE:
                    loan = self.lend_client(room_id, client)
                else:
                    loan = nullcontext(client if snapshot is not None else None)
                with loan as writer:
                    if snapshot is not None and (
                        writer is None or not snapshot.power_levels.can_user_send_state(writer.user_id, event_type)
                    ):
                        logger.warning("scheduled_task_of_removed_owner_skipped", task_id=task_id, owner_id=owner)
                        return
                    if task.workflow.pre_approved_call:
                        await withdraw_scheduled_call(task.execution_id, reason=_OWNER_REMOVED_REASON)
                    # Admit the prepared steward alongside non-fenced bots for this write alone.
                    steward = room_steward(prepared, room_id) if prepared is not None else None
                    prepared_client = steward.client if steward is not None else None
                    await _save_task_status(prepared_client or client, task, "failed", writers=self, writer=writer)
            logger.warning("scheduled_task_failed_owner_removed", room_id=room_id, task_id=task_id, owner=owner)
            await scheduling_executor.send_scheduled_failure_notice(
                client,
                MessageTarget.for_scheduled_task(task.workflow),
                f"❌ Schedule failed because its agent was removed: {task.workflow.description}\nTask ID: `{task_id}`",
                bot.conversation_reader,
            )
        except Exception:
            logger.exception("scheduled_task_owner_removal_failure_failed", task_id=task_id, owner=owner)

    async def release(self, entity_names: set[str]) -> None:
        """Fence entities about to stop, then wait, bounded, for their in-flight Matrix operations.

        Runners are never cancelled for a bot stop; they wait for the owner to
        run again. An operation still running when the bound expires has its
        client closed under it.
        """
        bots = [bot for name, bot in self.bots().items() if name in entity_names]
        self._fenced.update(bots)
        for task, bot in self._recoveries.items():
            if bot in bots:
                task.cancel()
        try:
            async with asyncio.timeout(SYNC_SHUTDOWN_PREPARATION_TIMEOUT_SECONDS):
                while True:
                    operation_ended = self._operation_ended
                    if not any(bot in self._in_flight for bot in bots):
                        return
                    await operation_ended.wait()
        except TimeoutError:
            logger.warning(
                "scheduled_task_operations_outlived_owner_stop",
                entities=sorted(bot.agent_name for bot in bots if bot in self._in_flight),
            )

    async def stop(self) -> None:
        """Cancel and join detached recovery and runners before shutting down their dependencies."""
        self._stopping = True
        self.hooks.end()
        cancelled = [*self._recoveries, *(task for _runner, task in self._runners.values())]
        self._runners.clear()
        for task in cancelled:
            task.cancel()
        await asyncio.gather(*cancelled, return_exceptions=True)

    @asynccontextmanager
    async def operation(self, entity_name: str) -> AsyncIterator[tuple[AgentBot, nio.AsyncClient]]:
        """Use one entity's bot and client for Matrix work once it runs, has synced, and is not stopping."""
        while True:
            bot = self._ready_bot(entity_name)
            if bot is not None:
                break
            await asyncio.sleep(_OWNER_POLL_INTERVAL_SECONDS)
        client = bot.client
        assert client is not None
        with self._tracked(bot):
            yield bot, client

    @contextmanager
    def lend_client(
        self,
        room_id: str | None = None,
        own: nio.AsyncClient | None = None,
        *,
        snapshot: nio.MatrixRoom | None = None,
    ) -> Iterator[nio.AsyncClient | None]:
        """Lend the client of the room's steward, or of any running bot for no room, among the bots not stopping.

        The steward reads and writes the room's schedule state for the bots and the schedule API.
        The loan counts as that bot's operation in flight, so its stop waits for it within the stop's bound.
        A stopping bot is eligible only when it is the bot whose ``own`` client asks. Removal settlement can pass
        its batch's prepared steward as that client for one state write.
        Room restore can supply an authoritative snapshot before Sliding has cached the room.
        Without a steward, only the exact running bot supplying ``own`` can write, subject to Matrix permissions.
        """
        bots = {name: bot for name, bot in self.bots().items() if bot not in self._fenced or bot.client is own}
        running = (bot for bot in bots.values() if bot.running and bot.client is not None)
        if room_id is None:
            bot = next(running, None)
        elif snapshot is not None:
            bot = room_steward_from_state(bots, snapshot)
        else:
            bot = room_steward(bots, room_id)
        if bot is None and own is not None:
            bot = next((candidate for candidate in running if candidate.client is own), None)
        if bot is None or bot.client is None:
            yield None
            return
        with self._tracked(bot):
            yield bot.client

    def _ready_bot(self, entity_name: str) -> AgentBot | None:
        bot = self.bots().get(entity_name)
        if bot is None or bot in self._fenced or not bot.running or not bot.first_sync_complete or bot.client is None:
            return None
        return bot

    @contextmanager
    def _tracked(self, bot: AgentBot) -> Iterator[None]:
        self._in_flight[bot] = self._in_flight.get(bot, 0) + 1
        try:
            yield
        finally:
            remaining = self._in_flight.pop(bot) - 1
            if remaining:
                self._in_flight[bot] = remaining
            operation_ended, self._operation_ended = self._operation_ended, asyncio.Event()
            operation_ended.set()

    def _runner_finished(self, task_id: str) -> None:
        running = self._runners.get(task_id)
        if running is not None and running[1] is asyncio.current_task():
            del self._runners[task_id]


@dataclass
class _TaskRunner:
    """Run one scheduled task, borrowing its owner's live bot for each Matrix operation."""

    runtime: ScheduledTaskRuntime
    owner: str
    room_id: str
    task_id: str
    legacy_id: str | None = None
    source_owner: str | None = None
    # Whether this runner ever borrowed its owner's bot; one that did is never replaced.
    used_owner: bool = field(default=False, init=False)

    @property
    def execution_id(self) -> str:
        return self.legacy_id or self.task_id

    @asynccontextmanager
    async def _operation(self) -> AsyncIterator[tuple[AgentBot, nio.AsyncClient]]:
        async with self.runtime.operation(self.owner) as borrowed:
            self.used_owner = True
            yield borrowed

    async def _pending_task(self, client: nio.AsyncClient) -> ScheduledTaskRecord | None:
        task = await _get_pending_task_record(
            client=client,
            room_id=self.room_id,
            task_id=self.task_id,
            runtime_paths=self.runtime.runtime_paths,
            resolve_legacy=self.source_owner is not None,
        )
        if task is None or self.source_owner is None:
            return task
        at_source = task.task_id == self.task_id
        expected = self.source_owner if at_source else client.user_id
        if task.owner_id != expected or task.workflow.room_id != self.room_id:
            return None
        return task

    async def _runnable_task(self) -> ScheduledTaskRecord | None:  # noqa: C901
        """Return runnable state, cancelling departed creators' tasks and retrying uncertainty."""
        runtime = self.runtime
        departed_task: ScheduledTaskRecord | None = None
        task: ScheduledTaskRecord | None = None
        while True:
            try:
                first_source_read = self.source_owner is not None and not self.used_owner
                async with self._operation() as (_bot, client):
                    # A source runner is registered inside the converter's lock; read only after it releases it.
                    lock = (
                        scheduled_task_state_lock(client, self.room_id, self.task_id)
                        if first_source_read
                        else nullcontext()
                    )
                    async with lock:
                        task = await self._pending_task(client)
                    if task is None:
                        return None
                    if departed_task is None or not _same_task_version(departed_task, task):
                        membership_config = runtime.config_provider()
                        creator_joined = await _scheduled_task_creator_is_joined(
                            client,
                            task,
                            membership_config,
                            runtime.runtime_paths,
                        )
                        if runtime.config_provider() is not membership_config:
                            continue
                        if creator_joined:
                            return task
                        departed_task = task

                    async with scheduled_task_state_lock(client, self.room_id, self.task_id):
                        current_task = await self._pending_task(client)
                        if current_task is None:
                            return None
                        if not _same_task_version(departed_task, current_task):
                            continue
                        if current_task.workflow.pre_approved_call:
                            await withdraw_scheduled_call(
                                current_task.execution_id,
                                reason=SCHEDULE_CANCELLED_REASON,
                            )
                        await _save_task_status(client, current_task, "cancelled", writers=runtime)
            except ScheduledTaskStateReadError as exc:
                logger.warning(
                    "scheduled_task_state_read_failed_retrying",
                    room_id=self.room_id,
                    task_id=self.task_id,
                    error=str(exc),
                )
                await asyncio.sleep(_TASK_STATE_POLL_INTERVAL_SECONDS)
            except ScheduledTaskStorageError as exc:
                logger.warning(
                    "scheduled_task_owner_cancellation_failed_retrying",
                    room_id=self.room_id,
                    task_id=self.task_id,
                    error=str(exc),
                )
                await asyncio.sleep(_TASK_STATE_POLL_INTERVAL_SECONDS)
            else:
                assert task is not None
                logger.info(
                    "scheduled_task_cancelled_after_creator_left",
                    room_id=self.room_id,
                    task_id=self.task_id,
                    created_by=task.workflow.created_by,
                )
                return None

    async def _checkpoint_identity(self) -> tuple[str, str]:
        """Return the homeserver and account that key the owner's recurring checkpoint."""
        async with self._operation() as (_bot, client):
            return client.homeserver, client.user_id

    async def _plan_occurrence(self, workflow: ScheduledWorkflow, cron: str) -> RecurringOccurrence:
        homeserver, sender = await self._checkpoint_identity()
        # Sampled once the owner is ready, so an owner restart's wait counts against the catch-up window. Cron has
        # second precision; normal subsecond wake-up jitter must still fire a live timer when catch-up is disabled.
        now = datetime.now(UTC).replace(microsecond=0)
        return await plan_recurring_occurrence(
            self.runtime.runtime_paths,
            homeserver=homeserver,
            sender=sender,
            room_id=self.room_id,
            task_id=self.execution_id,
            # An overlap policy edit must retain the cursor and any prepared delivery.
            workflow_json=workflow.model_dump_json(exclude={"skip_if_running"}),
            cron=cron,
            now=now,
            grace_seconds=self.runtime.config_provider().scheduler_catch_up_grace_seconds,
            cron_timezone=scheduled_cron_timezone(workflow),
        )

    async def _delivery_room_ready(self, bot: AgentBot, client: nio.AsyncClient) -> bool:
        sliding = self.runtime.config_provider().matrix_sync.mode == "sliding"
        cached = self.room_id in client.rooms
        if not cached and not sliding:
            return True  # Classic can deliver through its uncached HTTP path.
        try:
            if cached and await bot.has_initial_room_state(self.room_id):
                return True
            if sliding:
                await bot.ensure_sliding_room_subscription(self.room_id)
        except (TimeoutError, ClientError, nio.LocalProtocolError, OperationalError):
            pass  # The due loop retries an uncertain probe without arming or sending.
        return False

    async def _wait_until_due(
        self,
        task: ScheduledTaskRecord,
        when: datetime,
        *,
        expire_unsent: bool = False,
    ) -> AgentBot | Literal["expired"] | None:
        """Return the ready sender for this occurrence, or ask the caller to expire or replan it."""
        delay = (when - datetime.now(UTC)).total_seconds()
        if delay > 0:
            await asyncio.sleep(min(delay, _TASK_STATE_POLL_INTERVAL_SECONDS))
            return None
        waited = False
        while True:
            async with self._operation() as (bot, client):
                ready = await self._delivery_room_ready(bot, client)
            # Slow revalidation cannot retroactively delay the first immediately ready probe.
            ready_at = datetime.now(UTC) if expire_unsent and ready and not waited else None
            if not _same_task_version(task, await self._runnable_task()):
                return None
            if self.runtime._ready_bot(self.owner) is not bot:
                waited = True
                continue
            # Preserve the age policy for already-ready sends, but expire a one-shot delayed by room readiness.
            if (
                expire_unsent
                and (self.source_owner is not None or waited or not ready or delay >= -_MISSED_TASK_MAX_AGE_SECONDS)
                and ((ready_at or datetime.now(UTC)) - when).total_seconds() > _MISSED_TASK_MAX_AGE_SECONDS
            ):
                return "expired"
            if ready:
                return bot
            # A selected cron remains due across this wait, even when catch-up is disabled.
            waited = True
            await asyncio.sleep(_TASK_STATE_POLL_INTERVAL_SECONDS)

    async def _has_pending_wake(self, journal: EventJournalStore, *, sender: AgentBot) -> bool:
        config, paths = self.runtime.config_provider(), self.runtime.runtime_paths
        current_ids = entity_identity_registry(config, paths).current_ids
        owner = current_ids.get(self.owner)
        owner_sender = (
            owner.full_id
            if owner is not None and sender.client is not None and sender.client.user_id == owner.full_id
            else None
        )
        evidence = await journal.scheduled_wake_evidence(
            room_id=self.room_id,
            task_id=self.execution_id,
            principal_ids=tuple(journal_principal_id(name, user.full_id) for name, user in current_ids.items()),
            owner_sender=owner_sender,
        )
        return evidence.owned or any(self._has_clear_queued_recipient(wake, config) for wake in evidence.queued)

    def _has_clear_queued_recipient(self, wake: QueuedScheduledWake, config: Config) -> bool:
        name, user_id = agent_of_principal(wake.principal_id), matrix_user_of_principal(wake.principal_id)
        recipient = self.runtime._ready_bot(name)
        if recipient is None or name == ROUTER_AGENT_NAME:
            return False
        client = recipient.client
        if client is None or client.user_id != user_id:
            return False
        room = client.rooms.get(self.room_id)
        if room is None or user_id not in cached_joined_member_ids(room):
            return False
        ingress = recipient.ingress_validator
        if wake.kind == EventKind.ROUTE:
            # As on replay, trust the managed sender, not the sender's current steward role.
            return ingress.sender_is_trusted_for_ingress_metadata(wake.sender)
        paths = self.runtime.runtime_paths
        mentions = analyze_message_mentions(wake.source, None, config, paths, room=room, trust_skip_mentions=True)
        if mentions.raw_mentioned_agents:
            clear = [agent.full_id for agent in mentions.raw_mentioned_agents] == [user_id]
        elif mentions.has_non_agent_mentions:
            clear = False
        elif name in config.agents and wake.sender == user_id:
            clear = True
        else:
            responders, discovery_complete = discover_responders_from_cached_room(room, config, paths)
            clear = discovery_complete and [responder.full_id for responder in responders] == [user_id]
        if not clear:
            return False
        # A bot posting a human's schedule is not a self-echo. Use the admitted requester's lane identity.
        facts = ingress.classify_source(wake.sender, wake.source, room_id=self.room_id)
        return not facts.contact_refused and facts.lane_requester_id != user_id

    async def _execute(
        self,
        workflow: ScheduledWorkflow,
        occurrence: RecurringOccurrence | None = None,
        *,
        sender: AgentBot,
    ) -> scheduling_executor.ScheduledWorkflowOutcome:
        if self.runtime._ready_bot(self.owner) is not sender:
            return scheduling_executor.ScheduledWorkflowOutcome(status="retry")
        async with self._operation() as (bot, client):
            return await scheduling_executor.execute_scheduled_workflow(
                client,
                workflow,
                self.runtime.config_provider(),
                self.runtime.runtime_paths,
                bot.conversation_reader,
                self.runtime.hooks,
                self.execution_id,
                bot.hook_context.matrix_admin(),
                occurrence=occurrence,
                owner_stopped=lambda: bot in self.runtime._fenced,
            )

    async def _send_failure_notice(self, target: MessageTarget, message: str) -> None:
        async with self._operation() as (bot, client):
            await scheduling_executor.send_scheduled_failure_notice(
                client,
                target,
                message,
                bot.conversation_reader,
            )

    async def _save_status(self, task: ScheduledTaskRecord, status: str) -> None:
        """Persist a one-time task's final status; a write that fails is retried for a few minutes.

        The write fails while the task's owner, or the room's steward it goes through, restarts.
        Every attempt checks the pending generation and revision under the state lock. A cancellation or reuse wins;
        an edit wins too and gets a new runner for the same logical task.
        """
        loop = asyncio.get_running_loop()
        give_up_at = loop.time() + _STATUS_WRITE_RETRY_SECONDS
        while True:
            async with self._operation() as (_bot, client):
                try:
                    async with scheduled_task_state_lock(client, self.room_id, self.task_id):
                        stored = await self._pending_task(client)
                        if not _same_task_version(task, stored):
                            self.runtime._runner_finished(self.task_id)
                            if stored is not None:
                                self.runtime._start_runner(
                                    self.owner,
                                    stored.task_id,
                                    stored.workflow,
                                    legacy_id=stored.legacy_id,
                                    source_owner=self.source_owner if stored.task_id == self.task_id else None,
                                )
                            return
                        assert stored is not None
                        await _save_task_status(client, stored, status, writers=self.runtime)
                except Exception as exc:
                    if loop.time() >= give_up_at:
                        logger.exception(
                            "Failed to persist one-time task final state",
                            task_id=self.task_id,
                            status=status,
                        )
                        return
                    logger.warning(
                        "scheduled_task_status_write_failed_retrying",
                        task_id=self.task_id,
                        status=status,
                        error=str(exc),
                    )
                else:
                    return
            await asyncio.sleep(_OWNER_POLL_INTERVAL_SECONDS)

    async def _run_due_cron(self, task: ScheduledTaskRecord, occurrence: RecurringOccurrence) -> bool:
        """Return whether the selected occurrence can advance, even after a transient journal outage."""
        journal = self.runtime.event_journal
        while True:
            sender = await self._wait_until_due(task, occurrence.checkpoint.next_run_at)
            if sender is None or sender == "expired":
                return False
            if journal is None or not task.workflow.skip_if_running or occurrence.checkpoint.prepared is not None:
                break
            try:
                overlap = await self._has_pending_wake(journal(), sender=sender)
            except _journal_operational_errors():
                logger.warning("scheduled_overlap_probe_unavailable", task_id=self.task_id, exc_info=True)
                await asyncio.sleep(_TASK_STATE_POLL_INTERVAL_SECONDS)
                continue  # Retry the selected tick without reapplying the restart catch-up window.
            if not _same_task_version(task, await self._runnable_task()):
                return False
            if self.runtime._ready_bot(self.owner) is not sender:
                continue
            if overlap:
                logger.info(
                    "recurring_schedule_skipped_pending_wake",
                    task_id=self.task_id,
                    scheduled_at=occurrence.checkpoint.next_run_at.isoformat(),
                )
                return True
            break

        outcome = await self._execute(task.workflow, occurrence, sender=sender)
        if outcome.status in {"retry", "held"}:
            await asyncio.sleep(_TASK_STATE_POLL_INTERVAL_SECONDS)
            return False
        return True

    async def run_cron(self, workflow: ScheduledWorkflow) -> None:
        """Run a recurring task based on its cron schedule.

        Each turn reads the task's current state and plans from it, so an edit
        replans from the edited workflow and a cancellation ends the runner.
        """
        task_id = self.task_id
        current_target = MessageTarget.for_scheduled_task(workflow)
        try:
            while True:
                latest_task = await self._runnable_task()
                if not latest_task:
                    with bound_log_context(**current_target.log_context):
                        logger.info("Recurring task is no longer pending, stopping", task_id=task_id)
                    return

                workflow = latest_task.workflow
                current_target = MessageTarget.for_scheduled_task(workflow)
                with bound_log_context(**current_target.log_context):
                    cron_schedule = workflow.cron_schedule
                    if not cron_schedule:
                        logger.error("No cron schedule provided for recurring task", task_id=task_id)
                        return
                    cron_string = cron_schedule.to_cron_string()
                    try:
                        occurrence = await self._plan_occurrence(workflow, cron_string)
                    except RecurringCheckpointUnavailableError:
                        await asyncio.sleep(_TASK_STATE_POLL_INTERVAL_SECONDS)
                        continue
                    if not await self._run_due_cron(latest_task, occurrence):
                        continue
                    await complete_recurring_occurrence(
                        occurrence,
                        cron_string,
                        datetime.now(UTC),
                        cron_timezone=scheduled_cron_timezone(workflow),
                    )
        except asyncio.CancelledError:
            with bound_log_context(**current_target.log_context):
                logger.info("cron_task_cancelled", task_id=task_id)
            raise
        except Exception as e:
            with bound_log_context(**current_target.log_context):
                logger.exception("cron_task_failed", task_id=task_id)
                if workflow.room_id:
                    error_message = f"❌ Recurring task failed: {workflow.description}\nTask ID: `{task_id}`\nError: {failure_text(e)}"
                    await self._send_failure_notice(current_target, error_message)
        finally:
            self.runtime._runner_finished(task_id)

    async def run_once(self, workflow: ScheduledWorkflow) -> None:  # noqa: C901, PLR0912, PLR0915
        """Run a one-time scheduled task."""
        task_id = self.task_id
        current_target = MessageTarget.for_scheduled_task(workflow)
        latest_pending_task: ScheduledTaskRecord | None = None
        approval_state: ScheduledApprovalArmState = "none"
        try:
            while True:
                latest_task = await self._runnable_task()
                if not latest_task:
                    with bound_log_context(**current_target.log_context):
                        logger.info("One-time task is no longer pending, stopping", task_id=task_id)
                    return

                workflow = latest_task.workflow
                current_target = MessageTarget.for_scheduled_task(workflow)
                with bound_log_context(**current_target.log_context):
                    execute_at = workflow.execute_at
                    if not execute_at:
                        logger.error("No execution time provided for one-time task", task_id=task_id)
                        return
                    sender = await self._wait_until_due(
                        latest_task,
                        execute_at,
                        expire_unsent=latest_pending_task is None,
                    )
                    if sender is None:
                        continue
                    if sender == "expired":
                        logger.warning("scheduled_task_room_readiness_expired", task_id=task_id)
                        await self._save_status(latest_task, "failed")
                        return

                    latest_pending_task = latest_task
                    approval_state = (
                        await _arm_scheduled_call(self.execution_id, workflow, self.runtime.config_provider())
                        if workflow.pre_approved_call
                        else "none"
                    )
                    if approval_state == "denied":
                        logger.info("scheduled_tool_call_skipped_after_denial", task_id=task_id)
                        final_status = "cancelled"
                    else:
                        outcome = await self._execute(workflow, sender=sender)
                        if outcome.status == "retry":
                            # Its owner stopped under the send; the replacement sends it under the same transaction ID.
                            continue
                        if approval_state == "armed" and outcome.status != "delivered":
                            await _withdraw_unsent_scheduled_call(self.execution_id)
                        final_status = "completed" if outcome.status == "delivered" else "failed"

                    # After a delivered or failed send, only the status write is retried; the send never repeats.
                    await self._save_status(latest_pending_task, final_status)
                return
        except asyncio.CancelledError:
            with bound_log_context(**current_target.log_context):
                logger.info("one_time_task_cancelled", task_id=task_id)
            raise
        except Exception as e:
            with bound_log_context(**current_target.log_context):
                logger.exception("one_time_task_failed", task_id=task_id)
                if approval_state == "armed":
                    await _withdraw_unsent_scheduled_call(self.execution_id)
                if workflow.room_id:
                    error_message = f"❌ One-time task failed: {workflow.description}\nTask ID: `{task_id}`\nError: {failure_text(e)}"
                    await self._send_failure_notice(current_target, error_message)
                if latest_pending_task is not None:
                    await self._save_status(latest_pending_task, "failed")
        finally:
            self.runtime._runner_finished(task_id)


def _same_task_version(original: ScheduledTaskRecord, current: ScheduledTaskRecord | None) -> bool:
    """A physical move alone is not an edit, including when it supplied a missing revision."""
    return original == current or (
        current is not None
        and current.legacy_id == original.task_id
        and current.room_id == original.room_id
        and current.workflow == original.workflow
        and current.created_at == original.created_at
        and (not (original.revision or "").strip() or current.revision == original.revision)
    )


async def _get_pending_task_record(
    client: nio.AsyncClient,
    room_id: str,
    task_id: str,
    runtime_paths: RuntimePaths,
    *,
    resolve_legacy: bool = False,
) -> ScheduledTaskRecord | None:
    """Return the latest pending task state for a task id, if it still exists."""
    task_record = await get_scheduled_task(
        client=client,
        room_id=room_id,
        task_id=task_id,
        runtime_paths=runtime_paths,
        resolve_legacy=resolve_legacy,
    )
    if not task_record or task_record.status != "pending":
        return None
    return task_record


async def _scheduled_task_creator_is_joined(
    client: nio.AsyncClient,
    task: ScheduledTaskRecord,
    config: Config,
    runtime_paths: RuntimePaths,
) -> bool:
    """Check live membership for the creator or a permitted human alias."""
    creator = task.workflow.created_by
    assert creator is not None
    requester_ids = equivalent_requester_ids(creator, config, runtime_paths)
    membership_unknown = False
    for requester_id in sorted(requester_ids, key=lambda user_id: (user_id != creator, user_id)):
        try:
            response = await client.room_get_state_event(
                room_id=task.room_id,
                event_type="m.room.member",
                state_key=requester_id,
            )
        except Exception:
            membership_unknown = True
            continue
        if isinstance(response, nio.RoomGetStateEventResponse) and isinstance(response.content, dict):
            membership = response.content.get("membership")
            if membership == "join":
                return True
            if membership in ("leave", "ban", "invite", "knock"):
                continue
        # Errors (including missing/inaccessible state) do not prove a departure.
        membership_unknown = True
    if membership_unknown:
        msg = f"Could not establish schedule creator membership for {creator!r} in room {task.room_id!r}"
        raise ScheduledTaskStateReadError(msg)
    return False


async def _save_task_status(
    client: nio.AsyncClient,
    task: ScheduledTaskRecord,
    status: str,
    *,
    writers: ScheduledTaskRuntime,
    writer: nio.AsyncClient | None = None,
) -> None:
    """Persist status through an already lent writer, or borrow one by the normal runtime rules."""
    await persist_scheduled_task_state(
        client=client if writer is None else writer,
        room_id=task.room_id,
        task_id=task.task_id,
        workflow=task.workflow,
        config=writers.config_provider(),
        owner_id=task.owner_id,
        status=status,
        created_at=task.created_at,
        legacy_id=task.legacy_id,
        writers=writers if writer is None else None,
    )


async def _withdraw_unsent_scheduled_call(task_id: str) -> None:
    """Withdraw an armed approval whose trigger never went out, so no other call can use it."""
    try:
        await withdraw_scheduled_call(task_id, reason=_SCHEDULE_UNSENT_REASON)
    except SchedulingError:
        logger.exception("scheduled_tool_call_withdrawal_failed", task_id=task_id)


async def _arm_scheduled_call(
    task_id: str,
    workflow: ScheduledWorkflow,
    config: Config,
) -> ScheduledApprovalArmState:
    """Arm a firing task's call approval; an approval-journal error leaves the call asking at send time."""
    manager = approval_manager.get_approval_store()
    if manager is None:
        return "none"
    try:
        return await manager.arm_scheduled_call_approval(
            task_id,
            scheduled_call_workflow_digest(task_id, workflow),
            any_arguments_allowed=config.tool_approval.scheduled_any_arguments,
        )
    except Exception:
        logger.warning("scheduled_tool_call_arming_failed", task_id=task_id, exc_info=True)
        return "unarmed"
