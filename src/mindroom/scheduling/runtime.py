"""The one owner of scheduled-task runners: which bot runs each task, and when its runner may use that bot.

Each task has one owner bot, decided once when the task is saved and stored
with it, so every bot that restores a room agrees on it. A runner holds no
Matrix client: each Matrix operation borrows the owner's live bot, so a runner
waits through its owner's restarts and never uses a client that a stop closed.
"""

from __future__ import annotations

import asyncio
import weakref
from contextlib import asynccontextmanager, contextmanager
from contextvars import Context
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from sqlite3 import OperationalError
from typing import TYPE_CHECKING

import nio
from aiohttp import ClientError

from mindroom.access_policy import resolve_room_policy
from mindroom.approval import manager as approval_manager
from mindroom.entity_resolution import entity_identity_registry, persisted_bot_user_ids
from mindroom.failure_text import failure_text
from mindroom.logging_config import bound_log_context, get_logger
from mindroom.matrix.state import matrix_state_for_runtime
from mindroom.matrix_content_keys import (
    SCHEDULED_SLOT_EVENT_TYPE,
    SCHEDULED_TASK_EVENT_TYPES,
)
from mindroom.matrix_filtered_state import read_filtered_room_state
from mindroom.message_target import MessageTarget
from mindroom.requester_identity import equivalent_requester_ids
from mindroom.room_steward import room_steward
from mindroom.runtime_shutdown import SYNC_SHUTDOWN_PREPARATION_TIMEOUT_SECONDS
from mindroom.scheduling import executor as scheduling_executor
from mindroom.scheduling.errors import ScheduledTaskStateReadError, ScheduledTaskStorageError, SchedulingError
from mindroom.scheduling.legacy_upgrade import legacy_owner_is_current, recover_source
from mindroom.scheduling.ownership import is_joined, room_from_state
from mindroom.scheduling.recurring_schedule import (
    RecurringCheckpointUnavailableError,
    complete_recurring_occurrence,
    plan_recurring_occurrence,
)
from mindroom.scheduling.tasks import (
    SCHEDULE_CANCELLED_REASON,
    SCHEDULE_STATE_PROBE_TIMEOUT_SECONDS,
    get_scheduled_task,
    pending_legacy_events,
    persist_scheduled_task_state,
    scheduled_call_workflow_digest,
    scheduled_cron_timezone,
    scheduled_task_state_lock,
    task_records,
    withdraw_scheduled_call,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Collection, Iterator, Mapping
    from typing import Literal

    from mindroom.bot import AgentBot
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.event_journal.models import RoomMembershipPosition
    from mindroom.event_journal.scheduled_approvals import ScheduledApprovalArmState
    from mindroom.hooks.registry import HookRegistryLifetime
    from mindroom.scheduling.recurring_schedule import RecurringOccurrence
    from mindroom.scheduling.tasks import ScheduledTaskRecord, ScheduledWorkflow

__all__ = ["ScheduledTaskRuntime"]

logger = get_logger(__name__)

type _JoinAdmission = Callable[[str, int], Awaitable[RoomMembershipPosition | None]]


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


@dataclass
class ScheduledTaskRuntime:
    """Own every scheduled-task runner in the process and gate each runner's use of its owner bot."""

    runtime_paths: RuntimePaths
    config_provider: Callable[[], Config]
    bots: Callable[[], Mapping[str, AgentBot]]
    # The hook registry schedule:fired hooks run under; runners outlive their owners' restarts, so it ends with this
    # runtime's stop rather than with any bot generation.
    hooks: HookRegistryLifetime
    _runners: dict[str, tuple[_TaskRunner, asyncio.Task[None]]] = field(default_factory=dict, init=False)
    _recoveries: dict[asyncio.Task[None], AgentBot] = field(default_factory=dict, init=False)
    # Bots that are stopping; a replacement bot is a new object and is never fenced.
    _fenced: weakref.WeakSet[AgentBot] = field(default_factory=weakref.WeakSet, init=False)
    _in_flight: dict[AgentBot, int] = field(default_factory=dict, init=False)
    _operation_ended: asyncio.Event = field(default_factory=asyncio.Event, init=False)
    _stopping: bool = field(default=False, init=False)

    def _start_runner(self, owner: str, task_id: str, workflow: ScheduledWorkflow) -> bool:
        """Start one task's runner under its stored owner unless a runner already runs."""
        if self._stopping:
            return False
        running = self._runners.get(task_id)
        if running is not None and not running[1].done():
            logger.debug("Scheduled task already running; skipping duplicate start", task_id=task_id)
            return False
        if not workflow.room_id:
            logger.error("No room_id provided for scheduled task", task_id=task_id)
            return False
        runner = _TaskRunner(self, owner, workflow.room_id, task_id)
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

    def cancel_runner(self, task_id: str) -> None:
        """Cancel one task's runner if it runs."""
        running = self._runners.pop(task_id, None)
        if running is not None:
            running[1].cancel()

    def queue_room_recovery(
        self,
        bot: AgentBot,
        rooms: Collection[str],
        *,
        epoch: int | None = None,
        wait_for_join: _JoinAdmission | None = None,
    ) -> asyncio.Task[None] | None:
        """Queue recovery for confirmed rooms, an exact reported join, or a validated local rejoin."""
        client = bot.client
        if not rooms or client is None or not self._active_recovery_bot(bot, client):
            return None
        task = bot.create_owned_task(
            self._recover_rooms(bot, client, sorted(rooms), epoch, wait_for_join),
            name=f"schedule_recovery:{bot.agent_name}",
        )
        self._recoveries[task] = bot
        task.add_done_callback(self._recoveries.pop)
        return task

    def _active_recovery_bot(self, bot: AgentBot, client: nio.AsyncClient) -> bool:
        return (
            bot.running
            and bot.accepting_work
            and bot.client is client
            and bot not in self._fenced
            and not self._stopping
        )

    def _current_recovery(
        self,
        bot: AgentBot,
        client: nio.AsyncClient,
        position: RoomMembershipPosition | None,
        epoch: int | None,
    ) -> bool:
        if not self._active_recovery_bot(bot, client):
            return False
        # An absent journal entry can only come from the independently confirmed room path.
        if position is None:
            return epoch is None
        return position.membership == "join" and (epoch is None or position.membership_epoch == epoch)

    async def recovery_is_current(
        self,
        bot: AgentBot,
        client: nio.AsyncClient,
        room_id: str,
        epoch: int | None,
    ) -> bool:
        """Reject old membership work and a fenced, replaced or stopping client."""
        if not self._active_recovery_bot(bot, client):
            return False
        position = await bot.journal_principal().ingestion_membership_position(room_id)
        return self._current_recovery(bot, client, position, epoch)

    async def _recover_rooms(
        self,
        bot: AgentBot,
        client: nio.AsyncClient,
        rooms: list[str],
        epoch: int | None,
        wait_for_join: _JoinAdmission | None,
    ) -> None:
        with self._tracked(bot):
            async with asyncio.TaskGroup() as candidates:
                for room_id in rooms:
                    try:
                        await self._recover_room(bot, client, room_id, epoch, candidates, wait_for_join)
                    except Exception:
                        logger.exception("scheduled_task_restore_failed", agent=bot.agent_name, room_id=room_id)

    async def _recover_room(  # noqa: C901 - one authority check and read per room
        self,
        bot: AgentBot,
        client: nio.AsyncClient,
        room_id: str,
        epoch: int | None,
        candidates: asyncio.TaskGroup,
        wait_for_join: _JoinAdmission | None,
    ) -> None:
        if not self._active_recovery_bot(bot, client):
            return
        principal = bot.journal_principal()
        position = await principal.ingestion_membership_position(room_id)
        if (
            epoch is None
            and position is not None
            and position.membership == "leave"
            and self._active_recovery_bot(bot, client)
        ):
            if wait_for_join is None:
                await bot.ensure_kept_sliding_room_subscription(room_id)
            else:
                epoch = position.membership_epoch
                position = await wait_for_join(room_id, epoch)
        if not self._current_recovery(bot, client, position, epoch):
            return
        epoch = position.membership_epoch if position is not None else epoch
        response = await read_filtered_room_state(
            client,
            room_id,
            ("m.room.create", "m.room.member", "m.room.power_levels", "m.room.encryption", *SCHEDULED_TASK_EVENT_TYPES),
        )
        if not isinstance(response, nio.RoomGetStateResponse) or response.room_id != room_id:
            logger.warning("scheduled_task_room_state_unread", room_id=room_id, error=str(response))
            return
        position = await principal.ingestion_membership_position(room_id)
        if not self._current_recovery(bot, client, position, epoch):
            return
        epoch = position.membership_epoch if position is not None else epoch
        room = room_from_state(room_id, client.user_id, response.events)
        restored = 0
        for slot in task_records(room_id, response, self.runtime_paths):
            restored += await self.restore_owned_task(bot, client, room, slot)
        if restored:
            logger.info("restored_scheduled_tasks", agent=bot.agent_name, room_id=room_id, restored_task_count=restored)
        if is_joined(room, client.user_id):
            authors = persisted_bot_user_ids(self.runtime_paths)
            for key, source in pending_legacy_events(room_id, response.events, authors).items():
                candidates.create_task(recover_source(self, bot, client, room, key, source, authors, epoch=epoch))

    async def restore_owned_task(
        self,
        bot: AgentBot,
        client: nio.AsyncClient,
        room: nio.MatrixRoom,
        task: ScheduledTaskRecord,
        *,
        legacy: tuple[dict[str, object], frozenset[str]] | None = None,
        epoch: int | None = None,
    ) -> bool:
        """Restore the bot's own slot; only conversion of a current legacy source can delegate admission."""
        if self._stopping:
            return False
        owner_id = task.owner_id or ""
        owner = entity_identity_registry(self.config_provider(), self.runtime_paths).current_entity_name_for_user_id(
            owner_id,
        )
        if owner is None:
            async with self.lend_state_writer(
                client,
                room.room_id,
                SCHEDULED_SLOT_EVENT_TYPE,
                snapshot=room if task.legacy_id is not None else None,
            ) as writer:
                can_write = (writer is not None or task.legacy_id is None) and room.power_levels.can_user_send_state(
                    (writer or client).user_id,
                    SCHEDULED_SLOT_EVENT_TYPE,
                )
            if can_write:
                await self._fail_owner_removed_task(bot, room.room_id, task.task_id, owner_id)
            else:
                logger.warning(
                    "scheduled_task_of_removed_owner_skipped",
                    room_id=room.room_id,
                    task_id=task.task_id,
                    owner_id=owner_id,
                )
            return False
        if owner != bot.agent_name and not (
            legacy is not None and await legacy_owner_is_current(self, bot, client, room, task, owner, legacy, epoch)
        ):
            return False
        return await self._restore_task(owner, client, task)

    async def _restore_task(
        self,
        owner: str,
        client: nio.AsyncClient,
        task: ScheduledTaskRecord,
    ) -> bool:
        """Start one pending task's runner under its owner, through the restoring bot's client."""
        workflow = task.workflow
        if workflow.schedule_type == "cron" and not workflow.cron_schedule:
            logger.warning("skipping_recurring_task_without_cron_schedule", task_id=task.task_id)
            return False
        if workflow.schedule_type == "once":
            if not workflow.execute_at:
                logger.warning("skipping_one_time_task_without_execution_time", task_id=task.task_id)
                return False
            missed_by = (datetime.now(UTC) - workflow.execute_at).total_seconds()
            if missed_by > _MISSED_TASK_MAX_AGE_SECONDS:
                logger.warning("Skipping ancient missed task", task_id=task.task_id, missed_by_seconds=missed_by)
                try:
                    async with scheduled_task_state_lock(client, task.room_id, task.task_id):
                        current = await _get_pending_task_record(client, task.room_id, task.task_id, self.runtime_paths)
                        if current == task:
                            running = self._runners.get(task.task_id)
                            owns_generation = (
                                running is not None
                                and not running[1].done()
                                and (running[0].room_id, running[0].owner) == (task.room_id, owner)
                            )
                            if not owns_generation:
                                await _save_task_status(client, task, "failed", writers=self)
                            return False
                except Exception:
                    logger.exception("Failed to mark ancient task as failed", task_id=task.task_id)
                    return False
                # An edit or cancellation landed after the room was read: decide on what it left.
                return current is not None and await self._restore_task(owner, client, current)
            if missed_by > 0:
                # Its runner fires once the owner finished its first sync.
                logger.warning("Restored missed one-time task", task_id=task.task_id, missed_by_seconds=missed_by)
        return self._start_runner(owner, task.task_id, workflow)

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
    ) -> None:
        """Mark one pending task failed because its owner was removed, and say so where it posts; log any failure."""
        client = bot.client
        assert client is not None
        prepared_writers = tuple(
            (peer, other) for peer in (prepared or {}).values() if (other := peer.client) is not None
        )
        try:
            async with scheduled_task_state_lock(client, room_id, task_id):
                task = await _get_pending_task_record(client, room_id, task_id, self.runtime_paths)
                if task is None:
                    return
                if task.workflow.pre_approved_call:
                    await withdraw_scheduled_call(task.execution_id, reason=_OWNER_REMOVED_REASON)
                # Only the native writer uses the prepared steward's cache; migrated authority is read by the owner.
                steward = room_steward(prepared, room_id) if prepared is not None and task.legacy_id is None else None
                prepared_client = steward.client if steward is not None else None
                await _save_task_status(
                    prepared_client or client,
                    task,
                    "failed",
                    writers=self,
                    prepared_writers=prepared_writers,
                )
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
    ) -> Iterator[nio.AsyncClient | None]:
        """Lend the client of the room's steward, or of any running bot for no room, among the bots not stopping.

        The steward reads and writes the room's schedule state for the bots and the schedule API.
        The loan counts as that bot's operation in flight, so its stop waits for it within the stop's bound.
        A stopping bot is eligible only when it is the bot whose ``own`` client asks. Removal settlement can pass
        its batch's prepared steward as that client for one state write.
        Without a cached steward, only the exact running bot supplying ``own`` can write, subject to Matrix permissions.
        """
        bots = {name: bot for name, bot in self.bots().items() if bot not in self._fenced or bot.client is own}
        running = (bot for bot in bots.values() if bot.running and bot.client is not None)
        bot = next(running, None) if room_id is None else room_steward(bots, room_id)
        if bot is None and own is not None:
            bot = next((candidate for candidate in running if candidate.client is own), None)
        if bot is None or bot.client is None:
            yield None
            return
        with self._tracked(bot):
            yield bot.client

    @asynccontextmanager
    async def lend_state_writer(
        self,
        client: nio.AsyncClient,
        room_id: str,
        event_type: str,
        *,
        snapshot: nio.MatrixRoom | None = None,
        migrated: bool = False,
        prepared_writers: Collection[tuple[object, nio.AsyncClient]] = (),
    ) -> AsyncIterator[nio.AsyncClient | None]:
        """Lend one tracked writer; only a fresh room view can authorize an uncached peer."""
        if snapshot is None and not migrated:
            with self.lend_client(room_id, client) as writer:
                yield writer
            return
        if snapshot is not None:
            prepared_writers = ()  # Conversion cannot lend a fenced client.
        else:
            try:
                async with asyncio.timeout(SCHEDULE_STATE_PROBE_TIMEOUT_SECONDS):
                    state = await read_filtered_room_state(
                        client,
                        room_id,
                        ("m.room.create", "m.room.member", "m.room.power_levels"),
                    )
            except (TimeoutError, ClientError, nio.LocalProtocolError) as exc:
                msg = f"Unable to read schedule writer authority in {room_id}: {exc}"
                raise ScheduledTaskStateReadError(msg) from exc
            if not isinstance(state, nio.RoomGetStateResponse) or state.room_id != room_id:
                msg = f"Unable to read schedule writer authority in {room_id}: {state}"
                raise ScheduledTaskStateReadError(msg)
            snapshot = room_from_state(room_id, client.user_id, state.events)
        if (
            snapshot.room_id != room_id
            or snapshot.own_user_id != client.user_id
            or not is_joined(snapshot, client.user_id)
        ):
            yield None
            return
        trusted, powers = persisted_bot_user_ids(self.runtime_paths), snapshot.power_levels
        bot = min(
            (
                peer
                for peer in self.bots().values()
                if (other := peer.client) is not None
                and other.homeserver == client.homeserver
                and other.user_id == peer.agent_user.user_id
                and other.user_id in trusted
                and is_joined(snapshot, other.user_id)
                and powers.can_user_send_state(other.user_id, event_type)
                and (
                    self._active_recovery_bot(peer, other)
                    or (
                        peer.running
                        and not self._stopping
                        and any(peer is candidate and other is loan for candidate, loan in prepared_writers)
                    )
                )
            ),
            key=lambda peer: (-powers.get_user_level(peer.agent_user.user_id), peer.agent_user.user_id),
            default=None,
        )
        if bot is None:
            yield None
            return
        with self._tracked(bot):
            yield bot.client

    def _current_bot(self, entity_name: str, *, require_live: bool) -> AgentBot | None:
        bot = self.bots().get(entity_name)
        if bot is None or bot in self._fenced or (require_live and (not bot.running or bot.client is None)):
            return None
        return bot

    def _ready_bot(self, entity_name: str) -> AgentBot | None:
        bot = self._current_bot(entity_name, require_live=True)
        return bot if bot is not None and bot.first_sync_complete else None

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

    async def _runnable_task(self) -> ScheduledTaskRecord | None:  # noqa: C901
        """Return runnable state, cancelling departed creators' tasks and retrying uncertainty."""
        runtime = self.runtime
        departed_task: ScheduledTaskRecord | None = None
        task: ScheduledTaskRecord | None = None
        while True:
            try:
                async with self.runtime.operation(self.owner) as (_bot, client):
                    task = await _get_pending_task_record(
                        client=client,
                        room_id=self.room_id,
                        task_id=self.task_id,
                        runtime_paths=runtime.runtime_paths,
                    )
                    if task is None:
                        return None
                    if departed_task != task:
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
                        current_task = await _get_pending_task_record(
                            client=client,
                            room_id=self.room_id,
                            task_id=self.task_id,
                            runtime_paths=runtime.runtime_paths,
                        )
                        if current_task is None:
                            return None
                        if current_task != departed_task:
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
        async with self.runtime.operation(self.owner) as (_bot, client):
            return client.homeserver, client.user_id

    async def _plan_occurrence(self, task: ScheduledTaskRecord, cron: str) -> RecurringOccurrence:
        workflow = task.workflow
        homeserver, sender = await self._checkpoint_identity()
        # Sampled once the owner is ready, so an owner restart's wait counts against the catch-up window. Cron has
        # second precision; normal subsecond wake-up jitter must still fire a live timer when catch-up is disabled.
        now = datetime.now(UTC).replace(microsecond=0)
        return await plan_recurring_occurrence(
            self.runtime.runtime_paths,
            homeserver=homeserver,
            sender=sender,
            room_id=self.room_id,
            task_id=task.execution_id,
            workflow_json=workflow.model_dump_json(),
            cron=cron,
            now=now,
            grace_seconds=self.runtime.config_provider().scheduler_catch_up_grace_seconds,
            cron_timezone=scheduled_cron_timezone(workflow),
        )

    async def _delivery_room_ready(self, bot: AgentBot, client: nio.AsyncClient) -> bool:
        config = self.runtime.config_provider()
        sliding = config.matrix_sync.mode == "sliding"
        room = client.rooms.get(self.room_id)
        # Publication can precede policy reconciliation, and only the sender's own cache can prove encryption.
        awaiting_encryption = False
        if (room is None or not room.encrypted) and (managed_keys := config.managed_room_keys()):
            awaiting_encryption = any(
                key in managed_keys and mapped.room_id == self.room_id and resolve_room_policy(config, key).encrypted
                for key, mapped in matrix_state_for_runtime(self.runtime.runtime_paths).rooms.items()
            )
        if room is None and not sliding and not awaiting_encryption:
            return True  # Classic can deliver through its uncached HTTP path.
        try:
            if room is not None and not awaiting_encryption and await bot.has_initial_room_state(self.room_id):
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
            async with self.runtime.operation(self.owner) as (bot, client):
                ready = await self._delivery_room_ready(bot, client)
            # Slow revalidation cannot retroactively delay the first immediately ready probe.
            ready_at = datetime.now(UTC) if expire_unsent and ready and not waited else None
            if await self._runnable_task() != task:
                return None
            if self.runtime._ready_bot(self.owner) is not bot:
                waited = True
                continue
            # Preserve the age policy for already-ready sends, but expire a one-shot delayed by room readiness.
            if (
                expire_unsent
                and (waited or not ready or delay >= -_MISSED_TASK_MAX_AGE_SECONDS)
                and ((ready_at or datetime.now(UTC)) - when).total_seconds() > _MISSED_TASK_MAX_AGE_SECONDS
            ):
                return "expired"
            if ready:
                return bot
            # A selected cron remains due across this wait, even when catch-up is disabled.
            waited = True
            await asyncio.sleep(_TASK_STATE_POLL_INTERVAL_SECONDS)

    async def _execute(
        self,
        task: ScheduledTaskRecord,
        occurrence: RecurringOccurrence | None = None,
        *,
        sender: AgentBot,
    ) -> scheduling_executor.ScheduledWorkflowOutcome:
        if self.runtime._ready_bot(self.owner) is not sender:
            return scheduling_executor.ScheduledWorkflowOutcome(status="retry")
        async with self.runtime.operation(self.owner) as (bot, client):
            return await scheduling_executor.execute_scheduled_workflow(
                client,
                task.workflow,
                self.runtime.config_provider(),
                self.runtime.runtime_paths,
                bot.conversation_reader,
                self.runtime.hooks,
                task.execution_id,
                bot.hook_context.matrix_admin(),
                occurrence=occurrence,
                owner_stopped=lambda: bot in self.runtime._fenced,
            )

    async def _send_failure_notice(self, target: MessageTarget, message: str) -> None:
        async with self.runtime.operation(self.owner) as (bot, client):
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
        paths = self.runtime.runtime_paths
        loop = asyncio.get_running_loop()
        give_up_at = loop.time() + _STATUS_WRITE_RETRY_SECONDS
        while True:
            async with self.runtime.operation(self.owner) as (_bot, client):
                try:
                    async with scheduled_task_state_lock(client, self.room_id, self.task_id):
                        stored = await _get_pending_task_record(client, task.room_id, task.task_id, paths)
                        if stored != task:
                            self.runtime._runner_finished(self.task_id)
                            if stored is not None:
                                self.runtime._start_runner(self.owner, self.task_id, stored.workflow)
                            return
                        await _save_task_status(client, task, status, writers=self.runtime)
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
                        occurrence = await self._plan_occurrence(latest_task, cron_string)
                    except RecurringCheckpointUnavailableError:
                        await asyncio.sleep(_TASK_STATE_POLL_INTERVAL_SECONDS)
                        continue
                    sender = await self._wait_until_due(latest_task, occurrence.checkpoint.next_run_at)
                    if sender is None or sender == "expired":
                        continue

                    outcome = await self._execute(latest_task, occurrence, sender=sender)
                    if outcome.status in {"retry", "held"}:
                        await asyncio.sleep(_TASK_STATE_POLL_INTERVAL_SECONDS)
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
                        await _arm_scheduled_call(latest_task.execution_id, workflow, self.runtime.config_provider())
                        if workflow.pre_approved_call
                        else "none"
                    )
                    if approval_state == "denied":
                        logger.info("scheduled_tool_call_skipped_after_denial", task_id=task_id)
                        final_status = "cancelled"
                    else:
                        outcome = await self._execute(latest_task, sender=sender)
                        if outcome.status == "retry":
                            # Its owner stopped under the send; the replacement sends it under the same transaction ID.
                            continue
                        if approval_state == "armed" and outcome.status != "delivered":
                            await _withdraw_unsent_scheduled_call(latest_task.execution_id)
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
                if approval_state == "armed" and latest_pending_task is not None:
                    await _withdraw_unsent_scheduled_call(latest_pending_task.execution_id)
                if workflow.room_id:
                    error_message = f"❌ One-time task failed: {workflow.description}\nTask ID: `{task_id}`\nError: {failure_text(e)}"
                    await self._send_failure_notice(current_target, error_message)
                if latest_pending_task is not None:
                    await self._save_status(latest_pending_task, "failed")
        finally:
            self.runtime._runner_finished(task_id)


async def _get_pending_task_record(
    client: nio.AsyncClient,
    room_id: str,
    task_id: str,
    runtime_paths: RuntimePaths,
) -> ScheduledTaskRecord | None:
    """Return the latest pending task state for a task id, if it still exists."""
    task_record = await get_scheduled_task(
        client=client,
        room_id=room_id,
        task_id=task_id,
        runtime_paths=runtime_paths,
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
    prepared_writers: Collection[tuple[object, nio.AsyncClient]] = (),
) -> None:
    """Persist a task's new status, keeping its stored owner, without touching its runner."""
    await persist_scheduled_task_state(
        client,
        replace(task, status=status),
        config=writers.config_provider(),
        writers=writers,
        prepared_writers=prepared_writers,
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
