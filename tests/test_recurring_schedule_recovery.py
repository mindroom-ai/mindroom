"""Recurring schedules preserve due work across process restarts."""

from __future__ import annotations

import asyncio
import json
from contextlib import suppress
from datetime import UTC, datetime, timedelta
from sqlite3 import OperationalError
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock

import aiohttp
import nio
import pytest
from structlog.testing import capture_logs

from mindroom.config.main import Config
from mindroom.config.plugin import PluginEntryConfig
from mindroom.constants import ORIGINAL_SENDER_KEY, ROUTER_AGENT_NAME, SOURCE_KIND_KEY
from mindroom.dispatch_source import (
    SCHEDULED_SOURCE_KIND,
    SILENT_SCHEDULE_SOURCE_KIND,
    TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
)
from mindroom.event_journal.identity import journal_principal_id
from mindroom.event_journal.journal import ScheduledWakeEvidence
from mindroom.event_journal.models import EventClass, EventKind, InboundEvent
from mindroom.event_journal.store import EventJournalStore
from mindroom.hooks.decorators import hook
from mindroom.hooks.registry import HookRegistry, HookRegistryState
from mindroom.hooks.types import EVENT_SCHEDULE_FIRED
from mindroom.matrix import client_delivery
from mindroom.matrix.large_messages import MatrixEventTooLargeError
from mindroom.matrix.users import AgentMatrixUser
from mindroom.matrix_content_keys import ROUTE_EVENT_TYPE, SCHEDULED_TASK_ID_KEY, SILENT_SCHEDULE_RUN_CONTENT_KEY
from mindroom.requester_identity import INTERNAL_USER_ENTITY_NAME
from mindroom.response_sources import ResponseSources
from mindroom.scheduling import executor as scheduling_executor
from mindroom.scheduling import recurring_schedule
from mindroom.scheduling import runtime as scheduling
from mindroom.scheduling.slots import schedule_address
from mindroom.scheduling.tasks import CronSchedule, ScheduledWorkflow, scheduled_cron_timezone
from tests.bot_helpers import make_test_agent_bot
from tests.reply_span_helpers import seed_finished_reply
from tests.runtime_fakes import ready_runtime
from tests.runtime_fixture_helpers import test_runtime_paths as runtime_paths
from tests.scheduling_helpers import (
    NATIVE_SLOT_ID,
    persist_schedule_writer,
    run_cron_task,
    scheduled_task_runtime,
    scheduling_bot,
    serve_task_state_events,
    task_runner,
)
from tests.support.delivery import delivered_matrix_event, delivered_matrix_side_effect

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from pathlib import Path

    from mindroom.hooks.context import ScheduleFiredContext
    from mindroom.hooks.registry import HookRegistryLifetime
    from mindroom.hooks.types import HookCallback
    from mindroom.scheduling.recurring_schedule import RecurringOccurrence


def schedule_hooks(callback: HookCallback) -> HookRegistryLifetime:
    """Return the scheduled-task runtime's view of a hook registry holding one real hook."""
    plugin = SimpleNamespace(
        name="schedule-test",
        discovered_hooks=(callback,),
        discovered_automations=(),
        entry_config=PluginEntryConfig(path="./schedule-test"),
        plugin_order=0,
    )
    return HookRegistryState(HookRegistry.from_plugins([plugin])).lifetime()


class Clock:
    """Control wall time and stop a runner when it reaches its next wait."""

    now = datetime(2026, 1, 15, 6, 58, tzinfo=UTC)

    def utcnow(self, _tz: object = None) -> datetime:
        """Return the controlled aware time."""
        return self.now

    async def sleep(self, _delay: float) -> None:
        """Stop at the next timer boundary without advancing wall time."""
        raise asyncio.CancelledError


def workflow(hour: str = "7") -> ScheduledWorkflow:
    """Make a daily task with synthetic room and requester identities."""
    return ScheduledWorkflow(
        schedule_type="cron",
        cron_schedule=CronSchedule(minute="0", hour=hour),
        message="Summarize the latest updates",
        description="Daily summary",
        room_id="!room:example.org",
        created_by="@user:example.org",
        new_thread=True,
    )


def close_owner_session(client: AsyncMock) -> None:
    """Do to a fake client what a stopping bot's closed ingestion session does to a real one."""
    client._durable_session = SimpleNamespace(closed=True)


def client_for(task: ScheduledWorkflow, *, task_id: str = "daily") -> AsyncMock:
    """Fake only Matrix IO; keep task parsing and runner behavior real."""
    client = AsyncMock()
    client.user_id = "@router:example.org"
    client.device_id = "TEST_DEVICE"
    client.homeserver = "https://example.org"
    client.rooms = {"!room:example.org": nio.MatrixRoom("!room:example.org", client.user_id)}
    event_type, key = schedule_address(task_id)
    client.room_get_state_event.return_value = nio.RoomGetStateEventResponse.from_dict(
        {
            "workflow": task.model_dump_json(),
            "status": "pending",
            "task_id": task_id,
            "revision": "r",
            "owner": client.user_id,
        },
        room_id="!room:example.org",
        event_type=event_type,
        state_key=key,
    )

    async def read_state(room_id: str, event_type: str, state_key: str = "") -> nio.RoomGetStateEventResponse:
        if event_type == "m.room.member":
            assert state_key == task.created_by
            return nio.RoomGetStateEventResponse({"membership": "join"}, event_type, state_key, room_id)
        return client.room_get_state_event.return_value

    client.room_get_state_event.side_effect = read_state
    serve_task_state_events(client, sender=client.user_id)
    return client


async def plan_at(
    tmp_path: Path,
    task: ScheduledWorkflow,
    now: datetime,
    grace: int = 3600,
) -> RecurringOccurrence:
    """Exercise checkpoint planning at an explicit time without starting a timer."""
    assert task.cron_schedule is not None
    return await recurring_schedule.plan_recurring_occurrence(
        runtime_paths(tmp_path),
        homeserver="https://example.org",
        sender="@router:example.org",
        room_id="!room:example.org",
        task_id="daily",
        workflow_json=task.model_dump_json(),
        cron=task.cron_schedule.to_cron_string(),
        now=now,
        grace_seconds=grace,
        cron_timezone=scheduled_cron_timezone(task),
    )


async def run_until_wait(
    task: ScheduledWorkflow,
    client: AsyncMock,
    tmp_path: Path,
    config: Config | None = None,
    hooks: HookRegistryLifetime | None = None,
    *,
    task_id: str = "daily",
    complete_occurrence: Callable[..., Awaitable[None]] = recurring_schedule.complete_recurring_occurrence,
) -> None:
    """Run the production scheduler until it sleeps or finishes a delivery."""
    paths = runtime_paths(tmp_path)
    persist_schedule_writer(paths, client.user_id)
    with suppress(asyncio.CancelledError):
        await run_cron_task(
            client,
            task_id,
            task,
            config or Config(),
            paths,
            AsyncMock(),
            hooks=hooks,
            complete_occurrence=complete_occurrence,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("task_id", ["daily", "s1_abc_defghijklmno_ABC_DEFGHIJKLMNO"])
async def test_restart_catches_recent_daily_run_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    task_id: str,
) -> None:
    """Recomputing from restart time would lose the due run; losing its ACK would duplicate it."""
    clock = Clock()
    monkeypatch.setattr(scheduling, "datetime", type("Time", (datetime,), {"now": staticmethod(clock.utcnow)}))
    monkeypatch.setattr(asyncio, "sleep", clock.sleep)
    sent = AsyncMock(side_effect=delivered_matrix_side_effect("$trigger"))
    monkeypatch.setattr(client_delivery, "send_frozen_outcome", sent)
    task = workflow()
    client = client_for(task, task_id=task_id)

    await run_until_wait(task, client, tmp_path, task_id=task_id)
    clock.now = datetime(2026, 1, 15, 7, 1, tzinfo=UTC)
    await run_until_wait(task, client, tmp_path, task_id=task_id)
    assert sent.await_count == 1

    await run_until_wait(task, client, tmp_path, task_id=task_id)
    assert sent.await_count == 1


@pytest.mark.asyncio
async def test_future_schedule_does_not_fire_during_recovery(tmp_path: Path) -> None:
    """Catch-up must leave a later daily occurrence waiting."""
    task = workflow("8")
    before = await plan_at(tmp_path, task, datetime(2026, 1, 15, 6, 58, tzinfo=UTC))
    recovered = await plan_at(tmp_path, task, datetime(2026, 1, 15, 7, 1, tzinfo=UTC))
    assert recovered == before
    assert recovered.checkpoint.next_run_at == datetime(2026, 1, 15, 8, 0, tzinfo=UTC)


@pytest.fixture
def controlled_clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    """Control scheduler time while leaving its persistence and delivery real."""
    clock = Clock()
    monkeypatch.setattr(scheduling, "datetime", type("Time", (datetime,), {"now": staticmethod(clock.utcnow)}))
    monkeypatch.setattr(asyncio, "sleep", clock.sleep)
    return clock


@pytest.mark.asyncio
@pytest.mark.parametrize(("skip_if_running", "silent"), [(False, False), (True, False), (True, True)])
async def test_cron_overlap_uses_pending_responder_handoff(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    controlled_clock: Clock,
    skip_if_running: bool,
    silent: bool,
) -> None:
    """An admitted handoff outlives its steward, but only on the addressed responder."""
    task = workflow().model_copy(update={"skip_if_running": skip_if_running, "silent": silent})
    client = client_for(task)
    paths = runtime_paths(tmp_path)
    persist_schedule_writer(paths, client.user_id)
    fires: list[str] = []

    @hook(EVENT_SCHEDULE_FIRED)
    async def record_fire(ctx: ScheduleFiredContext) -> None:
        fires.append(ctx.correlation_id)

    assert task.room_id is not None
    config = Config.model_validate(
        {
            "agents": {name: {"display_name": name.title()} for name in ("steward", "worker", "observer")},
            "mindroom_user": {"username": "human"},
        },
    )
    human, retired = "@human:example.org", "@retired:example.org"
    steward, worker, observer = "@steward:example.org", "@worker:example.org", "@observer:example.org"
    for name, user_id in (
        (INTERNAL_USER_ENTITY_NAME, human),
        ("retired", retired),
        ("steward", steward),
        ("worker", worker),
        ("observer", observer),
    ):
        persist_schedule_writer(paths, user_id, entity_name=name)
    runner = task_runner(
        client,
        "daily",
        task.room_id,
        config,
        paths,
        config_provider=lambda: config,
        hooks=schedule_hooks(record_fire),
    )
    sent = AsyncMock(return_value=delivered_matrix_event("$trigger"))
    monkeypatch.setattr(client_delivery, "send_frozen_outcome", sent)

    async def run() -> None:
        with suppress(asyncio.CancelledError):
            await runner.run_cron(task)

    journal = EventJournalStore.open_sqlite(tmp_path / "overlap.db")
    runner.runtime.event_journal = lambda: journal
    principal = journal.principal(journal_principal_id("worker", worker))
    watching = journal.principal(journal_principal_id("observer", observer))

    def source(event_id: str, sender: str, kind: EventKind, content: dict[str, object]) -> InboundEvent:
        return InboundEvent(
            event_id=event_id,
            room_id=runner.room_id,
            thread_id=None,
            kind=kind,
            event_class=EventClass.ACTIONABLE,
            sender=sender,
            origin_server_ts=1,
            source={"content": content},
        )

    def direct(event_id: str, sender: str, task_id: str) -> InboundEvent:
        return source(
            event_id,
            sender,
            EventKind.MESSAGE,
            {
                SOURCE_KIND_KEY: SCHEDULED_SOURCE_KIND,
                SCHEDULED_TASK_ID_KEY: task_id,
            },
        )

    identity = (
        {SOURCE_KIND_KEY: SILENT_SCHEDULE_SOURCE_KIND, SILENT_SCHEDULE_RUN_CONTENT_KEY: {"task_id": "daily"}}
        if silent
        else {SOURCE_KIND_KEY: TRUSTED_INTERNAL_RELAY_SOURCE_KIND, SCHEDULED_TASK_ID_KEY: "daily"}
    )
    handoff = source(
        "$handoff",
        steward,
        EventKind.ROUTE,
        {
            **identity,
            ROUTE_EVENT_TYPE: {"entity": worker, "event_ids": ["$trigger"]},
        },
    )
    try:
        await principal.admit(direct("$human", human, "daily"))
        await principal.admit(direct("$retired", retired, "daily"))
        await principal.admit(direct("$other-schedule", client.user_id, "other"))
        await run()
        controlled_clock.now = datetime(2026, 1, 15, 7, 0, tzinfo=UTC)
        await run()
        assert sent.await_count == len(fires) == 1

        await principal.admit(handoff)
        await watching.admit(handoff)
        config = config.model_copy(update={"agents": {name: config.agents[name] for name in ("worker", "observer")}})
        controlled_clock.now += timedelta(days=1)
        await run()
        assert sent.await_count == len(fires) == (1 if skip_if_running else 2)

        await principal.settle_many(("$handoff",))
        controlled_clock.now += timedelta(days=1)
        await run()
        assert sent.await_count == len(fires) == (2 if skip_if_running else 3)
    finally:
        await journal.close()


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize(
    ("mentions", "pending", "finished", "overlap", "recipient_state", "peer_visibility", "unavailable"),
    [
        pytest.param(("human",), ("peer",), None, False, "ready", "joined", None, id="human-only"),
        pytest.param(("lead",), ("peer",), None, False, "ready", "joined", None, id="settled-agent"),
        pytest.param(("lead",), ("lead", "peer"), None, True, "ready", "joined", None, id="pending-agent"),
        pytest.param((), ("peer",), None, True, "ready", "joined", None, id="ambient-queued"),
        pytest.param((), ("peer",), "lead", False, "ready", "joined", None, id="ambient-ended"),
        pytest.param(("lead", "peer"), ("peer",), "lead", False, "ready", "joined", None, id="ad-hoc"),
        pytest.param(
            ("lead", "peer", "ops"),
            ("peer", "ops"),
            "lead",
            False,
            "ready",
            "joined",
            None,
            id="mixed-ad-hoc",
        ),
        pytest.param(("lead", "ops"), ("ops",), "lead", True, "ready", "joined", None, id="team-and-agent"),
        pytest.param(("ops", "dev"), ("ops",), "dev", True, "ready", "joined", None, id="two-teams"),
        pytest.param(("human",), ("peer",), None, True, "no-room", "joined", None, id="uncached"),
        pytest.param(("human",), ("peer",), None, False, "absent", "joined", None, id="absent-human-only"),
        pytest.param(("human",), ("peer",), None, False, "offline", "joined", None, id="offline-human-only"),
        pytest.param(("lead",), ("peer",), None, False, "fenced", "joined", None, id="fenced-settled-agent"),
        pytest.param((), ("peer",), "lead", False, "unsynced", "joined", None, id="unsynced-ambient-ended"),
        pytest.param(
            ("lead", "ops"),
            ("peer",),
            None,
            False,
            "no-recipient-room",
            "joined",
            None,
            id="uncached-observer",
        ),
        pytest.param(("peer",), ("peer",), None, True, "absent", "joined", None, id="absent-pending-agent"),
        pytest.param(("lead", "ops"), ("ops",), "lead", True, "fenced", "joined", None, id="fenced-team-and-agent"),
        pytest.param((), ("peer",), None, True, "absent", "joined", None, id="absent-ambient-queued"),
        pytest.param(("lead", "peer"), ("peer",), "lead", False, "absent", "joined", None, id="absent-ad-hoc"),
        pytest.param(
            ("lead", "peer"),
            ("peer",),
            "lead",
            False,
            "ready",
            "joined",
            "lead",
            id="ad-hoc-no-reelection",
        ),
        pytest.param(
            ("lead", "peer", "ops"),
            ("peer", "ops"),
            "lead",
            False,
            "fenced",
            "joined",
            None,
            id="fenced-mixed-ad-hoc",
        ),
        pytest.param(
            ("lead", "peer", "ops"),
            ("peer",),
            "ops",
            True,
            "absent",
            "joined",
            "backup",
            id="mixed-other-reply",
        ),
        pytest.param(
            ("lead", "peer", "ops"),
            ("ops",),
            "lead",
            True,
            "ready",
            "joined",
            "backup",
            id="mixed-reject-owed",
        ),
        pytest.param(
            ("lead", "peer", "ops"),
            ("ops",),
            "lead",
            True,
            "fenced",
            "joined",
            "backup",
            id="mixed-reject-fenced",
        ),
        pytest.param(
            ("lead", "peer"),
            ("ops",),
            "backup",
            False,
            "absent",
            "both-offroom",
            None,
            id="untagged-fallback",
        ),
        pytest.param(
            ("lead", "peer", "ops"),
            ("dev",),
            "ops",
            False,
            "absent",
            "teams-only",
            "dev",
            id="tagged-team-fallback",
        ),
        pytest.param(("lead", "peer"), ("peer",), None, True, "absent", "joined", None, id="absent-ad-hoc-queued"),
        pytest.param(("ops", "dev"), ("ops",), "dev", True, "offline", "joined", None, id="offline-two-teams"),
        pytest.param(
            ("lead", "peer", "ops"),
            ("ops",),
            "lead",
            False,
            "fenced",
            "visible",
            None,
            id="visible-offroom-peer",
        ),
        pytest.param(
            ("lead", "peer", "ops"),
            ("ops",),
            "lead",
            True,
            "fenced",
            "hidden",
            None,
            id="hidden-offroom-peer",
        ),
    ],
)
async def test_cron_overlap_ignores_direct_copies_with_no_reply_owed(
    tmp_path: Path,
    journal_store: EventJournalStore,
    mentions: tuple[str, ...],
    pending: tuple[str, ...],
    finished: str | None,
    overlap: bool,
    recipient_state: str,
    peer_visibility: str,
    unavailable: str | None,
) -> None:
    """A busy observer does not own a reminder or an addressed wake settled without a reply."""
    task = workflow()
    client, paths = client_for(task), runtime_paths(tmp_path)
    human = task.created_by
    assert human is not None
    config = Config.model_validate(
        {
            "agents": {
                "backup": {"display_name": "Backup", "access": {"users": [human]}},
                "lead": {"display_name": "Lead", "access": {"users": [human]}},
                "peer": {"display_name": "Peer", "access": {"users": [] if peer_visibility == "hidden" else [human]}},
            },
            "teams": {
                name: {
                    "display_name": name,
                    "role": name,
                    "agents": ["lead", "peer", "backup"],
                    "access": {"users": [human]},
                }
                for name in ("ops", "dev")
            },
        },
    )
    users = {name: f"@{name}:example.org" for name in (*config.agents, *config.teams)}
    actors = {ROUTER_AGENT_NAME: client.user_id, **users}
    for name, user in actors.items():
        persist_schedule_writer(paths, user, entity_name=name)
    assert task.room_id is not None
    runner = task_runner(client, "daily", task.room_id, config, paths)
    orchestrator = ready_runtime(config, paths, journal_store=journal_store)
    bots = {}
    room = client.rooms[task.room_id]
    room.add_member(human, human, None)
    room.members_synced = True
    for name, user in actors.items():
        room.add_member(user, name, None)
        bot = make_test_agent_bot(AgentMatrixUser(name, user, name, None), orchestrator=orchestrator)
        bot.client = client
        bot.running = bot._first_sync_done = True
        bots[name] = bot
    offroom = {
        "both-offroom": ("lead", "peer"),
        "teams-only": ("lead", "peer", "backup"),
        "visible": ("peer",),
        "hidden": ("peer",),
    }
    for name in offroom.get(peer_visibility, ()):
        room.remove_member(users[name])
    runner.runtime.bots = lambda: bots
    recipient = bots[pending[-1]]
    recipient.running = recipient_state != "offline"
    orchestrator.unavailable.update((unavailable,) if unavailable else ())
    recipient._first_sync_done = recipient_state != "unsynced"
    if recipient_state == "absent":
        del bots[pending[-1]]
    elif recipient_state == "fenced":
        runner.runtime._fenced.add(recipient)
    elif recipient_state in {"no-recipient-room", "no-room"}:
        recipient.client = client_for(task) if recipient_state == "no-recipient-room" else client
        recipient.client.rooms.clear()

    wake = InboundEvent(
        event_id="$wake",
        room_id=task.room_id,
        thread_id=None,
        kind=EventKind.MESSAGE,
        event_class=EventClass.ACTIONABLE,
        sender=client.user_id,
        origin_server_ts=1,
        source={
            "content": {
                SOURCE_KIND_KEY: SCHEDULED_SOURCE_KIND,
                SCHEDULED_TASK_ID_KEY: "daily",
                ORIGINAL_SENDER_KEY: human,
                "m.mentions": {
                    "user_ids": [human if name == "human" else users[name] for name in mentions],
                },
            },
        },
    )
    principals = {name: journal_store.principal(journal_principal_id(name, user)) for name, user in users.items()}
    for name, store in principals.items():
        await store.admit(wake)
        if name not in pending:
            await store.settle_many((wake.event_id,))
    if finished is not None:
        await seed_finished_reply(
            principals[finished],
            "$answer",
            room_id=task.room_id,
            thread_id=None,
            sources=ResponseSources((wake.event_id,), (wake.event_id,)),
            entity_name=finished,
        )
    assert await runner._has_pending_wake(journal_store, sender=bots[ROUTER_AGENT_NAME]) is overlap


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["sqlite", "postgres"])
async def test_cron_overlap_probe_retries_operational_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    controlled_clock: Clock,
    backend: str,
) -> None:
    """A transient journal outage defers an unprepared tick rather than firing or killing the runner."""
    task = workflow().model_copy(update={"skip_if_running": True})
    client = client_for(task)
    paths = runtime_paths(tmp_path)
    persist_schedule_writer(paths, client.user_id)
    assert task.room_id is not None
    config = Config(scheduler_catch_up_grace_seconds=0)
    runner = task_runner(client, "daily", task.room_id, config, paths)
    journal = Mock(spec=EventJournalStore)
    error_type = OperationalError if backend == "sqlite" else pytest.importorskip("psycopg").OperationalError
    journal.scheduled_wake_evidence.side_effect = [error_type("busy"), ScheduledWakeEvidence()]
    runner.runtime.event_journal = lambda: journal
    sent = AsyncMock(return_value=delivered_matrix_event("$trigger"))
    monkeypatch.setattr(client_delivery, "send_frozen_outcome", sent)
    with suppress(asyncio.CancelledError):
        await runner.run_cron(task)
    due = datetime(2026, 1, 15, 7, 0, tzinfo=UTC)
    controlled_clock.now = due

    async def wait_once(delay: float) -> None:
        if controlled_clock.now == due:
            assert delay == 30
            sent.assert_not_awaited()
            controlled_clock.now += timedelta(seconds=delay)
        else:
            await controlled_clock.sleep(delay)

    monkeypatch.setattr(asyncio, "sleep", wait_once)
    with suppress(asyncio.CancelledError):
        await runner.run_cron(task)
    assert journal.scheduled_wake_evidence.await_count == 2
    sent.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("restart", "grace", "fires"),
    [
        (datetime(2026, 1, 15, 7, 59, 59, tzinfo=UTC), 3600, 1),
        (datetime(2026, 1, 15, 8, 0, tzinfo=UTC), 3600, 1),
        (datetime(2026, 1, 15, 8, 0, 1, tzinfo=UTC), 3600, 0),
        (datetime(2026, 1, 15, 7, 1, tzinfo=UTC), 0, 0),
        (datetime(2026, 1, 15, 9, 0, tzinfo=UTC), 7200, 1),
    ],
)
async def test_catch_up_grace(
    tmp_path: Path,
    restart: datetime,
    grace: int,
    fires: int,
) -> None:
    """Boundary and custom grace values determine whether overdue work remains due."""
    task = workflow()
    await plan_at(tmp_path, task, datetime(2026, 1, 15, 6, 58, tzinfo=UTC), grace)
    occurrence = await plan_at(tmp_path, task, restart, grace)
    expected = datetime(2026, 1, 15 if fires else 16, 7, 0, tzinfo=UTC)
    assert occurrence.checkpoint.next_run_at == expected
    assert (occurrence.checkpoint.next_run_at <= restart) == bool(fires)
    assert await plan_at(tmp_path, task, restart, grace) == occurrence


@pytest.mark.asyncio
async def test_first_adoption_does_not_replay_unknown_history(tmp_path: Path) -> None:
    """An old schedule without a checkpoint may already have fired before upgrade."""
    occurrence = await plan_at(tmp_path, workflow(), datetime(2026, 1, 15, 7, 1, tzinfo=UTC))
    assert occurrence.checkpoint.next_run_at == datetime(2026, 1, 16, 7, 0, tzinfo=UTC)


@pytest.mark.asyncio
async def test_multiple_missed_occurrences_coalesce(tmp_path: Path) -> None:
    """A frequent schedule resumes once at the latest missed slot and keeps its cadence."""
    task = workflow()
    task.cron_schedule = CronSchedule(minute="*/10")
    await plan_at(tmp_path, task, datetime(2026, 1, 15, 6, 58, tzinfo=UTC))
    occurrence = await plan_at(tmp_path, task, datetime(2026, 1, 15, 7, 37, tzinfo=UTC))
    assert occurrence.checkpoint.next_run_at == datetime(2026, 1, 15, 7, 30, tzinfo=UTC)
    assert occurrence.checkpoint.last_skipped_at == datetime(2026, 1, 15, 7, 20, tzinfo=UTC)
    assert occurrence.checkpoint.skip_reason
    await recurring_schedule.complete_recurring_occurrence(
        occurrence,
        "*/10 * * * *",
        datetime(2026, 1, 15, 7, 37, tzinfo=UTC),
    )
    following = await plan_at(tmp_path, task, datetime(2026, 1, 15, 7, 37, tzinfo=UTC))
    assert following.checkpoint.next_run_at == datetime(2026, 1, 15, 7, 40, tzinfo=UTC)
    assert following.checkpoint.last_skipped_at == datetime(2026, 1, 15, 7, 20, tzinfo=UTC)


@pytest.mark.asyncio
@pytest.mark.parametrize("silent", [False, True])
@pytest.mark.parametrize("crash_after_accept", [False, True])
async def test_crash_retry_reuses_frozen_trigger(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    controlled_clock: Clock,
    silent: bool,
    crash_after_accept: bool,
) -> None:
    """A crash on either side of Matrix acceptance must retain one trigger identity and payload."""
    task = workflow()
    task.silent = silent
    client = client_for(task)
    accepted: dict[str, dict[str, object]] = {}
    attempts: list[str] = []
    fail = True

    async def send(
        _client: object,
        _room: str,
        content: dict[str, object],
        **kwargs: object,
    ) -> object:
        nonlocal fail
        transaction_id = str(kwargs["transaction_id"])
        attempts.append(transaction_id)
        if not fail or crash_after_accept:
            if transaction_id in accepted:
                assert accepted[transaction_id] == content
            accepted.setdefault(transaction_id, content.copy())
        if fail:
            fail = False
            raise asyncio.CancelledError
        return await delivered_matrix_side_effect("$trigger")(_client, _room, content)

    monkeypatch.setattr(client_delivery, "send_frozen_outcome", send)
    await run_until_wait(task, client, tmp_path)
    controlled_clock.now = datetime(2026, 1, 15, 7, 1, tzinfo=UTC)
    await run_until_wait(task, client, tmp_path)
    controlled_clock.now = datetime(2026, 1, 15, 7, 2, tzinfo=UTC)
    await run_until_wait(task, client, tmp_path)
    await run_until_wait(task, client, tmp_path)
    assert len(accepted) == 1
    assert len(attempts) == 2
    assert attempts[0] == attempts[1]


@pytest.mark.asyncio
async def test_crash_after_send_before_checkpoint_does_not_duplicate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    controlled_clock: Clock,
) -> None:
    """Losing the local delivery acknowledgement must resend only the same transaction."""
    task = workflow()
    client = client_for(task)
    sent = AsyncMock(side_effect=delivered_matrix_side_effect("$trigger"))
    monkeypatch.setattr(client_delivery, "send_frozen_outcome", sent)
    await run_until_wait(task, client, tmp_path)
    controlled_clock.now = datetime(2026, 1, 15, 7, 1, tzinfo=UTC)
    await run_until_wait(
        task,
        client,
        tmp_path,
        complete_occurrence=AsyncMock(side_effect=asyncio.CancelledError),
    )
    await run_until_wait(task, client, tmp_path)
    await run_until_wait(task, client, tmp_path)
    assert sent.await_count == 2
    assert sent.await_args_list[0].kwargs["transaction_id"] == sent.await_args_list[1].kwargs["transaction_id"]
    assert sent.await_args_list[0].args[2] == sent.await_args_list[1].args[2]


@pytest.mark.asyncio
async def test_policy_edit_preserves_frozen_transaction_and_device_hold(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    controlled_clock: Clock,
) -> None:
    """Editing just the overlap policy must not discard a prepared delivery or its device hold."""
    task = workflow()
    client = client_for(task)
    sent = AsyncMock(side_effect=asyncio.CancelledError)
    monkeypatch.setattr(client_delivery, "send_frozen_outcome", sent)
    await run_until_wait(task, client, tmp_path)
    controlled_clock.now = datetime(2026, 1, 15, 7, 1, tzinfo=UTC)
    await run_until_wait(task, client, tmp_path)
    assert sent.await_count == 1
    updated_task = task.model_copy(update={"skip_if_running": True})
    edited = client_for(updated_task)
    edited.room_get_state_event.return_value.content["revision"] = "edited"
    assert updated_task.room_id is not None
    runner = task_runner(edited, "daily", updated_task.room_id, Config(), runtime_paths(tmp_path))
    journal = Mock(spec=EventJournalStore)
    runner.runtime.event_journal = lambda: journal
    edited.device_id = "REPLACEMENT_DEVICE"
    with suppress(asyncio.CancelledError):
        await runner.run_cron(updated_task)
    assert sent.await_count == 1
    edited.device_id = client.device_id
    with suppress(asyncio.CancelledError):
        await runner.run_cron(updated_task)
    journal.scheduled_wake_evidence.assert_not_awaited()
    assert sent.await_count == 2
    first, retry = sent.await_args_list
    assert first.kwargs["transaction_id"] == retry.kwargs["transaction_id"]
    assert first.args[2] == retry.args[2]


@pytest.mark.asyncio
async def test_edit_during_downtime_does_not_replay_previous_definition(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    controlled_clock: Clock,
) -> None:
    """Editing an overdue task establishes a new cursor instead of firing stale work."""
    task = workflow()
    client = client_for(task)
    sent = AsyncMock(side_effect=delivered_matrix_side_effect("$trigger"))
    monkeypatch.setattr(client_delivery, "send_frozen_outcome", sent)
    await run_until_wait(task, client, tmp_path)
    controlled_clock.now = datetime(2026, 1, 15, 7, 1, tzinfo=UTC)
    task.message = "Summarize a different topic"
    await run_until_wait(task, client_for(task), tmp_path)
    assert sent.await_count == 0


@pytest.mark.asyncio
async def test_cancelled_task_never_replays_pending_trigger(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    controlled_clock: Clock,
) -> None:
    """Cancellation in authoritative room state fences a previously attempted send."""
    task = workflow()
    client = client_for(task)
    sent = AsyncMock(side_effect=asyncio.CancelledError)
    monkeypatch.setattr(client_delivery, "send_frozen_outcome", sent)
    await run_until_wait(task, client, tmp_path)
    controlled_clock.now = datetime(2026, 1, 15, 7, 1, tzinfo=UTC)
    await run_until_wait(task, client, tmp_path)
    client.room_get_state_event.return_value = nio.RoomGetStateEventResponse.from_dict(
        {"workflow": task.model_dump_json(), "status": "cancelled"},
        room_id="!room:example.org",
        event_type="com.mindroom.scheduled.task",
        state_key="daily",
    )
    await run_until_wait(task, client, tmp_path)
    assert sent.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("wait_for_state", [False, True])
async def test_live_timer_fires_with_catch_up_disabled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    controlled_clock: Clock,
    wait_for_state: bool,
) -> None:
    """Disabling restart catch-up must not drop a live timer selected before the sender's room state arrives."""
    due = datetime(2026, 1, 15, 7, 0, tzinfo=UTC)
    task = workflow()
    client = client_for(task, task_id=NATIVE_SLOT_ID)
    bot = scheduling_bot(client)
    bot.has_initial_room_state = AsyncMock(return_value=not wait_for_state)
    config = Config.model_validate({"scheduler_catch_up_grace_seconds": 0, "matrix_sync": {"mode": "sliding"}})
    paths = runtime_paths(tmp_path)
    persist_schedule_writer(paths, client.user_id)
    runtime = scheduled_task_runtime(paths, bot, config=config)
    assert task.room_id is not None
    runner = scheduling._TaskRunner(runtime, ROUTER_AGENT_NAME, task.room_id, NATIVE_SLOT_ID)
    sent = AsyncMock(side_effect=delivered_matrix_side_effect("$trigger"))

    async def reach_due_time(_delay: float) -> None:
        if controlled_clock.now < due:
            controlled_clock.now = due
        elif not bot.has_initial_room_state.return_value:
            sent.assert_not_awaited()
            controlled_clock.now += timedelta(seconds=30)
            bot.has_initial_room_state.return_value = True
        else:
            raise asyncio.CancelledError

    monkeypatch.setattr(asyncio, "sleep", reach_due_time)
    monkeypatch.setattr(client_delivery, "send_frozen_outcome", sent)
    with suppress(asyncio.CancelledError):
        await runner.run_cron(task)
    sent.assert_awaited_once()
    assert controlled_clock.now == due + timedelta(seconds=30 if wait_for_state else 0)


@pytest.mark.asyncio
async def test_an_owner_restart_before_planning_counts_against_the_catch_up_window(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    controlled_clock: Clock,
) -> None:
    """A due occurrence whose planning waited out its owner's restart follows catch-up, so with 0 it is skipped."""
    due = datetime(2026, 1, 15, 7, 0, tzinfo=UTC)
    sleeps = 0

    async def reach_due_time_once(_delay: float) -> None:
        nonlocal sleeps
        sleeps += 1
        if sleeps > 1:
            raise asyncio.CancelledError
        controlled_clock.now = due

    checkpoint_identity = scheduling._TaskRunner._checkpoint_identity

    async def owner_restarts_while_planning(runner: scheduling._TaskRunner) -> tuple[str, str]:
        identity = await checkpoint_identity(runner)
        if controlled_clock.now == due:
            controlled_clock.now = due + timedelta(seconds=5)
        return identity

    monkeypatch.setattr(asyncio, "sleep", reach_due_time_once)
    monkeypatch.setattr(scheduling._TaskRunner, "_checkpoint_identity", owner_restarts_while_planning)
    sent = AsyncMock(side_effect=delivered_matrix_side_effect("$trigger"))
    monkeypatch.setattr(client_delivery, "send_frozen_outcome", sent)
    task = workflow()
    await run_until_wait(task, client_for(task), tmp_path, Config(scheduler_catch_up_grace_seconds=0))
    sent.assert_not_awaited()


@pytest.mark.asyncio
async def test_transaction_identity_reaches_matrix_transport(
    tmp_path: Path,
    controlled_clock: Clock,
) -> None:
    """The real hook sender and delivery stack must carry stable IDs through to nio."""
    task = workflow()
    client = client_for(task)
    client.rooms = {"!room:example.org": nio.MatrixRoom("!room:example.org", client.user_id)}
    client.room_send = AsyncMock(
        side_effect=[asyncio.CancelledError, nio.RoomSendResponse("$trigger", "!room:example.org")],
    )
    await run_until_wait(task, client, tmp_path)
    controlled_clock.now = datetime(2026, 1, 15, 7, 1, tzinfo=UTC)
    await run_until_wait(task, client, tmp_path)
    await run_until_wait(task, client, tmp_path)
    assert client.room_send.await_count == 2
    first, retry = client.room_send.await_args_list
    assert first.kwargs["tx_id"].startswith("schedule_")
    assert first.kwargs["tx_id"] == retry.kwargs["tx_id"]
    assert first.kwargs["content"] == retry.kwargs["content"]


@pytest.mark.asyncio
async def test_failed_checkpoint_write_prevents_network_send(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    controlled_clock: Clock,
) -> None:
    """A trigger cannot escape before its retry identity and content are durable."""
    task = workflow()
    client = client_for(task)
    sent = AsyncMock(side_effect=delivered_matrix_side_effect("$trigger"))
    monkeypatch.setattr(client_delivery, "send_frozen_outcome", sent)
    await run_until_wait(task, client, tmp_path)
    controlled_clock.now = datetime(2026, 1, 15, 7, 1, tzinfo=UTC)
    with monkeypatch.context() as failure:
        failure.setattr(recurring_schedule, "write_json_file_durable", Mock(side_effect=OSError("disk full")))
        await run_until_wait(task, client, tmp_path)
    assert sent.await_count == 0
    await run_until_wait(task, client, tmp_path)
    assert sent.await_count == 1


def test_negative_catch_up_grace_is_rejected() -> None:
    """Invalid recovery windows must fail configuration validation."""
    with pytest.raises(ValueError, match="greater than or equal"):
        Config(scheduler_catch_up_grace_seconds=-1)


@pytest.mark.asyncio
async def test_live_stall_rechecks_grace_before_send(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    controlled_clock: Clock,
) -> None:
    """A late wake-up is a missed occurrence even if the process never restarted."""
    waits = 0

    async def stalled_sleep(_delay: float) -> None:
        nonlocal waits
        waits += 1
        if waits > 1:
            raise asyncio.CancelledError
        controlled_clock.now = datetime(2026, 1, 15, 9, 0, tzinfo=UTC)

    monkeypatch.setattr(asyncio, "sleep", stalled_sleep)
    sent = AsyncMock(side_effect=delivered_matrix_side_effect("$trigger"))
    monkeypatch.setattr(client_delivery, "send_frozen_outcome", sent)
    task = workflow()
    await run_until_wait(task, client_for(task), tmp_path)
    assert sent.await_count == 0


@pytest.mark.asyncio
async def test_retry_keeps_prepared_transport_payload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    controlled_clock: Clock,
) -> None:
    """Sidecar preparation must happen before freezing, never again on a resend."""
    preparations = 0

    async def prepare(_client: object, _room: str, content: dict[str, object], **_kwargs: object) -> dict[str, object]:
        nonlocal preparations
        preparations += 1
        return {**content, "attachment": f"mxc://example.org/upload-{preparations}"}

    monkeypatch.setattr(client_delivery, "prepare_large_message", prepare)
    task = workflow()
    client = client_for(task)
    client.rooms = {"!room:example.org": nio.MatrixRoom("!room:example.org", client.user_id)}
    client.room_send = AsyncMock(
        side_effect=[asyncio.CancelledError, nio.RoomSendResponse("$trigger", "!room:example.org")],
    )
    await run_until_wait(task, client, tmp_path)
    controlled_clock.now = datetime(2026, 1, 15, 7, 1, tzinfo=UTC)
    await run_until_wait(task, client, tmp_path)
    await run_until_wait(task, client, tmp_path)
    first, retry = client.room_send.await_args_list
    assert first.kwargs["content"] == retry.kwargs["content"]
    assert preparations == 1


@pytest.mark.asyncio
async def test_owner_stopped_during_a_durable_wait_leaves_the_full_trigger_to_its_replacement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A trigger whose owner stops while its sidecar upload waits is prepared again by the replacement, not truncated.

    The stopped bot's ingestion session disposes its client, so the upload's next try fails for good.
    """
    monkeypatch.setattr("mindroom.matrix.media._DURABLE_UPLOAD_RETRY_SECONDS", 0)
    monkeypatch.setattr(scheduling, "SYNC_SHUTDOWN_PREPARATION_TIMEOUT_SECONDS", 0.01)
    task = workflow()
    task.message = "full trigger " + ("x" * 100_000)
    paths = runtime_paths(tmp_path)
    old_client = client_for(task)
    disposed = nio.LocalProtocolError("durable sync session is poisoned; reopen with a fresh client")
    old_client.room_send.side_effect = disposed
    old_bot = scheduling_bot(old_client)
    runtime = scheduled_task_runtime(paths, old_bot, config=Config())
    runner = scheduling._TaskRunner(runtime, ROUTER_AGENT_NAME, "!room:example.org", "daily")
    outage = aiohttp.ClientConnectionError("Connection refused")

    async def upload_until_the_owner_stops(**_kwargs: object) -> object:
        if old_client.upload.await_count == 1:
            await runtime.release({ROUTER_AGENT_NAME})
            close_owner_session(old_client)
            raise outage
        raise disposed

    old_client.upload.side_effect = upload_until_the_owner_stops
    due = datetime(2026, 1, 15, 7, 0, 5, tzinfo=UTC)
    occurrence = await plan_at(tmp_path, task, due)

    with capture_logs() as logs:
        stopped = await runner._execute(task, occurrence, sender=old_bot)

    new_client = client_for(task)
    new_client.upload.return_value = (nio.UploadResponse("mxc://example.org/sidecar"), None)
    new_client.room_send.return_value = nio.RoomSendResponse("$trigger", "!room:example.org")
    runtime.bots()[ROUTER_AGENT_NAME] = replacement = scheduling_bot(new_client)
    resumed = await runner._execute(task, await plan_at(tmp_path, task, due), sender=replacement)

    assert stopped.status == "retry"
    levels = [(log["event"], log["log_level"]) for log in logs]
    assert ("Failed to upload text", "warning") in levels
    assert [entry for entry in levels if entry[1] == "error"] == []
    assert resumed.status == "delivered"
    sent = new_client.room_send.await_args.kwargs
    assert sent["tx_id"] == occurrence.transaction_id
    assert sent["content"]["file"]["url"] == "mxc://example.org/sidecar"
    assert "truncated" not in sent["content"]["body"]


@pytest.mark.asyncio
async def test_owner_stopped_after_the_freeze_leaves_the_frozen_trigger_without_an_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A send its stopped owner's disposed client refuses after the freeze is a retry, logged at warning."""
    monkeypatch.setattr(scheduling, "SYNC_SHUTDOWN_PREPARATION_TIMEOUT_SECONDS", 0.01)
    task = workflow()
    old_client = client_for(task)
    old_client.room_send.side_effect = nio.LocalProtocolError(
        "durable sync session is poisoned; reopen with a fresh client",
    )
    old_bot = scheduling_bot(old_client)
    runtime = scheduled_task_runtime(runtime_paths(tmp_path), old_bot, config=Config())
    runner = scheduling._TaskRunner(runtime, ROUTER_AGENT_NAME, "!room:example.org", "daily")
    freeze = recurring_schedule.prepare_recurring_delivery

    async def freeze_then_stop(*args: object) -> RecurringOccurrence:
        frozen = await freeze(*args)
        await runtime.release({ROUTER_AGENT_NAME})
        close_owner_session(old_client)
        return frozen

    monkeypatch.setattr(scheduling_executor, "prepare_recurring_delivery", freeze_then_stop)
    occurrence = await plan_at(tmp_path, task, datetime(2026, 1, 15, 7, 0, 5, tzinfo=UTC))

    with capture_logs() as logs:
        stopped = await runner._execute(task, occurrence, sender=old_bot)

    assert stopped.status == "retry"
    levels = [(log["event"], log["log_level"]) for log in logs]
    assert ("matrix_message_delivery_exception", "warning") in levels
    assert [entry for entry in levels if entry[1] == "error"] == []


def one_time_owner_stop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[ScheduledWorkflow, scheduling._TaskRunner, AsyncMock, AsyncMock]:
    """Return a due one-time task whose owner stops during its send, and the replacement's client."""
    monkeypatch.setattr(scheduling, "SYNC_SHUTDOWN_PREPARATION_TIMEOUT_SECONDS", 0.01)
    task = ScheduledWorkflow(
        schedule_type="once",
        execute_at=datetime(2026, 1, 15, 7, 0, tzinfo=UTC),
        message="Remind the team about the deadline",
        description="Deadline reminder",
        room_id="!room:example.org",
        created_by="@user:example.org",
    )
    paths = runtime_paths(tmp_path)
    old_client = client_for(task)
    persist_schedule_writer(paths, old_client.user_id)
    runtime = scheduled_task_runtime(paths, scheduling_bot(old_client), config=Config())
    runner = scheduling._TaskRunner(runtime, ROUTER_AGENT_NAME, "!room:example.org", "daily")
    new_client = client_for(task)
    new_client.room_send.return_value = nio.RoomSendResponse("$trigger", "!room:example.org")
    new_client.room_put_state.return_value = nio.RoomPutStateResponse("$state", "!room:example.org")

    async def stop_during_the_send(**_kwargs: object) -> object:
        await runtime.release({ROUTER_AGENT_NAME})
        close_owner_session(old_client)
        runtime.bots()[ROUTER_AGENT_NAME] = scheduling_bot(new_client)
        raise refused

    refused = nio.LocalProtocolError("durable sync session is poisoned; reopen with a fresh client")
    old_client.room_send.side_effect = stop_during_the_send
    return task, runner, old_client, new_client


@pytest.mark.asyncio
async def test_owner_stopped_during_a_one_time_send_leaves_the_trigger_to_its_replacement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A one-time send its stopping owner's closed session refused is sent once by the replacement, not failed.

    Both tries carry the task's own transaction ID, so a send the homeserver already accepted stays one event.
    """
    task, runner, old_client, new_client = one_time_owner_stop(tmp_path, monkeypatch)

    with capture_logs() as logs:
        await runner.run_once(task)

    assert old_client.room_send.await_count == new_client.room_send.await_count == 1
    assert new_client.room_send.await_args.kwargs["tx_id"] == old_client.room_send.await_args.kwargs["tx_id"]
    # The ID names the task and the saved workflow, so an edited task fires under another one.
    assert new_client.room_send.await_args.kwargs["tx_id"].startswith("schedule_!room:example.org_daily_")
    assert task.message in new_client.room_send.await_args.kwargs["content"]["body"]
    assert [call.kwargs["content"]["status"] for call in new_client.room_put_state.await_args_list] == ["completed"]
    assert [(log["event"], log["log_level"]) for log in logs if log["log_level"] == "error"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["cancelled", "deleted"])
async def test_one_time_task_cancelled_or_deleted_while_its_owner_restarts_is_not_sent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    """The replacement reads the task again before sending, so a task cancelled or deleted meanwhile is not sent."""
    task, runner, old_client, new_client = one_time_owner_stop(tmp_path, monkeypatch)
    new_client.room_get_state_event.return_value = (
        nio.RoomGetStateEventResponse.from_dict(
            {"workflow": task.model_dump_json(), "status": "cancelled"},
            room_id="!room:example.org",
            event_type="com.mindroom.scheduled.task",
            state_key="daily",
        )
        if change == "cancelled"
        else nio.RoomGetStateEventError("not found", status_code="M_NOT_FOUND")
    )

    with capture_logs() as logs:
        await asyncio.wait_for(runner.run_once(task), 10)

    assert old_client.room_send.await_count == 1
    assert new_client.room_send.await_count == 0
    assert new_client.room_put_state.await_count == old_client.room_put_state.await_count == 0
    assert ("One-time task is no longer pending, stopping", "info") in [
        (log["event"], log["log_level"]) for log in logs
    ]


@pytest.mark.asyncio
async def test_one_time_task_edited_while_its_owner_restarts_is_sent_and_stored_with_the_edit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The replacement sends the edited task and its final status keeps the edit, not the definition read first."""
    task, runner, old_client, new_client = one_time_owner_stop(tmp_path, monkeypatch)
    edited = task.model_copy(update={"message": "Remind the team the deadline moved to Friday"})
    new_client.room_get_state_event.return_value = nio.RoomGetStateEventResponse.from_dict(
        {"workflow": edited.model_dump_json(), "status": "pending"},
        room_id="!room:example.org",
        event_type="com.mindroom.scheduled.task",
        state_key="daily",
    )

    await asyncio.wait_for(runner.run_once(task), 10)

    assert task.message in old_client.room_send.await_args.kwargs["content"]["body"]
    assert new_client.room_send.await_count == 1
    assert edited.message in new_client.room_send.await_args.kwargs["content"]["body"]
    stored = [call.kwargs["content"] for call in new_client.room_put_state.await_args_list]
    assert [content["status"] for content in stored] == ["completed"]
    assert ScheduledWorkflow.model_validate_json(stored[0]["workflow"]) == edited


@pytest.mark.asyncio
async def test_frozen_sidecar_survives_encryption_enabled_before_retry(
    tmp_path: Path,
    controlled_clock: Clock,
) -> None:
    """A durable trigger prepared in plaintext must support a later encrypted send."""
    task = workflow()
    task.message = "x" * 100_000
    client = client_for(task)
    client.upload.return_value = (nio.UploadResponse("mxc://example.org/sidecar"), None)
    client.room_send = AsyncMock(
        side_effect=[asyncio.CancelledError, nio.RoomSendResponse("$trigger", "!room:example.org")],
    )
    await run_until_wait(task, client, tmp_path)
    controlled_clock.now = datetime(2026, 1, 15, 7, 1, tzinfo=UTC)
    await run_until_wait(task, client, tmp_path)
    client.rooms["!room:example.org"].encrypted = True
    await run_until_wait(task, client, tmp_path)
    first, retry = client.room_send.await_args_list
    assert first.kwargs["content"] == retry.kwargs["content"]
    frozen = first.kwargs["content"]
    assert "url" not in frozen
    assert frozen["file"]["key"]
    assert frozen["file"]["iv"]
    assert client.upload.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["plan", "prepare", "complete"])
async def test_checkpoint_io_failure_keeps_runner_alive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    controlled_clock: Clock,
    stage: str,
) -> None:
    """A transient checkpoint failure must recover without another process restart."""
    task = workflow()
    client = client_for(task)
    sent = AsyncMock(side_effect=delivered_matrix_side_effect("$trigger"))
    monkeypatch.setattr(client_delivery, "send_frozen_outcome", sent)
    await run_until_wait(task, client, tmp_path)
    controlled_clock.now = datetime(2026, 1, 15, 7, 1, tzinfo=UTC)
    save = recurring_schedule._save
    plan = recurring_schedule._plan
    failed = False
    pauses = 0

    def flaky_plan(
        path: Path,
        workflow_key: str,
        cron: str,
        now: datetime,
        grace_seconds: int,
        cron_timezone: str = "UTC",
    ) -> recurring_schedule.RecurringOccurrence:
        nonlocal failed
        if stage == "plan" and not failed:
            failed = True
            msg = "temporary checkpoint read failure"
            raise OSError(msg)
        return plan(path, workflow_key, cron, now, grace_seconds, cron_timezone)

    def flaky_save(path: Path, checkpoint: recurring_schedule._RecurringCheckpoint) -> None:
        nonlocal failed
        target_stage = "prepare" if checkpoint.prepared is not None else "complete"
        if stage == target_stage and not failed:
            failed = True
            msg = "temporary checkpoint write failure"
            raise OSError(msg)
        save(path, checkpoint)

    async def retry_pause(_delay: float) -> None:
        nonlocal pauses
        pauses += 1
        assert pauses == 1

    monkeypatch.setattr(recurring_schedule, "_plan", flaky_plan)
    monkeypatch.setattr(recurring_schedule, "_save", flaky_save)
    monkeypatch.setattr(asyncio, "sleep", retry_pause)
    await run_until_wait(task, client, tmp_path)
    assert failed
    assert pauses == 1
    assert sent.await_count == 1
    checkpoint = json.loads(next((tmp_path / "mindroom_data/tracking/recurring_schedules").glob("*.json")).read_text())
    assert checkpoint["next_run_at"] == "2026-01-16T07:00:00Z"
    assert checkpoint["prepared"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["plan", "prepare"])
@pytest.mark.parametrize("change", ["elapsed", "cancelled", "edited"])
async def test_checkpoint_retry_rechecks_time_and_task_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    controlled_clock: Clock,
    stage: str,
    change: str,
) -> None:
    """Recovery must not send an old occurrence after time or authoritative state changed."""
    task = workflow()
    client = client_for(task)
    sent = AsyncMock(side_effect=delivered_matrix_side_effect("$trigger"))
    monkeypatch.setattr(client_delivery, "send_frozen_outcome", sent)
    await run_until_wait(task, client, tmp_path)
    controlled_clock.now = datetime(2026, 1, 15, 7, 1, tzinfo=UTC)
    plan = recurring_schedule._plan
    save = recurring_schedule._save
    plans = 0
    failed = False
    pauses = 0

    def fail_plan_of_due_occurrence(
        path: Path,
        workflow_key: str,
        cron: str,
        now: datetime,
        grace_seconds: int,
        cron_timezone: str = "UTC",
    ) -> recurring_schedule.RecurringOccurrence:
        nonlocal plans
        plans += 1
        if stage == "plan" and plans == 1:
            msg = "temporary planning failure"
            raise OSError(msg)
        return plan(path, workflow_key, cron, now, grace_seconds, cron_timezone)

    def fail_preparation(path: Path, checkpoint: recurring_schedule._RecurringCheckpoint) -> None:
        nonlocal failed
        if stage == "prepare" and checkpoint.prepared is not None and not failed:
            failed = True
            msg = "temporary preparation checkpoint failure"
            raise OSError(msg)
        save(path, checkpoint)

    async def change_during_retry(_delay: float) -> None:
        nonlocal pauses
        pauses += 1
        if pauses > 1:
            raise asyncio.CancelledError
        if change == "elapsed":
            controlled_clock.now = datetime(2026, 1, 15, 9, 0, tzinfo=UTC)
        else:
            if change == "edited":
                task.message = "Revised summary"
            client.room_get_state_event.return_value = nio.RoomGetStateEventResponse.from_dict(
                {"workflow": task.model_dump_json(), "status": "cancelled" if change == "cancelled" else "pending"},
                room_id="!room:example.org",
                event_type="com.mindroom.scheduled.task",
                state_key="daily",
            )

    monkeypatch.setattr(recurring_schedule, "_plan", fail_plan_of_due_occurrence)
    monkeypatch.setattr(recurring_schedule, "_save", fail_preparation)
    monkeypatch.setattr(asyncio, "sleep", change_during_retry)
    await run_until_wait(task, client, tmp_path)
    assert pauses >= 1
    assert sent.await_count == 0


@pytest.mark.asyncio
async def test_hook_retry_identity_is_specific_to_the_occurrence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    controlled_clock: Clock,
) -> None:
    """Hooks can deduplicate replay before freezing without suppressing tomorrow's run."""
    identities: list[str] = []

    @hook(EVENT_SCHEDULE_FIRED)
    async def record_identity(ctx: ScheduleFiredContext) -> None:
        identities.append(ctx.correlation_id)

    hooks = schedule_hooks(record_identity)
    task = workflow()
    client = client_for(task)
    content = {"body": "summary", "msgtype": "m.text"}
    monkeypatch.setattr(
        client_delivery,
        "prepare_message_content",
        AsyncMock(side_effect=[RuntimeError("temporary preparation failure"), content, content]),
    )
    sent = AsyncMock(
        side_effect=[asyncio.CancelledError, delivered_matrix_event("$first"), delivered_matrix_event("$next")],
    )
    monkeypatch.setattr(client_delivery, "send_frozen_outcome", sent)
    await run_until_wait(task, client, tmp_path, hooks=hooks)
    controlled_clock.now = datetime(2026, 1, 15, 7, 1, tzinfo=UTC)
    await run_until_wait(task, client, tmp_path, hooks=hooks)
    await run_until_wait(task, client, tmp_path, hooks=hooks)
    await run_until_wait(task, client, tmp_path, hooks=hooks)
    assert len(identities) == 2  # Frozen delivery retries no longer invoke hooks.
    controlled_clock.now = datetime(2026, 1, 16, 7, 1, tzinfo=UTC)
    await run_until_wait(task, client, tmp_path, hooks=hooks)
    assert len(identities) == 3
    assert identities[0] == identities[1]
    assert identities[1] != identities[2]


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["empty", "too_large"])
async def test_permanent_preparation_failure_advances_occurrence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    controlled_clock: Clock,
    failure: str,
) -> None:
    """Invalid content fails visibly once rather than being retried every thirty seconds."""
    hooks = None
    if failure == "empty":

        @hook(EVENT_SCHEDULE_FIRED)
        async def empty_body(ctx: ScheduleFiredContext) -> None:
            ctx.message_text = ""

        hooks = schedule_hooks(empty_body)
    else:
        monkeypatch.setattr(
            client_delivery,
            "prepare_large_message",
            AsyncMock(side_effect=MatrixEventTooLargeError("unrepresentable payload")),
        )
    task = workflow()
    client = client_for(task)
    sent = AsyncMock(side_effect=delivered_matrix_side_effect("$failure"))
    monkeypatch.setattr(client_delivery, "send_message_outcome", sent)
    await run_until_wait(task, client, tmp_path, hooks=hooks)
    controlled_clock.now = datetime(2026, 1, 15, 7, 1, tzinfo=UTC)
    await run_until_wait(task, client, tmp_path, hooks=hooks)
    assert sent.await_count == 1
    assert "Scheduled task failed" in sent.await_args.args[2]["body"]
    checkpoint = json.loads(next((tmp_path / "mindroom_data/tracking/recurring_schedules").glob("*.json")).read_text())
    assert checkpoint["next_run_at"] == "2026-01-16T07:00:00Z"
    assert checkpoint["prepared"] is None


@pytest.mark.asyncio
async def test_delayed_ack_records_intervening_skipped_slots(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    controlled_clock: Clock,
) -> None:
    """Completing an old in-flight trigger must explain the slots it coalesces."""
    task = workflow()
    task.cron_schedule = CronSchedule(minute="*/10")
    client = client_for(task)
    sent = AsyncMock(side_effect=[asyncio.CancelledError, delivered_matrix_event("$trigger")])
    monkeypatch.setattr(client_delivery, "send_frozen_outcome", sent)
    await run_until_wait(task, client, tmp_path)
    controlled_clock.now = datetime(2026, 1, 15, 7, 0, tzinfo=UTC)
    await run_until_wait(task, client, tmp_path)
    controlled_clock.now = datetime(2026, 1, 15, 7, 37, tzinfo=UTC)
    await run_until_wait(task, client, tmp_path)
    checkpoint = json.loads(next((tmp_path / "mindroom_data/tracking/recurring_schedules").glob("*.json")).read_text())
    assert checkpoint["last_skipped_at"] == "2026-01-15T07:30:00Z"
    assert checkpoint["skip_reason"]
    assert checkpoint["next_run_at"] == "2026-01-15T07:40:00Z"


@pytest.mark.asyncio
async def test_preparation_returns_resumable_occurrence(tmp_path: Path) -> None:
    """The saved state must be immediately usable without reloading or a separate flag."""
    task = workflow()
    occurrence = await plan_at(tmp_path, task, datetime(2026, 1, 15, 6, 58, tzinfo=UTC))
    content = {"body": "Frozen summary", "msgtype": "m.text"}
    prepared = await recurring_schedule.prepare_recurring_delivery(occurrence, content, "TEST_DEVICE")
    assert prepared is not None
    assert recurring_schedule.recurring_delivery_content(prepared, "TEST_DEVICE") == content
    assert recurring_schedule.recurring_delivery_content(occurrence, "TEST_DEVICE") is None
    resumed = await plan_at(tmp_path, task, datetime(2026, 1, 16, 8, 1, tzinfo=UTC))
    assert resumed == prepared
    assert resumed.transaction_id == occurrence.transaction_id


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kind", "expected_status"),
    [
        (client_delivery.MatrixDeliveryFailureKind.PAYLOAD_TOO_LARGE, "failed"),
        (client_delivery.MatrixDeliveryFailureKind.UNKNOWN_ENCRYPTION_STATE, "retry"),
        (client_delivery.MatrixDeliveryFailureKind.ENCRYPTION_GUARD, "retry"),
    ],
)
async def test_preparation_failure_uses_matrix_classification(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: client_delivery.MatrixDeliveryFailureKind,
    expected_status: str,
) -> None:
    """Only an unrepresentable payload is terminal before the trigger is frozen."""
    task = workflow()
    client = client_for(task)
    occurrence = await plan_at(tmp_path, task, datetime(2026, 1, 15, 6, 58, tzinfo=UTC))
    failure = client_delivery.MatrixDeliveryFailure(kind, "Preparation failed")
    monkeypatch.setattr(client_delivery, "prepare_message_content", AsyncMock(return_value=failure))
    client.room_send.return_value = nio.RoomSendResponse.from_dict({"event_id": "$notice"}, "!room:example.org")
    outcome = await scheduling_executor.execute_scheduled_workflow(
        client,
        task,
        Config(),
        runtime_paths(tmp_path),
        AsyncMock(),
        HookRegistryState(HookRegistry.empty()),
        occurrence=occurrence,
    )
    assert outcome.status == expected_status
    assert outcome.failure_reason == "Preparation failed"
    assert client.room_send.await_count == (1 if expected_status == "failed" else 0)
    assert json.loads(occurrence.path.read_text())["prepared"] is None


@pytest.mark.asyncio
async def test_unexpected_preparation_value_error_retries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An exception's Python base class must not silently discard a valid occurrence."""
    task = workflow()
    client = client_for(task)
    occurrence = await plan_at(tmp_path, task, datetime(2026, 1, 15, 6, 58, tzinfo=UTC))
    monkeypatch.setattr(
        client_delivery,
        "prepare_message_content",
        AsyncMock(side_effect=ValueError("temporary failure")),
    )
    outcome = await scheduling_executor.execute_scheduled_workflow(
        client,
        task,
        Config(),
        runtime_paths(tmp_path),
        AsyncMock(),
        HookRegistryState(HookRegistry.empty()),
        occurrence=occurrence,
    )
    assert outcome.status == "retry"
    assert client.room_send.await_count == 0
    assert json.loads(occurrence.path.read_text())["next_run_at"] == "2026-01-15T07:00:00Z"


@pytest.mark.asyncio
async def test_device_mismatch_is_held(tmp_path: Path) -> None:
    """A changed transaction namespace must hold the frozen trigger without sending it."""
    task = workflow()
    client = client_for(task)
    occurrence = await plan_at(tmp_path, task, datetime(2026, 1, 15, 6, 58, tzinfo=UTC))
    content = {"body": "Frozen summary", "msgtype": "m.text"}
    await recurring_schedule.prepare_recurring_delivery(occurrence, content, "PREVIOUS_DEVICE")
    resumed = await plan_at(tmp_path, task, datetime(2026, 1, 15, 7, 1, tzinfo=UTC))
    outcome = await scheduling_executor.execute_scheduled_workflow(
        client,
        task,
        Config(),
        runtime_paths(tmp_path),
        AsyncMock(),
        HookRegistryState(HookRegistry.empty()),
        occurrence=resumed,
    )
    assert outcome.status == "held"
    assert client.room_send.await_count == 0
    assert recurring_schedule.recurring_delivery_content(resumed, "PREVIOUS_DEVICE") == content


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", list(client_delivery.MatrixDeliveryFailureKind))
async def test_frozen_delivery_failure_preserves_retry_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: client_delivery.MatrixDeliveryFailureKind,
) -> None:
    """Even a terminal-looking transport failure cannot discard an already frozen trigger."""
    task = workflow()
    client = client_for(task)
    occurrence = await plan_at(tmp_path, task, datetime(2026, 1, 15, 6, 58, tzinfo=UTC))
    send = AsyncMock(return_value=client_delivery.MatrixDeliveryFailure(kind, "Send failed"))
    monkeypatch.setattr(client_delivery, "send_frozen_outcome", send)
    outcome = await scheduling_executor.execute_scheduled_workflow(
        client,
        task,
        Config(),
        runtime_paths(tmp_path),
        AsyncMock(),
        HookRegistryState(HookRegistry.empty()),
        occurrence=occurrence,
    )
    assert outcome.status == "retry"
    assert outcome.failure_reason == "Send failed"
    first_attempt = send.await_args
    assert send.await_count == 1
    resumed = await plan_at(tmp_path, task, datetime(2026, 1, 16, 8, 1, tzinfo=UTC))
    assert recurring_schedule.recurring_delivery_content(resumed, "TEST_DEVICE") == first_attempt.args[2]
    assert resumed.transaction_id == occurrence.transaction_id
    send.return_value = delivered_matrix_event("$retry")
    outcome = await scheduling_executor.execute_scheduled_workflow(
        client,
        task,
        Config(),
        runtime_paths(tmp_path),
        AsyncMock(),
        HookRegistryState(HookRegistry.empty()),
        occurrence=resumed,
    )
    assert outcome.status == "delivered"
    assert send.await_count == 2
    assert send.await_args == first_attempt


@pytest.mark.asyncio
async def test_local_time_cron_tracks_dst_transitions_with_utc_checkpoints(tmp_path: Path) -> None:
    """Local-time crons follow DST shifts while storing UTC checkpoint instants."""
    task = ScheduledWorkflow(
        schedule_type="cron",
        cron_schedule=CronSchedule(minute="0", hour="9"),
        message="Daily standup",
        description="Daily standup",
        room_id="!room:example.org",
        created_by="@user:example.org",
        new_thread=True,
        timezone="America/Los_Angeles",
        cron_timezone="America/Los_Angeles",
    )
    cron_str = "0 9 * * *"

    # Before US spring-forward (2026-03-08): 09:00 PST == 17:00 UTC.
    before_spring = await plan_at(tmp_path, task, datetime(2026, 3, 7, 16, 0, tzinfo=UTC))
    assert before_spring.checkpoint.next_run_at == datetime(2026, 3, 7, 17, 0, tzinfo=UTC)
    assert json.loads(before_spring.path.read_text())["next_run_at"] == "2026-03-07T17:00:00Z"

    # Completing the 2026-03-07 09:00 PST run schedules 2026-03-08 09:00 PDT == 16:00 UTC.
    await recurring_schedule.complete_recurring_occurrence(
        before_spring,
        cron_str,
        datetime(2026, 3, 7, 17, 0, tzinfo=UTC),
        cron_timezone="America/Los_Angeles",
    )
    assert json.loads(before_spring.path.read_text())["next_run_at"] == "2026-03-08T16:00:00Z"

    # Before US fall-back (2026-11-01): completing 2026-10-31 09:00 PDT (16:00 UTC)
    # schedules 2026-11-01 09:00 PST == 17:00 UTC.
    fall_path = tmp_path / "fall"
    before_fall = await plan_at(fall_path, task, datetime(2026, 10, 31, 15, 0, tzinfo=UTC))
    assert before_fall.checkpoint.next_run_at == datetime(2026, 10, 31, 16, 0, tzinfo=UTC)
    await recurring_schedule.complete_recurring_occurrence(
        before_fall,
        cron_str,
        datetime(2026, 10, 31, 16, 0, tzinfo=UTC),
        cron_timezone="America/Los_Angeles",
    )
    assert json.loads(before_fall.path.read_text())["next_run_at"] == "2026-11-01T17:00:00Z"


@pytest.mark.asyncio
async def test_hourly_local_cron_across_dst_fall_back_fold(tmp_path: Path) -> None:
    """An hourly local-time cron fires for both 01:00 PDT and 01:00 PST without coalescing or regressing."""
    task = ScheduledWorkflow(
        schedule_type="cron",
        cron_schedule=CronSchedule(minute="0", hour="*"),
        message="Hourly heartbeat",
        description="Hourly heartbeat",
        room_id="!room:example.org",
        created_by="@user:example.org",
        new_thread=True,
        timezone="America/Los_Angeles",
        cron_timezone="America/Los_Angeles",
    )
    cron_str = "0 * * * *"

    # Start at 00:30 PDT (07:30 UTC) -> next run is 01:00 PDT (08:00 UTC, fold=0).
    first = await plan_at(tmp_path, task, datetime(2026, 11, 1, 7, 30, tzinfo=UTC))
    assert first.checkpoint.next_run_at == datetime(2026, 11, 1, 8, 0, tzinfo=UTC)

    # Exact boundary plan at 08:00 UTC keeps 08:00 UTC with no skip.
    at_first = await plan_at(tmp_path, task, datetime(2026, 11, 1, 8, 0, tzinfo=UTC))
    assert at_first.checkpoint.next_run_at == datetime(2026, 11, 1, 8, 0, tzinfo=UTC)
    assert at_first.checkpoint.last_skipped_at is None

    # Completing 08:00 UTC advances to 01:00 PST (09:00 UTC, fold=1).
    await recurring_schedule.complete_recurring_occurrence(
        at_first,
        cron_str,
        datetime(2026, 11, 1, 8, 0, tzinfo=UTC),
        cron_timezone="America/Los_Angeles",
    )
    at_second = await plan_at(tmp_path, task, datetime(2026, 11, 1, 9, 0, tzinfo=UTC))
    assert at_second.checkpoint.next_run_at == datetime(2026, 11, 1, 9, 0, tzinfo=UTC)
    assert at_second.checkpoint.last_skipped_at is None

    # Completing 09:00 UTC advances to 02:00 PST (10:00 UTC).
    await recurring_schedule.complete_recurring_occurrence(
        at_second,
        cron_str,
        datetime(2026, 11, 1, 9, 0, tzinfo=UTC),
        cron_timezone="America/Los_Angeles",
    )
    assert json.loads(at_second.path.read_text())["next_run_at"] == "2026-11-01T10:00:00Z"


@pytest.mark.asyncio
async def test_runtime_run_cron_uses_workflow_cron_timezone(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The live cron runner plans and completes occurrences in workflow.cron_timezone."""
    clock = Clock()
    clock.now = datetime(2026, 3, 7, 16, 59, tzinfo=UTC)
    monkeypatch.setattr(scheduling, "datetime", type("Time", (datetime,), {"now": staticmethod(clock.utcnow)}))
    monkeypatch.setattr(asyncio, "sleep", clock.sleep)
    sent = AsyncMock(side_effect=delivered_matrix_side_effect("$e1"))
    monkeypatch.setattr(client_delivery, "send_frozen_outcome", sent)

    task = ScheduledWorkflow(
        schedule_type="cron",
        cron_schedule=CronSchedule(minute="0", hour="9"),
        message="Morning standup",
        description="Morning standup",
        room_id="!room:example.org",
        created_by="@user:example.org",
        new_thread=True,
        timezone="America/Los_Angeles",
        cron_timezone="America/Los_Angeles",
    )
    client = client_for(task)

    # First run creates checkpoint at 2026-03-07T17:00:00Z (09:00 PST) and sleeps.
    await run_until_wait(task, client, tmp_path)
    assert sent.await_count == 0

    # At 17:00 UTC, runner fires and advances checkpoint across spring-forward to 2026-03-08T16:00:00Z (09:00 PDT).
    clock.now = datetime(2026, 3, 7, 17, 0, tzinfo=UTC)
    await run_until_wait(task, client, tmp_path)
    assert sent.await_count == 1
    checkpoint_files = list((tmp_path / "mindroom_data" / "tracking" / "recurring_schedules").glob("*.json"))
    assert len(checkpoint_files) == 1
    assert json.loads(checkpoint_files[0].read_text())["next_run_at"] == "2026-03-08T16:00:00Z"
