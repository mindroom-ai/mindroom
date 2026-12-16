"""Test helpers for scheduled-task state written by MindRoom bot accounts."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock, patch
from urllib.parse import parse_qs, unquote, urlsplit

import nio

from mindroom.bot import AgentBot
from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.constants import ROUTER_AGENT_NAME, resolve_runtime_paths
from mindroom.hooks.registry import HookRegistry, HookRegistryState
from mindroom.matrix.identity import MatrixID, managed_account_key
from mindroom.matrix.state import MatrixState
from mindroom.matrix.users import AgentMatrixUser
from mindroom.matrix_content_keys import SCHEDULED_SLOT_EVENT_TYPE, SCHEDULED_TASK_EVENT_TYPE
from mindroom.scheduling import runtime as scheduling_runtime
from mindroom.scheduling.executor import ScheduledWorkflowOutcome
from mindroom.scheduling.recurring_schedule import complete_recurring_occurrence
from mindroom.scheduling.runtime import ScheduledTaskRuntime, _TaskRunner
from mindroom.scheduling.slots import migrated_slot_id, schedule_address
from mindroom.scheduling.tasks import ScheduledTaskRecord, ScheduledWorkflow, persist_scheduled_task_state
from tests.identity_helpers import entity_ids
from tests.matrix_state_helpers import save_matrix_state
from tests.runtime_fixture_helpers import make_matrix_client_mock
from tests.support.config_reload import orchestrator_runtime_paths

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping
    from pathlib import Path

    from mindroom.constants import RuntimePaths
    from mindroom.hooks.registry import HookRegistryLifetime
    from mindroom.hooks.types import HookMatrixAdmin
    from mindroom.matrix.conversation_reads import ConversationReader

SCHEDULE_WRITER_ID = "@mindroom_router:server"
NATIVE_SLOT_ID = "s1_abc_defghijklmno_ABC_DEFGHIJKLMNO"
ROOM_ID = "!room:localhost"
TASK_ID = "s1_default000000000_fixture000000000"
LEGACY_TASK_ID = "old-reminder"
_STATE_EVENT_PATH_PREFIX = "/_matrix/client/v3/rooms/"


def config_and_ids(tmp_path: Path, *names: str) -> tuple[Config, RuntimePaths, dict[str, str]]:
    """Return a config with the named agents (default ``general``), its runtime paths, and every entity's Matrix id."""
    config = Config(agents={name: AgentConfig(display_name=name.title()) for name in names or ("general",)})
    runtime_paths = orchestrator_runtime_paths(tmp_path)
    ids = {name: matrix_id.full_id for name, matrix_id in entity_ids(config, runtime_paths).items()}
    return config, runtime_paths, ids


def make_workflow(*, due: bool = True) -> ScheduledWorkflow:
    """Build a reminder that is overdue or safely in the future."""
    return ScheduledWorkflow(
        schedule_type="once",
        execute_at=datetime.now(UTC) + (timedelta(seconds=-1) if due else timedelta(hours=1)),
        message="Water the plants",
        description="Plants",
        room_id=ROOM_ID,
        thread_id="$thread",
        created_by="@alice:localhost",
    )


def fleet_runtime(runtime_paths: RuntimePaths, config: Config, bots: dict[str, AgentBot]) -> ScheduledTaskRuntime:
    """Return a runtime whose fleet is ``bots``, which a test mutates the way a restart replaces a bot."""
    runtime = scheduled_task_runtime(runtime_paths, config=config)
    runtime.bots = lambda: bots
    return runtime


async def save_task(runtime: ScheduledTaskRuntime, client: nio.AsyncClient, workflow: ScheduledWorkflow) -> None:
    """Save a pending task as a scheduling command does, without starting its runner."""
    await persist_scheduled_task_state(
        client,
        ScheduledTaskRecord(TASK_ID, ROOM_ID, "pending", None, workflow, owner_id=client.user_id),
        config=runtime.config_provider(),
        writers=runtime,
    )


def hold_writes(client: AsyncMock) -> tuple[asyncio.Event, asyncio.Event]:
    """Hold the client's state writes: the first event is set when one starts, and it lands once the second is set."""
    writing, release = asyncio.Event(), asyncio.Event()
    write_state = client.room_put_state.side_effect

    async def held_write(**kwargs: Any) -> object:  # noqa: ANN401
        writing.set()
        await release.wait()
        return await write_state(**kwargs)

    client.room_put_state.side_effect = held_write
    return writing, release


class SharedRoom:
    """One room's full state, read and written by every bot's client the way a homeserver would."""

    def __init__(self, members: dict[str, int], *, room_id: str = ROOM_ID) -> None:
        self.room_id = room_id
        self.members = members
        self.events: dict[tuple[str, str], dict[str, Any]] = {}
        self._version = 0
        self._put("m.room.power_levels", "", {"users": members, "state_default": 50}, next(iter(members)))
        for member in members:
            self._put("m.room.member", member, {"membership": "join"}, member)

    def _put(self, event_type: str, state_key: str, content: dict[str, Any], sender: str) -> None:
        self._version += 1
        self.events[event_type, state_key] = {
            "type": event_type,
            "state_key": state_key,
            "content": content,
            "sender": sender,
            "event_id": f"$event-{self._version}",
            "origin_server_ts": 1,
            "room_id": self.room_id,
        }

    def task(self, task_id: str = TASK_ID) -> dict[str, Any]:
        """Read the stored event for a slot address."""
        return self.events[schedule_address(task_id)]

    def client(self, user_id: str) -> AsyncMock:
        """Return a client whose synced view of the room has its power levels and, as lazy loading leaves it, no members."""
        client = make_matrix_client_mock(user_id=user_id)
        client.rooms = {self.room_id: nio.MatrixRoom(self.room_id, user_id)}
        client.rooms[self.room_id].power_levels.users.update(self.members)

        async def get_state(room_id: str) -> nio.RoomGetStateResponse:
            return nio.RoomGetStateResponse.from_dict(list(self.events.values()), room_id=room_id)

        async def get_state_event(room_id: str, event_type: str, state_key: str = "") -> nio.Response:
            if event_type == "m.room.member":
                return nio.RoomGetStateEventResponse({"membership": "join"}, event_type, state_key, room_id)
            event = self.events.get((event_type, state_key))
            if event is None:
                return nio.RoomGetStateEventError("missing", "M_NOT_FOUND")
            return nio.RoomGetStateEventResponse(dict(event["content"]), event_type, state_key, room_id)

        async def put_state(*, room_id: str, event_type: str, content: dict[str, Any], state_key: str) -> object:
            levels = self.events["m.room.power_levels", ""]["content"]
            required = levels.get("events", {}).get(event_type, levels.get("state_default", 50))
            if self.members[user_id] < required:
                return nio.RoomPutStateError("forbidden", "M_FORBIDDEN")
            self._put(event_type, state_key, dict(content), user_id)
            return nio.RoomPutStateResponse(f"${state_key}", room_id)

        client.room_get_state.side_effect = get_state
        client.room_get_state_event.side_effect = get_state_event
        client.room_put_state.side_effect = put_state
        serve_task_state_events(client, events=self.events)
        return client


def delivered_workflow() -> AsyncMock:
    """Mock an executor that delivered its scheduled workflow."""
    return AsyncMock(return_value=ScheduledWorkflowOutcome(status="delivered"))


def persist_schedule_writer(
    runtime_paths: RuntimePaths,
    writer_id: str = SCHEDULE_WRITER_ID,
    *,
    entity_name: str = ROUTER_AGENT_NAME,
) -> None:
    """Persist one managed bot account as ``writer_id`` so the scheduler trusts its task state."""
    matrix_id = MatrixID.parse(writer_id)
    state = MatrixState.load(runtime_paths=runtime_paths)
    state.add_account(managed_account_key(entity_name), matrix_id.username, "test-password", domain=matrix_id.domain)
    save_matrix_state(state, runtime_paths)


def schedule_runtime_paths(tmp_path: Path, writer_id: str = SCHEDULE_WRITER_ID) -> RuntimePaths:
    """Return isolated runtime paths whose persisted router account writes scheduled-task state."""
    runtime_paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={},
    )
    persist_schedule_writer(runtime_paths, writer_id)
    return runtime_paths


def slot_content(task_id: str, content: dict[str, Any], owner: str = SCHEDULE_WRITER_ID) -> dict[str, Any]:
    """Build a normal slot payload with the envelope fields required by every slot reader."""
    return {"task_id": task_id, "owner": owner, "revision": "fixture-revision", **content}


def scheduled_task_state_event(
    task_id: str,
    content: dict[str, Any],
    *,
    room_id: str = "!test:server",
    sender: str = SCHEDULE_WRITER_ID,
) -> dict[str, Any]:
    """Return one scheduled-task state event as full room-state reads report it."""
    event_type, state_key = schedule_address(task_id)
    return {
        "type": event_type,
        "state_key": state_key,
        "content": slot_content(task_id, content),
        "sender": sender,
        "event_id": f"$state_{task_id}",
        "origin_server_ts": 1234567890,
        "room_id": room_id,
    }


def mixed_schedule_observation_events(room_id: str) -> list[dict[str, Any]]:
    """One blocked source, a moved and edited task, a settlement, and non-authoritative events."""
    workflow = make_workflow(due=False).model_copy(update={"room_id": room_id})

    def content(thread_id: str, status: str = "pending") -> dict[str, str]:
        return {"workflow": workflow.model_copy(update={"thread_id": thread_id}).model_dump_json(), "status": status}

    def source(old_id: str) -> dict[str, Any]:
        return {
            "type": SCHEDULED_TASK_EVENT_TYPE,
            "state_key": old_id,
            "content": content(f"${old_id}"),
            "sender": SCHEDULE_WRITER_ID,
            "event_id": f"${old_id}-legacy",
            "origin_server_ts": 1,
            "room_id": room_id,
        }

    def slot(old_id: str, thread_id: str, status: str = "pending") -> dict[str, Any]:
        return scheduled_task_state_event(
            migrated_slot_id(room_id, old_id),
            {**content(thread_id, status), "legacy_id": old_id},
            room_id=room_id,
        )

    return [
        source("old-open"),
        slot("old-moved", "$edited"),
        source("old-moved"),
        source("old-done"),
        slot("old-done", "$old-done", "cancelled"),
        {**source("foreign"), "sender": "@unmanaged:server"},
        {**source("wrong-room"), "room_id": "!elsewhere:server"},
        {**slot("old-open", "$foreign-slot", "completed"), "sender": "@unmanaged:server"},
    ]


def room_create_state_response(room_id: str, *, full_event: bool) -> nio.RoomGetStateEventResponse:
    """Answer the scheduler's homeserver check on a room's create event as a server honouring ``format=event``."""
    content = {"room_version": "11"}
    body = (
        {
            "type": "m.room.create",
            "state_key": "",
            "content": content,
            "sender": SCHEDULE_WRITER_ID,
            "event_id": "$create",
            "origin_server_ts": 1,
            "room_id": room_id,
        }
        if full_event
        else content
    )
    return nio.RoomGetStateEventResponse(body, "m.room.create", "", room_id)


def serve_full_room_state(client: Any, room_id: str, events: list[dict[str, Any]] | None = None) -> None:  # noqa: ANN401
    """Answer the room's full-state read (listing, cancel-all, restore) from ``events``."""
    client.room_get_state = AsyncMock(return_value=nio.RoomGetStateResponse.from_dict(events or [], room_id=room_id))


def serve_room_schedule_state(
    client: Any,  # noqa: ANN401
    room_id: str,
    events: list[dict[str, Any]],
    *,
    sender: str = SCHEDULE_WRITER_ID,
) -> None:
    """Answer the room-state snapshot and each task's own state read from the same events, as a homeserver would."""
    serve_full_room_state(client, room_id, events)
    tasks = {(event["type"], event["state_key"]): event["content"] for event in events}

    async def get_state_event(room_id: str, event_type: str, state_key: str = "") -> object:
        content = tasks.get((event_type, state_key))
        if content is None:
            return nio.RoomGetStateEventError("missing", "M_NOT_FOUND")
        return nio.RoomGetStateEventResponse(dict(content), event_type, state_key, room_id)

    client.room_get_state_event = AsyncMock(side_effect=get_state_event)
    serve_task_state_events(client, sender=sender)


def serve_stored_task(client: Any, room_id: str, task_id: str, content: dict[str, Any] | None) -> None:  # noqa: ANN401
    """Answer the scheduler's reads of one task with the bot-written ``content``, or report the task missing."""
    client.room_get_state_event = AsyncMock(
        return_value=nio.RoomGetStateEventError(message="not found", status_code="M_NOT_FOUND")
        if content is None
        else nio.RoomGetStateEventResponse(slot_content(task_id, content), *schedule_address(task_id), room_id),
    )
    serve_task_state_events(client)


def joined_member_state(room_id: str, event_type: str, state_key: str = "") -> nio.RoomGetStateEventResponse:
    """Report every requested member as joined, for runners that check creator membership."""
    assert event_type == "m.room.member"
    return nio.RoomGetStateEventResponse({"membership": "join"}, event_type, state_key, room_id)


def serve_task_state_events(
    client: Any,  # noqa: ANN401
    *,
    sender: str = SCHEDULE_WRITER_ID,
    events: Mapping[tuple[str, str], dict[str, Any]] | None = None,
) -> AsyncMock:
    """Answer the scheduler's ``format=event`` task reads from the client's ``room_get_state_event`` mock.

    Homeservers return the whole state event for ``format=event``.
    Use the supplied event store when available; otherwise wrap the mocked content with ``sender``, so the existing
    ``room_get_state_event`` mock stays the single source of room state and its call count
    still measures state-event requests.
    The scheduler's check of the room's create event is answered as a homeserver honouring ``format=event``.
    Other private sends fall through to the previous mock.
    """
    fallback = client._send

    async def send(response_class: type, method: str, path: str, *args: object, **kwargs: object) -> object:
        url = urlsplit(path)
        full_event = parse_qs(url.query) == {"format": ["event"]}
        parts = [unquote(part) for part in url.path.removeprefix(_STATE_EVENT_PATH_PREFIX).split("/")]
        if url.path.startswith(_STATE_EVENT_PATH_PREFIX) and parts[1:] == ["state", "m.room.create"]:
            return room_create_state_response(parts[0], full_event=full_event)
        if not full_event or not url.path.startswith(_STATE_EVENT_PATH_PREFIX):
            return await fallback(response_class, method, path, *args, **kwargs)
        assert response_class is nio.RoomGetStateEventResponse
        assert method == "GET"
        room_id, state, event_type, state_key = parts
        assert state == "state"
        response = await client.room_get_state_event(room_id=room_id, event_type=event_type, state_key=state_key)
        if not isinstance(response, nio.RoomGetStateEventResponse):
            return response
        event = (
            events[event_type, state_key]
            if events is not None
            else {
                "type": event_type,
                "state_key": state_key,
                "content": response.content,
                "room_id": room_id,
                "sender": sender,
                "event_id": f"$state_{response.content.get('task_id', state_key)}",
            }
        )
        return nio.RoomGetStateEventResponse(event, event_type, state_key, room_id)

    client._send = AsyncMock(side_effect=send)
    return client._send


def serve_empty_schedule_slots(client: AsyncMock) -> None:
    """Report candidate slots unoccupied without changing the mock's other room reads."""
    fallback = client._send

    async def send(response_class: type, method: str, path: str, *args: object, **kwargs: object) -> object:
        if method == "GET" and f"/state/{SCHEDULED_SLOT_EVENT_TYPE}/" in path:
            return nio.RoomGetStateEventError("missing", "M_NOT_FOUND")
        return await fallback(response_class, method, path, *args, **kwargs)

    client._send = AsyncMock(side_effect=send)


def scheduling_bot(
    client: Any,  # noqa: ANN401
    *,
    agent_name: str = ROUTER_AGENT_NAME,
    conversation_reader: ConversationReader | None = None,
    matrix_admin: HookMatrixAdmin | None = None,
) -> AgentBot:
    """Return a started, synced bot double whose client, reader, and router-backed admin scheduled-task runners borrow."""
    bot = MagicMock(spec=AgentBot)
    bot.agent_name = agent_name
    bot.agent_user = AgentMatrixUser(
        agent_name=agent_name,
        user_id=client.user_id,
        display_name=agent_name,
        password=None,
    )
    bot.client = client
    bot.running = bot.accepting_work = True
    bot.create_owned_task.side_effect = asyncio.create_task
    bot.first_sync_complete = True
    bot.retains_joined_room.return_value = False
    bot.has_initial_room_state.return_value = True
    bot.journal_principal().ingestion_membership_position = AsyncMock(return_value=None)
    bot.conversation_reader = conversation_reader if conversation_reader is not None else AsyncMock()
    bot.hook_context.matrix_admin.return_value = matrix_admin
    return bot


async def restore_schedules(runtime: ScheduledTaskRuntime, bot: AgentBot, room_id: str) -> int:
    """Drain the production batch scheduler in tests that need to inspect its effects."""
    before = runtime._runners.copy()
    if task := runtime.queue_room_recovery(bot, {room_id}):
        await task
    return sum(pair[0].room_id == room_id and before.get(key) != pair for key, pair in runtime._runners.items())


def scheduled_task_runtime(
    runtime_paths: RuntimePaths,
    *bots: AgentBot,
    config: Config | None = None,
    config_provider: Callable[[], Config] | None = None,
    hooks: HookRegistryLifetime | None = None,
) -> ScheduledTaskRuntime:
    """Return the scheduled-task owner over these bots, reading ``config`` unless a provider is given."""
    if config_provider is None:
        assert config is not None, "A scheduled-task runtime reads a config or a config provider"
        fixed_config = config

        def config_provider() -> Config:
            return fixed_config

    bots_by_name = {bot.agent_name: bot for bot in bots}
    return ScheduledTaskRuntime(
        runtime_paths=runtime_paths,
        config_provider=config_provider,
        bots=lambda: bots_by_name,
        hooks=hooks if hooks is not None else HookRegistryState(HookRegistry.empty()).lifetime(),
    )


def task_runner(
    client: Any,  # noqa: ANN401
    task_id: str,
    room_id: str,
    config: Config,
    runtime_paths: RuntimePaths,
    conversation_reader: ConversationReader | None = None,
    matrix_admin: HookMatrixAdmin | None = None,
    *,
    config_provider: Callable[[], Config] | None = None,
    hooks: HookRegistryLifetime | None = None,
) -> _TaskRunner:
    """Return one task's runner owned by a ready router bot on ``client``."""
    bot = scheduling_bot(client, conversation_reader=conversation_reader, matrix_admin=matrix_admin)
    runtime = scheduled_task_runtime(
        runtime_paths,
        bot,
        config=config,
        config_provider=config_provider,
        hooks=hooks,
    )
    return _TaskRunner(runtime, ROUTER_AGENT_NAME, room_id, task_id)


async def run_once_task(
    client: Any,  # noqa: ANN401
    task_id: str,
    workflow: ScheduledWorkflow,
    config: Config,
    runtime_paths: RuntimePaths,
    conversation_reader: ConversationReader | None = None,
    *,
    config_provider: Callable[[], Config] | None = None,
) -> None:
    """Run one one-time task to completion on a ready router bot."""
    assert workflow.room_id is not None
    runner = task_runner(
        client,
        task_id,
        workflow.room_id,
        config,
        runtime_paths,
        conversation_reader,
        config_provider=config_provider,
    )
    await runner.run_once(workflow)


async def run_cron_task(
    client: Any,  # noqa: ANN401
    task_id: str,
    workflow: ScheduledWorkflow,
    config: Config,
    runtime_paths: RuntimePaths,
    conversation_reader: ConversationReader | None = None,
    matrix_admin: HookMatrixAdmin | None = None,
    *,
    config_provider: Callable[[], Config] | None = None,
    hooks: HookRegistryLifetime | None = None,
    complete_occurrence: Callable[..., Awaitable[None]] = complete_recurring_occurrence,
) -> None:
    """Run one recurring task on a ready router bot until it ends or completes its first fire."""
    assert workflow.room_id is not None
    runner = task_runner(
        client,
        task_id,
        workflow.room_id,
        config,
        runtime_paths,
        conversation_reader,
        matrix_admin,
        config_provider=config_provider,
        hooks=hooks,
    )

    async def complete_then_stop(*args: object, **kwargs: object) -> None:
        await complete_occurrence(*args, **kwargs)
        raise _FiredOnceError

    with (
        patch.object(scheduling_runtime, "complete_recurring_occurrence", complete_then_stop),
        suppress(_FiredOnceError),
    ):
        await runner.run_cron(workflow)


class _FiredOnceError(BaseException):
    """Ends a test's recurring runner after one completed fire; a BaseException, so the runner reports no failure."""


async def runnable_task(
    client: Any,  # noqa: ANN401
    room_id: str,
    task_id: str,
    *,
    config: Config,
    runtime_paths: RuntimePaths,
    config_provider: Callable[[], Config] | None = None,
) -> ScheduledTaskRecord | None:
    """Return a task's runnable state the way its runner reconciles it before waiting or firing."""
    runner = task_runner(client, task_id, room_id, config, runtime_paths, config_provider=config_provider)
    return await runner._runnable_task()
