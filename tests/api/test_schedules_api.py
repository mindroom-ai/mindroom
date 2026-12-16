"""Tests for schedule management API endpoints."""

import asyncio
import json
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Literal
from unittest.mock import AsyncMock, patch
from urllib.parse import parse_qs, urlsplit

import aiohttp
import httpx
import nio
import pytest
import yaml
from fastapi import FastAPI
from fastapi.testclient import TestClient
from httpx import Response

from mindroom.api import config_lifecycle, main, schedules
from mindroom.api.schedules import _task_response, _task_response_sort_key
from mindroom.config.agent import RoomConfig
from mindroom.config.main import Config
from mindroom.constants import ROUTER_AGENT_NAME
from mindroom.matrix.state import update_matrix_state
from mindroom.matrix_content_keys import SCHEDULED_TASK_EVENT_TYPE, SCHEDULED_TASK_EVENT_TYPES
from mindroom.scheduling.runtime import ScheduledTaskRuntime
from mindroom.scheduling.slots import migrated_slot_id, schedule_address
from mindroom.scheduling.tasks import SCHEDULE_CANCELLED_REASON, CronSchedule, ScheduledTaskRecord, ScheduledWorkflow
from tests.api.conftest import make_api_app, publish_api_config
from tests.runtime_fakes import bind_test_embedded_runtime, ready_runtime
from tests.runtime_fixture_helpers import make_matrix_client_mock, test_runtime_paths
from tests.scheduling_helpers import (
    SCHEDULE_WRITER_ID,
    SharedRoom,
    mixed_schedule_observation_events,
    persist_schedule_writer,
    schedule_runtime_paths,
    scheduled_task_runtime,
    scheduled_task_state_event,
    scheduling_bot,
    serve_stored_task,
)


def _task(
    task_id: str,
    *,
    schedule_type: Literal["once", "cron"] = "once",
    execute_at: datetime | None = None,
    cron_fields: dict[str, str] | None = None,
    message: str = "@mindroom_test_agent ping",
    description: str = "Ping task",
    thread_id: str | None = "$thread123",
    new_thread: bool = False,
    history_limit: int | None = None,
    silent: bool = False,
    timezone: str | None = None,
    cron_timezone: str | None = None,
    status: str = "pending",
) -> ScheduledTaskRecord:
    cron_schedule = None
    if cron_fields:
        cron_schedule = CronSchedule(**cron_fields)

    workflow = ScheduledWorkflow(
        schedule_type=schedule_type,
        execute_at=execute_at,
        cron_schedule=cron_schedule,
        message=message,
        description=description,
        history_limit=history_limit,
        thread_id=thread_id,
        room_id="test_room",
        created_by="@user:localhost",
        new_thread=new_thread,
        silent=silent,
        timezone=timezone,
        cron_timezone=cron_timezone,
    )
    return ScheduledTaskRecord(
        task_id=task_id,
        room_id="test_room",
        status=status,
        created_at=datetime(2026, 1, 1, 12, 0, tzinfo=UTC),
        workflow=workflow,
    )


class _EveryRoom(dict[str, nio.MatrixRoom]):
    """A client's room cache that holds every room, so its bot has joined whichever room a request names."""

    def __contains__(self, room_id: object) -> bool:
        return True

    def __missing__(self, room_id: str) -> nio.MatrixRoom:
        return nio.MatrixRoom(room_id, "@mindroom_test_agent:localhost")


def _lend_bots(*clients: AsyncMock) -> ScheduledTaskRuntime:
    """Lend the app a scheduled-task runtime whose running bots, ``agent0`` onwards, hold these clients."""
    bots = [scheduling_bot(client, agent_name=f"agent{index}") for index, client in enumerate(clients)]
    runtime = scheduled_task_runtime(main._app_runtime_paths(main.app), *bots, config=Config())
    bind_test_embedded_runtime(main.app, scheduled_tasks=runtime)
    return runtime


@contextmanager
def _served_by(client: AsyncMock) -> Iterator[None]:
    """Serve requests through one running bot on ``client`` that has joined every room."""
    client.rooms = _EveryRoom()
    _lend_bots(client)
    yield


def _record_test_room() -> None:
    """Record the configured ``test_room`` as created, so listing reads its tasks under ``!test_room:localhost``."""
    update_matrix_state(
        main._app_runtime_paths(main.app),
        lambda state: state.add_room("test_room", "!test_room:localhost", "#test_room:localhost", "Test Room"),
    )


def _configure_agent_rooms(temp_config_file: Path, rooms: list[str]) -> None:
    """Give ``test_agent`` these rooms and load the config into the app."""
    config_data = yaml.safe_load(temp_config_file.read_text(encoding="utf-8"))
    config_data["agents"]["test_agent"]["rooms"] = rooms
    temp_config_file.write_text(yaml.dump(config_data), encoding="utf-8")
    assert config_lifecycle.load_config_into_app(main._app_runtime_paths(main.app), main.app).loaded


def test_list_schedules_success(test_client: TestClient) -> None:
    """List schedules should return serialized pending tasks."""
    _record_test_room()
    tasks = [
        _task(
            "once1234",
            execute_at=datetime(2026, 2, 10, 15, 30, tzinfo=UTC),
            description="One-time task",
        ),
        _task(
            "cron1234",
            schedule_type="cron",
            cron_fields={"minute": "0", "hour": "9", "day": "*", "month": "*", "weekday": "*"},
            execute_at=None,
            description="Daily task",
            thread_id=None,
            new_thread=True,
            history_limit=5,
            silent=True,
        ),
    ]

    with (
        _served_by(AsyncMock()),
        patch("mindroom.api.schedules.get_scheduled_tasks_for_room", return_value=tasks),
    ):
        response = test_client.get("/api/schedules")

    assert response.status_code == 200
    data = response.json()
    assert data["timezone"] == "UTC"
    assert len(data["tasks"]) == 2
    tasks_by_id = {task["task_id"]: task for task in data["tasks"]}
    assert tasks_by_id["once1234"]["schedule_type"] == "once"
    assert tasks_by_id["once1234"]["new_thread"] is False
    assert tasks_by_id["once1234"]["history_limit"] is None
    assert tasks_by_id["once1234"]["silent"] is False
    assert tasks_by_id["cron1234"]["cron_expression"] == "0 9 * * *"
    assert tasks_by_id["cron1234"]["new_thread"] is True
    assert tasks_by_id["cron1234"]["thread_id"] is None
    assert tasks_by_id["cron1234"]["history_limit"] == 5
    assert tasks_by_id["cron1234"]["silent"] is True


def test_list_schedules_keeps_unresolved_legacy_tasks_pending(tmp_path: Path) -> None:
    """The dashboard sees a blocked task as pending, not a duplicate or a new status."""
    room_id = "!test_room:localhost"
    events = mixed_schedule_observation_events(room_id)
    client = make_matrix_client_mock()
    client.rooms = _EveryRoom()
    config, paths = Config(), schedule_runtime_paths(tmp_path)
    runtime = scheduled_task_runtime(paths, scheduling_bot(client), config=config)
    app = FastAPI()
    app.include_router(schedules.router)

    async def select(_client: nio.AsyncClient, room_id: str, types: tuple[str, ...]) -> nio.RoomGetStateResponse:
        return nio.RoomGetStateResponse([event for event in events if event["type"] in types], room_id)

    read = AsyncMock(side_effect=select)
    with (
        patch.object(type(client), "room_get_filtered_state", read, create=True),
        patch.object(
            schedules,
            "app_state",
            return_value=SimpleNamespace(runtime=SimpleNamespace(scheduled_tasks=runtime)),
        ),
        patch.object(config_lifecycle, "read_committed_runtime_config", return_value=(config, paths)),
        TestClient(app) as test_client,
    ):
        response = test_client.get("/api/schedules", params={"room_id": room_id})

    assert response.status_code == 200
    assert {task["task_id"]: (task["status"], task["thread_id"]) for task in response.json()["tasks"]} == {
        "old-open": ("pending", "$old-open"),
        migrated_slot_id(room_id, "old-moved"): ("pending", "$edited"),
    }
    read.assert_awaited_once_with(client, room_id, SCHEDULED_TASK_EVENT_TYPES)
    client.room_get_state.assert_not_awaited()
    client._send.assert_not_awaited()


@pytest.mark.parametrize("history_failure", [None, "loop", "forbidden"])
def test_retained_slot_history(test_client: TestClient, history_failure: str | None) -> None:
    """Only the opt-in list reads retained settlements, and state wins over history for the same ID."""
    template = json.loads((Path(__file__).parents[1] / "fixtures/schedule-slot.json").read_text())
    room_id = "!test_room:localhost"
    workflow = json.loads(template["content"]["workflow"])

    def event(generation: str, status: str, event_id: str, **envelope: object) -> dict:
        return {
            **template,
            "room_id": room_id,
            "event_id": f"${event_id}",
            "sender": SCHEDULE_WRITER_ID,
            "content": {
                **template["content"],
                "task_id": f"s1_abc_defghijklmno_{generation * 16}",
                "status": status,
                "workflow": json.dumps({**workflow, "room_id": room_id, "description": event_id}),
            },
            **envelope,
        }

    current = event("N", "pending", "current")
    retained = event("O", "completed", "retained")
    client = make_matrix_client_mock()
    client.access_token = "test-token"  # noqa: S105 - Fake Matrix access token.
    client.room_get_state.return_value = nio.RoomGetStateResponse([current], room_id)
    first = [
        event("N", "cancelled", "superseded"),
        retained,
        event("O", "failed", "older-duplicate"),
        event("P", "pending", "old-pending"),
        event("U", "failed", "untrusted", sender="@other:localhost"),
        event("R", "cancelled", "redacted", unsigned={"redacted_because": {}}),
        event("M", "cancelled", "message", state_key=None),
        event("K", "cancelled", "wrong-key", state_key="v1:other"),
    ]
    tokens = []

    async def send(response_class: type, method: str, path: str, *, response_data: tuple[str]) -> object:
        assert method == "GET"
        url = urlsplit(path)
        assert url.path.endswith("/messages")
        query = parse_qs(url.query)
        assert query["dir"] == ["b"]
        assert json.loads(query["filter"][0]) == {"types": [template["type"]]}
        assert response_data == (room_id,)
        token = query.get("from", [None])[0]
        tokens.append(token)
        if token is None:
            payload = {"start": "latest", "end": "gap", "chunk": first}
        elif token == "gap":  # noqa: S105 - Pagination cursor.
            payload = {"start": "gap", "end": "past", "chunk": []}
        elif history_failure == "forbidden":
            return nio.RoomMessagesError("not in room", "M_FORBIDDEN")
        else:
            payload = {"start": "past", "chunk": [event("L", "cancelled", "older")]}
            if history_failure == "loop":
                payload["end"] = "gap"
        return response_class.from_dict(payload, room_id)

    client._send.side_effect = send
    params = {"room_id": room_id}
    default = _send_with(test_client, client, "GET", "/api/schedules", params=params)
    assert default.status_code == 200
    assert [task["description"] for task in default.json()["tasks"]] == ["current"]
    client._send.assert_not_awaited()

    response = _send_with(test_client, client, "GET", "/api/schedules", params={**params, "include_cancelled": True})
    assert response.status_code == 200
    data = response.json()
    assert tokens == [None, "gap", "past"]
    if history_failure:
        assert not data["tasks"]
        (error,) = data["unreadable_rooms"]
        assert error["room_id"] == room_id
        assert ("cursor" if history_failure == "loop" else "M_FORBIDDEN") in error["error"]
    else:
        assert data["unreadable_rooms"] == []
        assert [task["description"] for task in data["tasks"]] == ["current", "retained", "older"]


@pytest.mark.parametrize(
    ("failure", "reason"),
    [
        (
            nio.RoomGetStateError.from_dict(
                {"errcode": "M_FORBIDDEN", "error": "You are not in the room"},
                room_id="!unreadable:localhost",
            ),
            "RoomGetStateError: M_FORBIDDEN You are not in the room",
        ),
        (
            aiohttp.ClientPayloadError("Response payload is not completed"),
            "ClientPayloadError: Response payload is not completed",
        ),
        (
            # A lent client whose bot closed its session past the stop bound.
            nio.LocalProtocolError("AsyncClient has been disposed"),
            "LocalProtocolError: AsyncClient has been disposed",
        ),
        (TimeoutError("Room state read timed out"), "TimeoutError: Room state read timed out"),
    ],
    ids=["error response", "broken-off response", "disposed client", "read timeout"],
)
def test_list_schedules_reports_an_unreadable_room_beside_the_readable_ones(
    test_client: TestClient,
    temp_config_file: Path,
    failure: object,
    reason: str,
) -> None:
    """A room whose state cannot be read is reported with the reason instead of looking empty or failing the list."""
    _configure_agent_rooms(temp_config_file, ["!readable:localhost", "!unreadable:localhost"])

    async def room_get_state(room_id: str) -> object:
        if room_id == "!unreadable:localhost":
            if isinstance(failure, Exception):
                raise failure
            return failure
        return nio.RoomGetStateResponse.from_dict(
            [
                scheduled_task_state_event(
                    "s1_abc1234500000000_14f8f4bb8c0e79a0",
                    _stored(room_id=room_id),
                    room_id=room_id,
                ),
            ],
            room_id=room_id,
        )

    client = make_matrix_client_mock()
    client.room_get_state = AsyncMock(side_effect=room_get_state)
    response = _send_with(test_client, client, "GET", path="/api/schedules")

    assert response.status_code == 200
    data = response.json()
    assert [(task["task_id"], task["room_id"]) for task in data["tasks"]] == [
        ("s1_abc1234500000000_14f8f4bb8c0e79a0", "!readable:localhost"),
    ]
    assert data["unreadable_rooms"] == [
        {
            "room_id": "!unreadable:localhost",
            "room_alias": None,
            "error": f"Unable to retrieve scheduled tasks: {reason}",
        },
    ]


def test_list_schedules_reads_a_room_configured_by_alias_under_its_room_id(
    test_client: TestClient,
    temp_config_file: Path,
) -> None:
    """A configured alias is read once under the room ID it resolves to, and one that does not resolve says why."""
    _configure_agent_rooms(temp_config_file, ["#test_room:localhost", "test_room", "gone", "#gone:localhost"])
    # The room key and the alias name the same room, which must be read once.
    _record_test_room()

    client = make_matrix_client_mock()
    client.room_resolve_alias = AsyncMock(
        return_value=nio.RoomResolveAliasError.from_dict(
            {"errcode": "M_NOT_FOUND", "error": "Room alias #gone:localhost not found"},
        ),
    )
    client.room_get_state = AsyncMock(
        return_value=nio.RoomGetStateResponse.from_dict(
            [
                scheduled_task_state_event(
                    "s1_abc1234500000000_14f8f4bb8c0e79a0",
                    _stored(room_id="!test_room:localhost"),
                    room_id="!test_room:localhost",
                ),
            ],
            room_id="!test_room:localhost",
        ),
    )
    response = _send_with(test_client, client, "GET", path="/api/schedules")

    assert response.status_code == 200
    data = response.json()
    client.room_resolve_alias.assert_awaited_once_with("#gone:localhost")
    client.room_get_state.assert_awaited_once_with("!test_room:localhost")
    assert [(task["task_id"], task["room_id"]) for task in data["tasks"]] == [
        ("s1_abc1234500000000_14f8f4bb8c0e79a0", "!test_room:localhost"),
    ]
    assert data["unreadable_rooms"] == [
        {
            "room_id": "#gone:localhost",
            "room_alias": "#gone:localhost",
            "error": "Unable to resolve room alias: RoomResolveAliasError: M_NOT_FOUND Room alias #gone:localhost not found",
        },
    ]


@pytest.mark.parametrize(
    "failure",
    [
        aiohttp.ClientPayloadError("Response payload is not completed"),
        # A lent client whose bot closed its session past the stop bound.
        nio.LocalProtocolError("AsyncClient has been disposed"),
    ],
    ids=["broken-off response", "disposed client"],
)
def test_list_schedules_reports_an_alias_whose_lookup_broke_off_beside_the_readable_rooms(
    test_client: TestClient,
    temp_config_file: Path,
    failure: Exception,
) -> None:
    """An alias lookup that breaks off is reported with the reason, and the other rooms' tasks are still listed."""
    # The broken-off lookup comes first, so the next reference must not inherit its outcome.
    _configure_agent_rooms(temp_config_file, ["flaky", "#flaky:localhost", "readable", "#readable:localhost"])

    client = make_matrix_client_mock()
    client.room_resolve_alias = AsyncMock(
        side_effect=[
            failure,
            nio.RoomResolveAliasResponse(room_alias="#readable:localhost", room_id="!readable:localhost", servers=[]),
        ],
    )
    client.room_get_state = AsyncMock(
        return_value=nio.RoomGetStateResponse.from_dict(
            [
                scheduled_task_state_event(
                    "s1_abc1234500000000_14f8f4bb8c0e79a0",
                    _stored(room_id="!readable:localhost"),
                    room_id="!readable:localhost",
                ),
            ],
            room_id="!readable:localhost",
        ),
    )
    response = _send_with(test_client, client, "GET", path="/api/schedules")

    assert response.status_code == 200
    data = response.json()
    assert [(task["task_id"], task["room_id"]) for task in data["tasks"]] == [
        ("s1_abc1234500000000_14f8f4bb8c0e79a0", "!readable:localhost"),
    ]
    assert data["unreadable_rooms"] == [
        {
            "room_id": "#flaky:localhost",
            "room_alias": "#flaky:localhost",
            "error": f"Unable to resolve room alias: {type(failure).__name__}: {failure}",
        },
    ]


def test_list_schedules_filtered_by_alias_reads_only_that_room(test_client: TestClient) -> None:
    """A room filter written as an alias is read under the room ID it resolves to."""
    client = make_matrix_client_mock()
    client.room_resolve_alias = AsyncMock(
        return_value=nio.RoomResolveAliasResponse(
            room_alias="#lobby:example.org",
            room_id="!lobby:localhost",
            servers=[],
        ),
    )
    client.room_get_state = AsyncMock(return_value=nio.RoomGetStateResponse.from_dict([], room_id="!lobby:localhost"))
    response = _send_with(test_client, client, "GET", path="/api/schedules", params={"room_id": "#lobby:example.org"})

    assert response.status_code == 200
    client.room_get_state.assert_awaited_once_with("!lobby:localhost")


def test_list_reads_room_through_joined_agent_without_owner_account(test_client: TestClient) -> None:
    """The listing reads a room through a running agent that joined it, with no owner account running."""
    _record_test_room()
    outsider = make_matrix_client_mock(user_id="@mindroom_outsider:localhost")
    outsider.rooms = {}
    member = make_matrix_client_mock(user_id="@mindroom_member:localhost")
    member.room_get_state = AsyncMock(
        return_value=nio.RoomGetStateResponse.from_dict(
            [
                scheduled_task_state_event(
                    "s1_abc1234500000000_14f8f4bb8c0e79a0",
                    _stored(room_id="!test_room:localhost"),
                    room_id="!test_room:localhost",
                ),
            ],
            room_id="!test_room:localhost",
        ),
    )
    _lend_bots(outsider, member)

    with patch("mindroom.scheduling.tasks.persisted_bot_user_ids", return_value=frozenset({SCHEDULE_WRITER_ID})):
        response = test_client.get("/api/schedules")

    assert response.status_code == 200
    data = response.json()
    assert [(task["task_id"], task["room_id"]) for task in data["tasks"]] == [
        ("s1_abc1234500000000_14f8f4bb8c0e79a0", "!test_room:localhost"),
    ]
    assert data["unreadable_rooms"] == []
    outsider.room_get_state.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.usefixtures("test_client")
async def test_a_stopping_bot_waits_for_the_read_it_is_lent_for_and_is_not_lent_again() -> None:
    """A bot's stop waits for the listing that reads through its client, and the next listing reads through another."""
    _record_test_room()
    state = nio.RoomGetStateResponse.from_dict(
        [
            scheduled_task_state_event(
                "s1_abc1234500000000_14f8f4bb8c0e79a0",
                _stored(room_id="!test_room:localhost"),
                room_id="!test_room:localhost",
            ),
        ],
        room_id="!test_room:localhost",
    )
    reading, finish = asyncio.Event(), asyncio.Event()

    async def held_read(_room_id: str) -> nio.RoomGetStateResponse:
        reading.set()
        await finish.wait()
        return state

    # At equal power the lower Matrix ID is the room's steward.
    steward = make_matrix_client_mock(user_id="@mindroom_a:localhost")
    steward.rooms = _EveryRoom()
    steward.room_get_state = AsyncMock(side_effect=held_read)
    other = make_matrix_client_mock(user_id="@mindroom_b:localhost")
    other.rooms = _EveryRoom()
    other.room_get_state = AsyncMock(return_value=state)
    runtime = _lend_bots(steward, other)

    with patch("mindroom.scheduling.tasks.persisted_bot_user_ids", return_value=frozenset({SCHEDULE_WRITER_ID})):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://localhost") as http:
            listing = asyncio.create_task(http.get("/api/schedules"))
            await asyncio.wait_for(reading.wait(), timeout=2)
            stopping = asyncio.create_task(runtime.release({"agent0"}))
            await asyncio.sleep(0.01)
            stop_waited = not stopping.done()
            finish.set()
            first = await asyncio.wait_for(listing, timeout=2)
            await asyncio.wait_for(stopping, timeout=2)
            second = await http.get("/api/schedules")

    assert stop_waited
    assert [[task["task_id"] for task in response.json()["tasks"]] for response in (first, second)] == [
        ["s1_abc1234500000000_14f8f4bb8c0e79a0"],
        ["s1_abc1234500000000_14f8f4bb8c0e79a0"],
    ]
    steward.room_get_state.assert_awaited_once()
    other.room_get_state.assert_awaited_once()


def test_room_with_no_joined_bot_is_unreadable(test_client: TestClient) -> None:
    """A room no running bot has joined is listed as unreadable, and its tasks can be neither edited nor cancelled."""
    _record_test_room()
    outsider = make_matrix_client_mock(user_id="@mindroom_outsider:localhost")
    outsider.rooms = {}
    _lend_bots(outsider)
    reason = "Unable to retrieve scheduled tasks: no agent that joined room `!test_room:localhost` is running right now"

    listing = test_client.get("/api/schedules")
    edit = test_client.put(
        "/api/schedules/s1_abc1234500000000_14f8f4bb8c0e79a0",
        json={"room_id": "test_room", "message": "updated"},
    )
    cancel = test_client.delete("/api/schedules/s1_abc1234500000000_14f8f4bb8c0e79a0", params={"room_id": "test_room"})

    assert listing.status_code == 200
    assert listing.json()["tasks"] == []
    assert [(room["room_id"], room["error"]) for room in listing.json()["unreadable_rooms"]] == [
        ("!test_room:localhost", reason),
    ]
    assert [(edit.status_code, edit.json()["detail"]), (cancel.status_code, cancel.json()["detail"])] == [
        (500, reason),
        (500, reason),
    ]
    outsider.room_get_state.assert_not_awaited()
    outsider.room_put_state.assert_not_awaited()


def test_list_while_no_bot_runs_reports_each_recorded_room_and_alias(
    test_client: TestClient,
    temp_config_file: Path,
) -> None:
    """With no bot running, a recorded room is unreadable and an alias only the homeserver knows is unresolved."""
    _configure_agent_rooms(temp_config_file, ["test_room", "elsewhere", "#elsewhere:localhost"])
    _record_test_room()

    response = test_client.get("/api/schedules")

    assert response.status_code == 200
    assert response.json()["tasks"] == []
    assert [(room["room_id"], room["error"]) for room in response.json()["unreadable_rooms"]] == [
        ("#elsewhere:localhost", "Unable to resolve room alias: no agent is running"),
        (
            "!test_room:localhost",
            "Unable to retrieve scheduled tasks: no agent that joined room `!test_room:localhost` is running right now",
        ),
    ]


def test_list_schedules_without_rooms_needs_no_matrix_account(test_client: TestClient, temp_config_file: Path) -> None:
    """With no room configured, the list is empty before MindRoom has created its Matrix accounts."""
    _configure_agent_rooms(temp_config_file, [])

    response = test_client.get("/api/schedules")

    assert response.status_code == 200
    assert response.json() == {"timezone": "UTC", "tasks": [], "unreadable_rooms": []}


def test_list_schedules_skips_a_configured_room_not_created_yet(test_client: TestClient) -> None:
    """A room key with no created room holds no tasks, so it is neither read nor reported unreadable."""
    client = make_matrix_client_mock()
    response = _send_with(test_client, client, "GET", path="/api/schedules")

    assert response.status_code == 200
    assert response.json()["tasks"] == []
    assert response.json()["unreadable_rooms"] == []
    client.room_get_state.assert_not_awaited()


def test_list_schedules_invalid_cron_does_not_fail(test_client: TestClient) -> None:
    """Invalid stored cron values should not crash schedule listing."""
    _record_test_room()
    tasks = [
        _task(
            "badcron1",
            schedule_type="cron",
            cron_fields={"minute": "70", "hour": "*", "day": "*", "month": "*", "weekday": "*"},
            execute_at=None,
            description="Invalid cron task",
        ),
    ]

    with (
        _served_by(AsyncMock()),
        patch("mindroom.api.schedules.get_scheduled_tasks_for_room", return_value=tasks),
    ):
        response = test_client.get("/api/schedules")

    assert response.status_code == 200
    data = response.json()
    assert len(data["tasks"]) == 1
    assert data["tasks"][0]["task_id"] == "badcron1"
    assert data["tasks"][0]["next_run_at"] is None


def test_list_schedules_describes_each_task_in_its_own_timezone(test_client: TestClient) -> None:
    """A task stored with a timezone is described in it; one without falls back to the global timezone (UTC here)."""
    _record_test_room()
    midnight_utc = {"minute": "0", "hour": "0", "day": "*", "month": "*", "weekday": "*"}
    tasks = [
        _task("tokyo123", schedule_type="cron", cron_fields=midnight_utc, timezone="Asia/Tokyo"),
        _task("global12", schedule_type="cron", cron_fields=midnight_utc),
    ]

    with (
        _served_by(AsyncMock()),
        patch("mindroom.api.schedules.get_scheduled_tasks_for_room", return_value=tasks),
    ):
        response = test_client.get("/api/schedules")

    assert response.status_code == 200
    tasks_by_id = {task["task_id"]: task for task in response.json()["tasks"]}
    assert tasks_by_id["tokyo123"]["cron_description"] == "At 09:00 (Asia/Tokyo)"
    assert tasks_by_id["global12"]["cron_description"] == "At 00:00 (UTC)"


def test_update_schedule_once_success(test_client: TestClient) -> None:
    """Update endpoint should persist prompt and once schedule changes."""
    existing_task = _task(
        "s1_abc1234500000000_14f8f4bb8c0e79a0",
        execute_at=datetime(2026, 2, 10, 9, 0, tzinfo=UTC),
        description="Original description",
        message="@mindroom_test_agent original",
        thread_id=None,
        new_thread=True,
    )
    updated_workflow = ScheduledWorkflow(
        schedule_type="once",
        execute_at=datetime(2026, 3, 1, 10, 0, tzinfo=UTC),
        message="@mindroom_test_agent updated",
        description="Updated description",
        thread_id=existing_task.workflow.thread_id,
        room_id="test_room",
        created_by=existing_task.workflow.created_by,
        new_thread=existing_task.workflow.new_thread,
        silent=True,
    )
    updated_task = ScheduledTaskRecord(
        task_id="s1_abc1234500000000_14f8f4bb8c0e79a0",
        room_id="test_room",
        status="pending",
        created_at=existing_task.created_at,
        workflow=updated_workflow,
    )
    save_mock = AsyncMock(return_value=updated_task)

    with (
        _served_by(AsyncMock()),
        patch("mindroom.api.schedules.require_scheduled_task", return_value=existing_task),
        patch("mindroom.api.schedules.save_edited_scheduled_task", save_mock),
    ):
        response = test_client.put(
            "/api/schedules/s1_abc1234500000000_14f8f4bb8c0e79a0",
            json={
                "room_id": "test_room",
                "schedule_type": "once",
                "execute_at": "2026-03-01T10:00:00Z",
                "message": "@mindroom_test_agent updated",
                "description": "Updated description",
                "silent": True,
            },
        )

    assert response.status_code == 200
    data = response.json()
    assert data["task_id"] == "s1_abc1234500000000_14f8f4bb8c0e79a0"
    assert data["schedule_type"] == "once"
    assert data["message"] == "@mindroom_test_agent updated"
    assert data["description"] == "Updated description"
    assert data["execute_at"] == "2026-03-01T10:00:00Z"
    assert data["new_thread"] is True
    assert data["silent"] is True
    save_mock.assert_awaited_once()
    assert save_mock.await_args.kwargs["existing_task"] is existing_task
    assert save_mock.await_args.kwargs["workflow"].new_thread is True
    assert save_mock.await_args.kwargs["workflow"].silent is True
    assert save_mock.await_args.kwargs["config"].timezone == "UTC"


def test_update_schedule_invalid_cron_expression(test_client: TestClient) -> None:
    """Invalid cron expressions should return 400."""
    existing_task = _task(
        "cronbad1",
        schedule_type="cron",
        cron_fields={"minute": "0", "hour": "9", "day": "*", "month": "*", "weekday": "*"},
        execute_at=None,
        description="Cron task",
    )

    with (
        _served_by(AsyncMock()),
        patch("mindroom.api.schedules.require_scheduled_task", return_value=existing_task),
    ):
        response = test_client.put(
            "/api/schedules/cronbad1",
            json={
                "room_id": "test_room",
                "schedule_type": "cron",
                "cron_expression": "bad cron",
            },
        )

    assert response.status_code == 400
    assert "Invalid cron expression" in response.json()["detail"]


def test_cancel_schedule_success(test_client: TestClient) -> None:
    """Cancel endpoint should return success wrapper."""
    cancel_mock = AsyncMock(return_value="✅ Cancelled task `s1_abc1234500000000_14f8f4bb8c0e79a0`")
    with (
        _served_by(AsyncMock()),
        patch("mindroom.api.schedules.cancel_scheduled_task", cancel_mock),
    ):
        response = test_client.delete("/api/schedules/s1_abc1234500000000_14f8f4bb8c0e79a0?room_id=test_room")

    assert response.status_code == 200
    assert response.json()["success"] is True
    assert cancel_mock.await_args.kwargs["task_id"] == "s1_abc1234500000000_14f8f4bb8c0e79a0"
    assert cancel_mock.await_args.kwargs["room_id"] == "test_room"


@pytest.mark.parametrize("malformed", [False, True])
def test_dashboard_cancels_unconverted_router_schedule_without_a_responder(tmp_path: Path, malformed: bool) -> None:
    """Removing the last responder does not take away Dashboard cancellation."""
    paths = test_runtime_paths(tmp_path)
    config = Config(rooms={"test_room": RoomConfig()})
    api_app = make_api_app(paths)
    api_app.include_router(schedules.router)
    publish_api_config(api_app, config)
    persist_schedule_writer(paths)
    room = SharedRoom({SCHEDULE_WRITER_ID: 100}, room_id="!test_room:localhost")
    client = room.client(SCHEDULE_WRITER_ID)
    router = scheduling_bot(client, agent_name=ROUTER_AGENT_NAME)
    old_id = "old-task"
    source = SCHEDULED_TASK_EVENT_TYPE, old_id
    workflow = _task(old_id, execute_at=datetime(2026, 2, 10, 9, 0, tzinfo=UTC)).workflow
    workflow = workflow.model_copy(update={"room_id": room.room_id, "pre_approved_call": True})
    payload = {"workflow": "{not json" if malformed else workflow.model_dump_json()}
    room._put(*source, payload, SCHEDULE_WRITER_ID)

    runtime = ready_runtime(config, paths)
    runtime.fleet.add(ROUTER_AGENT_NAME, router)
    main.bind_embedded_runtime(api_app, runtime.embedded_runtime())
    try:
        with patch("mindroom.scheduling.tasks.withdraw_scheduled_call", new_callable=AsyncMock) as withdraw:
            dashboard = TestClient(api_app)
            response = dashboard.delete(f"/api/schedules/{old_id}", params={"room_id": room.room_id})
            if malformed:
                assert response.status_code == 200, response.json()
                repeat = dashboard.delete(f"/api/schedules/{old_id}", params={"room_id": room.room_id})
                assert repeat.status_code == 404
    finally:
        asyncio.run(runtime._workflow_runtime.close_store())

    assert response.status_code == 200, response.json()
    assert response.json()["success"] is True
    withdraw.assert_awaited_once_with(old_id, reason=SCHEDULE_CANCELLED_REASON)
    slot_id = migrated_slot_id(room.room_id, old_id)
    if malformed:
        assert schedule_address(slot_id) not in room.events
        assert room.events[source]["content"] == {}
    else:
        slot = room.task(slot_id)["content"]
        assert (slot["status"], slot["owner"], slot["legacy_id"]) == ("cancelled", SCHEDULE_WRITER_ID, old_id)
        assert slot["revision"] == room.events[source]["event_id"]
        assert room.events[source]["content"] == payload
    client.room_put_state.assert_awaited_once()


@pytest.mark.parametrize(
    ("existing_task", "request_json"),
    [
        (
            _task("switch01", execute_at=datetime(2026, 2, 10, 9, 0, tzinfo=UTC), thread_id=None, new_thread=True),
            {"room_id": "test_room", "schedule_type": "cron", "cron_expression": "30 8 * * 1-5"},
        ),
        (
            _task(
                "switch02",
                schedule_type="cron",
                cron_fields={"minute": "0", "hour": "9", "day": "*", "month": "*", "weekday": "*"},
                execute_at=None,
            ),
            {"room_id": "test_room", "schedule_type": "once", "execute_at": "2026-04-01T12:00:00Z"},
        ),
    ],
    ids=["once-to-cron", "cron-to-once"],
)
def test_update_schedule_cannot_switch_schedule_type(
    test_client: TestClient,
    existing_task: ScheduledTaskRecord,
    request_json: dict[str, str],
) -> None:
    """Switching a task between once and cron is rejected by the API."""
    save_mock = AsyncMock()

    with (
        _served_by(AsyncMock()),
        patch("mindroom.api.schedules.require_scheduled_task", return_value=existing_task),
        patch("mindroom.api.schedules.save_edited_scheduled_task", save_mock),
    ):
        response = test_client.put(f"/api/schedules/{existing_task.task_id}", json=request_json)

    assert response.status_code == 400
    assert "Changing schedule_type is not supported" in response.json()["detail"]
    save_mock.assert_not_awaited()


def test_update_schedule_conflicting_fields(test_client: TestClient) -> None:
    """Sending execute_at with cron schedule_type should return 400."""
    existing_task = _task(
        "conflict1",
        schedule_type="cron",
        cron_fields={"minute": "0", "hour": "9", "day": "*", "month": "*", "weekday": "*"},
        execute_at=None,
    )

    with (
        _served_by(AsyncMock()),
        patch("mindroom.api.schedules.require_scheduled_task", return_value=existing_task),
    ):
        response = test_client.put(
            "/api/schedules/conflict1",
            json={
                "room_id": "test_room",
                "schedule_type": "cron",
                "execute_at": "2026-04-01T12:00:00Z",
            },
        )

    assert response.status_code == 400
    assert "execute_at" in response.json()["detail"]


def test_update_schedule_empty_message(test_client: TestClient) -> None:
    """Updating with an empty message should return 400."""
    existing_task = _task(
        "empty_msg",
        execute_at=datetime(2026, 2, 10, 9, 0, tzinfo=UTC),
    )

    with (
        _served_by(AsyncMock()),
        patch("mindroom.api.schedules.require_scheduled_task", return_value=existing_task),
    ):
        response = test_client.put(
            "/api/schedules/empty_msg",
            json={
                "room_id": "test_room",
                "message": "   ",
            },
        )

    assert response.status_code == 400
    assert "message" in response.json()["detail"]


def _matrix_client_storing(content: dict[str, object] | None, *, put_error: bool = False) -> AsyncMock:
    """Return a Matrix client whose room stores one bot-written task with ``content``, or none."""
    client = make_matrix_client_mock()
    client.homeserver = "http://localhost:8008"
    serve_stored_task(client, "test_room", "s1_abc1234500000000_14f8f4bb8c0e79a0", content)
    if put_error:
        client.room_put_state = AsyncMock(
            return_value=nio.RoomPutStateError(message="denied", status_code="M_FORBIDDEN"),
        )
    else:
        client.room_put_state = AsyncMock(return_value=nio.RoomPutStateResponse(event_id="$put", room_id="test_room"))
    return client


def _stored(status: str = "pending", *, room_id: str = "test_room") -> dict[str, object]:
    workflow = _task(
        "s1_abc1234500000000_14f8f4bb8c0e79a0",
        execute_at=datetime(2026, 2, 10, 9, 0, tzinfo=UTC),
    ).workflow
    return {
        "task_id": "s1_abc1234500000000_14f8f4bb8c0e79a0",
        "status": status,
        "workflow": workflow.model_copy(update={"room_id": room_id}).model_dump_json(),
    }


def _send_with(
    test_client: TestClient,
    client: AsyncMock,
    method: str,
    path: str = "/api/schedules/s1_abc1234500000000_14f8f4bb8c0e79a0",
    **kwargs: object,
) -> Response:
    with (
        _served_by(client),
        patch("mindroom.scheduling.tasks.persisted_bot_user_ids", return_value=frozenset({SCHEDULE_WRITER_ID})),
    ):
        return test_client.request(method, path, **kwargs)


def test_cancel_of_a_missing_task_is_not_found(test_client: TestClient) -> None:
    """Cancelling a task the room does not store answers 404 with the scheduler's reason."""
    response = _send_with(test_client, _matrix_client_storing(None), "DELETE", params={"room_id": "test_room"})

    assert response.status_code == 404
    assert response.json()["detail"] == "Task `s1_abc1234500000000_14f8f4bb8c0e79a0` not found."


def test_cancel_whose_state_write_is_refused_is_a_server_error(test_client: TestClient) -> None:
    """A cancellation Matrix refuses to store answers 500 with the scheduler's reason."""
    client = _matrix_client_storing(_stored(), put_error=True)

    response = _send_with(test_client, client, "DELETE", params={"room_id": "test_room"})

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "Failed to cancel task `s1_abc1234500000000_14f8f4bb8c0e79a0`: I need moderator rights in this room to save schedules."
    )


def test_cancel_of_a_task_whose_workflow_no_longer_parses(test_client: TestClient) -> None:
    """An invalid slot is not a cancellable occupant."""
    client = _matrix_client_storing(
        {"task_id": "s1_abc1234500000000_14f8f4bb8c0e79a0", "status": "pending", "workflow": "{not json"},
    )

    with patch("mindroom.scheduling.tasks.withdraw_scheduled_call", new=AsyncMock()) as withdraw:
        response = _send_with(test_client, client, "DELETE", params={"room_id": "test_room"})

    assert response.status_code == 404
    withdraw.assert_not_awaited()
    client.room_put_state.assert_not_awaited()


def test_cancel_of_a_task_that_already_ended_is_a_bad_request(test_client: TestClient) -> None:
    """Cancelling a task that already ran answers 400 with its status and leaves it as stored."""
    client = _matrix_client_storing(_stored("completed"))

    response = _send_with(test_client, client, "DELETE", params={"room_id": "test_room"})

    assert response.status_code == 400
    assert (
        response.json()["detail"]
        == "Task `s1_abc1234500000000_14f8f4bb8c0e79a0` cannot be cancelled because it is `completed`."
    )
    client.room_put_state.assert_not_awaited()


@pytest.mark.parametrize(
    ("method", "kwargs"),
    [
        ("PUT", {"json": {"room_id": "test_room", "message": "updated"}}),
        ("DELETE", {"params": {"room_id": "test_room"}}),
    ],
)
def test_edit_or_cancel_whose_task_cannot_be_read_is_a_server_error(
    test_client: TestClient,
    method: str,
    kwargs: dict[str, object],
) -> None:
    """An edit or cancellation whose task read fails answers 500 with the scheduler's reason."""
    client = _matrix_client_storing(_stored())
    read_error = nio.RoomGetStateEventError(message="rate limited", status_code="M_LIMIT_EXCEEDED")
    client.room_get_state_event = AsyncMock(return_value=read_error)

    response = _send_with(test_client, client, method, **kwargs)

    assert response.status_code == 500
    assert (
        response.json()["detail"]
        == f"Failed to get scheduled task at `com.mindroom.scheduled.slot/v1:abc1234500000000` from room `test_room`: {read_error}"
    )
    client.room_put_state.assert_not_awaited()


def test_edit_of_a_task_whose_state_no_longer_parses_is_not_found(test_client: TestClient) -> None:
    """An invalid slot cannot be edited into runnable work."""
    client = _matrix_client_storing(
        {"task_id": "s1_abc1234500000000_14f8f4bb8c0e79a0", "status": "pending", "workflow": "{not json"},
    )

    response = _send_with(test_client, client, "PUT", json={"room_id": "test_room", "message": "updated"})

    assert response.status_code == 404
    assert response.json()["detail"] == "Task `s1_abc1234500000000_14f8f4bb8c0e79a0` not found."
    client.room_put_state.assert_not_awaited()


def test_edit_of_a_missing_task_is_not_found(test_client: TestClient) -> None:
    """Editing a task the room does not store answers 404."""
    response = _send_with(
        test_client,
        _matrix_client_storing(None),
        "PUT",
        json={"room_id": "test_room", "message": "updated"},
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Task `s1_abc1234500000000_14f8f4bb8c0e79a0` not found."


def test_edit_of_a_cancelled_task_is_a_bad_request(test_client: TestClient) -> None:
    """Editing a task that no longer runs answers 400 with its status."""
    response = _send_with(
        test_client,
        _matrix_client_storing(_stored("cancelled")),
        "PUT",
        json={"room_id": "test_room", "message": "updated"},
    )

    assert response.status_code == 400
    assert (
        response.json()["detail"]
        == "Task `s1_abc1234500000000_14f8f4bb8c0e79a0` cannot be edited because it is `cancelled`."
    )


def test_edit_whose_state_write_is_refused_is_a_server_error(test_client: TestClient) -> None:
    """An edit Matrix refuses to store answers 500 with the scheduler's reason, as a refused cancellation does."""
    client = _matrix_client_storing(_stored(), put_error=True)

    response = _send_with(test_client, client, "PUT", json={"room_id": "test_room", "message": "updated"})

    assert response.status_code == 500
    assert response.json()["detail"] == "I need moderator rights in this room to save schedules."


def test_task_response_derives_display_fields_and_sort_order(tmp_path: Path) -> None:
    """API task responses should derive display fields and sort pending tasks first."""
    current_time = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
    runtime_paths = test_runtime_paths(tmp_path)
    once_record = _task(
        "once123",
        schedule_type="once",
        execute_at=datetime(2026, 1, 2, 9, 30, tzinfo=UTC),
        message="one-time message",
        description="One-time task",
        new_thread=True,
        status="cancelled",
    )
    cron_record = _task(
        "cron123",
        schedule_type="cron",
        cron_fields={"minute": "0", "hour": "9", "day": "*", "month": "*", "weekday": "*"},
        message="cron message",
        description="Cron task",
        thread_id="$thread1",
    )

    once_response = _task_response(once_record, timezone="UTC", runtime_paths=runtime_paths, current_time=current_time)
    cron_response = _task_response(cron_record, timezone="UTC", runtime_paths=runtime_paths, current_time=current_time)

    assert once_response.task_id == "once123"
    assert once_response.status == "cancelled"
    assert once_response.next_run_at == datetime(2026, 1, 2, 9, 30, tzinfo=UTC)
    assert once_response.cron_expression is None
    assert once_response.new_thread is True
    assert once_response.silent is False
    assert cron_response.cron_expression == "0 9 * * *"
    assert cron_response.cron_description == "At 09:00 (UTC)"
    assert cron_response.next_run_at == datetime(2026, 1, 2, 9, 0, tzinfo=UTC)
    assert cron_response.created_by == "@user:localhost"
    assert cron_response.thread_id == "$thread1"
    assert cron_response.silent is False
    assert sorted([once_response, cron_response], key=_task_response_sort_key) == [cron_response, once_response]


def test_list_and_update_schedules_expose_and_preserve_cron_timezone(test_client: TestClient) -> None:
    """GET exposes read-only timezone/cron_timezone and PUT preserves existing cron_timezone and created_by."""
    _record_test_room()
    local_cron = _task(
        "local123",
        schedule_type="cron",
        cron_fields={"minute": "0", "hour": "9", "day": "*", "month": "*", "weekday": "*"},
        timezone="America/Los_Angeles",
        cron_timezone="America/Los_Angeles",
    )
    legacy_cron = _task(
        "legacy12",
        schedule_type="cron",
        cron_fields={"minute": "0", "hour": "9", "day": "*", "month": "*", "weekday": "*"},
        timezone="America/Los_Angeles",
        cron_timezone=None,
    )

    with (
        _served_by(AsyncMock()),
        patch("mindroom.api.schedules.get_scheduled_tasks_for_room", return_value=[local_cron, legacy_cron]),
    ):
        listed = test_client.get("/api/schedules")

    assert listed.status_code == 200
    by_id = {task["task_id"]: task for task in listed.json()["tasks"]}
    assert by_id["local123"]["timezone"] == "America/Los_Angeles"
    assert by_id["local123"]["cron_timezone"] == "America/Los_Angeles"
    assert by_id["local123"]["cron_description"] == "At 09:00 (America/Los_Angeles)"
    assert by_id["legacy12"]["timezone"] == "America/Los_Angeles"
    assert by_id["legacy12"]["cron_timezone"] is None
    assert by_id["legacy12"]["cron_description"] != "At 09:00 (America/Los_Angeles)"

    async def echo_save(
        *,
        workflow: ScheduledWorkflow,
        existing_task: ScheduledTaskRecord,
        **_kwargs: object,
    ) -> ScheduledTaskRecord:
        return ScheduledTaskRecord(
            task_id=existing_task.task_id,
            room_id=existing_task.room_id,
            status="pending",
            created_at=existing_task.created_at,
            workflow=workflow,
        )

    save_mock = AsyncMock(side_effect=echo_save)
    with (
        _served_by(AsyncMock()),
        patch("mindroom.api.schedules.require_scheduled_task", side_effect=[legacy_cron, local_cron]),
        patch("mindroom.api.schedules.save_edited_scheduled_task", save_mock),
    ):
        keep_legacy = test_client.put(
            "/api/schedules/legacy12",
            json={"room_id": "test_room", "cron_expression": "30 10 * * *"},
        )
        keep_local = test_client.put(
            "/api/schedules/local123",
            json={"room_id": "test_room", "cron_expression": "30 10 * * *"},
        )

    assert keep_legacy.status_code == 200
    assert keep_legacy.json()["cron_timezone"] is None
    assert keep_legacy.json()["created_by"] == "@user:localhost"

    assert keep_local.status_code == 200
    assert keep_local.json()["cron_timezone"] == "America/Los_Angeles"
    assert keep_local.json()["cron_description"] == "At 10:30 (America/Los_Angeles)"
    assert keep_local.json()["created_by"] == "@user:localhost"
