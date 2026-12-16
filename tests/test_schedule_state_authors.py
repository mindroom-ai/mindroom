"""Scheduled tasks only run from room state written by MindRoom's own bot accounts."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, patch

import aiohttp
import nio
import pytest
from structlog.testing import capture_logs

from mindroom.config.main import Config
from mindroom.scheduling import tasks as scheduling
from mindroom.scheduling.errors import ScheduledTaskNotFoundError, ScheduledTaskStateReadError
from mindroom.scheduling.executor import ScheduledWorkflowOutcome
from tests.runtime_fixture_helpers import make_conversation_reader_mock, make_matrix_client_mock
from tests.scheduling_helpers import (
    SCHEDULE_WRITER_ID,
    persist_schedule_writer,
    restore_schedules,
    run_once_task,
    runnable_task,
    schedule_runtime_paths,
    scheduled_task_runtime,
    scheduled_task_state_event,
    scheduling_bot,
    serve_task_state_events,
)

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.constants import RuntimePaths

ROOM_ID = "!test:server"
TASK_ID = "s1_authors000000000_authors000000000"
TASK_ADDRESS = ("com.mindroom.scheduled.slot", "v1:authors000000000")
HUMAN_ID = "@mallory:server"
RETIRED_AGENT_ID = "@mindroom_retired:server"
TASK_STATE_PATH = (
    "/_matrix/client/v3/rooms/%21test%3Aserver/state/com.mindroom.scheduled.slot/v1%3Aauthors000000000?format=event"
)
CREATE_STATE_PATH = "/_matrix/client/v3/rooms/%21test%3Aserver/state/m.room.create"


def _workflow(created_by: str | None) -> scheduling.ScheduledWorkflow:
    return scheduling.ScheduledWorkflow(
        schedule_type="once",
        execute_at=datetime.now(UTC) - timedelta(seconds=1),
        message="Send the weekly report",
        description="Weekly report",
        room_id=ROOM_ID,
        created_by=created_by,
    )


def _pending_content(workflow: scheduling.ScheduledWorkflow) -> dict[str, Any]:
    return {
        "task_id": TASK_ID,
        "workflow": workflow.model_dump_json(),
        "status": "pending",
        "created_at": "2026-09-01T00:00:00+00:00",
        "owner": SCHEDULE_WRITER_ID,
        "revision": "r",
    }


def _room_with_task(content: dict[str, Any], *, sender: str) -> AsyncMock:
    """Return a client for a room holding one task state event from ``sender`` where every member is joined."""
    client = make_matrix_client_mock(user_id=SCHEDULE_WRITER_ID)
    client.homeserver = "https://matrix.example"

    async def read_state_event(room_id: str, event_type: str, state_key: str = "") -> nio.RoomGetStateEventResponse:
        if event_type == "m.room.member":
            return nio.RoomGetStateEventResponse({"membership": "join"}, event_type, state_key, room_id)
        assert (room_id, event_type, state_key) == (ROOM_ID, *TASK_ADDRESS)
        return nio.RoomGetStateEventResponse(dict(content), event_type, state_key, room_id)

    client.room_get_state_event.side_effect = read_state_event
    client.room_get_state.return_value = nio.RoomGetStateResponse.from_dict(
        [scheduled_task_state_event(TASK_ID, content, room_id=ROOM_ID, sender=sender)],
        room_id=ROOM_ID,
    )
    client.room_put_state.return_value = nio.RoomPutStateResponse("$written", ROOM_ID)
    serve_task_state_events(client, sender=sender)
    return client


async def _run_once(
    client: AsyncMock,
    workflow: scheduling.ScheduledWorkflow,
    runtime_paths: RuntimePaths,
) -> AsyncMock:
    with patch(
        "mindroom.scheduling.executor.execute_scheduled_workflow",
        new=AsyncMock(return_value=ScheduledWorkflowOutcome(status="delivered")),
    ) as execute:
        await run_once_task(
            client,
            TASK_ID,
            workflow,
            Config(),
            runtime_paths,
            make_conversation_reader_mock(),
        )
    return execute


@pytest.mark.asyncio
async def test_human_written_task_naming_another_requester_never_fires(tmp_path: Path) -> None:
    """A room admin's task state must not run as the creator it names, and must not be rewritten."""
    runtime_paths = schedule_runtime_paths(tmp_path)
    workflow = _workflow(created_by="@victim:server")
    client = _room_with_task(_pending_content(workflow), sender=HUMAN_ID)

    execute = await _run_once(client, workflow, runtime_paths)

    execute.assert_not_awaited()
    client.room_put_state.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("entity_name", "writer_id"),
    [("router", SCHEDULE_WRITER_ID), ("assistant", "@mindroom_assistant:server")],
)
async def test_task_written_by_managed_bot_account_fires(tmp_path: Path, entity_name: str, writer_id: str) -> None:
    """Router- and agent-written task state runs as its recorded creator."""
    runtime_paths = schedule_runtime_paths(tmp_path)
    persist_schedule_writer(runtime_paths, writer_id, entity_name=entity_name)
    workflow = _workflow(created_by="@alice:server")
    client = _room_with_task(_pending_content(workflow), sender=writer_id)

    execute = await _run_once(client, workflow, runtime_paths)

    execute.assert_awaited_once()
    assert execute.await_args.args[1].created_by == "@alice:server"
    assert client.room_put_state.await_args.kwargs["content"]["status"] == "completed"


@pytest.mark.asyncio
async def test_creatorless_task_written_by_human_is_ignored_without_cancellation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Human-written creatorless state is skipped on restore and in a running poll, never canceled."""
    monkeypatch.setattr(scheduling, "_logged_unmanaged_authors", set())
    runtime_paths = schedule_runtime_paths(tmp_path)
    workflow = _workflow(created_by=None)
    client = _room_with_task(_pending_content(workflow), sender=HUMAN_ID)

    second_task_id = "s1_task200000000000_8f0bb9074424c864"
    client.room_get_state.return_value.events.append(
        scheduled_task_state_event(
            second_task_id,
            {**_pending_content(workflow), "task_id": second_task_id},
            room_id=ROOM_ID,
            sender=HUMAN_ID,
        ),
    )
    bot = scheduling_bot(client)
    runtime = scheduled_task_runtime(runtime_paths, bot, config=Config())
    with capture_logs() as logs:
        assert await restore_schedules(runtime, bot, ROOM_ID) == 0
        restored = await restore_schedules(runtime, bot, ROOM_ID)
        execute = await _run_once(client, workflow, runtime_paths)
        assert (
            await scheduling.cancel_all_scheduled_tasks(client, ROOM_ID, runtime_paths)
            == "No scheduled tasks to cancel."
        )

    assert restored == 0
    assert not runtime._runners
    execute.assert_not_awaited()
    client.room_put_state.assert_not_awaited()
    assert [entry for entry in logs if entry["event"] == "scheduled_task_state_ignored_unmanaged_author"] == [
        {
            "event": "scheduled_task_state_ignored_unmanaged_author",
            "log_level": "info",
            "room_id": ROOM_ID,
            "count": 2,
            "sender": HUMAN_ID,
        },
    ]
    rejected = [entry for entry in logs if entry["event"] == "scheduled_task_event_ignored_unmanaged_author"]
    assert [entry["task_id"] for entry in rejected] == [
        TASK_ID,
        second_task_id,
        TASK_ID,
        second_task_id,
        TASK_ID,
        TASK_ID,
        second_task_id,
    ]
    assert all(
        entry["log_level"] == "debug"
        and entry["event_id"] == f"$state_{entry['task_id']}"
        and entry["room_id"] == ROOM_ID
        and entry["sender"] == HUMAN_ID
        for entry in rejected
    )


@pytest.mark.asyncio
async def test_human_written_task_is_hidden_from_list_and_cancel(tmp_path: Path) -> None:
    """MindRoom does not present or rewrite task state that its own accounts did not write."""
    runtime_paths = schedule_runtime_paths(tmp_path)
    client = _room_with_task(_pending_content(_workflow(created_by="@victim:server")), sender=HUMAN_ID)

    listed = await scheduling.list_scheduled_tasks(client, ROOM_ID, runtime_paths, config=Config())
    with pytest.raises(ScheduledTaskNotFoundError) as exc_info:
        await scheduling.cancel_scheduled_task(client, ROOM_ID, TASK_ID, runtime_paths)
    cancelled_all = await scheduling.cancel_all_scheduled_tasks(client, ROOM_ID, runtime_paths)

    assert listed == "No scheduled tasks found."
    assert str(exc_info.value) == f"Task `{TASK_ID}` not found."
    assert cancelled_all == "No scheduled tasks to cancel."
    client.room_put_state.assert_not_awaited()


@pytest.mark.asyncio
async def test_task_written_by_removed_agent_stays_listable_and_cancellable(tmp_path: Path) -> None:
    """An agent removed from the configuration keeps its persisted account, so its tasks stay manageable."""
    runtime_paths = schedule_runtime_paths(tmp_path)
    persist_schedule_writer(runtime_paths, RETIRED_AGENT_ID, entity_name="retired")
    client = _room_with_task(_pending_content(_workflow(created_by="@alice:server")), sender=RETIRED_AGENT_ID)

    listed = await scheduling.list_scheduled_tasks(client, ROOM_ID, runtime_paths, config=Config())
    cancelled = await scheduling.cancel_scheduled_task(client, ROOM_ID, TASK_ID, runtime_paths)

    assert f"`{TASK_ID}`" in listed
    assert cancelled == f"✅ Cancelled task `{TASK_ID}`"
    client.room_put_state.assert_awaited_once()
    assert client.room_put_state.await_args.kwargs["content"]["status"] == "cancelled"


@pytest.mark.asyncio
async def test_task_polls_read_one_state_event_and_never_full_room_state(tmp_path: Path) -> None:
    """Each poll reads one task state event and checks the homeserver on the create event.

    No poll fetches the task event again by its ID or reads full room state.
    """
    runtime_paths = schedule_runtime_paths(tmp_path)
    client = _room_with_task(_pending_content(_workflow(created_by="@alice:server")), sender=SCHEDULE_WRITER_ID)

    # A failed read retries forever, so make it fail fast instead of hanging until the timeout.
    with patch(
        "mindroom.scheduling.tasks.asyncio.sleep",
        new=AsyncMock(side_effect=AssertionError("task read failed")),
    ):
        for _ in range(3):
            task = await runnable_task(
                client,
                ROOM_ID,
                TASK_ID,
                config=Config(),
                runtime_paths=runtime_paths,
            )
            assert task is not None

    client.room_get_state.assert_not_awaited()
    assert [call.args[2] for call in client._send.await_args_list] == [
        TASK_STATE_PATH,
        f"{CREATE_STATE_PATH}?format=event",
        CREATE_STATE_PATH,
    ] * 3
    client.room_get_event.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("response", "expected"),
    [
        (
            nio.RoomGetStateEventResponse(
                _pending_content(_workflow(created_by="@alice:server")),
                *TASK_ADDRESS,
                ROOM_ID,
            ),
            "was not returned as a full state event",
        ),
        (
            nio.RoomGetStateEventError("You are not in this room", "M_FORBIDDEN", room_id=ROOM_ID, http_status=403),
            "M_FORBIDDEN",
        ),
        (
            nio.RoomGetStateEventError("Service unavailable", "M_NOT_FOUND", room_id=ROOM_ID, http_status=503),
            "Service unavailable",
        ),
    ],
)
async def test_non_event_task_state_response_is_a_read_error(
    tmp_path: Path,
    response: nio.Response,
    expected: str,
) -> None:
    """Plain content from a server ignoring format=event, or any non-404 error, is a read error."""
    runtime_paths = schedule_runtime_paths(tmp_path)
    client = make_matrix_client_mock(user_id=SCHEDULE_WRITER_ID)
    client._send.return_value = response

    with pytest.raises(ScheduledTaskStateReadError, match=expected):
        await scheduling.get_scheduled_task(client, ROOM_ID, TASK_ID, runtime_paths)


@pytest.mark.asyncio
async def test_task_read_whose_create_event_check_raises_names_the_error(tmp_path: Path) -> None:
    """A task read whose homeserver check on the room's create event raises reports the error's type and text."""
    client = _room_with_task(_pending_content(_workflow(created_by="@alice:server")), sender=SCHEDULE_WRITER_ID)
    serve_task = client._send.side_effect
    broken_response = aiohttp.ClientPayloadError("Response payload is not completed")

    async def create_read_breaks(response_class: type, method: str, path: str, **kwargs: object) -> object:
        if path.startswith(CREATE_STATE_PATH):
            raise broken_response
        return await serve_task(response_class, method, path, **kwargs)

    client._send.side_effect = create_read_breaks

    with pytest.raises(ScheduledTaskStateReadError) as exc_info:
        await scheduling.get_scheduled_task(client, ROOM_ID, TASK_ID, schedule_runtime_paths(tmp_path))

    assert str(exc_info.value) == (
        f"Failed to read the create event of room `{ROOM_ID}`: ClientPayloadError: Response payload is not completed"
    )


@pytest.mark.asyncio
async def test_superseded_bot_task_named_by_state_content_never_fires(tmp_path: Path) -> None:
    """On a homeserver that ignores format=event, state content naming an older bot-written version is refused.

    The writer copies a superseded, genuinely bot-authored version's sender, event ID, and content into current state.
    """
    runtime_paths = schedule_runtime_paths(tmp_path)
    workflow = _workflow(created_by="@victim:server")
    superseded = scheduled_task_state_event(TASK_ID, _pending_content(workflow), room_id=ROOM_ID)
    superseded["event_id"] = "$superseded"
    current_content = {"sender": superseded["sender"], "event_id": "$superseded", "content": superseded["content"]}
    create_content = {"room_version": "11"}
    client = make_matrix_client_mock(user_id=SCHEDULE_WRITER_ID)
    client.homeserver = "https://matrix.example"

    async def ignore_format_event(_response_class: type, _method: str, path: str, **_kwargs: object) -> object:
        if path.startswith(CREATE_STATE_PATH):
            return nio.RoomGetStateEventResponse(dict(create_content), "m.room.create", "", ROOM_ID)
        return nio.RoomGetStateEventResponse(dict(current_content), *TASK_ADDRESS, ROOM_ID)

    client._send.side_effect = ignore_format_event
    client.room_get_state_event.side_effect = None
    client.room_get_state_event.return_value = nio.RoomGetStateEventResponse(
        {"membership": "join"},
        "m.room.member",
        "@victim:server",
        ROOM_ID,
    )

    with pytest.raises(ScheduledTaskStateReadError, match="ignores format=event"):
        await scheduling.get_scheduled_task(client, ROOM_ID, TASK_ID, runtime_paths)
    # The runner keeps retrying the refused read; stop it at its first retry wait.
    with (
        patch(
            "mindroom.scheduling.executor.execute_scheduled_workflow",
            new=AsyncMock(return_value=ScheduledWorkflowOutcome(status="delivered")),
        ) as execute,
        patch("mindroom.scheduling.tasks.asyncio.sleep", new=AsyncMock(side_effect=asyncio.CancelledError)),
        pytest.raises(asyncio.CancelledError),
    ):
        await run_once_task(
            client,
            TASK_ID,
            workflow,
            Config(),
            runtime_paths,
            make_conversation_reader_mock(),
        )

    execute.assert_not_awaited()
    client.room_put_state.assert_not_awaited()
