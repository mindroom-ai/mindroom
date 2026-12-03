"""Tests for Matrix thread tag state helpers."""

from __future__ import annotations

import asyncio
import json
import math
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock, patch
from urllib.parse import parse_qs, urlparse

import nio
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from structlog.testing import capture_logs

from mindroom.constants import ROOM_THREAD_MODE_EVENT_TYPE, TURN_RESTRICTIONS_KEY
from mindroom.matrix.client_session import MindRoomAsyncClient
from mindroom.matrix.room_history_reads import (
    RoomThreadsPageError,
    enumerate_room_thread_root_ids,
    get_room_threads_page,
)
from mindroom.matrix.room_thread_reads import _MAX_THREAD_ENUMERATION_PAGES
from mindroom.thread_tags import (
    COERCED_TAG_MAX_LENGTH,
    THREAD_TAGS_EVENT_TYPE,
    SetThreadTagsIfEmptyResult,
    TagRemovalTracker,
    ThreadTagRecord,
    ThreadTagsError,
    ThreadTagsListing,
    ThreadTagsPermissionError,
    ThreadTagsState,
    coerce_tag_name,
    get_thread_tag_content,
    get_thread_tags,
    list_tagged_threads,
    remove_thread_tag,
    reopen_thread_if_resolved,
    set_thread_tag,
    set_thread_tags_if_empty,
    snooze_until,
)
from mindroom.turn_restrictions import AUTOMATION_WRITE_CAPABILITY, GitHubPRScope, TurnRestrictions

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable

    from mindroom.thread_tags import TagRemovalCallback


_ROOT_IDS_PAGE = "mindroom.matrix.room_thread_reads.thread_root_ids_page"


def _tag_record_content(
    *,
    set_by: str = "@user:localhost",
    set_at: str = "2026-03-21T19:02:03+00:00",
    note: str | None = None,
    data: dict[str, object] | None = None,
) -> dict[str, object]:
    content: dict[str, object] = {
        "set_by": set_by,
        "set_at": set_at,
        "data": data or {},
    }
    if note is not None:
        content["note"] = note
    return content


def _thread_tag_state_key(thread_root_id: str, tag: str) -> str:
    return json.dumps([thread_root_id, tag], separators=(",", ":"))


def _thread_tag_state_event(
    thread_root_id: str,
    tag: str,
    *,
    content: dict[str, object] | None = None,
) -> dict[str, object]:
    return {
        "type": THREAD_TAGS_EVENT_TYPE,
        "state_key": _thread_tag_state_key(thread_root_id, tag),
        "content": content if content is not None else _tag_record_content(),
    }


def _old_thread_tags_event(
    thread_root_id: str,
    *,
    content: dict[str, object] | None = None,
) -> dict[str, object]:
    return {
        "type": THREAD_TAGS_EVENT_TYPE,
        "state_key": thread_root_id,
        "content": content if content is not None else {"tags": {"resolved": _tag_record_content()}},
    }


def _thread_tags_room_state_response(*events: dict[str, object]) -> nio.RoomGetStateResponse:
    return nio.RoomGetStateResponse(
        events=list(events),
        room_id="!room:localhost",
    )


def _thread_tags_room_state_from_current(
    current_events: dict[str, dict[str, object]],
) -> nio.RoomGetStateResponse:
    return _thread_tags_room_state_response(
        *[
            {
                "type": THREAD_TAGS_EVENT_TYPE,
                "state_key": state_key,
                "content": content,
            }
            for state_key, content in current_events.items()
        ],
    )


def _power_levels_response(
    *,
    users: dict[str, int],
    state_default: int = 50,
    users_default: int | None = None,
    events: dict[str, int] | None = None,
) -> nio.RoomGetStateEventResponse:
    content: dict[str, object] = {
        "users": users,
        "state_default": state_default,
    }
    if users_default is not None:
        content["users_default"] = users_default
    if events is not None:
        content["events"] = events
    return nio.RoomGetStateEventResponse(
        content=content,
        event_type="m.room.power_levels",
        state_key="",
        room_id="!room:localhost",
    )


def _thread_tags_state_error(
    *,
    message: str,
    status_code: str,
) -> nio.RoomGetStateEventError:
    return nio.RoomGetStateEventError(
        message,
        status_code=status_code,
        room_id="!room:localhost",
    )


def _joined_members_response(*user_ids: str) -> nio.JoinedMembersResponse:
    return nio.JoinedMembersResponse.from_dict(
        {
            "joined": {
                user_id: {"display_name": user_id.removeprefix("@").split(":", 1)[0].title()} for user_id in user_ids
            },
        },
        room_id="!room:localhost",
    )


def _tag_writer_client(
    user_id: str,
    current_events: dict[str, dict[str, object]],
) -> AsyncMock:
    """Build one writable Matrix client backed by shared in-memory tag state."""
    client = AsyncMock()
    client.user_id = user_id
    client.room_get_state_event.return_value = _power_levels_response(users={user_id: 50})

    async def room_get_state(room_id: str) -> object:
        assert room_id == "!room:localhost"
        return _thread_tags_room_state_from_current(current_events)

    async def room_put_state(**kwargs: object) -> object:
        current_events[kwargs["state_key"]] = kwargs["content"]
        return nio.RoomPutStateResponse.from_dict(
            {"event_id": "$state"},
            room_id="!room:localhost",
        )

    client.room_get_state.side_effect = room_get_state
    client.room_put_state.side_effect = room_put_state
    return client


def _write_operation(
    client: AsyncMock,
    action: str,
) -> Awaitable[object]:
    if action == "set":
        return set_thread_tag(
            client,
            "!room:localhost",
            "$thread-root:localhost",
            "resolved",
            set_by="@alice:localhost",
        )
    return remove_thread_tag(
        client,
        "!room:localhost",
        "$thread-root:localhost",
        "resolved",
        requester_user_id="@alice:localhost",
    )


@pytest.mark.asyncio
async def test_set_thread_tag_fetches_fresh_membership_and_power_levels_even_with_synced_cache() -> None:
    """Thread-tag writes should re-check current membership and power levels from Matrix."""
    client = AsyncMock()
    client.user_id = "@mindroom_general:localhost"
    room = nio.MatrixRoom("!room:localhost", "@mindroom_general:localhost")
    room.members_synced = True
    room.users = {
        "@mindroom_general:localhost": object(),
        "@alice:localhost": object(),
    }
    room.power_levels.defaults.state_default = 50
    room.power_levels.users["@mindroom_general:localhost"] = 50
    room.power_levels.users["@alice:localhost"] = 50
    client.rooms = {"!room:localhost": room}
    client.joined_members.return_value = _joined_members_response(
        "@mindroom_general:localhost",
        "@alice:localhost",
    )
    client.room_get_state_event.return_value = _power_levels_response(
        users={
            "@mindroom_general:localhost": 50,
            "@alice:localhost": 50,
        },
    )

    current_events: dict[str, dict[str, object]] = {}

    async def room_get_state(room_id: str) -> object:
        assert room_id == "!room:localhost"
        return _thread_tags_room_state_from_current(current_events)

    async def room_put_state(**kwargs: object) -> object:
        current_events[kwargs["state_key"]] = kwargs["content"]
        return nio.RoomPutStateResponse.from_dict(
            {"event_id": "$state"},
            room_id="!room:localhost",
        )

    client.room_get_state.side_effect = room_get_state
    client.room_put_state.side_effect = room_put_state

    state = await set_thread_tag(
        client,
        "!room:localhost",
        "$thread-root:localhost",
        "resolved",
        set_by="@alice:localhost",
    )

    assert state.tags["resolved"].set_by == "@alice:localhost"
    client.joined_members.assert_awaited_once_with("!room:localhost")
    client.room_get_state_event.assert_awaited_once_with(
        room_id="!room:localhost",
        event_type="m.room.power_levels",
    )


@pytest.mark.asyncio
async def test_set_thread_tag_writes_state_and_returns_state() -> None:
    """Thread tags should be written to the expected room state key."""
    client = AsyncMock()
    client.user_id = "@mindroom_general:localhost"
    client.joined_members.return_value = _joined_members_response(
        "@mindroom_general:localhost",
        "@alice:localhost",
    )

    current_events: dict[str, dict[str, object]] = {}
    tracking = False

    async def room_get_state_event(**kwargs: object) -> object:
        assert not tracking
        assert kwargs["event_type"] == "m.room.power_levels"
        return _power_levels_response(
            users={
                "@mindroom_general:localhost": 50,
                "@alice:localhost": 50,
            },
        )

    async def room_get_state(room_id: str) -> object:
        assert not tracking
        assert room_id == "!room:localhost"
        return _thread_tags_room_state_from_current(current_events)

    async def room_put_state(**kwargs: object) -> object:
        assert tracking == (kwargs["content"] == {})
        current_events[kwargs["state_key"]] = kwargs["content"]
        return nio.RoomPutStateResponse.from_dict(
            {"event_id": "$state"},
            room_id="!room:localhost",
        )

    client.room_get_state_event.side_effect = room_get_state_event
    client.room_get_state.side_effect = room_get_state
    client.room_put_state.side_effect = room_put_state

    state = await set_thread_tag(
        client,
        "!room:localhost",
        "$thread-root:localhost",
        "resolved",
        set_by="@alice:localhost",
        note="Fixed in abc123",
        turn_restrictions=TurnRestrictions(
            frozenset({AUTOMATION_WRITE_CAPABILITY}),
            GitHubPRScope(
                "source",
                "@alice:localhost",
                "general",
                "!room:localhost",
                "$thread-root:localhost",
                "0" * 64,
            ),
        ),
    )

    client.room_put_state.assert_awaited_once()
    _, kwargs = client.room_put_state.await_args
    assert kwargs["room_id"] == "!room:localhost"
    assert kwargs["event_type"] == THREAD_TAGS_EVENT_TYPE
    assert kwargs["state_key"] == _thread_tag_state_key("$thread-root:localhost", "resolved")
    assert kwargs["content"]["set_by"] == "@alice:localhost"
    assert kwargs["content"]["data"] == {}
    assert kwargs["content"][TURN_RESTRICTIONS_KEY] == {"denied": [AUTOMATION_WRITE_CAPABILITY]}
    assert list(state.tags) == ["resolved"]
    assert state.tags["resolved"].set_by == "@alice:localhost"
    assert state.tags["resolved"].note == "Fixed in abc123"
    assert TURN_RESTRICTIONS_KEY not in state.tags["resolved"].model_dump()

    receipts: list[tuple[str, str, str]] = []

    async def receipt(event_id: str, thread_root_id: str, tag: str) -> None:
        assert tracking
        receipts.append((event_id, thread_root_id, tag))

    @asynccontextmanager
    async def track(room_id: str, restrictions: TurnRestrictions) -> AsyncIterator[TagRemovalCallback]:
        nonlocal tracking
        assert room_id == state.room_id
        assert restrictions == TurnRestrictions(frozenset({AUTOMATION_WRITE_CAPABILITY}))
        tracking = True
        try:
            yield receipt
        finally:
            tracking = False

    tracker = Mock(spec=TagRemovalTracker)
    tracker.track_tag_removal.side_effect = track
    await remove_thread_tag(
        client,
        state.room_id,
        state.thread_root_id,
        "Resolved",
        tag_removal_tracker=tracker,
        turn_restrictions=TurnRestrictions(frozenset({AUTOMATION_WRITE_CAPABILITY})),
    )
    assert client.room_put_state.await_args.kwargs["content"] == {}
    assert receipts == [("$state", state.thread_root_id, "resolved")]


@pytest.mark.asyncio
async def test_cancelled_tag_removal_persists_receipt_before_unlocking_observation() -> None:
    """A Matrix-accepted tombstone cannot be observed before its receipt, even on cancellation."""
    room_id, thread_id, tag = "!room:localhost", "$thread-root:localhost", "resolved"
    state_key = _thread_tag_state_key(thread_id, tag)
    current_events = {state_key: _tag_record_content()}
    client = _tag_writer_client("@alice:localhost", current_events)
    observation_lock = asyncio.Lock()
    receipt_started = asyncio.Event()
    finish_receipt = asyncio.Event()
    receipts: list[tuple[str, str, str]] = []

    async def persist(event_id: str, thread_root_id: str, removed_tag: str) -> None:
        receipt_started.set()
        await finish_receipt.wait()
        assert observation_lock.locked()
        receipts.append((event_id, thread_root_id, removed_tag))

    @asynccontextmanager
    async def track(_room_id: str, _restrictions: TurnRestrictions) -> AsyncIterator[TagRemovalCallback]:
        async with observation_lock:
            yield persist

    tracker = Mock(spec=TagRemovalTracker)
    tracker.track_tag_removal.side_effect = track
    task = asyncio.create_task(remove_thread_tag(client, room_id, thread_id, tag, tag_removal_tracker=tracker))
    try:
        await asyncio.wait_for(receipt_started.wait(), 1)
        assert current_events[state_key] == {}
    finally:
        task.cancel()
        finish_receipt.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    assert receipts == [("$state", thread_id, tag)]
    assert not observation_lock.locked()


@pytest.mark.asyncio
async def test_manual_tag_started_first_prevents_automatic_tag_batch() -> None:
    """A manual write holding the shared lock should win before the automatic empty check."""
    current_events: dict[str, dict[str, object]] = {}
    manual_client = _tag_writer_client("@manual:localhost", current_events)
    automatic_client = _tag_writer_client("@automatic:localhost", current_events)
    manual_put_entered = asyncio.Event()
    release_manual_put = asyncio.Event()
    automatic_started = asyncio.Event()
    manual_task: asyncio.Task[ThreadTagsState] | None = None
    automatic_task: asyncio.Task[SetThreadTagsIfEmptyResult] | None = None

    async def blocked_manual_put(**kwargs: object) -> object:
        manual_put_entered.set()
        await release_manual_put.wait()
        current_events[kwargs["state_key"]] = kwargs["content"]
        return nio.RoomPutStateResponse.from_dict(
            {"event_id": "$manual"},
            room_id="!room:localhost",
        )

    async def run_automatic_batch() -> SetThreadTagsIfEmptyResult:
        automatic_started.set()
        return await set_thread_tags_if_empty(
            automatic_client,
            "!room:localhost",
            "$manual-first-root:localhost",
            ["auto-one", "auto-two"],
            set_by="@automatic:localhost",
        )

    manual_client.room_put_state.side_effect = blocked_manual_put
    try:
        manual_task = asyncio.create_task(
            set_thread_tag(
                manual_client,
                "!room:localhost",
                "$manual-first-root:localhost",
                "manual",
                set_by="@manual:localhost",
            ),
        )
        await asyncio.wait_for(manual_put_entered.wait(), timeout=1)

        automatic_task = asyncio.create_task(run_automatic_batch())
        await asyncio.wait_for(automatic_started.wait(), timeout=1)
        automatic_client.room_get_state.assert_not_awaited()
        automatic_client.room_put_state.assert_not_awaited()

        release_manual_put.set()
        await asyncio.gather(manual_task, automatic_task)
    finally:
        release_manual_put.set()
        pending_tasks = [task for task in (manual_task, automatic_task) if task is not None]
        if pending_tasks:
            await asyncio.gather(*pending_tasks, return_exceptions=True)

    result = automatic_task.result()
    assert result == SetThreadTagsIfEmptyResult(
        had_existing_tags=True,
        applied_tags=(),
    )
    assert set(current_events) == {_thread_tag_state_key("$manual-first-root:localhost", "manual")}


@pytest.mark.asyncio
async def test_manual_remove_started_first_prevents_automatic_tag_batch() -> None:
    """A completed concurrent removal should preserve the manual choice to leave a thread untagged."""
    thread_root_id = "$manual-remove-first-root:localhost"
    manual_state_key = _thread_tag_state_key(thread_root_id, "manual")
    current_events = {
        manual_state_key: _tag_record_content(set_by="@manual:localhost"),
    }
    manual_client = _tag_writer_client("@manual:localhost", current_events)
    automatic_client = _tag_writer_client("@automatic:localhost", current_events)
    manual_remove_entered = asyncio.Event()
    release_manual_remove = asyncio.Event()
    automatic_started = asyncio.Event()
    manual_task: asyncio.Task[ThreadTagsState] | None = None
    automatic_task: asyncio.Task[SetThreadTagsIfEmptyResult] | None = None

    async def blocked_manual_remove(**kwargs: object) -> object:
        manual_remove_entered.set()
        await release_manual_remove.wait()
        current_events[kwargs["state_key"]] = kwargs["content"]
        return nio.RoomPutStateResponse.from_dict(
            {"event_id": "$manual-remove"},
            room_id="!room:localhost",
        )

    async def run_automatic_batch() -> SetThreadTagsIfEmptyResult:
        automatic_started.set()
        return await set_thread_tags_if_empty(
            automatic_client,
            "!room:localhost",
            thread_root_id,
            ["auto"],
            set_by="@automatic:localhost",
        )

    manual_client.room_put_state.side_effect = blocked_manual_remove
    try:
        manual_task = asyncio.create_task(
            remove_thread_tag(
                manual_client,
                "!room:localhost",
                thread_root_id,
                "manual",
                requester_user_id="@manual:localhost",
            ),
        )
        await asyncio.wait_for(manual_remove_entered.wait(), timeout=1)

        automatic_task = asyncio.create_task(run_automatic_batch())
        await asyncio.wait_for(automatic_started.wait(), timeout=1)
        automatic_client.room_get_state.assert_not_awaited()
        automatic_client.room_put_state.assert_not_awaited()

        release_manual_remove.set()
        await asyncio.gather(manual_task, automatic_task)
    finally:
        release_manual_remove.set()
        pending_tasks = [task for task in (manual_task, automatic_task) if task is not None]
        if pending_tasks:
            await asyncio.gather(*pending_tasks, return_exceptions=True)

    assert manual_task.result().tags == {}
    assert automatic_task.result() == SetThreadTagsIfEmptyResult(
        had_existing_tags=False,
        applied_tags=(),
        skipped_due_to_prior_mutation=True,
    )
    automatic_client.room_get_state.assert_awaited_once_with("!room:localhost")
    automatic_client.room_put_state.assert_not_awaited()
    assert current_events == {manual_state_key: {}}


@pytest.mark.asyncio
async def test_completed_manual_removal_survives_the_model_inference_gap() -> None:
    """A durable tombstone should prevent auto tags even when no mutation call remains active."""
    thread_root_id = "$removed-during-inference-root:localhost"
    manual_state_key = _thread_tag_state_key(thread_root_id, "manual")
    current_events = {
        manual_state_key: _tag_record_content(set_by="@manual:localhost"),
    }
    manual_client = _tag_writer_client("@manual:localhost", current_events)
    automatic_client = _tag_writer_client("@automatic:localhost", current_events)

    removed_state = await remove_thread_tag(
        manual_client,
        "!room:localhost",
        thread_root_id,
        "manual",
        requester_user_id="@manual:localhost",
    )
    result = await set_thread_tags_if_empty(
        automatic_client,
        "!room:localhost",
        thread_root_id,
        ["auto"],
        set_by="@automatic:localhost",
    )

    assert removed_state.tags == {}
    assert result == SetThreadTagsIfEmptyResult(
        had_existing_tags=False,
        applied_tags=(),
        skipped_due_to_prior_mutation=True,
    )
    automatic_client.room_put_state.assert_not_awaited()
    assert current_events == {manual_state_key: {}}


@pytest.mark.asyncio
async def test_automatic_batch_serializes_manual_write_until_all_tags_finish() -> None:
    """A manual write must not interleave with an automatic read-and-batch transaction."""
    current_events: dict[str, dict[str, object]] = {}
    automatic_client = _tag_writer_client("@automatic:localhost", current_events)
    manual_client = _tag_writer_client("@manual:localhost", current_events)
    automatic_put_entered = asyncio.Event()
    release_automatic_put = asyncio.Event()
    manual_started = asyncio.Event()
    write_order: list[str] = []
    automatic_task: asyncio.Task[SetThreadTagsIfEmptyResult] | None = None
    manual_task: asyncio.Task[ThreadTagsState] | None = None

    async def automatic_put(**kwargs: object) -> object:
        state_key = kwargs["state_key"]
        assert isinstance(state_key, str)
        tag = json.loads(state_key)[1]
        if tag == "auto-one":
            automatic_put_entered.set()
            await release_automatic_put.wait()
        write_order.append(tag)
        current_events[state_key] = kwargs["content"]
        return nio.RoomPutStateResponse.from_dict(
            {"event_id": f"${tag}"},
            room_id="!room:localhost",
        )

    async def manual_put(**kwargs: object) -> object:
        state_key = kwargs["state_key"]
        assert isinstance(state_key, str)
        tag = json.loads(state_key)[1]
        write_order.append(tag)
        current_events[state_key] = kwargs["content"]
        return nio.RoomPutStateResponse.from_dict(
            {"event_id": f"${tag}"},
            room_id="!room:localhost",
        )

    async def run_manual_write() -> ThreadTagsState:
        manual_started.set()
        return await set_thread_tag(
            manual_client,
            "!room:localhost",
            "$automatic-first-root:localhost",
            "manual",
            set_by="@manual:localhost",
        )

    automatic_client.room_put_state.side_effect = automatic_put
    manual_client.room_put_state.side_effect = manual_put
    try:
        automatic_task = asyncio.create_task(
            set_thread_tags_if_empty(
                automatic_client,
                "!room:localhost",
                "$automatic-first-root:localhost",
                ["auto-one", "auto-two"],
                set_by="@automatic:localhost",
            ),
        )
        await asyncio.wait_for(automatic_put_entered.wait(), timeout=1)

        manual_task = asyncio.create_task(run_manual_write())
        await asyncio.wait_for(manual_started.wait(), timeout=1)
        manual_client.room_get_state_event.assert_not_awaited()
        manual_client.room_put_state.assert_not_awaited()

        release_automatic_put.set()
        await asyncio.gather(automatic_task, manual_task)
    finally:
        release_automatic_put.set()
        pending_tasks = [task for task in (automatic_task, manual_task) if task is not None]
        if pending_tasks:
            await asyncio.gather(*pending_tasks, return_exceptions=True)

    result = automatic_task.result()
    assert result == SetThreadTagsIfEmptyResult(
        had_existing_tags=False,
        applied_tags=("auto-one", "auto-two"),
    )
    assert write_order == ["auto-one", "auto-two", "manual"]


@pytest.mark.asyncio
async def test_cancelled_automatic_batch_releases_thread_tag_mutation_lock() -> None:
    """Cancellation during the empty-state read must not strand later manual writers."""
    current_events: dict[str, dict[str, object]] = {}
    automatic_client = _tag_writer_client("@automatic:localhost", current_events)
    manual_client = _tag_writer_client("@manual:localhost", current_events)
    automatic_read_entered = asyncio.Event()
    hold_automatic_read = asyncio.Event()

    async def blocked_automatic_read(_room_id: str) -> object:
        automatic_read_entered.set()
        await hold_automatic_read.wait()
        return _thread_tags_room_state_from_current(current_events)

    automatic_client.room_get_state.side_effect = blocked_automatic_read
    automatic_task = asyncio.create_task(
        set_thread_tags_if_empty(
            automatic_client,
            "!room:localhost",
            "$cancelled-auto-root:localhost",
            ["auto"],
            set_by="@automatic:localhost",
        ),
    )
    try:
        await asyncio.wait_for(automatic_read_entered.wait(), timeout=1)
        automatic_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await automatic_task

        state = await asyncio.wait_for(
            set_thread_tag(
                manual_client,
                "!room:localhost",
                "$cancelled-auto-root:localhost",
                "manual",
                set_by="@manual:localhost",
            ),
            timeout=1,
        )
    finally:
        hold_automatic_read.set()
        if not automatic_task.done():
            automatic_task.cancel()
        await asyncio.gather(automatic_task, return_exceptions=True)

    assert set(state.tags) == {"manual"}


@pytest.mark.asyncio
async def test_automatic_batch_does_not_block_mutations_for_another_thread() -> None:
    """The mutation lock should serialize one thread without blocking unrelated threads."""
    current_events: dict[str, dict[str, object]] = {}
    automatic_client = _tag_writer_client("@automatic:localhost", current_events)
    manual_client = _tag_writer_client("@manual:localhost", current_events)
    automatic_put_entered = asyncio.Event()
    release_automatic_put = asyncio.Event()

    async def blocked_automatic_put(**kwargs: object) -> object:
        automatic_put_entered.set()
        await release_automatic_put.wait()
        current_events[kwargs["state_key"]] = kwargs["content"]
        return nio.RoomPutStateResponse.from_dict(
            {"event_id": "$automatic"},
            room_id="!room:localhost",
        )

    automatic_client.room_put_state.side_effect = blocked_automatic_put
    automatic_task = asyncio.create_task(
        set_thread_tags_if_empty(
            automatic_client,
            "!room:localhost",
            "$blocked-root:localhost",
            ["auto"],
            set_by="@automatic:localhost",
        ),
    )
    try:
        await asyncio.wait_for(automatic_put_entered.wait(), timeout=1)
        manual_state = await asyncio.wait_for(
            set_thread_tag(
                manual_client,
                "!room:localhost",
                "$unrelated-root:localhost",
                "manual",
                set_by="@manual:localhost",
            ),
            timeout=1,
        )
        assert set(manual_state.tags) == {"manual"}
        assert not automatic_task.done()
    finally:
        release_automatic_put.set()
        await asyncio.gather(automatic_task, return_exceptions=True)


@pytest.mark.asyncio
async def test_automatic_batch_continues_after_one_tag_write_fails() -> None:
    """A failed automatic tag does not prevent later tags from being attempted, and the batch logs one error."""
    client = AsyncMock()
    client.room_get_state.return_value = _thread_tags_room_state_response()
    write_tag = AsyncMock(side_effect=[TimeoutError("timed out"), None, TimeoutError("timed out")])

    with (
        patch("mindroom.thread_tags._set_thread_tag_under_lock", new=write_tag),
        capture_logs() as logs,
    ):
        result = await set_thread_tags_if_empty(
            client,
            "!room:localhost",
            "$partial-auto-root:localhost",
            ["first", "second", "third"],
            set_by="@automatic:localhost",
        )

    assert [call.args[3] for call in write_tag.await_args_list] == ["first", "second", "third"]
    errors = [log for log in logs if log["log_level"] == "error"]
    assert [(log["event"], log["thread_root_id"], log["tags"]) for log in errors] == [
        ("Failed to write automatic thread tags", "$partial-auto-root:localhost", ["first", "third"]),
    ]
    assert result == SetThreadTagsIfEmptyResult(
        had_existing_tags=False,
        applied_tags=("second",),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("earlier", ["written", "failed"])
async def test_automatic_batch_hands_a_power_level_refusal_to_its_caller(earlier: str) -> None:
    """Power levels that refuse a tag, also partway through the batch, stop it without an error of their own.

    A different failure of an earlier tag is still logged once.
    """
    client = AsyncMock()
    client.room_get_state.return_value = _thread_tags_room_state_response()
    first = None if earlier == "written" else TimeoutError("timed out")
    write_tag = AsyncMock(side_effect=[first, ThreadTagsPermissionError("refused"), None])

    with (
        patch("mindroom.thread_tags._set_thread_tag_under_lock", new=write_tag),
        capture_logs() as logs,
        pytest.raises(ThreadTagsPermissionError),
    ):
        await set_thread_tags_if_empty(
            client,
            "!room:localhost",
            "$refused-root:localhost",
            ["first", "second", "third"],
            set_by="@automatic:localhost",
        )

    assert [call.args[3] for call in write_tag.await_args_list] == ["first", "second"]
    errors = [(log["event"], log["tags"]) for log in logs if log["log_level"] == "error"]
    assert errors == ([] if earlier == "written" else [("Failed to write automatic thread tags", ["first"])])


@pytest.mark.asyncio
async def test_set_thread_tag_merges_existing_valid_tags_and_drops_malformed_siblings() -> None:
    """Read-merge-write should preserve valid tags and drop malformed siblings."""
    client = AsyncMock()
    client.user_id = "@mindroom_general:localhost"
    client.joined_members.return_value = _joined_members_response(
        "@mindroom_general:localhost",
        "@alice:localhost",
    )

    current_events: dict[str, dict[str, object]] = {
        _thread_tag_state_key("$thread-root:localhost", "blocked"): _tag_record_content(
            data={"blocked_by": ["  $other:localhost  "]},
        ),
        _thread_tag_state_key("$thread-root:localhost", "waiting"): _tag_record_content(data={"waiting_on": 42}),
        _thread_tag_state_key("$thread-root:localhost", "review"): {
            "set_by": "@user:localhost",
            "set_at": "2026-03-21T19:02:03+00:00",
            "note": 42,
            "data": {},
        },
        _thread_tag_state_key("$thread-root:localhost", "custom"): {
            "set_by": "@user:localhost",
            "set_at": "2026-03-21T19:02:03+00:00",
            "data": [],
        },
    }

    async def room_get_state_event(**kwargs: object) -> object:
        assert kwargs["event_type"] == "m.room.power_levels"
        return _power_levels_response(
            users={
                "@mindroom_general:localhost": 50,
                "@alice:localhost": 50,
            },
        )

    async def room_get_state(room_id: str) -> object:
        assert room_id == "!room:localhost"
        return _thread_tags_room_state_from_current(current_events)

    async def room_put_state(**kwargs: object) -> object:
        current_events[kwargs["state_key"]] = kwargs["content"]
        return nio.RoomPutStateResponse.from_dict(
            {"event_id": "$state"},
            room_id="!room:localhost",
        )

    client.room_get_state_event.side_effect = room_get_state_event
    client.room_get_state.side_effect = room_get_state
    client.room_put_state.side_effect = room_put_state

    state = await set_thread_tag(
        client,
        "!room:localhost",
        "$thread-root:localhost",
        "priority",
        set_by="@alice:localhost",
        data={"level": "HIGH"},
    )

    assert set(state.tags) == {"blocked", "priority"}
    assert state.tags["blocked"].data == {"blocked_by": ["$other:localhost"]}
    assert state.tags["priority"].data == {"level": "high"}
    _, kwargs = client.room_put_state.await_args
    assert kwargs["state_key"] == _thread_tag_state_key("$thread-root:localhost", "priority")
    assert kwargs["content"]["data"] == {"level": "high"}


@pytest.mark.asyncio
async def test_set_thread_tag_raises_on_write_error() -> None:
    """Write failures should surface as explicit helper errors."""
    client = AsyncMock()
    client.user_id = "@mindroom_general:localhost"
    client.room_get_state_event.side_effect = [
        _power_levels_response(
            users={
                "@mindroom_general:localhost": 50,
                "@alice:localhost": 50,
            },
        ),
        _thread_tags_state_error(message="missing", status_code="M_NOT_FOUND"),
    ]
    client.room_put_state.return_value = object()
    client.joined_members.return_value = _joined_members_response(
        "@mindroom_general:localhost",
        "@alice:localhost",
    )

    with pytest.raises(ThreadTagsError, match="Failed to write thread tags state"):
        await set_thread_tag(
            client,
            "!room:localhost",
            "$thread-root:localhost",
            "resolved",
            set_by="@alice:localhost",
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("replacement", [None, {"denied": ["other:write"]}], ids=["missing", "different"])
async def test_set_thread_tag_rejects_a_write_whose_restriction_stamp_was_replaced(replacement: object) -> None:
    """A concurrent writer cannot satisfy verification by copying just the public tag fields."""
    client = AsyncMock()
    client.user_id = "@mindroom_general:localhost"
    requester = "@alice:localhost"
    client.joined_members.return_value = _joined_members_response(client.user_id, requester)
    client.room_get_state_event.return_value = _power_levels_response(users={client.user_id: 50, requester: 50})
    client.room_put_state.return_value = nio.RoomPutStateResponse("$accepted", "!room:localhost")
    restrictions = TurnRestrictions(frozenset({AUTOMATION_WRITE_CAPABILITY}))

    async def readback(_room_id: str) -> nio.RoomGetStateResponse:
        written = client.room_put_state.await_args.kwargs
        content = dict(written["content"])
        assert content.pop(TURN_RESTRICTIONS_KEY) == restrictions.to_dict()
        if replacement is not None:
            content[TURN_RESTRICTIONS_KEY] = replacement
        return _thread_tags_room_state_from_current({written["state_key"]: content})

    client.room_get_state.side_effect = readback
    with pytest.raises(ThreadTagsError, match=r"Failed to preserve thread tag.*after 3 concurrent-write attempts"):
        await set_thread_tag(
            client,
            "!room:localhost",
            "$thread-root:localhost",
            "resolved",
            set_by=requester,
            turn_restrictions=restrictions,
        )
    assert client.room_put_state.await_count == 3


@pytest.mark.asyncio
async def test_set_thread_tag_keeps_a_concurrently_added_sibling_without_retrying() -> None:
    """A concurrently added sibling tag should survive without forcing a retry."""
    client = AsyncMock()
    client.user_id = "@mindroom_general:localhost"
    client.joined_members.return_value = _joined_members_response(
        "@mindroom_general:localhost",
        "@alice:localhost",
    )

    current_events: dict[str, dict[str, object]] = {}

    async def room_get_state_event(**kwargs: object) -> object:
        assert kwargs["event_type"] == "m.room.power_levels"
        return _power_levels_response(
            users={
                "@mindroom_general:localhost": 50,
                "@alice:localhost": 50,
            },
        )

    write_attempts = 0

    async def room_get_state(room_id: str) -> object:
        assert room_id == "!room:localhost"
        return _thread_tags_room_state_from_current(current_events)

    async def room_put_state(**kwargs: object) -> object:
        nonlocal write_attempts

        write_attempts += 1
        current_events[kwargs["state_key"]] = kwargs["content"]
        if write_attempts == 1:
            current_events[_thread_tag_state_key("$thread-root:localhost", "blocked")] = _tag_record_content(
                data={"blocked_by": ["$other:localhost"]},
            )

        return nio.RoomPutStateResponse.from_dict(
            {"event_id": f"$state-{write_attempts}"},
            room_id="!room:localhost",
        )

    client.room_get_state_event.side_effect = room_get_state_event
    client.room_get_state.side_effect = room_get_state
    client.room_put_state.side_effect = room_put_state

    state = await set_thread_tag(
        client,
        "!room:localhost",
        "$thread-root:localhost",
        "resolved",
        set_by="@alice:localhost",
    )

    assert write_attempts == 1
    assert set(state.tags) == {"blocked", "resolved"}
    assert state.tags["blocked"].data == {"blocked_by": ["$other:localhost"]}
    assert state.tags["resolved"].set_by == "@alice:localhost"
    _, final_kwargs = client.room_put_state.await_args
    assert final_kwargs["state_key"] == _thread_tag_state_key("$thread-root:localhost", "resolved")


@pytest.mark.asyncio
async def test_set_thread_tag_retries_when_verification_detects_same_tag_payload_mismatch() -> None:
    """A same-tag overwrite should retry until the full payload we wrote survives verification."""
    client = AsyncMock()
    client.user_id = "@mindroom_general:localhost"
    client.joined_members.return_value = _joined_members_response(
        "@mindroom_general:localhost",
        "@alice:localhost",
    )

    current_events: dict[str, dict[str, object]] = {}

    async def room_get_state_event(**kwargs: object) -> object:
        assert kwargs["event_type"] == "m.room.power_levels"
        return _power_levels_response(
            users={
                "@mindroom_general:localhost": 50,
                "@alice:localhost": 50,
            },
        )

    write_attempts = 0

    async def room_get_state(room_id: str) -> object:
        assert room_id == "!room:localhost"
        return _thread_tags_room_state_from_current(current_events)

    async def room_put_state(**kwargs: object) -> object:
        nonlocal write_attempts

        write_attempts += 1
        current_events[kwargs["state_key"]] = kwargs["content"]
        if write_attempts == 1:
            current_events[_thread_tag_state_key("$thread-root:localhost", "resolved")] = _tag_record_content(
                set_by="@bob:localhost",
                note="from bob",
                data={"source": "bob"},
            )

        return nio.RoomPutStateResponse.from_dict(
            {"event_id": f"$state-{write_attempts}"},
            room_id="!room:localhost",
        )

    client.room_get_state_event.side_effect = room_get_state_event
    client.room_get_state.side_effect = room_get_state
    client.room_put_state.side_effect = room_put_state

    state = await set_thread_tag(
        client,
        "!room:localhost",
        "$thread-root:localhost",
        "resolved",
        set_by="@alice:localhost",
        note="from alice",
        data={"source": "alice"},
    )

    assert write_attempts == 2
    assert list(state.tags) == ["resolved"]
    assert state.tags["resolved"].set_by == "@alice:localhost"
    assert state.tags["resolved"].note == "from alice"
    assert state.tags["resolved"].data == {"source": "alice"}
    _, final_kwargs = client.room_put_state.await_args
    assert final_kwargs["content"]["set_by"] == "@alice:localhost"
    assert final_kwargs["content"]["note"] == "from alice"
    assert final_kwargs["content"]["data"] == {"source": "alice"}


@pytest.mark.asyncio
async def test_remove_thread_tag_writes_updated_state() -> None:
    """Removing one tag should leave the remaining tag state intact."""
    client = AsyncMock()
    client.user_id = "@mindroom_general:localhost"
    client.room_get_state_event.return_value = _power_levels_response(
        users={
            "@mindroom_general:localhost": 50,
            "@alice:localhost": 50,
        },
    )
    client.room_get_state.side_effect = [
        _thread_tags_room_state_response(
            _thread_tag_state_event("$thread-root:localhost", "resolved"),
            _thread_tag_state_event(
                "$thread-root:localhost",
                "blocked",
                content=_tag_record_content(data={"blocked_by": ["$other:localhost"]}),
            ),
        ),
        _thread_tags_room_state_response(
            _thread_tag_state_event("$thread-root:localhost", "resolved"),
        ),
    ]
    client.room_put_state.return_value = nio.RoomPutStateResponse.from_dict(
        {"event_id": "$state"},
        room_id="!room:localhost",
    )
    client.joined_members.return_value = _joined_members_response(
        "@mindroom_general:localhost",
        "@alice:localhost",
    )

    state = await remove_thread_tag(
        client,
        "!room:localhost",
        "$thread-root:localhost",
        "blocked",
        requester_user_id="@alice:localhost",
    )

    assert list(state.tags) == ["resolved"]
    client.room_put_state.assert_awaited_once()
    _, kwargs = client.room_put_state.await_args
    assert kwargs["room_id"] == "!room:localhost"
    assert kwargs["event_type"] == THREAD_TAGS_EVENT_TYPE
    assert kwargs["state_key"] == _thread_tag_state_key("$thread-root:localhost", "blocked")
    assert kwargs["content"] == {}


@pytest.mark.asyncio
async def test_remove_thread_tag_writes_empty_state_for_last_tag() -> None:
    """Removing the last tag should write an empty content payload."""
    client = AsyncMock()
    client.user_id = "@mindroom_general:localhost"
    client.room_get_state_event.return_value = _power_levels_response(
        users={
            "@mindroom_general:localhost": 50,
            "@alice:localhost": 50,
        },
    )
    client.room_get_state.side_effect = [
        _thread_tags_room_state_response(
            _thread_tag_state_event("$thread-root:localhost", "resolved"),
        ),
        _thread_tags_room_state_response(),
    ]
    client.room_put_state.return_value = nio.RoomPutStateResponse.from_dict(
        {"event_id": "$state"},
        room_id="!room:localhost",
    )
    client.joined_members.return_value = _joined_members_response(
        "@mindroom_general:localhost",
        "@alice:localhost",
    )

    state = await remove_thread_tag(
        client,
        "!room:localhost",
        "$thread-root:localhost",
        "resolved",
        requester_user_id="@alice:localhost",
    )

    assert state.tags == {}
    client.room_put_state.assert_awaited_once_with(
        room_id="!room:localhost",
        event_type=THREAD_TAGS_EVENT_TYPE,
        content={},
        state_key=_thread_tag_state_key("$thread-root:localhost", "resolved"),
    )


@pytest.mark.asyncio
async def test_remove_thread_tag_rejects_missing_existing_state() -> None:
    """Removing should fail instead of creating a tombstone for a missing state event."""
    client = AsyncMock()
    client.user_id = "@mindroom_general:localhost"
    client.room_get_state_event.return_value = _power_levels_response(
        users={
            "@mindroom_general:localhost": 50,
            "@alice:localhost": 50,
        },
    )
    client.room_get_state.return_value = _thread_tags_room_state_response()
    client.joined_members.return_value = _joined_members_response(
        "@mindroom_general:localhost",
        "@alice:localhost",
    )

    with pytest.raises(ThreadTagsError, match="No thread tags state exists"):
        await remove_thread_tag(
            client,
            "!room:localhost",
            "$thread-root:localhost",
            "resolved",
            requester_user_id="@alice:localhost",
        )

    client.room_put_state.assert_not_awaited()


@pytest.mark.asyncio
async def test_remove_thread_tag_retries_when_verification_detects_concurrent_restore() -> None:
    """A concurrent stale write that restores the removed tag should trigger one retry."""
    client = AsyncMock()
    client.user_id = "@mindroom_general:localhost"
    client.joined_members.return_value = _joined_members_response(
        "@mindroom_general:localhost",
        "@alice:localhost",
    )

    current_events: dict[str, dict[str, object]] = {
        _thread_tag_state_key("$thread-root:localhost", "resolved"): _tag_record_content(),
    }

    async def room_get_state_event(**kwargs: object) -> object:
        assert kwargs["event_type"] == "m.room.power_levels"
        return _power_levels_response(
            users={
                "@mindroom_general:localhost": 50,
                "@alice:localhost": 50,
            },
        )

    write_attempts = 0

    async def room_get_state(room_id: str) -> object:
        assert room_id == "!room:localhost"
        return _thread_tags_room_state_from_current(current_events)

    async def room_put_state(**kwargs: object) -> object:
        nonlocal write_attempts

        write_attempts += 1
        current_events[kwargs["state_key"]] = kwargs["content"]
        if write_attempts == 1:
            current_events[_thread_tag_state_key("$thread-root:localhost", "resolved")] = _tag_record_content()
            current_events[_thread_tag_state_key("$thread-root:localhost", "blocked")] = _tag_record_content(
                data={"blocked_by": ["$other:localhost"]},
            )

        return nio.RoomPutStateResponse.from_dict(
            {"event_id": f"$state-{write_attempts}"},
            room_id="!room:localhost",
        )

    client.room_get_state_event.side_effect = room_get_state_event
    client.room_get_state.side_effect = room_get_state
    client.room_put_state.side_effect = room_put_state

    state = await remove_thread_tag(
        client,
        "!room:localhost",
        "$thread-root:localhost",
        "resolved",
        requester_user_id="@alice:localhost",
    )

    assert write_attempts == 2
    assert list(state.tags) == ["blocked"]
    assert state.tags["blocked"].data == {"blocked_by": ["$other:localhost"]}
    _, final_kwargs = client.room_put_state.await_args
    assert final_kwargs["content"] == {}


@pytest.mark.asyncio
async def test_remove_thread_tag_keeps_a_concurrently_added_sibling_without_retrying() -> None:
    """A concurrently added sibling tag should survive one remove write without a retry."""
    client = AsyncMock()
    client.user_id = "@mindroom_general:localhost"
    client.room_get_state_event.return_value = _power_levels_response(
        users={
            "@mindroom_general:localhost": 50,
            "@alice:localhost": 50,
        },
    )
    client.joined_members.return_value = _joined_members_response(
        "@mindroom_general:localhost",
        "@alice:localhost",
    )

    current_events: dict[str, dict[str, object]] = {
        _thread_tag_state_key("$thread-root:localhost", "resolved"): _tag_record_content(),
    }
    write_attempts = 0

    async def room_get_state(room_id: str) -> object:
        assert room_id == "!room:localhost"
        return _thread_tags_room_state_from_current(current_events)

    async def room_put_state(**kwargs: object) -> object:
        nonlocal write_attempts

        write_attempts += 1
        current_events[kwargs["state_key"]] = kwargs["content"]
        current_events[_thread_tag_state_key("$thread-root:localhost", "blocked")] = _tag_record_content(
            note="added concurrently",
            data={"blocked_by": ["$other:localhost"]},
        )
        return nio.RoomPutStateResponse.from_dict(
            {"event_id": "$state"},
            room_id="!room:localhost",
        )

    client.room_get_state.side_effect = room_get_state
    client.room_put_state.side_effect = room_put_state

    state = await remove_thread_tag(
        client,
        "!room:localhost",
        "$thread-root:localhost",
        "resolved",
        requester_user_id="@alice:localhost",
    )

    assert list(state.tags) == ["blocked"]
    assert state.tags["blocked"].note == "added concurrently"
    assert state.tags["blocked"].data == {"blocked_by": ["$other:localhost"]}
    assert write_attempts == 1
    client.room_put_state.assert_awaited_once()


@pytest.mark.asyncio
async def test_remove_thread_tag_accepts_empty_state_after_concurrent_last_sibling_remove() -> None:
    """A post-write empty reread should be accepted when another actor removed the last sibling."""
    client = AsyncMock()
    client.user_id = "@mindroom_general:localhost"
    client.room_get_state_event.return_value = _power_levels_response(
        users={
            "@mindroom_general:localhost": 50,
            "@alice:localhost": 50,
        },
    )
    client.room_get_state.side_effect = [
        _thread_tags_room_state_response(
            _thread_tag_state_event("$thread-root:localhost", "resolved"),
            _thread_tag_state_event(
                "$thread-root:localhost",
                "blocked",
                content=_tag_record_content(data={"blocked_by": ["$other:localhost"]}),
            ),
        ),
        _thread_tags_room_state_response(),
    ]
    client.room_put_state.return_value = nio.RoomPutStateResponse.from_dict(
        {"event_id": "$state"},
        room_id="!room:localhost",
    )
    client.joined_members.return_value = _joined_members_response(
        "@mindroom_general:localhost",
        "@alice:localhost",
    )

    state = await remove_thread_tag(
        client,
        "!room:localhost",
        "$thread-root:localhost",
        "resolved",
        requester_user_id="@alice:localhost",
    )

    assert state.tags == {}
    client.room_put_state.assert_awaited_once()


@pytest.mark.asyncio
async def test_remove_thread_tag_rejects_missing_tag() -> None:
    """Removing an absent tag should be an explicit error."""
    client = AsyncMock()
    client.user_id = "@mindroom_general:localhost"
    client.room_get_state_event.return_value = _power_levels_response(
        users={
            "@mindroom_general:localhost": 50,
            "@alice:localhost": 50,
        },
    )
    client.room_get_state.return_value = _thread_tags_room_state_response(
        _thread_tag_state_event("$thread-root:localhost", "resolved"),
    )
    client.joined_members.return_value = _joined_members_response(
        "@mindroom_general:localhost",
        "@alice:localhost",
    )

    with pytest.raises(ThreadTagsError, match="is not set"):
        await remove_thread_tag(
            client,
            "!room:localhost",
            "$thread-root:localhost",
            "blocked",
            requester_user_id="@alice:localhost",
        )

    client.room_put_state.assert_not_awaited()


@pytest.mark.asyncio
async def test_get_thread_tags_parses_valid_state() -> None:
    """A valid room-state payload should return parsed tags for the thread."""
    client = AsyncMock()
    client.room_get_state.return_value = _thread_tags_room_state_response(
        _thread_tag_state_event(
            "$thread-root:localhost",
            "resolved",
            content=_tag_record_content(note="done"),
        ),
        _thread_tag_state_event(
            "$thread-root:localhost",
            "blocked",
            content=_tag_record_content(data={"blocked_by": ["$other:localhost"]}),
        ),
    )

    state = await get_thread_tags(
        client,
        "!room:localhost",
        "$thread-root:localhost",
    )

    assert state is not None
    assert state.thread_root_id == "$thread-root:localhost"
    assert set(state.tags) == {"resolved", "blocked"}
    assert state.tags["resolved"].note == "done"
    assert state.tags["blocked"].data == {"blocked_by": ["$other:localhost"]}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response",
    [
        _thread_tags_room_state_response(),
        _thread_tags_room_state_response(
            {
                "type": THREAD_TAGS_EVENT_TYPE,
                "state_key": _thread_tag_state_key("$thread-root:localhost", "resolved"),
                "content": {},
            },
        ),
        _thread_tags_room_state_response(
            _thread_tag_state_event(
                "$thread-root:localhost",
                "resolved",
                content={"set_by": "@user:localhost", "set_at": "bad", "data": {}},
            ),
        ),
    ],
)
async def test_get_thread_tags_returns_none_for_missing_empty_and_malformed(response: object) -> None:
    """Missing, empty, or fully malformed state should be treated as untagged."""
    client = AsyncMock()
    client.room_get_state.return_value = response

    state = await get_thread_tags(
        client,
        "!room:localhost",
        "$thread-root:localhost",
    )

    assert state is None


@pytest.mark.asyncio
async def test_get_thread_tags_drops_malformed_tags_and_preserves_valid_siblings() -> None:
    """Malformed tags should be ignored without discarding valid siblings."""
    client = AsyncMock()
    client.room_get_state.return_value = _thread_tags_room_state_response(
        _thread_tag_state_event("$thread-root:localhost", "resolved"),
        _thread_tag_state_event(
            "$thread-root:localhost",
            "blocked",
            content=_tag_record_content(data={"blocked_by": "$not-a-list"}),
        ),
        _thread_tag_state_event(
            "$thread-root:localhost",
            "due",
            content=_tag_record_content(data={"deadline": "not-a-date"}),
        ),
        _thread_tag_state_event(
            "$thread-root:localhost",
            "review",
            content={
                "set_by": "@user:localhost",
                "set_at": "2026-03-21T19:02:03+00:00",
                "note": 42,
                "data": {},
            },
        ),
        _thread_tag_state_event(
            "$thread-root:localhost",
            "custom",
            content={
                "set_by": "@user:localhost",
                "set_at": "2026-03-21T19:02:03+00:00",
                "data": [],
            },
        ),
    )

    state = await get_thread_tags(
        client,
        "!room:localhost",
        "$thread-root:localhost",
    )

    assert state is not None
    assert list(state.tags) == ["resolved"]


@pytest.mark.asyncio
async def test_get_thread_tags_ignores_old_thread_wide_state() -> None:
    """Old thread-wide state must not create tags after the storage cutoff."""
    client = AsyncMock()
    client.room_get_state.return_value = _thread_tags_room_state_response(
        _old_thread_tags_event(
            "$thread-root:localhost",
            content={"tags": {"resolved": _tag_record_content(note="old tag")}},
        ),
    )

    state = await get_thread_tags(
        client,
        "!room:localhost",
        "$thread-root:localhost",
    )

    assert state is None


@pytest.mark.asyncio
async def test_list_tagged_threads_filters_non_matching_events_and_supports_tag_filter() -> None:
    """Room-wide listing should keep only valid tag state and support tag filtering."""
    client = AsyncMock()
    client.room_get_state.return_value = _thread_tags_room_state_response(
        _thread_tag_state_event("$thread-one:localhost", "resolved"),
        _thread_tag_state_event(
            "$thread-two:localhost",
            "blocked",
            content=_tag_record_content(data={"blocked_by": ["$other:localhost"]}),
        ),
        _thread_tag_state_event(
            "$thread-three:localhost",
            "blocked",
            content=_tag_record_content(data={"blocked_by": "$bad"}),
        ),
        {
            "type": THREAD_TAGS_EVENT_TYPE,
            "state_key": _thread_tag_state_key("$thread-four:localhost", "resolved"),
            "content": {},
        },
        {
            "type": "com.mindroom.other",
            "state_key": "$thread-five:localhost",
            "content": {"tags": {"resolved": _tag_record_content()}},
        },
    )

    all_threads = await list_tagged_threads(client, "!room:localhost")
    resolved_threads = await list_tagged_threads(client, "!room:localhost", tag="resolved")

    assert all_threads.include_untagged is False
    assert all_threads.truncated is False
    assert set(all_threads.tag_state) == {"$thread-one:localhost", "$thread-two:localhost"}
    assert set(resolved_threads.tag_state) == {"$thread-one:localhost"}


@pytest.mark.asyncio
async def test_list_tagged_threads_default_does_not_enumerate_room_threads() -> None:
    """Default room-wide listing should not call the /threads enumeration helper."""
    client = AsyncMock()
    client.room_get_state.return_value = _thread_tags_room_state_response(
        _thread_tag_state_event("$thread-one:localhost", "resolved"),
    )

    with patch("mindroom.thread_tags.enumerate_room_thread_root_ids", new=AsyncMock()) as mock_enumerate:
        listing = await list_tagged_threads(client, "!room:localhost", include_untagged=False)

    assert list(listing.tag_state) == ["$thread-one:localhost"]
    assert listing.include_untagged is False
    assert listing.truncated is False
    mock_enumerate.assert_not_awaited()


@pytest.mark.asyncio
async def test_list_tagged_threads_include_untagged_unions_tag_state_with_room_threads() -> None:
    """Including untagged threads should preserve /threads order and synthesize empty tags."""
    client = AsyncMock()
    client.room_get_state.return_value = _thread_tags_room_state_response(
        _thread_tag_state_event("$thread-two:localhost", "resolved"),
        _thread_tag_state_event("$thread-four:localhost", "blocked"),
    )

    with patch(
        "mindroom.thread_tags.enumerate_room_thread_root_ids",
        new=AsyncMock(
            return_value=(
                [
                    "$thread-one:localhost",
                    "$thread-two:localhost",
                    "$thread-three:localhost",
                    "$thread-four:localhost",
                    "$thread-five:localhost",
                ],
                False,
            ),
        ),
    ):
        listing = await list_tagged_threads(client, "!room:localhost", include_untagged=True)

    assert isinstance(listing, ThreadTagsListing)
    assert list(listing.tag_state) == [
        "$thread-one:localhost",
        "$thread-two:localhost",
        "$thread-three:localhost",
        "$thread-four:localhost",
        "$thread-five:localhost",
    ]
    assert listing.tag_state["$thread-one:localhost"].tags == {}
    assert listing.tag_state["$thread-three:localhost"].tags == {}
    assert listing.tag_state["$thread-five:localhost"].tags == {}
    assert set(listing.tag_state["$thread-two:localhost"].tags) == {"resolved"}
    assert set(listing.tag_state["$thread-four:localhost"].tags) == {"blocked"}
    assert listing.truncated is False


@pytest.mark.asyncio
async def test_list_tagged_threads_include_untagged_appends_tagged_state_only_threads() -> None:
    """Tagged state for roots absent from /threads should be preserved at the end."""
    client = AsyncMock()
    client.room_get_state.return_value = _thread_tags_room_state_response(
        _thread_tag_state_event("$thread-two:localhost", "resolved"),
        _thread_tag_state_event("$thread-x:localhost", "blocked"),
    )

    with patch(
        "mindroom.thread_tags.enumerate_room_thread_root_ids",
        new=AsyncMock(return_value=(["$thread-one:localhost", "$thread-two:localhost"], False)),
    ):
        listing = await list_tagged_threads(client, "!room:localhost", include_untagged=True)

    assert isinstance(listing, ThreadTagsListing)
    assert list(listing.tag_state) == ["$thread-one:localhost", "$thread-two:localhost", "$thread-x:localhost"]
    assert listing.tag_state["$thread-one:localhost"].tags == {}
    assert set(listing.tag_state["$thread-x:localhost"].tags) == {"blocked"}


@pytest.mark.asyncio
async def test_list_tagged_threads_include_untagged_filters_tagged_state_only_threads() -> None:
    """Tagged-state-only roots should obey filters while keeping trailing order."""
    client = AsyncMock()
    client.room_get_state.return_value = _thread_tags_room_state_response(
        _thread_tag_state_event("$thread-live:localhost", "blocked"),
        _thread_tag_state_event("$thread-orphan:localhost", "resolved"),
    )

    with patch(
        "mindroom.thread_tags.enumerate_room_thread_root_ids",
        new=AsyncMock(return_value=(["$thread-live:localhost"], False)),
    ):
        unresolved_listing = await list_tagged_threads(
            client,
            "!room:localhost",
            exclude_tag="resolved",
            include_untagged=True,
        )
        other_listing = await list_tagged_threads(
            client,
            "!room:localhost",
            exclude_tag="other",
            include_untagged=True,
        )

    assert list(unresolved_listing.tag_state) == ["$thread-live:localhost"]
    assert list(other_listing.tag_state) == ["$thread-live:localhost", "$thread-orphan:localhost"]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["thread", "room"])
async def test_list_unresolved_standalone_alerts_uses_room_state_once(mode: str) -> None:
    """Thread-mode rooms synthesize alerts; room-mode rooms keep native roots and explicit tags only."""
    client = AsyncMock(access_token="test-token")  # noqa: S106
    room_id = "!room:localhost"
    client.room_get_state.return_value = _thread_tags_room_state_response(
        {"type": ROOM_THREAD_MODE_EVENT_TYPE, "state_key": "", "content": {"mode": mode}},
        _thread_tag_state_event("$resolved", "resolved"),
        _thread_tag_state_event("$tagged", "blocked"),
    )

    def root(event_id: str, ts: int) -> dict[str, object]:
        return {
            "event_id": event_id,
            "origin_server_ts": ts,
            "sender": "@user:localhost",
            "room_id": room_id,
            "type": "m.room.message",
            "content": {"msgtype": "m.text", "body": "Alert"},
        }

    async def send(response_class: type, _method: str, path: str, response_data: tuple[str]) -> object:
        if urlparse(path).path.endswith("/messages"):
            assert mode == "thread"
            wire = {"chunk": [root("$standalone", 3), root("$resolved", 2)], "start": "head"}
        else:
            wire = {"chunk": [root("$native", 1)]}
        return response_class.from_dict(wire, *response_data)

    client._send.side_effect = send
    listing = await list_tagged_threads(client, room_id, include_untagged=True, exclude_tag="resolved")

    assert list(listing.tag_state) == (["$standalone"] if mode == "thread" else []) + ["$native", "$tagged"]
    assert not listing.truncated
    assert set(listing.tag_state["$tagged"].tags) == {"blocked"}
    client.room_get_state.assert_awaited_once_with(room_id)
    client.room_get_state_event.assert_not_awaited()


@pytest.mark.asyncio
async def test_enumerate_room_thread_root_ids_reads_ids_without_building_events() -> None:
    """Enumeration takes each /threads page's root IDs without parsing a root, and fails on a page nio's schema refuses.

    A full page read still parses its roots into events.
    """
    roots = [
        {
            "event_id": f"$thread-{index}:localhost",
            "sender": "@user:localhost",
            "origin_server_ts": 1,
            "room_id": "!room:localhost",
            "type": "m.room.message",
            "content": {"body": "Root", "msgtype": "m.text"},
        }
        for index in range(3)
    ]
    pages: dict[str | None, dict[str, object]] = {
        None: {"chunk": roots[:2], "next_batch": "A"},
        "A": {"chunk": roots[2:]},
    }

    async def send(response_class: type, _method: str, path: str, response_data: tuple[str]) -> object:
        page_token = parse_qs(urlparse(path).query).get("from", [None])[0]
        return response_class.from_dict(pages[page_token], *response_data)

    client = Mock(access_token="token", _send=send)  # noqa: S106

    with patch.object(nio.Event, "parse_event", side_effect=AssertionError("a root was parsed")):
        thread_root_ids, truncated = await enumerate_room_thread_root_ids(client, "!room:localhost")

    assert thread_root_ids == [root["event_id"] for root in roots]
    assert truncated is False
    events, page_token = await get_room_threads_page(
        client,
        "!room:localhost",
        limit=100,
        include_standalone_roots=False,
    )
    assert [event.event_id for event in events] == thread_root_ids[:2]
    assert page_token == "A"  # noqa: S105
    pages["A"] = {"chunk": [{**roots[2], "origin_server_ts": "yesterday"}]}
    with pytest.raises(RoomThreadsPageError):
        await enumerate_room_thread_root_ids(client, "!room:localhost")


@pytest.mark.asyncio
async def test_enumerate_room_thread_root_ids_fetches_all_pages() -> None:
    """Room thread enumeration should follow pagination to completion."""
    client = AsyncMock()

    with patch(
        _ROOT_IDS_PAGE,
        new=AsyncMock(
            side_effect=[
                ([("$thread-one:localhost", 0)], "A"),
                ([("$thread-two:localhost", 0)], "B"),
                ([("$thread-three:localhost", 0)], None),
            ],
        ),
    ) as mock_get_page:
        thread_root_ids, truncated = await enumerate_room_thread_root_ids(client, "!room:localhost")

    assert thread_root_ids == ["$thread-one:localhost", "$thread-two:localhost", "$thread-three:localhost"]
    assert truncated is False
    assert mock_get_page.await_args_list[0].kwargs["page_token"] is None
    assert mock_get_page.await_args_list[1].kwargs["page_token"] == "A"  # noqa: S105
    assert mock_get_page.await_args_list[2].kwargs["page_token"] == "B"  # noqa: S105


@pytest.mark.asyncio
async def test_enumerate_room_thread_root_ids_skips_blank_event_ids() -> None:
    """Blank thread-root event IDs should not leak into room-wide listings."""
    client = AsyncMock()

    with patch(
        _ROOT_IDS_PAGE,
        new=AsyncMock(
            return_value=(
                [("", 0), ("$root:localhost", 0)],
                None,
            ),
        ),
    ):
        thread_root_ids, truncated = await enumerate_room_thread_root_ids(client, "!room:localhost")

    assert thread_root_ids == ["$root:localhost"]
    assert truncated is False


@pytest.mark.asyncio
async def test_enumerate_room_thread_root_ids_truncates_empty_page_with_next_token() -> None:
    """Room thread enumeration should stop on ambiguous empty continuation pages."""
    client = AsyncMock()

    with patch(
        _ROOT_IDS_PAGE,
        new=AsyncMock(
            side_effect=[
                ([], "next_token_1"),
                ([("$root_A", 0), ("$root_B", 0)], None),
            ],
        ),
    ) as mock_get_page:
        thread_root_ids, truncated = await enumerate_room_thread_root_ids(client, "!room:localhost")

    assert thread_root_ids == []
    assert truncated is True
    assert mock_get_page.await_args_list[0].kwargs["page_token"] is None
    assert mock_get_page.await_count == 1


@pytest.mark.asyncio
async def test_enumerate_room_thread_root_ids_exact_cap_on_final_page_is_not_truncated() -> None:
    """Exact cap completion should not report truncation without a continuation token."""
    client = AsyncMock()

    with patch(
        _ROOT_IDS_PAGE,
        new=AsyncMock(
            side_effect=[
                ([("$thread-one:localhost", 0), ("$thread-two:localhost", 0)], "A"),
                ([("$thread-three:localhost", 0), ("$thread-four:localhost", 0)], None),
            ],
        ),
    ):
        thread_root_ids, truncated = await enumerate_room_thread_root_ids(
            client,
            "!room:localhost",
            max_thread_roots=4,
            page_size=2,
        )

    assert thread_root_ids == [
        "$thread-one:localhost",
        "$thread-two:localhost",
        "$thread-three:localhost",
        "$thread-four:localhost",
    ]
    assert truncated is False


@pytest.mark.asyncio
async def test_enumerate_room_thread_root_ids_truncates_at_cap() -> None:
    """Room thread enumeration should stop at the hard root cap."""
    client = AsyncMock()
    pages = []
    for page_index in range(25):
        roots = [(f"$thread-{page_index * 100 + root_index}:localhost", 0) for root_index in range(100)]
        pages.append((roots, f"token-{page_index}"))

    with patch(
        _ROOT_IDS_PAGE,
        new=AsyncMock(side_effect=pages),
    ) as mock_get_page:
        thread_root_ids, truncated = await enumerate_room_thread_root_ids(client, "!room:localhost")

    assert len(thread_root_ids) == 2000
    assert thread_root_ids[0] == "$thread-0:localhost"
    assert thread_root_ids[-1] == "$thread-1999:localhost"
    assert truncated is True
    assert mock_get_page.await_count == 20


@pytest.mark.asyncio
async def test_enumerate_room_thread_root_ids_repeated_token_guard_truncates() -> None:
    """Room thread enumeration should stop when the homeserver repeats a cursor."""
    client = AsyncMock()

    with patch(
        _ROOT_IDS_PAGE,
        new=AsyncMock(
            side_effect=[
                ([("$thread-one:localhost", 0)], "A"),
                ([("$thread-two:localhost", 0)], "A"),
            ],
        ),
    ):
        thread_root_ids, truncated = await enumerate_room_thread_root_ids(client, "!room:localhost")

    assert thread_root_ids == ["$thread-one:localhost", "$thread-two:localhost"]
    assert truncated is True


@pytest.mark.asyncio
async def test_enumerate_room_thread_root_ids_zero_new_roots_guard_truncates() -> None:
    """Room thread enumeration should stop when a non-empty page only repeats roots."""
    client = AsyncMock()

    with patch(
        _ROOT_IDS_PAGE,
        new=AsyncMock(
            side_effect=[
                ([("$thread-one:localhost", 0)], "A"),
                ([("$thread-one:localhost", 0)], "B"),
            ],
        ),
    ):
        thread_root_ids, truncated = await enumerate_room_thread_root_ids(client, "!room:localhost")

    assert thread_root_ids == ["$thread-one:localhost"]
    assert truncated is True


@pytest.mark.asyncio
async def test_enumerate_room_thread_root_ids_duplicate_final_page_completes() -> None:
    """Duplicate roots on the final page should honor completed pagination."""
    client = AsyncMock()

    with patch(
        _ROOT_IDS_PAGE,
        new=AsyncMock(
            side_effect=[
                ([("$thread-one:localhost", 0), ("$thread-two:localhost", 0)], "A"),
                ([("$thread-one:localhost", 0), ("$thread-two:localhost", 0)], None),
            ],
        ),
    ):
        thread_root_ids, truncated = await enumerate_room_thread_root_ids(client, "!room:localhost")

    assert thread_root_ids == ["$thread-one:localhost", "$thread-two:localhost"]
    assert truncated is False


@pytest.mark.asyncio
async def test_enumerate_room_thread_root_ids_cap_below_one_truncates_without_fetching() -> None:
    """A thread-root cap below one reports truncation without asking the homeserver."""
    client = AsyncMock()

    with patch(_ROOT_IDS_PAGE, new=AsyncMock()) as mock_get_page:
        thread_root_ids, truncated = await enumerate_room_thread_root_ids(client, "!room:localhost", max_thread_roots=0)

    assert thread_root_ids == []
    assert truncated is True
    mock_get_page.assert_not_awaited()


@pytest.mark.asyncio
async def test_enumerate_room_thread_root_ids_truncates_at_page_cap() -> None:
    """Room thread enumeration should stop at the page cap while more pages remain."""
    client = AsyncMock()
    pages = [
        ([(f"$thread-{index}:localhost", 0)], f"token-{index}") for index in range(_MAX_THREAD_ENUMERATION_PAGES + 1)
    ]

    with patch(
        _ROOT_IDS_PAGE,
        new=AsyncMock(side_effect=pages),
    ) as mock_get_page:
        thread_root_ids, truncated = await enumerate_room_thread_root_ids(client, "!room:localhost")

    assert len(thread_root_ids) == _MAX_THREAD_ENUMERATION_PAGES
    assert truncated is True
    assert mock_get_page.await_count == _MAX_THREAD_ENUMERATION_PAGES


@pytest.mark.asyncio
async def test_list_tagged_threads_include_untagged_propagates_room_threads_page_error() -> None:
    """Room-wide include-untagged listing should preserve /threads error details."""
    client = AsyncMock()
    client.room_get_state.return_value = _thread_tags_room_state_response()
    error = RoomThreadsPageError(response="rate limited", errcode="M_LIMIT_EXCEEDED", retry_after_ms=250)

    with (
        patch(
            _ROOT_IDS_PAGE,
            new=AsyncMock(side_effect=error),
        ),
        pytest.raises(RoomThreadsPageError) as exc_info,
    ):
        await list_tagged_threads(client, "!room:localhost", include_untagged=True)

    assert exc_info.value.response == "rate limited"
    assert exc_info.value.errcode == "M_LIMIT_EXCEEDED"
    assert exc_info.value.retry_after_ms == 250


@pytest.mark.asyncio
async def test_list_tagged_threads_include_untagged_filter_semantics_on_synthesized_entries() -> None:
    """Tag and include_tag should exclude untagged entries while exclude_tag keeps them."""
    client = AsyncMock()
    client.room_get_state.return_value = _thread_tags_room_state_response(
        _thread_tag_state_event("$resolved-thread:localhost", "resolved"),
    )

    mock_enumerate = AsyncMock(
        return_value=(["$untagged-thread:localhost", "$resolved-thread:localhost"], True),
    )
    with patch(
        "mindroom.thread_tags.enumerate_room_thread_root_ids",
        new=mock_enumerate,
    ):
        unresolved_listing = await list_tagged_threads(
            client,
            "!room:localhost",
            exclude_tag="resolved",
            include_untagged=True,
        )
        include_listing = await list_tagged_threads(
            client,
            "!room:localhost",
            include_tag="resolved",
            include_untagged=True,
        )
        tag_listing = await list_tagged_threads(
            client,
            "!room:localhost",
            tag="resolved",
            include_untagged=True,
        )

    assert isinstance(unresolved_listing, ThreadTagsListing)
    assert isinstance(include_listing, ThreadTagsListing)
    assert isinstance(tag_listing, ThreadTagsListing)
    assert list(unresolved_listing.tag_state) == ["$untagged-thread:localhost"]
    assert list(include_listing.tag_state) == ["$resolved-thread:localhost"]
    assert list(tag_listing.tag_state) == ["$resolved-thread:localhost"]
    assert unresolved_listing.truncated is True
    assert include_listing.truncated is False
    assert tag_listing.truncated is False
    assert mock_enumerate.await_count == 1


@pytest.mark.asyncio
async def test_list_tagged_threads_raises_for_room_state_fetch_errors() -> None:
    """Room-wide listing should surface Matrix failures instead of faking an empty result."""
    client = AsyncMock()
    client.room_get_state.return_value = object()

    with pytest.raises(ThreadTagsError, match="Failed to fetch room state for thread tags"):
        await list_tagged_threads(client, "!room:localhost")


@pytest.mark.asyncio
@pytest.mark.parametrize("tag", ["", " ", "Bad Tag", "needs_underscore", "a" * 51])
async def test_set_thread_tag_rejects_invalid_tag_names(tag: str) -> None:
    """Tag names should follow the stable slug format before any Matrix I/O."""
    client = AsyncMock()

    with pytest.raises(ThreadTagsError, match="tag"):
        await set_thread_tag(
            client,
            "!room:localhost",
            "$thread-root:localhost",
            tag,
            set_by="@alice:localhost",
        )

    client.room_get_state_event.assert_not_awaited()


@pytest.mark.parametrize(
    ("raw_tag", "expected"),
    [
        ("bug", "bug"),
        ("  Follow Up  ", "follow-up"),
        ("Feature\tRequest", "feature-request"),
        ("needs_underscore", "needs-underscore"),
        ("Beta -- Release!", "beta-release"),
        ("-leading-and-trailing-", "leading-and-trailing"),
        ("x" * (COERCED_TAG_MAX_LENGTH + 10), "x" * COERCED_TAG_MAX_LENGTH),
    ],
)
def test_coerce_tag_name_normalizes_free_form_input(raw_tag: str, expected: str) -> None:
    """Coercion lowercases, hyphenates separators, and truncates to the cap."""
    assert coerce_tag_name(raw_tag) == expected


@pytest.mark.parametrize("raw_tag", ["", "   ", "!!!", "---", None, 42])
def test_coerce_tag_name_returns_none_when_nothing_survives(raw_tag: object) -> None:
    """Input with no valid characters coerces to None instead of raising."""
    assert coerce_tag_name(raw_tag) is None


def test_coerce_tag_name_strips_hyphen_left_by_truncation() -> None:
    """A truncation cut landing on a separator must not leave a trailing hyphen."""
    raw_tag = "x" * (COERCED_TAG_MAX_LENGTH - 1) + " tail"

    assert coerce_tag_name(raw_tag) == "x" * (COERCED_TAG_MAX_LENGTH - 1)


@pytest.mark.asyncio
async def test_set_thread_tag_normalizes_supported_predefined_payloads() -> None:
    """Predefined tag schemas should normalize accepted structured data."""
    client = AsyncMock()
    client.user_id = "@mindroom_general:localhost"
    client.joined_members.return_value = _joined_members_response(
        "@mindroom_general:localhost",
        "@alice:localhost",
    )

    current_events: dict[str, dict[str, object]] = {}

    async def room_get_state_event(**kwargs: object) -> object:
        assert kwargs["event_type"] == "m.room.power_levels"
        return _power_levels_response(
            users={
                "@mindroom_general:localhost": 50,
                "@alice:localhost": 50,
            },
        )

    async def room_get_state(room_id: str) -> object:
        assert room_id == "!room:localhost"
        return _thread_tags_room_state_from_current(current_events)

    async def room_put_state(**kwargs: object) -> object:
        current_events[kwargs["state_key"]] = kwargs["content"]
        return nio.RoomPutStateResponse.from_dict(
            {"event_id": "$state"},
            room_id="!room:localhost",
        )

    client.room_get_state_event.side_effect = room_get_state_event
    client.room_get_state.side_effect = room_get_state
    client.room_put_state.side_effect = room_put_state

    state = await set_thread_tag(
        client,
        "!room:localhost",
        "$thread-root:localhost",
        "due",
        set_by="@alice:localhost",
        data={"deadline": "2026-03-26T22:00:00Z"},
    )

    assert state.tags["due"].data == {"deadline": "2026-03-26T22:00:00+00:00"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tag", "data", "message"),
    [
        ("blocked", {"blocked_by": "$other:localhost"}, "blocked.data.blocked_by"),
        ("waiting", {"waiting_on": 42}, "waiting.data.waiting_on"),
        ("priority", {"level": "urgent"}, "priority.data.level"),
        ("due", {"deadline": "not-a-date"}, "due.data.deadline"),
    ],
)
async def test_set_thread_tag_rejects_invalid_predefined_payloads(
    tag: str,
    data: dict[str, object],
    message: str,
) -> None:
    """Predefined tag data should fail fast on invalid shapes."""
    client = AsyncMock()

    with pytest.raises(ThreadTagsError, match=message):
        await set_thread_tag(
            client,
            "!room:localhost",
            "$thread-root:localhost",
            tag,
            set_by="@alice:localhost",
            data=data,
        )

    client.room_get_state_event.assert_not_awaited()


@pytest.mark.asyncio
async def test_set_thread_tag_rejects_non_json_compatible_custom_data() -> None:
    """Custom tag data should fail fast when nested values are not JSON-compatible."""
    client = AsyncMock()

    with pytest.raises(ThreadTagsError, match="JSON-compatible"):
        await set_thread_tag(
            client,
            "!room:localhost",
            "$thread-root:localhost",
            "custom",
            set_by="@alice:localhost",
            data={"bad": object()},
        )

    client.room_get_state_event.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
async def test_set_thread_tag_rejects_non_finite_float_custom_data(value: float) -> None:
    """Custom tag data should reject NaN and infinity before any Matrix I/O."""
    client = AsyncMock()

    with pytest.raises(ThreadTagsError, match="finite JSON-compatible numbers"):
        await set_thread_tag(
            client,
            "!room:localhost",
            "$thread-root:localhost",
            "custom",
            set_by="@alice:localhost",
            data={"bad": value},
        )

    client.room_get_state_event.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["set", "remove"])
async def test_thread_tags_write_rejects_insufficient_power_level(action: str) -> None:
    """State writes should fail before sending when the Matrix account lacks power."""
    client = AsyncMock()
    client.user_id = "@mindroom_general:localhost"
    client.room_get_state_event.return_value = _power_levels_response(
        users={
            "@mindroom_general:localhost": 0,
            "@alice:localhost": 50,
        },
    )

    with pytest.raises(ThreadTagsError, match="Insufficient Matrix power level"):
        await _write_operation(client, action)

    client.room_put_state.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["set", "remove"])
async def test_thread_tags_write_rejects_low_power_requester(action: str) -> None:
    """State writes should fail when the requester lacks the required room power."""
    client = AsyncMock()
    client.user_id = "@mindroom_general:localhost"
    client.room_get_state_event.return_value = _power_levels_response(
        users={
            "@mindroom_general:localhost": 50,
            "@alice:localhost": 0,
        },
    )
    client.joined_members.return_value = _joined_members_response(
        "@mindroom_general:localhost",
        "@alice:localhost",
    )

    with pytest.raises(ThreadTagsError, match="the requester"):
        await _write_operation(client, action)

    client.room_put_state.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["set", "remove"])
async def test_thread_tags_write_rejects_non_member_requester_even_with_pl0_event(action: str) -> None:
    """Cross-room writes should reject requesters who are not joined to the target room."""
    client = AsyncMock()
    client.user_id = "@mindroom_general:localhost"
    client.room_get_state_event.return_value = _power_levels_response(
        users={
            "@mindroom_general:localhost": 100,
        },
        users_default=0,
        events={THREAD_TAGS_EVENT_TYPE: 0},
    )
    client.joined_members.return_value = nio.JoinedMembersResponse.from_dict(
        {
            "joined": {
                "@mindroom_general:localhost": {"display_name": "MindRoom"},
            },
        },
        room_id="!room:localhost",
    )

    with pytest.raises(ThreadTagsError, match="not joined to the target room"):
        await _write_operation(client, action)

    client.joined_members.assert_awaited_once_with("!room:localhost")
    client.room_put_state.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("refusals", [1, 3])
async def test_requester_membership_read_refused_for_a_membership_change(refusals: int) -> None:
    """A member read refused for a membership change is read again, and a refusal that lasts is a ThreadTagsError."""
    client = _tag_writer_client("@mindroom_general:localhost", {})
    client.room_get_state_event.return_value = _power_levels_response(
        users={"@mindroom_general:localhost": 50, "@alice:localhost": 50},
    )
    client.joined_members.side_effect = [
        *(nio.LocalProtocolError("room membership changed during lookup") for _ in range(refusals)),
        _joined_members_response("@mindroom_general:localhost", "@alice:localhost"),
    ]

    if refusals < 3:
        state = await _write_operation(client, "set")
        assert state.tags["resolved"].set_by == "@alice:localhost"
    else:
        with pytest.raises(
            ThreadTagsError,
            match=(
                r"^Failed to verify requester membership for @alice:localhost in !room:localhost: "
                r"room membership changed during lookup$"
            ),
        ):
            await _write_operation(client, "set")
        client.room_put_state.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["set", "remove"])
async def test_thread_tags_write_rejects_missing_client_user_id(action: str) -> None:
    """State writes should fail closed when the Matrix client identity is unavailable."""
    client = AsyncMock()
    client.user_id = None

    with pytest.raises(ThreadTagsError, match=r"client\.user_id must be a non-empty string"):
        await _write_operation(client, action)

    client.room_get_state_event.assert_not_awaited()
    client.room_put_state.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["set", "remove"])
async def test_thread_tags_write_rejects_when_power_levels_fetch_fails(action: str) -> None:
    """State writes should fail closed when room power levels cannot be loaded."""
    client = AsyncMock()
    client.user_id = "@mindroom_general:localhost"
    client.room_get_state_event.return_value = object()

    with pytest.raises(ThreadTagsError, match="Failed to fetch Matrix power levels"):
        await _write_operation(client, action)

    client.room_put_state.assert_not_awaited()


@pytest.mark.asyncio
async def test_get_thread_tags_raises_for_non_missing_state_fetch_error() -> None:
    """State read failures should not be reported as missing tags."""
    client = AsyncMock()
    client.room_get_state.return_value = object()

    with pytest.raises(ThreadTagsError, match="Failed to fetch room state for thread tags"):
        await get_thread_tags(
            client,
            "!room:localhost",
            "$thread-root:localhost",
        )


@pytest.mark.asyncio
async def test_enumerate_room_thread_root_ids_roots_past_the_cap_on_the_final_page_truncate() -> None:
    """Roots dropped at the cap are truncation even on a page with no continuation token."""
    client = AsyncMock()

    with patch(
        _ROOT_IDS_PAGE,
        new=AsyncMock(
            return_value=([(f"$thread-{index}:localhost", 0) for index in range(3)], None),
        ),
    ):
        thread_root_ids, truncated = await enumerate_room_thread_root_ids(
            client,
            "!room:localhost",
            max_thread_roots=2,
        )

    assert thread_root_ids == ["$thread-0:localhost", "$thread-1:localhost"]
    assert truncated is True


@pytest.mark.asyncio
async def test_snoozed_tag_stores_until_in_utc() -> None:
    """The snoozed tag stores its wake time normalized to UTC."""
    current_events: dict[str, dict[str, object]] = {}
    client = _tag_writer_client("@alice:localhost", current_events)
    client.joined_members.return_value = _joined_members_response("@alice:localhost")

    state = await set_thread_tag(
        client,
        "!room:localhost",
        "$thread-root:localhost",
        "snoozed",
        set_by="@alice:localhost",
        data={"until": "2026-11-14T09:00:00+01:00"},
    )

    assert state.tags["snoozed"].data == {"until": "2026-11-14T08:00:00+00:00"}


@pytest.mark.asyncio
@pytest.mark.parametrize("data", [None, {}, {"until": "tomorrow"}, {"until": 5}])
async def test_snoozed_tag_requires_a_timestamp(data: dict[str, object] | None) -> None:
    """The snoozed tag fails without a valid until timestamp, before any Matrix I/O."""
    client = AsyncMock()

    with pytest.raises(ThreadTagsError, match=r"snoozed\.data\.until must be an ISO-8601 timestamp\."):
        await set_thread_tag(
            client,
            "!room:localhost",
            "$thread-root:localhost",
            "snoozed",
            set_by="@alice:localhost",
            data=data,
        )

    client.room_get_state_event.assert_not_awaited()


def test_snooze_until_reads_naive_values_as_utc() -> None:
    """Naive stored values are read as UTC; absent records give None."""
    record = ThreadTagRecord(
        set_by="@alice:localhost",
        set_at=datetime(2026, 11, 13, tzinfo=UTC),
        data={"until": "2026-11-14T08:00:00"},
    )
    assert snooze_until(record) == datetime(2026, 11, 14, 8, tzinfo=UTC)
    assert snooze_until(None) is None
    assert snooze_until(record.model_copy(update={"data": {}})) is None
    assert snooze_until(record.model_copy(update={"data": {"until": "soon"}})) is None


@pytest.mark.asyncio
async def test_insufficient_power_is_a_permission_error() -> None:
    """Insufficient power raises the dedicated subclass of ThreadTagsError."""
    client = AsyncMock()
    client.user_id = "@mindroom_general:localhost"
    client.room_get_state_event.return_value = _power_levels_response(
        users={"@mindroom_general:localhost": 0},
    )

    with pytest.raises(ThreadTagsPermissionError):
        await _write_operation(client, "set")


@pytest.mark.asyncio
async def test_get_thread_tag_content_reads_one_state_event() -> None:
    """One tag is read with a single state-event request."""
    content = _tag_record_content(data={"until": "2026-11-14T08:00:00+00:00"})
    client = AsyncMock()
    client.room_get_state_event.return_value = nio.RoomGetStateEventResponse(
        content=content,
        event_type=THREAD_TAGS_EVENT_TYPE,
        state_key='["$root","snoozed"]',
        room_id="!room:localhost",
    )

    result = await get_thread_tag_content(client, "!room:localhost", "$root", "snoozed")

    assert result == content
    client.room_get_state_event.assert_awaited_once_with(
        "!room:localhost",
        THREAD_TAGS_EVENT_TYPE,
        '["$root","snoozed"]',
    )


@pytest.mark.asyncio
async def test_get_thread_tag_content_returns_none_when_absent() -> None:
    """M_NOT_FOUND and empty content both mean no tag."""
    client = AsyncMock()
    client.room_get_state_event.return_value = _thread_tags_state_error(message="nope", status_code="M_NOT_FOUND")
    assert await get_thread_tag_content(client, "!room:localhost", "$root", "snoozed") is None

    client.room_get_state_event.return_value = nio.RoomGetStateEventResponse(
        content={},
        event_type=THREAD_TAGS_EVENT_TYPE,
        state_key='["$root","snoozed"]',
        room_id="!room:localhost",
    )
    assert await get_thread_tag_content(client, "!room:localhost", "$root", "snoozed") is None


@pytest.mark.asyncio
async def test_get_thread_tag_content_raises_on_other_errors() -> None:
    """Any other error response is a ThreadTagsError."""
    client = AsyncMock()
    client.room_get_state_event.return_value = _thread_tags_state_error(message="boom", status_code="M_UNKNOWN")

    with pytest.raises(ThreadTagsError, match="boom"):
        await get_thread_tag_content(client, "!room:localhost", "$root", "snoozed")


@pytest.mark.asyncio
async def test_get_thread_tag_content_raises_on_a_server_error_body() -> None:
    """A non-404 answer fails the read, even one whose body says M_NOT_FOUND; only a 404 M_NOT_FOUND means unset."""
    answers = {
        '["$root","snoozed"]': (500, {"errcode": "M_UNKNOWN", "error": "boom"}),
        '["$proxy","snoozed"]': (503, {"errcode": "M_NOT_FOUND", "error": "upstream down"}),
        '["$gone","snoozed"]': (404, {"errcode": "M_NOT_FOUND", "error": "Event not found."}),
        '["$set","snoozed"]': (200, _tag_record_content()),
    }

    async def state_event(request: web.Request) -> web.Response:
        status, body = answers[request.match_info["state_key"]]
        return web.json_response(body, status=status)

    app = web.Application()
    app.router.add_get("/_matrix/client/{version}/rooms/{room_id}/state/{event_type}/{state_key}", state_event)
    async with TestServer(app) as server:
        client = MindRoomAsyncClient(str(server.make_url("")), "@bot:localhost")
        client.access_token = "token"  # noqa: S105
        try:
            with pytest.raises(ThreadTagsError, match="M_UNKNOWN boom"):
                await get_thread_tag_content(client, "!room:localhost", "$root", "snoozed")
            with pytest.raises(ThreadTagsError, match="upstream down"):
                await get_thread_tag_content(client, "!room:localhost", "$proxy", "snoozed")
            assert await get_thread_tag_content(client, "!room:localhost", "$gone", "snoozed") is None
            assert await get_thread_tag_content(client, "!room:localhost", "$set", "snoozed") == _tag_record_content()
        finally:
            await client.close()


_OVERFLOWING_UNTILS = ["9999-12-31T23:59:59-01:00", "0001-01-01T00:00:00+01:00"]


@pytest.mark.asyncio
@pytest.mark.parametrize("until", _OVERFLOWING_UNTILS)
async def test_snoozed_tag_whose_until_overflows_utc_is_dropped(until: str) -> None:
    """A wake time that cannot be expressed in UTC drops that tag, not the room's other tags."""
    client = AsyncMock()
    client.room_get_state.return_value = _thread_tags_room_state_response(
        _thread_tag_state_event("$thread-root:localhost", "resolved"),
        _thread_tag_state_event(
            "$thread-root:localhost",
            "snoozed",
            content=_tag_record_content(data={"until": until}),
        ),
    )

    state = await get_thread_tags(client, "!room:localhost", "$thread-root:localhost")
    listing = await list_tagged_threads(client, "!room:localhost")

    assert state is not None
    assert list(state.tags) == ["resolved"]
    assert list(listing.tag_state["$thread-root:localhost"].tags) == ["resolved"]


@pytest.mark.parametrize("until", _OVERFLOWING_UNTILS)
def test_snooze_until_is_none_when_until_overflows_utc(until: str) -> None:
    """The latest and earliest representable UTC times still parse; one step beyond them is invalid."""
    record = ThreadTagRecord(set_by="@alice:localhost", set_at=datetime(2026, 11, 13, tzinfo=UTC), data={})
    assert snooze_until(record.model_copy(update={"data": {"until": until}})) is None
    assert snooze_until(record.model_copy(update={"data": {"until": "9999-12-31T22:59:59-01:00"}})) == datetime(
        9999,
        12,
        31,
        23,
        59,
        59,
        tzinfo=UTC,
    )
    assert snooze_until(record.model_copy(update={"data": {"until": "0001-01-01T01:00:00+01:00"}})) == datetime(
        1,
        1,
        1,
        tzinfo=UTC,
    )


def _snoozed_events(until: str = "2026-11-14T08:00:00+00:00", note: str = "first") -> dict[str, dict[str, object]]:
    return {
        _thread_tag_state_key("$thread-root:localhost", "snoozed"): _tag_record_content(
            note=note,
            data={"until": until},
        ),
    }


def _snoozed_record(until: str = "2026-11-14T08:00:00+00:00", note: str = "first") -> ThreadTagRecord:
    return ThreadTagRecord.model_validate(_tag_record_content(note=note, data={"until": until}))


@pytest.mark.asyncio
async def test_remove_thread_tag_retry_keeps_a_different_record_written_after_the_removal() -> None:
    """A verification read that finds a new value for the tag keeps it instead of removing it again."""
    current_events = _snoozed_events()
    client = _tag_writer_client("@mindroom_general:localhost", current_events)
    put_state = client.room_put_state.side_effect

    async def put_then_replaced(**kwargs: object) -> object:
        response = await put_state(**kwargs)
        current_events.update(_snoozed_events(until="2026-11-15T08:00:00+00:00", note="second"))
        return response

    client.room_put_state.side_effect = put_then_replaced

    state = await remove_thread_tag(client, "!room:localhost", "$thread-root:localhost", "snoozed")

    assert client.room_put_state.await_count == 1
    assert state.tags["snoozed"].note == "second"
    assert current_events[_thread_tag_state_key("$thread-root:localhost", "snoozed")]["note"] == "second"


@pytest.mark.asyncio
async def test_remove_thread_tag_with_an_expected_record_leaves_a_different_one() -> None:
    """A conditional remove writes nothing when room state holds a different value for the tag."""
    current_events = _snoozed_events(until="2026-11-15T08:00:00+00:00", note="second")
    client = _tag_writer_client("@mindroom_general:localhost", current_events)

    state = await remove_thread_tag(
        client,
        "!room:localhost",
        "$thread-root:localhost",
        "snoozed",
        expected_record=_snoozed_record(),
    )

    client.room_put_state.assert_not_awaited()
    assert state.tags["snoozed"].note == "second"

    current_events.update(_snoozed_events())
    state = await remove_thread_tag(
        client,
        "!room:localhost",
        "$thread-root:localhost",
        "snoozed",
        expected_record=_snoozed_record(),
    )

    client.room_put_state.assert_awaited_once()
    assert "snoozed" not in state.tags


@pytest.mark.asyncio
async def test_remove_thread_tag_counts_an_accepted_removal_when_the_verification_read_fails() -> None:
    """Once Matrix accepted the removal, a failed verification read does not turn it into an error."""
    current_events = _snoozed_events()
    current_events[_thread_tag_state_key("$thread-root:localhost", "resolved")] = _tag_record_content()
    client = _tag_writer_client("@mindroom_general:localhost", current_events)
    get_state = client.room_get_state.side_effect
    reads = 0

    async def second_read_fails(room_id: str) -> object:
        nonlocal reads
        reads += 1
        if reads > 1:
            return nio.RoomGetStateError("boom")
        return await get_state(room_id)

    client.room_get_state.side_effect = second_read_fails

    state = await remove_thread_tag(client, "!room:localhost", "$thread-root:localhost", "snoozed")

    client.room_put_state.assert_awaited_once()
    assert list(state.tags) == ["resolved"]


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [TimeoutError("slow"), OSError("connection reset")])
async def test_remove_thread_tag_counts_an_accepted_removal_whatever_the_verification_read_raises(
    error: Exception,
) -> None:
    """A transport exception from the verification read after an accepted removal still counts as removed."""
    current_events = _snoozed_events()
    client = _tag_writer_client("@mindroom_general:localhost", current_events)
    get_state = client.room_get_state.side_effect
    reads = 0

    async def second_read_raises(room_id: str) -> object:
        nonlocal reads
        reads += 1
        if reads > 1:
            raise error
        return await get_state(room_id)

    client.room_get_state.side_effect = second_read_raises

    state = await remove_thread_tag(client, "!room:localhost", "$thread-root:localhost", "snoozed")

    client.room_put_state.assert_awaited_once()
    assert state.tags == {}


@pytest.mark.asyncio
async def test_remove_thread_tag_with_an_expected_record_returns_when_the_tag_is_already_gone() -> None:
    """A conditional remove of a tag someone already removed writes nothing and raises nothing."""
    current_events = {
        _thread_tag_state_key("$thread-root:localhost", "resolved"): _tag_record_content(),
    }
    client = _tag_writer_client("@mindroom_general:localhost", current_events)

    state = await remove_thread_tag(
        client,
        "!room:localhost",
        "$thread-root:localhost",
        "snoozed",
        expected_record=_snoozed_record(),
    )
    assert list(state.tags) == ["resolved"]

    current_events.clear()
    state = await remove_thread_tag(
        client,
        "!room:localhost",
        "$thread-root:localhost",
        "snoozed",
        expected_record=_snoozed_record(),
    )
    assert state.tags == {}
    client.room_put_state.assert_not_awaited()


@pytest.mark.asyncio
async def test_reopen_thread_if_resolved_fast_path_removal_and_concurrency() -> None:
    """Open/malformed threads short-circuit with zero writes; resolved threads remove with owner and expected_record."""
    thread_root = "$thread-root:localhost"
    resolved_key = _thread_tag_state_key(thread_root, "resolved")
    resolved_content = _tag_record_content(set_by="@alice:localhost")

    for state_event in (
        nio.RoomGetStateEventError("Not found", status_code="M_NOT_FOUND"),
        nio.RoomGetStateEventResponse(
            content={"malformed": True},
            event_type=THREAD_TAGS_EVENT_TYPE,
            state_key=resolved_key,
            room_id="!room:localhost",
        ),
    ):
        noop_client = _tag_writer_client("@mindroom_general:localhost", {})
        noop_client.room_get_state_event.return_value = state_event
        assert (
            await reopen_thread_if_resolved(
                noop_client,
                "!room:localhost",
                thread_root,
                requester_user_id="@alice:localhost",
            )
            is False
        )
        noop_client.room_get_state.assert_not_awaited()
        noop_client.room_put_state.assert_not_awaited()

    current_events = {
        resolved_key: resolved_content,
        _thread_tag_state_key(thread_root, "blocked"): _tag_record_content(set_by="@alice:localhost"),
    }
    client = _tag_writer_client("@mindroom_general:localhost", current_events)
    client.joined_members.return_value = _joined_members_response("@mindroom_general:localhost", "@alice:localhost")

    async def get_state_event(room_id: str, event_type: str, state_key: str = "") -> object:
        if event_type == THREAD_TAGS_EVENT_TYPE and state_key == resolved_key:
            return nio.RoomGetStateEventResponse(
                content=resolved_content,
                event_type=event_type,
                state_key=state_key,
                room_id=room_id,
            )
        if event_type == "m.room.power_levels":
            return _power_levels_response(users={"@mindroom_general:localhost": 50, "@alice:localhost": 50})
        return nio.RoomGetStateEventError("Not found", status_code="M_NOT_FOUND")

    client.room_get_state_event.side_effect = get_state_event
    assert (
        await reopen_thread_if_resolved(client, "!room:localhost", thread_root, requester_user_id="@alice:localhost")
        is True
    )
    client.room_put_state.assert_awaited_once()
    assert current_events[resolved_key] == {}
    assert _thread_tag_state_key(thread_root, "blocked") in current_events

    newer_content = {**resolved_content, "note": "re-resolved"}
    current_events[resolved_key] = newer_content
    client.room_put_state.reset_mock()
    assert (
        await reopen_thread_if_resolved(client, "!room:localhost", thread_root, requester_user_id="@alice:localhost")
        is False
    )
    client.room_put_state.assert_not_awaited()
    assert current_events[resolved_key] == newer_content
