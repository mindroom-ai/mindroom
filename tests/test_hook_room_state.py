"""Tests for hook room state querier/putter and HookContext.query/put_room_state."""

from __future__ import annotations

import os
from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock

import nio
import pytest

from mindroom.config.main import Config
from mindroom.config.models import ModelConfig
from mindroom.hooks.context import AgentLifecycleContext, HookBindings, HookContext
from mindroom.hooks.state import (
    _put_hook_room_state,
    _query_hook_room_state,
    build_hook_room_state_events_querier,
    build_hook_room_state_putter,
    build_hook_room_state_querier,
    build_hook_room_state_snapshot_querier,
    chain_hook_room_state_events_queriers,
    chain_hook_room_state_snapshot_queriers,
)
from mindroom.hooks.types import (
    EVENT_AGENT_STARTED,
    EVENT_MESSAGE_RECEIVED,
    HookRoomStatePutter,
    HookRoomStateQuerier,
    RoomStateEvent,
)
from mindroom.logging_config import get_logger
from mindroom.matrix.client_session import _RoomStateResponse
from tests.memory_test_support import memory_context
from tests.runtime_fixture_helpers import bind_runtime_paths, runtime_paths_for, test_runtime_paths

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.memory.contracts import MemoryCallContext


def _config(tmp_path: object) -> Config:
    runtime_paths = test_runtime_paths(tmp_path)
    return bind_runtime_paths(
        Config(models={"default": ModelConfig(provider="openai", id="test-model")}),
        runtime_paths,
    )


def _hook_context(
    tmp_path: object,
    *,
    room_state_querier: HookRoomStateQuerier | None = None,
    room_state_putter: HookRoomStatePutter | None = None,
) -> HookContext:
    config = _config(tmp_path)
    return HookContext(
        event_name=EVENT_MESSAGE_RECEIVED,
        plugin_name="test-plugin",
        settings={},
        config=config,
        runtime_paths=runtime_paths_for(config),
        logger=get_logger("tests.hook_room_state").bind(event_name=EVENT_MESSAGE_RECEIVED),
        correlation_id="corr-room-state",
        room_state_querier=room_state_querier,
        room_state_putter=room_state_putter,
    )


def _lifecycle_context(
    tmp_path: object,
    *,
    room_state_querier: HookRoomStateQuerier | None = None,
) -> AgentLifecycleContext:
    config = _config(tmp_path)
    return AgentLifecycleContext(
        event_name=EVENT_AGENT_STARTED,
        plugin_name="test-plugin",
        settings={},
        config=config,
        runtime_paths=runtime_paths_for(config),
        logger=get_logger("tests.hook_room_state").bind(event_name=EVENT_AGENT_STARTED),
        correlation_id="corr-lifecycle",
        entity_name="code",
        entity_type="agent",
        rooms=("!room1:localhost", "!room2:localhost"),
        matrix_user_id="@mindroom_code:localhost",
        room_state_querier=room_state_querier,
    )


# -- build_hook_room_state_querier tests --


@pytest.mark.asyncio
async def test_query_hook_room_state_helper_with_state_key_returns_content() -> None:
    """Low-level hook state query helper preserves single-event lookup semantics."""
    client = AsyncMock(spec=nio.AsyncClient)
    resp = MagicMock(spec=nio.RoomGetStateEventResponse)
    resp.content = {"tags": {"pending-restart": True}}
    client.room_get_state_event.return_value = resp

    result = await _query_hook_room_state(client, "!room:localhost", "com.mindroom.thread.tags", "$thread1")

    assert result == {"tags": {"pending-restart": True}}
    client.room_get_state_event.assert_awaited_once_with(
        "!room:localhost",
        "com.mindroom.thread.tags",
        "$thread1",
    )


@pytest.mark.asyncio
async def test_query_hook_room_state_helper_without_state_key_returns_filtered_dict() -> None:
    """Low-level hook state query helper preserves full-state filtering semantics."""
    client = AsyncMock(spec=nio.AsyncClient)
    resp = MagicMock(spec=nio.RoomGetStateResponse)
    resp.events = [
        {"type": "com.mindroom.thread.tags", "state_key": "$t1", "content": {"tags": {"pending": True}}},
        {"type": "m.room.name", "state_key": "", "content": {"name": "Lobby"}},
    ]
    client.room_get_state.return_value = resp

    result = await _query_hook_room_state(client, "!room:localhost", "com.mindroom.thread.tags", None)

    assert result == {"$t1": {"tags": {"pending": True}}}
    client.room_get_state.assert_awaited_once_with("!room:localhost")


@pytest.mark.asyncio
async def test_querier_with_state_key_returns_content() -> None:
    """Single state event lookup returns the event content."""
    client = AsyncMock(spec=nio.AsyncClient)
    resp = MagicMock(spec=nio.RoomGetStateEventResponse)
    resp.content = {"tags": {"pending-restart": True}}
    client.room_get_state_event.return_value = resp

    querier = build_hook_room_state_querier(client)
    result = await querier("!room:localhost", "com.mindroom.thread.tags", "$thread1")

    assert result == {"tags": {"pending-restart": True}}
    client.room_get_state_event.assert_awaited_once_with(
        "!room:localhost",
        "com.mindroom.thread.tags",
        "$thread1",
    )


@pytest.mark.asyncio
async def test_querier_with_state_key_error_returns_none() -> None:
    """State event lookup returns None on Matrix error responses."""
    client = AsyncMock(spec=nio.AsyncClient)
    client.room_get_state_event.return_value = nio.RoomGetStateEventError(message="not found")

    querier = build_hook_room_state_querier(client)
    result = await querier("!room:localhost", "com.mindroom.thread.tags", "$thread1")

    assert result is None


@pytest.mark.asyncio
async def test_querier_without_state_key_returns_filtered_dict() -> None:
    """Querying without state_key returns {state_key: content} for matching events."""
    client = AsyncMock(spec=nio.AsyncClient)
    resp = MagicMock(spec=nio.RoomGetStateResponse)
    resp.events = [
        {"type": "com.mindroom.thread.tags", "state_key": "$t1", "content": {"tags": {"pending-restart": True}}},
        {"type": "com.mindroom.thread.tags", "state_key": "$t2", "content": {"tags": {"wip": True}}},
        {"type": "m.room.name", "state_key": "", "content": {"name": "Lobby"}},
    ]
    client.room_get_state.return_value = resp

    querier = build_hook_room_state_querier(client)
    result = await querier("!room:localhost", "com.mindroom.thread.tags", None)

    assert result == {
        "$t1": {"tags": {"pending-restart": True}},
        "$t2": {"tags": {"wip": True}},
    }
    client.room_get_state.assert_awaited_once_with("!room:localhost")


@pytest.mark.asyncio
async def test_querier_without_state_key_error_returns_none() -> None:
    """Full state query returns None on Matrix error responses."""
    client = AsyncMock(spec=nio.AsyncClient)
    client.room_get_state.return_value = nio.RoomGetStateError(message="forbidden")

    querier = build_hook_room_state_querier(client)
    result = await querier("!room:localhost", "com.mindroom.thread.tags", None)

    assert result is None


@pytest.mark.asyncio
async def test_querier_without_state_key_no_matches_returns_empty() -> None:
    """Full state query with no matching event type returns empty dict."""
    client = AsyncMock(spec=nio.AsyncClient)
    resp = MagicMock(spec=nio.RoomGetStateResponse)
    resp.events = [
        {"type": "m.room.name", "state_key": "", "content": {"name": "Lobby"}},
    ]
    client.room_get_state.return_value = resp

    querier = build_hook_room_state_querier(client)
    result = await querier("!room:localhost", "com.mindroom.thread.tags", None)

    assert result == {}


@pytest.mark.asyncio
async def test_querier_propagates_transport_exception() -> None:
    """Transport exceptions should propagate instead of being converted to None."""
    client = AsyncMock(spec=nio.AsyncClient)
    client.room_get_state_event.side_effect = RuntimeError("boom")

    querier = build_hook_room_state_querier(client)

    with pytest.raises(RuntimeError, match="boom"):
        await querier("!room:localhost", "com.mindroom.thread.tags", "$thread1")


@pytest.mark.asyncio
async def test_room_state_events_read_sender_from_event_not_content() -> None:
    """Return only valid events, keeping the homeserver's sender and normalizing optional metadata."""
    client = AsyncMock(spec=nio.AsyncClient)
    room_id, event_type = "!room:localhost", "com.example.resume"
    content = {"sender": "@forged:localhost", "event_id": "$forged"}
    event = {
        "type": event_type,
        "state_key": "$thread",
        "sender": "@alice:localhost",
        "content": content,
        "event_id": "$state",
        "origin_server_ts": 123,
    }
    client.room_get_state.return_value = nio.RoomGetStateResponse(
        [
            event,
            {**event, "state_key": "", "event_id": 42, "origin_server_ts": True},
            {**event, "type": "m.room.name"},
            {**event, "state_key": None},
            {**event, "sender": None},
            {**event, "content": []},
            None,
        ],
        room_id,
    )

    assert await build_hook_room_state_events_querier(client)(room_id, event_type) == {
        "$thread": RoomStateEvent(event_type, "$thread", "@alice:localhost", content, "$state", 123),
        "": RoomStateEvent(event_type, "", "@alice:localhost", content),
    }
    client.room_get_state.assert_awaited_once_with(room_id)


@pytest.mark.asyncio
async def test_room_state_events_context_falls_back_only_when_unreadable(tmp_path: Path) -> None:
    """A successful empty read is final; an error retries with the fallback client."""
    room_id, event_type = "!room:localhost", "com.example.resume"
    own, steward = (AsyncMock(spec=nio.AsyncClient) for _ in range(2))
    own.room_get_state.side_effect = [nio.RoomGetStateResponse([], room_id), nio.RoomGetStateError("forbidden")]
    steward.room_get_state.return_value = nio.RoomGetStateResponse(
        [{"type": event_type, "state_key": "$thread", "sender": "@alice:localhost", "content": {}}],
        room_id,
    )
    bindings = HookBindings(
        room_state_events_querier=chain_hook_room_state_events_queriers(
            own,
            build_hook_room_state_events_querier(steward),
        ),
    )
    config = _config(tmp_path)
    context = HookContext(
        **bindings.context_kwargs(
            EVENT_AGENT_STARTED,
            config=config,
            runtime_paths=runtime_paths_for(config),
            correlation_id="state-events",
        ),
    )

    assert await context.query_room_state_events(room_id, event_type) == {}
    steward.room_get_state.assert_not_awaited()
    assert await context.query_room_state_events(room_id, event_type) == {
        "$thread": RoomStateEvent(event_type, "$thread", "@alice:localhost", {}),
    }
    steward.room_get_state.assert_awaited_once_with(room_id)


@pytest.fixture(params=["hook", "memory"])
def snapshot_context(request: pytest.FixtureRequest, tmp_path: Path) -> HookContext | MemoryCallContext:
    """Both plugin interfaces must distinguish absent, unreadable and empty state."""
    if request.param == "hook":
        return _hook_context(tmp_path)
    return memory_context(_config(tmp_path), "general", "search")


_STATE = {"type": "a", "state_key": "", "sender": "@alice:localhost", "content": {"name": "A"}}


@pytest.mark.asyncio
async def test_snapshot_groups_one_read_by_type_and_key(snapshot_context: HookContext | MemoryCallContext) -> None:
    """Missing types stay present and identical keys across different types are unambiguous."""
    room = "!room:localhost"
    client = AsyncMock(spec=nio.AsyncClient)
    client.room_get_state.return_value = nio.RoomGetStateResponse(
        [
            {**_STATE, "event_id": "$a", "origin_server_ts": 0},
            {**_STATE, "type": "b", "event_id": None, "origin_server_ts": None},
            {"type": "ignored"},
        ],
        room,
    )
    ctx = replace(snapshot_context, room_state_snapshot_querier=build_hook_room_state_snapshot_querier(client))
    result = await ctx.query_room_state_snapshot(room, ["b", "missing", "a", "b"])
    assert result == {
        "b": {"": RoomStateEvent("b", "", "@alice:localhost", {"name": "A"})},
        "missing": {},
        "a": {"": RoomStateEvent("a", "", "@alice:localhost", {"name": "A"}, "$a", 0)},
    }
    assert list(result) == ["b", "missing", "a"]
    client.room_get_state.assert_awaited_once_with(room)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "events",
    [
        {},
        None,
        [_STATE, None],
        [_STATE, {}],
        [_STATE, {"type": 42}],
        [_STATE, {**_STATE, "type": "b", "state_key": 1}],
        [_STATE, {**_STATE, "type": "b", "sender": None}],
        [_STATE, {**_STATE, "type": "b", "content": []}],
        [_STATE, {**_STATE, "type": "b", "event_id": 42}],
        [_STATE, {**_STATE, "type": "b", "origin_server_ts": 0.5}],
        [_STATE, {**_STATE, "type": "b", "origin_server_ts": True}],
        [_STATE, _STATE],
    ],
)
async def test_snapshot_rejects_entire_malformed_read(events: object) -> None:
    """Neither malformed envelopes nor ambiguous requested events can look like usable partial state."""
    client = AsyncMock(spec=nio.AsyncClient)
    client.room_get_state.return_value = MagicMock(spec=nio.RoomGetStateResponse, events=events)
    assert await build_hook_room_state_snapshot_querier(client)("!room:localhost", ("a", "b")) is None
    client.room_get_state.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("dropped", [None, {}, {"type": 42}, {"type": "a"}, {"type": "b"}])
async def test_snapshot_retries_when_client_dropped_potentially_requested_events(dropped: object) -> None:
    """Client-side filtering must not turn a partial read into a successful snapshot."""
    room, types = "!room:localhost", ("a", "b")
    client, steward = (AsyncMock(spec=nio.AsyncClient) for _ in range(2))
    valid = {**_STATE, "event_id": "$a", "origin_server_ts": 1}
    client.room_get_state.return_value = _RoomStateResponse.from_dict([valid, dropped], room)
    steward.room_get_state.return_value = _RoomStateResponse.from_dict([], room)
    assert await build_hook_room_state_snapshot_querier(client)(room, types) is None
    query = chain_hook_room_state_snapshot_queriers(client, build_hook_room_state_snapshot_querier(steward))
    assert await query(room, types) == {"a": {}, "b": {}}
    client.room_get_state.return_value = _RoomStateResponse.from_dict([valid, {"type": "ignored"}], room)
    assert await query(room, types) == {
        "a": {"": RoomStateEvent("a", "", "@alice:localhost", {"name": "A"}, "$a", 1)},
        "b": {},
    }
    steward.room_get_state.assert_awaited_once_with(room)


@pytest.mark.asyncio
async def test_snapshot_unavailable_and_whole_read_fallback(snapshot_context: HookContext | MemoryCallContext) -> None:
    """A successful empty read and a transport exception never consult the fallback."""
    room = "!room:localhost"
    types = ["a", "b"]
    assert await snapshot_context.query_room_state_snapshot(room, types) is None
    client = AsyncMock(spec=nio.AsyncClient)
    error = nio.RoomGetStateError("forbidden")
    client.room_get_state.side_effect = [error, nio.RoomGetStateResponse([], room), OSError("transport"), error]
    ctx = replace(snapshot_context, room_state_snapshot_querier=build_hook_room_state_snapshot_querier(client))
    assert await ctx.query_room_state_snapshot(room, types) is None
    fallback = AsyncMock(return_value={"a": {"": RoomStateEvent("a", "", "@alice:localhost", {"name": "A"})}, "b": {}})
    ctx = replace(ctx, room_state_snapshot_querier=chain_hook_room_state_snapshot_queriers(client, fallback))
    assert await ctx.query_room_state_snapshot(room, types) == {"a": {}, "b": {}}
    with pytest.raises(OSError, match="transport"):
        await ctx.query_room_state_snapshot(room, types)
    fallback.assert_not_awaited()
    assert await ctx.query_room_state_snapshot(room, types) == fallback.return_value
    fallback.assert_awaited_once_with(room, tuple(types))


@pytest.mark.asyncio
async def test_room_state_events_context_returns_none_without_querier(tmp_path: Path) -> None:
    """An unbound context has no authenticated room state to report."""
    ctx = _hook_context(tmp_path)
    ctx.logger = MagicMock()

    assert await ctx.query_room_state_events("!room:localhost", "com.example.resume") is None
    ctx.logger.warning.assert_called_once_with("No room state events querier available")


# -- HookContext.query_room_state tests --


@pytest.mark.asyncio
async def test_hook_context_query_room_state_without_querier_returns_none(tmp_path: object) -> None:
    """query_room_state logs a warning and returns None when no querier is bound."""
    ctx = _hook_context(tmp_path)
    ctx.logger = MagicMock()

    result = await ctx.query_room_state("!room:localhost", "com.mindroom.thread.tags")

    assert result is None
    ctx.logger.warning.assert_called_once_with("No room state querier available")


@pytest.mark.asyncio
async def test_hook_context_query_room_state_delegates_to_querier(tmp_path: object) -> None:
    """query_room_state forwards call to bound querier."""
    querier: AsyncMock = AsyncMock(return_value={"$t1": {"tags": {"pending-restart": True}}})
    ctx = _hook_context(tmp_path, room_state_querier=querier)

    result = await ctx.query_room_state("!room:localhost", "com.mindroom.thread.tags")

    assert result == {"$t1": {"tags": {"pending-restart": True}}}
    querier.assert_awaited_once_with("!room:localhost", "com.mindroom.thread.tags", None)


@pytest.mark.asyncio
async def test_hook_context_query_room_state_with_state_key(tmp_path: object) -> None:
    """query_room_state passes state_key through to querier."""
    querier: AsyncMock = AsyncMock(return_value={"tags": {"pending-restart": True}})
    ctx = _hook_context(tmp_path, room_state_querier=querier)

    result = await ctx.query_room_state("!room:localhost", "com.mindroom.thread.tags", "$thread1")

    assert result == {"tags": {"pending-restart": True}}
    querier.assert_awaited_once_with("!room:localhost", "com.mindroom.thread.tags", "$thread1")


def test_hook_context_state_root_rejects_invalid_plugin_name(tmp_path: Path) -> None:
    """state_root should reject invalid plugin names instead of escaping plugin storage."""
    config = _config(tmp_path)
    ctx = HookContext(
        event_name=EVENT_MESSAGE_RECEIVED,
        plugin_name="../../escaped",
        settings={},
        config=config,
        runtime_paths=runtime_paths_for(config),
        logger=get_logger("tests.hook_room_state").bind(event_name=EVENT_MESSAGE_RECEIVED),
        correlation_id="corr-room-state",
    )

    with pytest.raises(ValueError, match="Invalid plugin name"):
        _ = ctx.state_root


def test_hook_context_state_root_is_private_under_a_permissive_umask(tmp_path: Path) -> None:
    """A hook-only plugin's state directory is made at mode 0700, as a plugin context's is."""
    ctx = _hook_context(tmp_path)

    previous_umask = os.umask(0o022)
    try:
        state_root = ctx.state_root
    finally:
        os.umask(previous_umask)

    assert state_root == ctx.runtime_paths.storage_root / "plugins" / "test-plugin"
    assert state_root.stat().st_mode & 0o777 == 0o700


# -- AgentLifecycleContext inherits room_state_querier --


@pytest.mark.asyncio
async def test_lifecycle_context_has_room_state_querier(tmp_path: object) -> None:
    """AgentLifecycleContext should accept and expose room_state_querier."""
    querier: AsyncMock = AsyncMock(return_value=None)
    ctx = _lifecycle_context(tmp_path, room_state_querier=querier)

    assert ctx.room_state_querier is querier


@pytest.mark.asyncio
async def test_lifecycle_context_query_room_state_delegates(tmp_path: object) -> None:
    """AgentLifecycleContext.query_room_state should use the bound querier."""
    querier: AsyncMock = AsyncMock(return_value={"$t1": {"tags": {}}})
    ctx = _lifecycle_context(tmp_path, room_state_querier=querier)

    result = await ctx.query_room_state("!room1:localhost", "com.mindroom.thread.tags")

    assert result == {"$t1": {"tags": {}}}
    querier.assert_awaited_once_with("!room1:localhost", "com.mindroom.thread.tags", None)


# -- build_hook_room_state_putter tests --


@pytest.mark.asyncio
async def test_put_hook_room_state_helper_returns_false_on_matrix_error() -> None:
    """Low-level hook state put helper preserves Matrix-error handling."""
    client = AsyncMock(spec=nio.AsyncClient)
    client.room_put_state.return_value = nio.RoomPutStateError(message="forbidden")

    result = await _put_hook_room_state(client, "!room:localhost", "com.mindroom.thread.tags", "$thread1", {})

    assert result is False
    client.room_put_state.assert_awaited_once_with(
        "!room:localhost",
        "com.mindroom.thread.tags",
        {},
        state_key="$thread1",
    )


@pytest.mark.asyncio
async def test_putter_success_returns_true() -> None:
    """Successful room_put_state returns True."""
    client = AsyncMock(spec=nio.AsyncClient)
    resp = MagicMock(spec=nio.RoomPutStateResponse)
    client.room_put_state.return_value = resp

    putter = build_hook_room_state_putter(client)
    result = await putter("!room:localhost", "com.mindroom.thread.tags", "$thread1", {"tags": {}})

    assert result is True
    client.room_put_state.assert_awaited_once_with(
        "!room:localhost",
        "com.mindroom.thread.tags",
        {"tags": {}},
        state_key="$thread1",
    )


@pytest.mark.asyncio
async def test_putter_error_returns_false() -> None:
    """Matrix error responses from room_put_state return False."""
    client = AsyncMock(spec=nio.AsyncClient)
    client.room_put_state.return_value = nio.RoomPutStateError(message="forbidden")

    putter = build_hook_room_state_putter(client)
    result = await putter("!room:localhost", "com.mindroom.thread.tags", "$thread1", {"tags": {}})

    assert result is False


@pytest.mark.asyncio
async def test_putter_propagates_transport_exception() -> None:
    """Transport exceptions should propagate instead of being converted to False."""
    client = AsyncMock(spec=nio.AsyncClient)
    client.room_put_state.side_effect = RuntimeError("boom")

    putter = build_hook_room_state_putter(client)

    with pytest.raises(RuntimeError, match="boom"):
        await putter("!room:localhost", "com.mindroom.thread.tags", "$thread1", {"tags": {}})


# -- HookContext.put_room_state tests --


@pytest.mark.asyncio
async def test_hook_context_put_room_state_without_putter_returns_false(tmp_path: object) -> None:
    """put_room_state logs a warning and returns False when no putter is bound."""
    ctx = _hook_context(tmp_path)
    ctx.logger = MagicMock()

    result = await ctx.put_room_state("!room:localhost", "com.mindroom.thread.tags", "$t1", {"tags": {}})

    assert result is False
    ctx.logger.warning.assert_called_once_with("No room state putter available")


@pytest.mark.asyncio
async def test_hook_context_put_room_state_delegates_to_putter(tmp_path: object) -> None:
    """put_room_state forwards call to bound putter."""
    putter: AsyncMock = AsyncMock(return_value=True)
    ctx = _hook_context(tmp_path, room_state_putter=putter)

    result = await ctx.put_room_state("!room:localhost", "com.mindroom.thread.tags", "$t1", {"tags": {"wip": True}})

    assert result is True
    putter.assert_awaited_once_with("!room:localhost", "com.mindroom.thread.tags", "$t1", {"tags": {"wip": True}})
