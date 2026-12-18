"""Full and targeted reads of remote Matrix room state."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock
from urllib.parse import quote

import aiohttp
import nio
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from mindroom.hooks.state import (
    build_hook_room_state_events_querier,
    build_hook_room_state_querier,
    build_hook_room_state_snapshot_querier,
)
from mindroom.matrix.client_session import MindRoomAsyncClient
from mindroom.matrix.history_visibility import read_authorization_room_state
from mindroom.matrix.room_reconciliation import read_room_member_joined
from mindroom.matrix.server_features import STRICT_FILTERED_STATE_FEATURE
from mindroom.matrix_filtered_state import read_filtered_room_state

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable

    type _Route = Callable[[web.Request], Awaitable[web.Response]]

_ROOM = "!room:localhost"
_TYPES_JSON = '["m.room.create","m.room.encryption","m.room.history_visibility","m.room.tombstone","m.room.member"]'


@asynccontextmanager
async def authorization_state_client(
    versions: _Route,
    state: _Route,
    *,
    joined: _Route | None = None,
    event: _Route | None = None,
    send: _Route | None = None,
    user_id: str = "@bot:localhost",
    config: nio.AsyncClientConfig | None = None,
) -> AsyncIterator[MindRoomAsyncClient]:
    """Serve authorization-state scenarios over HTTP using the real client."""
    app = web.Application()
    app.router.add_get("/_matrix/client/versions", versions)
    app.router.add_get("/_matrix/client/v3/rooms/{room_id}/state", state)
    if joined is not None:
        app.router.add_get("/_matrix/client/v3/rooms/{room_id}/joined_members", joined)
    if event is not None:
        app.router.add_get("/_matrix/client/v3/rooms/{room_id}/event/{event_id}", event)
    if send is not None:
        app.router.add_put("/_matrix/client/v3/rooms/{room_id}/send/{event_type}/{tx_id}", send)
    async with TestServer(app) as server:
        client = MindRoomAsyncClient(str(server.make_url("")), user_id, config=config)
        client.user_id = user_id
        client.access_token = "token"  # noqa: S105
        try:
            yield client
        finally:
            await client.close()


def _state_event(state_key: str) -> dict[str, object]:
    return {
        "type": "com.example.tag",
        "state_key": state_key,
        "sender": "@user:localhost",
        "event_id": f"$event-{state_key}",
        "origin_server_ts": 1,
        "content": {"value": state_key},
    }


def _without(field: str) -> dict[str, object]:
    event = _state_event(field)
    del event[field]
    return event


_CREATE = {**_state_event(""), "type": "m.room.create", "content": {}}


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_strict_filtered_state_discovery")
@pytest.mark.parametrize(
    ("features", "strict"),
    [
        ({"io.mindroom.strict_filtered_state.v1": True}, True),
        ({"io.mindroom.types": True}, False),
        ({"io.mindroom.types": True, "io.mindroom.strict_filtered_state.v1": False}, False),
        ({"io.mindroom.types": True, "io.mindroom.strict_filtered_state.v1": 1}, False),
    ],
)
async def test_authorization_state_wire_filter_and_fresh_snapshots(
    features: dict[str, object],
    *,
    strict: bool,
) -> None:
    """The strict flag switches the wire query, not credentials or state freshness."""
    queries: list[str] = []
    versions_requests = 0

    async def versions(request: web.Request) -> web.Response:
        nonlocal versions_requests
        versions_requests += 1
        assert "Authorization" not in request.headers
        return web.json_response({"unstable_features": features})

    async def state(request: web.Request) -> web.Response:
        queries.append(request.rel_url.raw_query_string)
        assert request.match_info["room_id"] == _ROOM
        assert request.headers["Authorization"] == "Bearer token"
        assert dict(request.query) == ({"io.mindroom.types": _TYPES_JSON} if strict else {})
        return web.json_response([{**_CREATE, "origin_server_ts": len(queries)}])

    async with authorization_state_client(versions, state) as client:
        access_token, client.access_token = client.access_token, ""
        with pytest.raises(nio.LocalProtocolError):
            await client.room_get_authorization_state(_ROOM)
        assert (versions_requests, queries) == (0, [])
        client.access_token = access_token
        for timestamp in (1, 2):
            response = await read_authorization_room_state(client, _ROOM)
            assert isinstance(response, nio.RoomGetStateResponse)
            assert response.events == [{**_CREATE, "origin_server_ts": timestamp}]

    assert versions_requests == 1
    # aiohttp leaves commas unescaped when canonicalizing the percent-encoded query from nio.
    assert queries == [f"io.mindroom.types={quote(_TYPES_JSON, safe=',')}" if strict else ""] * 2


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_strict_filtered_state_discovery")
@pytest.mark.parametrize("requested_create", [False, True])
async def test_filtered_state_deduplicates_types_and_uses_create_as_a_witness(*, requested_create: bool) -> None:
    """Send exact types in caller order and only expose creation state when requested."""
    queries: list[list[str]] = []
    tag = _state_event("tag")

    async def versions(_request: web.Request) -> web.Response:
        return web.json_response({"unstable_features": {STRICT_FILTERED_STATE_FEATURE: True}})

    async def state(request: web.Request) -> web.Response:
        queries.append(json.loads(request.query["io.mindroom.types"]))
        return web.json_response([_CREATE, tag])

    other_types = ("com.example.tag", "m.room.name", "com.example.tag")
    requested = ("m.room.create", *other_types, "m.room.create") if requested_create else other_types
    async with authorization_state_client(versions, state) as client:
        response = await read_filtered_room_state(client, _ROOM, requested)

    assert isinstance(response, nio.RoomGetStateResponse)
    assert response.room_id == _ROOM
    assert isinstance(response.transport_response, aiohttp.ClientResponse)
    assert response.events == ([_CREATE, tag] if requested_create else [tag])
    assert queries == (
        [["m.room.create", "com.example.tag", "m.room.name"]]
        if requested_create
        else [["com.example.tag", "m.room.name", "m.room.create"]]
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_strict_filtered_state_discovery")
async def test_invalid_create_predecessor_only_rejects_strict_authorization_reads() -> None:
    """Malformed upgrade metadata does not invalidate an unrelated exact-type read."""
    create = {**_CREATE, "content": {"predecessor": []}}
    tag = _state_event("tag")
    queries: list[dict[str, str]] = []

    async def versions(_request: web.Request) -> web.Response:
        return web.json_response({"unstable_features": {STRICT_FILTERED_STATE_FEATURE: True}})

    async def state(request: web.Request) -> web.Response:
        queries.append(dict(request.query))
        wire_types = json.loads(request.query["io.mindroom.types"])
        return web.json_response([event for event in (create, tag) if event["type"] in wire_types])

    async with authorization_state_client(versions, state) as client:
        response = await read_filtered_room_state(client, _ROOM, ("com.example.tag",))
        assert isinstance(response, nio.RoomGetStateResponse)
        assert response.events == [tag]
        for error in (
            await read_authorization_room_state(client, _ROOM),
            await client.room_get_authorization_state(_ROOM),
        ):
            assert isinstance(error, nio.RoomGetStateError)
            assert error.message == "Invalid strict filtered state: invalid history state"
            assert (error.room_id, error.http_status) == (_ROOM, 200)
            assert isinstance(error.transport_response, aiohttp.ClientResponse)

    assert queries == [
        {"io.mindroom.types": '["com.example.tag","m.room.create"]'},
        {"io.mindroom.types": _TYPES_JSON},
        {"io.mindroom.types": _TYPES_JSON},
    ]


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_strict_filtered_state_discovery")
@pytest.mark.parametrize("event_types", [(), ("",), ("*",), ("m.room.member", "com.example.*"), ("", [])])
async def test_filtered_state_checks_types_before_discovery(event_types: tuple[str, ...]) -> None:
    """Empty and pattern-like requests stay unfiltered; non-string types raise before any request."""
    versions = AsyncMock(side_effect=AssertionError("must not probe capabilities"))

    async def state(request: web.Request) -> web.Response:
        assert not request.query
        return web.json_response([_CREATE])

    async with authorization_state_client(versions, state) as client:
        if any(not isinstance(event_type, str) for event_type in event_types):
            with pytest.raises(TypeError, match="must be strings"):
                await client.room_get_filtered_state(_ROOM, event_types)
        else:
            response = await client.room_get_filtered_state(_ROOM, event_types)
            assert isinstance(response, nio.RoomGetStateResponse)
            assert response.events == [_CREATE]
    versions.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_strict_filtered_state_discovery")
async def test_hook_state_queries_send_only_the_types_the_hook_reads() -> None:
    """Content, event and snapshot hook readers all filter, except an empty snapshot request."""
    queries: list[list[str] | None] = []
    tag = _state_event("tag")

    async def versions(_request: web.Request) -> web.Response:
        return web.json_response({"unstable_features": {STRICT_FILTERED_STATE_FEATURE: True}})

    async def state(request: web.Request) -> web.Response:
        wire = request.query.get("io.mindroom.types")
        queries.append(None if wire is None else json.loads(wire))
        return web.json_response([_CREATE, tag])

    async with authorization_state_client(versions, state) as client:
        kind = "com.example.tag"
        assert await build_hook_room_state_querier(client)(_ROOM, kind, None) == {"tag": {"value": "tag"}}
        events = await build_hook_room_state_events_querier(client)(_ROOM, kind)
        assert events is not None
        assert events["tag"].event_id == "$event-tag"
        snapshot = build_hook_room_state_snapshot_querier(client)
        assert await snapshot(_ROOM, (kind, "m.room.name")) == {kind: events, "m.room.name": {}}
        assert await snapshot(_ROOM, ()) == {}

    assert queries == [
        [kind, "m.room.create"],
        [kind, "m.room.create"],
        [kind, "m.room.name", "m.room.create"],
        None,
    ]


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_strict_filtered_state_discovery")
@pytest.mark.parametrize(
    ("status", "body", "with_custom_headers"),
    [
        pytest.param(500, {"errcode": "M_UNKNOWN", "error": "Unavailable"}, True, id="server-error"),
        pytest.param(500, [_CREATE], True, id="array-with-server-error"),
        pytest.param(403, {"errcode": "M_FORBIDDEN", "error": "Forbidden"}, True, id="forbidden"),
        pytest.param(400, {"errcode": "M_INVALID_PARAM", "error": "Bad filter"}, True, id="bad-filter"),
        pytest.param(302, [_CREATE], True, id="redirect-with-custom-headers"),
        pytest.param(302, [_CREATE], False, id="redirect-without-custom-headers"),
        pytest.param(302, {"errcode": "M_FORBIDDEN"}, True, id="redirect-with-error-body"),
        pytest.param(200, None, True, id="malformed-json"),
        pytest.param(200, {"events": [_CREATE]}, True, id="non-array"),
        pytest.param(200, [{**_CREATE, "room_id": "!other:localhost"}], True, id="wrong-event-room"),
        pytest.param(200, [], True, id="missing-create"),
        pytest.param(200, [{**_CREATE, "state_key": "other"}], True, id="missing-empty-key-create"),
        pytest.param(200, [_CREATE, _state_event("unexpected")], True, id="unexpected-event-type"),
        pytest.param(200, [_CREATE, _without("type")], True, id="untyped-drop"),
        pytest.param(200, [_CREATE, _without("event_id")], True, id="typed-drop"),
        pytest.param(200, [_CREATE, {**_without("event_id"), "type": "m.room.encryption"}], True, id="encryption-drop"),
        pytest.param(200, [_CREATE, {**_CREATE, "type": "m.room.history_visibility"}], True, id="invalid-visibility"),
        pytest.param(None, None, True, id="disconnected"),
    ],
)
async def test_strict_state_failure_does_not_retry_full_state_or_downgrade(
    status: int | None,
    body: object,
    *,
    with_custom_headers: bool,
) -> None:
    """A failed strict read denies the caller and the next read still uses strict state."""
    queries: list[dict[str, str]] = []
    versions_requests = 0
    recovered = False

    async def versions(_request: web.Request) -> web.Response:
        nonlocal versions_requests
        versions_requests += 1
        return web.json_response({"unstable_features": {STRICT_FILTERED_STATE_FEATURE: True}})

    async def state(request: web.Request) -> web.Response:
        queries.append(dict(request.query))
        assert request.headers.get("X-Client") == ("test" if with_custom_headers else None)
        if recovered or "io.mindroom.types" not in request.query:
            return web.json_response([_CREATE])
        if status is None:
            assert request.transport is not None
            request.transport.abort()
            return web.Response()
        if body is None:
            return web.Response(text="[malformed", status=status, content_type="application/json")
        return web.json_response(body, status=status, headers={"Location": request.path} if status == 302 else None)

    # Exercise redirect rejection whether MindRoom or aiohttp would otherwise follow the redirect.
    config = nio.AsyncClientConfig(custom_headers={"X-Client": "test"} if with_custom_headers else None, max_timeouts=0)
    async with authorization_state_client(versions, state, config=config) as client:
        if status is None:
            with pytest.raises(aiohttp.ClientConnectionError):
                await client.room_get_authorization_state(_ROOM)
        else:
            failed = await client.room_get_authorization_state(_ROOM)
            assert isinstance(failed, nio.RoomGetStateError)
            assert failed.room_id == _ROOM
            assert failed.http_status == status
            if status in {200, 302}:
                assert failed.status_code == "M_UNKNOWN"
            assert isinstance(failed.transport_response, aiohttp.ClientResponse)
        recovered = True
        assert isinstance(await client.room_get_authorization_state(_ROOM), nio.RoomGetStateResponse)

    assert versions_requests == 1
    if status == 302:
        assert {} not in queries  # The redirect target is the same state endpoint without a query.
    # aiohttp may retry a disconnected GET on a stale keepalive connection.
    assert len(queries) in ({2, 3} if status is None else {2})
    assert all(query == {"io.mindroom.types": _TYPES_JSON} for query in queries)


@pytest.mark.asyncio
async def test_room_state_drops_malformed_events_and_answers_bad_bodies_with_errors() -> None:
    """Well-formed events pass, entries missing a required field are dropped, and a non-list body is an error."""
    good = _state_event("good")
    malformed = [
        "not an event",
        _without("type"),
        _without("state_key"),
        _without("sender"),
        _without("event_id"),
        {**_state_event("time"), "origin_server_ts": "1"},
        {**_state_event("key"), "state_key": 7},
    ]
    bodies: dict[str, tuple[int, object]] = {
        "!ok:localhost": (200, [good, *malformed]),
        "!denied:localhost": (403, {"errcode": "M_FORBIDDEN", "error": "You are not in this room."}),
        "!odd:localhost": (200, {"events": [good]}),
    }

    async def room_state(request: web.Request) -> web.Response:
        status, body = bodies[request.match_info["room_id"]]
        return web.json_response(body, status=status)

    app = web.Application()
    app.router.add_get("/_matrix/client/{version}/rooms/{room_id}/state", room_state)
    async with TestServer(app) as server:
        client = MindRoomAsyncClient(str(server.make_url("")), "@bot:localhost")
        try:
            with pytest.raises(nio.LocalProtocolError):
                await client.room_get_state("!ok:localhost")
            client.access_token = "token"  # noqa: S105
            ok = await client.room_get_state("!ok:localhost")
            denied = await client.room_get_state("!denied:localhost")
            odd = await client.room_get_state("!odd:localhost")
        finally:
            await client.close()

    assert isinstance(ok, nio.RoomGetStateResponse)
    assert (ok.room_id, ok.events) == ("!ok:localhost", [good])
    assert isinstance(denied, nio.RoomGetStateError)
    assert denied.status_code == "M_FORBIDDEN"
    assert isinstance(odd, nio.RoomGetStateError)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("content", "expected"),
    [
        pytest.param(None, None, id="html"),
        pytest.param({}, None, id="missing"),
        pytest.param({"membership": ["join"]}, None, id="not-a-string"),
        pytest.param({"membership": ""}, None, id="empty"),
        pytest.param({"membership": "unknown"}, None, id="unknown"),
        *[pytest.param({"membership": value}, False, id=value) for value in ("leave", "ban", "invite", "knock")],
    ],
)
async def test_room_membership_reads(content: dict[str, object] | None, expected: bool | None) -> None:
    """Only valid non-join membership allows checking the alias."""
    owner, alias = "@owner:localhost", "@alias:localhost"
    queried: list[str] = []

    async def member_state(request: web.Request) -> web.Response:
        user_id = request.match_info["user_id"]
        queried.append(user_id)
        if user_id == alias:
            return web.json_response({"membership": "leave"})
        if content is None:
            return web.Response(text="<html>Maintenance</html>", content_type="text/html")
        return web.json_response(content)

    app = web.Application()
    app.router.add_get("/_matrix/client/{version}/rooms/{room_id}/state/m.room.member/{user_id}", member_state)
    async with TestServer(app) as server:
        client = MindRoomAsyncClient(str(server.make_url("")), "@bot:localhost")
        try:
            client.access_token = "token"  # noqa: S105
            assert await read_room_member_joined(client, "!room:localhost", [owner, alias]) is expected
        finally:
            await client.close()

    assert queried == ([owner] if expected is None else [owner, alias])
