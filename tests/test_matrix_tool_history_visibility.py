"""Matrix tools use the requester's history, not the bot's earlier join."""

from __future__ import annotations

import asyncio
import json
from collections import Counter
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal, cast
from unittest.mock import AsyncMock, call
from urllib.parse import parse_qs, urlsplit

import nio
import pytest
from aiohttp import web

from mindroom.config.matrix import MindRoomUserConfig
from mindroom.constants import FORK_CONTENT_KEY
from mindroom.custom_tools.matrix_api import MatrixApiTools, _MatrixSearchResponse
from mindroom.custom_tools.matrix_message import MatrixMessageTools
from mindroom.custom_tools.matrix_room import MatrixRoomTools
from mindroom.custom_tools.room_read_history import read_history_scoped_state_content, read_room_history_window
from mindroom.custom_tools.thread_summary import ThreadSummaryTools
from mindroom.custom_tools.thread_tags import ThreadTagsTools
from mindroom.matrix.client_session import _RoomStateResponse
from mindroom.matrix.history_visibility import RoomHistoryState, read_event_timestamp, read_room_history
from mindroom.matrix.room_thread_pages import MAX_FILTERED_THREADS_PAGES
from mindroom.matrix.server_features import STRICT_FILTERED_STATE_FEATURE
from mindroom.matrix_content_keys import ROOM_THREAD_MODE_EVENT_TYPE
from mindroom.matrix_filtered_state import AUTHORIZATION_STATE_TYPES
from mindroom.thread_tags import THREAD_TAGS_EVENT_TYPE
from mindroom.tool_system.runtime_context import tool_runtime_context
from tests.runtime_fixture_helpers import make_relation_lookup
from tests.support.delivery import serve_conversation_reader
from tests.support.turn_mocks import make_visible_message
from tests.test_matrix_api_tool import _make_context, _raw_event
from tests.test_matrix_room_state_read import authorization_state_client
from tests.test_matrix_room_tool import _make_bundled_replacement, _summary_notice
from tests.test_room_history_thread_reads import _encrypted
from tests.test_thread_tags import _thread_tag_state_event

if TYPE_CHECKING:
    from mindroom.tool_system.runtime_context import ToolRuntimeContext

pytestmark = pytest.mark.asyncio

_USER = "@user:localhost"
_BRIDGE = "@bridge:localhost"
_CREATE = {
    **_raw_event(event_id="$create", event_type="m.room.create", origin_server_ts=0),
    "state_key": "",
    "content": {},
}


def _member(user: str, ts: object, *, membership: str = "join", replaces: str | None = None) -> dict[str, Any]:
    return {
        "type": "m.room.member",
        "state_key": user,
        "sender": user,
        "event_id": f"${membership}-{ts}",
        "content": {"membership": membership},
        "origin_server_ts": ts,
        "unsigned": {"replaces_state": replaces} if replaces else {},
    }


def _visibility(visibility: object, ts: object = 10) -> dict[str, object]:
    return {
        **_raw_event(event_id="$visibility", event_type="m.room.history_visibility"),
        "state_key": "",
        "origin_server_ts": ts,
        "content": {"history_visibility": visibility},
    }


def _joined_state(room_id: str, *events: dict[str, Any]) -> nio.RoomGetStateResponse:
    """Serve the common join boundary with optional tag or mode state."""
    return nio.RoomGetStateResponse([_CREATE, _visibility("joined"), _member(_USER, 30), *events], room_id)


@pytest.mark.parametrize("bad_fields", [{"state_key": None}, {"content": []}, {"content": {"membership": "invalid"}}])
async def test_decoder_flags_malformed_members_before_unattended_history_reads(bad_fields: dict[str, object]) -> None:
    """An undecodable human join must not give an unattended tool the earlier bot cutoff."""
    ctx = _make_context()
    ctx = replace(ctx, requester_id=ctx.client.user_id)
    base = [_visibility("joined"), _member(ctx.client.user_id, 20)]
    human = _member(_USER, 40)
    valid = _RoomStateResponse.from_dict([*base, human], ctx.room_id)
    assert isinstance(valid, nio.RoomGetStateResponse)
    ctx.client.room_get_state.return_value = valid
    window = await read_room_history_window(ctx, ctx.room_id)
    assert not await window.allows_timestamp(30)
    assert await window.allows_timestamp(45)

    raw = [*base, {**human, **bad_fields}]
    malformed = _RoomStateResponse.from_dict(raw, ctx.room_id)
    assert isinstance(malformed, nio.RoomGetStateResponse)
    assert malformed.has_invalid_history_state
    assert malformed.events[: len(base)] == base
    ctx.client.room_get_state.return_value = malformed
    for window in (
        await read_room_history_window(ctx, ctx.room_id),
        await read_room_history_window(ctx, ctx.room_id, state_response=malformed),
        await read_room_history_window(ctx, ctx.room_id, state_events=raw),
    ):
        assert not await window.allows_timestamp(30)
        assert not await window.allows_timestamp(45)


async def test_history_window_accepts_v12_upgrade_and_historical_member() -> None:
    """The decoder preserves the predecessor and history still honors a historical human ID."""
    ctx = _make_context()
    ctx = replace(ctx, requester_id=ctx.client.user_id)
    create = {**_CREATE, "content": {"room_version": "12", "predecessor": {"room_id": "!old:localhost"}}}
    tombstone = {**_CREATE, "type": "m.room.tombstone", "event_id": "$tombstone"}
    response = _RoomStateResponse.from_dict(
        [create, tombstone, _visibility("joined"), _member(ctx.client.user_id, 20), _member("@a!b:example.org", 40)],
        ctx.room_id,
    )
    assert isinstance(response, nio.RoomGetStateResponse)
    window = await read_room_history_window(ctx, ctx.room_id, state_response=response)
    assert window.has_predecessor
    assert not await window.allows_timestamp(30)
    assert await window.allows_timestamp(40)


@pytest.mark.usefixtures("real_strict_filtered_state_discovery")
@pytest.mark.parametrize("strict", [False, True])
async def test_full_and_strict_history_preserve_policy_upgrade_and_membership_walk(*, strict: bool) -> None:
    """Both history readers retain the invite, original join, and room-upgrade metadata from the real client."""
    ctx = _make_context()
    invite = _member(_USER, 20, membership="invite")
    join = _member(_USER, 30, replaces=invite["event_id"])
    snapshots = [
        {**_CREATE, "content": {"predecessor": {"room_id": "!old:localhost", "event_id": "$upgrade"}}},
        {**_CREATE, "type": "m.room.tombstone", "content": {"replacement_room": "!next:localhost"}},
        {**_CREATE, "type": "m.room.name", "content": {"name": "Room"}},
        _visibility("invited", 25),
        _member(_USER, 50, replaces=join["event_id"]),
    ]
    requests: list[str] = []

    async def versions(_request: web.Request) -> web.Response:
        requests.append("versions")
        return web.json_response({"unstable_features": {STRICT_FILTERED_STATE_FEATURE: strict}})

    async def state(request: web.Request) -> web.Response:
        requests.append("state")
        if not strict:
            assert not request.query
            return web.json_response(snapshots)
        types = json.loads(request.query["io.mindroom.types"])
        assert {"m.room.create", "m.room.tombstone", "m.room.history_visibility", "m.room.member"} <= set(types)
        return web.json_response([event for event in snapshots if event["type"] in types])

    async def member_event(request: web.Request) -> web.Response:
        event_id = request.match_info["event_id"]
        requests.append(event_id)
        event = {member["event_id"]: member for member in (join, invite)}[event_id]
        return web.json_response({**event, "room_id": ctx.room_id})

    async with authorization_state_client(versions, state, event=member_event) as client:
        ctx = replace(ctx, client=client, requester_id=_USER)
        supplied_response = nio.RoomGetStateResponse([_CREATE], ctx.room_id)
        for supplied_window in (
            await read_room_history_window(ctx, ctx.room_id, state_events=[_CREATE]),
            await read_room_history_window(ctx, ctx.room_id, state_response=supplied_response),
        ):
            assert supplied_window.is_unrestricted
            assert await supplied_window.allows_timestamp(0)
        assert requests == []

        history = await read_room_history(client, ctx.room_id, _USER)
        assert history is not None
        assert (history.visibility, history.since(), history.since("joined")) == ("invited", 20, 30)
        window = await read_room_history_window(ctx, ctx.room_id)
        assert window.policy_loaded
        assert window.has_predecessor
        assert not window.is_unrestricted
        # At the policy event's timestamp the earlier joined-only boundary still applies.
        assert not history.allows_timestamp(25)
        assert history.allows_timestamp(26)
        assert not await window.allows_timestamp(25)
        assert await window.allows_timestamp(26)

    assert requests == [
        "versions",
        "state",
        join["event_id"],
        invite["event_id"],
        "state",
        join["event_id"],
        invite["event_id"],
    ]


@pytest.mark.usefixtures("real_strict_filtered_state_discovery")
@pytest.mark.parametrize("state_events", [[], [_visibility("shared")], [{**_CREATE, "state_key": "other"}]])
async def test_strict_history_window_denies_a_snapshot_without_room_creation(
    state_events: list[dict[str, object]],
) -> None:
    """HTTP 200 with no room creation event must not be interpreted as unrestricted shared history."""
    ctx = _make_context()

    async def versions(_request: web.Request) -> web.Response:
        return web.json_response({"unstable_features": {STRICT_FILTERED_STATE_FEATURE: True}})

    async def state(request: web.Request) -> web.Response:
        assert "io.mindroom.types" in request.query
        return web.json_response(state_events)

    async with authorization_state_client(versions, state) as client:
        window = await read_room_history_window(replace(ctx, client=client), ctx.room_id)
        assert not window.policy_loaded
        assert not await window.allows_timestamp(100)


@pytest.mark.usefixtures("real_strict_filtered_state_discovery")
@pytest.mark.parametrize("invalid_predecessor", [False, True])
async def test_history_scoped_state_checks_upgrade_metadata_in_strict_snapshot(*, invalid_predecessor: bool) -> None:
    """A combined state read still denies thread content when its history snapshot is invalid."""
    ctx = _make_context()
    create = {**_CREATE, "content": {"predecessor": []}} if invalid_predecessor else _CREATE
    tag = {**_raw_event(event_id="$tag", origin_server_ts=1), **_thread_tag_state_event("$root", "resolved")}

    async def versions(_request: web.Request) -> web.Response:
        return web.json_response({"unstable_features": {STRICT_FILTERED_STATE_FEATURE: True}})

    async def state(request: web.Request) -> web.Response:
        assert json.loads(request.query["io.mindroom.types"]) == [*AUTHORIZATION_STATE_TYPES, THREAD_TAGS_EVENT_TYPE]
        return web.json_response([create, tag])

    async with authorization_state_client(versions, state) as client:
        content = await read_history_scoped_state_content(
            replace(ctx, client=client),
            ctx.room_id,
            THREAD_TAGS_EVENT_TYPE,
            tag["state_key"],
        )

    assert content == (None if invalid_predecessor else tag["content"])


@pytest.mark.parametrize(("visibility", "visible"), [("invited", ["$invited", "$joined"]), ("joined", ["$joined"])])
async def test_thread_search_and_point_actions_respect_membership(visibility: str, visible: list[str]) -> None:
    """A joined user only sees history from their join or invite, including search context."""
    ctx = _make_context()
    client = ctx.client
    invite = _member(_USER, 30, membership="invite")
    join = _member(_USER, 40, replaces=invite["event_id"])
    client.room_get_state.return_value = nio.RoomGetStateResponse(
        [_visibility(visibility), _member(_USER, 50, replaces=join["event_id"])],
        ctx.room_id,
    )
    events = [
        _raw_event(event_id="$before", origin_server_ts=20, sender="@early:localhost"),
        _raw_event(event_id="$invited", origin_server_ts=30, sender="@middle:localhost"),
        _raw_event(event_id="$joined", origin_server_ts=40),
    ]
    by_id = {event["event_id"]: event for event in [*events, invite, join]}
    client.room_get_event.side_effect = lambda _, event_id: nio.RoomGetEventResponse.from_dict(by_id[event_id])
    serve_conversation_reader(
        ctx.conversation_reader,
        [
            make_visible_message(sender=client.user_id, event_id=event["event_id"], timestamp=event["origin_server_ts"])
            for event in events
        ],
    )
    client._send.return_value = _MatrixSearchResponse(
        100,
        None,
        [
            {
                "result": event,
                "context": {
                    "events_before": events[:2],
                    "events_after": [
                        events[2],
                        {
                            **events[0],
                            "origin_server_ts": True,
                        },
                    ],
                    "profile_info": {item["sender"]: {"displayname": item["sender"]} for item in events},
                },
            }
            for event in [*events, {"event_id": "$no-ts"}]
        ],
    )
    api, messages = MatrixApiTools(), MatrixMessageTools()

    with tool_runtime_context(ctx):
        thread = json.loads(await messages.matrix_message("read", limit=len(visible)))
        search = json.loads(await api.matrix_api_read("search", search_term="hello", event_context={}))
        hidden = json.loads(await api.matrix_api_read("get_event", event_id="$before"))
        for action in ("react", "edit"):
            mutation = json.loads(await messages.matrix_message(action, event_id="$before", message="changed"))
            assert mutation["status"] == "error"
        assert json.loads(await api.matrix_api_write("redact", event_id="$before"))["status"] == "error"

    assert [msg["event_id"] for msg in thread["messages"]] == visible
    assert all(msg["can_edit"] for msg in thread["messages"])
    assert [hit["event_id"] for hit in search["results"]] == visible
    assert search["count"] == len(visible)
    context = search["results"][-1]["context"]
    assert [hit["event_id"] for hit in context["events_before"] + context["events_after"]] == visible
    assert set(context["profile_info"]) == {by_id[event_id]["sender"] for event_id in visible}
    assert hidden == {
        "tool": "matrix_api",
        "status": "ok",
        "action": "get_event",
        "found": False,
        "room_id": ctx.room_id,
        "event_id": "$before",
    }
    client.room_redact.assert_not_awaited()
    client.room_send.assert_not_awaited()


@pytest.mark.parametrize("visibility", [None, "shared", "world_readable"])
async def test_public_history_does_not_walk_members_until_a_pre_change_event(visibility: str | None) -> None:
    """Public history does not need membership walks unless it predates the current policy."""
    ctx = _make_context()
    member = _member(_USER, 40, replaces="$join-30")
    state = [member] if visibility is None else [_visibility(visibility), member]
    ctx.client.room_get_state.return_value = nio.RoomGetStateResponse(state, ctx.room_id)
    ctx.client.room_get_event.side_effect = lambda *_: nio.RoomGetEventResponse.from_dict(_member(_USER, 30))
    ctx.client.room_messages.return_value = nio.RoomMessagesResponse(
        ctx.room_id,
        [nio.Event.parse_event(_raw_event(origin_server_ts=ts, event_id=f"$t-{ts}")) for ts in (22, 20, 15)],
        "",
        None,
    )
    tool = MatrixMessageTools()
    with tool_runtime_context(ctx):
        first = json.loads(await tool.matrix_message("read", thread_id="room"))
        ctx.client.room_get_event.assert_not_awaited()
        assert [event["event_id"] for event in first["messages"]] == ["$t-15", "$t-20", "$t-22"]
        if visibility is not None:
            state[0]["origin_server_ts"] = 20
            second = json.loads(await tool.matrix_message("read", thread_id="room"))
            assert [event["event_id"] for event in second["messages"]] == ["$t-22"]
            ctx.client.room_get_event.assert_awaited_once_with(ctx.room_id, "$join-30")


async def test_alias_and_unattended_tool_reads_use_different_audiences() -> None:
    """Aliases can prove access individually, while an automation reads only the audience intersection."""
    ctx = _make_context(aliases={_USER: [_BRIDGE]})
    ctx.client.room_get_event.return_value = nio.RoomGetEventResponse.from_dict(_raw_event(origin_server_ts=25))
    members = [_member(ctx.client.user_id, 50), _member(_USER, 30), _member(_BRIDGE, 20)]
    tool = MatrixApiTools()
    for requester, state, expected in (
        (_USER, [_visibility("joined"), *members], True),
        (ctx.client.user_id, [_visibility("joined"), *members], False),
        (ctx.client.user_id, [_visibility("joined"), members[0], _member(_USER, 10), _member(_BRIDGE, True)], False),
        (ctx.client.user_id, [_visibility("joined"), _member(ctx.client.user_id, 20)], True),
        (_USER, [_visibility("shared", True), *members], False),
    ):
        ctx.client.room_get_state.return_value = nio.RoomGetStateResponse(state, ctx.room_id)
        with tool_runtime_context(replace(ctx, requester_id=requester)):
            assert json.loads(await tool.matrix_api_read("get_event", event_id="$evt:localhost"))["found"] is expected
    ctx.client.room_get_state.return_value = nio.RoomGetStateError("unreadable")
    with tool_runtime_context(ctx):
        assert json.loads(await tool.matrix_api_read("get_event", event_id="$evt:localhost"))["found"] is False


async def test_thread_listing_tags_and_summaries_hide_old_history() -> None:
    """Hide old roots, tag state, and titles derived from unreadable messages."""
    ctx = _make_context()
    client = ctx.client
    client.access_token = "testing"  # noqa: S105
    old_tag = {**_thread_tag_state_event("$new", "topic"), "origin_server_ts": 20}
    state_key = old_tag["state_key"]
    client.room_get_state.return_value = nio.RoomGetStateResponse(
        [
            _visibility("joined"),
            _member(_USER, 30),
            old_tag,
            {**_thread_tag_state_event("$new", "other"), "origin_server_ts": 50},
            {"type": ROOM_THREAD_MODE_EVENT_TYPE, "state_key": "", "content": {"mode": "room"}},
        ],
        ctx.room_id,
    )
    old = _raw_event(event_id="$old", origin_server_ts=20)
    new = _raw_event(event_id="$new", origin_server_ts=40)
    untagged = _raw_event(event_id="$untagged", origin_server_ts=35)
    older_edit = _make_bundled_replacement(event_id="$new", body="Hidden edit", sender="@alice:localhost")
    older_edit["origin_server_ts"] = 29
    new["unsigned"] = {"m.relations": {"m.replace": older_edit}}
    # The hidden root's bundled latest reply makes it newer than the visible root for enumeration.
    old["unsigned"] = {"m.relations": {"m.thread": {"count": 1, "latest_event": new}}}
    client.room_get_event.side_effect = lambda _, event_id: nio.RoomGetEventResponse.from_dict(
        old if event_id == "$old" else new,
    )
    ctx = replace(ctx, relations=make_relation_lookup(client=client))

    async def send(response_class: type, _method: str, path: str, response_data: tuple[str]) -> object:
        assert urlsplit(path).path.endswith("/threads")
        return response_class.from_dict({"chunk": [old, new, untagged]}, *response_data)

    client._send.side_effect = send
    serve_conversation_reader(
        ctx.conversation_reader,
        [
            make_visible_message(event_id="$new", timestamp=40),
            make_visible_message(event_id="$skewed", timestamp=20, thread_id="$new"),
            replace(_summary_notice("$title", "Hidden derived title", ts=50, pinned=True), thread_id="$new"),
        ],
    )
    room, api, tags = MatrixRoomTools(), MatrixApiTools(), ThreadTagsTools()
    with tool_runtime_context(ctx):
        listing = json.loads(await room.matrix_room("threads", include_summaries=True))
        state = json.loads(await room.matrix_room("state", event_type=THREAD_TAGS_EVENT_TYPE))
        specific = json.loads(await room.matrix_room("state", event_type=THREAD_TAGS_EVENT_TYPE, state_key=state_key))
        raw = json.loads(await api.matrix_api_read("get_state", event_type=THREAD_TAGS_EVENT_TYPE, state_key=state_key))
        tagged = json.loads(await tags.thread_tags("list", include_untagged=True))
        assert json.loads(await tags.thread_tags("tag", tag="topic", thread_id="$old"))["status"] == "error"
        assert (
            json.loads(await tags.thread_tags("untag", tag="topic", thread_id="$old", canonical=True))["status"]
            == "error"
        )
        rejected = json.loads(await ThreadSummaryTools().set_thread_summary("Replacement title", thread_id="$new"))

    assert [thread["thread_id"] for thread in listing["threads"]] == ["$new", "$untagged"]
    assert listing["threads"][0]["body_preview"] == "hello"
    assert not {"summary", "summary_pinned"} & listing["threads"][0].keys()
    assert state["count"] == 1
    assert specific["status"] == "error"
    assert "content" not in specific
    assert raw["found"] is False
    assert "content" not in raw
    assert list(tagged["threads"]) == ["$new", "$untagged"]
    assert tagged["threads"]["$untagged"] == {}
    assert list(tagged["threads"]["$new"]) == ["other"]
    assert rejected["message"] == "Thread history is not fully visible to the requester."
    client.room_put_state.assert_not_awaited()
    client.room_send.assert_not_awaited()


@pytest.mark.parametrize("visibility", ["joined", "shared"])
async def test_get_event_sanitizes_nested_history_without_mutating_the_source(visibility: str) -> None:
    """Unsigned predecessor and bundle payloads must independently pass the history check."""
    ctx = _make_context()
    ctx.client.room_get_state.return_value = nio.RoomGetStateResponse(
        [_CREATE, _member(_USER, 30), *([_visibility("joined")] if visibility == "joined" else [])],
        ctx.room_id,
    )
    old = _raw_event(event_id="$old", origin_server_ts=20)
    new = _raw_event(event_id="$new", origin_server_ts=40)
    prev = {"replaces_state": "$old", "prev_content": {"body": "old"}, "prev_sender": "@old:localhost"}
    event = {
        **new,
        "unsigned": {
            **prev,
            "redacted_because": old,
            "m.relations": {
                "m.replace": old,
                "m.thread": {"count": 1, "latest_event": old},
                "com.example.hidden": {"content": {"body": "no timestamp"}},
                "com.example.visible": {**new, "unsigned": prev},
                "m.annotation": {"chunk": [{"type": "m.reaction", "count": 2}]},
            },
        },
    }
    by_id = {"$event": event, "$old": old, "$new": new}
    ctx.client.room_get_event.side_effect = lambda _, event_id: nio.RoomGetEventResponse.from_dict(by_id[event_id])
    tool = MatrixApiTools()
    with tool_runtime_context(ctx):
        unsigned = json.loads(await tool.matrix_api_read("get_event", event_id="$event"))["event"]["unsigned"]
        if visibility == "shared":
            assert unsigned == event["unsigned"]
            ctx.client.room_get_event.assert_awaited_once_with(ctx.room_id, "$event")
        else:
            assert not {"prev_content", "prev_sender", "redacted_because"} & unsigned.keys()
            relations = unsigned["m.relations"]
            assert relations == {
                "com.example.visible": {**new, "unsigned": {"replaces_state": "$old"}},
                "m.annotation": {"chunk": [{"type": "m.reaction", "count": 2}]},
            }
            # The outer event and its visible bundle refer to the same hidden predecessor.
            assert ctx.client.room_get_event.await_args_list == [call(ctx.room_id, "$event"), call(ctx.room_id, "$old")]
            assert event["unsigned"]["prev_content"] == {"body": "old"}
            assert event["unsigned"]["m.relations"]["m.replace"] == old
            by_id["$event"] = {**event, "unsigned": {**prev, "replaces_state": "$new"}}
            visible = json.loads(await tool.matrix_api_read("get_event", event_id="$event"))["event"]["unsigned"]
            assert visible["prev_content"] == prev["prev_content"]
            assert visible["prev_sender"] == prev["prev_sender"]


@pytest.mark.parametrize("visibility", ["joined", "shared", None])
async def test_raw_edits_cannot_expose_an_original_outside_history(visibility: str | None) -> None:
    """Event reads and search snippets verify the original, not just the edit timestamp."""
    ctx = _make_context()
    client = ctx.client
    client.room_get_state.return_value = nio.RoomGetStateResponse(
        [_CREATE, _member(_USER, 30), *([_visibility(visibility, 30)] if visibility is not None else [])],
        ctx.room_id,
    )
    old = _raw_event(event_id="$old", origin_server_ts=20)
    new = _raw_event(event_id="$new", origin_server_ts=40)
    hidden_edit = _make_bundled_replacement(event_id="$old", body="Edited old message")
    visible_edit = _make_bundled_replacement(event_id="$new", body="Edited new message")
    edits = [{**edit, "room_id": ctx.room_id} for edit in (hidden_edit, visible_edit)]
    by_id = {event["event_id"]: event for event in (old, new, *edits)}
    client.room_get_event.side_effect = lambda _, event_id: nio.RoomGetEventResponse.from_dict(by_id[event_id])
    client._send.return_value = _MatrixSearchResponse(
        3,
        None,
        [
            *[{"result": edit} for edit in edits],
            {"result": new, "context": {"events_before": edits, "events_after": edits}},
        ],
    )
    unrestricted = visibility is None
    tool = MatrixApiTools()
    with tool_runtime_context(ctx):
        event = json.loads(await tool.matrix_api_read("get_event", event_id="$old-edit"))
        assert event["found"] is unrestricted
        calls = [call(ctx.room_id, "$old-edit")]
        if not unrestricted:
            calls.append(call(ctx.room_id, "$old"))
        assert client.room_get_event.await_args_list == calls
        client.room_get_event.reset_mock()
        result = json.loads(await tool.matrix_api_read("search", search_term="edited", event_context={}))

    expected = ["$old-edit", "$new-edit"] if unrestricted else ["$new-edit"]
    assert [hit["event_id"] for hit in result["results"]] == [*expected, "$new"]
    for key in ("events_before", "events_after"):
        assert [hit["event_id"] for hit in result["results"][-1]["context"][key]] == expected
    # Each original is fetched at most once per search, even when the edit repeats in snippets.
    assert client.room_get_event.await_args_list == (
        [] if unrestricted else [call(ctx.room_id, "$old"), call(ctx.room_id, "$new")]
    )


async def test_thread_bundle_drops_hidden_title_and_reply_without_touching_the_source() -> None:
    """MindRoom's bundled title and reply are separately filtered even if the latest event is visible."""
    ctx = _make_context()
    window = await read_room_history_window(
        ctx,
        ctx.room_id,
        state_events=[_CREATE, _visibility("joined"), _member(_USER, 30)],
    )
    latest = _raw_event(event_id="$latest", origin_server_ts=40)
    bundle = {
        "count": 1,
        "latest_event": latest,
        "io.mindroom.title": _raw_event(event_id="$title", origin_server_ts=20),
        "io.mindroom.latest_reply": _raw_event(event_id="$reply", origin_server_ts=25),
    }
    root = {**_raw_event(origin_server_ts=35), "unsigned": {"m.relations": {"m.thread": bundle}}}
    sanitized = await window.sanitize_event(root)
    assert sanitized["unsigned"]["m.relations"]["m.thread"] == {"count": 1, "latest_event": latest}
    assert {"io.mindroom.title", "io.mindroom.latest_reply"} <= bundle.keys()


@pytest.mark.parametrize("visibility", ["joined", "shared", None])
async def test_short_room_read_verifies_the_original_timestamp(visibility: str | None) -> None:
    """An edit cannot supply its newer timestamp in place of an original outside the fetched batch."""
    ctx = _make_context(room_id=f"!short-{visibility}:localhost")
    policy = [_visibility(visibility, 30)] if visibility is not None else []
    ctx.client.room_get_state.return_value = nio.RoomGetStateResponse(
        [_CREATE, _member(_USER, 30), *policy],
        ctx.room_id,
    )
    edit = _make_bundled_replacement(event_id="$original", body="updated", sender="@alice:localhost")
    edit["origin_server_ts"] = 40
    ctx.client.room_messages.return_value = nio.RoomMessagesResponse(
        ctx.room_id,
        [nio.Event.parse_event(edit)],
        "",
        None,
    )
    ctx.client.room_get_event.return_value = nio.RoomGetEventResponse.from_dict(
        _raw_event(event_id="$original", room_id=ctx.room_id, origin_server_ts=20),
    )
    with tool_runtime_context(ctx):
        result = json.loads(await MatrixMessageTools().matrix_message("read", thread_id="room", limit=1))
    assert [msg["event_id"] for msg in result["messages"]] == ([] if visibility is not None else ["$original"])
    assert ctx.client.room_get_event.await_count == int(visibility is not None)


async def test_tags_written_after_join_do_not_disclose_hidden_roots() -> None:
    """A post-join tag cannot make a pre-join thread discoverable from any state listing."""
    ctx = _make_context()
    hidden = {**_thread_tag_state_event("$old", "secret"), "origin_server_ts": 40}
    hidden2 = {**_thread_tag_state_event("$old", "also-secret"), "origin_server_ts": 41}
    visible = {**_thread_tag_state_event("$new", "public"), "origin_server_ts": 45}
    ctx.client.room_get_state.return_value = nio.RoomGetStateResponse(
        [_visibility("joined"), _member(_USER, 30), hidden, hidden2, visible],
        ctx.room_id,
    )
    ctx.client.room_get_event.side_effect = lambda _, target: nio.RoomGetEventResponse.from_dict(
        _raw_event(event_id=target, origin_server_ts=20 if target == "$old" else 40),
    )
    with tool_runtime_context(ctx):
        tags = json.loads(await ThreadTagsTools().thread_tags("list", room_id=ctx.room_id))
        assert list(tags["threads"]) == ["$new"]
        assert Counter(args.args for args in ctx.client.room_get_event.await_args_list) == {
            (ctx.room_id, "$old"): 1,
            (ctx.room_id, "$new"): 1,
        }
        result = json.loads(
            await MatrixApiTools().matrix_api_read(
                "get_state",
                event_type=THREAD_TAGS_EVENT_TYPE,
                state_key=hidden["state_key"],
            ),
        )
    assert result["found"] is False
    assert "content" not in result


@pytest.mark.parametrize("kind", ["edit", "reaction", "reply"])
async def test_send_event_enforces_all_raw_relation_targets(kind: str) -> None:
    """Dry runs and sends both reject old targets; unrestricted rooms skip visibility lookups."""
    ctx = _make_context(relations=make_relation_lookup(threads={"$old": None, "$new": None}))
    ctx.client.room_send.return_value = nio.RoomSendResponse("$sent", ctx.room_id)
    ctx.client.room_get_event.side_effect = lambda _, target: nio.RoomGetEventResponse.from_dict(
        _raw_event(event_id=target, origin_server_ts=20 if target == "$old" else 40),
    )
    event_type = "m.reaction" if kind == "reaction" else "m.room.message"

    def content(target: str) -> dict[str, object]:
        if kind == "reaction":
            return {"m.relates_to": {"event_id": target, "rel_type": "m.annotation", "key": "👍"}}
        text: dict[str, object] = {"body": "updated", "msgtype": "m.text"}
        if kind == "edit":
            return {**text, "m.new_content": text, "m.relates_to": {"event_id": target, "rel_type": "m.replace"}}
        # A visible outer target must not bypass the hidden `m.in_reply_to` target.
        return {**text, "m.relates_to": {"event_id": "$new", "m.in_reply_to": {"event_id": target}}}

    tool = MatrixApiTools()
    with tool_runtime_context(ctx):
        ctx.client.room_get_state.return_value = nio.RoomGetStateResponse(
            [_visibility("joined"), _member(_USER, 30)],
            ctx.room_id,
        )
        for dry_run in (False, True):
            denied = await tool.matrix_api_write(
                "send_event",
                event_type=event_type,
                content=content("$old"),
                dry_run=dry_run,
            )
            assert json.loads(denied)["status"] == "error"
        ctx.client.room_send.assert_not_awaited()
        allowed = await tool.matrix_api_write("send_event", event_type=event_type, content=content("$new"))
        assert json.loads(allowed)["status"] == "ok"
        ctx.client.room_get_event.reset_mock()
        ctx.client.room_get_state.return_value = nio.RoomGetStateResponse([_CREATE], ctx.room_id)
        shared = await tool.matrix_api_write("send_event", event_type=event_type, content=content("$old"))
        assert json.loads(shared)["status"] == "ok"
        # An edit still reads its target, since that could be an approval card.
        assert ctx.client.room_get_event.await_count == (1 if kind == "edit" else 0)


async def test_unattended_ignores_the_internal_mindroom_user() -> None:
    """The internal MindRoom account does not narrow a real human's history."""
    ctx = _make_context()
    config = ctx.config.model_copy(update={"mindroom_user": MindRoomUserConfig()})
    ctx = replace(ctx, config=config, requester_id=ctx.client.user_id)
    ctx.client.room_get_state.return_value = nio.RoomGetStateResponse(
        [_visibility("joined"), _member(_USER, 20), _member("@mindroom_user:localhost", 100)],
        ctx.room_id,
    )
    ctx.client.room_get_event.return_value = nio.RoomGetEventResponse.from_dict(_raw_event(origin_server_ts=25))
    with tool_runtime_context(ctx):
        assert json.loads(await MatrixApiTools().matrix_api_read("get_event", event_id="$evt:localhost"))["found"]


@pytest.mark.parametrize(("workflow", "policy_change"), [(None, False), ("all", False), (None, True)])
async def test_thread_listing_scans_past_a_page_of_hidden_roots(
    workflow: Literal["all"] | None,
    policy_change: bool,
) -> None:
    """A root on page two can fill a short listing even when page one is entirely pre-join."""
    ctx = _make_context()
    ctx.client.access_token = "testing"  # noqa: S105
    room_state = [
        _visibility("joined"),
        _member(_USER, 30),
        {"type": ROOM_THREAD_MODE_EVENT_TYPE, "state_key": "", "content": {"mode": "room"}},
    ]
    ctx.client.room_get_state.return_value = nio.RoomGetStateResponse(room_state, ctx.room_id)
    roots = [_raw_event(event_id=f"$old-{i}", origin_server_ts=i) for i in range(20, 25)]
    visible = _raw_event(event_id="$visible", origin_server_ts=45)

    async def send(response_class: type, _method: str, path: str, response_data: tuple[str]) -> object:
        query = urlsplit(path).query
        page = {"chunk": [visible]} if "from=next" in query else {"chunk": roots, "next_batch": "next"}
        return response_class.from_dict(page, *response_data)

    ctx.client._send.side_effect = send
    with tool_runtime_context(ctx):
        tool = MatrixRoomTools()
        cursor = None
        if policy_change:
            ctx.client.room_get_state.return_value = nio.RoomGetStateResponse([_CREATE, *room_state[1:]], ctx.room_id)
            first = json.loads(await tool.matrix_room("threads", limit=1, workflow=workflow))
            cursor = first["next_token"]
            assert cursor == "next"
            ctx.client.room_get_state.reset_mock()
            ctx.client.room_get_state.return_value = nio.RoomGetStateResponse(room_state, ctx.room_id)
        result = json.loads(await tool.matrix_room("threads", limit=1, workflow=workflow, page_token=cursor))
    assert [row["thread_id"] for row in result["threads"]] == ["$visible"]
    assert ctx.client._send.await_count == 2
    ctx.client.room_get_state.assert_awaited_once_with(ctx.room_id)


@pytest.mark.parametrize(
    "unsigned",
    [{"redacted_because": {"event_id": "$redaction"}}, {"redacted_by": "$redaction"}, None],
)
async def test_redacted_or_malformed_policy_is_not_proven_initial(unsigned: object) -> None:
    """A redaction can discard the predecessor without removing the visibility value."""
    ctx = _make_context()
    state = [_CREATE, {**_visibility("shared", 30), "unsigned": unsigned}, _member(_USER, 40)]
    assert not RoomHistoryState.from_events(state).has_initial_visibility
    window = await read_room_history_window(ctx, ctx.room_id, state_events=state)
    assert not window.is_unrestricted
    assert not await window.allows_timestamp(20)
    assert await window.allows_timestamp(50)


@pytest.mark.parametrize("visibility", [None, "", ["joined"], "org.example.custom"])
async def test_unknown_policy_uses_join_cutoff_but_malformed_policy_denies_all(visibility: object) -> None:
    """A custom history policy is conservative, while an invalid value is not a policy."""
    ctx = _make_context()
    response = _RoomStateResponse.from_dict([_CREATE, _visibility(visibility), _member(_USER, 30)], ctx.room_id)
    assert isinstance(response, nio.RoomGetStateResponse)
    unknown = visibility == "org.example.custom"
    assert response.has_invalid_history_state is (not unknown)
    window = await read_room_history_window(ctx, ctx.room_id, state_response=response)
    assert not window.is_unrestricted
    assert not await window.allows_timestamp(20)
    assert await window.allows_timestamp(40) is unknown


async def test_default_visibility_without_a_create_event_is_not_proven_unrestricted() -> None:
    """An incomplete snapshot cannot justify bypassing a target lookup."""
    ctx = _make_context()
    window = await read_room_history_window(ctx, ctx.room_id, state_events=[])
    assert not window.is_unrestricted
    assert await window.allows_timestamp(10)  # Known timestamps still use default shared visibility.
    assert await window.allows_event("$target:localhost")
    ctx.client.room_get_event.assert_awaited_once_with(ctx.room_id, "$target:localhost")


@pytest.mark.parametrize(
    ("visibility", "root_at", "reply_at", "allowed"),
    [
        ("joined", 20, 45, False),
        ("joined", 40, 20, False),
        ("joined", 40, 45, True),
        ("shared", 20, 25, True),
    ],
)
async def test_thread_summary_notices_require_visibility_of_the_underlying_history(
    visibility: str,
    root_at: int,
    reply_at: int,
    allowed: bool,
) -> None:
    """Post-join notices, snippets, and relations cannot replay messages outside the requester's history."""
    ctx = _make_context(room_id=f"!summary-{visibility}-{root_at}-{reply_at}:localhost")
    client = ctx.client
    root = "$thread:localhost"
    client.room_get_state.return_value = nio.RoomGetStateResponse(
        [_CREATE, _member(_USER, 30), *([_visibility("joined")] if visibility == "joined" else [])],
        ctx.room_id,
    )
    source = _summary_notice("$title", "Potentially private title", ts=50)
    content = {**source.content, "m.relates_to": {"rel_type": "m.thread", "event_id": root}}
    title = _raw_event(event_id=source.event_id, room_id=ctx.room_id, origin_server_ts=50, content=content)
    ordinary = _raw_event(event_id="$ordinary", room_id=ctx.room_id, origin_server_ts=55)
    bundle = {
        **ordinary,
        "unsigned": {
            "m.relations": {
                "m.thread": {"count": 1, "latest_event": title},
                "m.replace": {**title, "content": {"m.new_content": content}},
            },
        },
    }
    client.room_messages.return_value = nio.RoomMessagesResponse(
        ctx.room_id,
        [nio.Event.parse_event(title)],
        "",
        None,
    )
    serve_conversation_reader(
        ctx.conversation_reader,
        [
            make_visible_message(event_id=root, timestamp=root_at),
            make_visible_message(event_id="$reply", timestamp=reply_at),
            replace(source, content=content),
        ],
        room_id=ctx.room_id,
        thread_id=root,
    )
    by_id = {
        root: _raw_event(event_id=root, room_id=ctx.room_id, origin_server_ts=root_at),
        "$title": title,
        "$ordinary": bundle,
    }
    client.room_get_event.side_effect = lambda _, event_id: nio.RoomGetEventResponse.from_dict(by_id[event_id])
    client._send.return_value = _MatrixSearchResponse(
        2,
        None,
        [
            {"result": title},
            {"result": ordinary, "context": {"events_before": [title], "events_after": [title]}},
        ],
    )
    api, messages = MatrixApiTools(), MatrixMessageTools()
    with tool_runtime_context(ctx):
        timeline = json.loads(await messages.matrix_message("read", thread_id="room"))
        ctx.conversation_reader.read_strict.reset_mock()
        thread = json.loads(await messages.matrix_message("read"))
        assert ctx.conversation_reader.read_strict.await_count == 1  # No second hydration for the notice.
        fetched = json.loads(await api.matrix_api_read("get_event", event_id="$title"))
        nested = json.loads(await api.matrix_api_read("get_event", event_id="$ordinary"))
        client.room_get_event.reset_mock()
        search = json.loads(await api.matrix_api_read("search", search_term="title", event_context={}))
        client.room_get_event.assert_not_awaited()  # The earlier reads already fetched the timestamp.

    assert ("$title" in {row["event_id"] for row in timeline["messages"]}) is allowed
    assert ("$title" in {row["event_id"] for row in thread["messages"]}) is allowed
    assert fetched["found"] is allowed
    assert ("m.thread" in nested["event"]["unsigned"]["m.relations"]) is allowed
    assert ("m.replace" in nested["event"]["unsigned"]["m.relations"]) is (visibility == "shared")
    assert ("$title" in {row["event_id"] for row in search["results"]}) is allowed
    context = search["results"][-1]["context"]
    assert bool(context["events_before"]) is allowed
    assert bool(context["events_after"]) is allowed


@pytest.mark.parametrize("root_timestamp", [20, 40], ids=["hidden-history", "visible-history"])
@pytest.mark.parametrize("body_only", [False, True], ids=["summary-marker", "body-only"])
async def test_summary_edit_uses_the_original_notices_thread(root_timestamp: int, *, body_only: bool) -> None:
    """A summary edit names its original notice, not the thread whose history it summarizes."""
    ctx = _make_context(room_id=f"!summary-edit-{root_timestamp}-{body_only}:localhost")
    ctx.client.room_get_state.return_value = _joined_state(ctx.room_id)
    original = _summary_notice("$title", "Original title", ts=50)
    revised = _summary_notice("$edit", "Revised title", ts=60)
    edit = _raw_event(
        event_id=revised.event_id,
        room_id=ctx.room_id,
        sender=revised.sender,
        origin_server_ts=60,
        content={
            "msgtype": "m.notice",
            "body": "* Revised title",
            "m.new_content": {"msgtype": "m.notice", "body": revised.body} if body_only else revised.content,
            "m.relates_to": {"rel_type": "m.replace", "event_id": original.event_id},
        },
    )
    notice = _raw_event(
        event_id=original.event_id,
        room_id=ctx.room_id,
        sender=original.sender,
        origin_server_ts=50,
        content={**original.content, "m.relates_to": {"rel_type": "m.thread", "event_id": "$root"}},
    )
    notice["unsigned"] = {"m.relations": {"m.replace": edit}}
    root = _raw_event(event_id="$root", origin_server_ts=root_timestamp, room_id=ctx.room_id)
    reply = _raw_event(event_id="$reply", origin_server_ts=45, room_id=ctx.room_id)
    events = {"$root": root, "$reply": reply, "$title": notice, "$edit": edit}
    ctx.client.room_get_event.side_effect = lambda _, event_id: nio.RoomGetEventResponse.from_dict(events[event_id])
    ctx.client.room_messages.return_value = nio.RoomMessagesResponse(
        ctx.room_id,
        [nio.Event.parse_event(event) for event in (edit, notice, reply, root)],
        "",
        None,
    )
    projected = replace(original, thread_id="$root", content=notice["content"])
    projected.apply_edit(
        body=revised.body,
        timestamp=60,
        latest_event_id="$edit",
        content=edit["content"]["m.new_content"],
    )
    serve_conversation_reader(
        ctx.conversation_reader,
        [
            make_visible_message(event_id="$root", timestamp=root_timestamp),
            make_visible_message(event_id="$reply", timestamp=45),
            projected,
        ],
        room_id=ctx.room_id,
        thread_id="$root",
    )

    api = MatrixApiTools()
    with tool_runtime_context(ctx):
        messages = MatrixMessageTools()
        timeline = json.loads(await messages.matrix_message("read", thread_id="room"))
        thread = json.loads(await messages.matrix_message("read", thread_id="$root"))
        ctx.client.room_messages.return_value = nio.RoomMessagesResponse(
            ctx.room_id,
            [nio.Event.parse_event(edit)],
            "",
            None,
        )
        ctx.client.room_get_event.reset_mock()
        edit_only = json.loads(await messages.matrix_message("read", thread_id="room", limit=1))
        assert ctx.client.room_get_event.await_args_list.count(call(ctx.room_id, "$title")) == 1
        edited = json.loads(await api.matrix_api_read("get_event", event_id="$edit"))
        bundled = json.loads(await api.matrix_api_read("get_event", event_id="$title"))

    visible = root_timestamp >= 30
    assert edit_only["status"] == "ok", edit_only
    assert [(row["event_id"], row["body"]) for row in edit_only["messages"]] == (
        [("$title", "Revised title")] if visible else []
    )
    for payload in (timeline, thread):
        assert payload["status"] == "ok", payload
        by_id = {row["event_id"]: row["body"] for row in payload["messages"]}
        assert "$reply" in by_id
        assert by_id.get("$title") == ("Revised title" if visible else None)
    assert edited["found"] is visible
    assert bundled["found"] is visible
    if visible:
        assert bundled["event"]["unsigned"]["m.relations"]["m.replace"] == edit


async def test_restricted_read_reuses_known_original_content() -> None:
    """Unedited rows and in-page edits need no lookup; an unknown original does."""
    ctx = _make_context()
    ctx.client.room_get_event.return_value = nio.RoomGetEventResponse.from_dict(
        _raw_event(event_id="$message", origin_server_ts=40),
    )
    window = await read_room_history_window(ctx, ctx.room_id, state_response=_joined_state(ctx.room_id))
    message = make_visible_message(event_id="$message", timestamp=40)
    assert await window.allows_message(message)
    ctx.client.room_get_event.assert_not_awaited()
    message.apply_edit(body="Corrected", timestamp=50, latest_event_id="$edit", content={"body": "Corrected"})
    assert await window.allows_message(message)
    ctx.client.room_get_event.assert_not_awaited()
    projected = replace(message, original_content_known=False)
    assert await window.allows_message(projected)
    assert await window.allows_message(projected)
    ctx.client.room_get_event.assert_awaited_once_with(ctx.room_id, "$message")


@pytest.mark.parametrize("complete_visibility", [True, False], ids=["full-visibility", "partial-visibility"])
async def test_streamed_replies_use_in_page_proof_or_verify_only_the_requested_tail(
    *,
    complete_visibility: bool,
) -> None:
    """The in-memory thread proof avoids per-reply GETs; a partial read checks only newest replies."""
    ctx = _make_context(room_id=f"!streamed-replies-{complete_visibility}:localhost")
    root_id = ctx.resolved_thread_id
    assert root_id is not None
    ctx.client.room_get_state.return_value = _joined_state(ctx.room_id)
    root_ts = 35 if complete_visibility else 20
    root = _raw_event(event_id=root_id, room_id=ctx.room_id, origin_server_ts=root_ts)
    projected = [make_visible_message(event_id=root_id, timestamp=root_ts)]
    originals = {root_id: root}
    timeline_events = [root]
    for index in range(24):
        reply_id, edit_id = f"$reply-{index}", f"$edit-{index}"
        content = {
            "msgtype": "m.text",
            "body": "Writing…",
            "m.relates_to": {"rel_type": "m.thread", "event_id": root_id},
        }
        corrected = {"msgtype": "m.text", "body": f"Final reply {index}"}
        sender = ctx.client.user_id
        original = _raw_event(
            event_id=reply_id,
            room_id=ctx.room_id,
            origin_server_ts=40 + index,
            sender=sender,
            content=content,
        )
        edit = _raw_event(
            event_id=edit_id,
            room_id=ctx.room_id,
            origin_server_ts=100 + index,
            sender=sender,
            content={
                **corrected,
                "m.new_content": corrected,
                "m.relates_to": {"rel_type": "m.replace", "event_id": reply_id},
            },
        )
        originals[reply_id] = original
        timeline_events.extend((original, edit))
        row = make_visible_message(event_id=reply_id, timestamp=40 + index, sender=sender, content=content)
        row.apply_edit(body=corrected["body"], timestamp=100 + index, latest_event_id=edit_id, content=corrected)
        projected.append(row)

    serve_conversation_reader(ctx.conversation_reader, projected, room_id=ctx.room_id, thread_id=root_id)
    ctx.client.room_get_event.side_effect = lambda _, event_id: nio.RoomGetEventResponse.from_dict(originals[event_id])
    ctx.client.room_messages.return_value = nio.RoomMessagesResponse(
        ctx.room_id,
        [nio.Event.parse_event(event) for event in reversed(timeline_events)],
        "",
        None,
    )
    limit = 50 if complete_visibility else 3
    api = MatrixMessageTools()
    with tool_runtime_context(ctx):
        result = json.loads(await api.matrix_message("read", thread_id=root_id, limit=limit))
        assert result["status"] == "ok", result
        expected = [row.event_id for row in projected[-limit:]]
        assert [row["event_id"] for row in result["messages"]] == expected
        assert result["messages"][-1]["body"] == "Final reply 23"
        if complete_visibility:
            timeline = json.loads(await api.matrix_message("read", thread_id="room", limit=limit))
            assert timeline["status"] == "ok", timeline
            assert [row["event_id"] for row in timeline["messages"]] == expected
            assert timeline["messages"][-1]["body"] == "Final reply 23"
            ctx.client.room_get_event.assert_not_awaited()
        else:
            assert ctx.client.room_get_event.await_args_list == [
                call(ctx.room_id, event_id) for event_id in reversed(expected)
            ]


@pytest.mark.parametrize(
    ("hits", "expected", "cursor", "send_count"),
    [
        ([20], [], None, 1),
        ([20, 40], ["$hit-1"], None, 2),
        ([40, 20, 50], ["$hit-0"], "1", 1),
        ([20] * MAX_FILTERED_THREADS_PAGES + [50], [], None, MAX_FILTERED_THREADS_PAGES),
    ],
)
async def test_restricted_search_cursor_requires_visible_results_at_limit(
    hits: list[int],
    expected: list[str],
    cursor: str | None,
    send_count: int,
) -> None:
    """Stop at the requested limit or page cap without exposing a hidden-only search cursor."""
    ctx = _make_context()
    ctx.client.room_get_state.return_value = _joined_state(ctx.room_id)

    async def search(_response_class: type, _method: str, path: str, _body: str) -> _MatrixSearchResponse:
        batches = parse_qs(urlsplit(path).query).get("next_batch", ["0"])
        index = int(batches[0])
        return _MatrixSearchResponse(
            200,
            str(index + 1) if index + 1 < len(hits) else None,
            [
                {"result": _raw_event(event_id=f"$hit-{index}", origin_server_ts=hits[index])},
            ],
        )

    ctx.client._send.side_effect = search
    with tool_runtime_context(ctx):
        tool = MatrixApiTools()
        result = json.loads(await tool.matrix_api_read("search", search_term="needle", order_by="recent", limit=1))
        assert [hit["event_id"] for hit in result["results"]] == expected
        assert result["count"] == len(expected)
        assert result["next_batch"] == cursor
        assert ctx.client._send.await_count == send_count
        if cursor is not None:
            followup = json.loads(
                await tool.matrix_api_read(
                    "search",
                    search_term="needle",
                    order_by="recent",
                    limit=1,
                    next_batch=result["next_batch"],
                ),
            )
            assert [hit["event_id"] for hit in followup["results"]] == [f"$hit-{len(hits) - 1}"]
            assert followup["next_batch"] is None


@pytest.mark.parametrize("thread_id", ["$reply", "$target"])
async def test_single_thread_tags_lookup_does_not_fetch_unrelated_roots(thread_id: str) -> None:
    """Resolve the requested event without rechecking its timestamp or fetching unrelated roots."""
    ctx = _make_context()
    ctx = replace(ctx, relations=make_relation_lookup(client=ctx.client, threads={"$target": "$target"}))
    ctx.client.room_get_state.return_value = _joined_state(
        ctx.room_id,
        *(
            {**_thread_tag_state_event(root, "topic"), "origin_server_ts": 40}
            for root in ("$target", "$other", "$another")
        ),
    )
    root = _raw_event(event_id="$target", origin_server_ts=39)
    reply = _raw_event(
        event_id="$reply",
        origin_server_ts=45,
        content={"body": "reply", "msgtype": "m.text", "m.relates_to": {"rel_type": "m.thread", "event_id": "$target"}},
    )
    by_id = {"$reply": reply, "$target": root}
    ctx.client.room_get_event.side_effect = lambda _, event_id: nio.RoomGetEventResponse.from_dict(by_id[event_id])
    with tool_runtime_context(ctx):
        result = json.loads(await ThreadTagsTools().thread_tags("list", thread_id=thread_id))
    assert result["thread_id"] == "$target"
    assert list(result["tags"]) == ["topic"]
    ctx.client.room_get_state.assert_awaited_once_with(ctx.room_id)
    # A reply still needs its root checked; a direct root needs just one point fetch.
    expected = (thread_id, "$target") if thread_id == "$reply" else (thread_id,)
    assert ctx.client.room_get_event.await_args_list == [call(ctx.room_id, event) for event in expected]


@pytest.mark.parametrize("timestamp", [20, 35], ids=["pre-join", "post-join"])
async def test_thread_tag_listings_agree_on_redacted_roots(timestamp: int) -> None:
    """A redacted root can retain its tags, but its original timestamp still gates both listings."""
    ctx = _make_context(threads={"$root": "$root", "$reply": "$root"})
    ctx.client.room_get_state.return_value = nio.RoomGetStateResponse(
        [
            _CREATE,
            _visibility("joined"),
            _member(_USER, 30),
            {
                **_thread_tag_state_event("$root", "topic"),
                "origin_server_ts": 40,
            },
        ],
        ctx.room_id,
    )
    response = nio.RoomGetEventResponse.from_dict(
        {
            **_raw_event(event_id="$root", origin_server_ts=timestamp),
            "content": {},
            "unsigned": {"redacted_because": {"event_id": "$redaction", "sender": _USER, "content": {}}},
        },
    )
    assert isinstance(response, nio.RoomGetEventResponse)
    assert isinstance(response.event, nio.RedactedEvent)
    ctx.client.room_get_event.return_value = response
    serve_conversation_reader(
        ctx.conversation_reader,
        [make_visible_message(event_id="$reply", timestamp=38)],
        room_id=ctx.room_id,
        thread_id="$root",
    )

    tags = ThreadTagsTools()
    with tool_runtime_context(ctx):
        targeted = json.loads(await tags.thread_tags("list", thread_id="$root"))
        room_wide = json.loads(await tags.thread_tags("list", tag="topic"))

    assert room_wide["status"] == "ok"
    if timestamp >= 30:
        assert targeted["status"] == "ok"
        assert targeted["thread_id"] == "$root"
        assert targeted["tags"] == room_wide["threads"]["$root"]
        assert list(targeted["tags"]) == ["topic"]
    else:
        assert targeted["status"] == "error"
        assert room_wide["threads"] == {}


async def test_tag_state_transport_failure_is_not_a_missing_event() -> None:
    """A failed full-state read reports its transport error, not found=False."""
    ctx = _make_context()
    ctx.client.room_get_state.side_effect = TimeoutError("state read timed out")
    with tool_runtime_context(ctx):
        result = json.loads(await MatrixApiTools().matrix_api_read("get_state", event_type=THREAD_TAGS_EVENT_TYPE))
        room_result = json.loads(
            await MatrixRoomTools().matrix_room("state", event_type=THREAD_TAGS_EVENT_TYPE, state_key=""),
        )
    assert result["status"] == "error"
    assert result["message"] == "Failed to fetch Matrix state event."
    assert result["response"] == "TimeoutError: state read timed out"
    assert "found" not in result
    assert room_result["status"] == "error"
    assert room_result["message"] == "Failed to fetch state event."
    assert "response" not in room_result


@pytest.mark.parametrize(
    ("failure", "expected_status"),
    [
        (nio.RoomGetEventError("Slow down", status_code="M_LIMIT_EXCEEDED"), "error"),
        (TimeoutError("root read timed out"), "error"),
        (nio.RoomGetEventError("Missing", status_code="M_NOT_FOUND"), "ok"),
        (nio.RoomGetEventError("Forbidden", status_code="M_FORBIDDEN"), "ok"),
        (None, "ok"),
    ],
    ids=["rate-limit", "transport", "absent", "forbidden", "pre-join"],
)
async def test_tag_state_distinguishes_retryable_root_failures_from_invisible_roots(
    failure: nio.RoomGetEventError | Exception | None,
    expected_status: str,
) -> None:
    """Only retryable root failures produce an error; absent and hidden roots are indistinguishable."""
    ctx = _make_context()
    tag = {**_thread_tag_state_event("$root", "topic"), "origin_server_ts": 40}
    ctx.client.room_get_state.return_value = _joined_state(ctx.room_id, tag)
    if isinstance(failure, Exception):
        ctx.client.room_get_event.side_effect = failure
    else:
        ctx.client.room_get_event.return_value = failure or nio.RoomGetEventResponse.from_dict(
            _raw_event(event_id="$root", origin_server_ts=20),
        )
    with tool_runtime_context(ctx):
        result = json.loads(
            await MatrixApiTools().matrix_api_read(
                "get_state",
                event_type=THREAD_TAGS_EVENT_TYPE,
                state_key=tag["state_key"],
            ),
        )
    ctx.client.room_get_event.assert_awaited_once_with(ctx.room_id, "$root")
    assert result["status"] == expected_status
    if expected_status == "error":
        assert result["message"] == "Failed to fetch Matrix state event."
        assert result["response"]
        assert "found" not in result
    else:
        assert result["found"] is False
        assert "response" not in result


async def test_readable_event_populates_window_timestamp_cache() -> None:
    """Checking a target's content also proves its timestamp within the same window."""
    ctx = _make_context()
    ctx.client.room_get_event.return_value = nio.RoomGetEventResponse.from_dict(
        _raw_event(event_id="$visible", origin_server_ts=40),
    )
    window = await read_room_history_window(ctx, ctx.room_id, state_events=[_visibility("joined"), _member(_USER, 30)])

    assert await window.readable_event_info("$visible") is not None
    assert await window.allows_event("$visible")
    ctx.client.room_get_event.assert_awaited_once_with(ctx.room_id, "$visible")


@pytest.mark.parametrize("has_predecessor", [True, False])
async def test_search_reports_only_local_room_hits_context_and_counts(*, has_predecessor: bool) -> None:
    """An upgraded or mixed result set cannot expose predecessor hits or their count."""
    ctx = _make_context()
    predecessor = "!old:localhost"
    create = {**_CREATE, "content": {"predecessor": {"room_id": predecessor}}} if has_predecessor else _CREATE
    ctx.client.room_get_state.return_value = nio.RoomGetStateResponse([create], ctx.room_id)
    foreign = _raw_event(event_id="$foreign", room_id=predecessor, sender="@old:localhost", origin_server_ts=100)
    missing_room = {key: value for key, value in foreign.items() if key != "room_id"}
    local = _raw_event(event_id="$local", room_id=ctx.room_id, origin_server_ts=100)
    neighbours = [foreign, local, missing_room]
    context = {
        "events_before": neighbours,
        "events_after": neighbours,
        "profile_info": {"@old:localhost": {"displayname": "Hidden"}, "@alice:localhost": {"displayname": "Alice"}},
    }
    local_page = [{"result": local, "context": context}]
    foreign_page = [{"result": foreign}, {"result": missing_room}]
    # An upgraded room's first page can be all local even though its count includes predecessor hits.
    first, second = (local_page, foreign_page) if has_predecessor else (foreign_page, local_page)
    ctx.client._send.side_effect = [_MatrixSearchResponse(105, "next", first), _MatrixSearchResponse(105, None, second)]
    ctx.client.room_get_event.side_effect = lambda *_: nio.RoomGetEventResponse.from_dict(foreign)

    with tool_runtime_context(ctx):
        api = MatrixApiTools()
        payload = json.loads(
            await api.matrix_api_read("search", search_term="needle", event_context={}, order_by="recent"),
        )
        event = json.loads(await api.matrix_api_read("get_event", event_id="$foreign"))

    assert [hit["event_id"] for hit in payload["results"]] == ["$local"]
    assert payload["count"] == 1
    assert payload["next_batch"] is None
    assert ctx.client._send.await_count == 2
    assert event["found"] is False
    hit_context = payload["results"][0]["context"]
    for key in ("events_before", "events_after"):
        assert [item["event_id"] for item in hit_context[key]] == ["$local"]
    assert list(hit_context["profile_info"]) == ["@alice:localhost"]


async def test_unrestricted_thread_history_does_not_require_a_projected_root() -> None:
    """A shared-by-default room can read a thread with a missing/redacted projected root."""
    ctx = _make_context()
    window = await read_room_history_window(ctx, ctx.room_id, state_events=[_CREATE])
    assert await window.allows_thread("$root", [make_visible_message(event_id="$reply", timestamp=40)])
    ctx.client.room_get_event.assert_not_awaited()


@pytest.mark.parametrize("lifecycle_tag", [False, True])
async def test_room_metadata_and_workflow_do_not_verify_unrelated_topic_tag_roots(*, lifecycle_tag: bool) -> None:
    """Neither an m.room.name lookup nor workflow labels need topic tags from unrelated threads."""
    ctx = _make_context()
    ctx.client.access_token = "testing"  # noqa: S105
    topic = {**_thread_tag_state_event("$unrelated", "topic"), "origin_server_ts": 40}
    legacy_topic = {**topic, "state_key": "$legacy", "content": {"tags": {"topic": topic["content"]}}}
    lifecycle = [{**_thread_tag_state_event("$visible", "resolved"), "origin_server_ts": 45}] if lifecycle_tag else []
    ctx.client.room_get_state.return_value = nio.RoomGetStateResponse(
        [
            _CREATE,
            _visibility("joined"),
            _member(_USER, 30),
            topic,
            legacy_topic,
            *lifecycle,
            {"type": "m.room.name", "state_key": "", "content": {"name": "Local room"}},
            {"type": ROOM_THREAD_MODE_EVENT_TYPE, "state_key": "", "content": {"mode": "room"}},
        ],
        ctx.room_id,
    )
    root = _raw_event(event_id="$visible", room_id=ctx.room_id, origin_server_ts=40)
    ctx.client.room_get_event.side_effect = lambda *_: nio.RoomGetEventResponse.from_dict(root)

    async def thread_page(response_class: type, _method: str, _path: str, response_data: tuple[str]) -> object:
        return response_class.from_dict({"chunk": [root]}, *response_data)

    ctx.client._send.side_effect = thread_page

    with tool_runtime_context(ctx):
        tool = MatrixRoomTools()
        name = json.loads(await tool.matrix_room("state", event_type="m.room.name"))
        ctx.client.room_get_event.assert_not_awaited()
        listing = json.loads(await tool.matrix_room("threads", workflow="done" if lifecycle_tag else "needs_you"))

    assert name["events"] == [{"state_key": "", "content": {"name": "Local room"}}]
    assert [row["thread_id"] for row in listing["threads"]] == ["$visible"]
    assert ctx.client.room_get_event.await_args_list == ([call(ctx.room_id, "$visible")] if lifecycle_tag else [])


@pytest.mark.parametrize(
    ("visibility", "first_action"),
    [("shared", "state"), ("joined", "tags"), ("invited", "threads")],
)
async def test_tag_root_timestamps_are_batched_and_reused_but_visibility_is_not(
    visibility: str,
    first_action: str,
) -> None:
    """Across tools and callers, verify each eligible root once with bounded concurrency."""
    ctx = _make_context(room_id=f"!cached-{visibility}:localhost")
    client = ctx.client
    client.access_token = "testing"  # noqa: S105
    roots = {
        f"$root-{i}": _raw_event(event_id=f"$root-{i}", room_id=ctx.room_id, origin_server_ts=20) for i in range(12)
    }
    labels = [{**_thread_tag_state_event(root, "resolved"), "origin_server_ts": 40} for root in roots]
    labels.insert(1, {**_thread_tag_state_event("$root-0", "topic"), "origin_server_ts": 40})
    pre_join_label = {**_thread_tag_state_event("$untouched", "resolved"), "origin_server_ts": 5}
    client.room_get_state.return_value = nio.RoomGetStateResponse(
        [
            _CREATE,
            _visibility(visibility, 25 if visibility == "shared" else 0),
            _member(_USER, 10),
            _member(_BRIDGE, 30),
            {"type": ROOM_THREAD_MODE_EVENT_TYPE, "state_key": "", "content": {"mode": "room"}},
            pre_join_label,
            *labels,
        ],
        ctx.room_id,
    )
    active = peak = 0

    async def get_event(_room_id: str, event_id: str) -> nio.RoomGetEventResponse:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        try:
            await asyncio.sleep(0)
            return nio.RoomGetEventResponse.from_dict(roots[event_id])
        finally:
            active -= 1

    async def thread_page(response_class: type, _method: str, _path: str, response_data: tuple[str]) -> object:
        return response_class.from_dict({"chunk": list(roots.values())}, *response_data)

    client.room_get_event.side_effect = get_event
    client._send.side_effect = thread_page
    room, tags = MatrixRoomTools(), ThreadTagsTools()

    async def read(action: str) -> list[str]:
        if action == "state":
            result = json.loads(await room.matrix_room("state", event_type=THREAD_TAGS_EVENT_TYPE))
            return [json.loads(event["state_key"])[0] for event in result["events"]]
        if action == "threads":
            result = json.loads(await room.matrix_room("threads", workflow="done", limit=len(roots)))
            return [thread["thread_id"] for thread in result["threads"]]
        result = json.loads(await tags.thread_tags("list", room_id=ctx.room_id))
        return list(result["threads"])

    with tool_runtime_context(ctx):
        assert set(await read(first_action)) == roots.keys()
        assert 1 < peak < len(roots)
        assert Counter(args.args[1] for args in client.room_get_event.await_args_list) == dict.fromkeys(roots, 1)
        client.room_get_event.reset_mock()
        assert await read("state") == [json.loads(label["state_key"])[0] for label in labels]
        assert await read("tags") == sorted(roots)
        assert set(await read("threads")) == roots.keys()
        client.room_get_event.assert_not_awaited()

    with tool_runtime_context(replace(ctx, requester_id=_BRIDGE)):
        assert await read("state") == []
        assert await read("tags") == []
        assert await read("threads") == []
    client.room_get_event.assert_not_awaited()


@pytest.mark.parametrize("failure", ["not_found", "timeout", "wrong_room", "bool_timestamp"])
async def test_unusable_root_responses_do_not_poison_the_timestamp_cache(failure: str) -> None:
    """A later state listing retries a failed lookup rather than caching the denial."""
    ctx = _make_context(room_id=f"!retry-{failure}:localhost")
    label = {**_thread_tag_state_event("$root", "topic"), "origin_server_ts": 40}
    ctx.client.room_get_state.return_value = nio.RoomGetStateResponse(
        [_CREATE, _visibility("joined"), _member(_USER, 30), label],
        ctx.room_id,
    )
    root = _raw_event(event_id="$root", room_id=ctx.room_id, origin_server_ts=35)
    invalid_timestamp = nio.RoomGetEventResponse.from_dict(root.copy())
    assert isinstance(invalid_timestamp, nio.RoomGetEventResponse)
    invalid_timestamp.event.source["origin_server_ts"] = True
    replies = {
        "not_found": nio.RoomGetEventError("missing", status_code="M_NOT_FOUND"),
        "timeout": TimeoutError(),
        "wrong_room": nio.RoomGetEventResponse.from_dict({**root, "room_id": "!other:localhost"}),
        "bool_timestamp": invalid_timestamp,
    }
    ctx.client.room_get_event.side_effect = [replies[failure], nio.RoomGetEventResponse.from_dict(root)]
    with tool_runtime_context(ctx):
        tool = MatrixRoomTools()
        for count in (0, 1, 1):
            result = json.loads(await tool.matrix_room("state", event_type=THREAD_TAGS_EVENT_TYPE))
            assert result["status"] == "ok", result
            assert result["count"] == count
    assert ctx.client.room_get_event.await_args_list == [call(ctx.room_id, "$root")] * 2


async def test_event_timestamp_lookup_works_for_a_non_weakrefable_client() -> None:
    """Slotted clients without weak references can read valid timestamps without caching."""

    @dataclass(slots=True)
    class Client:
        room_get_event: AsyncMock

    room_id = "!room:localhost"
    lookup = AsyncMock(return_value=nio.RoomGetEventResponse.from_dict(_raw_event(origin_server_ts=35)))
    client = cast("nio.AsyncClient", Client(lookup))
    assert await read_event_timestamp(client, room_id, "$evt:localhost") == 35
    assert await read_event_timestamp(client, room_id, "$evt:localhost") == 35
    assert lookup.await_count == 2


@pytest.mark.parametrize(("mixed", "page_budget"), [(False, None), (True, None), (True, 1)])
async def test_ranked_search_retries_without_predecessors_unless_out_of_pages(
    monkeypatch: pytest.MonkeyPatch,
    *,
    mixed: bool,
    page_budget: int | None,
) -> None:
    """Excluded rooms free up the rank limit without duplicating hits or discarding the final partial page."""
    if page_budget is not None:
        monkeypatch.setattr("mindroom.custom_tools.matrix_api.MAX_FILTERED_THREADS_PAGES", page_budget)
    ctx = _make_context()
    predecessor = "!old:localhost"
    create = {**_CREATE, "content": {"predecessor": {"room_id": predecessor}}}
    ctx.client.room_get_state.return_value = nio.RoomGetStateResponse([create], ctx.room_id)
    hidden = {"result": _raw_event(event_id="$foreign", room_id=predecessor)}
    first = {"result": _raw_event(event_id="$first")}
    second = {"result": _raw_event(event_id="$second")}
    ctx.client._send.side_effect = [
        _MatrixSearchResponse(150, None, [hidden, first] if mixed else [hidden]),
        _MatrixSearchResponse(2 if mixed else 1, None, [first, second] if mixed else [first]),
    ]
    caller_filter = {"not_rooms": ["!already-excluded:localhost"]} if mixed else None
    with tool_runtime_context(ctx):
        tool = MatrixApiTools()
        result = json.loads(
            await tool.matrix_api_read("search", search_term="needle", limit=2 if mixed else 1, filter=caller_filter),
        )

    expected = ["$first", "$second"] if mixed and page_budget is None else ["$first"]
    assert [hit["event_id"] for hit in result["results"]] == expected
    assert result["count"] == len(expected)
    assert result["next_batch"] is None
    assert ctx.client._send.await_count == (2 if page_budget is None else 1)
    initial_exclusions = ["!already-excluded:localhost"] if mixed else []
    for index, args in enumerate(ctx.client._send.await_args_list):
        assert not urlsplit(args.args[2]).query
        events = json.loads(args.args[3])["search_categories"]["room_events"]
        assert events["order_by"] == "rank"
        assert events["filter"].get("not_rooms", []) == initial_exclusions + ([predecessor] if index else [])
    assert caller_filter is None or caller_filter["not_rooms"] == initial_exclusions


@pytest.mark.parametrize(
    ("ranked_ids", "limit", "expected_requests", "expected_ids"),
    [
        (["$hidden", "$first"], 1, [(1, []), (2, [])], ["$first"]),
        (
            ["$predecessor", "$hidden", "$first"],
            1,
            [(1, []), (1, ["!old:localhost"]), (2, ["!old:localhost"])],
            ["$first"],
        ),
        (["$hidden"], 2, [(2, [])], []),
        (["$hidden", "$first", "$second", "$third"], 2, [(2, []), (4, [])], ["$first", "$second"]),
    ],
    ids=["hidden-local", "predecessor-then-hidden-local", "short-page", "replace-and-cap"],
)
async def test_cursorless_ranked_search_widens_full_pages_with_hidden_hits(
    ranked_ids: list[str],
    limit: int,
    expected_requests: list[tuple[int, list[str]]],
    expected_ids: list[str],
) -> None:
    """Synapse ranks bot-visible hits, applies the wire limit, and provides no next page."""
    ctx = _make_context()
    predecessor = "!old:localhost"
    ctx.client.room_get_state.return_value = nio.RoomGetStateResponse(
        [
            {**_CREATE, "content": {"predecessor": {"room_id": predecessor}}}
            if "$predecessor" in ranked_ids
            else _CREATE,
            _visibility("joined"),
            _member(_USER, 30),
        ],
        ctx.room_id,
    )
    wire_requests = []

    async def search(_cls: type, _method: str, path: str, body: str) -> _MatrixSearchResponse:
        assert not urlsplit(path).query
        room_events = json.loads(body)["search_categories"]["room_events"]
        assert room_events["order_by"] == "rank"
        wire_filter = room_events["filter"]
        wire_limit = wire_filter["limit"]
        excluded_rooms = wire_filter.get("not_rooms", [])
        wire_requests.append((wire_limit, excluded_rooms))
        hits = [
            {
                "result": _raw_event(
                    event_id=event_id,
                    room_id=room_id,
                    origin_server_ts=20 if event_id == "$hidden" else 40,
                ),
            }
            for event_id in ranked_ids
            if (room_id := predecessor if event_id == "$predecessor" else ctx.room_id) not in excluded_rooms
        ]
        return _MatrixSearchResponse(len(hits), None, hits[:wire_limit])

    ctx.client._send.side_effect = search
    with tool_runtime_context(ctx):
        result = json.loads(await MatrixApiTools().matrix_api_read("search", search_term="needle", limit=limit))

    assert [hit["event_id"] for hit in result["results"]] == expected_ids
    assert result["count"] == len(expected_ids)
    assert result["next_batch"] is None
    assert wire_requests == expected_requests


def _serve_fork_history(roots: list[tuple[str, int, str | None]], revision: str | None) -> ToolRuntimeContext:
    """Set up a projected fork history and a separate wire response for its original root."""
    encrypted = revision in {"encrypted", "undecryptable"}
    ctx = _make_context(room_id=f"!fork-{roots[0][1]}-{len(roots)}-{revision}:localhost", threads={"$fork": "$fork"})
    client = ctx.client
    client.access_token = "testing"  # noqa: S105
    state = [
        _CREATE,
        _visibility("shared", ts=31) if encrypted else _visibility("joined"),
        _member(_USER, 30),
        {"type": ROOM_THREAD_MODE_EVENT_TYPE, "state_key": "", "content": {"mode": "room"}},
    ]
    if encrypted:
        state.append({"type": "m.room.encryption", "state_key": "", "content": {"algorithm": "m.megolm.v1.aes-sha2"}})
    client.room_get_state.return_value = nio.RoomGetStateResponse(state, ctx.room_id)
    notice = _summary_notice("$title", "Inherited title", ts=55, pinned=True)
    notice = replace(
        notice,
        content={**notice.content, "m.relates_to": {"rel_type": "m.thread", "event_id": "$fork"}},
    )
    events = {"$title": _raw_event(event_id="$title", room_id=ctx.room_id, origin_server_ts=55, content=notice.content)}
    pages = {}
    for root, timestamp, parent in roots:
        content: dict[str, object] = {"msgtype": "m.text", "body": "A new topic"}
        if parent is not None:
            content[FORK_CONTENT_KEY] = {"thread_id": parent, "event_id": parent}
        events[root] = _raw_event(event_id=root, room_id=ctx.room_id, origin_server_ts=timestamp, content=content)
        messages = [make_visible_message(event_id=root, timestamp=timestamp, content=content)]
        if root == "$fork":
            if revision is not None:
                replacement: dict[str, object] = {"msgtype": "m.text", "body": "Edited fork"}
                if revision == "point-to-parent":
                    replacement[FORK_CONTENT_KEY] = {"thread_id": "$parent", "event_id": "$parent"}
                messages[0].apply_edit(
                    body="Edited fork",
                    timestamp=58,
                    latest_event_id="$root-edit",
                    content=replacement,
                )
            messages.extend([make_visible_message(event_id="$reply", timestamp=50, body="New reply"), notice])
        serve_conversation_reader(ctx.conversation_reader, messages, room_id=ctx.room_id, thread_id=root)
        pages[root] = ctx.conversation_reader.read_strict.return_value
    ctx.conversation_reader.read_strict.side_effect = lambda *, thread_id, **_: pages[thread_id]
    if encrypted:
        _serve_encrypted_fork_root(ctx, events, undecryptable=revision == "undecryptable")
    else:
        client.room_get_event.side_effect = lambda _, event_id: nio.RoomGetEventResponse.from_dict(events[event_id])
    client.room_send.return_value = nio.RoomSendResponse(event_id="$replacement", room_id=ctx.room_id)

    async def list_roots(response_class: type, _method: str, _path: str, response_data: tuple[str]) -> object:
        return response_class.from_dict({"chunk": [events["$fork"]]}, *response_data)

    client._send.side_effect = list_roots
    return ctx


def _serve_encrypted_fork_root(
    ctx: ToolRuntimeContext,
    events: dict[str, dict[str, object]],
    *,
    undecryptable: bool,
) -> None:
    wire_events = {**events, "$fork": _encrypted("fork", 45)}
    wire_events["$fork"].pop("room_id")
    client = ctx.client
    client.olm = object()

    def decrypt(event: nio.MegolmEvent) -> object:
        assert event.event_id == "$fork"
        assert event.room_id == ctx.room_id
        if undecryptable:
            raise nio.EncryptionError
        # Nio sets a room_id attribute on the clear event, but need not include it in source.
        return nio.Event.parse_decrypted_event({k: v for k, v in events["$fork"].items() if k != "room_id"})

    client.decrypt_event.side_effect = decrypt
    client.room_get_event.side_effect = lambda _, event_id: nio.RoomGetEventResponse.from_dict(wire_events[event_id])


@pytest.mark.parametrize(
    ("roots", "allowed", "revision"),
    [
        pytest.param([("$parent", 20, None), ("$fork", 45, "$parent")], False, None, id="hidden-parent"),
        pytest.param([("$parent", 20, None), ("$fork", 45, "$parent")], False, "omit", id="edited-fork"),
        pytest.param([("$parent", 20, None), ("$fork", 45, None)], False, "point-to-parent", id="added-marker"),
        pytest.param(
            [("$parent", 20, None), ("$visible", 35, None), ("$fork", 45, "$visible")],
            False,
            "point-to-parent",
            id="changed-marker",
        ),
        pytest.param([("$parent", 35, None), ("$fork", 45, "$parent")], True, None, id="visible-parent"),
        pytest.param(
            [("$parent", 20, None), ("$child", 40, "$parent"), ("$fork", 45, "$child")],
            False,
            None,
            id="hidden-grandparent",
        ),
        pytest.param([("$fork", 45, "$fork")], False, None, id="cycle"),
        pytest.param([("$fork", 45, None)], True, "encrypted", id="encrypted-non-fork"),
        pytest.param([("$parent", 20, None), ("$fork", 45, "$parent")], False, "encrypted", id="encrypted-fork"),
        pytest.param([("$fork", 45, None)], False, "undecryptable", id="undecryptable"),
    ],
)
async def test_fork_summary_requires_readable_same_room_ancestry(
    roots: list[tuple[str, int, str | None]],
    *,
    allowed: bool,
    revision: str | None,
) -> None:
    """A fork can contain only post-join messages yet inherit its title from hidden history."""
    ctx = _serve_fork_history(roots, revision)
    with tool_runtime_context(ctx):
        thread = json.loads(await MatrixMessageTools().matrix_message("read", thread_id="$fork"))
        listing = json.loads(await MatrixRoomTools().matrix_room("threads", include_summaries=True))
        title = json.loads(await MatrixApiTools().matrix_api_read("get_event", event_id="$title"))
        if revision != "undecryptable":
            write = json.loads(await ThreadSummaryTools().set_thread_summary("Replacement title", thread_id="$fork"))
            assert write["status"] == ("ok" if allowed else "error"), write
            if not allowed:
                assert write["message"] == "Thread history is not fully visible to the requester."

    assert thread["status"] == "ok", thread
    visible_ids = {item["event_id"] for item in thread["messages"]}
    assert "$reply" in visible_ids
    assert ("$fork" in visible_ids) is (revision != "undecryptable")
    assert ("$title" in visible_ids) is allowed
    (row,) = listing["threads"]
    assert row["thread_id"] == "$fork"
    assert row.get("summary") == ("Inherited title" if allowed else None)
    assert row.get("summary_pinned") is (True if allowed else None)
    assert title["found"] is allowed
    if revision in {"encrypted", "undecryptable"}:
        ctx.client.decrypt_event.assert_called()


async def test_thread_targets_do_not_resolve_hidden_replies() -> None:
    """Hidden and missing replies cannot disclose a root; visible replies in an old thread still work."""
    ctx = _make_context(
        room_id="!reply-visibility:localhost",
        threads=dict.fromkeys(("$old_root", "$pre_join_reply", "$post_join_plain"), "$old_root"),
    )
    client = ctx.client
    client.room_get_state.return_value = _joined_state(ctx.room_id)
    relation = {"rel_type": "m.thread", "event_id": "$old_root"}
    content = {"msgtype": "m.text", "body": "Reply", "m.relates_to": relation}
    timestamps = {"$old_root": 10, "$pre_join_reply": 20, "$post_join_reply": 40}
    events = {
        event_id: _raw_event(
            event_id=event_id,
            room_id=ctx.room_id,
            origin_server_ts=timestamp,
            content=content if event_id != "$old_root" else None,
        )
        for event_id, timestamp in timestamps.items()
    }
    derived_relations = {
        "$post_join_edit": {"rel_type": "m.replace", "event_id": "$pre_join_reply"},
        "$post_join_plain": {"m.in_reply_to": {"event_id": "$pre_join_reply"}},
        "$post_join_nested": {"m.in_reply_to": {"event_id": "$post_join_plain"}},
    }
    for event_id, relates_to in derived_relations.items():
        content = {"msgtype": "m.text", "body": "Related message"}
        events[event_id] = _raw_event(
            event_id=event_id,
            room_id=ctx.room_id,
            origin_server_ts=50,
            content={
                **content,
                "m.relates_to": relates_to,
                **({"m.new_content": content} if event_id == "$post_join_edit" else {}),
            },
        )
    events["$hidden_title"] = _raw_event(
        event_id="$hidden_title",
        room_id=ctx.room_id,
        origin_server_ts=55,
        content={**_summary_notice("$hidden_title", "Hidden title", ts=55).content, "m.relates_to": relation},
    )
    hidden_ids = (*derived_relations, "$hidden_title")
    client.room_get_event.side_effect = lambda _, event_id: (
        nio.RoomGetEventResponse.from_dict(events[event_id])
        if event_id in events
        else nio.RoomGetEventError("Missing", status_code="M_NOT_FOUND")
    )
    reader = ctx.conversation_reader
    empty = reader.read_strict.return_value
    serve_conversation_reader(
        reader,
        [make_visible_message(event_id=key, timestamp=ts, body="Message") for key, ts in timestamps.items()],
        room_id=ctx.room_id,
        thread_id="$old_root",
    )
    history = reader.read_strict.return_value
    reader.read_strict.side_effect = lambda *, thread_id, **_: history if thread_id == "$old_root" else empty
    messages, tags, summaries = MatrixMessageTools(), ThreadTagsTools(), ThreadSummaryTools()
    with tool_runtime_context(ctx):
        for event_id, root_id, expected in (
            ("$pre_join_reply", "$pre_join_reply", []),
            ("$missing", "$missing", []),
            ("$old_root", "$old_root", ["$post_join_reply"]),
            ("$post_join_reply", "$old_root", ["$post_join_reply"]),
            *((event_id, event_id, []) for event_id in hidden_ids),
        ):
            read = json.loads(await messages.matrix_message("read", thread_id=event_id))
            assert read["status"] == "ok", read
            assert read["thread_id"] == root_id
            assert [message["event_id"] for message in read["messages"]] == expected

        for action in ("list", "tag", "untag"):
            hidden = json.loads(await tags.thread_tags(action, tag="topic", thread_id="$pre_join_reply"))
            missing = json.loads(await tags.thread_tags(action, tag="topic", thread_id="$missing"))
            assert hidden["thread_id"] == "$pre_join_reply"
            assert missing["status"] == "error"
            assert {**hidden, "thread_id": "$missing"} == missing
            if action == "list":
                for event_id in hidden_ids:
                    hidden_hop = json.loads(await tags.thread_tags("list", tag="topic", thread_id=event_id))
                    assert hidden_hop == {**missing, "thread_id": event_id}

        hidden = json.loads(await summaries.set_thread_summary("New title", thread_id="$pre_join_reply"))
        missing = json.loads(await summaries.set_thread_summary("New title", thread_id="$missing"))
        assert hidden["thread_id"] == "$pre_join_reply"
        assert missing["status"] == "error"
        assert {**hidden, "thread_id": "$missing"} == missing


async def test_redaction_dry_run_cannot_distinguish_hidden_from_missing_targets() -> None:
    """Pre-join events and later state, edits and titles derived from them look absent."""
    ctx = _make_context()
    client = ctx.client
    client.room_get_state.return_value = _joined_state(ctx.room_id)
    title = _summary_notice("$title", "Derived title", ts=45)
    tagged = _thread_tag_state_event("$old", "topic")
    events = {
        "$old": _raw_event(event_id="$old", origin_server_ts=20),
        "$tag": {**_raw_event(event_id="$tag", origin_server_ts=45), **tagged},
        "$edit": _raw_event(
            event_id="$edit",
            origin_server_ts=45,
            content={
                "msgtype": "m.text",
                "body": "Edited",
                "m.relates_to": {"rel_type": "m.replace", "event_id": "$old"},
            },
        ),
        "$title": _raw_event(
            event_id="$title",
            origin_server_ts=45,
            content={**title.content, "m.relates_to": {"rel_type": "m.thread", "event_id": "$old"}},
        ),
    }
    client.room_get_event.side_effect = lambda _, event_id: (
        nio.RoomGetEventResponse.from_dict(events[event_id])
        if event_id in events
        else nio.RoomGetEventError("No event", status_code="M_FORBIDDEN" if event_id == "$forbidden" else "M_NOT_FOUND")
    )
    api = MatrixApiTools()
    with tool_runtime_context(ctx):
        missing = json.loads(await api.matrix_api_write("redact", event_id="$missing", dry_run=True))
        assert missing["status"] == "error"
        for event_id in ("$old", "$forbidden", "$tag", "$edit", "$title"):
            result = json.loads(await api.matrix_api_write("redact", event_id=event_id, dry_run=True))
            assert result["target_event_id"] == event_id
            assert {**result, "target_event_id": "$missing"} == missing
    client.room_redact.assert_not_awaited()


@pytest.mark.parametrize("edited", [False, True])
async def test_summary_requires_the_original_content_of_an_edited_root(*, edited: bool) -> None:
    """An unreadable original cannot prove a title's ancestry; unedited roots need no point read."""
    ctx = _make_context()
    ctx.client.room_get_event.return_value = nio.RoomGetEventError("Missing", status_code="M_NOT_FOUND")
    window = await read_room_history_window(ctx, ctx.room_id, state_events=[_visibility("joined"), _member(_USER, 30)])
    root = replace(make_visible_message(event_id="$root", timestamp=40), edited_timestamp=45 if edited else None)

    assert await window.allows_thread("$root", [root]) is (not edited)
    if edited:
        ctx.client.room_get_event.assert_awaited_once_with(ctx.room_id, "$root")
    else:
        ctx.client.room_get_event.assert_not_awaited()


async def test_explicit_message_read_reuses_history_window() -> None:
    """Normalization and the subsequent read use the same room-state snapshot."""
    ctx = _make_context(room_id="!single-history-snapshot:localhost")
    with tool_runtime_context(ctx):
        result = json.loads(await MatrixMessageTools().matrix_message("read", thread_id="$root"))

    assert result["status"] == "ok", result
    ctx.client.room_get_state.assert_awaited_once_with(ctx.room_id)
