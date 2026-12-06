"""Matrix tools use the requester's history, not the bot's earlier join."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any
from urllib.parse import urlsplit

import nio
import pytest

from mindroom.constants import ROOM_THREAD_MODE_EVENT_TYPE
from mindroom.custom_tools.matrix_api import MatrixApiTools, _MatrixSearchResponse
from mindroom.custom_tools.matrix_message import MatrixMessageTools
from mindroom.custom_tools.matrix_room import MatrixRoomTools
from mindroom.custom_tools.thread_summary import ThreadSummaryTools
from mindroom.custom_tools.thread_tags import ThreadTagsTools
from mindroom.thread_tags import THREAD_TAGS_EVENT_TYPE
from mindroom.tool_system.runtime_context import tool_runtime_context
from tests.conftest import make_relation_lookup, make_visible_message, serve_conversation_reader
from tests.test_matrix_api_tool import _make_context, _raw_event
from tests.test_matrix_room_tool import _make_bundled_replacement, _summary_notice
from tests.test_thread_tags import _thread_tag_state_event

pytestmark = pytest.mark.asyncio

_USER = "@user:localhost"
_BRIDGE = "@bridge:localhost"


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


def _visibility(visibility: str, ts: object = 10) -> dict[str, object]:
    return {
        "type": "m.room.history_visibility",
        "state_key": "",
        "origin_server_ts": ts,
        "content": {"history_visibility": visibility},
    }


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
    assert [option["event_id"] for option in thread["edit_options"]] == visible[::-1]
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
        [nio.Event.parse_event(_raw_event(origin_server_ts=ts, event_id=f"$t-{ts}")) for ts in (22, 15)],
        "",
        None,
    )
    tool = MatrixMessageTools()
    with tool_runtime_context(ctx):
        first = json.loads(await tool.matrix_message("read", thread_id="room"))
        ctx.client.room_get_event.assert_not_awaited()
        assert [event["event_id"] for event in first["messages"]] == ["$t-15", "$t-22"]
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
