"""Matrix tools use the requester's history, not the bot's earlier join."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import replace
from typing import Any, Literal
from unittest.mock import call
from urllib.parse import urlsplit

import nio
import pytest

from mindroom.config.matrix import MindRoomUserConfig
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


_CREATE = {"type": "m.room.create", "state_key": "", "content": {}}


@pytest.mark.parametrize("visibility", ["joined", "shared"])
async def test_get_event_sanitizes_nested_history_without_mutating_the_source(visibility: str) -> None:
    """Unsigned predecessor and bundle payloads must independently pass the history check."""
    ctx = _make_context()
    ctx.client.room_get_state.return_value = nio.RoomGetStateResponse(
        [_CREATE, _visibility(visibility), _member(_USER, 30)],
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


@pytest.mark.parametrize(
    ("visibility", "changed", "expected_lookups"),
    [
        ("joined", False, 1),
        ("shared", False, 0),
        ("shared", True, 1),
    ],
)
async def test_short_timeline_does_not_publish_edits_of_hidden_originals(
    visibility: str,
    changed: bool,
    expected_lookups: int,
) -> None:
    """An edit's newer timestamp cannot make an omitted original visible."""
    ctx = _make_context(room_id=f"!short-{visibility}-{changed}:localhost")
    policy = _visibility(visibility, 30 if changed else 10)
    if changed:
        policy["unsigned"] = {"prev_content": {"history_visibility": "joined"}}
    ctx.client.room_get_state.return_value = nio.RoomGetStateResponse(
        [_CREATE, policy, _member(_USER, 30)],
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
        _raw_event(event_id="$original", origin_server_ts=20),
    )
    with tool_runtime_context(ctx):
        result = json.loads(await MatrixMessageTools().matrix_message("read", thread_id="room", limit=1))
    assert [msg["event_id"] for msg in result["messages"]] == ([] if expected_lookups else ["$original"])
    assert ctx.client.room_get_event.await_count == expected_lookups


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
    """Dry runs and sends both reject old targets; unrestricted rooms skip history lookups."""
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
        ctx.client.room_get_state.return_value = nio.RoomGetStateResponse([_CREATE, _visibility("shared")], ctx.room_id)
        shared = await tool.matrix_api_write("send_event", event_type=event_type, content=content("$old"))
        assert json.loads(shared)["status"] == "ok"
        ctx.client.room_get_event.assert_not_awaited()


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
            ctx.client.room_get_state.return_value = nio.RoomGetStateResponse(room_state[1:], ctx.room_id)
            first = json.loads(await tool.matrix_room("threads", limit=1, workflow=workflow))
            cursor = first["next_token"]
            assert cursor == "next"
            ctx.client.room_get_state.reset_mock()
            ctx.client.room_get_state.return_value = nio.RoomGetStateResponse(room_state, ctx.room_id)
        result = json.loads(await tool.matrix_room("threads", limit=1, workflow=workflow, page_token=cursor))
    assert [row["thread_id"] for row in result["threads"]] == ["$visible"]
    assert ctx.client._send.await_count == 2
    ctx.client.room_get_state.assert_awaited_once_with(ctx.room_id)
