"""Exercise the merged thread readers against Matrix wire pages and continuation tokens."""

from __future__ import annotations

import json
import re
from time import monotonic
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, Mock, patch
from urllib.parse import parse_qs, unquote, urlsplit

import nio
import pytest
from aiohttp import ClientConnectionError

from mindroom.matrix import room_thread_reads as reads
from mindroom.matrix.event_types import POLL_START_EVENT_TYPES
from mindroom.matrix.room_thread_pages import RoomThreadsPageError, ThreadRootEvent
from mindroom.matrix.room_thread_reads import enumerate_room_thread_root_ids
from mindroom.matrix_content_keys import (
    CALL_CONTENT_KEY,
    CONVERSATION_CONTENT_KEY,
    ROOM_THREAD_MODE_EVENT_TYPE,
    ROUTE_EVENT_TYPE,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from aioresponses import aioresponses


pytestmark = pytest.mark.asyncio

_ROOM = "!room:example.org"
_AGENT = "@mindroom_alerts:example.org"


async def _get_room_threads_page(
    client: nio.AsyncClient,
    room_id: str,
    *,
    limit: int,
    page_token: str | None = None,
    include_standalone_roots: bool | None = None,
    workflow: str | None = None,
) -> tuple[list[ThreadRootEvent], str | None]:
    """Return the roots and cursor for the pagination assertions below."""
    roots, cursor, _ = await reads.get_room_threads_listing(
        client,
        room_id,
        limit=limit,
        page_token=page_token,
        include_standalone_roots=include_standalone_roots,
        workflow=workflow,
        paginate=True,
    )
    return roots, cursor


def _message(name: str, ts: int = 1, **content: object) -> dict[str, Any]:
    return {
        "event_id": f"${name}",
        "type": "m.room.message",
        "origin_server_ts": ts,
        "sender": _AGENT,
        "room_id": _ROOM,
        "content": {"msgtype": "m.text", "body": name, **content},
    }


def _native(name: str, activity: int) -> dict[str, Any]:
    return {
        **_message(name),
        "unsigned": {"m.relations": {"m.thread": {"count": 1, "latest_event": {"origin_server_ts": activity}}}},
    }


def _encrypted(name: str, ts: int, **extra: object) -> dict[str, Any]:
    return {
        **_message(name, ts),
        "type": "m.room.encrypted",
        **extra,
        "content": {
            "algorithm": "m.megolm.v1.aes-sha2",
            "sender_key": "test-key",
            "device_id": "TEST",
            "session_id": "test-session",
            "ciphertext": "test-ciphertext",
        },
    }


def _page(*chunk: dict[str, Any], end: str | None = None) -> dict[str, Any]:
    return {"chunk": list(chunk), "start": "head", **({"end": end} if end is not None else {})}


def _matrix(
    native: dict[str | None, dict[str, Any]],
    messages: dict[str | None, dict[str, Any]],
    *,
    mode: object = "thread",
    events: dict[str, dict[str, Any]] | None = None,
) -> Mock:
    """Parse actual nio responses while scripting the wire pages served for each from token."""

    async def send(response_class: type, method: str, path: str, response_data: tuple[str]) -> object:
        url = urlsplit(path)
        query = parse_qs(url.query)
        token = query.get("from", [None])[0]
        assert method == "GET"
        if "/event/" in url.path:
            event_id = unquote(url.path.rsplit("/", 1)[-1])
            body = (events or {}).get(event_id) or next(
                item
                for page in (*native.values(), *messages.values())
                for item in page.get("chunk", ())
                if item.get("event_id") == event_id
            )
        elif url.path.endswith("/messages"):
            assert query["dir"] == ["b"]
            assert query["limit"] == ["100"]
            assert json.loads(query["filter"][0]) == {
                "types": ["m.room.message", "m.room.encrypted", *POLL_START_EVENT_TYPES],
            }
            body = messages[token]
        else:
            assert url.path.endswith("/threads")
            body = native[token]
        return response_class.from_dict(body, *response_data)

    state = (
        mode
        if isinstance(mode, nio.ErrorResponse)
        else nio.RoomGetStateEventResponse(
            content={"mode": mode},
            room_id=_ROOM,
            event_type=ROOM_THREAD_MODE_EVENT_TYPE,
            state_key="",
        )
    )
    return Mock(
        _send=AsyncMock(side_effect=send),
        user_id=_AGENT,
        access_token="test-token",  # noqa: S106
        room_get_state_event=AsyncMock(return_value=state),
        olm=None,
    )


async def test_standalone_classification_uses_relations_redactions_and_local_notice_content() -> None:
    """Synthesize actual top-level conversation roots, not replies, redactions or internal notices."""

    def edited(root: dict[str, Any], *, shape: str | None = None, **content: object) -> dict[str, Any]:
        edit = _message(
            "edit",
            **{"m.new_content": content, "m.relates_to": {"rel_type": "m.replace", "event_id": root["event_id"]}},
        )
        return {**root, "unsigned": {"m.relations": {"m.replace": {shape: edit} if shape else edit}}}

    ordinary = [
        _message(kind, msgtype=kind, url="mxc://example.org/content")
        for kind in ("m.text", "m.image", "m.audio", "org.example.custom")
    ] + [edited(_message("finished", msgtype="m.notice"), msgtype="m.text")]
    conversation = _message("conversation", msgtype="m.notice", **{CONVERSATION_CONTENT_KEY: True})
    call = _message("call", msgtype="m.notice", **{CALL_CONTENT_KEY: {"call_id": "call-1"}})
    custom_sender = "@alerts:example.org"
    accepted = [
        *ordinary,
        conversation,
        {**conversation, "event_id": "$mixed-case-agent", "sender": "@MindRoom_alerts:example.org"},
        {**conversation, "event_id": "$custom-sender", "sender": custom_sender},
        {**call, "sender": custom_sender},
    ]
    accepted.extend(
        edited(
            _message(f"edited-{shape}", msgtype="m.notice"),
            shape=shape,
            msgtype="m.notice",
            **{CONVERSATION_CONTENT_KEY: True},
        )
        for shape in (None, "event", "latest_event")
    )
    rejected = [
        {**_message("status", msgtype="m.notice"), "sender": custom_sender},
        edited(_message("now-status"), msgtype="m.notice"),
        {**_message("fake-call", msgtype="m.notice", **{CALL_CONTENT_KEY: {"call_id": ""}}), "sender": custom_sender},
        {**conversation, "event_id": "$foreign", "sender": "@mindroom_alerts:elsewhere.org"},
        {**conversation, "event_id": "$foreign-custom", "sender": "@alerts:elsewhere.org"},
        {**call, "event_id": "$foreign-call", "sender": "@alerts:elsewhere.org"},
        {
            **edited(
                _message("different-author", msgtype="m.notice"),
                msgtype="m.notice",
                **{CONVERSATION_CONTENT_KEY: True},
            ),
            "sender": "@mindroom_other:example.org",
        },
        {**_message("redacted"), "unsigned": {"redacted_because": {}}},
        {**_message("stripped"), "redacted_because": {}, "content": {}},
        _native("bundled", 9),
        *(
            _message(rel, **{"m.relates_to": {"rel_type": rel, "event_id": "$other"}})
            for rel in ("m.thread", "m.replace", "m.annotation", "m.reference")
        ),
        *(
            _message(rel, **{"m.relates_to": {rel: {"event_id": "$other"}}})
            for rel in ("m.in_reply_to", "io.mindroom.in_reply_to")
        ),
    ]
    client = _matrix({None: {"chunk": []}}, {None: _page(*accepted, *rejected)})

    assert await enumerate_room_thread_root_ids(client, _ROOM, include_standalone_roots=True) == (
        [root["event_id"] for root in accepted],
        False,
    )
    client.user_id = "not-a-matrix-id:example.org"
    assert await enumerate_room_thread_root_ids(client, _ROOM, include_standalone_roots=True) == (
        [root["event_id"] for root in ordinary],
        False,
    )


@pytest.mark.parametrize("buffered", [False, True])
async def test_encrypted_standalone_reads_use_nio_transport_without_nio_replacing_wire_events(
    buffered: bool,
    aioresponse_factory: type[aioresponses],
) -> None:
    """Classify local plaintext and encrypted edits, while returning only the original wire envelope."""
    edit = _encrypted("edit", 6)
    unsigned = {"m.relations": {"m.replace": {"latest_event": edit}}}
    candidates = [_encrypted("notice", 5, unsigned=unsigned), _encrypted("route", 4), _encrypted("opaque", 3)]
    # The Matrix room-scoped API can omit room_id on timeline events and bundled edits.
    for item in [*candidates, edit]:
        item.pop("room_id")
    clear = {
        "$notice": _message("notice", 5, msgtype="m.notice"),
        "$edit": _message("edit", 6, **{"m.new_content": {"msgtype": "m.notice", CONVERSATION_CONTENT_KEY: True}}),
        "$route": {**_message("route", 4), "type": ROUTE_EVENT_TYPE},
    }

    def decrypt(event: nio.MegolmEvent) -> object:
        assert event.room_id == _ROOM
        if event.event_id not in clear:
            raise nio.EncryptionError
        return nio.Event.parse_event(clear[event.event_id])

    client = nio.AsyncClient("https://example.org", _AGENT)
    try:
        client.access_token = "test-token"  # noqa: S105
        client.user_id = _AGENT
        with (
            aioresponse_factory() as http,
            patch.object(client, "olm", new=Mock()),
            patch.object(client, "decrypt_event", side_effect=decrypt),
            patch.object(client, "_handle_messages_response", side_effect=AssertionError("decrypted at transport")),
        ):
            http.get(re.compile(r".*/threads\?"), payload={"chunk": []})
            if buffered:
                http.get(re.compile(r".*/event/.*notice(?:\?|$)"), payload=candidates[0])
                candidates.insert(0, _message("first", 7))
            http.get(re.compile(r".*/messages\?"), payload=_page(*candidates))
            roots, token = await _get_room_threads_page(client, _ROOM, limit=1, include_standalone_roots=True)
            if buffered:
                assert [event.event_id for event in roots] == ["$first"]
                assert token is not None
                roots, token = await _get_room_threads_page(client, _ROOM, limit=1, page_token=token)
    finally:
        await client.close()
    assert token is None
    (root,) = roots
    assert isinstance(root, nio.MegolmEvent)
    assert root.event_id == "$notice"
    assert root.source["unsigned"] == unsigned


@pytest.mark.parametrize("missing", ["sender_key", "session_id"])
async def test_missing_megolm_keys_are_not_sent_to_decryption(missing: str) -> None:
    """A malformed ciphertext root is dropped and a malformed edit falls back to the original content."""
    opaque = _encrypted("opaque", 30)
    edit = _encrypted("edit", 40)
    opaque["content"][missing] = edit["content"][missing] = ""
    notice = _message("notice", 20, msgtype="m.notice", **{CONVERSATION_CONTENT_KEY: True})
    notice["unsigned"] = {"m.relations": {"m.replace": edit}}
    client = _matrix({None: {"chunk": []}}, {None: _page(opaque, notice)})
    client.olm = Mock()
    client.decrypt_event = Mock(side_effect=AssertionError("nio requires nonempty Megolm keys"))

    roots, token = await _get_room_threads_page(client, _ROOM, limit=5)
    assert [event.event_id for event in roots] == ["$notice"]
    assert token is None
    client.decrypt_event.assert_not_called()


async def test_enumeration_merges_new_alerts_even_when_native_threads_fill_the_cap() -> None:
    """Advance empty history pages and preserve the native-before-standalone tie break."""
    client = _matrix(
        {None: {"chunk": [_native("native-1", 7), _native("native-2", 4)], "next_batch": "old"}},
        {None: _page(end="empty"), "empty": _page(_message("alert", 9), _message("tie", 7), _message("older", 2))},
    )
    assert await enumerate_room_thread_root_ids(client, _ROOM, max_thread_roots=2, include_standalone_roots=True) == (
        ["$alert", "$native-1"],
        True,
    )
    assert client._send.await_count == 3


@pytest.mark.parametrize("tail_ts", [4, 9])
async def test_native_cap_cuts_off_at_tail_even_with_backdated_events(tail_ts: int) -> None:
    """A cutoff reports unread history, but an out-of-order early timestamp does not trigger it."""
    notices = [_message("backdated", msgtype="m.notice"), _message("status", tail_ts, msgtype="m.notice")]
    client = _matrix(
        {None: {"chunk": [_native("native", 5)]}},
        {None: _page(*notices, end="older"), "older": _page(_message("alert", 8))},
    )
    ids, truncated = await enumerate_room_thread_root_ids(
        client,
        _ROOM,
        max_thread_roots=1,
        include_standalone_roots=True,
    )
    assert (ids, truncated) == (["$alert" if tail_ts > 5 else "$native"], True)


@pytest.mark.parametrize("repeat", [True, False])
async def test_enumeration_reports_truncated_on_repeated_tokens_or_page_bound(
    repeat: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A scan that cannot prove exhaustion must report a partial result."""
    if not repeat:
        monkeypatch.setattr(reads, "_MAX_STANDALONE_ROOT_SCAN_PAGES", 2)
    client = _matrix(
        {None: {"chunk": []}},
        {None: _page(_message("alert"), end="back"), "back": _page(end="back" if repeat else "older")},
    )
    assert await enumerate_room_thread_root_ids(client, _ROOM, include_standalone_roots=True) == (["$alert"], True)
    assert client._send.await_count == 3


@pytest.mark.parametrize("with_native", [False, True])
async def test_first_page_sorts_roots_across_fetched_history_pages(with_native: bool) -> None:
    """An old root in the first wire page cannot outrank newer roots already fetched from page two."""
    notices = [_message(f"notice-{i}", 110, msgtype="m.notice") for i in range(99)]
    native = [_native("native", 199)] if with_native else []
    alerts = [_message("alert", 80)] if with_native else [_message("alert", 100), _message("next", 99)]
    client = _matrix(
        {None: {"chunk": native}},
        {None: _page(_message("backdated", 1), *notices, end="older"), "older": _page(*alerts)},
    )
    roots, cursor = await _get_room_threads_page(client, _ROOM, limit=2)
    assert [root.event_id for root in roots] == (["$native", "$alert"] if with_native else ["$alert", "$next"])
    assert client._send.await_count == 3  # No point fetches for roots already read this call.
    assert cursor is not None
    roots, cursor = await _get_room_threads_page(client, _ROOM, limit=1, page_token=cursor)
    assert ([root.event_id for root in roots], cursor) == (["$backdated"], None)
    assert client._send.await_count == 4


async def test_reply_to_buffered_native_root_does_not_repeat_listed_root() -> None:
    """A reply can move an unread thread ahead of a listed thread on the server."""
    first, second = _native("first", 80), _native("second", 60)
    native = {None: {"chunk": [first, second]}}
    client = _matrix(native, {None: _page(_message("standalone", 100))})
    roots, cursor = await _get_room_threads_page(client, _ROOM, limit=2)
    assert [root.event_id for root in roots] == ["$standalone", "$first"]
    assert cursor is not None
    native[None] = {"chunk": [_native("second", 110), first]}
    roots, cursor = await _get_room_threads_page(client, _ROOM, limit=2, page_token=cursor)
    assert ([root.event_id for root in roots], cursor) == (["$second"], None)
    assert roots[0].source["unsigned"] == _native("second", 110)["unsigned"]
    assert client._send.await_count == 3


@pytest.mark.parametrize("ignored_sender", [False, True])
async def test_native_root_continuation_uses_threads_ignore_filtering(ignored_sender: bool) -> None:
    """Only /threads preserves ignored-sender roots and filters their ignored replies from the count."""
    native = _native("native", 20)
    if ignored_sender:
        native["content"] = {}
    not_a_root = {**_message("stripped-message", 40), "content": {}}
    client = _matrix({None: {"chunk": [native]}}, {None: _page(not_a_root, _message("alert", 30))})

    roots, cursor = await _get_room_threads_page(client, _ROOM, limit=1)
    assert [root.event_id for root in roots] == ["$alert"]
    assert cursor is not None
    roots, cursor = await _get_room_threads_page(client, _ROOM, limit=1, page_token=cursor)
    (root,) = roots
    assert isinstance(root, nio.BadEvent if ignored_sender else nio.Event)
    assert root.event_id == "$native"
    assert root.source["unsigned"] == native["unsigned"]
    assert cursor is None
    assert all("/event/" not in call.args[2] for call in client._send.await_args_list)


async def test_interleaved_pages_keep_order_and_allow_varying_limits() -> None:
    """Keep native ties in wire order, and standalone ties in descending event-ID order."""
    native = [_native("a", 80), _native("z", 80), _native("c", 60), _native("d", 30)]
    client = _matrix(
        {None: {"chunk": native[:2], "next_batch": "t2"}, "t2": {"chunk": native[2:]}},
        {
            None: _page(_message("top", 90), native[0], _message("m", 80), _message("n", 80), end="m2"),
            "m2": _page(_message("middle", 40), _message("bottom", 20)),
        },
    )
    cursor = None
    for limit, expected in [
        (1, ["$top"]),
        (3, ["$a", "$z", "$n"]),
        (2, ["$m", "$c"]),
        (5, ["$middle", "$d", "$bottom"]),
    ]:
        roots, cursor = await _get_room_threads_page(client, _ROOM, limit=limit, page_token=cursor)
        assert [root.event_id for root in roots] == expected
    assert cursor is None
    paths = [call.args[2] for call in client._send.await_args_list]
    assert sum("/messages?" in path for path in paths) == 2
    assert [parse_qs(urlsplit(path).query)["limit"][0] for path in paths if "/threads?" in path] == [
        "1",
        "3",
        "3",
        "3",
        "5",
    ]
    client.room_get_state_event.assert_awaited_once_with(_ROOM, ROOM_THREAD_MODE_EVENT_TYPE, state_key="")


@pytest.mark.parametrize("empty", [False, True])
async def test_message_scan_advances_past_empty_or_capped_pages(empty: bool) -> None:
    """No eligible roots in one call does not cause the next call to reopen history."""
    pages = (
        {f"m{i}": _page(_native(f"reply-{i}", 100), end=f"m{i + 1}") for i in range(5)}
        if not empty
        else {"m0": _page(end="m5")}
    )
    client = _matrix(
        {None: {"chunk": [_native("native", 30)]}},
        {None: pages.pop("m0"), **pages, "m5": _page(_message("alert", 100))},
    )
    roots, cursor = await _get_room_threads_page(client, _ROOM, limit=1)
    assert [root.event_id for root in roots] == (["$alert"] if empty else ["$native"])
    assert cursor is not None
    roots, cursor = await _get_room_threads_page(client, _ROOM, limit=1, page_token=cursor)
    assert ([root.event_id for root in roots], cursor) == (["$native" if empty else "$alert"], None)


@pytest.mark.parametrize("change", ["redacted", "redacted with replies", "missing", "ignored", "unmarked notice"])
async def test_buffered_standalone_that_no_longer_qualifies_is_replaced(change: str) -> None:
    """Retry the page fill after a point read proves its buffered candidate should not be shown."""
    root = _message("stale", 80)
    live = {
        "redacted": {**root, "content": {}, "unsigned": {"redacted_because": {}}},
        "redacted with replies": {**_native("stale", 90), "redacted_because": {}, "content": {}},
        "missing": {"errcode": "M_NOT_FOUND", "error": "No such event"},
        "ignored": {"errcode": "M_SENDER_IGNORED", "error": "Sender ignored"},
        "unmarked notice": _message("stale", 80, msgtype="m.notice"),
    }[change]
    client = _matrix(
        {None: {"chunk": []}},
        {
            None: _page(_message("first", 100), root, _message("status", 10, msgtype="m.notice"), end="older"),
            "older": _page(_message("next", 5)),
        },
        events={"$stale": live},
    )
    roots, cursor = await _get_room_threads_page(client, _ROOM, limit=1)
    assert [event.event_id for event in roots] == ["$first"]
    assert cursor is not None
    assert client._send.await_count == 2
    roots, cursor = await _get_room_threads_page(client, _ROOM, limit=1, page_token=cursor)
    assert ([event.event_id for event in roots], cursor) == (["$next"], None)
    assert "/event/" in client._send.await_args_list[2].args[2]
    assert "/messages?" in client._send.await_args_list[3].args[2]


async def test_listed_standalone_receiving_a_reply_does_not_reappear_as_native() -> None:
    """A later /threads page can contain a listed standalone alert, now with replies."""
    client = _matrix(
        {
            None: {"chunk": [_native("native", 50)], "next_batch": "t2"},
            "t2": {"chunk": [_native("alert", 105), _native("older", 30)]},
        },
        {None: _page(_message("alert", 100))},
    )
    roots, cursor = await _get_room_threads_page(client, _ROOM, limit=1)
    assert [root.event_id for root in roots] == ["$alert"]
    assert cursor is not None
    roots, cursor = await _get_room_threads_page(client, _ROOM, limit=2, page_token=cursor)
    assert ([root.event_id for root in roots], cursor) == (["$native", "$older"], None)
    assert client._send.await_count == 4


async def test_retry_keeps_both_streams_and_the_underlying_cursor_unchanged() -> None:
    """A failed call after native top-up cannot consume either buffer or advance the input token."""
    messages = {
        None: _page(_message("first", 100), _message("promoted", 40), end="m2"),
        "m2": {"errcode": "M_LIMIT_EXCEEDED", "error": "Slow down", "retry_after_ms": 321},
    }
    client = _matrix(
        {
            None: {"chunk": [_native("native", 60)], "next_batch": "t2"},
            "t2": {"chunk": [_native("promoted", 80), _native("older", 70)]},
        },
        messages,
    )
    roots, cursor = await _get_room_threads_page(client, _ROOM, limit=1)
    assert [root.event_id for root in roots] == ["$first"]
    assert cursor is not None
    with pytest.raises(RoomThreadsPageError, match="Slow down") as exc:
        await _get_room_threads_page(client, _ROOM, limit=4, page_token=cursor)
    assert (exc.value.errcode, exc.value.retry_after_ms) == ("M_LIMIT_EXCEEDED", 321)
    messages["m2"] = _page(_message("alert", 90))
    for _ in range(2):
        roots, token = await _get_room_threads_page(client, _ROOM, limit=4, page_token=cursor)
        assert ([root.event_id for root in roots], token) == (["$alert", "$promoted", "$older", "$native"], None)
    starts = [parse_qs(urlsplit(call.args[2]).query).get("from", [None])[0] for call in client._send.await_args_list]
    assert starts == [None, None, None, "t2", "m2", None, "t2", "m2", None, "t2", "m2"]


@pytest.mark.parametrize(
    "mode",
    ["room", "thread", "mixed", None, nio.RoomGetStateEventError(message="No setting", status_code="M_NOT_FOUND")],
)
async def test_first_page_only_excludes_standalone_in_room_mode(mode: object) -> None:
    """Only an explicit room mode disables synthesis; a missing setting is not an error."""
    client = _matrix({None: {"chunk": []}}, {None: _page(_message("alert"))}, mode=mode)
    roots, token = await _get_room_threads_page(client, _ROOM, limit=5)
    assert [root.event_id for root in roots] == ([] if mode == "room" else ["$alert"])
    assert token is None
    client.room_get_state_event.assert_awaited_once()
    assert client._send.await_count == (1 if mode == "room" else 2)


@pytest.mark.parametrize("errcode", ["M_FORBIDDEN", "M_LIMIT_EXCEEDED", "M_UNKNOWN"])
async def test_mode_read_keeps_structured_errors(errcode: str) -> None:
    """Permission errors, rate limits and server failures cannot silently turn into missing state."""
    client = _matrix(
        {},
        {},
        mode=nio.RoomGetStateEventError(message="State unreadable", status_code=errcode, retry_after_ms=500),
    )
    with pytest.raises(RoomThreadsPageError) as exc:
        await _get_room_threads_page(client, _ROOM, limit=5)
    assert (exc.value.errcode, exc.value.retry_after_ms) == (errcode, 500)
    client._send.assert_not_awaited()
    client.room_get_state_event.side_effect = ClientConnectionError("disconnected")
    with pytest.raises(RoomThreadsPageError, match="ClientConnectionError: disconnected"):
        await _get_room_threads_page(client, _ROOM, limit=5)


async def test_thread_mode_does_not_reemit_native_roots_when_limit_shrinks() -> None:
    """The homeserver can order B first even though ignored replies leave it least active in the listing."""
    a, b, c, d = (_native(name, ts) for name, ts in (("A", 80), ("B", 10), ("C", 70), ("D", 60)))
    native: dict[str | None, dict[str, Any]] = {
        None: {"chunk": [b, a], "next_batch": "c"},
        "c": {"chunk": [c, d]},
    }
    client = _matrix(native, {None: _page(_message("alert", 100))})
    cursor = None
    pages = []
    for index, limit in enumerate((2, 2, 1, 1, 1)):
        if index == 3:
            # Back at the later native page with limit=1, the homeserver splits C and D.
            native.update({"c": {"chunk": [c], "next_batch": "d"}, "d": {"chunk": [d]}})
        roots, cursor = await _get_room_threads_page(client, _ROOM, limit=limit, page_token=cursor)
        if roots:
            pages.append([root.event_id for root in roots])
        if cursor is None:
            break
    assert pages == [["$alert", "$A"], ["$C", "$D"], ["$B"]]
    assert cursor is None


async def test_listing_without_access_token_errors_before_sending_requests() -> None:
    """Unauthenticated thread-mode discovery reports the same structured error as native listing."""
    client = nio.AsyncClient("https://example.org", _AGENT)
    try:
        with pytest.raises(RoomThreadsPageError, match="Matrix client access token is required"):
            await _get_room_threads_page(client, _ROOM, limit=1)
    finally:
        await client.close()


@pytest.mark.parametrize("include_standalone", [False, True])
async def test_only_native_listing_uses_raw_threads_tokens(include_standalone: bool) -> None:
    """Combined listings retain deduplication after history ends; native-only reads keep direct Matrix tokens."""
    legacy = "legacy"
    client = _matrix(
        {None: {"chunk": [_native("first", 8)], "next_batch": legacy}, legacy: {"chunk": [_native("old", 3)]}},
        {None: _page(_message("alert", 9))},
    )
    roots, cursor = await _get_room_threads_page(client, _ROOM, limit=1, include_standalone_roots=include_standalone)
    if include_standalone:
        assert [root.event_id for root in roots] == ["$alert"]
        assert cursor is not None
        roots, cursor = await _get_room_threads_page(client, _ROOM, limit=1, page_token=cursor)
    assert [root.event_id for root in roots] == ["$first"]
    assert cursor is not None
    assert cursor.startswith("mr_threads_v1:") if include_standalone else cursor == legacy
    roots, cursor = await _get_room_threads_page(client, _ROOM, limit=1, page_token=cursor)
    assert ([root.event_id for root in roots], cursor) == (["$old"], None)
    assert client._send.await_count == (4 if include_standalone else 2)
    client.room_get_state_event.assert_not_awaited()


async def _buffered_cursor(client: Mock) -> str:
    _, cursor = await _get_room_threads_page(client, _ROOM, limit=1, include_standalone_roots=True)
    assert cursor is not None
    assert cursor.startswith("mr_threads_v1:")
    return cursor


async def _assert_invalid_cursor(client: Mock, cursor: str, room_id: str = _ROOM) -> None:
    before = client._send.await_count
    with pytest.raises(RoomThreadsPageError, match="Invalid or expired threads page_token") as exc:
        await _get_room_threads_page(client, room_id, limit=0, page_token=cursor)
    assert exc.value.errcode == "M_INVALID_PARAM"
    assert client._send.await_count == before
    client.room_get_state_event.assert_not_awaited()


@pytest.mark.parametrize("user_id", [_AGENT, None])
async def test_buffered_cursor_is_scoped_to_room_and_account_or_client(user_id: str | None) -> None:
    """Only the issuing room and account (or instance before login) can resume the listing."""
    client = _matrix({None: {"chunk": []}}, {None: _page(_message("first", 2), _message("old"))})
    client.user_id = user_id
    cursor = await _buffered_cursor(client)
    other = _matrix({}, {}, events={"$old": _message("old")})
    other.user_id = "@other:example.org" if user_id else None
    await _assert_invalid_cursor(other, cursor)
    other.room_get_state = AsyncMock()
    with pytest.raises(RoomThreadsPageError, match="Invalid or expired threads page_token"):
        await reads.fetch_room_thread_state(other, _ROOM, page_token=cursor, workflow="all")
    other.room_get_state.assert_not_awaited()
    await _assert_invalid_cursor(client, cursor, "!other:example.org")
    await _assert_invalid_cursor(client, "mr_threads_v1:unknown")
    assert await _get_room_threads_page(client, _ROOM, limit=0, page_token=cursor) == ([], None)
    assert await _get_room_threads_page(client, _ROOM, limit=1, page_token=cursor, include_standalone_roots=False) == (
        [],
        None,
    )
    other.user_id = _AGENT
    roots, token = await _get_room_threads_page(other if user_id else client, _ROOM, limit=1, page_token=cursor)
    assert ([root.event_id for root in roots], token) == (["$old"], None)
    assert client._send.await_count == (2 if user_id else 3)
    assert other._send.await_count == (1 if user_id else 0)


async def test_filtered_native_scan_advances_past_skips_and_replays_boundary_page() -> None:
    """Skip-only pages advance the native cursor; a partially consumed page must replay without duplicates."""
    boundary = "past-resolved"
    native = {
        None: {"chunk": [_native("resolved", 5)], "next_batch": boundary},
        boundary: {"chunk": [_native("a", 4), _native("question", 3), _native("b", 2)]},
    }
    client = _matrix(native, {}, mode="room")

    async def accept(events: Sequence[ThreadRootEvent]) -> set[str]:
        return {event.event_id for event in events if event.event_id not in {"$resolved", "$question"}}

    options = {
        "workflow": "needs_you",
        "include_standalone_roots": False,
        "accept_events": accept,
    }
    empty = await reads.get_filtered_room_threads_page(client, _ROOM, limit=1, max_threads_pages=1, **options)
    assert empty.roots == []
    assert empty.next_token is not None
    assert empty.continuation is not None
    assert not empty.continuation.emitted_ids
    assert empty.continuation.threads_token == boundary
    first = await reads.get_filtered_room_threads_page(client, _ROOM, limit=1, page_token=empty.next_token, **options)
    assert [event.event_id for event in first.roots] == ["$a"]
    assert first.next_token is not None
    assert first.continuation is not None
    assert first.continuation.emitted_ids == {"$a"}
    assert first.continuation.threads_token == boundary
    second = await reads.get_filtered_room_threads_page(client, _ROOM, limit=1, page_token=first.next_token, **options)
    assert [event.event_id for event in second.roots] == ["$b"]
    assert second.next_token is None
    assert client._send.await_count == 3
    assert all("limit=100" in call.args[2] for call in client._send.await_args_list)


@pytest.mark.parametrize("workflow", [None, "all", "later", "working"])
async def test_filtered_cursor_cannot_resume_different_workflow(workflow: str | None) -> None:
    """Even an empty closed bucket must fail on a cursor of a different workflow."""
    client = _matrix({None: {"chunk": [_native("a", 2), _native("b", 1)]}}, {}, mode="room")
    page = await reads.get_filtered_room_threads_page(
        client,
        _ROOM,
        limit=1,
        workflow="needs_you",
        include_standalone_roots=False,
    )
    if workflow in (None, "all"):
        request = _get_room_threads_page(client, _ROOM, limit=1, workflow=workflow, page_token=page.next_token)
    else:
        request = reads.get_filtered_room_threads_page(
            client,
            _ROOM,
            limit=1,
            workflow=workflow,
            page_token=page.next_token,
            include_standalone_roots=False,
            match_ids=set(),
        )
    with pytest.raises(RoomThreadsPageError, match="Invalid or expired threads page_token") as exc:
        await request
    assert exc.value.errcode == "M_INVALID_PARAM"
    assert client._send.await_count == 1


async def test_filtered_closed_bucket_stops_when_all_matches_seen_including_rejection() -> None:
    """Seeing all candidate IDs stops both top-ups, even if some candidates failed the richer predicate."""
    client = _matrix({None: {"chunk": [_native("scheduled", 3), _native("question", 2)], "next_batch": "older"}}, {})
    page = await reads.get_filtered_room_threads_page(
        client,
        _ROOM,
        limit=20,
        workflow="later",
        include_standalone_roots=True,
        match_ids={"$scheduled", "$question"},
        accept_events=AsyncMock(return_value={"$scheduled"}),
    )
    assert [event.event_id for event in page.roots] == ["$scheduled"]
    assert page.next_token is page.continuation is None
    assert client._send.await_count == 1


async def test_buffered_cursor_expires_and_evicts_oldest_at_capacity(monkeypatch: pytest.MonkeyPatch) -> None:
    """A token lives for at most its TTL; a full cache evicts earlier tokens first."""
    now = monotonic()
    monkeypatch.setattr(reads, "monotonic", lambda: now)
    monkeypatch.setattr(reads, "_MAX_THREAD_CURSORS", 2)
    client = _matrix({None: {"chunk": []}}, {None: _page(_message("first", 2), _message("old"))})
    evicted, older, newest = [await _buffered_cursor(client) for _ in range(3)]
    await _assert_invalid_cursor(client, evicted)
    roots, token = await _get_room_threads_page(client, _ROOM, limit=1, page_token=older)
    assert ([root.event_id for root in roots], token) == (["$old"], None)
    now += reads._THREAD_CURSOR_TTL_SECONDS
    await _assert_invalid_cursor(client, newest)
