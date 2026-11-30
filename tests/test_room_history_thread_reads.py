"""Exercise the merged thread readers against Matrix wire pages and continuation tokens."""

from __future__ import annotations

import base64
import json
import re
from typing import Any
from unittest.mock import AsyncMock, Mock, patch
from urllib.parse import parse_qs, urlsplit

import nio
import pytest
from aiohttp import ClientConnectionError
from aioresponses import aioresponses

from mindroom.constants import CALL_CONTENT_KEY, CONVERSATION_CONTENT_KEY, ROOM_THREAD_MODE_EVENT_TYPE, ROUTE_EVENT_TYPE
from mindroom.matrix import room_thread_reads as reads
from mindroom.matrix.room_history_reads import (
    RoomThreadsPageError,
    enumerate_room_thread_root_ids,
    get_room_threads_page,
)

_ROOM = "!room:example.org"
_AGENT = "@mindroom_alerts:example.org"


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


def _page(*chunk: dict[str, Any], end: str | None = None, start: str = "head") -> dict[str, Any]:
    return {"chunk": list(chunk), "start": start, **({"end": end} if end is not None else {})}


def _matrix(
    native: dict[str | None, dict[str, Any]],
    messages: dict[str | None, dict[str, Any]],
    *,
    mode: object = "thread",
) -> Mock:
    """Parse actual nio responses while scripting the wire pages served for each from token."""

    async def send(response_class: type, method: str, path: str, response_data: tuple[str]) -> object:
        url = urlsplit(path)
        query = parse_qs(url.query)
        token = query.get("from", [None])[0]
        assert method == "GET"
        if url.path.endswith("/messages"):
            assert query["dir"] == ["b"]
            assert query["limit"] == ["100"]
            assert json.loads(query["filter"][0]) == {"types": ["m.room.message", "m.room.encrypted"]}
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


@pytest.mark.asyncio
async def test_standalone_classification_uses_relations_redactions_and_trusted_notice_content() -> None:
    """Synthesize actual top-level conversation roots, not replies, redactions or internal notices."""
    accepted = [
        *(
            _message(kind, msgtype=kind, url="mxc://example.org/content")
            for kind in ("m.text", "m.image", "m.audio", "org.example.custom")
        ),
        _message("conversation", msgtype="m.notice", **{CONVERSATION_CONTENT_KEY: True}),
        _message("call", msgtype="m.notice", **{CALL_CONTENT_KEY: {"call_id": "call-1"}}),
    ]
    for shape in (None, "event", "latest_event"):
        root = _message(f"edited-{shape}", msgtype="m.notice")
        edit = _message(
            "edit",
            **{
                "m.new_content": {"msgtype": "m.notice", CONVERSATION_CONTENT_KEY: True},
                "m.relates_to": {"rel_type": "m.replace", "event_id": root["event_id"]},
            },
        )
        root["unsigned"] = {"m.relations": {"m.replace": {shape: edit} if shape else edit}}
        accepted.append(root)
    rejected = [
        _message("status", msgtype="m.notice"),
        _message("fake-call", msgtype="m.notice", **{CALL_CONTENT_KEY: {"call_id": ""}}),
        {**accepted[4], "event_id": "$foreign", "sender": "@mindroom_alerts:elsewhere.org"},
        {**accepted[4], "event_id": "$non-agent", "sender": "@alice:example.org"},
        {**accepted[-1], "event_id": "$different-author", "sender": "@mindroom_other:example.org"},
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
        [root["event_id"] for root in accepted[:4]],
        False,
    )


@pytest.mark.asyncio
async def test_standalone_classification_uses_the_bundled_edits_msgtype() -> None:
    """A streaming notice edited into text counts as a root; text edited into a status notice does not."""
    roots = []
    for name, original, edited in (("completed", "m.notice", "m.text"), ("status", "m.text", "m.notice")):
        root = _message(name, msgtype=original)
        edit = _message(
            f"{name}-edit",
            **{
                "m.new_content": {"msgtype": edited, "body": name},
                "m.relates_to": {"rel_type": "m.replace", "event_id": root["event_id"]},
            },
        )
        root["unsigned"] = {"m.relations": {"m.replace": edit}}
        roots.append(root)
    client = _matrix({None: {"chunk": []}}, {None: _page(*roots)})
    assert await enumerate_room_thread_root_ids(client, _ROOM, include_standalone_roots=True) == (["$completed"], False)


@pytest.mark.asyncio
async def test_encrypted_standalone_reads_use_nio_transport_without_nio_replacing_wire_events() -> None:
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
            aioresponses() as http,
            patch.object(client, "olm", new=Mock()),
            patch.object(client, "decrypt_event", side_effect=decrypt),
            patch.object(client, "_handle_messages_response", side_effect=AssertionError("decrypted at transport")),
        ):
            http.get(re.compile(r".*/threads\?"), payload={"chunk": []})
            http.get(re.compile(r".*/messages\?"), payload=_page(*candidates))
            roots, token = await get_room_threads_page(client, _ROOM, limit=5, include_standalone_roots=True)
    finally:
        await client.close()
    assert token is None
    (root,) = roots
    assert isinstance(root, nio.MegolmEvent)
    assert root.event_id == "$notice"
    assert root.source["unsigned"] == unsigned


@pytest.mark.asyncio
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

    roots, token = await get_room_threads_page(client, _ROOM, limit=5)
    assert [event.event_id for event in roots] == ["$notice"]
    assert token is None
    client.decrypt_event.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("cap", [2, 2000])
async def test_enumeration_merges_new_alerts_even_when_native_threads_fill_the_cap(cap: int) -> None:
    """Use native reply activity, advance empty history pages, and preserve the native-before-standalone tie break."""
    client = _matrix(
        {
            None: {
                "chunk": [_native("native-1", 7), _native("native-2", 4)],
                **({"next_batch": "old"} if cap == 2 else {}),
            },
        },
        {None: _page(end="empty"), "empty": _page(_message("alert", 9), _message("tie", 7), _message("older", 2))},
    )
    roots, truncated = await enumerate_room_thread_root_ids(
        client,
        _ROOM,
        max_thread_roots=cap,
        include_standalone_roots=True,
    )
    assert roots == ["$alert", "$native-1", "$tie", "$native-2", "$older"][:cap]
    assert truncated is (cap == 2)
    assert client._send.await_count == 3


@pytest.mark.asyncio
async def test_enumeration_reports_unread_history_at_exact_native_cap() -> None:
    """The oldest native root covers the cut, but history beyond it still makes the listing incomplete."""
    reply = _message("reply", 4, **{"m.relates_to": {"rel_type": "m.thread", "event_id": "$native"}})
    client = _matrix(
        {None: {"chunk": [_native("native", 5)]}},
        {None: _page(reply, end="older"), "older": _page(_message("older-alert", 2), start="older")},
    )
    assert await enumerate_room_thread_root_ids(client, _ROOM, max_thread_roots=1, include_standalone_roots=True) == (
        ["$native"],
        True,
    )
    assert client._send.await_count == 2


@pytest.mark.asyncio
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


@pytest.mark.asyncio
async def test_enumeration_preserves_history_read_errors() -> None:
    """A failed history read is not a report that the room has no standalone roots."""
    client = _matrix(
        {None: {"chunk": []}},
        {None: {"errcode": "M_LIMIT_EXCEEDED", "error": "Slow down", "retry_after_ms": 321}},
    )
    with pytest.raises(RoomThreadsPageError) as exc:
        await enumerate_room_thread_root_ids(client, _ROOM, include_standalone_roots=True)
    assert (exc.value.errcode, exc.value.retry_after_ms) == ("M_LIMIT_EXCEEDED", 321)


@pytest.mark.asyncio
async def test_first_page_keeps_scanning_when_next_alert_can_outrank_a_native_root() -> None:
    """Filling the page does not prove the next message page is older than the current merge floor."""
    client = _matrix(
        {None: {"chunk": [_native("native", 5)]}},
        {None: _page(_message("newest", 101), end="older"), "older": _page(_message("next", 100), start="older")},
    )
    roots, token = await get_room_threads_page(client, _ROOM, limit=2)
    assert [root.event_id for root in roots] == ["$newest", "$next"]
    assert token is not None
    roots, token = await get_room_threads_page(client, _ROOM, limit=2, page_token=token)
    assert [root.event_id for root in roots] == ["$native"]
    assert token is None


@pytest.mark.asyncio
async def test_stripped_native_root_is_resumed_but_not_synthesized_from_history() -> None:
    """A missing root body must not hide the native thread or its visible replies."""
    native = {**_native("stripped", 20), "content": {}}
    not_a_root = {**_message("stripped-message", 40), "content": {}}
    client = _matrix({None: {"chunk": [native]}}, {None: _page(not_a_root, _message("alert", 30))})

    roots, token = await get_room_threads_page(client, _ROOM, limit=1)
    assert [root.event_id for root in roots] == ["$alert"]
    assert token is not None
    roots, token = await get_room_threads_page(client, _ROOM, limit=2, page_token=token)
    assert len(roots) == 1
    assert isinstance(roots[0], nio.BadEvent)
    assert roots[0].event_id == "$stripped"
    assert token is None


@pytest.mark.asyncio
async def test_backdated_message_does_not_block_a_newer_alert_in_its_page() -> None:
    """Sort a wire page by origin time before merging it against the native roots."""
    page = _page(_message("bridged", 10), _message("alert", 30))
    client = _matrix({None: {"chunk": [_native("native", 20)]}}, {None: page, "head": page})
    token = None
    for expected in ("$alert", "$native", "$bridged"):
        roots, token = await get_room_threads_page(client, _ROOM, limit=1, page_token=token)
        assert [root.event_id for root in roots] == [expected]
        assert (token is None) is (expected == "$bridged")


@pytest.mark.asyncio
async def test_backdated_message_ahead_of_timeline_tail_does_not_stop_scan() -> None:
    """Only the raw timeline tail can bound another page, not an early skewed timestamp."""
    replies = [
        _message(f"reply-{ts}", ts, **{"m.relates_to": {"rel_type": "m.thread", "event_id": "$native"}})
        for ts in (10, 100, 90)
    ]
    client = _matrix(
        {None: {"chunk": [_native("native", 50)]}},
        {None: _page(*replies, end="older"), "older": _page(_message("alert", 80), start="older")},
    )
    roots, _ = await get_room_threads_page(client, _ROOM, limit=1)
    assert [root.event_id for root in roots] == ["$alert"]
    assert await enumerate_room_thread_root_ids(client, _ROOM, max_thread_roots=1, include_standalone_roots=True) == (
        ["$alert"],
        True,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [1, 5])
async def test_paginate_interleaved_roots_without_duplicates_or_drops(limit: int) -> None:
    """Resume both streams within pages, including roots sharing a timestamp in non-lexical order."""
    native = [_native("a", 80), _native("z", 80), _native("c", 60), _native("d", 30)]
    client = _matrix(
        {None: {"chunk": native[:2], "next_batch": "t2"}, "t2": {"chunk": native[2:]}},
        {
            None: _page(_message("top", 90), native[0], _message("m", 80), _message("n", 80), end="m2"),
            "head": _page(_message("top", 90), native[0], _message("m", 80), _message("n", 80), end="m2"),
            "m2": _page(_message("middle", 40), _message("bottom", 20), start="m2"),
        },
    )
    seen: list[str] = []
    token = None
    for _ in range(12):
        roots, token = await get_room_threads_page(client, _ROOM, limit=limit, page_token=token)
        assert len(roots) <= limit
        seen.extend(root.event_id for root in roots)
        if token is None:
            break
    assert seen == ["$top", "$a", "$z", "$n", "$m", "$c", "$middle", "$d", "$bottom"]
    assert token is None
    client.room_get_state_event.assert_awaited_once_with(_ROOM, ROOM_THREAD_MODE_EVENT_TYPE, state_key="")


@pytest.mark.asyncio
async def test_empty_standalone_buffer_advances_and_unconsumed_native_head_is_not_lost() -> None:
    """Five reply-only pages resume at the sixth page, then return both standalone and untouched native roots."""
    replies = {
        f"m{i}": _page(
            _message(f"reply-{i}", 100, **{"m.relates_to": {"rel_type": "m.thread", "event_id": "$native"}}),
            end=f"m{i + 1}",
        )
        for i in range(5)
    }
    client = _matrix(
        {None: {"chunk": [_native("native", 30)]}},
        {None: replies.pop("m0"), **replies, "m5": _page(_message("alert", 100), start="m5")},
    )
    roots, token = await get_room_threads_page(client, _ROOM, limit=1)
    # Native roots may be returned at the scan bound even if later history is unexamined.
    assert [root.event_id for root in roots] == ["$native"]
    assert token is not None
    roots, token = await get_room_threads_page(client, _ROOM, limit=1, page_token=token)
    assert [root.event_id for root in roots] == ["$alert"]
    assert token is None


@pytest.mark.asyncio
async def test_listed_standalone_receiving_a_reply_does_not_reappear_as_native() -> None:
    """Resume at the first unread native root, not the live head where the listed alert just moved."""
    old_native = _native("native", 50)
    native = {None: {"chunk": [old_native]}}
    client = _matrix(native, {None: _page(_message("alert", 100))})
    roots, token = await get_room_threads_page(client, _ROOM, limit=1)
    assert [root.event_id for root in roots] == ["$alert"]
    assert token is not None

    native[None] = {"chunk": [_native("alert", 105), old_native]}
    roots, token = await get_room_threads_page(client, _ROOM, limit=2, page_token=token)
    assert [root.event_id for root in roots] == ["$native"]
    assert token is None

    assert parse_qs(urlsplit(client._send.await_args.args[2]).query)["limit"] == ["2"]


@pytest.mark.asyncio
@pytest.mark.parametrize("why", ["reply", "redaction"])
async def test_disappearing_standalone_anchor_does_not_filter_the_next_wire_page(why: str) -> None:
    """A fallback for the first unread item's page must not affect later pages' timestamps."""
    first, anchor = _message("first", 100), _message("anchor", 10)
    unsigned = _native("anchor", 101)["unsigned"] if why == "reply" else {"redacted_because": {}}
    client = _matrix(
        {None: {"chunk": []}},
        {
            None: _page(first, anchor, end="older"),
            "head": _page(_message("arrival", 101), first, {**anchor, "unsigned": unsigned}, end="older"),
            "older": _page(_message("mid", 25), start="older"),
        },
    )
    roots, token = await get_room_threads_page(client, _ROOM, limit=1)
    assert [root.event_id for root in roots] == ["$first"]
    assert token is not None
    roots, token = await get_room_threads_page(client, _ROOM, limit=1, page_token=token)
    assert [root.event_id for root in roots] == ["$mid"]
    assert token is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode",
    ["room", "thread", "mixed", None, nio.RoomGetStateEventError(message="No setting", status_code="M_NOT_FOUND")],
)
async def test_first_page_only_excludes_standalone_in_room_mode(mode: object) -> None:
    """Only an explicit room mode disables synthesis; a missing setting is not an error."""
    client = _matrix({None: {"chunk": []}}, {None: _page(_message("alert"))}, mode=mode)
    roots, token = await get_room_threads_page(client, _ROOM, limit=5)
    assert [root.event_id for root in roots] == ([] if mode == "room" else ["$alert"])
    assert token is None
    client.room_get_state_event.assert_awaited_once()
    assert client._send.await_count == (1 if mode == "room" else 2)


@pytest.mark.asyncio
@pytest.mark.parametrize("errcode", ["M_FORBIDDEN", "M_LIMIT_EXCEEDED", "M_UNKNOWN"])
async def test_mode_read_keeps_structured_errors(errcode: str) -> None:
    """Permission errors, rate limits and server failures cannot silently turn into missing state."""
    client = _matrix(
        {},
        {},
        mode=nio.RoomGetStateEventError(message="State unreadable", status_code=errcode, retry_after_ms=500),
    )
    with pytest.raises(RoomThreadsPageError) as exc:
        await get_room_threads_page(client, _ROOM, limit=5)
    assert (exc.value.errcode, exc.value.retry_after_ms) == (errcode, 500)
    client._send.assert_not_awaited()
    client.room_get_state_event.side_effect = ClientConnectionError("disconnected")
    with pytest.raises(RoomThreadsPageError, match="ClientConnectionError: disconnected"):
        await get_room_threads_page(client, _ROOM, limit=5)


@pytest.mark.asyncio
async def test_legacy_token_only_reads_threads_and_bad_composite_never_hits_matrix() -> None:
    """Keep Matrix continuations working and fail invalid composite cursors before any read."""
    legacy = "legacy"
    client = _matrix(
        {None: {"chunk": [_native("first", 8)], "next_batch": legacy}, legacy: {"chunk": [_native("old", 3)]}},
        {None: _page()},
    )
    roots, token = await get_room_threads_page(client, _ROOM, limit=1, include_standalone_roots=True)
    assert ([root.event_id for root in roots], token) == (["$first"], legacy)
    roots, token = await get_room_threads_page(client, _ROOM, limit=1, page_token=token)
    assert ([root.event_id for root in roots], token) == (["$old"], None)
    position = {"token": None, "done": False, "anchor": None, "anchor_ts": None, "limit": None}
    malformed = {"threads": {**position, "anchor": "$a", "anchor_ts": True, "limit": 1}, "messages": position}
    for invalid in ("*", *(base64.urlsafe_b64encode(json.dumps(value).encode()).decode() for value in ({}, malformed))):
        with pytest.raises(RoomThreadsPageError, match="Invalid threads page_token") as exc:
            await get_room_threads_page(client, _ROOM, limit=1, page_token=f"mr_threads_v1:{invalid}")
        assert exc.value.errcode == "M_INVALID_PARAM"
    client.room_get_state_event.assert_not_awaited()
    assert client._send.await_count == 3
