"""The plain IPC channel never confers Matrix authorization on a delegated image."""

from __future__ import annotations

import asyncio
import base64
import json
from contextvars import copy_context
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import Mock
from uuid import uuid4

import pytest

from mindroom.matrix_rtc import screen_share
from mindroom.matrix_rtc.audio_protocol import encode_frame
from mindroom.matrix_rtc.screen_share import (
    ScreenConsent,
    ScreenShare,
    current_native_control,
    current_screen_image,
    current_screen_turn,
    native_control_action,
    parse_screen_share,
)

_SHARE = ScreenShare("!room:x", "@alice:x:443", "A", str(uuid4()), "TR_abc")
_NOW = 10_000
_JPEG = b"\xff\xd8\xff" + b"synthetic" + b"\xff\xd9"


def _event(**overrides: object) -> dict[str, object]:
    return {
        "v": 1,
        "room_id": _SHARE.room_id,
        "device_id": _SHARE.device_id,
        "share_id": _SHARE.share_id,
        "track_sid": _SHARE.track_sid,
        "active": True,
        **overrides,
    }


def _frame(**overrides: object) -> dict[str, object]:
    return {
        "mime_type": "image/jpeg",
        "width": 10,
        "height": 8,
        "data_base64": base64.b64encode(_JPEG).decode(),
        "share_id": _SHARE.share_id,
        "track_sid": _SHARE.track_sid,
        "capture_ts_ms": _NOW,
        **overrides,
    }


@pytest.mark.parametrize(
    "overrides",
    [
        {"v": True},
        {"v": 1.0},
        {"device_id": "B"},
        {"room_id": []},
        {"active": 1},
        {"share_id": "generic"},
        {"share_id": str(uuid4()).upper()},
        {"track_sid": ""},
        {"track_sid": "x" * 130},
        {"unexpected": "value"},
        {"media_e2ee": True},
        {"media_e2ee": 0},
        {"media_e2ee": "false"},
        {"media_e2ee": None},
        {"media_e2ee": False, "extra": False},
    ],
)
def test_parse_only_the_authenticated_device_wire_shape(overrides: dict[str, Any]) -> None:
    """The caller identity comes from Olm, not from message fields or splitting an MXID."""
    parse = lambda data: parse_screen_share(data, _SHARE.user_id, _SHARE.device_id)  # noqa: E731
    assert parse(_event(**overrides)) is None


@pytest.mark.parametrize("active", [True, False])
def test_only_explicit_false_opts_out_of_media_e2ee(active: bool) -> None:
    """Start and Stop use the same two wire shapes without changing the helper's share identity."""
    for mode in (True, False):
        data = _event(active=active, **({} if mode else {"media_e2ee": False}))
        assert parse_screen_share(data, _SHARE.user_id, _SHARE.device_id) == (_SHARE, active, mode, None)


@pytest.fixture
def consent(monkeypatch: pytest.MonkeyPatch) -> ScreenConsent:
    """A new call with a validated Olm opt-in, before any matched frame."""
    monkeypatch.setattr(screen_share, "_now_ms", lambda: _NOW)
    screen = ScreenConsent(lambda _msg: None)
    screen.update(_SHARE, active=True, allowed=lambda: True)
    assert screen.current() is None
    return screen


@pytest.mark.asyncio
async def test_no_revival_on_stop_or_stale_sample(consent: ScreenConsent) -> None:
    """A Stop wins over queued samples; the logical call rejects duplicate Olm Starts."""
    updates = []
    consent.listener = updates.append
    consent.sample(_SHARE.share_id, _NOW)
    assert consent.current() == _SHARE
    with consent.turn(_frame()):
        assert current_screen_turn() == _SHARE
        assert current_screen_image(_SHARE.room_id, _SHARE.user_id).content == _JPEG
        assert current_screen_image("!other:x", _SHARE.user_id) is None
        assert current_screen_image(_SHARE.room_id, "@bob:x") is None
        consent.update(_SHARE, active=False, allowed=lambda: True)
        assert current_screen_turn() is None
        assert current_screen_image(_SHARE.room_id, _SHARE.user_id) is None
    assert updates == [_SHARE, None]
    consent.sample(_SHARE.share_id, _NOW)
    assert consent.current() is None


@pytest.mark.asyncio
async def test_recheck_consent_on_dispatch_and_expire_task_copies(monkeypatch: pytest.MonkeyPatch) -> None:
    """A copied task context must lose its image and capability at turn end."""
    now = _NOW
    allowed = True
    monkeypatch.setattr(screen_share, "_now_ms", lambda: now)
    messages = []
    screen = ScreenConsent(messages.append)
    screen.update(_SHARE, active=True, allowed=lambda: allowed)
    screen.sample(_SHARE.share_id, _NOW)
    with screen.turn(_frame()):
        assert await asyncio.to_thread(current_screen_turn) == _SHARE
        saved = copy_context()
    assert saved.run(current_screen_turn) is None
    with screen.turn(_frame()):
        now += 3001
        assert screen.current() is None
        assert current_screen_image(_SHARE.room_id, _SHARE.user_id) is not None
        now += 2000
        assert current_screen_image(_SHARE.room_id, _SHARE.user_id) is None
    allowed = False
    screen.sample(_SHARE.share_id, now)
    assert screen.current() is None
    assert messages[-1] == {"type": "ClearScreen"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "overrides",
    [
        {"capture_ts_ms": _NOW - 5001},
        {"capture_ts_ms": _NOW + 1},
        {"capture_ts_ms": True},
        {"width": 1281},
        {"height": -1},
        {"mime_type": "image/png"},
        {"share_id": "another"},
        {"track_sid": "TR_other"},
        {"data_base64": "bad"},
        {"data_base64": "A" * 350_000},
    ],
)
async def test_reject_bad_ipc_image(consent: ScreenConsent, overrides: dict[str, Any]) -> None:
    """Fail closed on stale, malformed or cross-publication IPC without killing voice."""
    consent.sample(_SHARE.share_id, _NOW)
    with consent.turn(_frame(**overrides)):
        assert current_screen_turn() is None
    largest = _frame(data_base64=base64.b64encode(b"A" * 262144).decode())
    assert len(encode_frame({"type": "RespondRequest", "req": 1, "screen_frame": largest})) < 1 << 20


def test_unauthorized_sender_cannot_replace_or_stop_a_share(consent: ScreenConsent) -> None:
    """Failed media authorization cannot replace an authenticated publication."""
    consent.sample(_SHARE.share_id, _NOW)
    other = ScreenShare("!room:x", "@alice:x", "B", str(uuid4()), "TR_other")
    consent.update(other, active=True, allowed=lambda: False)
    consent.update(_SHARE, active=False, allowed=lambda: False)
    assert consent.current() is _SHARE
    consent.update(other, active=True, allowed=lambda: True)
    consent.sample(other.share_id, _NOW)
    assert consent.current() is other


@pytest.mark.parametrize("waiter", [False, True], ids=["late-listener", "offer-handoff"])
def test_control_expiry_follows_the_current_listener_not_its_install_time(
    consent: ScreenConsent,
    monkeypatch: pytest.MonkeyPatch,
    *,
    waiter: bool,
) -> None:
    """A frozen first frame expires at its original deadline, including across the offer handoff."""
    now = _NOW
    loop = Mock()
    monkeypatch.setattr(screen_share, "_now_ms", lambda: now)
    monkeypatch.setattr(asyncio, "get_running_loop", lambda: loop)
    pending, active = Mock(), Mock()
    if waiter:
        consent.listener = pending
    consent.sample(_SHARE.share_id, now)
    now += 2500
    consent.listener = active
    active.assert_not_called()
    loop.call_later.assert_called_once()
    delay, callback, *args = loop.call_later.call_args.args
    assert delay == pytest.approx(3.001 if waiter else 0.501)
    now += 501
    callback(*args)
    active.assert_called_once_with(None)
    assert pending.call_count == int(waiter)
    assert consent.current() is None
    with consent.turn(_frame()):
        assert current_screen_turn() is None
        assert current_screen_image(_SHARE.room_id, _SHARE.user_id) is not None


@pytest.mark.parametrize("replace_share", [False, True])
def test_queued_expiry_cannot_revoke_newer_sample_or_publication(
    consent: ScreenConsent,
    monkeypatch: pytest.MonkeyPatch,
    *,
    replace_share: bool,
) -> None:
    """A cancelled timer already queued for dispatch must not revoke another binding."""
    loop, active = Mock(), Mock()
    monkeypatch.setattr(asyncio, "get_running_loop", lambda: loop)
    consent.listener = active
    consent.sample(_SHARE.share_id, _NOW - 1000)
    _, callback, *args = loop.call_later.call_args.args
    if replace_share:
        other = ScreenShare(_SHARE.room_id, _SHARE.user_id, _SHARE.device_id, str(uuid4()), "TR_new")
        consent.update(other, active=True, allowed=lambda: True)
        consent.sample(other.share_id, _NOW - 1000)
    else:
        consent.sample(_SHARE.share_id, _NOW)
    loop.call_later.return_value.cancel.assert_called_once()
    active.reset_mock()
    callback(*args)
    active.assert_not_called()


def test_native_wire_reuses_publication_identity_without_cross_mode() -> None:
    """The exact v2 event contract cannot be accepted by the stills decoder."""
    native = _event(v=2, mode="openai_live_video", media_e2ee=False)
    assert parse_screen_share(native, _SHARE.user_id, _SHARE.device_id) is None
    assert parse_screen_share(native, _SHARE.user_id, _SHARE.device_id, native=True) == (_SHARE, True, False, None)
    assert parse_screen_share(_event(), _SHARE.user_id, _SHARE.device_id, native=True) is None
    assert parse_screen_share({**native, "mode": "stills"}, _SHARE.user_id, _SHARE.device_id, native=True) is None
    assert _SHARE.ack_content("agent", active=True, native=True) == {
        "v": 2,
        "mode": "openai_live_video",
        "room_id": _SHARE.room_id,
        "device_id": "agent",
        "share_id": _SHARE.share_id,
        "track_sid": _SHARE.track_sid,
        "active": True,
    }


def test_visual_share_wire_enforces_source_specific_consent() -> None:
    """Reject invalid payloads without imposing the camera UUID version on screen shares."""
    fixture = json.loads(Path(__file__).with_name("fixtures").joinpath("matrix_rtc_visual_share_v2.json").read_text())
    sender = fixture["caller_user_id"]
    rejected = fixture["rejected_consent"]
    for label, content in rejected.items():
        assert parse_screen_share(content, sender, "ALICEDEV", native=content["v"] == 2) is None, label

    screen = rejected["camera_wrong_uuid_version"].copy()
    del screen["source"]
    parsed = parse_screen_share(screen, sender, "ALICEDEV", native=True)
    assert parsed is not None
    share, _, _, _ = parsed
    assert share.source == "screen"
    assert share.share_id == screen["share_id"]


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["screen", "camera", "ios_app", "ios_screen"])
async def test_native_readiness_precedes_pixels_and_first_admission_is_generation_bound(
    monkeypatch: pytest.MonkeyPatch,
    source: str,
) -> None:
    """Hold the first generation until privacy admission and allow control only for screens."""
    monkeypatch.setattr(screen_share, "_now_ms", lambda: _NOW)
    events = []
    screen = ScreenConsent(events.append)
    share = replace(_SHARE, source=source)
    assert screen.update(
        share,
        active=True,
        allowed=lambda: True,
        ack=lambda active: events.append(("ack", active)),
        native_ready=lambda: events.append("ready"),
        native_admit=lambda: events.append("private"),
    )
    assert events[0]["source"] == source
    generation = events[0]["generation"]
    screen.sample(_SHARE.share_id, _NOW, generation=generation)
    assert len(events) == 1
    screen.ready(_SHARE.share_id, generation)
    assert events[-1] == "ready"
    assert screen.current() is None
    screen.sample(_SHARE.share_id, _NOW, generation=generation + 1)
    assert events[-1] == "ready"
    screen.sample(_SHARE.share_id, _NOW, generation=generation)
    assert events[-3:] == ["private", {"type": "AdmitScreen", "generation": generation}, ("ack", True)]
    assert screen.current() is share
    with screen.turn(None):
        assert current_native_control() is None
        assert current_screen_turn() is None
    with screen.turn(_frame(), control_action="click"):
        assert current_native_control() == ("click" if source == "screen" else None)
        assert current_screen_turn() is (share if source == "screen" else None)
        assert current_screen_image(_SHARE.room_id, _SHARE.user_id) is None
        replacement = replace(share, share_id=str(uuid4()), source="camera" if source == "screen" else "screen")
        # A replacement waiting for media keys must still retire the previous grant immediately.
        assert not screen.update(replacement, active=True, allowed=lambda: True, available=lambda: None)
        assert current_screen_turn() is None
        assert current_native_control() is None
    screen.sample(_SHARE.share_id, _NOW, generation=generation)
    assert screen.current() is None


@pytest.mark.parametrize(
    ("speech", "action"),
    [
        ("MindRoom, ask the agent to click the circle, end request.", "click"),
        ("Mind Room, ask the agent to drag the marker to the upper right, end request.", "drag"),
        ("MindRoom, ask the agent to clear annotations, end request.", "clear_annotations"),
        ("click the circle", None),
        ("Yes, please do it", None),
        ("MindRoom, ask the agent to click the circle and the square, end request.", None),
        ("MindRoom, ask the agent to click the circle but do not submit, end request.", None),
        ("MindRoom, ask the agent to click the circle, end request. Actually, don't.", None),
        ("MindRoom, ask the agent to click the circle, then drag it, end request.", None),
        ("MindRoom, ask the agent to click the circle and send a message, end request.", None),
    ],
)
def test_native_control_only_admits_one_explicit_action(speech: str, action: str | None) -> None:
    """A delimited action is not an affirmative reply, mixed task or corrected request."""
    assert native_control_action(speech) == action


@pytest.mark.parametrize("source", ["ios_app", "ios_screen"])
def test_ios_consent_requires_a_v4_grant_and_an_index_only_in_encrypted_start(source: str) -> None:
    """The wire never carries a key, caller-supplied publisher identity, or index in replies."""
    start = _event(v=2, mode="openai_live_video", source=source)
    parse = lambda content: parse_screen_share(content, _SHARE.user_id, _SHARE.device_id, native=True)  # noqa: E731
    stop = {**start, "active": False}
    for content, active, encrypted, index in (
        ({**start, "parent_key_index": 0}, True, True, 0),
        ({**start, "parent_key_index": 255}, True, True, 255),
        (stop, False, True, None),
        ({**start, "media_e2ee": False}, True, False, None),
        ({**stop, "media_e2ee": False}, False, False, None),
    ):
        parsed = parse(content)
        assert parsed == (replace(_SHARE, source=source), active, encrypted, index)
        share = parsed[0]
        assert share.ack_content("agent", active=active, native=True) == {
            **stop,
            "device_id": "agent",
            "active": active,
        }

    for rejected in (
        start,
        *({**start, "parent_key_index": value} for value in (True, False, -1, 256, "0", 0.0, None)),
        {**stop, "parent_key_index": 0},
        {**start, "parent_key_index": 0, "media_e2ee": False},
        {**start, "parent_key_index": 0, "key": "invented"},
        {**start, "parent_key_index": 0, "identity": "some-alias"},
        {**start, "parent_key_index": 0, "share_id": "6ba7b810-9dad-11d1-80b4-00c04fd430c8"},
        {**start, "parent_key_index": 0, "share_id": _SHARE.share_id.upper()},
        {**start, "parent_key_index": 0, "v": 1},
    ):
        assert parse(rejected) is None
    assert parse_screen_share({**start, "v": 1}, _SHARE.user_id, _SHARE.device_id) is None


def test_pending_ios_grant_expires_if_the_audio_child_stops_reporting(monkeypatch: pytest.MonkeyPatch) -> None:
    """Even with no first sample, a stalled reader cannot remain ready or grant a late Ack."""
    loop, ack, ready = Mock(), Mock(), Mock()
    monkeypatch.setattr(asyncio, "get_running_loop", lambda: loop)
    send = Mock()
    screen = ScreenConsent(send)
    share = replace(_SHARE, source="ios_screen")
    assert screen.update(share, active=True, allowed=lambda: True, ack=ack, native_ready=ready, native_admit=Mock())
    generation = send.call_args.args[0]["generation"]
    screen.ready(share.share_id, generation)
    ready.assert_called_once_with()
    assert screen.pending(share)
    delay, expire, *args = loop.call_later.call_args.args
    assert delay == 15
    expire(*args)
    assert not screen.pending(share)
    screen.sample(share.share_id, _NOW, generation=generation)
    ack.assert_called_once_with(False)
    send.assert_called_with({"type": "ClearScreen"})
