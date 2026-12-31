"""Authenticated Olm discovery returns only the bounded catalog of an authorized room."""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING

import nio
import pytest
from nio.crypto import OlmDevice
from structlog.testing import capture_logs

from mindroom.command_registry import BUILTIN_COMMAND_REGISTRY
from mindroom.config.access import ResponderAccessConfig
from mindroom.config.plugin import PluginEntryConfig
from mindroom.orchestration.catalogs.command_receiver import _parse, register_command_catalog_receiver
from mindroom.tool_system.plugins import config_plugins, prepare_plugins, publish_plugins
from tests.test_commands_plugins import _write_command_plugin
from tests.test_model_catalog_receiver import known_devices
from tests.test_model_selection_scope import ROOM, USER, joined_response, picker_setup

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from pathlib import Path
    from unittest.mock import AsyncMock

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths

    type _Callback = Callable[[nio.AuthenticatedToDeviceEvent], Awaitable[None]]

pytestmark = pytest.mark.usefixtures("enforce_turn_authorization", "fake_plain_member_reads")


def _request(
    *,
    sender: str = USER,
    device: str = "REQUESTER",
    kind: str = "io.mindroom.commands.request",
    **changes: object,
) -> nio.AuthenticatedToDeviceEvent:
    return nio.AuthenticatedToDeviceEvent(
        source={"content": {"version": 1, "request_id": "r1", "room_id": ROOM, **changes}},
        sender=sender,
        type=kind,
        authenticated_sender=nio.AuthenticatedDevice(sender, device, device, device),
    )


@dataclass
class _Harness:
    callback: _Callback
    client: AsyncMock
    config: Config
    paths: RuntimePaths
    poster_id: str
    agent_id: str
    election: dict[str, bool]


def _setup(tmp_path: Path, *, wrap: Callable[[_Callback], _Callback] = lambda callback: callback) -> _Harness:
    client, config, paths, index, poster, agent = picker_setup(tmp_path)
    client.olm = known_devices({USER: ["REQUESTER"]})
    election = {ROOM: True}
    register_command_catalog_receiver(
        client=client,
        runtime_paths=paths,
        config_getter=lambda: config,
        membership_index=index,
        answers_in_room=lambda room_id: election.get(room_id, False),
        callback_wrapper=wrap,
    )
    callback, event_type = client.add_to_device_callback.call_args.args
    assert event_type is nio.AuthenticatedToDeviceEvent
    return _Harness(callback, client, config, paths, poster, agent, election)


@pytest.mark.parametrize(
    "raw",
    [
        None,
        [],
        {},
        {"version": 1, "room_id": ROOM},
        *(
            _request(**change).source["content"]
            for change in (
                {"version": True},
                {"version": 1.0},
                {"version": "1"},
                {"version": 2},
                {"thread_id": "$thread"},
                {"request_id": 12},
                {"request_id": ""},
                {"request_id": " "},
                {"request_id": "x" * 129},
                {"room_id": None},
                {"room_id": ""},
                {"room_id": "x" * 1025},
            )
        ),
    ],
)
def test_request_validation_rejects_non_v1_content(raw: object) -> None:
    """No optional fields, extra keys, coerced versions, or unbounded identifiers are accepted."""
    event = _request()
    event.source["content"] = raw
    assert _parse(event) is None


def test_request_validation_rejects_other_event_kinds() -> None:
    """Valid content in a different to-device event is not a catalog request."""
    assert _parse(_request(kind="io.mindroom.models.request")) is None


def test_request_validation_accepts_max_length_identifiers() -> None:
    """Both identifier limits are inclusive."""
    assert _parse(_request(request_id="x" * 128, room_id="y" * 1024)) is not None


@pytest.mark.asyncio
async def test_only_current_authenticated_devices_of_elected_rooms_are_admitted(tmp_path: Path) -> None:
    """Invalid device proofs and non-posters cause no membership lookup and no response."""
    harness = _setup(tmp_path)
    event = _request()
    await harness.callback(nio.UnknownToDeviceEvent(event.source, event.sender, event.type))
    await harness.callback(_request(device="OTHER"))
    wrong_key = _request()
    wrong_key.authenticated_sender = nio.AuthenticatedDevice(USER, "REQUESTER", "wrong", "REQUESTER")
    await harness.callback(wrong_key)
    wrong_user = _request()
    wrong_user.sender = "@other:localhost"
    await harness.callback(wrong_user)
    harness.election[ROOM] = False
    await harness.callback(event)
    harness.client.joined_members.assert_not_awaited()
    harness.client.encrypted_to_device.assert_not_awaited()


@pytest.mark.asyncio
async def test_membership_and_responder_authorization_required(tmp_path: Path) -> None:
    """A cached join is not proof; both current membership and at least one reply grant are required."""
    harness = _setup(tmp_path)
    harness.client.joined_members.return_value = joined_response(harness.poster_id, harness.agent_id)
    await harness.callback(_request())
    harness.client.encrypted_to_device.assert_not_awaited()
    harness.client.joined_members.return_value = joined_response(harness.poster_id, USER)
    await harness.callback(_request(request_id="r2"))
    harness.client.encrypted_to_device.assert_not_awaited()
    harness.client.joined_members.return_value = joined_response(harness.poster_id, USER, harness.agent_id)
    harness.config.agents["helper"].access = ResponderAccessConfig(users=["@somebody-else:localhost"])
    await harness.callback(_request(request_id="r3"))
    harness.client.encrypted_to_device.assert_not_awaited()
    assert harness.client.joined_members.await_count == 3


@pytest.mark.parametrize("changed", ["device", "poster"])
@pytest.mark.asyncio
async def test_checks_live_destination_after_membership_lookup(tmp_path: Path, changed: str) -> None:
    """Neither a rotated device nor a replaced room poster can receive a stale authorization."""
    harness = _setup(tmp_path)

    async def joined(_room_id: str) -> nio.JoinedMembersResponse:
        if changed == "poster":
            harness.election[ROOM] = False
        else:
            harness.client.olm.device_store[USER]["REQUESTER"] = OlmDevice(
                USER,
                "REQUESTER",
                {"ed25519": "rotated", "curve25519": "rotated"},
            )
        return joined_response(harness.poster_id, USER, harness.agent_id)

    harness.client.joined_members.side_effect = joined
    await harness.callback(_request())
    harness.client.joined_members.assert_awaited_once_with(ROOM)
    harness.client.encrypted_to_device.assert_not_awaited()


@pytest.mark.asyncio
async def test_catalog_is_encrypted_to_the_requesting_device_and_tracks_live_reload(
    tmp_path: Path,
    fake_plain_member_reads: AsyncMock,
) -> None:
    """An ordinary room member gets exact schema and sees plugin edits without restarting the receiver."""
    harness = _setup(tmp_path)
    source = "@command('hello', description={description!r}, aliases=('greet',))\nasync def hello(ctx): return 'hi'\n"
    root = tmp_path / "greeter"
    module = _write_command_plugin(root, "greeter", source.format(description="Say hello"))
    harness.config.plugins = [PluginEntryConfig(path=str(root))]
    publish_plugins(prepare_plugins(harness.config, harness.paths))
    assert USER not in harness.config.administrators
    await harness.callback(_request())
    fake_plain_member_reads.assert_awaited_once_with(harness.client, ROOM)
    [call] = harness.client.encrypted_to_device.await_args_list
    [message] = call.args
    assert call.kwargs == {"recipient_ed25519": "REQUESTER", "volatile": True}
    assert (message.type, message.recipient, message.recipient_device) == (
        "io.mindroom.commands.response",
        USER,
        "REQUESTER",
    )
    registry = config_plugins(harness.config, harness.paths).commands
    entry = {"name": "hello", "syntax": "/hello", "description": "Say hello", "builtin": False, "aliases": ["greet"]}
    entries = [*BUILTIN_COMMAND_REGISTRY.catalog_entries(), entry]
    assert message.content == {
        "version": 1,
        "request_id": "r1",
        "room_id": ROOM,
        "revision": registry.catalog_revision(entries),
        "commands": entries,
    }

    module.write_text("from mindroom.plugin_api import command\n" + source.format(description="Welcome the room"))
    publish_plugins(prepare_plugins(harness.config, harness.paths))
    await harness.callback(_request(request_id="reload"))
    updated = harness.client.encrypted_to_device.await_args.args[0].content
    assert updated["request_id"] == "reload"
    assert updated["commands"][-1] == {**entry, "description": "Welcome the room"}
    assert updated["revision"] != message.content["revision"]


@pytest.mark.parametrize(("count", "description"), [(256, "Small"), (40, "🌐" * 300)])
@pytest.mark.asyncio
async def test_catalog_overflow_sends_no_partial_response(tmp_path: Path, count: int, description: str) -> None:
    """Both entry count and escaped payload size are independent hard limits."""
    harness = _setup(tmp_path)
    root = tmp_path / "big"
    _write_command_plugin(
        root,
        "big",
        f"""
def define(name):
    @command(name, description={description!r})
    async def run(ctx): return name
    return run
for i in range({count}):
    globals()[f"handler_{{i}}"] = define(f"entry{{i}}")
""",
    )
    harness.config.plugins = [PluginEntryConfig(path=str(root))]
    publish_plugins(prepare_plugins(harness.config, harness.paths))
    entries = config_plugins(harness.config, harness.paths).commands.catalog_entries()
    assert len(entries) == len(BUILTIN_COMMAND_REGISTRY.catalog_entries()) + count
    await harness.callback(_request())
    harness.client.encrypted_to_device.assert_not_awaited()


@pytest.mark.asyncio
async def test_bounds_apply_before_queueing_and_expired_work_releases_slots(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Devices share a user's four slots; all users share eight; queued work keeps its original deadline."""
    queued: deque[tuple[_Callback, nio.AuthenticatedToDeviceEvent]] = deque()
    now = [20.0]
    clock = SimpleNamespace(monotonic=lambda: now[0])
    monkeypatch.setattr("mindroom.matrix.olm_to_device.time", clock)

    def wrap(callback: _Callback) -> _Callback:
        async def enqueue(event: nio.AuthenticatedToDeviceEvent) -> None:
            queued.append((callback, event))

        return enqueue

    harness = _setup(tmp_path, wrap=wrap)
    users = (USER, "@second:localhost", "@third:localhost")
    harness.client.olm = known_devices({user: ["A", "B"] for user in users})
    for user in users[:2]:
        for idx in range(5):
            await harness.callback(_request(sender=user, device="A" if idx % 2 else "B", request_id=str(idx)))
    await harness.callback(_request(sender=users[2], device="A"))
    assert [event.sender for _, event in queued] == [users[0]] * 4 + [users[1]] * 4

    now[0] += 12.0
    with capture_logs() as logs:
        while queued:
            callback, event = queued.popleft()
            await callback(event)
    harness.client.joined_members.assert_not_awaited()
    with capture_logs() as retry_logs:
        await harness.callback(_request(device="B", request_id="0"))
    assert not queued
    assert [entry["reason"] for entry in retry_logs] == ["duplicate_expired"]
    assert [(log["reason"], log["phase"], log["queue_ms"], log["phase_ms"], log["elapsed_ms"]) for log in logs] == [
        ("timeout", "queue", 12000, 12000, 12000),
    ] * 8
    await harness.callback(_request(device="B", request_id="fresh"))
    await harness.callback(_request(sender=users[2], device="A"))  # A previous admission refusal is not an expiry.
    assert len(queued) == 2


@pytest.mark.asyncio
async def test_completed_requests_share_a_rate_window_and_tracked_users_expire(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Completed lookups still count; inactive users leave the bounded tracking map at window expiry."""
    now = [20.0]
    clock = SimpleNamespace(monotonic=lambda: now[0])
    monkeypatch.setattr("mindroom.matrix.olm_to_device.time", clock)
    monkeypatch.setattr("mindroom.orchestration.catalogs.command_receiver._MAX_RATE_USERS", 1)
    harness = _setup(tmp_path)
    other = "@other:localhost"
    harness.client.olm = known_devices({USER: ["A", "B"], other: ["A"]})
    for idx in range(8):
        await harness.callback(_request(device="A" if idx % 2 else "B", request_id=str(idx)))
    with capture_logs() as logs:
        await harness.callback(_request(device="B", request_id="8"))
        await harness.callback(_request(sender=other, device="A"))
    assert [(log["sender"], log["reason"]) for log in logs if log["event"] == "command_catalog_dropped"] == [
        (USER, "rate_limited_window"),
        (other, "rate_limited_window"),
    ]
    assert harness.client.joined_members.await_count == 8
    now[0] += 12.0
    await harness.callback(_request(sender=other, device="A"))
    assert harness.client.joined_members.await_count == 9


@pytest.mark.parametrize("phase", ["scope", "encrypted_send"])
@pytest.mark.asyncio
async def test_deadline_cancels_work_and_suppresses_duplicate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
) -> None:
    """A hung homeserver does not hold a slot or receive work again for the expired request."""
    monkeypatch.setattr("mindroom.orchestration.catalogs.command_receiver._DEADLINE_SECONDS", 0.15)
    harness = _setup(tmp_path)

    async def stall(*_args: object, **_kwargs: object) -> None:
        await asyncio.Event().wait()

    blocked = harness.client.joined_members if phase == "scope" else harness.client.encrypted_to_device
    blocked.side_effect = stall
    with capture_logs() as logs:
        await harness.callback(_request())
    blocked.assert_awaited_once()
    blocked.reset_mock(side_effect=True)
    harness.client.encrypted_to_device.reset_mock()
    with capture_logs() as retry_logs:
        await harness.callback(_request())
    harness.client.encrypted_to_device.assert_not_awaited()
    assert [entry["reason"] for entry in retry_logs] == ["duplicate_expired"]
    [timeout] = logs
    assert (timeout["event"], timeout["reason"], timeout["phase"]) == ("command_catalog_dropped", "timeout", phase)
    assert 0 <= timeout["queue_ms"] < timeout["phase_ms"] <= timeout["elapsed_ms"]
    await harness.callback(_request(request_id="fresh"))
    harness.client.encrypted_to_device.assert_awaited_once()


@pytest.mark.asyncio
async def test_inner_timeout_is_logged_as_catalog_failure(tmp_path: Path) -> None:
    """A TimeoutError from the membership read is not the receiver deadline."""
    harness = _setup(tmp_path)
    harness.client.joined_members.side_effect = TimeoutError
    with capture_logs() as logs:
        await harness.callback(_request())
    assert logs == [
        {"event": "command_catalog_failed", "log_level": "warning", "sender": USER, "error_type": "TimeoutError"},
    ]
    harness.client.encrypted_to_device.assert_not_awaited()
    harness.client.joined_members.side_effect = None
    await harness.callback(_request())
    harness.client.encrypted_to_device.assert_awaited_once()


@pytest.mark.asyncio
async def test_cancelled_catalog_request_releases_its_slot_and_logs_drop(tmp_path: Path) -> None:
    """Cancellation is observable, propagates, and does not strand a request slot."""
    harness = _setup(tmp_path)
    harness.client.joined_members.side_effect = asyncio.CancelledError
    with capture_logs() as logs, pytest.raises(asyncio.CancelledError):
        await harness.callback(_request())
    assert [entry["reason"] for entry in logs if entry["event"] == "command_catalog_dropped"] == ["cancelled"]
    harness.client.encrypted_to_device.assert_not_awaited()
    harness.client.joined_members.side_effect = None
    await harness.callback(_request())
    harness.client.encrypted_to_device.assert_awaited_once()
