"""Authenticated discovery requests use live scope, private replies, and bounds."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from types import MethodType, SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock

import nio
import pytest
from nio.crypto import OlmDevice
from nio.crypto.device import TrustState
from PIL import Image
from structlog.testing import capture_logs

from mindroom.agent_reply_membership import AgentReplyMembershipIndex
from mindroom.config.access import ResponderAccessConfig
from mindroom.config.agent import AgentConfig, TeamConfig
from mindroom.config.main import Config
from mindroom.config.models import ModelConfig, ReasoningConfig
from mindroom.entity_resolution import entity_identity_registry
from mindroom.matrix.olm_to_device import send_encrypted_to_device
from mindroom.matrix.room_membership import ensure_room_membership_synced
from mindroom.model_catalog_receiver import (
    _MAX_USER_REQUESTS,
    _Receiver,
    register_model_catalog_receiver,
)
from mindroom.room_steward import room_poster
from mindroom.thread_models import set_thread_model_override
from tests.room_settings_helpers import set_room_model_override
from tests.runtime_fixture_helpers import bind_runtime_paths, runtime_paths_for, test_runtime_paths
from tests.test_model_selection_scope import ROOM, USER, joined_response, picker_client, picker_setup
from tests.test_olm_to_device import olm_transport

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

pytestmark = pytest.mark.usefixtures("enforce_turn_authorization")


def request(**changes: object) -> nio.AuthenticatedToDeviceEvent:
    """Build the authenticated transport event with no claimed device fields."""
    content = {"version": 1, "request_id": "request-1", "room_id": ROOM, "thread_id": "$root"}
    content.update(changes)
    return nio.AuthenticatedToDeviceEvent(
        source={"content": content},
        sender=USER,
        type="io.mindroom.models.request",
        authenticated_sender=nio.AuthenticatedDevice(USER, "REQUESTER", "curve", "fingerprint"),
    )


def device_request(user_id: str, device_id: str, request_id: str) -> nio.AuthenticatedToDeviceEvent:
    """Build one request from a device whose keys are its device ID."""
    event = request(request_id=request_id)
    event.sender = user_id
    event.authenticated_sender = nio.AuthenticatedDevice(user_id, device_id, device_id, device_id)
    return event


def dropped(logs: list[dict]) -> list[str]:
    """Return the reason of each logged drop, in order."""
    return [entry["reason"] for entry in logs if entry["event"] == "model_catalog_dropped"]


def known_devices(devices: dict[str, list[str]]) -> SimpleNamespace:
    """Register each user's devices with keys equal to their device IDs."""
    return SimpleNamespace(
        device_store={
            user_id: {name: OlmDevice(user_id, name, {"ed25519": name, "curve25519": name}) for name in names}
            for user_id, names in devices.items()
        },
    )


def receiver_setup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    answers_in_room: Callable[[str], bool] = lambda _room_id: True,
) -> tuple:
    """Retain real scope validation and catalog, replacing only outbound transport."""
    client, config, paths, index, router, agent = picker_setup(tmp_path)
    device = OlmDevice(USER, "REQUESTER", {"ed25519": "fingerprint", "curve25519": "curve"})
    client.olm = SimpleNamespace(device_store={USER: {"REQUESTER": device}})
    sent = AsyncMock()
    monkeypatch.setattr("mindroom.model_catalog_receiver.send_encrypted_to_device", sent)
    current = [config]
    register_model_catalog_receiver(
        client=client,
        runtime_paths=paths,
        config_getter=lambda: current[0],
        membership_index=index,
        answers_in_room=answers_in_room,
        callback_wrapper=lambda callback: callback,
    )
    callback = client.add_to_device_callback.call_args.args[0]
    return callback, client, current, sent, router, agent


@pytest.mark.asyncio
async def test_authenticated_catalog_reply_and_live_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Discovery returns exact allowlisted scope and current inherited model."""
    callback, client, current, sent, _, agent = receiver_setup(tmp_path, monkeypatch)
    with capture_logs() as logs:
        await callback(request())
    [answered] = logs
    assert answered["event"] == "model_catalog_answered"
    assert answered["log_level"] == "info"
    assert answered["model_count"] == 1
    phases = ("queue_ms", "preparation_ms", "scope_ms", "revalidation_ms", "encrypted_send_ms")
    assert all(0 <= answered[phase] <= answered["elapsed_ms"] for phase in phases)
    assert {key: answered[key] for key in ("sender", "sender_device_id", "request_id", "room_id", "thread_id")} == {
        "sender": USER,
        "sender_device_id": "REQUESTER",
        "request_id": "request-1",
        "room_id": ROOM,
        "thread_id": "$root",
    }
    reply = sent.call_args.kwargs
    assert reply["event_type"] == "io.mindroom.models.response"
    assert sent.call_args.args[1].device_id == "REQUESTER"
    content = reply["content"]
    assert content["agent_user_ids"] == [agent]
    assert content["capabilities"] == ["model_selection", "thread_model_on_root"]
    assert content["selection"] == {
        "override": None,
        "inherited": [{"entity": "helper", "user_id": agent, "model": "default", "source": "agent"}],
    }
    assert content["request_id"] == "request-1"
    old_revision = content["catalog_revision"]
    current[0] = current[0].model_copy(deep=True)
    current[0].models["default"].display_name = "Updated label"
    await callback(request())  # A lost successful reply can be retried under the same ID.
    assert sent.call_args.kwargs["content"]["models"][0]["display_name"] == "Updated label"
    assert sent.call_args.kwargs["content"]["catalog_revision"] != old_revision
    client.verify_device.assert_not_called()


@pytest.mark.parametrize("threaded", [False, True], ids=["room", "thread"])
@pytest.mark.asyncio
async def test_catalog_reads_only_the_scope_needed_for_delivery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    threaded: bool,
) -> None:
    """Prove the root and prepare the catalog before the only membership read."""
    callback, client, current, sent, _, _ = receiver_setup(tmp_path, monkeypatch)
    Image.new("RGB", (1, 1)).save(tmp_path / "icon.png")
    current[0].models["default"].icon = "icon.png"
    upload_started = asyncio.Event()

    async def upload(*_args: object, **_kwargs: object) -> tuple:
        upload_started.set()
        return nio.UploadResponse("mxc://localhost/image"), None

    async def fetch_root(*_args: str) -> nio.RoomGetEventResponse:
        await upload_started.wait()  # Preparation must make progress while the root read is in flight.
        return client.room_get_event.return_value

    client.upload.side_effect = upload
    client.room_get_event.side_effect = fetch_root
    event = request()
    if not threaded:
        del event.source["content"]["thread_id"]

    await callback(event)

    sent.assert_awaited_once()
    reads = [call[0] for call in client.mock_calls if call[0] in {"joined_members", "room_get_event", "upload"}]
    root = ["room_get_event"] if threaded else []
    assert reads == [*root, "upload", "joined_members"]


@pytest.mark.asyncio
async def test_catalog_acquires_the_shared_crypto_lock_once_for_members_and_once_for_send(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only the authoritative membership read and the send contend with other encrypted traffic."""
    callback, client, _, sent, _, _ = receiver_setup(tmp_path, monkeypatch)
    lock = asyncio.Lock()
    membership_waiting = asyncio.Event()
    acquisitions = []

    async def joined_members(_room_id: str) -> nio.JoinedMembersResponse:
        membership_waiting.set()
        async with lock:
            acquisitions.append("joined_members")
            return client.joined_members.return_value

    async def encrypted_to_device(message: nio.ToDeviceMessage, *, recipient_ed25519: str) -> nio.ToDeviceResponse:
        assert recipient_ed25519 == "fingerprint"
        async with lock:
            acquisitions.append("encrypted_to_device")
            return nio.ToDeviceResponse(message)

    client.joined_members.side_effect = joined_members
    client.encrypted_to_device.side_effect = encrypted_to_device
    sent.side_effect = send_encrypted_to_device

    async with lock:  # Another operation owns the client's shared lock.
        answer = asyncio.create_task(callback(request()))
        async with asyncio.timeout(5):
            await membership_waiting.wait()
        assert acquisitions == []
    await answer

    assert acquisitions == ["joined_members", "encrypted_to_device"]


@pytest.mark.asyncio
async def test_catalog_reflects_eligible_agents_who_join_during_the_root_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Build the reply from the authoritative member list, not the cached projection."""
    callback, client, current, sent, router, agent = receiver_setup(tmp_path, monkeypatch)
    config = current[0]
    config.agents["second"] = AgentConfig(display_name="Second", access=ResponderAccessConfig(users=[USER]))
    paths = runtime_paths_for(config)
    current[0] = bind_runtime_paths(config, paths)
    second = entity_identity_registry(current[0], paths).current_id("second").full_id

    async def fetch_root(*_args: str) -> nio.RoomGetEventResponse:
        client.joined_members.return_value = joined_response(USER, router, agent, second)
        return client.room_get_event.return_value

    client.room_get_event.side_effect = fetch_root
    await callback(request())
    content = sent.call_args.kwargs["content"]
    assert set(content["agent_user_ids"]) == {agent, second}
    assert {entry["user_id"] for entry in content["selection"]["inherited"]} == {agent, second}


@pytest.mark.asyncio
async def test_requester_departure_during_root_read_prevents_reply(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The authoritative membership check catches a requester leaving during the root read."""
    callback, client, _, sent, router, agent = receiver_setup(tmp_path, monkeypatch)

    async def fetch_root(*_args: str) -> nio.RoomGetEventResponse:
        client.joined_members.return_value = joined_response(router, agent)
        return client.room_get_event.return_value

    client.room_get_event.side_effect = fetch_root
    with capture_logs() as logs:
        await callback(request())
    sent.assert_not_awaited()
    assert dropped(logs) == ["not_joined"]


@pytest.mark.parametrize(
    "changes",
    [
        {"version": 2},
        {"version": True},
        {"thread_id": None},
        {"request_id": "x" * 129},
        {"room_id": ""},
        {"sender": USER},
        {"device_id": "REQUESTER"},
    ],
)
@pytest.mark.asyncio
async def test_malformed_requests_receive_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    changes: dict,
) -> None:
    """Unknown fields, bounds and optional-thread typing fail closed."""
    callback, client, _, sent, _, _ = receiver_setup(tmp_path, monkeypatch)
    with capture_logs() as logs:
        await callback(request(**changes))
    sent.assert_not_awaited()
    client.joined_members.assert_not_awaited()
    assert dropped(logs) == ["unparseable"]
    assert "request_id" not in logs[0]


@pytest.mark.asyncio
async def test_other_to_device_types_are_not_logged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only model requests count as dropped; the router receives other to-device traffic too."""
    callback, _, _, sent, _, _ = receiver_setup(tmp_path, monkeypatch)
    event = request()
    event.type = "m.room_key_request"
    with capture_logs() as logs:
        await callback(event)
    sent.assert_not_awaited()
    assert logs == []


@pytest.mark.parametrize(
    ("denial", "reason"),
    [
        ("plaintext", None),
        ("blocked", "unknown_sender_device"),
        ("deleted", "unknown_sender_device"),
        ("historical_fingerprint", "unknown_sender_device"),
        ("historical_curve", "unknown_sender_device"),
        ("unknown_device", "unknown_sender_device"),
        ("requester_left", "not_joined"),
        ("agent_left", "no_addressable_agent"),
        ("wrong_thread", "thread_root_unreadable"),
        ("wrong_room", "room_unavailable"),
    ],
)
@pytest.mark.asyncio
async def test_unauthorized_requests_receive_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    denial: str,
    reason: str | None,
) -> None:
    """Authenticated device and current real room/root access are both required."""
    callback, client, _, sent, router, agent = receiver_setup(tmp_path, monkeypatch)
    event = request()
    if denial == "plaintext":
        event = nio.UnknownToDeviceEvent(source=event.source, sender=USER, type=event.type)
    elif denial == "blocked":
        client.olm.device_store[USER]["REQUESTER"].trust_state = TrustState.blacklisted
    elif denial == "deleted":
        client.olm.device_store[USER]["REQUESTER"].deleted = True
    elif denial == "historical_fingerprint":
        event.authenticated_sender = replace(event.authenticated_sender, ed25519="previous")
    elif denial == "historical_curve":
        event.authenticated_sender = replace(event.authenticated_sender, curve25519="previous")
    elif denial == "unknown_device":
        event.authenticated_sender = replace(event.authenticated_sender, device_id="OTHER")
    elif denial == "requester_left":
        client.joined_members.return_value = joined_response(router, agent)
    elif denial == "agent_left":
        client.joined_members.return_value = joined_response(USER, router)
    elif denial == "wrong_thread":
        event = request(thread_id="$other")
    else:
        event = request(room_id="!other:localhost")
    with capture_logs() as logs:
        await callback(event)
    sent.assert_not_awaited()
    assert dropped(logs) == ([] if reason is None else [reason])


@pytest.mark.parametrize(
    ("joined", "local_icon"),
    [(True, False), (True, True), (False, True)],
    ids=["joined-no-icon", "joined-local-icon", "not-joined-local-icon"],
)
@pytest.mark.asyncio
async def test_requester_missing_from_partial_projection_gets_live_scope(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    joined: bool,
    local_icon: bool,
) -> None:
    """A Sliding Sync projection can omit a joined requester, but cannot authorize icon uploads for them."""
    callback, client, current, sent, router, agent = receiver_setup(tmp_path, monkeypatch)
    room = client.rooms[ROOM]
    room.members_synced = False
    room.remove_member(USER)
    if local_icon:
        Image.new("RGB", (1, 1)).save(tmp_path / "icon.png")
        current[0].models["default"].icon = "icon.png"
        current[0].models["hosted"] = ModelConfig(provider="openai", id="test-hosted", icon="mxc://localhost/hosted")
    if not joined:
        client.joined_members.return_value = joined_response(router, agent)

    with capture_logs() as logs:
        await callback(request())

    client.joined_members.assert_awaited_once_with(ROOM)
    client.upload.assert_not_awaited()
    if joined:
        sent.assert_awaited_once()
        models = {entry["key"]: entry for entry in sent.call_args.kwargs["content"]["models"]}
        assert "icon_url" not in models["default"]
        if local_icon:
            assert models["hosted"]["icon_url"] == "mxc://localhost/hosted"
    else:
        sent.assert_not_awaited()
        assert dropped(logs) == ["not_joined"]


@pytest.mark.asyncio
async def test_unknown_requester_reuses_published_icons(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Existing icon URIs do not require permission to upload during preparation."""
    callback, client, current, sent, _, _ = receiver_setup(tmp_path, monkeypatch)
    icon = tmp_path / "icon.png"
    Image.new("RGB", (1, 1), "red").save(icon)
    current[0].models["default"].icon = icon.name
    client.upload.return_value = nio.UploadResponse("mxc://localhost/image"), None
    await callback(request())
    published = sent.call_args.kwargs["content"]
    assert published["models"][0]["icon_url"] == "mxc://localhost/image"

    room = client.rooms[ROOM]
    room.members_synced = False
    room.remove_member(USER)
    client.joined_members.reset_mock()
    sent.reset_mock()
    await callback(request())

    sent.assert_awaited_once()
    assert sent.call_args.kwargs["content"] == published
    client.upload.assert_awaited_once()  # Only the request with a cached join uploaded.
    client.joined_members.assert_awaited_once_with(ROOM)

    Image.new("RGB", (1, 1), "blue").save(icon)
    await callback(request())

    assert "icon_url" not in sent.call_args.kwargs["content"]["models"][0]
    client.upload.assert_awaited_once()


@pytest.mark.parametrize(
    ("cached_joined", "live_joined"),
    [(False, False), (False, True), (True, True)],
    ids=["not-joined", "recently-joined", "cached-join"],
)
@pytest.mark.asyncio
async def test_membership_snapshot_supersedes_projection_for_icon_uploads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cached_joined: bool,
    live_joined: bool,
) -> None:
    """The cached snapshot gates uploads; only the live joined list decides whether to reply."""
    callback, client, current, sent, router, agent = receiver_setup(tmp_path, monkeypatch)
    Image.new("RGB", (1, 1)).save(tmp_path / "icon.png")
    current[0].models["default"].icon = "icon.png"
    uri = "mxc://localhost/image"
    client.upload.return_value = nio.UploadResponse(uri), None
    room = client.rooms[ROOM]
    room.members_synced = False
    if live_joined:
        room.remove_member(USER)  # The bot has not seen the join in sync.
    if not cached_joined:
        client.joined_members.return_value = joined_response(router, agent)
    assert await ensure_room_membership_synced(client, room, sender_id=USER)
    client.joined_members.reset_mock()
    if live_joined:
        client.joined_members.return_value = joined_response(router, agent, USER)

    with capture_logs() as logs:
        await callback(request())

    client.joined_members.assert_awaited_once_with(ROOM)
    assert client.upload.await_count == int(cached_joined)
    if live_joined:
        sent.assert_awaited_once()
        assert sent.call_args.kwargs["content"]["models"][0].get("icon_url") == (uri if cached_joined else None)
    else:
        sent.assert_not_awaited()
        assert dropped(logs) == ["not_joined"]


@pytest.mark.parametrize("invited", [False, True], ids=["absent", "invited"])
@pytest.mark.asyncio
async def test_cached_nonmember_does_not_trigger_icon_upload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    invited: bool,
) -> None:
    """A requester known not to be joined must not cause preparation work."""
    callback, client, current, sent, _, _ = receiver_setup(tmp_path, monkeypatch)
    Image.new("RGB", (1, 1)).save(tmp_path / "icon.png")
    current[0].models["default"].icon = "icon.png"
    room = client.rooms[ROOM]
    room.remove_member(USER)
    if invited:
        room.add_member(USER, None, None, invited=True)

    with capture_logs() as logs:
        await callback(request())

    assert dropped(logs) == ["not_joined"]
    client.upload.assert_not_awaited()
    client.room_get_event.assert_not_awaited()
    client.joined_members.assert_not_awaited()
    sent.assert_not_awaited()


@pytest.mark.asyncio
async def test_departure_during_icon_upload_prevents_reply(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A cached join does not authorize a reply after the requester leaves during preparation."""
    callback, client, current, sent, router, agent = receiver_setup(tmp_path, monkeypatch)
    Image.new("RGB", (1, 1)).save(tmp_path / "icon.png")
    current[0].models["default"].icon = "icon.png"

    async def upload(*_args: object, **_kwargs: object) -> tuple:
        client.joined_members.return_value = joined_response(router, agent)
        return nio.UploadResponse("mxc://localhost/image"), None

    client.upload.side_effect = upload
    with capture_logs() as logs:
        await callback(request())
    sent.assert_not_awaited()
    assert dropped(logs) == ["not_joined"]


@pytest.mark.asyncio
async def test_invalid_root_cancels_in_flight_icon_upload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A denied root does not wait for icon work or reach the membership read."""
    callback, client, current, sent, _, _ = receiver_setup(tmp_path, monkeypatch)
    Image.new("RGB", (1, 1)).save(tmp_path / "icon.png")
    current[0].models["default"].icon = "icon.png"
    upload_started = asyncio.Event()
    upload_cancelled = asyncio.Event()

    async def upload(*_args: object, **_kwargs: object) -> None:
        upload_started.set()
        try:
            await asyncio.Event().wait()
        finally:
            upload_cancelled.set()

    async def fetch_root(*_args: str) -> nio.RoomGetEventResponse:
        await upload_started.wait()
        return client.room_get_event.return_value

    client.upload.side_effect = upload
    client.room_get_event.side_effect = fetch_root
    with capture_logs() as logs:
        await callback(request(thread_id="$other"))

    assert dropped(logs) == ["thread_root_unreadable"]
    assert upload_cancelled.is_set()
    client.joined_members.assert_not_awaited()
    sent.assert_not_awaited()


@pytest.mark.parametrize("large", ["count", "payload"])
@pytest.mark.asyncio
async def test_limits_do_not_return_partial_catalog(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    large: str,
) -> None:
    """Over-limit catalogs become unavailable, never silently truncated."""
    callback, _, current, sent, _, _ = receiver_setup(tmp_path, monkeypatch)
    current[0].models = {
        str(i): ModelConfig(provider="openai", id="x" * (300 if large == "payload" else 1))
        for i in range(256 if large == "payload" else 257)
    }
    with capture_logs() as logs:
        await callback(request())
    sent.assert_not_awaited()
    assert dropped(logs) == ["response_too_large" if large == "payload" else "too_many_models"]


@pytest.mark.asyncio
async def test_duplicates_and_capacity_are_bounded_before_task_queue(
    tmp_path: Path,
) -> None:
    """Flooded callbacks cannot enqueue unbounded background scope/icon work."""
    client, config, paths, index, _, _ = picker_setup(tmp_path)
    device = OlmDevice(USER, "REQUESTER", {"ed25519": "fingerprint", "curve25519": "curve"})
    client.olm = SimpleNamespace(device_store={USER: {"REQUESTER": device}})
    queued = []

    def wrapper(callback: object) -> object:
        async def enqueue(event: object) -> None:
            queued.append((callback, event))

        return enqueue

    register_model_catalog_receiver(
        client=client,
        runtime_paths=paths,
        config_getter=lambda: config,
        membership_index=index,
        answers_in_room=lambda _room_id: True,
        callback_wrapper=wrapper,
    )
    callback = client.add_to_device_callback.call_args.args[0]
    with capture_logs() as logs:
        await asyncio.gather(*(callback(request()) for _ in range(50)))
    assert len(queued) == 1
    assert dropped(logs) == ["duplicate_in_flight"] * 49
    with capture_logs() as logs:
        await asyncio.gather(*(callback(request(request_id=str(i))) for i in range(50)))
    assert len(queued) == 4
    assert dropped(logs) == ["rate_limited_user_inflight"] * 47


@pytest.mark.asyncio
async def test_shared_in_flight_pool_drop_is_logged(tmp_path: Path) -> None:
    """A request beyond the shared in-flight pool logs the global limit as its reason."""
    client, config, paths, index, _, _ = picker_setup(tmp_path)
    users = [f"@user{i}:localhost" for i in range(9)]
    client.olm = known_devices({user: ["DEVICE"] for user in users})

    def wrapper(_callback: object) -> object:
        async def enqueue(_event: object) -> None:
            return None

        return enqueue

    register_model_catalog_receiver(
        client=client,
        answers_in_room=lambda _room_id: True,
        runtime_paths=paths,
        config_getter=lambda: config,
        membership_index=index,
        callback_wrapper=wrapper,
    )
    callback = client.add_to_device_callback.call_args.args[0]
    with capture_logs() as logs:
        for user in users:
            await callback(device_request(user, "DEVICE", "same-id"))
    assert dropped(logs) == ["rate_limited_global"]
    assert logs[0]["sender"] == users[-1]


@pytest.mark.asyncio
async def test_one_account_with_many_devices_leaves_capacity_for_other_users(tmp_path: Path) -> None:
    """Logging one account into more devices does not let it hold every shared slot."""
    client, config, paths, index, _, _ = picker_setup(tmp_path)
    other = "@other:localhost"
    devices = [f"DEVICE{i}" for i in range(64)]
    client.olm = known_devices({USER: devices, other: ["OTHER"]})
    queued = []

    def wrapper(_callback: object) -> object:
        async def enqueue(event: object) -> None:
            queued.append(event)

        return enqueue

    register_model_catalog_receiver(
        client=client,
        runtime_paths=paths,
        config_getter=lambda: config,
        membership_index=index,
        answers_in_room=lambda _room_id: True,
        callback_wrapper=wrapper,
    )
    callback = client.add_to_device_callback.call_args.args[0]

    for name in devices:
        await callback(device_request(USER, name, name))
    await callback(device_request(other, "OTHER", "other"))

    assert [event.sender for event in queued].count(USER) == 4
    assert [event.sender for event in queued][-1] == other


@pytest.mark.asyncio
async def test_completed_requests_from_many_devices_share_one_rate_window(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finishing each request on a fresh device cannot bypass the per-user window or take more rate-table entries."""
    client, config, paths, index, _, _ = picker_setup(tmp_path)
    other = "@other:localhost"
    devices = [f"DEVICE{i}" for i in range(20)]
    client.olm = known_devices({USER: devices, other: ["OTHER"]})
    monkeypatch.setattr("mindroom.model_catalog_receiver.send_encrypted_to_device", AsyncMock())
    receivers: list[_Receiver] = []
    admitted: list[str] = []

    def wrapper(callback: object) -> object:
        assert isinstance(callback, MethodType)
        assert isinstance(callback.__self__, _Receiver)
        receivers.append(callback.__self__)

        async def run(event: nio.AuthenticatedToDeviceEvent) -> None:
            admitted.append(event.sender)
            await callback(event)

        return run

    register_model_catalog_receiver(
        client=client,
        runtime_paths=paths,
        config_getter=lambda: config,
        membership_index=index,
        answers_in_room=lambda _room_id: True,
        callback_wrapper=wrapper,
    )
    callback = client.add_to_device_callback.call_args.args[0]

    for name in devices:
        await callback(device_request(USER, name, name))

    assert admitted == [USER] * _MAX_USER_REQUESTS
    assert not receivers[0].admission.active
    assert list(receivers[0].admission.rates) == [USER]
    await callback(device_request(other, "OTHER", "other"))
    assert admitted[-1] == other


@pytest.mark.asyncio
async def test_agent_device_answers_discovery_in_room_without_owner(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An agent answers discovery on its own device, so a room without the owner account has a catalog."""
    _, config, paths, index, _, agent = picker_setup(tmp_path)
    client = picker_client(config, paths, USER, account="helper")
    device = OlmDevice(USER, "REQUESTER", {"ed25519": "fingerprint", "curve25519": "curve"})
    client.olm = SimpleNamespace(device_store={USER: {"REQUESTER": device}})
    sent = AsyncMock()
    monkeypatch.setattr("mindroom.model_catalog_receiver.send_encrypted_to_device", sent)
    register_model_catalog_receiver(
        client=client,
        runtime_paths=paths,
        config_getter=lambda: config,
        membership_index=index,
        answers_in_room=lambda _room_id: True,
        callback_wrapper=lambda callback: callback,
    )
    await client.add_to_device_callback.call_args.args[0](request())
    assert sent.call_args.kwargs["content"]["agent_user_ids"] == [agent]


@pytest.mark.asyncio
@pytest.mark.parametrize(("owner_joined", "answering"), [(True, "router"), (False, "helper")])
async def test_one_device_per_room_answers_discovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    owner_joined: bool,
    answering: str,
) -> None:
    """A room has one catalog: its poster's, the owner account where joined, else the agent with the lowest ID."""
    _, config, paths, index, router, agent = picker_setup(tmp_path)
    accounts = ("router", "helper") if owner_joined else ("helper",)
    members = (USER, agent, router) if owner_joined else (USER, agent)
    sent = AsyncMock()
    monkeypatch.setattr("mindroom.model_catalog_receiver.send_encrypted_to_device", sent)
    bots = {}
    for account in accounts:
        client = picker_client(config, paths, *members, account=account)
        device = OlmDevice(USER, "REQUESTER", {"ed25519": "fingerprint", "curve25519": "curve"})
        client.olm = SimpleNamespace(device_store={USER: {"REQUESTER": device}})
        bots[account] = SimpleNamespace(client=client, running=True)
        register_model_catalog_receiver(
            client=client,
            runtime_paths=paths,
            config_getter=lambda: config,
            membership_index=index,
            answers_in_room=lambda room_id, bot=bots[account]: room_poster(bots, room_id) is bot,
            callback_wrapper=lambda callback: callback,
        )
    for bot in bots.values():
        await bot.client.add_to_device_callback.call_args.args[0](request())

    assert [call.args[0] for call in sent.call_args_list] == [bots[answering].client]


@pytest.mark.asyncio
async def test_room_inheritance_excludes_thread_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The reset explanation retains room model while actual override stays separate."""
    callback, _, current, sent, _, agent = receiver_setup(tmp_path, monkeypatch)
    config = current[0]
    paths = runtime_paths_for(config)
    config.models["room"] = ModelConfig(provider="openai", id="room-model")
    config.models["thread"] = ModelConfig(provider="openai", id="thread-model")
    set_room_model_override(paths, room_id=ROOM, model_name="room")
    set_thread_model_override(
        paths,
        thread_id="$root",
        model_name="thread",
        entity_names=("helper",),
        config=config,
    )
    await callback(request())
    assert sent.call_args.kwargs["content"]["selection"] == {
        "override": "thread",
        "inherited": [{"entity": "helper", "user_id": agent, "model": "room", "source": "room"}],
    }
    del config.models["thread"]
    await callback(request(request_id="next"))
    assert sent.call_args.kwargs["content"]["selection"]["override"] is None
    event = request(request_id="room-only")
    del event.source["content"]["thread_id"]
    await callback(event)
    assert "thread_id" not in sent.call_args.kwargs["content"]
    assert sent.call_args.kwargs["content"]["selection"]["override"] is None


@pytest.mark.asyncio
async def test_inherited_model_from_room_models_config_names_its_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An authored `room_models` entry is reported apart from a saved room override and the entity's own model."""
    callback, _, current, sent, _, agent = receiver_setup(tmp_path, monkeypatch)
    config = current[0]
    config.models["lobby"] = ModelConfig(provider="openai", id="lobby-model")
    config.room_models[ROOM] = "lobby"

    await callback(request())

    assert sent.call_args.kwargs["content"]["selection"]["inherited"] == [
        {"entity": "helper", "user_id": agent, "model": "lobby", "source": "room_config"},
    ]


@pytest.mark.asyncio
async def test_inherited_team_and_stale_room_override_name_their_accounts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A team reports its own account and model; a saved room model that left the config falls back to each own."""
    access = ResponderAccessConfig(users=[USER])
    config = bind_runtime_paths(
        Config(
            agents={"helper": AgentConfig(display_name="Helper", access=access)},
            teams={"crew": TeamConfig(display_name="Crew", role="Work", agents=["helper"], model="big", access=access)},
            models={name: ModelConfig(provider="openai", id=f"{name}-model") for name in ("default", "big", "gone")},
        ),
        test_runtime_paths(tmp_path),
    )
    paths = runtime_paths_for(config)
    registry = entity_identity_registry(config, paths)
    agent, team = (registry.current_id(name).full_id for name in ("helper", "crew"))
    client = picker_client(config, paths, USER, agent, team)
    device = OlmDevice(USER, "REQUESTER", {"ed25519": "fingerprint", "curve25519": "curve"})
    client.olm = SimpleNamespace(device_store={USER: {"REQUESTER": device}})
    sent = AsyncMock()
    monkeypatch.setattr("mindroom.model_catalog_receiver.send_encrypted_to_device", sent)
    register_model_catalog_receiver(
        client=client,
        answers_in_room=lambda _room_id: True,
        runtime_paths=paths,
        config_getter=lambda: config,
        membership_index=AgentReplyMembershipIndex(),
        callback_wrapper=lambda callback: callback,
    )
    callback = client.add_to_device_callback.call_args.args[0]
    set_room_model_override(paths, room_id=ROOM, model_name="gone")
    del config.models["gone"]

    await callback(request())

    assert sent.call_args.kwargs["content"]["selection"]["inherited"] == [
        {"entity": "crew", "user_id": team, "model": "big", "source": "agent"},
        {"entity": "helper", "user_id": agent, "model": "default", "source": "agent"},
    ]


@pytest.mark.asyncio
async def test_selection_reports_model_keys_and_their_reasoning_levels(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An override or inherited model at a level reports its catalog key and the level beside it."""
    callback, _, current, sent, _, agent = receiver_setup(tmp_path, monkeypatch)
    config = current[0]
    paths = runtime_paths_for(config)
    reasoning = ReasoningConfig(levels=["low", "high"], default="low")
    config.models["room"] = ModelConfig(provider="openai", id="room-model", reasoning=reasoning)
    config.models["thread"] = ModelConfig(provider="openai", id="thread-model", reasoning=reasoning)
    set_room_model_override(paths, room_id=ROOM, model_name="room@high")
    set_thread_model_override(
        paths,
        thread_id="$root",
        model_name="thread@high",
        entity_names=("helper",),
        config=config,
    )

    await callback(request())

    assert sent.call_args.kwargs["content"]["selection"] == {
        "override": "thread",
        "reasoning": "high",
        "inherited": [
            {"entity": "helper", "user_id": agent, "model": "room", "reasoning": "high", "source": "room"},
        ],
    }


@pytest.mark.asyncio
async def test_selection_reports_only_an_override_governing_every_picker_entity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An override that another setter applied outside the picker's entities is not this picker's selection."""
    callback, _, current, sent, _, _ = receiver_setup(tmp_path, monkeypatch)
    config = current[0]
    paths = runtime_paths_for(config)
    config.models["thread"] = ModelConfig(provider="openai", id="thread-model")
    set_thread_model_override(
        paths,
        thread_id="$root",
        model_name="thread",
        entity_names=("router", "restricted"),
        config=config,
    )

    await callback(request())

    assert sent.call_args.kwargs["content"]["selection"]["override"] is None


@pytest.mark.parametrize("phase", ["preparation", "scope", "encrypted_send"])
@pytest.mark.asyncio
async def test_deadline_cancels_work_and_suppresses_duplicate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
) -> None:
    """A deadline cancels the current phase, not the next query with a fresh ID."""
    monkeypatch.setattr("mindroom.model_catalog_receiver._DEADLINE_SECONDS", 0.25)
    callback, client, _, sent, _, _ = receiver_setup(tmp_path, monkeypatch)
    cancelled = asyncio.Event()

    async def stalled(*_args: object, **_kwargs: object) -> None:
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    async def fetch_root(*_args: object) -> nio.RoomGetEventResponse:
        await asyncio.sleep(0.03)  # Preparation time must not count toward later phases.
        return client.room_get_event.return_value

    active_phase = {"preparation": client.room_get_event, "scope": client.joined_members, "encrypted_send": sent}
    client.room_get_event.side_effect = fetch_root
    active_phase[phase].side_effect = stalled
    with capture_logs() as logs:
        await callback(request())
    assert cancelled.is_set()
    assert sent.await_count == (1 if phase == "encrypted_send" else 0)
    active_phase[phase].side_effect = None
    sent.reset_mock()
    with capture_logs() as retry_logs:
        await callback(request())
    sent.assert_not_awaited()
    assert dropped(retry_logs) == ["duplicate_expired"]
    assert dropped(logs) == ["timeout"]
    assert logs[0]["phase"] == phase
    assert 0 <= logs[0]["queue_ms"] < logs[0]["phase_ms"] <= logs[0]["elapsed_ms"]
    if phase != "preparation":
        assert logs[0]["elapsed_ms"] - logs[0]["phase_ms"] - logs[0]["queue_ms"] >= 29
    await callback(request(request_id="fresh"))
    sent.assert_awaited_once()


@pytest.mark.parametrize("error", [TimeoutError(), RuntimeError("secret-sentinel")])
@pytest.mark.asyncio
async def test_work_error_logs_once_without_detail_and_releases_capacity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
) -> None:
    """An error inside the work, even a TimeoutError before the deadline, logs one error warning."""
    callback, _, _, sent, _, _ = receiver_setup(tmp_path, monkeypatch)
    sent.side_effect = error
    with capture_logs() as logs:
        await callback(request())
    assert len(logs) == 1
    assert dropped(logs) == ["error"]
    assert logs[0]["log_level"] == "warning"
    assert logs[0]["error_type"] == type(error).__name__
    assert logs[0]["request_id"] == "request-1"
    assert "secret-sentinel" not in repr(logs)
    sent.side_effect = None
    # The same request id again: a leaked reservation would drop it as a duplicate.
    with capture_logs() as logs:
        await callback(request())
    assert [entry["event"] for entry in logs] == ["model_catalog_answered"]
    assert sent.await_count == 2


@pytest.mark.asyncio
async def test_cancelled_request_logs_once_and_releases_capacity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A task cancelled mid-request, as on shutdown, logs one drop, re-raises, and frees its slot."""
    callback, client, _, sent, _, _ = receiver_setup(tmp_path, monkeypatch)
    started = asyncio.Event()

    async def stalled(*_args: object) -> None:
        started.set()
        await asyncio.Event().wait()

    original = client.joined_members.return_value
    client.joined_members.side_effect = stalled
    with capture_logs() as logs:
        task = asyncio.create_task(callback(request()))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    sent.assert_not_awaited()
    assert dropped(logs) == ["cancelled"]
    assert len(logs) == 1
    assert logs[0]["request_id"] == "request-1"
    assert logs[0]["elapsed_ms"] >= 0
    client.joined_members.side_effect = None
    client.joined_members.return_value = original
    await callback(request())
    assert sent.await_count == 1


@pytest.mark.asyncio
async def test_rate_limit_survives_completed_requests(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Finishing each request cannot bypass the per-user request window."""
    callback, _, _, sent, _, _ = receiver_setup(tmp_path, monkeypatch)
    with capture_logs() as logs:
        for i in range(20):
            await callback(request(request_id=str(i)))
    assert sent.await_count == 8
    assert dropped(logs) == ["rate_limited_user_window"] * 12
    assert [entry["event"] for entry in logs].count("model_catalog_answered") == 8


@pytest.mark.asyncio
async def test_queued_request_cannot_repin_replaced_device(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Device replacement after admission cannot redirect the authenticated reply."""
    client, config, paths, index, _, _ = picker_setup(tmp_path)
    device = OlmDevice(USER, "REQUESTER", {"ed25519": "fingerprint", "curve25519": "curve"})
    client.olm = SimpleNamespace(device_store={USER: {"REQUESTER": device}})
    sent = AsyncMock()
    monkeypatch.setattr("mindroom.model_catalog_receiver.send_encrypted_to_device", sent)
    pending = []

    def wrapper(callback: object) -> object:
        async def enqueue(event: object) -> None:
            pending.append((callback, event))

        return enqueue

    register_model_catalog_receiver(
        client=client,
        runtime_paths=paths,
        config_getter=lambda: config,
        membership_index=index,
        answers_in_room=lambda _room_id: True,
        callback_wrapper=wrapper,
    )
    await client.add_to_device_callback.call_args.args[0](request())
    client.olm.device_store[USER]["REQUESTER"] = OlmDevice(
        USER,
        "REQUESTER",
        {"ed25519": "replacement", "curve25519": "new-curve"},
    )
    callback, event = pending[0]
    with capture_logs() as logs:
        await callback(event)
    sent.assert_not_awaited()
    assert dropped(logs) == ["sender_device_changed"]


@pytest.mark.parametrize("change", ["blocked", "replaced", "config", "poster"])
@pytest.mark.asyncio
async def test_final_authorization_rechecks_after_selection_work(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    """Awaited selection preparation cannot authorize stale access at NIO handoff."""
    still_poster = True
    callback, client, current, sent, _, _ = receiver_setup(
        tmp_path,
        monkeypatch,
        answers_in_room=lambda _room_id: still_poster,
    )
    to_thread = asyncio.to_thread
    prepared = False

    async def selection_work(*args: object, **kwargs: object) -> object:
        nonlocal prepared, still_poster
        result = await to_thread(*args, **kwargs)
        if not client.joined_members.await_count:
            return result  # The scope-independent thread override is loaded before membership.
        prepared = True
        if change == "blocked":
            client.olm.device_store[USER]["REQUESTER"].trust_state = TrustState.blacklisted
        elif change == "replaced":
            client.olm.device_store[USER]["REQUESTER"] = OlmDevice(
                USER,
                "REQUESTER",
                {"ed25519": "replacement", "curve25519": "new-curve"},
            )
        elif change == "poster":
            still_poster = False
        else:
            current[0] = current[0].model_copy(deep=True)
        return result

    monkeypatch.setattr(asyncio, "to_thread", selection_work)
    with capture_logs() as logs:
        await callback(request())
    assert prepared
    sent.assert_not_awaited()
    assert dropped(logs) == [
        {
            "blocked": "sender_device_changed",
            "replaced": "sender_device_changed",
            "config": "config_changed",
            "poster": "scope_changed",
        }[change],
    ]


@pytest.mark.asyncio
async def test_config_reload_during_member_read_prevents_delivery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Final application scope validation must reject config replaced while awaiting membership."""
    callback, client, current, sent, _, _ = receiver_setup(tmp_path, monkeypatch)
    original_config = current[0]
    membership = client.joined_members.return_value

    async def joined_members(*_args: object) -> nio.JoinedMembersResponse:
        current[0] = original_config.model_copy(deep=True)
        return membership

    client.joined_members.side_effect = joined_members
    with capture_logs() as logs:
        await callback(request())
    client.joined_members.assert_awaited_once_with(ROOM)
    assert current[0] is not original_config
    sent.assert_not_awaited()
    assert dropped(logs) == ["config_changed"]


@pytest.mark.asyncio
async def test_catalog_receiver_delivers_through_public_nio_transport(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unsupported send arguments must not silently drop an authorized catalog."""
    scope_client, config, paths, index, router, agent = picker_setup(tmp_path)
    async with olm_transport(sender=router, recipient=USER) as (client, peer, requests, _):
        assert peer.olm is not None
        peer_keys = peer.olm.share_keys()["device_keys"]
        await client.receive_response(nio.KeysQueryResponse({USER: {"DESKTOP": peer_keys}}, {}))
        client.rooms.update(scope_client.rooms)
        monkeypatch.setattr(client, "joined_members", scope_client.joined_members)
        monkeypatch.setattr(client, "room_get_event", scope_client.room_get_event)
        registered = MagicMock(wraps=client.add_to_device_callback)
        monkeypatch.setattr(client, "add_to_device_callback", registered)
        register_model_catalog_receiver(
            client=client,
            runtime_paths=paths,
            config_getter=lambda: config,
            membership_index=index,
            answers_in_room=lambda _room_id: True,
            callback_wrapper=lambda callback: callback,
        )
        event = request()
        event.authenticated_sender = nio.AuthenticatedDevice(
            USER,
            "DESKTOP",
            peer_keys["keys"]["curve25519:DESKTOP"],
            peer_keys["keys"]["ed25519:DESKTOP"],
        )
        await registered.call_args.args[0](event)
        scope_client.joined_members.assert_awaited_once_with(ROOM)
        scope_client.room_get_event.assert_awaited_once_with(ROOM, "$root")
        deliveries = [item for item in requests if "/sendToDevice/" in item["path"]]
        assert len(deliveries) == 1
        messages = deliveries[0]["body"]["messages"]
        assert set(messages) == {USER}
        assert set(messages[USER]) == {"DESKTOP"}
        assert agent not in str(messages)
        assert messages[USER]["DESKTOP"]["algorithm"] == "m.olm.v1.curve25519-aes-sha2"
