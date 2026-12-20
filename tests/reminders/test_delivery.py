"""Private Matrix delivery, exercised with nio against a controlled homeserver."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, Mock

import nio
import pytest
import pytest_asyncio
from aiohttp import web
from aiohttp.test_utils import TestServer

from mindroom.constants import EXACT_MENTIONS_KEY, ROUTER_AGENT_NAME, WAKE_MENTIONED_KEY
from mindroom.event_journal.models import EventClass, EventKind
from mindroom.matrix.client_session import MindRoomAsyncClient
from mindroom.matrix.journal_ingress import _event_class_for
from mindroom.matrix.rooms import leave_non_dm_rooms
from mindroom.matrix_content_keys import MEMBER_NOTIFICATION_CONTENT_KEY
from mindroom.orchestrator import _send_reminder_message
from mindroom.reminders.delivery import ReminderDelivery, _sender
from mindroom.reminders.models import DeliveryError
from mindroom.reminders.runtime import ReminderRuntimeService
from tests.reminders.conftest import ALICE, BOB, BOT, EVENT, LEASE_MS, ROOM, request_body

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    import aiohttp
    from nio.client.async_client import AsyncDataT

    from mindroom.reminders.models import ReminderRecord
    from mindroom.reminders.store import ReminderStore
    from tests.reminders.conftest import Clock

pytestmark = pytest.mark.asyncio
_ENCRYPTION = "m.megolm.v1.aes-sha2"
_RECIPIENT_DEVICE = "RECIPIENT"
_INVITED_DM = "!invited:localhost"
_UNREADABLE_DM = "!unreadable:localhost"


def _state(kind: str, content: dict[str, Any], state_key: str = "") -> dict[str, Any]:
    return {
        "type": kind,
        "state_key": state_key,
        "content": content,
        "sender": BOT,
        "event_id": "$state",
        "origin_server_ts": 1,
    }


def _private_dm_state(membership: str, *, history_visibility: str = "invited") -> list[dict[str, Any]]:
    return [
        _state("m.room.join_rules", {"join_rule": "invite"}),
        _state("m.room.encryption", {"algorithm": _ENCRYPTION}),
        _state("m.room.history_visibility", {"history_visibility": history_visibility}),
        _state("m.room.member", {"membership": "join"}, BOT),
        _state("m.room.member", {"membership": membership}, ALICE),
    ]


class _Homeserver:
    def __init__(self) -> None:
        self.app = web.Application()
        self.app.add_routes(
            [
                web.post("/_matrix/client/{version}/createRoom", self.create_room),
                web.get("/_matrix/client/{version}/rooms/{room}/state", self.read_state),
                web.get("/_matrix/client/{version}/user/{owner}/account_data/m.direct", self.read_direct),
                web.put("/_matrix/client/{version}/user/{owner}/account_data/m.direct", self.write_direct),
                web.post("/_matrix/client/{version}/keys/query", self.query_keys),
                web.post("/_matrix/client/{version}/keys/claim", self.claim_keys),
                web.put("/_matrix/client/{version}/sendToDevice/m.room.encrypted/{transaction}", self.share_keys),
                web.put("/_matrix/client/{version}/rooms/{room}/send/{wire_type}/{transaction}", self.send),
            ],
        )
        self.create_requests: list[dict[str, Any]] = []
        self.state: dict[str, list[dict[str, Any]]] = {}
        self.state_reads: list[str] = []
        self.direct = {BOB: ["!existing:localhost"]}
        self.direct_read_failed = False
        self.recipient_keys: dict[str, dict[str, dict[str, Any]]] = {}
        self.failing_key_servers: set[str] = set()
        self.failing_claim_servers: set[str] = set()
        self.key_queries: list[set[str]] = []
        self.key_shares: list[dict[str, Any]] = []
        self.puts: list[tuple[str, str, str, dict[str, Any]]] = []
        self.accepted: dict[tuple[str, str], str] = {}
        self.sync_created_rooms = True
        self.client: MindRoomAsyncClient
        self.bot: SimpleNamespace

    async def publish_recipient_keys(self, user: str, tmp_path: Path, device: str = _RECIPIENT_DEVICE) -> None:
        peer = nio.AsyncClient(self.client.homeserver, user, store_path=str(tmp_path))
        try:
            peer.restore_login(user, device, "test-login")
            assert peer.olm is not None
            self.recipient_keys.setdefault(user, {})[device] = peer.olm.share_keys()
        finally:
            await peer.close()

    async def create_room(self, request: web.Request) -> web.Response:
        body = await request.json()
        self.create_requests.append(body)
        room_id = f"!dm{len(self.create_requests)}:localhost"
        [invited] = body["invite"]
        self.state[room_id] = [
            _state("m.room.join_rules", {"join_rule": "invite"}),
            _state("m.room.member", {"membership": "join"}, BOT),
            _state("m.room.member", {"membership": "invite", "is_direct": body["is_direct"]}, invited),
            *[_state(event["type"], event["content"]) for event in body["initial_state"]],
        ]
        if self.sync_created_rooms:
            self.sync_dm(room_id, invited)
        return web.json_response({"room_id": room_id})

    def sync_dm(self, room_id: str, invited: str) -> None:
        """Model the bot's sync of the newly created room and its pending invite."""
        room = self.client.rooms[room_id] = nio.MatrixRoom(room_id, BOT, encrypted=True)
        room.add_member(BOT, None, None)
        room.add_member(invited, None, None, invited=True)

    async def read_state(self, request: web.Request) -> web.Response:
        room = request.match_info["room"]
        self.state_reads.append(room)
        if room not in self.state:
            return web.json_response({"errcode": "M_UNKNOWN", "error": "State unavailable"}, status=503)
        return web.json_response(self.state[room])

    async def read_direct(self, _request: web.Request) -> web.Response:
        if self.direct_read_failed:
            return web.Response(status=503)
        if not self.direct:
            return web.json_response({"errcode": "M_NOT_FOUND", "error": "No direct rooms"}, status=404)
        return web.json_response(self.direct)

    async def write_direct(self, request: web.Request) -> web.Response:
        self.direct = await request.json()
        return web.json_response({})

    async def query_keys(self, request: web.Request) -> web.Response:
        users = (await request.json())["device_keys"]
        self.key_queries.append(set(users))
        keys, failures = {}, {}
        for user in users:
            server = user.partition(":")[2]
            if server in self.failing_key_servers:
                failures[server] = {"status": 503}
            else:
                keys[user] = {device: data["device_keys"] for device, data in self.recipient_keys.get(user, {}).items()}
        return web.json_response({"device_keys": keys, "failures": failures})

    async def claim_keys(self, request: web.Request) -> web.Response:
        claimed, failures = {}, {}
        for user, devices in (await request.json())["one_time_keys"].items():
            server = user.partition(":")[2]
            if server in self.failing_claim_servers:
                failures[server] = {"status": 503}
            else:
                for device in devices:
                    if (data := self.recipient_keys.get(user, {}).get(device)) is not None:
                        keys = data["one_time_keys"]
                        key = next(iter(keys))
                        claimed.setdefault(user, {})[device] = {key: keys.pop(key)}
        return web.json_response({"one_time_keys": claimed, "failures": failures})

    async def share_keys(self, request: web.Request) -> web.Response:
        self.key_shares.append((await request.json())["messages"])
        return web.json_response({})

    async def send(self, request: web.Request) -> web.Response:
        room, wire_type, txn = (request.match_info[key] for key in ("room", "wire_type", "transaction"))
        self.puts.append((room, wire_type, txn, await request.json()))
        event = self.accepted.setdefault((room, txn), f"$delivered{len(self.accepted) + 1}")
        return web.json_response({"event_id": event})


@pytest_asyncio.fixture
async def homeserver(tmp_path: Path) -> AsyncIterator[_Homeserver]:
    """Use a real nio crypto store and HTTP sender; only the homeserver is controlled."""
    hs = _Homeserver()
    async with TestServer(hs.app) as server:
        hs.client = MindRoomAsyncClient(str(server.make_url("")), BOT, store_path=str(tmp_path))
        hs.client.restore_login(BOT, "DEVICE", "test-login")
        hs.client.rooms[ROOM] = nio.MatrixRoom(ROOM, BOT)
        hs.bot = SimpleNamespace(client=hs.client, running=True)
        try:
            await hs.publish_recipient_keys(ALICE, tmp_path)
            yield hs
        finally:
            await hs.client.close()


def _delivery(store: ReminderStore) -> ReminderDelivery:
    return ReminderDelivery(store, _send_reminder_message)


async def _claim(store: ReminderStore, clock: Clock, **props: object) -> ReminderRecord:
    record = await store.create(ALICE, request_body(clock, **props))
    claimed = await store.claim_due(clock(), "worker")
    assert claimed is not None
    assert claimed.reminder_id == record.reminder_id
    return claimed


async def test_client_without_wire_send_scope_is_rejected_before_pinning(
    store: ReminderStore,
    clock: Clock,
    tmp_path: Path,
) -> None:
    """An encryption-capable nio client still needs a final wire-send guard."""
    client = nio.AsyncClient("http://localhost", BOT, store_path=str(tmp_path))
    try:
        client.restore_login(BOT, "DEVICE", "test-login")
        claim = await _claim(store, clock)
        bots = {ROUTER_AGENT_NAME: SimpleNamespace(client=client, running=True)}

        assert await _delivery(store).send(claim, bots) is DeliveryError.NO_SENDER
        assert (await store.get(ALICE, claim.reminder_id)).delivery_room_id is None
        assert await store.dm_room(BOT, ALICE) is None
    finally:
        await client.close()


@pytest.mark.parametrize("source", [ROOM, "!" + "a" * 43], ids=["legacy", "v12"])
async def test_send_replays_the_same_encrypted_transaction_after_crash(
    homeserver: _Homeserver,
    store: ReminderStore,
    clock: Clock,
    source: str,
) -> None:
    """A crash after acceptance never produces a second event, and reminder content cannot dispatch an agent."""
    note = "<b>My note & nothing from the source</b>"
    homeserver.client.rooms[source] = nio.MatrixRoom(source, BOT)
    first = await _claim(store, clock, room_id=source, note=note, event_id="$with/slash", thread_root_id=EVENT)
    bots = {"helper": homeserver.bot}
    assert await _delivery(store).send(first, bots) is None
    dm, wire_type, txn, ciphertext = homeserver.puts[0]
    assert dm != source
    assert wire_type == "m.room.encrypted"
    assert ciphertext["algorithm"] == _ENCRYPTION
    assert "body" not in ciphertext
    assert note not in str(ciphertext)
    event = nio.Event.parse_event(
        {
            "type": wire_type,
            "event_id": "$accepted",
            "sender": BOT,
            "origin_server_ts": 1,
            "room_id": dm,
            "content": ciphertext,
        },
    )
    assert isinstance(event, nio.MegolmEvent)
    decrypted = homeserver.client.decrypt_event(event)
    assert isinstance(decrypted, nio.RoomMessageText)
    content = decrypted.source["content"]
    assert content["msgtype"] == "m.text"
    permalink = f"https://matrix.to/#/{source}/$with%2Fslash?via=localhost"
    assert content["body"] == f"Reminder: {permalink}\n\n{note}"
    assert content["formatted_body"] == (
        f'<p>Reminder: <a href="{permalink}">Open message</a></p>'
        "<p>&lt;b&gt;My note &amp; nothing from the source&lt;/b&gt;</p>"
    )
    assert content["m.mentions"] == {"user_ids": [ALICE]}
    assert content[MEMBER_NOTIFICATION_CONTENT_KEY] is True
    assert content[EXACT_MENTIONS_KEY] is True
    assert content[WAKE_MENTIONED_KEY] is False
    assert content["io.mindroom.reminder"] == {
        "reminder_id": first.reminder_id,
        "room_id": source,
        "event_id": "$with/slash",
        "thread_root_id": EVENT,
        "due_at": first.public().model_dump(mode="json")["due_at"],
    }
    assert (
        _event_class_for(
            nio.TimelineEventProvenance.RECOVERED,
            decrypted,
            EventKind.MESSAGE,
            sender_is_managed=lambda _: True,
        )
        is EventClass.CONTEXT_ONLY
    )
    assert txn == f"mindroom-reminder-{first.reminder_id}-r{first.revision}"
    assert source not in homeserver.state_reads
    clock.now += LEASE_MS
    retry = await store.claim_due(clock(), "restarted")
    assert retry is not None
    assert retry.delivery_room_id == dm
    assert await _delivery(store).send(retry, bots) is None
    assert [put[:3] for put in homeserver.puts] == [(dm, wire_type, txn)] * 2
    assert len(homeserver.accepted) == 1


async def test_retry_reuses_dm_created_before_sync(homeserver: _Homeserver, store: ReminderStore, clock: Clock) -> None:
    """A successful createRoom is remembered, but delivery is unpinned until the DM reaches sync."""
    homeserver.sync_created_rooms = False
    homeserver.direct.clear()
    delivery = _delivery(store)
    bots = {"helper": homeserver.bot}
    claim = await _claim(store, clock)
    assert claim.lease_token is not None
    assert await delivery.send(claim, bots) is DeliveryError.DM_UNAVAILABLE
    dm = await store.dm_room(BOT, ALICE)
    assert dm is not None
    assert dm not in homeserver.client.rooms
    assert (await store.get(ALICE, claim.reminder_id)).delivery_room_id is None
    assert homeserver.puts == []

    assert await store.mark_retry(claim.reminder_id, claim.lease_token, DeliveryError.DM_UNAVAILABLE, 5_000)
    homeserver.sync_dm(dm, ALICE)
    clock.now += 5_000
    retry = await store.claim_due(clock(), "worker")
    assert retry is not None
    assert await delivery.send(retry, bots) is None
    assert len(homeserver.create_requests) == 1
    [put] = homeserver.puts
    assert put[:2] == (dm, "m.room.encrypted")


@pytest.mark.parametrize("cached", [False, True], ids=["absent", "awaiting-encryption-state"])
async def test_retry_subscribes_to_verified_joined_dm_before_sync(
    homeserver: _Homeserver,
    store: ReminderStore,
    clock: Clock,
    cached: bool,
) -> None:
    """A joined DM discovered outside Sliding Sync's list becomes sendable after subscription and sync."""
    dm = "!joined:localhost"
    homeserver.direct[ALICE] = [dm]
    homeserver.state[dm] = _private_dm_state("join", history_visibility="joined")
    room = nio.MatrixRoom(dm, BOT, encrypted=False)
    if cached:
        homeserver.client.rooms[dm] = room
    subscribe = AsyncMock()
    homeserver.bot.ensure_sliding_room_subscription = subscribe
    record = await store.create(ALICE, request_body(clock))
    service = ReminderRuntimeService(store, lambda: {"helper": homeserver.bot}, _send_reminder_message)

    assert await service._deliver_due(clock())
    retry = await store.get(ALICE, record.reminder_id)
    assert retry.last_error_code == DeliveryError.DM_UNAVAILABLE
    subscribe.assert_awaited_once_with(dm)
    assert homeserver.puts == []

    room.encrypted = True
    homeserver.client.rooms[dm] = room
    clock.now = retry.next_attempt_at_ms
    assert await service._deliver_due(clock())
    assert (await store.get(ALICE, record.reminder_id)).status == "delivered"
    assert homeserver.create_requests == []
    [put] = homeserver.puts
    assert put[:2] == (dm, "m.room.encrypted")


@pytest.mark.parametrize("joined", [True, False], ids=["prefer-joined", "use-invite"])
async def test_send_reuses_existing_direct_room(
    homeserver: _Homeserver,
    store: ReminderStore,
    clock: Clock,
    joined: bool,
) -> None:
    """Skip the source DM and prefer a verified join over an earlier verified invite."""
    accepted = "!joined:localhost"
    candidates = [(ROOM, "join"), (_INVITED_DM, "invite")]
    homeserver.direct[ALICE] = [ROOM, _INVITED_DM]
    if joined:
        candidates.append((accepted, "join"))
        homeserver.direct[ALICE].extend([_UNREADABLE_DM, accepted])
    for dm, membership in candidates:
        homeserver.state[dm] = _private_dm_state(membership)
        room = homeserver.client.rooms[dm] = nio.MatrixRoom(dm, BOT, encrypted=True)
        room.add_member(BOT, None, None)
        room.add_member(ALICE, None, None, invited=membership == "invite")

    assert await _delivery(store).send(await _claim(store, clock), {"helper": homeserver.bot}) is None
    expected = accepted if joined else _INVITED_DM
    assert await store.dm_room(BOT, ALICE) == expected
    assert homeserver.create_requests == []
    assert ROOM not in homeserver.state_reads
    [put] = homeserver.puts
    assert put[:2] == (expected, "m.room.encrypted")


async def test_skips_invited_dm_with_joined_history(
    homeserver: _Homeserver,
    store: ReminderStore,
    clock: Clock,
) -> None:
    """An invitee would not be able to read reminders sent with joined-only history."""
    homeserver.direct[ALICE] = [_INVITED_DM]
    homeserver.state[_INVITED_DM] = _private_dm_state("invite", history_visibility="joined")
    homeserver.sync_dm(_INVITED_DM, ALICE)

    assert await _delivery(store).send(await _claim(store, clock), {"helper": homeserver.bot}) is None
    assert len(homeserver.create_requests) == 1
    [put] = homeserver.puts
    assert put[0] != _INVITED_DM


async def test_send_prefers_joined_direct_room_over_stored_invite(
    homeserver: _Homeserver,
    store: ReminderStore,
    clock: Clock,
) -> None:
    """A project-room reminder prefers the owner's joined DM over a stored pending invite."""
    joined_dm = "!joined:localhost"
    homeserver.direct[ALICE] = [_INVITED_DM, joined_dm]
    homeserver.state[_INVITED_DM] = _private_dm_state("invite")
    homeserver.state[joined_dm] = _private_dm_state("join")
    homeserver.sync_dm(_INVITED_DM, ALICE)
    room = homeserver.client.rooms[joined_dm] = nio.MatrixRoom(joined_dm, BOT, encrypted=True)
    room.add_member(BOT, None, None)
    room.add_member(ALICE, None, None)
    await store.remember_dm(BOT, ALICE, _INVITED_DM)

    assert await _delivery(store).send(await _claim(store, clock), {"helper": homeserver.bot}) is None
    [put] = homeserver.puts
    assert put[:2] == (joined_dm, "m.room.encrypted")
    assert await store.dm_room(BOT, ALICE) == joined_dm
    assert homeserver.create_requests == []


async def test_send_to_stored_joined_dm_when_direct_account_data_is_unavailable(
    homeserver: _Homeserver,
    store: ReminderStore,
    clock: Clock,
) -> None:
    """Failure to repair m.direct does not block an independently verified joined DM."""
    dm = "!joined:localhost"
    homeserver.state[dm] = _private_dm_state("join")
    homeserver.client.rooms[dm] = nio.MatrixRoom(dm, BOT, encrypted=True)
    homeserver.direct_read_failed = True
    await store.remember_dm(BOT, ALICE, dm)

    assert await _delivery(store).send(await _claim(store, clock), {"helper": homeserver.bot}) is None
    [put] = homeserver.puts
    assert put[:2] == (dm, "m.room.encrypted")
    assert homeserver.create_requests == []


@pytest.mark.parametrize("account_data_failed", [True, False], ids=["account-data", "candidate-state"])
async def test_send_does_not_create_dm_when_discovery_is_unavailable(
    homeserver: _Homeserver,
    store: ReminderStore,
    clock: Clock,
    account_data_failed: bool,
) -> None:
    """Do not create another DM when either discovery read may be hiding a usable room."""
    homeserver.direct_read_failed = account_data_failed
    homeserver.direct[ALICE] = [_INVITED_DM, _UNREADABLE_DM]
    homeserver.state[_INVITED_DM] = _private_dm_state("invite")
    homeserver.sync_dm(_INVITED_DM, ALICE)

    result = await _delivery(store).send(await _claim(store, clock), {"helper": homeserver.bot})
    assert result is DeliveryError.DM_UNAVAILABLE
    assert homeserver.create_requests == homeserver.puts == []
    assert await store.dm_room(BOT, ALICE) is None


@pytest.mark.parametrize("membership", ["join", "invite"])
async def test_send_hydrates_recipient_missing_from_lazy_sync(
    homeserver: _Homeserver,
    store: ReminderStore,
    clock: Clock,
    membership: str,
) -> None:
    """Both joined and invited owners can be missing from the cache but belong in the encrypted roster."""
    dm = "!lazy:localhost"
    homeserver.state[dm] = _private_dm_state(membership)
    room = homeserver.client.rooms[dm] = nio.MatrixRoom(dm, BOT, encrypted=True)
    room.add_member(BOT, None, None)
    await store.remember_dm(BOT, ALICE, dm)

    assert await _delivery(store).send(await _claim(store, clock), {"helper": homeserver.bot}) is None
    assert homeserver.create_requests == []
    assert homeserver.key_queries == [{BOT, ALICE}]
    assert room.users.keys() == {BOT, ALICE}
    assert (ALICE in room.invited_users) == (membership == "invite")
    [put] = homeserver.puts
    assert put[:2] == (dm, "m.room.encrypted")


@pytest.mark.parametrize("federation_failed", [True, False], ids=["federation-failure", "no-devices"])
async def test_key_query_without_recipient_keys_retries_before_sending_or_pinning(
    homeserver: _Homeserver,
    store: ReminderStore,
    clock: Clock,
    tmp_path: Path,
    federation_failed: bool,
) -> None:
    """An HTTP 200 without usable recipient keys must not result in an undecryptable event."""
    domain = "remote.example"
    owner = f"@alice:{domain}"
    if federation_failed:
        homeserver.failing_key_servers.add(domain)
    assert homeserver.client.olm is not None
    homeserver.client.olm.add_changed_users({BOT, owner})  # Model sync discovering the DM roster.
    record = await store.create(owner, request_body(clock))
    service = ReminderRuntimeService(store, lambda: {"helper": homeserver.bot}, _send_reminder_message)

    assert await service._deliver_due(clock())
    retry = await store.get(owner, record.reminder_id)
    assert retry.status == "pending"
    assert retry.last_error_code == DeliveryError.DM_UNAVAILABLE
    assert retry.delivery_room_id is None
    assert homeserver.puts == homeserver.key_shares == []
    assert (owner in homeserver.client.users_for_key_query) == federation_failed

    homeserver.failing_key_servers.clear()
    await homeserver.publish_recipient_keys(owner, tmp_path)
    clock.now = retry.next_attempt_at_ms
    assert await service._deliver_due(clock())
    assert (await store.get(owner, record.reminder_id)).status == "delivered"
    [share] = homeserver.key_shares
    assert _RECIPIENT_DEVICE in share[owner]
    [put] = homeserver.puts
    assert put[1] == "m.room.encrypted"


async def test_failed_one_time_key_claim_retries_before_sending_or_pinning(
    homeserver: _Homeserver,
    store: ReminderStore,
    clock: Clock,
    tmp_path: Path,
) -> None:
    """Device identity discovery isn't enough; the event's Megolm key must reach the recipient."""
    domain = "remote.example"
    owner = f"@alice:{domain}"
    await homeserver.publish_recipient_keys(owner, tmp_path)
    homeserver.failing_claim_servers.add(domain)
    record = await store.create(owner, request_body(clock))
    service = ReminderRuntimeService(store, lambda: {"helper": homeserver.bot}, _send_reminder_message)

    assert await service._deliver_due(clock())
    retry = await store.get(owner, record.reminder_id)
    assert retry.status == "pending"
    assert retry.last_error_code == DeliveryError.DM_UNAVAILABLE
    assert retry.delivery_room_id is None
    assert homeserver.puts == homeserver.key_shares == []
    assert homeserver.client.olm is not None
    olm = homeserver.client.olm
    assert _RECIPIENT_DEVICE in olm.device_store[owner]
    assert not olm.outbound_group_sessions

    homeserver.failing_claim_servers.clear()
    clock.now = retry.next_attempt_at_ms
    assert await service._deliver_due(clock())
    assert (await store.get(owner, record.reminder_id)).status == "delivered"
    [share] = homeserver.key_shares
    assert _RECIPIENT_DEVICE in share[owner]
    [(dm, wire_type, _, content)] = homeserver.puts
    assert wire_type == "m.room.encrypted"
    session = olm.outbound_group_sessions[dm]
    assert content["session_id"] == session.id
    assert (owner, _RECIPIENT_DEVICE) in session.users_shared_with


async def test_send_rotates_session_previously_shared_with_third_party(
    homeserver: _Homeserver,
    store: ReminderStore,
    clock: Clock,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A live two-party DM is not enough if the cached session was shared more widely."""
    dm = _INVITED_DM
    homeserver.state[dm] = _private_dm_state("invite")
    homeserver.sync_dm(dm, ALICE)
    await store.remember_dm(BOT, ALICE, dm)
    await homeserver.publish_recipient_keys(BOT, tmp_path)
    client = homeserver.client
    assert client.olm is not None
    await client.keys_query(user_set={BOT, ALICE})
    await client.share_group_session(dm, ignore_unverified_devices=True)
    old = client.olm.outbound_group_sessions[dm]
    old.users_shared_with.add(("@eve:localhost", "OLD_DEVICE"))
    homeserver.key_shares.clear()
    invalidate = Mock(wraps=client.invalidate_outbound_session)
    monkeypatch.setattr(client, "invalidate_outbound_session", invalidate)

    assert await _delivery(store).send(await _claim(store, clock), {"helper": homeserver.bot}) is None
    [(room, wire_type, _, content)] = homeserver.puts
    assert (room, wire_type) == (dm, "m.room.encrypted")
    session = client.olm.outbound_group_sessions[dm]
    assert content["session_id"] == session.id != old.id
    assert session.users_shared_with == {(BOT, _RECIPIENT_DEVICE), (ALICE, _RECIPIENT_DEVICE)}
    [share] = homeserver.key_shares
    assert set(share) == {BOT, ALICE}
    invalidate.assert_called_once_with(dm)


@pytest.mark.parametrize("device_change", ["blacklisted", "deleted"])
async def test_send_rotates_session_when_an_owner_device_loses_access(
    homeserver: _Homeserver,
    store: ReminderStore,
    clock: Clock,
    tmp_path: Path,
    device_change: str,
) -> None:
    """A surviving owner device does not make a previously shared session safe to reuse."""
    revoked_device = "REVOKED"
    await homeserver.publish_recipient_keys(ALICE, tmp_path, revoked_device)
    dm = _INVITED_DM
    homeserver.state[dm] = _private_dm_state("invite")
    homeserver.sync_dm(dm, ALICE)
    await store.remember_dm(BOT, ALICE, dm)
    client = homeserver.client
    assert client.olm is not None
    olm = client.olm
    await client.keys_query(user_set={ALICE})
    await client.share_group_session(dm, ignore_unverified_devices=True)
    old = olm.outbound_group_sessions[dm]
    assert old.users_shared_with == {(ALICE, _RECIPIENT_DEVICE), (ALICE, revoked_device)}

    revoked = olm.device_store[ALICE][revoked_device]
    # Exercise a device update that hasn't yet rotated the cached session.
    if device_change == "blacklisted":
        assert olm.blacklist_device(revoked)
    else:
        revoked.deleted = True
    homeserver.key_shares.clear()

    assert await _delivery(store).send(await _claim(store, clock), {"helper": homeserver.bot}) is None
    [(room, wire_type, _, content)] = homeserver.puts
    assert (room, wire_type) == (dm, "m.room.encrypted")
    session = olm.outbound_group_sessions[dm]
    assert content["session_id"] == session.id != old.id
    assert session.users_shared_with == {(ALICE, _RECIPIENT_DEVICE)}
    [share] = homeserver.key_shares
    assert set(share[ALICE]) == {_RECIPIENT_DEVICE}


async def test_replay_keeps_pinned_fallback_when_router_starts(
    homeserver: _Homeserver,
    store: ReminderStore,
    clock: Clock,
    tmp_path: Path,
) -> None:
    """A new election winner cannot take over a pinned send, even while the original bot is offline."""
    claim = await _claim(store, clock)
    delivery = _delivery(store)
    bots = {"helper": homeserver.bot}
    assert await delivery.send(claim, bots) is None
    clock.now += LEASE_MS
    retry = await store.claim_due(clock(), "restarted")
    assert retry is not None
    router = MindRoomAsyncClient(homeserver.client.homeserver, store_path=str(tmp_path))
    router.restore_login("@mindroom_router:localhost", "ROUTER", "test-login")
    try:
        bots[ROUTER_AGENT_NAME] = SimpleNamespace(client=router, running=True)
        homeserver.bot.running = False
        assert await delivery.send(retry, bots) is DeliveryError.NO_SENDER
        assert len(homeserver.puts) == 1
        homeserver.bot.running = True
        assert await delivery.send(retry, bots) is None
        assert homeserver.puts[0][:3] == homeserver.puts[1][:3]
        assert len(homeserver.accepted) == 1
    finally:
        await router.close()


async def test_parallel_private_dms_are_rechecked_and_pending_invites_survive_reconciliation(
    homeserver: _Homeserver,
    store: ReminderStore,
    clock: Clock,
) -> None:
    """Create at most one DM per concurrent pair and replace it if an invite is withdrawn or the room opens."""

    async def send_new() -> None:
        claim = await _claim(store, clock)
        assert claim.lease_token is not None
        assert await delivery.send(claim, bots) is None
        assert await store.mark_delivered(claim.reminder_id, claim.lease_token)

    delivery = _delivery(store)
    bots = {"helper": homeserver.bot}
    # Take both claims before running the delivery tasks; both see the same pending invite.
    first, second = await _claim(store, clock), await _claim(store, clock)
    assert await asyncio.gather(delivery.send(first, bots), delivery.send(second, bots)) == [None, None]
    [creation] = homeserver.create_requests
    assert creation["preset"] == "private_chat"
    assert creation["is_direct"] is True
    assert creation["invite"] == [ALICE]
    assert {event["type"]: event["content"] for event in creation["initial_state"]} == {
        "m.room.history_visibility": {"history_visibility": "invited"},
        "m.room.encryption": {"algorithm": _ENCRYPTION},
    }
    dm = homeserver.puts[0][0]
    leave = AsyncMock(return_value=True)
    await leave_non_dm_rooms(homeserver.client, [dm], leave_room_action=leave)
    leave.assert_not_awaited()
    assert homeserver.direct == {BOB: ["!existing:localhost"], ALICE: [dm]}
    for unsafe in (
        _state("m.room.member", {"membership": "invite"}, BOB),
        _state("m.room.member", {"membership": "leave"}, ALICE),
        _state("m.room.join_rules", {"join_rule": "public"}),
        _state("m.room.encryption", {}),
    ):
        homeserver.state[dm].append(unsafe)
        await send_new()
        new = homeserver.puts[-1][0]
        assert new != dm
        assert new != ROOM
        dm = new
    assert len(homeserver.create_requests) == 5


async def test_ambiguous_replay_refuses_device_changes_or_unsafe_pinned_rooms(
    homeserver: _Homeserver,
    store: ReminderStore,
    clock: Clock,
) -> None:
    """Neither a replacement device nor a different DM can replay an accepted transaction safely."""
    bots = {"helper": homeserver.bot}
    delivery = _delivery(store)
    assert await delivery.send(await _claim(store, clock), bots) is None
    clock.now += LEASE_MS
    retry = await store.claim_due(clock(), "restarted")
    assert retry is not None
    homeserver.client.device_id = "REPLACEMENT"
    assert await delivery.send(retry, bots) is DeliveryError.REPLAY_UNSAFE
    homeserver.client.device_id = "DEVICE"
    dm = homeserver.puts[0][0]
    homeserver.state[dm].append(_state("m.room.member", {"membership": "join"}, BOB))
    assert await delivery.send(retry, bots) is DeliveryError.REPLAY_UNSAFE
    assert len(homeserver.puts) == 1
    assert len(homeserver.create_requests) == 1


async def test_expired_lease_at_encrypted_put_never_sends(
    homeserver: _Homeserver,
    store: ReminderStore,
    clock: Clock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Expire the lease after nio encrypted the reminder, before the HTTP transport can write it."""
    claim = await _claim(store, clock)
    expires = claim.lease_expires_at_ms
    assert expires is not None
    original = homeserver.client.send
    attempted = False

    async def expire_lease(
        method: str,
        path: str,
        data: str | AsyncDataT | None = None,
        headers: dict[str, str] | None = None,
        trace_context: object = None,
        timeout: float | None = None,  # noqa: ASYNC109 - forward nio's HTTP timeout
    ) -> aiohttp.ClientResponse:
        nonlocal attempted
        if method == "PUT" and "/send/m.room.encrypted/" in path:
            attempted = True
            clock.now = expires
        return await original(method, path, data, headers, trace_context, timeout)

    monkeypatch.setattr(homeserver.client, "send", expire_lease)
    assert await _delivery(store).send(claim, {"helper": homeserver.bot}) is DeliveryError.SEND_FAILED
    assert attempted
    assert homeserver.puts == []


async def test_actual_wire_send_cannot_fall_back_to_plaintext(
    homeserver: _Homeserver,
    store: ReminderStore,
    clock: Clock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stale cache at nio's final send must not turn a verified encrypted DM into plaintext delivery."""
    client = homeserver.client
    original = client.room_send

    async def lose_encryption(room_id: str, **kwargs: object) -> object:
        client.rooms[room_id].encrypted = False
        return await original(room_id=room_id, **kwargs)

    monkeypatch.setattr(client, "room_send", lose_encryption)
    result = await _delivery(store).send(await _claim(store, clock), {"helper": homeserver.bot})
    assert result is DeliveryError.SEND_FAILED
    assert homeserver.puts == []
    assert len(homeserver.state_reads) == 1


async def test_sender_election_prefers_running_router_then_room_poster() -> None:
    """The router need not belong to the source room, and fallback chooses deterministically."""

    def bot(user: str, *, joined: bool, running: bool = True) -> SimpleNamespace:
        rooms = {ROOM: nio.MatrixRoom(ROOM, user)} if joined else {}
        return SimpleNamespace(running=running, client=SimpleNamespace(user_id=user, rooms=rooms))

    router = bot("@mindroom_router:localhost", joined=False)
    alpha = bot("@mindroom_a:localhost", joined=True)
    beta = bot("@mindroom_b:localhost", joined=True)
    bots = {"beta": beta, "alpha": alpha, ROUTER_AGENT_NAME: router}
    assert _sender(bots, ROOM) is router
    router.running = False
    assert _sender(bots, ROOM) is alpha
    alpha.running = False
    assert _sender(bots, ROOM) is beta
    assert _sender(bots, "!different:localhost") is None
