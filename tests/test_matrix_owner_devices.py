"""Owner-device lifecycle against a fake Matrix HTTP server and a real nio crypto store."""

from __future__ import annotations

import asyncio
import base64
import json
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import httpx
import jwt
import nio
import pytest
import pytest_asyncio
from aiohttp import web
from nio.crypto.key_export import FOOTER, HEADER, encrypt, encrypt_and_save
from nio.crypto.sessions import InboundGroupSession, OutboundGroupSession
from nio.event_builders import ToDeviceMessage
from nio.store import SqliteMemoryStore, SqliteStore
from structlog.testing import capture_logs

from mindroom.api import main
from mindroom.api.client_api import create_client_api_app
from mindroom.constants import AGENT_AUTHORED_KEY
from mindroom.event_journal.models import EventClass
from mindroom.matrix import owner_devices as owner_devices_module
from mindroom.matrix.client_delivery import DeliveredMatrixEvent, send_file_message_outcome, send_message_outcome
from mindroom.matrix.client_session import matrix_client_config, single_attempt_transport
from mindroom.matrix.http_protocol import MAX_MXC_BODY_BYTES
from mindroom.matrix.journal_ingress import ingestion_timeline_views
from mindroom.matrix.owner_device_client import OwnerDeviceClient
from mindroom.matrix.owner_device_keys import read_megolm_export
from mindroom.matrix.owner_devices import OwnerDeviceError, OwnerDevices, get_owner_devices
from mindroom.matrix.provenance import UNRESTRICTED_OUTPUT
from tests.api.conftest import (
    publish_api_payload,
    trusted_upstream_env,
    trusted_upstream_jwks,
    trusted_upstream_jwt,
    trusted_upstream_jwt_key,
)
from tests.matrix_user_helpers import (
    AGENT,
    OWNER,
    ROOM,
    TOKEN,
    owner_config,
    owner_runtime_paths,
    owner_toolkit,
    owner_turn,
    reaction,
    room_event,
    text_message,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path
    from typing import Any

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths

_ACCESS = "test-owner-device-access"
_PEER = "@bob:example.com"


@dataclass
class _Server:
    url: str = ""
    ids: list[str] = field(default_factory=list)
    sync_queries: list[dict[str, str]] = field(default_factory=list)
    sync_state_returned: asyncio.Event = field(default_factory=asyncio.Event)
    include_room_state: bool = False
    fingerprints: dict[str, str] = field(default_factory=dict)
    events: dict[str, dict[str, Any]] = field(default_factory=dict)
    uploads: dict[str, bytes] = field(default_factory=dict)
    encryption: int = 200
    fail_login_after_creating: bool = False
    logout_offline: bool = False
    removed: bool = False
    soft_logout: bool = False
    refuse_read: bool = False
    refuse_send: bool = False
    peer_keys: dict[tuple[str, str], dict[str, Any]] = field(default_factory=dict)
    joined: list[str] = field(default_factory=lambda: [OWNER, _PEER])
    federation_failures: dict[str, object] = field(default_factory=dict)
    key_messages: list[tuple[str, str, dict[str, Any]]] = field(default_factory=list)
    key_cursors: dict[tuple[str, str], int] = field(default_factory=dict)
    queries: list[set[str]] = field(default_factory=list)
    invitee: str | None = None
    history_visibility: str = "joined"
    e2ee_failure: tuple[str, int | str] | None = None
    dropped_shares: int = 0
    shared_keys: int = 0
    send_entered: asyncio.Event = field(default_factory=asyncio.Event)
    send_resume: asyncio.Event | None = None
    first_poll: asyncio.Event = field(default_factory=asyncio.Event)
    long_poll_entered: asyncio.Event = field(default_factory=asyncio.Event)
    wake_sync: asyncio.Event = field(default_factory=asyncio.Event)
    read_entered: asyncio.Event = field(default_factory=asyncio.Event)
    read_resume: asyncio.Event | None = None
    logged_out: asyncio.Event = field(default_factory=asyncio.Event)

    async def answer(self, request: web.Request) -> web.Response:  # noqa: C901, PLR0911, PLR0912, PLR0915 - fake endpoint dispatch
        action = request.path.rsplit("/", 1)[-1]
        if action == "login":
            body = await request.json()
            assert request.headers["Authorization"] == f"Bearer {TOKEN}"
            assert body["identifier"]["user"] == OWNER
            assert body["initial_device_display_name"].endswith(" (acts as you)")
            device_id = body["device_id"]
            self.ids.append(device_id)
            if self.fail_login_after_creating:
                return web.json_response({}, status=503)
            return web.json_response({"user_id": OWNER, "device_id": device_id, "access_token": _ACCESS})
        assert request.headers["Authorization"] == f"Bearer {_ACCESS}"
        if self.peer_keys and (action in {"joined_members", "query", "claim"} or "/sendToDevice/" in request.path):
            return await self.peer_answer(request, action)
        if action == "upload" and "/media/" in request.path:
            name = f"file-{len(self.uploads)}"
            self.uploads[name] = await request.read()
            return web.json_response({"content_uri": f"mxc://example.com/{name}"})
        if "/download/" in request.path:
            return web.Response(body=self.uploads[action], content_type="application/octet-stream")
        if action == "upload":
            body = await request.json()
            device = body.get("device_keys")
            if device:
                device_id = device["device_id"]
                self.fingerprints[device_id] = device["keys"][f"ed25519:{device_id}"]
            return web.json_response({"one_time_key_counts": {"signed_curve25519": 50}})
        if action == "sync":
            self.sync_queries.append(dict(request.query))
            self.first_poll.set()
            assert request.query["set_presence"] == "offline"
            if request.query.get("timeout"):
                self.long_poll_entered.set()
                await self.wake_sync.wait()
                self.wake_sync.clear()
            if self.removed or self.soft_logout:
                return web.json_response(
                    {"errcode": "M_UNKNOWN_TOKEN", "error": "Removed", "soft_logout": self.soft_logout},
                    status=401,
                )
            batch: dict[str, object] = {
                "next_batch": f"s{len(self.sync_queries)}",
                "device_one_time_keys_count": {"signed_curve25519": 50},
            }
            if self.invitee is not None and not request.query.get("timeout"):
                batch["rooms"] = {
                    "join": {
                        ROOM: {
                            "state": {
                                "events": [
                                    room_event(
                                        "$e",
                                        "m.room.encryption",
                                        {"algorithm": "m.megolm.v1.aes-sha2"},
                                        state_key="",
                                    ),
                                    room_event(
                                        "$h",
                                        "m.room.history_visibility",
                                        {"history_visibility": self.history_visibility},
                                        state_key="",
                                    ),
                                    room_event(
                                        "$invite",
                                        "m.room.member",
                                        {"membership": "invite"},
                                        state_key=self.invitee,
                                    ),
                                ],
                            },
                            "timeline": {"events": [], "limited": False, "prev_batch": "t1"},
                        },
                    },
                }
            if self.include_room_state:
                batch["rooms"] = {
                    "join": {
                        ROOM: {
                            "timeline": {"events": [], "limited": False, "prev_batch": "t1"},
                            "state": {
                                "events": [
                                    room_event(
                                        "$encryption",
                                        "m.room.encryption",
                                        {"algorithm": "m.megolm.v1.aes-sha2"},
                                        state_key="",
                                    ),
                                ],
                            },
                        },
                    },
                }
                self.sync_state_returned.set()
            return web.json_response(batch)
        if action == "logout":
            if self.logout_offline:
                return web.json_response({}, status=503)
            self.logged_out.set()
            return web.json_response({})
        if action == "m.room.encryption":
            if self.encryption == 200:
                return web.json_response({"algorithm": "m.megolm.v1.aes-sha2"})
            code = "M_NOT_FOUND" if self.encryption == 404 else "M_FORBIDDEN"
            return web.json_response({"errcode": code, "error": "Unavailable"}, status=self.encryption)
        if action == "config" and "/media/" in request.path:
            return web.json_response({"m.upload.size": 5_000_000})
        if action == "joined_members":
            return web.json_response({"joined": {OWNER: {"display_name": "Alice", "avatar_url": None}}})
        if action == "query":
            return web.json_response({"device_keys": {OWNER: {}}})
        if "/send/" in request.path:
            if self.refuse_send:
                return self.permission_error()
            event_id = f"$out-{len(self.events)}"
            self.events[event_id] = room_event(
                event_id,
                request.path.split("/")[-2],
                await request.json(),
                sender=OWNER,
                room_id=ROOM,
            )
            self.send_entered.set()
            if self.send_resume is not None:
                await self.send_resume.wait()
            return web.json_response({"event_id": event_id})
        if "/event/" in request.path:
            return web.json_response(self.events[action])
        if action == "messages":
            if self.refuse_read:
                return self.permission_error()
            self.read_entered.set()
            if self.read_resume is not None:
                await self.read_resume.wait()
            return web.json_response({"chunk": list(reversed(self.events.values()))})
        raise AssertionError(request.path)

    async def peer_answer(self, request: web.Request, action: str) -> web.Response:  # noqa: C901, PLR0911, PLR0912 - fake endpoint dispatch
        if "/sendToDevice/" in request.path:
            action = "sendToDevice"
        if self.e2ee_failure and self.e2ee_failure[0] == action:
            _, status = self.e2ee_failure
            if status != "drop" or action not in {"sendToDevice", "joined_members"} or self.dropped_shares:
                self.e2ee_failure = None
            if status == "drop":
                self.dropped_shares += 1
                assert request.transport is not None
                request.transport.close()
                return web.Response()
            if status == "html":
                return web.Response(status=502, text="<html>Bad Gateway</html>", content_type="text/html")
            assert isinstance(status, int)
            code = "M_LIMIT_EXCEEDED" if status == 429 else "M_UNKNOWN"
            return web.json_response({"errcode": code, "error": "Unavailable", "retry_after_ms": 1}, status=status)
        if action == "joined_members":
            return web.json_response(
                {"joined": {user: {"display_name": user, "avatar_url": None} for user in self.joined}},
            )
        body = await request.json()
        if action == "query":
            users = set(body["device_keys"])
            self.queries.append(users)
            keys = {user: {} for user in users}
            for (user, device), peer in self.peer_keys.items():
                if user in users:
                    keys[user][device] = peer["device_keys"]
            return web.json_response({"device_keys": keys, "failures": self.federation_failures})
        if action == "claim":
            found = {}
            for user, devices in body["one_time_keys"].items():
                for device in devices:
                    peer = self.peer_keys.get((user, device))
                    if peer and peer["one_time_keys"]:
                        key, value = next(iter(peer["one_time_keys"].items()))
                        found.setdefault(user, {})[device] = {key: value}
            return web.json_response({"one_time_keys": found})
        self.key_messages.extend(
            (user, device, content) for user, devices in body["messages"].items() for device, content in devices.items()
        )
        self.shared_keys += 1
        return web.json_response({})

    def permission_error(self) -> web.Response:
        return web.json_response(
            {
                "errcode": "M_FORBIDDEN",
                "error": "You don't have permission to post. See https://example.com/matrix-help.",
            },
            status=403,
        )


@pytest_asyncio.fixture
async def server() -> AsyncIterator[_Server]:
    """Start a local fake homeserver and close it even after a failed assertion."""
    state = _Server()
    app = web.Application()
    app.router.add_route("*", "/{path:.*}", state.answer)
    runner = web.AppRunner(app, shutdown_timeout=0.1)
    await runner.setup()
    try:
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        host, port = runner.addresses[0]
        state.url = f"http://{host}:{port}"
        yield state
    finally:
        await runner.cleanup()


def _setup(tmp_path: Path, server: _Server) -> tuple[Config, RuntimePaths]:
    paths = owner_runtime_paths(
        tmp_path,
        MATRIX_HOMESERVER=server.url,
        MATRIX_USER_APPSERVICE_TOKEN=TOKEN,
        MINDROOM_CREDENTIALS_ENCRYPTION_KEY=base64.urlsafe_b64encode(b"test-key" * 4).decode(),
    )
    config = owner_config(paths)
    config.matrix_user.encrypted_rooms = True
    return config, paths


@pytest.mark.asyncio
async def test_upload_restart_lock_and_owner_removal(tmp_path: Path, server: _Server) -> None:
    """Status exposes only public device data; a competing service cannot open the store."""
    config, paths = _setup(tmp_path, server)
    first, second = OwnerDevices(paths), OwnerDevices(paths)
    try:
        await first.sync(config)
        on = await first.turn_on(AGENT, OWNER)
        assert on.state == "on"
        assert on.device_id is not None
        assert on.fingerprint == server.fingerprints[on.device_id]
        assert await first.turn_on(AGENT, OWNER) == on
        assert server.ids == [on.device_id]
        (record,) = list((paths.storage_root / "matrix_owner_devices").rglob("device.json"))
        assert record.parent.stat().st_mode & 0o777 == 0o700
        assert record.stat().st_mode & 0o777 == 0o600
        assert (record.parent / "crypto" / "olm.db").stat().st_mode & 0o777 == 0o600
        assert _ACCESS not in record.read_text()
        async with asyncio.timeout(3):
            await server.first_poll.wait()
        assert "full_state" not in server.sync_queries[0]
        assert json.loads(server.sync_queries[0]["filter"]) == {
            "room": {"rooms": []},
            "presence": {"types": []},
            "account_data": {"types": []},
        }
        async with first.client(AGENT, "@other:example.com") as client:
            assert client is None
        await second.sync(config)
        assert second.status(AGENT).state == "error"
        await first.close()
        await second.sync(config)
        assert await second.turn_on(AGENT, OWNER) == on
        assert server.ids == [on.device_id]
        server.removed = True
        server.wake_sync.set()
        async with asyncio.timeout(3):
            while second.status(AGENT).state != "off":  # noqa: ASYNC110 - poll public state
                await asyncio.sleep(0.01)
        assert not list(paths.storage_root.rglob("*.db"))
    finally:
        await first.close()
        await second.close()


@pytest.mark.asyncio
async def test_crash_intent_then_offline_disable(tmp_path: Path, server: _Server) -> None:
    """Recovery reuses a pending ID and an offline turn-off erases the store before retrying logout."""
    config, paths = _setup(tmp_path, server)
    first, second, third = (OwnerDevices(paths) for _ in range(3))
    try:
        server.fail_login_after_creating = True
        await first.sync(config)
        with pytest.raises(OwnerDeviceError):
            await first.turn_on(AGENT, OWNER)
        await first.close()
        server.fail_login_after_creating = False
        await second.sync(config)
        on = await second.turn_on(AGENT, OWNER)
        assert len(server.ids) >= 2
        assert set(server.ids) == {on.device_id}
        server.logout_offline = True
        assert (await second.turn_off(AGENT, OWNER)).state == "off"
        assert not list(paths.storage_root.rglob("*.db"))
        assert not server.logged_out.is_set()
        await second.close()
        server.logout_offline = False
        await third.sync(config)
        async with asyncio.timeout(3):
            await server.logged_out.wait()
        assert set(server.ids) == {on.device_id}
    finally:
        await first.close()
        await second.close()
        await third.close()


@pytest.mark.asyncio
async def test_import_counts_only_saved_keys_without_leaving_a_file(tmp_path: Path, server: _Server) -> None:
    """Import a real encrypted export, refuse the wrong passphrase, and count newly kept keys."""
    config, paths = _setup(tmp_path, server)
    source = nio.AsyncClient(server.url, OWNER, config=nio.AsyncClientConfig(store=SqliteMemoryStore))
    source.restore_login(OWNER, "source", _ACCESS)
    assert source.olm is not None
    source.olm.create_outbound_group_session(ROOM)
    export = tmp_path / "export"
    await source.export_keys(str(export), "test-passphrase", count=50)
    text = export.read_text()
    armor = "".join(text.splitlines()[1:-1])
    tampered = bytearray(base64.b64decode(armor + "=" * (-len(armor) % 4)))
    tampered[-1] ^= 1  # Change only the MAC; the original ciphertext still decrypts to valid JSON.
    bad_mac = f"{HEADER}\n{base64.b64encode(tampered).decode()}\n{FOOTER}"
    devices = OwnerDevices(paths)
    try:
        await devices.sync(config)
        await devices.turn_on(AGENT, OWNER)
        with pytest.raises(OwnerDeviceError, match="passphrase"):
            await devices.import_keys(AGENT, OWNER, text, "wrong-passphrase")
        with pytest.raises(OwnerDeviceError, match="passphrase"):
            await devices.import_keys(AGENT, OWNER, bad_mac, "test-passphrase")
        assert await devices.import_keys(AGENT, OWNER, text, "test-passphrase") == 1
        assert await devices.import_keys(AGENT, OWNER, text, "test-passphrase") == 0
        async with devices.client(AGENT, OWNER) as client:
            assert client is not None
            assert client.olm is not None
            (imported,) = client.olm.inbound_group_store
            (original,) = source.olm.inbound_group_store
            assert imported.export_session(0) == original.export_session(0)
        assert not list(paths.storage_root.rglob("*.keys"))
    finally:
        await source.close()
        await devices.close()


@pytest.mark.asyncio
async def test_tool_removal_ends_an_active_loan(tmp_path: Path, server: _Server) -> None:
    """A reload that removes matrix_user revokes a running call and erases its keys before returning."""
    config, paths = _setup(tmp_path, server)
    devices = OwnerDevices(paths)
    entered = asyncio.Event()

    async def borrow() -> None:
        async with devices.client(AGENT, OWNER) as client:
            assert client is not None
            entered.set()
            await asyncio.Future()

    try:
        await devices.sync(config)
        await devices.turn_on(AGENT, OWNER)
        async with asyncio.timeout(3):
            task = asyncio.create_task(borrow())
            await entered.wait()
            changed = config.model_copy(deep=True)
            changed.agents[AGENT].tools = []
            await devices.sync(changed)
            with pytest.raises(OwnerDeviceError, match="The Matrix device was turned off"):
                await task
        assert devices.status(AGENT).state == "off"
        assert not list(paths.storage_root.rglob("*.db"))
    finally:
        await devices.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("stale_cache", [False, True], ids=["unsynced", "stale-plaintext-cache"])
async def test_tool_reads_and_sends_through_its_own_encrypted_device(
    tmp_path: Path,
    server: _Server,
    *,
    stale_cache: bool,
) -> None:
    """Only the owner can read or send ciphertext; an unsynced room must not get a plaintext send."""
    config, paths = _setup(tmp_path, server)
    devices = OwnerDevices(paths)
    try:
        await devices.sync(config)
        await devices.turn_on(AGENT, OWNER)
        toolkit = owner_toolkit(config, paths)
        if stale_cache:
            async with devices.client(AGENT, OWNER) as device:
                assert device is not None
                server.encryption = 404
                assert not await device.confirm_room_encryption(ROOM)
                server.encryption = 200
        with owner_turn(config, paths, requester_id="@other:example.com"):
            denied = json.loads(await toolkit.matrix_user_read("messages", room_id=ROOM))
        assert "Only the agent's owner" in denied["message"]
        with owner_turn(config, paths):
            sent = json.loads(await toolkit.matrix_user_write("send", room_id=ROOM, message="private message"))
            assert sent["status"] == "ok", sent
            raw = server.events[sent["event_id"]]
            assert raw["type"] == "m.room.encrypted"
            assert AGENT_AUTHORED_KEY not in raw["content"]
            read = json.loads(await toolkit.matrix_user_read("messages", room_id=ROOM))
            assert "private message" in read["messages"][0]
            server.encryption = 403
            refused = json.loads(await toolkit.matrix_user_write("send", room_id=ROOM, message="never sent"))
            assert refused["status"] == "error"
            assert len(server.events) == 1
    finally:
        await devices.close()


@pytest.mark.asyncio
async def test_device_stamps_even_sends_without_a_marker(tmp_path: Path, server: _Server) -> None:
    """Ordinary delivery callers cannot forget the encrypted mark on text, edit, sidecar, or file sends."""
    config, paths = _setup(tmp_path, server)
    devices = OwnerDevices(paths)
    try:
        await devices.sync(config)
        await devices.turn_on(AGENT, OWNER)
        file = tmp_path / "note.txt"
        file.write_text("attachment secret")
        async with devices.client(AGENT, OWNER) as client:
            assert client is not None
            await client.confirm_room_encryption(ROOM)
            text, edit, sidecar = [
                await send_message_outcome(client, ROOM, content, provenance=UNRESTRICTED_OUTPUT, sidecar_required=True)
                for content in (
                    {"msgtype": "m.text", "body": "secret"},
                    {
                        "msgtype": "m.text",
                        "body": "* changed",
                        "m.new_content": {"msgtype": "m.text", "body": "changed"},
                        "m.relates_to": {"rel_type": "m.replace", "event_id": "$out-0"},
                    },
                    {"msgtype": "m.text", "body": "long secret " * 9000},
                )
            ]
            media = await send_file_message_outcome(client, ROOM, file, provenance=UNRESTRICTED_OUTPUT)
            for outcome in (text, edit, sidecar, media):
                assert isinstance(outcome, DeliveredMatrixEvent)
                raw = server.events[outcome.event_id]
                assert raw["type"] == "m.room.encrypted"
                assert AGENT_AUTHORED_KEY not in raw["content"]
                event = await client.room_get_event(ROOM, outcome.event_id)
                assert isinstance(event, nio.RoomGetEventResponse)
                clear = event.event
                assert clear.decrypted
                assert AGENT_AUTHORED_KEY in clear.source["content"]
                if outcome is edit:
                    assert AGENT_AUTHORED_KEY in clear.source["content"]["m.new_content"]
                views = ingestion_timeline_views(
                    room_id=ROOM,
                    source=clear.source,
                    provenance=nio.TimelineEventProvenance.LIVE,
                )
                assert views is not None
                assert views[0].event_class is EventClass.CONTEXT_ONLY
            assert len(server.uploads) == 2
            assert all(b"secret" not in body for body in server.uploads.values())
    finally:
        await devices.close()


def _wrapped_export_near_limit() -> str:
    # A real encrypted export with an empty session list padded by legal JSON whitespace.
    armor_chars = ((15 * 1024 * 1024 - 80) * 76 // 77) // 4 * 4
    payload_bytes = armor_chars * 3 // 4 - 69
    armor = encrypt(b"[]".ljust(payload_bytes), "test-passphrase", count=50)
    return "\n".join([HEADER, *(armor[i : i + 76] for i in range(0, len(armor), 76)), FOOTER]) + "\n"


@pytest.mark.asyncio
async def test_device_api_refuses_other_users_and_administrators(
    tmp_path: Path,
    server: _Server,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only the signed-in actual owner can manage its device or view its public status."""
    origin = "https://portal.example.com"
    admin = "@admin:example.com"
    key = trusted_upstream_jwt_key()
    monkeypatch.setattr(jwt.PyJWKClient, "fetch_data", lambda _client: trusted_upstream_jwks(key))
    paths = owner_runtime_paths(
        tmp_path,
        MATRIX_HOMESERVER=server.url,
        MATRIX_USER_APPSERVICE_TOKEN=TOKEN,
        MINDROOM_CREDENTIALS_ENCRYPTION_KEY=base64.urlsafe_b64encode(b"test-key" * 4).decode(),
        MINDROOM_PUBLIC_URL=origin,
        **trusted_upstream_env(),
    )
    config = owner_config(paths)
    config.matrix_user.encrypted_rooms = True
    config.administrators.append(admin)
    main.initialize_api_app(main.app, paths)
    publish_api_payload(
        main.app,
        {
            "matrix_user": {"encrypted_rooms": True},
            "personal_agents": config.model_dump()["personal_agents"],
            "administrators": [admin],
            "models": {"default": {"provider": "openai", "id": "m"}},
        },
    )
    devices = OwnerDevices(paths)
    route = f"/api/connections/agents/{AGENT}/matrix-device"

    def headers(matrix_id: str, request_origin: str = origin) -> dict[str, str]:
        username = matrix_id.split(":", maxsplit=1)[0][1:]
        return {
            "X-Trusted-Jwt": trusted_upstream_jwt(
                key,
                user_id=username,
                email=f"{username}@example.com",
                matrix_user_id=matrix_id,
            ),
            "Origin": request_origin,
        }

    try:
        await devices.sync(config)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url=origin) as client:
            assert (await client.get(route)).status_code in {401, 403}
            for other in (admin, "@other:example.com"):
                for verb, path in (("GET", route), ("POST", route), ("DELETE", route), ("POST", route + "/keys")):
                    denied = await client.request(
                        verb,
                        path,
                        headers=headers(other),
                        json={"key_file": "x", "passphrase": "y"},
                    )
                    assert denied.status_code == 403
            assert (await client.post(route, headers=headers(OWNER, "https://other.example.com"))).status_code == 403
            off = await client.get(route, headers=headers(OWNER))
            assert off.json() == {
                "allowed": True,
                "reason": None,
                "state": "off",
                "device_id": None,
                "fingerprint": None,
            }
            on = await client.post(route, headers=headers(OWNER))
            assert on.status_code == 200, on.text
            assert on.json()["fingerprint"] == server.fingerprints[on.json()["device_id"]]
            assert _ACCESS not in on.text
            malformed = await client.post(
                route + "/keys",
                headers=headers(OWNER),
                json={"key_file": {"bad": "do-not-echo"}},
            )
            assert "do-not-echo" not in malformed.text
            assert malformed.status_code == 422
            wrapped = await asyncio.to_thread(_wrapped_export_near_limit)
            assert 15 * 1024 * 1024 - 256 < len(wrapped) <= 15 * 1024 * 1024
            body = {"key_file": wrapped, "passphrase": "test-passphrase"}
            wire_bytes = len(json.dumps(body).encode())
            assert 15 * 1024 * 1024 < wire_bytes < 16 * 1024 * 1024
            admitted = await client.post(route + "/keys", headers=headers(OWNER), json=body)
            assert admitted.json() == {"imported": 0}
            body["key_file"] += "\n" * (15 * 1024 * 1024 + 1 - len(wrapped))
            assert (await client.post(route + "/keys", headers=headers(OWNER), json=body)).status_code == 422
            assert (await client.delete(route, headers=headers(OWNER))).json()["state"] == "off"
        assert MAX_MXC_BODY_BYTES == 8 * 1024 * 1024
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=create_client_api_app(main.app)),
            base_url=origin,
        ) as client:
            assert (await client.post(route + "/keys", json={"key_file": "x", "passphrase": "y"})).status_code == 404
    finally:
        await devices.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("missing", ["MATRIX_USER_APPSERVICE_TOKEN", "MINDROOM_CREDENTIALS_ENCRYPTION_KEY"])
async def test_missing_prerequisite_is_not_a_startup_failure(tmp_path: Path, server: _Server, missing: str) -> None:
    """An operator can enable the feature but owners cannot log in until both secrets are configured."""
    settings = {
        "MATRIX_HOMESERVER": server.url,
        "MATRIX_USER_APPSERVICE_TOKEN": TOKEN,
        "MINDROOM_CREDENTIALS_ENCRYPTION_KEY": base64.urlsafe_b64encode(b"test-key" * 4).decode(),
    }
    del settings[missing]
    paths = owner_runtime_paths(tmp_path, **settings)
    config = owner_config(paths)
    config.matrix_user.encrypted_rooms = True
    devices = OwnerDevices(paths)
    try:
        await devices.sync(config)
        status = devices.status(AGENT)
        assert status.state == "off"
        assert not status.allowed
        with pytest.raises(OwnerDeviceError, match=missing):
            await devices.turn_on(AGENT, OWNER)
        assert server.ids == []
    finally:
        await devices.close()


@pytest.mark.asyncio
async def test_soft_logout_preserves_keys(tmp_path: Path, server: _Server) -> None:
    """A soft logout is a failure, not confirmation that the owner's device was removed."""
    config, paths = _setup(tmp_path, server)
    devices = OwnerDevices(paths)
    try:
        await devices.sync(config)
        on = await devices.turn_on(AGENT, OWNER)
        server.soft_logout = True
        server.wake_sync.set()
        async with asyncio.timeout(3):
            while devices.status(AGENT).state != "error":  # noqa: ASYNC110 - poll public state
                await asyncio.sleep(0.01)
        assert list(paths.storage_root.rglob("*.db"))
        assert server.ids == [on.device_id]
    finally:
        await devices.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("secret", ["MATRIX_USER_APPSERVICE_TOKEN", "MINDROOM_CREDENTIALS_ENCRYPTION_KEY"])
@pytest.mark.parametrize("value", [None, "invalid"])
async def test_existing_device_survives_deployment_secret_problem(
    tmp_path: Path,
    server: _Server,
    secret: str,
    value: str | None,
) -> None:
    """A stopped startup with unavailable secrets keeps the exact device and its persisted crypto store."""
    if secret.endswith("APPSERVICE_TOKEN") and value is not None:
        # Invalid token-file configuration, not a server rejection of an opaque token.
        value = None
        invalid_file = {"MATRIX_USER_APPSERVICE_TOKEN_FILE": str(tmp_path / "missing-token-file")}
    else:
        invalid_file = {}
    config, paths = _setup(tmp_path, server)
    first = OwnerDevices(paths)
    await first.sync(config)
    on = await first.turn_on(AGENT, OWNER)
    await first.close()
    settings = {k: v for k, v in paths.process_env.items() if k != secret} | invalid_file
    if value is not None:
        settings[secret] = value
    stopped = OwnerDevices(replace(paths, process_env=settings))
    resumed = OwnerDevices(paths)
    try:
        await stopped.sync(config)
        assert secret in (stopped.status(AGENT).reason or "")
        (store,) = list(paths.storage_root.rglob("olm.db"))
        async with stopped.client(AGENT, OWNER) as unavailable:
            assert unavailable is None
        await stopped.close()
        assert store.exists()
        await resumed.sync(config)
        assert await resumed.turn_on(AGENT, OWNER) == on
        assert server.ids == [on.device_id]
    finally:
        await stopped.close()
        await resumed.close()


@pytest.mark.asyncio
async def test_unreadable_pending_logout_does_not_block_a_new_device(tmp_path: Path, server: _Server) -> None:
    """After local erasure a lingering logout, even under an unreadable former key, cannot fence the new device."""
    config, paths = _setup(tmp_path, server)
    first = OwnerDevices(paths)
    rotated = replace(
        paths,
        process_env={
            **paths.process_env,
            "MINDROOM_CREDENTIALS_ENCRYPTION_KEY": base64.urlsafe_b64encode(b"rotated!" * 4).decode(),
        },
    )
    second = OwnerDevices(rotated)
    try:
        await first.sync(config)
        prior = await first.turn_on(AGENT, OWNER)
        server.logout_offline = True
        assert (await first.turn_off(AGENT, OWNER)).state == "off"
        assert not list(paths.storage_root.rglob("olm.db"))
        await first.close()
        await second.sync(config)
        active = await second.turn_on(AGENT, OWNER)
        assert active.device_id != prior.device_id
        assert len(list(paths.storage_root.rglob("olm.db"))) == 1
        assert len(list(paths.storage_root.rglob("device.json"))) == 2
    finally:
        await first.close()
        await second.close()


@pytest.mark.asyncio
async def test_turn_off_interrupts_only_the_tool_not_the_turn(tmp_path: Path, server: _Server) -> None:
    """An in-flight read receives an ordinary result and the same turn can issue another read."""
    config, paths = _setup(tmp_path, server)
    devices = OwnerDevices(paths)
    server.read_resume = asyncio.Event()

    async def stop_during_read() -> None:
        await server.read_entered.wait()
        await devices.turn_off(AGENT, OWNER)

    try:
        await devices.sync(config)
        await devices.turn_on(AGENT, OWNER)
        tool = owner_toolkit(config, paths)
        stop = asyncio.create_task(stop_during_read())
        with owner_turn(config, paths):
            result = json.loads(await tool.matrix_user_read("messages", room_id=ROOM))
            assert result["status"] == "error"
            assert result["message"] == "The Matrix device was turned off."
            assert not asyncio.current_task().cancelling()
        await stop
    finally:
        server.read_resume.set()
        await devices.close()


@pytest.mark.asyncio
async def test_owner_device_homeserver_error_keeps_permission_detail(tmp_path: Path, server: _Server) -> None:
    """Return the Matrix reason that tells an owner how to resolve a refusal."""
    config, paths = _setup(tmp_path, server)
    devices = OwnerDevices(paths)
    try:
        await devices.sync(config)
        await devices.turn_on(AGENT, OWNER)
        server.refuse_read = server.refuse_send = True
        with owner_turn(config, paths):
            toolkit = owner_toolkit(config, paths)
            for result in (
                await toolkit.matrix_user_read("messages", room_id=ROOM),
                await toolkit.matrix_user_write("send", room_id=ROOM, message="refused"),
            ):
                detail = json.loads(result)["message"]
                assert "You don't have permission to post. See https://example.com/matrix-help." in detail
    finally:
        await devices.close()


@pytest.mark.asyncio
async def test_device_first_failure_and_recovery_are_logged(tmp_path: Path, server: _Server) -> None:
    """Log the start and end of an outage at actionable levels, without logging server bodies."""
    config, paths = _setup(tmp_path, server)
    devices = OwnerDevices(paths)
    try:
        with capture_logs() as logs:
            await devices.sync(config)
            await devices.turn_on(AGENT, OWNER)
            server.soft_logout = True
            server.wake_sync.set()
            async with asyncio.timeout(5):
                while devices.status(AGENT).state != "error":  # noqa: ASYNC110
                    await asyncio.sleep(0.01)
                server.soft_logout = False
                server.wake_sync.set()
                while devices.status(AGENT).state != "on":  # noqa: ASYNC110
                    await asyncio.sleep(0.01)
        warning, recovery = [
            entry
            for entry in logs
            if entry["event"]
            in {
                "matrix_owner_device_unavailable",
                "matrix_owner_device_recovered",
            }
        ]
        assert warning["log_level"] == "warning"
        assert recovery["log_level"] == "info"
        assert warning["error_type"] == recovery["error_type"]
    finally:
        await devices.close()


def _make_large_export(path: Path, count: int) -> None:
    sessions = []
    for _ in range(count):
        outbound = OutboundGroupSession()
        session = InboundGroupSession(outbound.session_key, "test-signing", "test-sender", ROOM)
        sessions.append(_export_entry(session))
    encrypt_and_save(json.dumps(sessions).encode(), str(path), "import-test", count=100)


@pytest.mark.asyncio
async def test_large_import_is_responsive_and_survives_restart(
    tmp_path: Path,
    server: _Server,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Import 2,000 distinct sessions while the key sync loop progresses without applying rooms."""
    config, paths = _setup(tmp_path, server)
    file = tmp_path / "large-export"
    await asyncio.to_thread(_make_large_export, file, 2_000)
    text = file.read_text()
    first, second = OwnerDevices(paths), OwnerDevices(paths)
    write = SqliteStore.save_inbound_group_session
    save_calls = 0

    def publish_state_during_import(store: SqliteStore, session: InboundGroupSession) -> None:
        nonlocal save_calls
        save_calls += 1
        if save_calls == 1:
            server.include_room_state = True
            server.wake_sync.set()
        write(store, session)

    monkeypatch.setattr(SqliteStore, "save_inbound_group_session", publish_state_during_import)
    try:
        await first.sync(config)
        on = await first.turn_on(AGENT, OWNER)
        async with asyncio.timeout(3):
            await server.long_poll_entered.wait()
        async with first.client(AGENT, OWNER) as client:
            assert client is not None
        synced = client.next_batch
        async with asyncio.TaskGroup() as group:
            import_task = group.create_task(first.import_keys(AGENT, OWNER, text, "import-test"))
            async with asyncio.timeout(30):
                await server.sync_state_returned.wait()
                while client.next_batch == synced:  # noqa: ASYNC110 - observe concurrent sync
                    await asyncio.sleep(0.01)
            assert not client.rooms
            assert not import_task.done()
        assert import_task.result() == save_calls == 2_000
        assert len(server.sync_queries) >= 2
        await first.close()
        await second.sync(config)
        assert await second.turn_on(AGENT, OWNER) == on
        async with second.client(AGENT, OWNER) as client:
            assert client is not None
            assert client.olm is not None
            assert sum(1 for _ in client.olm.inbound_group_store) == 2_000
    finally:
        await first.close()
        await second.close()


@pytest.mark.asyncio
async def test_turn_off_stops_the_rest_of_an_import(
    tmp_path: Path,
    server: _Server,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Once fenced, a yielding importer must not reopen or repopulate its erased store."""
    config, paths = _setup(tmp_path, server)
    file = tmp_path / "partial-import"
    await asyncio.to_thread(_make_large_export, file, 256)
    devices = OwnerDevices(paths)
    saving = asyncio.Event()
    write = SqliteStore.save_inbound_group_session

    def note_save(store: SqliteStore, session: InboundGroupSession) -> None:
        saving.set()
        write(store, session)

    monkeypatch.setattr(SqliteStore, "save_inbound_group_session", note_save)
    try:
        await devices.sync(config)
        await devices.turn_on(AGENT, OWNER)
        importing = asyncio.create_task(devices.import_keys(AGENT, OWNER, file.read_text(), "import-test"))
        async with asyncio.timeout(8):
            await saving.wait()
            assert (await devices.turn_off(AGENT, OWNER)).state == "off"
            with pytest.raises(OwnerDeviceError, match="The Matrix device was turned off"):
                await importing
        assert not list(paths.storage_root.rglob("olm.db"))
    finally:
        await devices.close()


@pytest.mark.asyncio
async def test_restore_token_file_resumes_paused_device(tmp_path: Path, server: _Server) -> None:
    """A missing token file parks a previously enabled device without a network login or a config restart."""
    config, paths = _setup(tmp_path, server)
    token_file = tmp_path / "appservice-token"
    paths = replace(
        paths,
        process_env={
            **{key: value for key, value in paths.process_env.items() if key != "MATRIX_USER_APPSERVICE_TOKEN"},
            "MATRIX_USER_APPSERVICE_TOKEN_FILE": str(token_file),
        },
    )
    token_file.write_text(TOKEN)
    first, second = OwnerDevices(paths), OwnerDevices(paths)
    try:
        await first.sync(config)
        on = await first.turn_on(AGENT, OWNER)
        await first.close()
        # Change the file contents in place to model an unreadable secret value.
        token_file.write_text("")
        await second.sync(config)
        assert not second.status(AGENT).allowed
        assert list(paths.storage_root.rglob("olm.db"))
        token_file.write_text(TOKEN)
        async with asyncio.timeout(4):
            while second.status(AGENT) != on:  # noqa: ASYNC110
                await asyncio.sleep(0.01)
        assert server.ids == [on.device_id]
    finally:
        await first.close()
        await second.close()


def test_rejects_key_export_above_chat_round_limit() -> None:
    """Reject an out-of-range round count before doing any key derivation."""
    armor = base64.b64encode(b"\x01" + bytes(32) + (10_000_001).to_bytes(4, "big") + bytes(34)).decode()
    with pytest.raises(ValueError, match="passphrase"):
        read_megolm_export(f"{HEADER}\n{armor}\n{FOOTER}", "test-passphrase")


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ["joined_members", "query", "claim", "sendToDevice"])
@pytest.mark.parametrize("status", [429, 503, "drop"])
async def test_failed_key_sharing_never_sends_an_unreadable_event(
    tmp_path: Path,
    server: _Server,
    endpoint: str,
    status: int | str,
) -> None:
    """Refuse the room event on a failed key request; the next send can share and deliver."""
    peer = nio.AsyncClient(server.url, _PEER, config=nio.AsyncClientConfig(store=SqliteMemoryStore))
    peer.restore_login(_PEER, "PEER", _ACCESS)
    assert peer.olm is not None
    server.peer_keys[(_PEER, "PEER")] = peer.olm.share_keys()
    server.e2ee_failure = (endpoint, status)
    config, paths = _setup(tmp_path, server)
    devices = OwnerDevices(paths)
    try:
        await devices.sync(config)
        await devices.turn_on(AGENT, OWNER)
        async with asyncio.timeout(5):
            await server.long_poll_entered.wait()
        with owner_turn(config, paths), single_attempt_transport():
            tool = owner_toolkit(config, paths)
            first = json.loads(await tool.matrix_user_write("send", room_id=ROOM, message="withhold"))
            assert first["status"] == "error"
            assert not server.events
            server.e2ee_failure = None
            second = json.loads(await tool.matrix_user_write("send", room_id=ROOM, message="deliver"))
            assert second["status"] == "ok"
        assert len(server.events) == server.shared_keys == 1
    finally:
        await devices.close()
        await peer.close()


@pytest.mark.asyncio
async def test_sync_uses_one_attempt_but_owner_tools_keep_normal_timeouts(
    tmp_path: Path,
    server: _Server,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The background poll cannot consume the tool's retry budget or shorten its timeout."""
    config, paths = _setup(tmp_path, server)
    devices = OwnerDevices(paths)
    observed = asyncio.Event()
    base = OwnerDeviceClient.sync
    attempts: list[tuple[int | None, int | None, float]] = []

    async def observe(client: OwnerDeviceClient, **kwargs: Any) -> Any:  # noqa: ANN401 - forward nio's sync arguments
        cfg = client.config
        attempts.append((cfg.max_timeouts, cfg.max_limit_exceeded, cfg.request_timeout))
        observed.set()
        return await base(client, **kwargs)

    monkeypatch.setattr(OwnerDeviceClient, "sync", observe)
    try:
        await devices.sync(config)
        await devices.turn_on(AGENT, OWNER)
        normal = matrix_client_config()
        await asyncio.wait_for(observed.wait(), timeout=5)
        assert attempts[0] == (0, 0, normal.request_timeout)
        async with devices.client(AGENT, OWNER) as client:
            assert client is not None
            assert client.config.max_timeouts == normal.max_timeouts
            assert client.config.max_limit_exceeded == normal.max_limit_exceeded
    finally:
        await devices.close()


@pytest.mark.asyncio
async def test_turn_off_retries_failed_crypto_store_erase(
    tmp_path: Path,
    server: _Server,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Once the off intent is durable a second DELETE can complete the interrupted erasure."""
    config, paths = _setup(tmp_path, server)
    devices = OwnerDevices(paths)
    try:
        await devices.sync(config)
        await devices.turn_on(AGENT, OWNER)
        with monkeypatch.context() as fault:

            def cannot_erase(_device: object) -> None:
                msg = "Device store busy"
                raise OSError(msg)

            fault.setattr(owner_devices_module, "_erase_crypto", cannot_erase)
            with pytest.raises(OSError, match="busy"):
                await devices.turn_off(AGENT, OWNER)
        assert list(paths.storage_root.rglob("olm.db"))
        assert (await devices.turn_off(AGENT, OWNER)).state == "off"
        assert not list(paths.storage_root.rglob("olm.db"))
    finally:
        await devices.close()


@pytest.mark.asyncio
async def test_interrupted_send_may_already_be_delivered(tmp_path: Path, server: _Server) -> None:
    """The tool does not imply that a write was rolled back after its HTTP send."""
    config, paths = _setup(tmp_path, server)
    devices = OwnerDevices(paths)
    server.send_resume = asyncio.Event()

    async def stop_during_send() -> None:
        await server.send_entered.wait()
        await devices.turn_off(AGENT, OWNER)

    try:
        await devices.sync(config)
        await devices.turn_on(AGENT, OWNER)
        async with asyncio.TaskGroup() as group:
            group.create_task(stop_during_send())
            with owner_turn(config, paths):
                response = await owner_toolkit(config, paths).matrix_user_write("send", room_id=ROOM, message="send")
                result = json.loads(response)
        assert result["status"] == "error"
        assert "may have been sent" in result["message"]
        assert len(server.events) == 1
    finally:
        server.send_resume.set()
        await devices.close()


@pytest.mark.asyncio
async def test_closed_owner_service_cannot_reconcile_again(tmp_path: Path, server: _Server) -> None:
    """A delayed config update cannot republish or reopen devices after shutdown."""
    config, paths = _setup(tmp_path, server)
    devices = OwnerDevices(paths)
    try:
        await devices.sync(config)
        await devices.turn_on(AGENT, OWNER)
        await devices.close()
        await devices.sync(config)
        assert get_owner_devices(paths) is None
        assert devices.status(AGENT).state == "off"
    finally:
        await devices.close()


@pytest.mark.asyncio
async def test_cancelling_turn_drains_child_even_if_child_handles_cancellation(
    tmp_path: Path,
    server: _Server,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cancelled turn stays cancelled even if its child returns after asynchronous cleanup."""
    config, paths = _setup(tmp_path, server)
    devices = OwnerDevices(paths)
    entered, cleaning, finish = asyncio.Event(), asyncio.Event(), asyncio.Event()
    base = OwnerDeviceClient.send

    async def finish_on_cancel(client: OwnerDeviceClient, method: str, path: str, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        if method == "GET" and "/messages?" in path:
            entered.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                cleaning.set()
                await finish.wait()
        return await base(client, method, path, *args, **kwargs)

    monkeypatch.setattr(OwnerDeviceClient, "send", finish_on_cancel)
    try:
        await devices.sync(config)
        await devices.turn_on(AGENT, OWNER)
        async with asyncio.timeout(5):
            with owner_turn(config, paths):
                turn = asyncio.create_task(owner_toolkit(config, paths).matrix_user_read("messages", room_id=ROOM))
                await entered.wait()
                turn.cancel()
                await cleaning.wait()
                assert not turn.done()
                finish.set()
                with pytest.raises(asyncio.CancelledError):
                    await turn
    finally:
        finish.set()
        await devices.close()


def _export_entry(session: InboundGroupSession) -> dict[str, Any]:
    return {
        "algorithm": "m.megolm.v1.aes-sha2",
        "session_key": session.export_session(0),
        "sender_claimed_keys": {"ed25519": session.ed25519},
        "sender_key": session.sender_key,
        "room_id": session.room_id,
        "forwarding_curve25519_key_chain": [],
    }


def _armored_entries(*sessions: dict[str, Any]) -> str:
    return f"{HEADER}\n{encrypt(json.dumps(sessions).encode(), 'import-test', count=50)}\n{FOOTER}"


@pytest.mark.asyncio
async def test_import_skips_bad_entries_and_conflicting_session_ids(tmp_path: Path, server: _Server) -> None:
    """Keep the good export entries without overwriting another room or sender's stored session."""
    config, paths = _setup(tmp_path, server)
    devices = OwnerDevices(paths)
    outbound = OutboundGroupSession()
    original = _export_entry(InboundGroupSession(outbound.session_key, "signing", "sender", ROOM))
    try:
        await devices.sync(config)
        await devices.turn_on(AGENT, OWNER)
        assert await devices.import_keys(AGENT, OWNER, _armored_entries(original), "import-test") == 1
        conflicts = [original | {"room_id": "!different:example.com"}, original | {"sender_key": "different"}]
        assert await devices.import_keys(AGENT, OWNER, _armored_entries(*conflicts), "import-test") == 0
        extra = _export_entry(InboundGroupSession(OutboundGroupSession().session_key, "other", "other", ROOM))
        assert (
            await devices.import_keys(
                AGENT,
                OWNER,
                _armored_entries(
                    extra | {"sender_claimed_keys": {}},
                    extra | {"session_key": "not an exported session"},
                    extra,
                ),
                "import-test",
            )
            == 1
        )
    finally:
        await devices.close()


@pytest.mark.asyncio
async def test_timeline_keeps_context_for_unreadable_events(tmp_path: Path, server: _Server) -> None:
    """An authenticated payload from a different room and a malformed event do not spoil history."""
    config, paths = _setup(tmp_path, server)
    devices = OwnerDevices(paths)
    outbound = OutboundGroupSession()
    key = InboundGroupSession(outbound.session_key, "signing", "sender", ROOM)
    outbound.shared = True
    payload = {
        "room_id": "!different:example.com",
        "type": "m.room.message",
        "content": {"msgtype": "m.text", "body": "must not be shown"},
    }
    different = outbound.encrypt(json.dumps(payload))
    encrypted = {
        "algorithm": "m.megolm.v1.aes-sha2",
        "ciphertext": different,
        "sender_key": key.sender_key,
        "session_id": key.id,
        "device_id": "other",
    }
    server.events = {
        "$foreign": room_event(
            "$foreign",
            "m.room.encrypted",
            encrypted,
            unsigned={"m.relations": {"m.thread": {"count": 2}}},
            sender=_PEER,
        ),
        "$bad": room_event("$bad", "m.room.encrypted", encrypted | {"sender_key": ""}, sender=_PEER),
        "$react": reaction("$react", "$foreign", "👍"),
        "$text": text_message("$text", "still readable"),
    }
    try:
        await devices.sync(config)
        await devices.turn_on(AGENT, OWNER)
        await devices.import_keys(AGENT, OWNER, _armored_entries(_export_entry(key)), "import-test")
        with owner_turn(config, paths):
            result = json.loads(await owner_toolkit(config, paths).matrix_user_read("messages", room_id=ROOM))
        assert result["status"] == "ok"
        foreign = next(line for line in result["messages"] if "$foreign" in line)
        assert all(part in foreign for part in (_PEER, "2026-", "no key", "👍", "2 replies"))
        assert any("$bad" in line and "no key" in line for line in result["messages"])
        assert any("still readable" in line for line in result["messages"])
        assert all("must not be shown" not in line for line in result["messages"])
    finally:
        await devices.close()


@pytest.mark.asyncio
async def test_encryption_learned_by_http_cannot_downgrade_after_restart(tmp_path: Path, server: _Server) -> None:
    """A missing state answer after restart cannot undo encryption learned out of band."""
    config, paths = _setup(tmp_path, server)
    first, second = OwnerDevices(paths), OwnerDevices(paths)
    try:
        await first.sync(config)
        await first.turn_on(AGENT, OWNER)
        async with first.client(AGENT, OWNER) as client:
            assert client is not None
            assert await client.confirm_room_encryption(ROOM)
        await first.close()
        await second.sync(config)
        await second.turn_on(AGENT, OWNER)
        server.encryption = 404
        async with second.client(AGENT, OWNER) as client:
            assert client is not None
            assert await client.confirm_room_encryption(ROOM)
    finally:
        await first.close()
        await second.close()


def _real_peer(server: _Server, user: str, device: str, *, has_one_time_key: bool = True) -> nio.AsyncClient:
    client = nio.AsyncClient(server.url, user, config=nio.AsyncClientConfig(store=SqliteMemoryStore))
    client.restore_login(user, device, _ACCESS)
    assert client.olm is not None
    keys = client.olm.share_keys()
    if not has_one_time_key:
        keys["one_time_keys"] = {}
    server.peer_keys[user, device] = keys
    return client


async def _own_send(config: Config, paths: RuntimePaths, message: str) -> dict[str, Any]:
    with owner_turn(config, paths), single_attempt_transport():
        return json.loads(await owner_toolkit(config, paths).matrix_user_write("send", room_id=ROOM, message=message))


def _wire_event(server: _Server, result: dict[str, Any]) -> nio.MegolmEvent:
    assert result["status"] == "ok", result
    event = nio.Event.parse_event({**server.events[result["event_id"]], "room_id": ROOM})
    assert isinstance(event, nio.MegolmEvent)
    return event


async def _peer_decrypt(server: _Server, peer: nio.AsyncClient, event: nio.MegolmEvent) -> str:
    assert peer.device_id is not None
    recipient = peer.user_id, peer.device_id
    start = server.key_cursors.get(recipient, 0)
    server.key_cursors[recipient] = len(server.key_messages)
    inbox = [
        room_event("$key", "m.room.encrypted", content, sender=OWNER)
        for user, device, content in server.key_messages[start:]
        if (user, device) == recipient
    ]
    sync = nio.SyncResponse.from_dict({"next_batch": event.event_id, "to_device": {"events": inbox}})
    await peer.receive_response(sync)
    clear = peer.decrypt_event(event)
    assert isinstance(clear, nio.RoomMessageText)
    return clear.body


@pytest.mark.asyncio
@pytest.mark.parametrize("visibility", ["joined", "shared"])
async def test_invited_and_keyless_devices_receive_no_room_key(
    tmp_path: Path,
    server: _Server,
    visibility: str,
) -> None:
    """Key sharing follows joined members, regardless of history visibility or invite state."""
    config, paths = _setup(tmp_path, server)
    devices = OwnerDevices(paths)
    bob = _real_peer(server, _PEER, "PHONE")
    carol = _real_peer(server, "@carol:example.com", "INVITED")
    keyless = _real_peer(server, _PEER, "NO-KEY", has_one_time_key=False)
    server.invitee = carol.user_id
    server.history_visibility = visibility
    try:
        await devices.sync(config)
        await devices.turn_on(AGENT, OWNER)
        await asyncio.wait_for(server.long_poll_entered.wait(), timeout=5)
        first = _wire_event(server, await _own_send(config, paths, "first"))
        assert await _peer_decrypt(server, bob, first) == "first"
        second = _wire_event(server, await _own_send(config, paths, "second"))
        assert second.session_id == first.session_id
        assert await _peer_decrypt(server, bob, second) == "second"
        assert server.queries == [{OWNER, _PEER}] * 2
        assert [(user, device) for user, device, _ in server.key_messages] == [(_PEER, "PHONE")]
        for excluded in (carol, keyless):
            with pytest.raises(nio.EncryptionError):
                await _peer_decrypt(server, excluded, second)
        async with devices.client(AGENT, OWNER) as client:
            assert client is not None
            assert not client.rooms
    finally:
        await devices.close()
        await asyncio.gather(bob.close(), carol.close(), keyless.close())


@pytest.mark.asyncio
async def test_fresh_recipients_rotate_for_joins_leaves_and_new_devices(tmp_path: Path, server: _Server) -> None:
    """A new device and member receive keys after a restart, and removals rotate without a sync hint."""
    config, paths = _setup(tmp_path, server)
    before, after = OwnerDevices(paths), OwnerDevices(paths)
    phone = _real_peer(server, _PEER, "PHONE")
    laptop, carol = None, None
    try:
        await before.sync(config)
        await before.turn_on(AGENT, OWNER)
        first = _wire_event(server, await _own_send(config, paths, "first"))
        assert await _peer_decrypt(server, phone, first) == "first"
        await before.close()
        laptop = _real_peer(server, _PEER, "LAPTOP")
        carol = _real_peer(server, "@carol:example.com", "CAROL")
        server.joined.append(carol.user_id)
        await after.sync(config)
        await after.turn_on(AGENT, OWNER)
        added = _wire_event(server, await _own_send(config, paths, "added"))
        assert {await _peer_decrypt(server, p, added) for p in (phone, laptop, carol)} == {"added"}
        assert added.session_id != first.session_id
        del server.peer_keys[_PEER, "PHONE"]
        without_phone = _wire_event(server, await _own_send(config, paths, "without phone"))
        assert without_phone.session_id != added.session_id
        assert await _peer_decrypt(server, laptop, without_phone) == "without phone"
        with pytest.raises(nio.EncryptionError):
            await _peer_decrypt(server, phone, without_phone)
        server.joined.remove(carol.user_id)
        without_carol = _wire_event(server, await _own_send(config, paths, "without carol"))
        assert without_carol.session_id != without_phone.session_id
        assert await _peer_decrypt(server, laptop, without_carol) == "without carol"
        with pytest.raises(nio.EncryptionError):
            await _peer_decrypt(server, carol, without_carol)
    finally:
        await before.close()
        await after.close()
        await asyncio.gather(*(peer.close() for peer in (phone, laptop, carol) if peer is not None))


@pytest.mark.asyncio
async def test_partial_key_query_excludes_devices_from_dead_federation(tmp_path: Path, server: _Server) -> None:
    """A 200 response's good devices still get keys, but cached devices of a failed server do not."""
    config, paths = _setup(tmp_path, server)
    devices = OwnerDevices(paths)
    bob = _real_peer(server, _PEER, "PHONE")
    remote = _real_peer(server, "@remote:remote.example", "REMOTE")
    server.joined.append(remote.user_id)
    try:
        await devices.sync(config)
        await devices.turn_on(AGENT, OWNER)
        first = _wire_event(server, await _own_send(config, paths, "before failure"))
        assert await _peer_decrypt(server, remote, first) == "before failure"
        server.federation_failures = {"remote.example": {"status": 503, "message": "Unavailable"}}
        second = _wire_event(server, await _own_send(config, paths, "during failure"))
        assert await _peer_decrypt(server, bob, second) == "during failure"
        assert second.session_id != first.session_id
        with pytest.raises(nio.EncryptionError):
            await _peer_decrypt(server, remote, second)
    finally:
        await devices.close()
        await asyncio.gather(bob.close(), remote.close())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("endpoint", "failure"),
    [("joined_members", 503), ("query", 503), ("sendToDevice", 503), ("sendToDevice", "html")],
)
async def test_recipient_failure_retires_previously_shared_session(
    tmp_path: Path,
    server: _Server,
    endpoint: str,
    failure: int | str,
) -> None:
    """A fresh lookup failure cannot reuse a previously shared session or post a room event."""
    config, paths = _setup(tmp_path, server)
    devices = OwnerDevices(paths)
    phone = _real_peer(server, _PEER, "PHONE")
    laptop = None
    try:
        await devices.sync(config)
        await devices.turn_on(AGENT, OWNER)
        before = _wire_event(server, await _own_send(config, paths, "before failure"))
        assert await _peer_decrypt(server, phone, before) == "before failure"
        if endpoint == "sendToDevice":
            laptop = _real_peer(server, _PEER, "LAPTOP")
        server.e2ee_failure = (endpoint, failure)
        assert (await _own_send(config, paths, "refused"))["status"] == "error"
        assert len(server.events) == 1
        recovered = _wire_event(server, await _own_send(config, paths, "recovered"))
        assert recovered.session_id != before.session_id
        assert await _peer_decrypt(server, phone, recovered) == "recovered"
        if laptop is not None:
            assert await _peer_decrypt(server, laptop, recovered) == "recovered"
    finally:
        await devices.close()
        await phone.close()
        if laptop is not None:
            await laptop.close()


@pytest.mark.asyncio
async def test_proxy_error_does_not_acknowledge_queued_to_device_message(tmp_path: Path, server: _Server) -> None:
    """An HTML gateway failure must leave the message in the queue to be sent again."""
    config, paths = _setup(tmp_path, server)
    devices = OwnerDevices(paths)
    peer = _real_peer(server, _PEER, "PHONE")
    try:
        await devices.sync(config)
        await devices.turn_on(AGENT, OWNER)
        await asyncio.wait_for(server.long_poll_entered.wait(), timeout=5)
        async with devices.client(AGENT, OWNER) as client:
            assert client is not None
            message = ToDeviceMessage("m.dummy", _PEER, "PHONE", {})
            client.outgoing_to_device_messages.append(message)
            server.e2ee_failure = ("sendToDevice", "html")
            with pytest.raises(ValueError, match="Matrix device request failed"):
                await client.to_device(message)
            assert message in client.outgoing_to_device_messages
            await client.to_device(message)
            assert not client.outgoing_to_device_messages
            assert server.shared_keys == 1
    finally:
        await devices.close()
        await peer.close()
