"""Owner-device lifecycle against a fake Matrix HTTP server and a real nio crypto store."""

from __future__ import annotations

import asyncio
import base64
import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import httpx
import jwt
import nio
import pytest
import pytest_asyncio
from aiohttp import web
from nio.store import SqliteMemoryStore

from mindroom.api import main
from mindroom.constants import AGENT_AUTHORED_KEY
from mindroom.event_journal.models import EventClass
from mindroom.matrix.client_delivery import DeliveredMatrixEvent, send_file_message_outcome, send_message_outcome
from mindroom.matrix.journal_ingress import ingestion_timeline_views
from mindroom.matrix.owner_devices import OwnerDeviceError, OwnerDevices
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
    room_event,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path
    from typing import Any

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths

_ACCESS = "test-owner-device-access"


@dataclass
class _Server:
    url: str = ""
    ids: list[str] = field(default_factory=list)
    sync_queries: list[dict[str, str]] = field(default_factory=list)
    fingerprints: dict[str, str] = field(default_factory=dict)
    events: dict[str, dict[str, Any]] = field(default_factory=dict)
    uploads: dict[str, bytes] = field(default_factory=dict)
    encryption: int = 200
    fail_login_after_creating: bool = False
    logout_offline: bool = False
    removed: bool = False
    soft_logout: bool = False
    first_poll: asyncio.Event = field(default_factory=asyncio.Event)
    wake_sync: asyncio.Event = field(default_factory=asyncio.Event)
    logged_out: asyncio.Event = field(default_factory=asyncio.Event)

    async def answer(self, request: web.Request) -> web.Response:  # noqa: C901, PLR0911, PLR0912 - fake endpoint dispatch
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
                await self.wake_sync.wait()
                self.wake_sync.clear()
            if self.removed or self.soft_logout:
                return web.json_response(
                    {"errcode": "M_UNKNOWN_TOKEN", "error": "Removed", "soft_logout": self.soft_logout},
                    status=401,
                )
            return web.json_response({"next_batch": "s1", "device_one_time_keys_count": {"signed_curve25519": 50}})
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
            event_id = f"$out-{len(self.events)}"
            self.events[event_id] = room_event(
                event_id,
                request.path.split("/")[-2],
                await request.json(),
                sender=OWNER,
                room_id=ROOM,
            )
            return web.json_response({"event_id": event_id})
        if "/event/" in request.path:
            return web.json_response(self.events[action])
        if action == "messages":
            return web.json_response({"chunk": list(reversed(self.events.values()))})
        raise AssertionError(request.path)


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
        assert server.sync_queries[0]["full_state"] == "true"
        assert json.loads(server.sync_queries[0]["filter"])["room"]["timeline"]["types"] == [
            "m.room.member",
            "m.room.encryption",
        ]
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
    devices = OwnerDevices(paths)
    try:
        await devices.sync(config)
        await devices.turn_on(AGENT, OWNER)
        with pytest.raises(OwnerDeviceError, match="passphrase"):
            await devices.import_keys(AGENT, OWNER, text, "wrong-passphrase")
        assert await devices.import_keys(AGENT, OWNER, text, "test-passphrase") == 1
        assert await devices.import_keys(AGENT, OWNER, text, "test-passphrase") == 0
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
            with pytest.raises(asyncio.CancelledError):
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
            assert (await client.delete(route, headers=headers(OWNER))).json()["state"] == "off"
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
