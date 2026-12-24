"""Owner-device lifecycle against a fake Matrix HTTP server and a real nio crypto store."""

from __future__ import annotations

import asyncio
import base64
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import nio
import pytest
import pytest_asyncio
from aiohttp import web
from nio.store import SqliteMemoryStore

from mindroom.matrix.owner_devices import OwnerDeviceError, OwnerDevices
from tests.matrix_user_helpers import AGENT, OWNER, ROOM, TOKEN, owner_config, owner_runtime_paths

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths

_ACCESS = "test-owner-device-access"


@dataclass
class _Server:
    url: str = ""
    ids: list[str] = field(default_factory=list)
    fingerprints: dict[str, str] = field(default_factory=dict)
    fail_login_after_creating: bool = False
    logout_offline: bool = False
    removed: bool = False
    wake_sync: asyncio.Event = field(default_factory=asyncio.Event)
    logged_out: asyncio.Event = field(default_factory=asyncio.Event)

    async def answer(self, request: web.Request) -> web.Response:  # noqa: PLR0911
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
        if action == "upload":
            body = await request.json()
            device = body.get("device_keys")
            if device:
                device_id = device["device_id"]
                self.fingerprints[device_id] = device["keys"][f"ed25519:{device_id}"]
            return web.json_response({"one_time_key_counts": {"signed_curve25519": 50}})
        if action == "sync":
            assert request.query["set_presence"] == "offline"
            if request.query.get("timeout"):
                await self.wake_sync.wait()
                self.wake_sync.clear()
            if self.removed:
                return web.json_response({"errcode": "M_UNKNOWN_TOKEN", "error": "Removed"}, status=401)
            return web.json_response({"next_batch": "s1", "device_one_time_keys_count": {"signed_curve25519": 50}})
        if action == "logout":
            if self.logout_offline:
                return web.json_response({}, status=503)
            self.logged_out.set()
            return web.json_response({})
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
