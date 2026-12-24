"""Primary-only owner devices for Matrix, with durable on/off intent and exclusive crypto stores."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import os
import shutil
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

import nio
from pydantic import BaseModel, Field

from mindroom.background_tasks import run_blocking_until_complete, run_coroutine_until_complete
from mindroom.config.resolution import resolve_agent
from mindroom.constants import runtime_matrix_homeserver
from mindroom.credentials.manager import (
    decode_credentials_encryption_key,
    decrypt_credentials_payload,
    encrypt_credentials_payload,
)
from mindroom.durable_write import create_directory_durable, fsync_directory_durable, write_json_file_durable
from mindroom.entity_resolution import current_entity_id
from mindroom.file_locks import release_file_lock, try_exclusive_file_lock
from mindroom.logging_config import get_logger
from mindroom.matrix.appservice import login_appservice_credentials
from mindroom.matrix.client_session import create_matrix_http_client
from mindroom.matrix.owner_device_client import OwnerDeviceClient, OwnerDeviceRevoked, check_device_response
from mindroom.matrix.owner_device_keys import read_megolm_export
from mindroom.matrix.user_masquerade import user_appservice_token
from mindroom.runtime_env_policy import CREDENTIALS_ENCRYPTION_KEY_ENV

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path
    from typing import TextIO

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths

__all__ = ["OwnerDeviceError", "OwnerDeviceStatus", "OwnerDevices", "get_owner_devices"]

logger = get_logger(__name__)

_RECORD = "device.json"
_CRYPTO = "crypto"
_bound: dict[Path, OwnerDevices] = {}


class OwnerDeviceError(Exception):
    """A fixed, non-sensitive reason an owner device operation could not be completed."""


@dataclass(frozen=True, slots=True)
class OwnerDeviceStatus:
    """Public status and verification material for one owner device."""

    allowed: bool
    reason: str | None
    state: Literal["off", "on", "error"]
    device_id: str | None = None
    fingerprint: str | None = None


class _Record(BaseModel):
    agent: str
    owner: str
    device_id: str
    homeserver: str
    off: bool = False
    credential: str | None = Field(default=None, repr=False)


@dataclass(slots=True)
class _Device:
    directory: Path
    lock: TextIO
    record: _Record
    attempted: asyncio.Event = field(default_factory=asyncio.Event)
    task: asyncio.Task[None] | None = None
    client: OwnerDeviceClient | None = None
    fingerprint: str | None = None
    loans: set[asyncio.Task] = field(default_factory=set)
    error: bool = False

    def save(self, record: _Record) -> None:
        write_json_file_durable(self.directory / _RECORD, record.model_dump(), strict_atomic_replace=True)
        self.record = record


def _directory_name(agent: str) -> str:
    return hashlib.sha256(agent.encode()).hexdigest()


def _erase_crypto(device: _Device) -> None:
    path = device.directory / _CRYPTO
    if path.exists():
        shutil.rmtree(path)
        fsync_directory_durable(device.directory)


def get_owner_devices(runtime_paths: RuntimePaths) -> OwnerDevices | None:
    """Look up the primary runtime's bound service, never opening a store from the tool or API."""
    return _bound.get(runtime_paths.storage_root)


class OwnerDevices:
    """Own the login, sync, borrowing and durable cleanup of devices for this runtime."""

    def __init__(self, runtime_paths: RuntimePaths) -> None:
        self._paths = runtime_paths
        self._root = runtime_paths.storage_root / "matrix_owner_devices"
        self._homeserver = runtime_matrix_homeserver(runtime_paths).rstrip("/")
        self._config: Config | None = None
        self._devices: dict[str, _Device] = {}
        self._unavailable: set[str] = set()
        self._lock = asyncio.Lock()

    def _credentials_key(self) -> bytes:
        value = self._paths.process_env.get(CREDENTIALS_ENCRYPTION_KEY_ENV, "")
        return decode_credentials_encryption_key(value)

    def _allowed_reason(self, agent: str, owner: str | None) -> str | None:  # noqa: PLR0911
        config = self._config
        if config is None:
            return "The Matrix device service is not running."
        instance = config.personal_agent_instance(agent)
        if instance is None or instance.user_id != owner or agent not in config.agents:
            return "Only the personal agent's owner can use its Matrix device."
        if not config.matrix_user.encrypted_rooms:
            return "Encrypted rooms for matrix_user are disabled in this deployment."
        if "matrix_user" not in resolve_agent(config, agent).tools.tool_names:
            return "This agent does not have matrix_user."
        try:
            token = user_appservice_token(self._paths)
        except (OSError, ValueError):
            token = None
        if token is None:
            return "A valid MATRIX_USER_APPSERVICE_TOKEN or token file is required."
        try:
            self._credentials_key()
        except ValueError:
            return "A valid MINDROOM_CREDENTIALS_ENCRYPTION_KEY is required."
        return None

    def owns(self, agent: str, owner: str) -> bool:
        """Check exact personal ownership, independently of deployment enablement or administrative rights."""
        instance = self._config.personal_agent_instance(agent) if self._config is not None else None
        return instance is not None and instance.user_id == owner

    def status(self, agent: str) -> OwnerDeviceStatus:
        """Return only public information about this agent's device."""
        instance = self._config.personal_agent_instance(agent) if self._config is not None else None
        reason = self._allowed_reason(agent, instance.user_id if instance is not None else None)
        device = self._devices.get(agent)
        if device is None and _directory_name(agent) in self._unavailable:
            return OwnerDeviceStatus(False, reason or "The Matrix device store is unavailable.", "error")
        if device is not None and device.record.off and (device.directory / _CRYPTO).exists():
            return OwnerDeviceStatus(reason is None, reason or "The Matrix device is being removed.", "error")
        if reason or device is None or device.record.off or instance is None or instance.user_id != device.record.owner:
            return OwnerDeviceStatus(reason is None, reason, "off")
        if device.fingerprint is None or device.error:
            return OwnerDeviceStatus(True, "The Matrix device is not ready.", "error")
        return OwnerDeviceStatus(True, None, "on", device.record.device_id, device.fingerprint)

    async def sync(self, config: Config) -> None:
        """Reconcile persisted devices with current config, without waiting for the homeserver."""
        async with self._lock:
            self._config = config
            self._unavailable.clear()
            try:
                directories = list(self._root.glob(f"*/{_RECORD}"))
            except OSError:
                logger.warning("matrix_owner_device_scan_failed")
                return
            for record_path in directories:
                if any(device.directory == record_path.parent for device in self._devices.values()):
                    continue
                self._restore(record_path)
            for device in list(self._devices.values()):
                try:
                    if not device.record.off and (
                        device.record.homeserver != self._homeserver
                        or self._allowed_reason(device.record.agent, device.record.owner)
                    ):
                        await run_coroutine_until_complete(self._turn_off(device))
                    elif device.task is None:
                        self._start(device)
                except OSError:
                    logger.warning("matrix_owner_device_reconcile_failed")
            _bound[self._paths.storage_root] = self

    def _restore(self, record_path: Path) -> None:
        lock = None
        try:
            lock = try_exclusive_file_lock(record_path.parent / "lock")
            if lock is not None:
                record = _Record.model_validate_json(record_path.read_bytes())
                if record_path.parent.name == _directory_name(record.agent):
                    self._devices[record.agent] = _Device(record_path.parent, lock, record)
                    return
        except (OSError, ValueError):
            logger.warning("matrix_owner_device_restore_failed")
        if lock is not None:
            release_file_lock(lock)
        self._unavailable.add(record_path.parent.name)

    async def turn_on(self, agent: str, owner: str) -> OwnerDeviceStatus:
        """Persist a chosen ID before login, then wait for the first keys upload attempt."""
        async with self._lock:
            if reason := self._allowed_reason(agent, owner):
                raise OwnerDeviceError(reason)
            device = self._devices.get(agent)
            if device is not None and (device.record.off or device.record.owner != owner):
                msg = "The previous Matrix device is still being removed."
                raise OwnerDeviceError(msg)
            if device is None:
                directory = self._root / _directory_name(agent)
                create_directory_durable(self._root, mode=0o700)
                create_directory_durable(directory, mode=0o700)
                lock = try_exclusive_file_lock(directory / "lock")
                if lock is None or (directory / _RECORD).exists():
                    if lock is not None:
                        release_file_lock(lock)
                    msg = "The Matrix device store is unavailable."
                    raise OwnerDeviceError(msg)
                record = _Record(agent=agent, owner=owner, device_id=uuid4().hex, homeserver=self._homeserver)
                device = _Device(directory, lock, record)
                try:
                    (directory / "lock").chmod(0o600)
                    device.save(record)
                except BaseException:
                    release_file_lock(lock)
                    raise
                self._devices[agent] = device
                self._start(device)
        try:
            async with asyncio.timeout(20):
                await device.attempted.wait()
        except TimeoutError:
            pass
        status = self.status(agent)
        if status.state != "on":
            msg = "The device is not ready; MindRoom will retry in the background."
            raise OwnerDeviceError(msg)
        return status

    async def turn_off(self, agent: str, owner: str) -> OwnerDeviceStatus:
        """Forget the encryption store now and schedule logout, even when the server is offline."""
        async with self._lock:
            if not self.owns(agent, owner):
                msg = "Only the personal agent's owner can turn off its device."
                raise OwnerDeviceError(msg)
            if (
                (device := self._devices.get(agent)) is not None
                and not device.record.off
                and device.record.owner == owner
            ):
                await run_coroutine_until_complete(self._turn_off(device))
            return self.status(agent)

    async def _turn_off(self, device: _Device) -> None:
        device.save(device.record.model_copy(update={"off": True}))
        await self._stop(device)
        _erase_crypto(device)
        self._start(device)

    async def import_keys(self, agent: str, owner: str, file_text: str, passphrase: str) -> int:
        """Import keys for the signed-in owner and report only the number newly stored."""
        if reason := self._allowed_reason(agent, owner):
            raise OwnerDeviceError(reason)
        device = self._devices.get(agent)
        client = None if device is None or device.record.off or device.record.owner != owner else device.client
        if client is None or device is None or device.fingerprint is None:
            msg = "Turn on the Matrix device before importing keys."
            raise OwnerDeviceError(msg)
        try:
            sessions = await run_blocking_until_complete(partial(read_megolm_export, file_text, passphrase))
        except ValueError as exc:
            raise OwnerDeviceError(str(exc)) from None
        if client is not device.client or device.record.off or self._allowed_reason(agent, owner):
            msg = "The Matrix device was turned off."
            raise OwnerDeviceError(msg)
        assert client.olm is not None
        assert client.store is not None
        imported = 0
        for session in sessions:
            known = client.olm.inbound_group_store.get(session.room_id, session.sender_key, session.id)
            if (
                known is None or session.first_known_index < known.first_known_index
            ) and client.olm.inbound_group_store.add(session):
                client.store.save_inbound_group_session(session)
                imported += 1
        return imported

    @asynccontextmanager
    async def client(self, agent: str, owner: str) -> AsyncIterator[OwnerDeviceClient | None]:
        """Lend only the matching running device and fence active calls when its consent is revoked."""
        device = self._devices.get(agent)
        if (
            device is None
            or device.record.off
            or device.record.owner != owner
            or device.client is None
            or device.fingerprint is None
            or self._allowed_reason(agent, owner)
        ):
            yield None
            return
        task = asyncio.current_task()
        assert task is not None
        device.loans.add(task)
        try:
            yield device.client
        finally:
            device.loans.discard(task)

    async def close(self) -> None:
        """Unpublish the service, close its clients, and let another process take over the stores."""
        async with self._lock:
            if get_owner_devices(self._paths) is self:
                del _bound[self._paths.storage_root]
            self._config = None
            await asyncio.gather(*(self._stop(device) for device in self._devices.values()))
            for device in self._devices.values():
                release_file_lock(device.lock)
            self._devices.clear()

    async def _stop(self, device: _Device) -> None:
        if device.client is not None:
            device.client.begin_process_shutdown_transport_fence()
        for task in device.loans:
            task.cancel()
        if device.task is not None:
            device.task.cancel()
            await asyncio.gather(device.task, return_exceptions=True)
            device.task = None
        device.attempted.set()

    def _start(self, device: _Device) -> None:
        device.task = asyncio.create_task(self._run(device), name="matrix_owner_device")

    async def _access_token(self, device: _Device) -> str:
        record = device.record
        key = self._credentials_key()
        scope = f"matrix-owner-device:{record.homeserver}:{record.agent}:{record.owner}:{record.device_id}"
        if record.credential is not None:
            credential = decrypt_credentials_payload(record.credential.encode(), service=scope, key=key)
            return str(credential["access_token"])
        token = user_appservice_token(self._paths)
        if token is None or record.homeserver != self._homeserver:
            msg = "Matrix appservice token unavailable for this homeserver."
            raise OwnerDeviceError(msg)
        config = self._config
        name = (
            record.agent
            if config is None or record.agent not in config.agents
            else config.get_agent(record.agent).display_name
        )
        _, _, access_token = await login_appservice_credentials(
            self._homeserver,
            user_id=record.owner,
            token=token,
            runtime_paths=self._paths,
            device_id=record.device_id,
            device_display_name=f"{name} (acts as you)",
        )
        credential = encrypt_credentials_payload({"access_token": access_token}, service=scope, key=key).decode()
        device.save(record.model_copy(update={"credential": credential}))
        return access_token

    async def _run(self, device: _Device) -> None:
        backoff = 1
        try:
            while True:
                try:
                    if device.record.off:
                        _erase_crypto(device)
                        await self._logout(device)
                        break
                    if device.client is None:
                        device.client = await self._open(device)
                    client = device.client
                    if device.fingerprint is None:
                        await client.upload_identity()
                        device.fingerprint = client.fingerprint
                        device.error = False
                        device.attempted.set()
                    await client.sync_keys()
                    device.error = False
                    backoff = 1
                except OwnerDeviceRevoked:
                    device.save(device.record.model_copy(update={"off": True}))
                    break
                except Exception as exc:  # One failed device must not take down the runtime.
                    device.error = not device.record.off
                    device.attempted.set()
                    logger.debug("matrix_owner_device_unavailable", error_type=type(exc).__name__)
                    await asyncio.sleep(backoff)
                    backoff = min(60, backoff * 2)
        finally:
            device.attempted.set()
            if device.client is not None:
                device.client.begin_process_shutdown_transport_fence()
                for loan in device.loans:
                    loan.cancel()
                await device.client.close()
                device.client = None
                device.fingerprint = None
        _erase_crypto(device)
        (device.directory / _RECORD).unlink(missing_ok=True)
        fsync_directory_durable(device.directory)
        self._devices.pop(device.record.agent, None)
        release_file_lock(device.lock)

    async def _open(self, device: _Device) -> OwnerDeviceClient:
        record = device.record
        agent = current_entity_id(record.agent, self._paths)
        access_token = await self._access_token(device)
        store_dir = device.directory / _CRYPTO
        create_directory_durable(store_dir, mode=0o700)
        store = store_dir / "olm.db"
        fd = os.open(store, os.O_WRONLY | os.O_CREAT, 0o600)
        os.close(fd)
        pickle_key = hmac.new(self._credentials_key(), b"mindroom-owner-device\0" + record.device_id.encode(), "sha256")
        client = OwnerDeviceClient(
            self._homeserver,
            self._paths,
            owner=record.owner,
            agent=agent.full_id,
            device_id=record.device_id,
            store_path=store_dir,
            pickle_key=base64.urlsafe_b64encode(pickle_key.digest()).decode(),
        )
        try:
            client.restore_login(record.owner, record.device_id, access_token)
        except Exception:
            await client.close()
            raise
        return client

    async def _logout(self, device: _Device) -> None:
        access = await self._access_token(device)
        client = create_matrix_http_client(device.record.homeserver, self._paths, device.record.owner)
        client.same_origin_redirects_only = True
        client.access_token = access
        try:
            async with asyncio.timeout(10):
                response = await client.logout()
            if (
                isinstance(response, nio.ErrorResponse)
                and not response.soft_logout
                and response.status_code == "M_UNKNOWN_TOKEN"
            ):
                return
            check_device_response(response)
        finally:
            await client.close()
