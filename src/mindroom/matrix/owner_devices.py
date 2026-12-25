"""Primary-only Matrix owner devices with durable device records."""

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
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

from cryptography.exceptions import InvalidTag
from nio import EncryptionError, LogoutError
from pydantic import BaseModel, Field

from mindroom.background_tasks import (
    SupervisedLoop,
    create_background_task,
    run_blocking_until_complete,
    run_coroutine_until_complete,
)
from mindroom.config.resolution import resolve_agent
from mindroom.constants import runtime_matrix_homeserver
from mindroom.credentials.manager import (
    decode_credentials_encryption_key,
    decrypt_credentials_payload,
    encrypt_credentials_payload,
)
from mindroom.durable_write import create_directory_durable, fsync_directory_durable, write_json_file_durable
from mindroom.entity_resolution import current_entity_id
from mindroom.logging_config import get_logger
from mindroom.matrix.appservice import login_appservice_credentials
from mindroom.matrix.client_session import create_matrix_http_client, single_attempt_transport
from mindroom.matrix.owner_device_client import OwnerDeviceClient, OwnerDeviceRevoked, check_device_response
from mindroom.matrix.user_masquerade import user_appservice_token
from mindroom.runtime_env_policy import CREDENTIALS_ENCRYPTION_KEY_ENV

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths

__all__ = ["OwnerDeviceError", "OwnerDeviceStatus", "OwnerDevices", "get_owner_devices"]

logger = get_logger(__name__)

_RECORD = "device.json"
_CRYPTO = "crypto"
_IMPORT_PREFIX = "import-"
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
    device_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    homeserver: str
    credential: str | None = Field(default=None, repr=False)

    @property
    def credential_scope(self) -> str:
        return f"matrix-owner-device:{self.homeserver}:{self.agent}:{self.owner}:{self.device_id}"


@dataclass(slots=True)
class _Device:
    directory: Path
    record: _Record
    loop: SupervisedLoop = field(init=False)
    attempted: asyncio.Event = field(default_factory=asyncio.Event)
    client: OwnerDeviceClient | None = None
    ready: bool = False
    borrow_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    failure_reason: str | None = None

    def matches(self, owner: str | None, homeserver: str) -> bool:
        return self.record.owner == owner and self.record.homeserver == homeserver

    def save(self, record: _Record) -> None:
        write_json_file_durable(self.directory / _RECORD, record.model_dump(), strict_atomic_replace=True)
        self.record = record


def _directory_name(agent: str) -> str:
    return hashlib.sha256(agent.encode()).hexdigest()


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

    def _credentials_key(self) -> bytes:
        return decode_credentials_encryption_key(self._paths.process_env.get(CREDENTIALS_ENCRYPTION_KEY_ENV, ""))

    def _allowed_reason(self, agent: str, owner: str | None, *, check_secrets: bool = True) -> str | None:
        config = self._config
        if config is None:
            return "The Matrix device service is not running."
        if not self.owns(agent, owner) or agent not in config.agents:
            return "Only the personal agent's owner can use its Matrix device."
        if not config.matrix_user.encrypted_rooms:
            return "Encrypted rooms for matrix_user are disabled in this deployment."
        if "matrix_user" not in resolve_agent(config, agent).tools.tool_names:
            return "This agent does not have matrix_user."
        return self._prerequisite_reason() if check_secrets else None

    def _prerequisite_reason(self) -> str | None:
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

    def owns(self, agent: str, owner: str | None) -> bool:
        """Check exact personal ownership, independently of deployment enablement or administrative rights."""
        instance = self._config.personal_agent_instance(agent) if self._config is not None else None
        return instance is not None and instance.user_id == owner

    def status(self, agent: str) -> OwnerDeviceStatus:
        """Return only public information about this agent's device."""
        instance = self._config.personal_agent_instance(agent) if self._config is not None else None
        owner = instance.user_id if instance is not None else None
        reason = self._allowed_reason(agent, owner)
        device = self._devices.get(agent)
        if reason or device is None or not device.matches(owner, self._homeserver):
            return OwnerDeviceStatus(reason is None, reason, "off")
        if not device.ready or device.client is None or device.failure_reason:
            return OwnerDeviceStatus(True, device.failure_reason or "The Matrix device is not ready.", "error")
        return OwnerDeviceStatus(True, None, "on", device.record.device_id, device.client.fingerprint)

    async def sync(self, config: Config) -> None:
        """Publish current eligibility and reconcile devices without waiting for a call or the homeserver."""
        self._config = config
        _bound[self._paths.storage_root] = self
        try:
            for directory in self._root.iterdir():
                if directory.is_dir() and not directory.is_symlink():
                    self._restore(directory)
        except FileNotFoundError:
            pass
        except OSError:
            logger.warning("matrix_owner_device_scan_failed")
        for device in self._devices.values():
            agent, owner = device.record.agent, device.record.owner
            reason = self._allowed_reason(agent, owner, check_secrets=False)
            if reason or not device.matches(owner, self._homeserver):
                self._schedule_removal(device)
            elif not device.borrow_lock.locked():
                device.loop.start()

    def _restore(self, directory: Path) -> None:
        try:
            if self._discard_orphan(directory):
                return
            record = _Record.model_validate_json((directory / _RECORD).read_bytes())
            if directory.name == _directory_name(record.agent) and record.agent not in self._devices:
                for export in directory.glob(f"{_IMPORT_PREFIX}*.keys"):
                    export.unlink(missing_ok=True)
                self._register(directory, record)
        except (OSError, ValueError):
            logger.warning("matrix_owner_device_restore_failed")

    def _delete_directory(self, directory: Path) -> None:
        shutil.rmtree(directory)
        fsync_directory_durable(self._root)

    def _discard_orphan(self, directory: Path) -> bool:
        try:
            (directory / _RECORD).lstat()
        except FileNotFoundError:
            if directory.is_dir():
                self._delete_directory(directory)
                return True
        return False

    def _register(self, directory: Path, record: _Record) -> _Device:
        device = _Device(directory, record)
        device.loop = SupervisedLoop("matrix_owner_device", partial(self._run, device))
        self._devices[record.agent] = device
        return device

    async def turn_on(self, agent: str, owner: str) -> OwnerDeviceStatus:
        """Persist a chosen ID before login, then wait for the first keys upload attempt."""
        if reason := self._allowed_reason(agent, owner):
            raise OwnerDeviceError(reason)
        device = self._devices.get(agent)
        if device is not None and not device.matches(owner, self._homeserver):
            msg = "The device is not ready; MindRoom will retry in the background."
            raise OwnerDeviceError(msg)
        if device is None:
            directory = self._root / _directory_name(agent)
            self._discard_orphan(directory)
            create_directory_durable(self._root, mode=0o700)
            create_directory_durable(directory, mode=0o700)
            if (directory / _RECORD).exists():
                msg = "The Matrix device store is unavailable."
                raise OwnerDeviceError(msg)
            record = _Record(agent=agent, owner=owner, device_id=uuid4().hex, homeserver=self._homeserver)
            write_json_file_durable(directory / _RECORD, record.model_dump(), strict_atomic_replace=True)
            device = self._register(directory, record)
            device.loop.start()
        try:
            async with asyncio.timeout(20):
                await device.attempted.wait()
        except TimeoutError:
            pass
        status = self.status(agent)
        if status.state != "on" or not self.owns(agent, owner):
            msg = status.reason or "The device is not ready; MindRoom will retry in the background."
            raise OwnerDeviceError(msg)
        return status

    async def turn_off(self, agent: str, owner: str) -> OwnerDeviceStatus:
        """Wait for active use, erase keys, and try signing the device out once."""
        if not self.owns(agent, owner):
            msg = "Only the personal agent's owner can turn off its device."
            raise OwnerDeviceError(msg)
        device = self._devices.get(agent)
        if device is None:
            self._discard_orphan(self._root / _directory_name(agent))
        elif device.record.owner == owner:
            await run_coroutine_until_complete(self._remove(device))
        return self.status(agent)

    def _schedule_removal(self, device: _Device) -> None:
        create_background_task(self._remove_in_background(device), name="remove_matrix_owner_device")

    async def _remove_in_background(self, device: _Device) -> None:
        try:
            await self._remove(device)
        except Exception:
            logger.warning("matrix_owner_device_removal_failed")

    async def _remove(self, device: _Device) -> None:
        async with device.borrow_lock:
            agent = device.record.agent
            if self._devices.get(agent) is not device:
                return
            await self._stop(device)
            (device.directory / _RECORD).unlink()
            self._devices.pop(agent, None)
            fsync_directory_durable(device.directory)
            self._delete_directory(device.directory)
            try:
                async with asyncio.timeout(10):
                    await self._logout(device.record)
            except Exception:
                msg = "The keys are deleted, but the homeserver didn't sign the device out. Remove it in your Matrix client."
                raise OwnerDeviceError(msg) from None

    async def import_keys(self, agent: str, owner: str, file_text: str, passphrase: str) -> int:
        """Import keys for the signed-in owner and report the number read from the export."""
        async with self.client(agent, owner) as client:
            if client is None:
                msg = self._allowed_reason(agent, owner) or "Turn on the Matrix device before importing keys."
                raise OwnerDeviceError(msg)
            directory = self._devices[agent].directory
            try:
                with NamedTemporaryFile(
                    dir=directory,
                    prefix=_IMPORT_PREFIX,
                    suffix=".keys",
                    delete_on_close=False,
                ) as export:
                    await run_blocking_until_complete(export.write, file_text.encode())
                    export.close()
                    return await run_coroutine_until_complete(client.import_keys(export.name, passphrase))
            except EncryptionError:
                msg = "Could not read the Matrix key export. Check the file and passphrase."
                raise OwnerDeviceError(msg) from None

    @asynccontextmanager
    async def client(self, agent: str, owner: str) -> AsyncIterator[OwnerDeviceClient | None]:
        """Lend the currently eligible device for the duration of a call."""
        device = self._devices.get(agent)
        if device is None or not device.matches(owner, self._homeserver) or self._allowed_reason(agent, owner):
            yield None
            return
        async with device.borrow_lock:
            client = device.client
            if not device.ready or self._allowed_reason(agent, owner):
                client = None
            try:
                yield client
            finally:
                if client is not None:
                    client.rooms.clear()

    async def close(self) -> None:
        """Unpublish the service and close its clients without deleting enabled devices."""
        if get_owner_devices(self._paths) is self:
            del _bound[self._paths.storage_root]
        self._config = None
        devices = tuple(self._devices.values())
        self._devices.clear()
        for device in devices:
            async with device.borrow_lock:
                await self._stop(device)

    async def _stop(self, device: _Device) -> None:
        device.ready = False
        await device.loop.stop()
        if device.client is not None:
            await device.client.close()
            device.client = None
        device.attempted.set()

    def _saved_token(self, record: _Record) -> str:
        if record.credential is None:
            msg = "No access token was saved for the Matrix device."
            raise OwnerDeviceError(msg)
        try:
            credential = decrypt_credentials_payload(
                record.credential.encode(),
                service=record.credential_scope,
                key=self._credentials_key(),
            )
            return str(credential["access_token"])
        except (InvalidTag, KeyError, ValueError):
            msg = "The saved Matrix device cannot be opened with the current credential encryption key."
            raise OwnerDeviceError(msg) from None

    async def _access_token(self, device: _Device) -> str:
        record = device.record
        if record.credential is not None:
            return self._saved_token(record)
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
        credential = encrypt_credentials_payload(
            {"access_token": access_token},
            service=record.credential_scope,
            key=self._credentials_key(),
        ).decode()
        device.save(record.model_copy(update={"credential": credential}))
        return access_token

    async def _run(self, device: _Device) -> None:
        try:
            if device.client is None:
                device.client = await self._open(device)
            if not device.ready:
                await device.client.upload_identity()
                device.failure_reason = None
                device.ready = True
                device.attempted.set()
            while True:
                await device.client.sync_keys()
                device.failure_reason = None
        except OwnerDeviceRevoked:
            device.ready = False
            device.attempted.set()
            self._schedule_removal(device)
            # Removal stops this loop from another task, once it can take the borrow lock.
            await asyncio.Future()
        except Exception as exc:
            device.failure_reason = str(exc) if isinstance(exc, OwnerDeviceError) else "The Matrix device is not ready."
            logger.warning("matrix_owner_device_sync_failed", agent=device.record.agent, error_type=type(exc).__name__)
        finally:
            device.attempted.set()

    async def _open(self, device: _Device) -> OwnerDeviceClient:
        if reason := self._prerequisite_reason():
            raise OwnerDeviceError(reason)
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

    async def _logout(self, record: _Record) -> None:
        access = self._saved_token(record)
        client = create_matrix_http_client(record.homeserver, self._paths, record.owner)
        client.same_origin_redirects_only = True
        client.access_token = access
        try:
            with single_attempt_transport():
                response = await client.logout()
            if not isinstance(response, LogoutError) or response.status_code != "M_UNKNOWN_TOKEN":
                check_device_response(response)
        finally:
            await client.close()
