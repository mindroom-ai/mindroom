"""Run personal and shared Codex device sign-in and publish only completed OAuth logins."""

from __future__ import annotations

import asyncio
import secrets
import time
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal

import httpx

from mindroom import __version__
from mindroom.config.models import valid_codex_connection
from mindroom.credentials.manager import get_runtime_credentials_manager
from mindroom.logging_config import get_logger
from mindroom.providers.login_notices import reset_disconnected_notice
from mindroom.providers.openai.codex_auth import (
    CODEX_AUTH_ISSUER,
    CODEX_CLIENT_ID,
    SHARED_CODEX_COOLDOWN_SCOPE,
    USER_CODEX_CONNECTIONS_DIR,
    CodexAuthError,
    codex_login_status,
    codex_oauth_json,
    codex_oauth_string,
    delete_codex_auth,
    exchange_codex_code,
    shared_codex_home,
    user_codex_cooldown_scope,
    user_codex_home,
    write_codex_auth,
)
from mindroom.providers.openai.codex_usage import retire_allowance_checks
from mindroom.providers.pipeline.fallback import clear_cooldowns_for_scope
from mindroom.runtime_shutdown import close_at_process_shutdown
from mindroom.tls_trust import verifying_ssl_context

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from mindroom.constants import RuntimePaths
    from mindroom.providers.openai.codex_auth import CodexLoginStatus

__all__ = ["CODEX_LOGINS", "CodexLoginChallenge", "CodexLoginUnavailableError"]

logger = get_logger(__name__)

_START_TIMEOUT = 30
_LOGIN_TTL = 15 * 60
_RESULT_TTL = 60
_MAX_ACTIVE_LOGINS = 16
_DEVICE_AUTH_URL = f"{CODEX_AUTH_ISSUER}/api/accounts/deviceauth"
_VERIFICATION_URL = f"{CODEX_AUTH_ISSUER}/codex/device"
_START_ERROR = "Could not start Codex sign-in. Try again."
_LOGIN_ERROR = "Codex sign-in did not complete. Try again."
type _Status = Literal["pending", "completed", "failed", "expired"]


@dataclass(frozen=True, slots=True)
class _LoginOwner:
    storage_root: Path
    user_id: str | None = None
    connection: str | None = None

    @property
    def codex_home(self) -> Path:
        return (
            shared_codex_home(self.storage_root)
            if self.user_id is None
            else user_codex_home(self.storage_root, self.user_id, self.connection)
        )


def _owner(runtime_paths: RuntimePaths, user_id: str | None = None, connection: str | None = None) -> _LoginOwner:
    return _LoginOwner(runtime_paths.storage_root.resolve(), user_id, connection)


def _stored_connections(default_home: Path) -> set[str]:
    try:
        return {
            path.name
            for path in (default_home / USER_CODEX_CONNECTIONS_DIR).iterdir()
            if valid_codex_connection(path.name)
        }
    except FileNotFoundError:
        return set()
    except OSError as error:
        logger.warning("codex_connection_discovery_failed", error_type=type(error).__name__)
        return set()


class CodexLoginUnavailableError(RuntimeError):
    """No device login challenge could be started."""


@dataclass(frozen=True, slots=True)
class CodexLoginChallenge:
    """The public fields of the owner's device login challenge."""

    login_id: str
    verification_url: str
    user_code: str = field(repr=False)
    expires_at: float
    status: _Status = "pending"
    error: str | None = None


@dataclass(slots=True)
class _Login:
    ready: asyncio.Future[CodexLoginChallenge | None]
    can_publish: Callable[[], bool] | None = None
    task: asyncio.Task[_Status] = field(init=False)
    saving: bool = False
    start_error: str = _START_ERROR

    def may_publish(self) -> bool:
        return self.can_publish is None or self.can_publish()


def _credentials_changed(owner: _LoginOwner, current_owner: str | None = None) -> None:
    retire_allowance_checks(owner.codex_home, current_owner)
    clear_cooldowns_for_scope(
        SHARED_CODEX_COOLDOWN_SCOPE
        if owner.user_id is None
        else user_codex_cooldown_scope(owner.user_id, owner.connection),
        keep_active_exhaustion=current_owner is not None,
    )
    if owner.user_id is not None:
        reset_disconnected_notice(owner.storage_root, owner.user_id, "codex", owner.connection)


def _http_client(paths: RuntimePaths) -> httpx.AsyncClient:
    headers = {"User-Agent": f"mindroom/{__version__}"}
    # httpcore mutates ALPN on the context, so this client needs its own.
    verify = verifying_ssl_context(paths.process_env, shared=False)
    return httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=10.0), headers=headers, verify=verify)


async def _poll(client: httpx.AsyncClient, device: dict[str, str], deadline: float, interval: int) -> tuple[str, str]:
    async with asyncio.timeout(max(0, deadline - time.monotonic())):
        while time.monotonic() < deadline:
            response = await client.post(f"{_DEVICE_AUTH_URL}/token", json=device)
            if response.status_code not in {403, 404}:
                grant = codex_oauth_json(response)
                code = codex_oauth_string(grant.get("authorization_code"))
                return code, codex_oauth_string(grant.get("code_verifier"))
            if (remaining := deadline - time.monotonic()) <= 0:
                break
            await asyncio.sleep(min(interval, remaining))
    raise TimeoutError


async def _run_login(owner: _LoginOwner, login: _Login, paths: RuntimePaths) -> _Status:
    try:
        client = _http_client(paths)
        try:
            async with asyncio.timeout(_START_TIMEOUT):
                response = await client.post(f"{_DEVICE_AUTH_URL}/usercode", json={"client_id": CODEX_CLIENT_ID})
            if response.status_code == 404:
                login.start_error = "Device code sign-in is not enabled on the OpenAI auth server."
                return "failed"
            body = codex_oauth_json(response)
            code = codex_oauth_string(body.get("user_code", body.get("usercode")))
            device = {"device_auth_id": codex_oauth_string(body.get("device_auth_id")), "user_code": code}
            delay = max(1, int(str(body.get("interval", 5))))
            deadline = time.monotonic() + _LOGIN_TTL
            challenge = CodexLoginChallenge(secrets.token_hex(16), _VERIFICATION_URL, code, time.time() + _LOGIN_TTL)
            login.ready.set_result(challenge)
            try:
                authorization_code, verifier = await _poll(client, device, deadline, delay)
            except TimeoutError:
                return "expired"
            payload = await exchange_codex_code(client, authorization_code, verifier)
        finally:
            # Cancellation can arrive while the transport is already closing.
            close = asyncio.create_task(client.aclose())
            try:
                await asyncio.shield(close)
            finally:
                await close
        # Cancellation must wait for the atomic write once publication begins.
        if not login.may_publish():
            return "failed"
        login.saving = True
        if owner.user_id is None:
            payload["mindroom_shared_login"] = True
        current_owner = await asyncio.to_thread(
            write_codex_auth,
            owner.codex_home,
            payload,
            credentials_manager=get_runtime_credentials_manager(paths),
            before_write=login.can_publish,
        )
        if current_owner is None:
            return "failed"
        _credentials_changed(owner, current_owner)
    except (httpx.HTTPError, CodexAuthError, OSError, ValueError, RecursionError):
        return "failed"
    return "completed"


class _CodexLoginManager:
    """Own one device sign-in per user or shared account in the primary runtime event loop."""

    def __init__(self) -> None:
        self._active: dict[_LoginOwner, _Login] = {}
        self._recent: dict[_LoginOwner, tuple[CodexLoginChallenge, float]] = {}

    def _challenge(self, owner: _LoginOwner) -> CodexLoginChallenge | None:
        if (login := self._active.get(owner)) is not None:
            return login.ready.result() if login.ready.done() and login.may_publish() else None
        if (recent := self._recent.get(owner)) is not None:
            result, deadline = recent
            if deadline > time.time():
                return result
            del self._recent[owner]
        return None

    async def known_connections(self, runtime_paths: RuntimePaths, user_id: str) -> set[str]:
        """Find slots with storage or an in-flight login, even if they left the configuration."""
        owner = _owner(runtime_paths, user_id)
        stored = await asyncio.to_thread(_stored_connections, owner.codex_home)
        return stored | {
            key.connection
            for key in self._active
            if key.user_id == user_id and key.storage_root == owner.storage_root and key.connection is not None
        }

    async def snapshot(
        self,
        runtime_paths: RuntimePaths,
        user_id: str,
        connection: str | None = None,
    ) -> tuple[CodexLoginStatus, CodexLoginChallenge | None]:
        """Read the user's credentials status and challenge."""
        return await self._snapshot(runtime_paths, _owner(runtime_paths, user_id, connection))

    async def shared_snapshot(self, runtime_paths: RuntimePaths) -> tuple[CodexLoginStatus, CodexLoginChallenge | None]:
        """Read the dashboard's shared credential status and challenge."""
        return await self._snapshot(runtime_paths, _owner(runtime_paths))

    async def _snapshot(
        self,
        runtime_paths: RuntimePaths,
        owner: _LoginOwner,
    ) -> tuple[CodexLoginStatus, CodexLoginChallenge | None]:
        home = owner.codex_home
        manager = get_runtime_credentials_manager(runtime_paths)
        while True:
            await self._cancel_revoked_login(owner)
            challenge = self._challenge(owner)
            status = await asyncio.to_thread(codex_login_status, codex_home=home, credentials_manager=manager)
            if await self._cancel_revoked_login(owner):
                continue
            if (login := self._active.get(owner)) is not None and login.saving:
                await asyncio.shield(login.task)
            elif challenge is self._challenge(owner):
                return status, challenge

    async def start_login(
        self,
        runtime_paths: RuntimePaths,
        user_id: str,
        connection: str | None = None,
        *,
        can_publish: Callable[[], bool] | None = None,
    ) -> CodexLoginChallenge:
        """Start or reuse a personal device sign-in."""
        owner = _owner(runtime_paths, user_id, connection)
        return await self._start_login(runtime_paths, owner, can_publish=can_publish)

    async def start_shared_login(
        self,
        runtime_paths: RuntimePaths,
        *,
        can_publish: Callable[[], bool] | None = None,
    ) -> CodexLoginChallenge:
        """Start or reuse the dashboard's shared device sign-in."""
        return await self._start_login(runtime_paths, _owner(runtime_paths), can_publish=can_publish)

    async def _start_login(
        self,
        runtime_paths: RuntimePaths,
        owner: _LoginOwner,
        *,
        can_publish: Callable[[], bool] | None = None,
    ) -> CodexLoginChallenge:
        await self._cancel_revoked_login(owner)
        login = self._active.get(owner)
        if login is None:
            if owner.user_id is not None and sum(key.user_id is not None for key in self._active) >= _MAX_ACTIVE_LOGINS:
                msg = "Too many Codex sign-ins are in progress. Try again shortly."
                raise CodexLoginUnavailableError(msg)
            now = time.time()
            self._recent = {key: item for key, item in self._recent.items() if item[1] > now}
            self._recent.pop(owner, None)
            login = _Login(asyncio.get_running_loop().create_future(), can_publish=can_publish)
            self._active[owner] = login
            login.task = asyncio.create_task(_run_login(owner, login, runtime_paths))
            login.task.add_done_callback(lambda task: self._settled(owner, task))
        challenge = await asyncio.shield(login.ready)
        if not login.may_publish():
            if self._active.get(owner) is login:
                await self._cancel_login(owner)
            challenge = None
        if challenge is None:
            raise CodexLoginUnavailableError(login.start_error)
        return challenge

    def _settled(self, owner: _LoginOwner, task: asyncio.Task[_Status]) -> None:
        login = self._active.pop(owner)
        if not login.ready.done():
            login.ready.set_result(None)
        if task.cancelled() or task.exception() is not None or not login.may_publish():
            return
        if (challenge := login.ready.result()) is not None:
            status = task.result()
            error = _LOGIN_ERROR if status == "failed" else None
            result = replace(challenge, status=status, error=error, user_code="", verification_url="")
            self._recent[owner] = (result, time.time() + _RESULT_TTL)

    async def cancel_login(self, runtime_paths: RuntimePaths, user_id: str, connection: str | None = None) -> None:
        """Cancel this user's pending sign-in without changing their existing login."""
        await self._cancel_login(_owner(runtime_paths, user_id, connection))

    async def cancel_shared_login(self, runtime_paths: RuntimePaths) -> None:
        """Cancel the shared sign-in, leaving the saved credentials alone."""
        await self._cancel_login(_owner(runtime_paths))

    async def _cancel_revoked_login(self, owner: _LoginOwner) -> bool:
        if (login := self._active.get(owner)) is None or login.may_publish():
            return False
        await self._cancel_login(owner)
        return True

    async def _cancel_login(self, owner: _LoginOwner) -> None:
        if (login := self._active.get(owner)) is not None:
            if not login.saving and not login.task.cancelling():
                login.task.cancel()
            await asyncio.shield(asyncio.gather(login.task, return_exceptions=True))
        self._recent.pop(owner, None)

    async def disconnect(self, runtime_paths: RuntimePaths, user_id: str, connection: str | None = None) -> bool:
        """Cancel device login and forget the stored login, if present."""
        return await self._disconnect(_owner(runtime_paths, user_id, connection))

    async def disconnect_shared(self, runtime_paths: RuntimePaths) -> bool:
        """Drain the shared device sign-in and forget only the dashboard's stored login."""
        return await self._disconnect(_owner(runtime_paths))

    async def _disconnect(self, owner: _LoginOwner) -> bool:
        await self._cancel_login(owner)
        deleted = await asyncio.to_thread(delete_codex_auth, owner.codex_home)
        _credentials_changed(owner)
        return deleted

    async def close_all(self) -> None:
        """Cancel every in-flight sign-in at primary process shutdown."""
        await asyncio.gather(*(self._cancel_login(owner) for owner in tuple(self._active)))
        self._recent.clear()


CODEX_LOGINS = _CodexLoginManager()
close_at_process_shutdown(CODEX_LOGINS.close_all)
