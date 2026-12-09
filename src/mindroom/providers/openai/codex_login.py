"""Run personal and shared Codex device sign-in and publish only completed OAuth logins."""

from __future__ import annotations

import asyncio
import secrets
import time
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal

import httpx

from mindroom import __version__
from mindroom.credentials.manager import get_runtime_credentials_manager
from mindroom.providers.login_notices import reset_disconnected_notice
from mindroom.providers.openai.codex_auth import (
    CODEX_AUTH_ISSUER,
    CODEX_CLIENT_ID,
    SHARED_CODEX_COOLDOWN_SCOPE,
    CodexAuthError,
    codex_login_status,
    codex_oauth_json,
    codex_oauth_string,
    delete_codex_auth,
    exchange_codex_code,
    shared_codex_home,
    user_codex_home,
    user_codex_scope_key,
    write_codex_auth,
)
from mindroom.providers.pipeline.fallback import clear_cooldowns_for_scope
from mindroom.runtime_shutdown import close_at_process_shutdown
from mindroom.tls_trust import verifying_ssl_context

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from mindroom.constants import RuntimePaths
    from mindroom.providers.openai.codex_auth import CodexLoginStatus

__all__ = ["CODEX_LOGINS", "CodexLoginChallenge", "CodexLoginUnavailableError"]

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
    scope: Literal["user", "shared"]
    user_id: str | None = None

    def __post_init__(self) -> None:
        if (self.scope == "user" and not (self.user_id or "").strip()) or (
            self.scope == "shared" and self.user_id is not None
        ):
            msg = "A user ID is required for personal Codex and forbidden for shared Codex."
            raise ValueError(msg)

    @property
    def codex_home(self) -> Path:
        return (
            shared_codex_home(self.storage_root)
            if self.user_id is None
            else user_codex_home(self.storage_root, self.user_id)
        )

    @property
    def cooldown_scope(self) -> str:
        return SHARED_CODEX_COOLDOWN_SCOPE if self.user_id is None else f":user:{user_codex_scope_key(self.user_id)}"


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


def _credentials_changed(owner: _LoginOwner) -> None:
    clear_cooldowns_for_scope(owner.cooldown_scope)
    if owner.user_id is not None:
        reset_disconnected_notice(owner.storage_root, owner.user_id, "codex")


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
            interval = body.get("interval", 5)
            if not isinstance(interval, int | str) or isinstance(interval, bool):
                return "failed"
            delay = max(1, int(interval))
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
        if owner.scope == "shared":
            payload["mindroom_shared_login"] = True
        written = await asyncio.to_thread(
            write_codex_auth,
            owner.codex_home,
            payload,
            credentials_manager=get_runtime_credentials_manager(paths),
            before_write=login.can_publish,
        )
        if written:
            _credentials_changed(owner)
    except (httpx.HTTPError, CodexAuthError, OSError, ValueError, RecursionError):
        return "failed"
    return "completed" if written else "failed"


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

    async def snapshot(
        self,
        runtime_paths: RuntimePaths,
        user_id: str,
    ) -> tuple[CodexLoginStatus, CodexLoginChallenge | None]:
        """Read the user's credentials status and challenge."""
        return await self._snapshot(runtime_paths, _LoginOwner(runtime_paths.storage_root.resolve(), "user", user_id))

    async def shared_snapshot(self, runtime_paths: RuntimePaths) -> tuple[CodexLoginStatus, CodexLoginChallenge | None]:
        """Read the dashboard's shared credential status and challenge."""
        return await self._snapshot(runtime_paths, _LoginOwner(runtime_paths.storage_root.resolve(), "shared"))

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

    async def start_login(self, runtime_paths: RuntimePaths, user_id: str) -> CodexLoginChallenge:
        """Start or reuse a personal device sign-in."""
        return await self._start_login(
            runtime_paths,
            _LoginOwner(runtime_paths.storage_root.resolve(), "user", user_id),
        )

    async def start_shared_login(
        self,
        runtime_paths: RuntimePaths,
        *,
        can_publish: Callable[[], bool] | None = None,
    ) -> CodexLoginChallenge:
        """Start or reuse the dashboard's shared device sign-in."""
        return await self._start_login(
            runtime_paths,
            _LoginOwner(runtime_paths.storage_root.resolve(), "shared"),
            can_publish=can_publish,
        )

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
            if owner.scope == "user" and sum(key.scope == "user" for key in self._active) >= _MAX_ACTIVE_LOGINS:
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

    async def cancel_login(self, runtime_paths: RuntimePaths, user_id: str) -> None:
        """Cancel this user's pending sign-in without changing their existing login."""
        await self._cancel_login(_LoginOwner(runtime_paths.storage_root.resolve(), "user", user_id))

    async def cancel_shared_login(self, runtime_paths: RuntimePaths) -> None:
        """Cancel the shared sign-in, leaving the saved credentials alone."""
        await self._cancel_login(_LoginOwner(runtime_paths.storage_root.resolve(), "shared"))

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

    async def disconnect(self, runtime_paths: RuntimePaths, user_id: str) -> bool:
        """Cancel device login and forget the stored login, if present."""
        return await self._disconnect(_LoginOwner(runtime_paths.storage_root.resolve(), "user", user_id))

    async def disconnect_shared(self, runtime_paths: RuntimePaths) -> bool:
        """Drain the shared device sign-in and forget only the dashboard's stored login."""
        return await self._disconnect(_LoginOwner(runtime_paths.storage_root.resolve(), "shared"))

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
