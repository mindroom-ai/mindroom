"""Run Codex device sign-in in disposable CLI homes, publishing only completed OAuth logins."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import signal
import tempfile
import time
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlsplit

from mindroom import __version__
from mindroom.credentials.manager import get_runtime_credentials_manager
from mindroom.providers.login_notices import reset_disconnected_notice
from mindroom.providers.openai.codex_auth import (
    CodexAuthError,
    codex_login_status,
    delete_codex_auth,
    read_codex_auth,
    user_codex_home,
    user_codex_scope_key,
    write_codex_auth,
)
from mindroom.providers.pipeline.fallback import clear_cooldowns_for_scope
from mindroom.runtime_shutdown import close_at_process_shutdown

if TYPE_CHECKING:
    from asyncio.subprocess import Process
    from collections.abc import AsyncIterator

    from mindroom.constants import RuntimePaths
    from mindroom.providers.openai.codex_auth import CodexLoginStatus

__all__ = ["CODEX_LOGINS", "CodexLoginChallenge", "CodexLoginManager", "CodexLoginUnavailableError"]

_LOGIN_TTL = 15 * 60
_RESULT_TTL = 60
_MAX_ACTIVE_LOGINS = 16
_START_ERROR = "Could not start Codex sign-in. Check that the server has a Codex CLI with device login support."
_LOGIN_ERROR = "Codex sign-in did not complete. Try again."
_CA_ENV = ("SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE")
_PROXY_ENV = ("HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "no_proxy")
type _Status = Literal["pending", "completed", "failed", "expired"]
type _Owner = tuple[Path, str]


class CodexLoginUnavailableError(RuntimeError):
    """No device login challenge could be started."""


@dataclass(frozen=True, slots=True)
class CodexLoginChallenge:
    """The device login state visible only to its owner in Connections."""

    login_id: str
    verification_url: str
    user_code: str = field(repr=False)
    expires_at: float
    status: _Status = "pending"
    error: str | None = None


@dataclass(slots=True)
class _Login:
    ready: asyncio.Future[CodexLoginChallenge | None]
    task: asyncio.Task[CodexLoginChallenge | None] = field(init=False)
    saving: bool = False


def _credentials_changed(owner: _Owner) -> None:
    clear_cooldowns_for_scope(f":user:{user_codex_scope_key(owner[1])}")
    reset_disconnected_notice(*owner, "codex")


def _write_rpc(process: Process, method: str, request_id: int | None = None, **params: object) -> None:
    assert process.stdin is not None
    rpc: dict[str, object] = {"method": method}
    if request_id is not None:
        rpc["id"] = request_id
    if params:
        rpc["params"] = params
    process.stdin.write(json.dumps(rpc).encode() + b"\n")


async def _read_rpc(process: Process) -> dict[str, Any]:
    assert process.stdout is not None
    line = await process.stdout.readline()
    message = json.loads(line)
    if not isinstance(message, dict):
        raise TypeError(_LOGIN_ERROR)
    return message


async def _result(process: Process, request_id: int) -> dict[str, Any]:
    while (message := await _read_rpc(process)).get("id") != request_id:
        pass
    if not isinstance(result := message.get("result"), dict):
        raise TypeError(_START_ERROR)
    return result


async def _start_challenge(process: Process) -> CodexLoginChallenge:
    _write_rpc(
        process,
        "initialize",
        1,
        clientInfo={"name": "mindroom", "version": __version__},
        capabilities={"experimentalApi": True},
    )
    await _result(process, 1)
    _write_rpc(process, "initialized")
    _write_rpc(process, "account/login/start", 2, type="chatgptDeviceCode")
    result = await _result(process, 2)
    login_id, url, code = (result.get(key) for key in ("loginId", "verificationUrl", "userCode"))
    if not all(isinstance(value, str) and value.strip() for value in (login_id, url, code)):
        raise ValueError(_START_ERROR)
    parsed = urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username is not None:
        raise ValueError(_START_ERROR)
    return CodexLoginChallenge(login_id, url, code, time.time() + _LOGIN_TTL)


async def _wait_for_login(process: Process, challenge: CodexLoginChallenge) -> None:
    try:
        async with asyncio.timeout(_LOGIN_TTL):
            while True:
                message = await _read_rpc(process)
                params = message.get("params")
                if (
                    message.get("method") == "account/login/completed"
                    and isinstance(params, dict)
                    and params.get("loginId") == challenge.login_id
                ):
                    if params.get("success") is not True:
                        raise ValueError(_LOGIN_ERROR)
                    return
    except (TimeoutError, asyncio.CancelledError):
        with suppress(OSError):
            _write_rpc(process, "account/login/cancel", 3, loginId=challenge.login_id)
        raise


@asynccontextmanager
async def _app_server(cli: str) -> AsyncIterator[tuple[Process, Path]]:
    with tempfile.TemporaryDirectory(prefix="mindroom-codex-login-") as directory:
        scratch = Path(directory).resolve()
        cli_env = {name: os.environ[name] for name in (*_CA_ENV, *_PROXY_ENV) if name in os.environ}
        cli_env.update(PATH=os.environ.get("PATH", os.defpath), HOME=str(scratch), CODEX_HOME=str(scratch))
        spawn = asyncio.create_task(
            asyncio.create_subprocess_exec(
                cli,
                "app-server",
                "--listen",
                "stdio://",
                "-c",
                'cli_auth_credentials_store="file"',
                cwd=scratch,
                env=cli_env,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
                start_new_session=True,
            ),
        )
        try:
            process = await asyncio.shield(spawn)
            yield process, scratch
        finally:
            # Own the process even if cancellation arrived while Python was spawning it.
            if not spawn.done():
                await spawn
            if not spawn.cancelled() and spawn.exception() is None:
                process = spawn.result()
                with suppress(ProcessLookupError, PermissionError):
                    os.killpg(process.pid, signal.SIGKILL)
                await process.communicate()


async def _run_login(cli: str, owner: _Owner, login: _Login, runtime_paths: RuntimePaths) -> CodexLoginChallenge | None:
    challenge = None
    try:
        async with _app_server(cli) as (process, scratch):
            async with asyncio.timeout(30):
                challenge = await _start_challenge(process)
            login.ready.set_result(challenge)
            await _wait_for_login(process, challenge)
            # Once success is confirmed, disconnect must wait for the atomic write before deleting it.
            login.saving = True
            auth, _tokens = await asyncio.to_thread(read_codex_auth, scratch / "auth.json")
        # Reap the process and wipe scratch before waiting on any refresh of the permanent login.
        await asyncio.to_thread(
            write_codex_auth,
            user_codex_home(*owner),
            auth,
            credentials_manager=get_runtime_credentials_manager(runtime_paths),
        )
        _credentials_changed(owner)
    except TimeoutError:
        status, error = "expired", None
    except (CodexAuthError, OSError, TypeError, ValueError, RecursionError):
        status, error = "failed", _LOGIN_ERROR
    else:
        status, error = "completed", None
    return replace(challenge, status=status, error=error, user_code="", verification_url="") if challenge else None


class CodexLoginManager:
    """Own at most one app-server per user in the primary runtime event loop."""

    def __init__(self) -> None:
        self._active: dict[_Owner, _Login] = {}
        self._recent: dict[_Owner, tuple[CodexLoginChallenge, float]] = {}

    @staticmethod
    def cli_available() -> bool:
        """Check whether the server can launch Codex."""
        return shutil.which("codex") is not None

    def _challenge(self, owner: _Owner) -> CodexLoginChallenge | None:
        if (login := self._active.get(owner)) is not None:
            return login.ready.result() if login.ready.done() else None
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
        """Read credentials and challenge from the same side of a device-login publication."""
        owner = (runtime_paths.storage_root.resolve(), user_id)
        home = user_codex_home(*owner)
        credentials_manager = get_runtime_credentials_manager(runtime_paths)
        while True:
            challenge = self._challenge(owner)
            status = await asyncio.to_thread(
                codex_login_status,
                codex_home=home,
                credentials_manager=credentials_manager,
            )
            if (login := self._active.get(owner)) is not None and login.saving:
                await asyncio.shield(login.task)
            elif challenge is self._challenge(owner):
                return status, challenge

    async def start_login(self, runtime_paths: RuntimePaths, user_id: str) -> CodexLoginChallenge:
        """Return the pending challenge, starting a new helper if necessary."""
        owner = (runtime_paths.storage_root.resolve(), user_id)
        login = self._active.get(owner)
        if login is None:
            if (cli := shutil.which("codex")) is None:
                msg = "The Codex CLI is not installed on this server."
                raise CodexLoginUnavailableError(msg)
            if len(self._active) >= _MAX_ACTIVE_LOGINS:
                msg = "Too many Codex sign-ins are in progress. Try again shortly."
                raise CodexLoginUnavailableError(msg)
            now = time.time()
            self._recent = {key: item for key, item in self._recent.items() if item[1] > now}
            self._recent.pop(owner, None)
            login = _Login(asyncio.get_running_loop().create_future())
            self._active[owner] = login
            login.task = asyncio.create_task(_run_login(str(Path(cli).resolve()), owner, login, runtime_paths))
            login.task.add_done_callback(lambda task: self._settled(owner, task))
        if (challenge := await asyncio.shield(login.ready)) is None:
            raise CodexLoginUnavailableError(_START_ERROR)
        return challenge

    def _settled(self, owner: _Owner, task: asyncio.Task[CodexLoginChallenge | None]) -> None:
        login = self._active.pop(owner)
        if not login.ready.done():
            login.ready.set_result(None)
        if not task.cancelled() and task.exception() is None and (result := task.result()) is not None:
            self._recent[owner] = (result, time.time() + _RESULT_TTL)

    async def cancel_login(self, runtime_paths: RuntimePaths, user_id: str) -> None:
        """Cancel and reap this user's helper without changing their existing login."""
        await self._cancel_login((runtime_paths.storage_root.resolve(), user_id))

    async def _cancel_login(self, owner: _Owner) -> None:
        if (login := self._active.get(owner)) is not None:
            if not login.saving and not login.task.cancelling():
                login.task.cancel()
            await asyncio.shield(asyncio.gather(login.task, return_exceptions=True))
        self._recent.pop(owner, None)

    async def disconnect(self, runtime_paths: RuntimePaths, user_id: str) -> bool:
        """Cancel device login and forget the stored login, if present."""
        owner = (runtime_paths.storage_root.resolve(), user_id)
        await self._cancel_login(owner)
        deleted = await asyncio.to_thread(
            delete_codex_auth,
            user_codex_home(*owner),
            credentials_manager=get_runtime_credentials_manager(runtime_paths),
        )
        _credentials_changed(owner)
        return deleted

    async def close_all(self) -> None:
        """Reap every in-flight helper at primary process shutdown."""
        await asyncio.gather(*(self._cancel_login(owner) for owner in tuple(self._active)))
        self._recent.clear()


CODEX_LOGINS = CodexLoginManager()
close_at_process_shutdown(CODEX_LOGINS.close_all)
