"""Primary-only device sign-in and exclusive use of each requester's saved Matrix grant."""

from __future__ import annotations

import asyncio
import hashlib
import time
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, Literal
from weakref import WeakValueDictionary

import httpx
from aiohttp import ClientError

from mindroom.background_tasks import run_blocking_until_complete, run_coroutine_until_complete
from mindroom.constants import runtime_matrix_homeserver
from mindroom.credentials.manager import (
    CredentialsManager,
    CredentialsUnreadableError,
    decode_credentials_encryption_key,
)
from mindroom.matrix import account_oauth
from mindroom.matrix.account_oauth import (
    MatrixAccountChallenge,
    MatrixAccountError,
    MatrixAccountUnavailableError,
    MatrixGrant,
)
from mindroom.matrix.client_session import matrix_client_config
from mindroom.matrix.marked_client import MarkedMatrixClient
from mindroom.runtime_env_policy import CREDENTIALS_ENCRYPTION_KEY_ENV, SANDBOX_RUNTIME_ENV_BY_KEY
from mindroom.runtime_shutdown import close_at_process_shutdown
from mindroom.tls_trust import verifying_ssl_context

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable
    from pathlib import Path

    import nio
    from aiohttp import ClientResponse
    from nio.client.async_client import AsyncDataT

    from mindroom.constants import RuntimePaths

__all__ = ["MATRIX_LOGINS", "MatrixAccountStatus", "MatrixLoginReconnectError"]

_KEY_REASON = f"Matrix login requires a valid {CREDENTIALS_ENCRYPTION_KEY_ENV}."
_START_ERROR = "Could not start Matrix sign-in. Try again."
_LOGIN_ERROR = "Could not complete Matrix sign-in. Try again."
_RECONNECT = "Your saved Matrix login cannot be used. Reconnect your Matrix account in Connections."
_REVOKE_FAILED = (
    "Disconnected locally, but the homeserver login could not be revoked. Remove it from your Matrix devices."
)
_FAILURES = (httpx.HTTPError, httpx.InvalidURL, OSError, ValueError, RecursionError)


class MatrixLoginReconnectError(MatrixAccountError):
    """A saved grant failed; the caller must never masquerade instead."""

    def __init__(self) -> None:
        super().__init__(_RECONNECT)


class _LoginClient(MarkedMatrixClient):
    reject_redirects = True

    async def send(
        self,
        method: str,
        path: str,
        data: None | str | AsyncDataT = None,
        headers: dict[str, str] | None = None,
        trace_context: object = None,
        timeout: float | None = None,  # noqa: ASYNC109 - nio's request timeout parameter
    ) -> ClientResponse:
        # The first unescaped path character must separate it from the configured authority.
        if not path.startswith("/"):
            msg = "A Matrix request must go to the homeserver"
            raise ValueError(msg)
        response = await super().send(method, path, data, headers, trace_context, timeout)
        if response.status == 401:
            response.release()
            raise MatrixLoginReconnectError
        if 300 <= response.status < 400:
            response.release()
            msg = "The Matrix homeserver redirected a personal login request."
            raise ClientError(msg)
        return response


def _client(paths: RuntimePaths, grant: MatrixGrant, agent_user_id: str) -> _LoginClient:
    client = _LoginClient(
        grant.homeserver,
        grant.user_id,
        agent_user_id=agent_user_id,
        store_path=None,
        config=replace(matrix_client_config(), encryption_enabled=False),
        ssl=verifying_ssl_context(paths.process_env) if grant.homeserver.startswith("https:") else None,
    )
    client.user_id = grant.user_id
    client.device_id = grant.device_id
    client.access_token = grant.access_token
    return client


@dataclass(frozen=True, slots=True)
class MatrixAccountStatus:
    """The public projection of the signed-in person's Matrix login."""

    available: bool
    reason: str | None
    state: Literal["disconnected", "pending", "connected", "reconnect"]
    user_id: str | None = None
    challenge: MatrixAccountChallenge | None = None
    error: str | None = None


@dataclass(frozen=True, slots=True)
class _Owner:
    root: Path
    user_id: str

    @property
    def service(self) -> str:
        # Bind encrypted data to this user even if someone swaps files between two slots.
        return "matrix-account-" + hashlib.sha256(self.user_id.encode()).hexdigest()

    @property
    def directory(self) -> Path:
        return self.root / "matrix_account_logins"

    def exists(self) -> bool:
        try:
            (self.directory / f"{self.service}_credentials.json").lstat()
        except FileNotFoundError:
            return False
        except OSError:
            # An inaccessible record is not a reason to fall back to the appservice.
            return True
        return True


def _owner(paths: RuntimePaths, user_id: str) -> _Owner:
    return _Owner(paths.storage_root.resolve(), user_id)


def _key(paths: RuntimePaths) -> str:
    if paths.env_flag(SANDBOX_RUNTIME_ENV_BY_KEY["runner_mode"]):
        msg = "Matrix login is only available in the primary runtime."
        raise MatrixAccountUnavailableError(msg)
    key = paths.env_value(CREDENTIALS_ENCRYPTION_KEY_ENV, default="")
    try:
        decode_credentials_encryption_key(key)
    except ValueError:
        raise MatrixAccountUnavailableError(_KEY_REASON) from None
    return key


def _store(paths: RuntimePaths, owner: _Owner) -> CredentialsManager:
    return CredentialsManager(base_path=owner.directory, encryption_key=_key(paths))


def _load(paths: RuntimePaths, owner: _Owner) -> MatrixGrant | None:
    if not owner.exists():
        return None
    try:
        row = _store(paths, owner).read_saved_credentials(owner.service)
        grant = MatrixGrant.model_validate(row)
        grant.validate_endpoints()
    except (CredentialsUnreadableError, MatrixAccountError, *_FAILURES):
        raise MatrixLoginReconnectError from None
    if grant.user_id != owner.user_id:
        raise MatrixLoginReconnectError
    return grant


def _save(paths: RuntimePaths, owner: _Owner, grant: MatrixGrant) -> None:
    _store(paths, owner).save_credentials(owner.service, grant.model_dump(), replace_unreadable=True)


@dataclass(slots=True)
class _Login:
    ready: asyncio.Future[MatrixAccountStatus | None]
    can_publish: Callable[[], bool]
    task: asyncio.Task[None] = field(init=False)
    cancelled: asyncio.Event = field(default_factory=asyncio.Event)


class _MatrixLoginManager:
    """Run a single pending login and mutually exclusive grant operations for each person."""

    def __init__(self) -> None:
        self._active: dict[_Owner, _Login] = {}
        self._actions: WeakValueDictionary[_Owner, asyncio.Lock] = WeakValueDictionary()
        self._uses: WeakValueDictionary[_Owner, asyncio.Lock] = WeakValueDictionary()
        self._recent: dict[_Owner, tuple[str | None, str | None, float]] = {}

    @staticmethod
    def _home(paths: RuntimePaths) -> str:
        return runtime_matrix_homeserver(paths).rstrip("/")

    async def snapshot(self, paths: RuntimePaths, user_id: str) -> MatrixAccountStatus:
        """Read login availability and status without refreshing the saved tokens."""
        owner = _owner(paths, user_id)
        login = self._active.get(owner)
        if login is not None and login.can_publish() and login.ready.done() and (pending := login.ready.result()):
            return pending
        reason = None
        try:
            _key(paths)
            async with account_oauth.http_client(paths) as client:
                await account_oauth.discover(client, self._home(paths))
        except MatrixAccountUnavailableError as exc:
            reason = str(exc)
        except _FAILURES:
            reason = "Could not check Matrix login availability."
        grant = None
        state: Literal["disconnected", "connected", "reconnect"] = "disconnected"
        try:
            grant = await asyncio.to_thread(_load, paths, owner)
        except MatrixLoginReconnectError:
            state = "reconnect"
        if grant is not None:
            expired_without_refresh = (
                grant.refresh_token is None and grant.expires_at is not None and grant.expires_at <= time.time()
            )
            if grant.rejected or grant.homeserver != self._home(paths) or expired_without_refresh:
                state = "reconnect"
            else:
                state = "connected"
        error, recent_reason, deadline = self._recent.get(owner, (None, None, 0))
        if deadline > time.monotonic():
            reason = reason or recent_reason
        else:
            error = None
        return MatrixAccountStatus(
            reason is None,
            reason,
            state,
            user_id if state == "connected" else None,
            error=error,
        )

    async def has_saved(self, paths: RuntimePaths, user_id: str) -> bool:
        """Check for a saved slot even if its key is missing or the configured homeserver moved."""
        return await asyncio.to_thread(_owner(paths, user_id).exists)

    def _note(self, owner: _Owner, error: str, reason: str | None = None) -> None:
        now = time.monotonic()
        self._recent = {key: item for key, item in self._recent.items() if item[2] > now}
        self._recent[owner] = (error, reason, now + 300)

    async def start_login(
        self,
        paths: RuntimePaths,
        user_id: str,
        *,
        can_publish: Callable[[], bool],
    ) -> MatrixAccountStatus:
        """Start or restart a login without replacing the existing grant until verification succeeds."""
        owner = _owner(paths, user_id)
        async with self._actions.setdefault(owner, asyncio.Lock()):
            await self._cancel(owner)
            self._recent.pop(owner, None)
            if len(self._active) >= 16:
                self._note(owner, "Too many Matrix sign-ins are in progress. Try again shortly.")
                return await self.snapshot(paths, user_id)
            login = _Login(asyncio.get_running_loop().create_future(), can_publish)
            self._active[owner] = login
            login.task = asyncio.create_task(self._run_login(paths, owner, login))
            # A task cancelled before it first runs still has to settle its waiter and its slot.
            login.task.add_done_callback(partial(self._settled, owner, login))
            status = await asyncio.shield(login.ready)
            return status if status is not None else await self.snapshot(paths, user_id)

    def _settled(self, owner: _Owner, login: _Login, task: asyncio.Task[None]) -> None:
        if self._active.get(owner) is login:
            del self._active[owner]
        if not login.ready.done():
            login.ready.set_result(None)
        if not task.cancelled() and task.exception() is not None:
            self._note(owner, _LOGIN_ERROR)

    async def _run_login(self, paths: RuntimePaths, owner: _Owner, login: _Login) -> None:
        homeserver = self._home(paths)
        try:
            _key(paths)
            async with account_oauth.http_client(paths) as client:
                metadata = await account_oauth.discover(client, homeserver)
                pending = await account_oauth.start_device(client, metadata)
                if login.cancelled.is_set() or not login.can_publish():
                    return
                login.ready.set_result(MatrixAccountStatus(True, None, "pending", challenge=pending.challenge))
                grant = await account_oauth.poll(client, pending, login.cancelled, homeserver, owner.user_id)
                if grant is not None:
                    await self._accept(paths, owner, login, client, grant)
        except MatrixAccountError as exc:
            self._note(owner, str(exc), str(exc) if isinstance(exc, MatrixAccountUnavailableError) else None)
        except _FAILURES:
            self._note(owner, _LOGIN_ERROR if login.ready.done() else _START_ERROR)

    async def _accept(
        self,
        paths: RuntimePaths,
        owner: _Owner,
        login: _Login,
        client: httpx.AsyncClient,
        grant: MatrixGrant,
    ) -> None:
        saved = False
        try:
            if not await account_oauth.whoami_matches(client, grant):
                msg = f"Sign in as {owner.user_id}; the homeserver returned a different account or device."
                raise MatrixAccountError(msg)
            async with self._uses.setdefault(owner, asyncio.Lock()):
                if not login.cancelled.is_set() and login.can_publish():
                    previous = None
                    with suppress(MatrixLoginReconnectError):
                        previous = await asyncio.to_thread(_load, paths, owner)
                    if login.cancelled.is_set() or not login.can_publish():
                        return
                    await run_blocking_until_complete(_save, paths, owner, grant)
                    saved = True
                    if previous is not None and not await account_oauth.revoke(client, previous):
                        self._note(
                            owner,
                            "The new login is connected, but the previous Matrix login could not be revoked.",
                        )
        finally:
            if not saved and not await account_oauth.revoke(client, grant):
                self._note(owner, "The unused Matrix login could not be revoked. Remove it from your Matrix devices.")

    async def _cancel(self, owner: _Owner) -> bool:
        login = self._active.get(owner)
        if login is None or login.task.done():
            return False
        # Wake the poller or drain an accepted token response; do not abandon a grant it may need to revoke.
        login.cancelled.set()
        await asyncio.shield(asyncio.gather(login.task, return_exceptions=True))
        return True

    async def disconnect(
        self,
        paths: RuntimePaths,
        user_id: str,
        *,
        is_current: Callable[[], bool],
    ) -> MatrixAccountStatus:
        """Cancel an attempt or wait for tool calls, delete locally, then revoke remotely."""
        owner = _owner(paths, user_id)
        async with self._actions.setdefault(owner, asyncio.Lock()):
            self._recent.pop(owner, None)
            if not await self._cancel(owner):
                async with self._uses.setdefault(owner, asyncio.Lock()):
                    if is_current() and owner.exists():
                        await run_coroutine_until_complete(self._disconnect(paths, owner))
        return await self.snapshot(paths, user_id)

    async def _disconnect(self, paths: RuntimePaths, owner: _Owner) -> None:
        grant = None
        with suppress(MatrixLoginReconnectError):
            grant = await asyncio.to_thread(_load, paths, owner)
        # Deleting an unreadable record must not require its encryption key.
        store = await asyncio.to_thread(CredentialsManager, base_path=owner.directory)
        await asyncio.to_thread(store.delete_credentials, owner.service)
        if grant is not None:
            try:
                async with account_oauth.http_client(paths) as client:
                    if await account_oauth.revoke(client, grant):
                        return
            except _FAILURES:
                pass
        self._note(owner, _REVOKE_FAILED)

    @asynccontextmanager
    async def client(
        self,
        paths: RuntimePaths,
        user_id: str,
        agent_user_id: str,
    ) -> AsyncIterator[nio.AsyncClient | None]:
        """Borrow the saved login, or yield None only when there is no saved slot."""
        owner = _owner(paths, user_id)
        async with self._uses.setdefault(owner, asyncio.Lock()):
            grant = await asyncio.to_thread(_load, paths, owner)
            if grant is not None:
                if grant.rejected or grant.homeserver != self._home(paths):
                    raise MatrixLoginReconnectError
                if grant.expires_at is not None and grant.expires_at <= time.time() + 5:
                    if grant.refresh_token is None:
                        raise MatrixLoginReconnectError
                    grant = await run_coroutine_until_complete(self._refresh(paths, owner, grant))
                client = _client(paths, grant, agent_user_id)
                try:
                    yield client
                except MatrixLoginReconnectError:
                    with suppress(OSError, ValueError):
                        await run_blocking_until_complete(
                            _save,
                            paths,
                            owner,
                            grant.model_copy(update={"rejected": True}),
                        )
                    raise
                finally:
                    await client.close()
                return
        yield None

    async def _refresh(self, paths: RuntimePaths, owner: _Owner, grant: MatrixGrant) -> MatrixGrant:
        try:
            # A lost response (including a process crash) may have consumed the old token. Never replay it.
            await asyncio.to_thread(_save, paths, owner, grant.model_copy(update={"rejected": True}))
            async with account_oauth.http_client(paths) as client:
                renewed = await account_oauth.refresh(client, grant)
                saved = False
                try:
                    if not await account_oauth.whoami_matches(client, renewed):
                        raise MatrixLoginReconnectError
                    await asyncio.to_thread(_save, paths, owner, renewed)
                    saved = True
                finally:
                    if not saved:
                        await account_oauth.revoke(client, renewed)
        except _FAILURES:
            raise MatrixLoginReconnectError from None
        return renewed

    async def close_all(self) -> None:
        """Drain device login tasks before primary shutdown."""
        await asyncio.gather(*(self._cancel(owner) for owner in tuple(self._active)))
        self._recent.clear()


MATRIX_LOGINS = _MatrixLoginManager()
close_at_process_shutdown(MATRIX_LOGINS.close_all)
