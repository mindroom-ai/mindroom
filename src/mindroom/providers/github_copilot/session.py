"""Own each Copilot CLI process and isolate it before sending any MindRoom prompt."""

from __future__ import annotations

import asyncio
import os
import re
import shutil
from contextlib import suppress
from contextvars import Context
from dataclasses import dataclass, field
from time import monotonic
from typing import TYPE_CHECKING
from uuid import uuid4

from copilot import CopilotClient, JsonRpcError, ModelPolicyState, RuntimeConnection

from mindroom.background_tasks import create_background_task, wait_for_background_tasks
from mindroom.llm.errors import AuthenticationFailed, InvalidRequest, ProviderError, ProviderUnavailable
from mindroom.logging_config import get_logger
from mindroom.path_confinement import open_directory_within_root
from mindroom.providers.github_copilot.options import isolated_options, verify_isolation
from mindroom.providers.github_copilot.tool_naming import tool_names
from mindroom.runtime_shutdown import close_at_process_shutdown

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from copilot import CopilotSession, SessionEvent
    from copilot._jsonrpc import JsonRpcClient

    from mindroom.llm.provider import ToolSpec
    from mindroom.providers.github_copilot.settings import GitHubCopilotEffort
    from mindroom.providers.session_prompt import Answer

__all__ = ["SESSIONS", "LiveSession"]

logger = get_logger(__name__)
_MAX_PROCESSES = 8
_IDLE_SECONDS = 5 * 60.0
_PARKED_SECONDS = 30 * 60.0
_SWEEP_SECONDS = 60.0
_READY_SECONDS = 30.0
_DELETE_SECONDS = 5.0
_STOP_SECONDS = 15.0
# fmt: off
_COMMON_ENV = frozenset((
    "PATH", "HOME", "USERPROFILE", "TMPDIR", "TEMP", "TMP", "LANG", "XDG_CACHE_HOME",
    "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "NODE_EXTRA_CA_CERTS",
    "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "no_proxy",
))
_LOGIN_ENV = frozenset((
    "USER", "LOGNAME", "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_RUNTIME_DIR",
    "DBUS_SESSION_BUS_ADDRESS", "GNOME_KEYRING_CONTROL", "DISPLAY",
))
# fmt: on
_AUTH_HINT = "Run `copilot login` as the user running MindRoom, or supply `COPILOT_GITHUB_TOKEN` or `api_key`."
_GH_HINT = " A `gh` CLI login may lack the required Copilot token scope or account entitlement."


@dataclass(frozen=True, slots=True)
class _LaunchOptions:
    provider: str
    storage_root: Path
    model: str
    api_key: str | None = field(repr=False)
    cli_path: str | None
    reasoning_effort: GitHubCopilotEffort | None


@dataclass(slots=True)
class _Runtime:
    client: CopilotClient
    scratch: Path
    provider: str
    queue: asyncio.Queue[SessionEvent | Exception] = field(default_factory=asyncio.Queue)
    rpc: JsonRpcClient | None = None
    session_id: str | None = None
    session: CopilotSession | None = None
    closing: bool = False

    @property
    def disconnected(self) -> bool:
        """Read the transport's close latch even before its callback reaches the event loop."""
        return self.rpc is not None and self.rpc._transport_closed

    def watch_close(self) -> None:
        """Chain the SDK's stdio close callback; it can run on the reader or writer thread."""
        rpc = self.client._client
        # The SDK installs a client before start() completes, even if EOF arrives in that instant.
        assert rpc is not None
        self.rpc = rpc
        loop = asyncio.get_running_loop()
        sdk_close = rpc.on_close

        reported = False

        def report() -> None:
            nonlocal reported
            if not self.closing and not reported:
                reported = True
                msg = "GitHub Copilot disconnected unexpectedly."
                self.queue.put_nowait(ProviderUnavailable(msg, provider=self.provider))

        def on_close() -> None:
            with suppress(RuntimeError):  # The SDK reader can finish after the loop closed.
                loop.call_soon_threadsafe(report)
            if sdk_close is not None:
                sdk_close()

        rpc.on_close = on_close
        if self.disconnected:
            report()

    async def close(self) -> None:
        """Delete persisted state while the owning connection still exists, then stop it."""
        self.closing = True
        try:
            # delete_session can start a new process if no transport is installed. Never do that here.
            if self.session_id is not None and self.client._client is self.rpc and self.rpc is not None:
                try:
                    async with asyncio.timeout(_DELETE_SECONDS):
                        await self.client.delete_session(self.session_id)
                except Exception:
                    if not self.disconnected:
                        logger.warning("github_copilot_session_delete_failed")
            if self.disconnected and self.session is not None:
                with suppress(Exception):
                    async with asyncio.timeout(_DELETE_SECONDS):
                        await self.session.disconnect()
        finally:
            try:
                async with asyncio.timeout(_STOP_SECONDS):
                    await self.client.stop()
            except Exception:
                try:
                    await self.client.force_stop()
                except Exception:
                    logger.warning("github_copilot_runtime_stop_failed")
            finally:
                await asyncio.to_thread(_remove_scratch, self.scratch)


def _remove_scratch(scratch: Path) -> None:
    try:
        with open_directory_within_root(scratch.parent) as directory:
            shutil.rmtree(scratch.name, dir_fd=directory)
    except FileNotFoundError:
        pass
    except OSError:
        logger.warning("github_copilot_scratch_cleanup_failed")


def _prepare_runtime(options: _LaunchOptions) -> _Runtime:
    """Construct the client off the event loop: the SDK can download its executable synchronously."""
    root = options.storage_root.absolute()
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    scratch = root / "github_copilot" / uuid4().hex
    login = options.api_key is None
    with open_directory_within_root(root, "github_copilot", create=True, mode=0o700) as parent:
        os.fchmod(parent, 0o700)
        os.mkdir(scratch.name, mode=0o700, dir_fd=parent)
    try:
        private = () if login else ("home", "cache", "base")
        with open_directory_within_root(root, f"github_copilot/{scratch.name}") as directory:
            for name in ("cwd", "config", "logs", *private):
                os.mkdir(name, mode=0o700, dir_fd=directory)
        keep = _COMMON_ENV | _LOGIN_ENV if login else _COMMON_ENV
        child_env = {key: value for key, value in os.environ.items() if key in keep or key.startswith("LC_")}
        if not login:
            child_env["HOME"] = child_env["USERPROFILE"] = str(scratch / "home")
            child_env["XDG_CACHE_HOME"] = str(scratch / "cache")
        client = CopilotClient(
            mode="coding-agent" if login else "empty",
            runtime=RuntimeConnection.for_spawned_stdio(
                path=options.cli_path,
                args=("--log-dir", str(scratch / "logs")),
                working_directory=str(scratch / "cwd"),
                env=child_env,
                base_directory=None if login else str(scratch / "base"),
                session_idle_timeout_seconds=0,
            ),
            github={"token": options.api_key, "use_logged_in_user": login},
        )
    except BaseException:
        _remove_scratch(scratch)
        raise
    return _Runtime(client, scratch, options.provider)


async def _authenticate(client: CopilotClient, options: _LaunchOptions) -> None:
    try:
        auth = await client.get_auth_status()
    except JsonRpcError as error:
        detail = error.message.lower()
        if (
            error.code != -32603
            or not any(cli in detail for cli in ("gh cli", "`gh` cli", "github cli"))
            or "token" not in detail
        ):
            raise
        msg = f"GitHub Copilot could not obtain an authentication token. {_AUTH_HINT}{_GH_HINT}"
        raise AuthenticationFailed(msg, provider=options.provider, status_code=401) from None
    if not auth.is_authenticated:
        msg = f"GitHub Copilot is not signed in. {_AUTH_HINT}"
        raise AuthenticationFailed(msg, provider=options.provider, status_code=401)
    hint = _AUTH_HINT + (_GH_HINT if auth.auth_type == "gh-cli" else "")
    try:
        models = await client.list_models()
    except JsonRpcError as error:
        match = re.search(r"\b(401|403|unauthorized|not authorized)\b", error.message, re.IGNORECASE)
        if error.code not in {401, 403} and match is None:
            raise
        status = 403 if error.code == 403 or (match and match[0] == "403") else 401
        msg = f"GitHub Copilot did not authorize model access. {hint}"
        raise AuthenticationFailed(msg, provider=options.provider, status_code=status) from None
    if not models:
        msg = f"GitHub Copilot returned no available models. {hint}"
        raise AuthenticationFailed(msg, provider=options.provider, status_code=401)
    model = next((model for model in models if model.id == options.model), None)
    if model is None or (model.policy is not None and model.policy.state == ModelPolicyState.DISABLED):
        msg = f"Model {options.model!r} is not available for this GitHub Copilot account."
        raise InvalidRequest(msg, provider=options.provider)
    efforts = model.supported_reasoning_efforts
    supports = model.capabilities.supports
    if options.reasoning_effort is not None and (
        (supports is not None and supports.reasoning_effort is False)
        or (efforts and options.reasoning_effort not in efforts)
    ):
        msg = f"GitHub Copilot model {options.model!r} does not support reasoning effort {options.reasoning_effort!r}."
        raise InvalidRequest(msg, provider=options.provider)


@dataclass(eq=False, slots=True)
class LiveSession:
    """A verified session and the answer/tool calls that may continue it."""

    session: CopilotSession
    queue: asyncio.Queue[SessionEvent | Exception]
    names: dict[str, str]
    provider: str
    _runtime: _Runtime
    answer: Answer | None = None
    requests: dict[str, str] = field(default_factory=dict)
    rested_at: float = 0.0
    _closing: asyncio.Task[None] | None = None


type _RestKey = tuple[str, str, tuple[str, ...]]


class _SessionRegistry:
    """Bound live processes, including pending starts and shutdowns, and keep reusable sessions by answer."""

    def __init__(self) -> None:
        self.live: set[LiveSession] = set()
        self.resting: dict[_RestKey, LiveSession] = {}
        self._slots = 0
        self._sweep: asyncio.Task[None] | None = None
        self._shutting_down = False

    async def start(
        self,
        *,
        provider: str,
        storage_root: Path,
        model: str,
        system: str,
        tools: Sequence[ToolSpec],
        api_key: str | None,
        cli_path: str | None,
        reasoning_effort: GitHubCopilotEffort | None,
        replaces: LiveSession | None = None,
    ) -> LiveSession:
        """Start and verify a dedicated process using a new slot or the predecessor's slot."""
        options = _LaunchOptions(provider, storage_root, model, api_key, cli_path, reasoning_effort)
        live = await self._open(options, system, tools, replaces)
        assert live is not None
        return live

    async def preflight(
        self,
        *,
        provider: str,
        storage_root: Path,
        model: str,
        api_key: str | None,
        cli_path: str | None,
        reasoning_effort: GitHubCopilotEffort | None,
    ) -> None:
        """Verify authentication and model access without creating a session or sending a prompt."""
        await self._open(_LaunchOptions(provider, storage_root, model, api_key, cli_path, reasoning_effort))

    async def _open(
        self,
        options: _LaunchOptions,
        system: str | None = None,
        tools: Sequence[ToolSpec] = (),
        replaces: LiveSession | None = None,
    ) -> LiveSession | None:
        freed = self._reserve(options.provider, replaces)
        task = create_background_task(
            self._launch(options, system, tools, freed),
            name="github_copilot_start",
            owner=self,
            context=Context(),
            log_exceptions=False,
        )
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            # The SDK constructor runs in a worker thread and cannot be interrupted safely.
            task.add_done_callback(self._abandon, context=Context())
            raise

    def _abandon(self, task: asyncio.Task[LiveSession | None]) -> None:
        if not task.cancelled() and task.exception() is None and (live := task.result()) is not None:
            self.retire(live)

    async def _launch(
        self,
        options: _LaunchOptions,
        system: str | None,
        tools: Sequence[ToolSpec],
        freed: asyncio.Future[None] | None,
    ) -> LiveSession | None:
        runtime = live = None
        try:
            if freed is not None:
                await freed
            runtime = await asyncio.to_thread(_prepare_runtime, options)
            async with asyncio.timeout(_READY_SECONDS):
                await runtime.client.start()
                runtime.watch_close()
                await _authenticate(runtime.client, options)
                if system is None:
                    return None
                names = tool_names(tools, options.provider)
                runtime.session_id = str(uuid4())
                isolated = isolated_options(
                    model=options.model,
                    session_id=runtime.session_id,
                    system=system,
                    scratch=runtime.scratch,
                    tools=tools,
                    names=names,
                    reasoning_effort=options.reasoning_effort,
                    on_event=runtime.queue.put_nowait,
                )
                session = await runtime.client.create_session(**isolated)
                runtime.session = session
                runtime.session_id = session.session_id
                await verify_isolation(session, names, options.provider)
            if not runtime.disconnected and not self._shutting_down:
                live = LiveSession(session, runtime.queue, names, options.provider, runtime)
                self.live.add(live)
                return live
        except ProviderError:
            raise
        except Exception as error:
            # Raw CLI diagnostics can include credentials, paths, or account details.
            msg = (
                "GitHub Copilot startup timed out."
                if isinstance(error, TimeoutError)
                else "GitHub Copilot did not start."
            )
            raise ProviderUnavailable(msg, provider=options.provider) from None
        finally:
            if live is None:
                try:
                    if runtime is not None:
                        await runtime.close()
                finally:
                    self._slots -= 1
        msg = "GitHub Copilot stopped before it was ready."
        raise ProviderUnavailable(msg, provider=options.provider)

    def _reserve(self, provider: str, replaces: LiveSession | None) -> asyncio.Future[None] | None:
        if self._shutting_down:
            msg = "MindRoom is shutting down its GitHub Copilot processes."
            raise ProviderUnavailable(msg, provider=provider)
        if replaces is not None and replaces in self.live:
            return self._retire(replaces, transfer=True)
        if self._slots >= _MAX_PROCESSES:
            if not self.resting:
                msg = f"MindRoom reached its limit of {_MAX_PROCESSES} GitHub Copilot processes. Try again shortly."
                raise ProviderUnavailable(msg, provider=provider)
            key = min(self.resting, key=lambda key: (bool(key[2]), self.resting[key].rested_at))
            return self._retire(self.resting[key], transfer=True)
        self._slots += 1
        return None

    def claim(self, key: _RestKey) -> LiveSession | None:
        """Take a resting session for exclusive use by one request."""
        session = self.resting.pop(key, None)
        if session is not None and session._runtime.disconnected:
            self.retire(session)
            return None
        return session

    def rest(self, key: _RestKey, session: LiveSession) -> None:
        """Keep a session for another request; a key with pending calls is parked."""
        if session not in self.live or session._runtime.disconnected:
            self.retire(session)
            return
        self._forget_rest(session)
        if (replaced := self.resting.get(key)) is not None:
            self.retire(replaced)
        session.rested_at = monotonic()
        self.resting[key] = session
        if self._sweep is None or self._sweep.done():
            self._sweep = create_background_task(self._sweep_expired(), name="github_copilot_sweep", context=Context())

    def superseded(self, conversation: str, held: set[str]) -> list[LiveSession]:
        """Take idle sessions, or parked sessions sharing a held call, from this conversation."""
        keys = [key for key in self.resting if key[0] == conversation and (not key[2] or held.intersection(key[2]))]
        return [self.resting.pop(key) for key in keys]

    def retire(self, session: LiveSession) -> asyncio.Future[None]:
        """Schedule an idempotent close; cancellation of its waiter must not cancel teardown."""
        return self._retire(session, transfer=False)

    def _forget_rest(self, session: LiveSession) -> None:
        for key in [key for key, resting in self.resting.items() if resting is session]:
            del self.resting[key]

    def _retire(self, session: LiveSession, *, transfer: bool) -> asyncio.Future[None]:
        if session._closing is None:
            self._forget_rest(session)
            self.live.remove(session)

            async def close() -> None:
                try:
                    await session._runtime.close()
                finally:
                    if not transfer:
                        self._slots -= 1

            session._closing = create_background_task(
                close(),
                name="github_copilot_close",
                owner=self,
                context=Context(),
            )
        return asyncio.shield(session._closing)

    async def close_expired(self) -> None:
        """Close resting processes reaching their time-to-live."""
        now = monotonic()
        closing = [
            self.retire(session)
            for key, session in list(self.resting.items())
            if now - session.rested_at >= (_PARKED_SECONDS if key[2] else _IDLE_SECONDS)
        ]
        await asyncio.gather(*closing)

    async def close_all(self) -> None:
        """Close every live process and finish cleaning up pending starts at process shutdown."""
        self._shutting_down = True
        try:
            if self._sweep is not None:
                self._sweep.cancel()
                await asyncio.gather(self._sweep, return_exceptions=True)
            for session in list(self.live):
                self.retire(session)
            await wait_for_background_tasks(owner=self)
        finally:
            self._shutting_down = False

    async def _sweep_expired(self) -> None:
        while self.resting:
            await asyncio.sleep(_SWEEP_SECONDS)
            await self.close_expired()


SESSIONS = _SessionRegistry()
close_at_process_shutdown(SESSIONS.close_all)
