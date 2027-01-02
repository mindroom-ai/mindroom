"""Own each Copilot CLI process and isolate it before sending any MindRoom prompt."""

from __future__ import annotations

import asyncio
import os
import re
import shutil
from contextlib import suppress
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING
from uuid import uuid4

from copilot import CopilotClient, JsonRpcError, ModelPolicyState, RuntimeConnection
from copilot.rpc import ModelsListRequest

from mindroom.llm.errors import (
    AuthenticationFailed,
    InvalidRequest,
    ModelStageError,
    ProviderError,
    ProviderUnavailable,
)
from mindroom.logging_config import get_logger
from mindroom.path_confinement import open_directory_within_root
from mindroom.providers.github_copilot.options import isolated_options, verify_isolation
from mindroom.providers.github_copilot.tool_naming import tool_names
from mindroom.providers.live_sessions import LiveProcess, SessionRegistry

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from copilot import CopilotSession, SessionEvent
    from copilot._jsonrpc import JsonRpcClient
    from copilot.rpc import ModelList

    from mindroom.llm.provider import ToolSpec
    from mindroom.providers.github_copilot.settings import GitHubCopilotEffort
    from mindroom.providers.session_prompt import Answer

__all__ = ["SESSIONS", "LiveSession"]

logger = get_logger(__name__)
_READY_SECONDS = 30.0
_DISCONNECT_SECONDS = 5.0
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
        """Detach the session, stop its runtime, and remove its scratch state."""
        self.closing = True
        try:
            if self.session is not None:
                with suppress(Exception):
                    async with asyncio.timeout(_DISCONNECT_SECONDS):
                        await self.session.disconnect()
        finally:
            try:
                async with asyncio.timeout(_STOP_SECONDS):
                    await self.client.stop()
            except Exception:
                try:
                    async with asyncio.timeout(_STOP_SECONDS):
                        await self.client.force_stop()
                except Exception:
                    logger.warning("github_copilot_runtime_stop_failed")
            finally:
                # The session's config directory is inside scratch, so no SDK deletion is needed.
                try:
                    async with asyncio.timeout(_STOP_SECONDS):
                        await asyncio.to_thread(_remove_scratch, self.scratch)
                except TimeoutError:
                    logger.warning("github_copilot_scratch_cleanup_timed_out")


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
        catalog = await client.rpc.models.list(ModelsListRequest())
    except JsonRpcError as error:
        match = re.search(r"\b(401|403|unauthorized|not authorized)\b", error.message, re.IGNORECASE)
        if error.code not in {401, 403} and match is None:
            raise
        status = 403 if error.code == 403 or (match and match[0] == "403") else 401
        msg = f"GitHub Copilot did not authorize model access. {hint}"
        raise AuthenticationFailed(msg, provider=options.provider, status_code=status) from None
    _validate_model_access(catalog, options, hint)


def _validate_model_access(catalog: ModelList, options: _LaunchOptions, hint: str) -> None:
    if options.model == "auto" and options.reasoning_effort is not None:
        msg = "GitHub Copilot model 'auto' does not support reasoning effort."
        raise InvalidRequest(msg, provider=options.provider)
    auto = catalog.auto
    auto_enabled = auto is not None and any(tier.status.enabled for tier in auto.tiers)
    if not catalog.models and not auto_enabled:
        msg = f"GitHub Copilot returned no available models. {hint}"
        raise AuthenticationFailed(msg, provider=options.provider, status_code=401)
    if options.model == "auto":
        if auto_enabled:
            return
        msg = "Model 'auto' is not available for this GitHub Copilot account."
        raise InvalidRequest(msg, provider=options.provider)
    model = next((model for model in catalog.models if model.id == options.model), None)
    if model is None or (model.policy is not None and model.policy.state == ModelPolicyState.DISABLED):
        msg = f"Model {options.model!r} is not available for this GitHub Copilot account."
        if not catalog.models:
            msg += " Try model id 'auto'."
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
class LiveSession(LiveProcess):
    """A verified session and the answer/tool calls that may continue it."""

    session: CopilotSession
    queue: asyncio.Queue[SessionEvent | Exception]
    names: dict[str, str]
    provider: str
    _runtime: _Runtime
    answer: Answer | None = None
    requests: dict[str, str] = field(default_factory=dict)

    @property
    def reusable(self) -> bool:
        """A disconnected runtime cannot continue an answer."""
        return not self._runtime.disconnected

    async def close(self) -> None:
        """Detach the session, stop its runtime, and remove its scratch state."""
        await self._runtime.close()


async def _launch(
    options: _LaunchOptions,
    system: str | None = None,
    tools: Sequence[ToolSpec] = (),
    check_dispatch: Callable[[], None] | None = None,
) -> LiveSession | None:
    runtime = live = None
    try:
        runtime = await asyncio.to_thread(_prepare_runtime, options)
        async with asyncio.timeout(_READY_SECONDS):
            await runtime.client.start()
            runtime.watch_close()
            await _authenticate(runtime.client, options)
            if system is None:
                return None
            names = tool_names(tools, options.provider)
            isolated = isolated_options(
                model=options.model,
                session_id=str(uuid4()),
                system=system,
                scratch=runtime.scratch,
                tools=tools,
                names=names,
                reasoning_effort=options.reasoning_effort,
                on_event=runtime.queue.put_nowait,
            )
            if check_dispatch is not None:
                check_dispatch()
            session = await runtime.client.create_session(**isolated)
            runtime.session = session
            await verify_isolation(session, names, options.provider)
        if not runtime.disconnected:
            live = LiveSession(session, runtime.queue, names, options.provider, runtime)
    except (ModelStageError, ProviderError):
        raise
    except Exception as error:
        # Raw CLI diagnostics can include credentials, paths, or account details.
        msg = (
            "GitHub Copilot startup timed out." if isinstance(error, TimeoutError) else "GitHub Copilot did not start."
        )
        raise ProviderUnavailable(msg, provider=options.provider) from None
    finally:
        if live is None and runtime is not None:
            await runtime.close()
    if live is None:
        msg = "GitHub Copilot stopped before it was ready."
        raise ProviderUnavailable(msg, provider=options.provider)
    return live


class _CopilotSessions(SessionRegistry[LiveSession]):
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
        check_dispatch: Callable[[], None] | None = None,
    ) -> LiveSession:
        """Start and verify a dedicated process using a new slot or the predecessor's slot."""
        options = _LaunchOptions(provider, storage_root, model, api_key, cli_path, reasoning_effort)
        live = await self.open(
            provider,
            partial(_launch, options, system, tools, check_dispatch),
            storage_root=storage_root,
            replaces=replaces,
        )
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
        options = _LaunchOptions(provider, storage_root, model, api_key, cli_path, reasoning_effort)
        await self.open(provider, partial(_launch, options), storage_root=storage_root)


SESSIONS = _CopilotSessions("github_copilot", "GitHub Copilot")
