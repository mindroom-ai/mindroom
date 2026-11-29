"""Verify Copilot process admission, retirement, and auth isolation at the SDK seam."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import TYPE_CHECKING, Unpack
from unittest.mock import AsyncMock, Mock, create_autospec

import pytest
from copilot import CopilotClient, CopilotSession, GetAuthStatusResponse, JsonRpcError, Model, ModelCapabilities
from copilot._jsonrpc import JsonRpcClient
from structlog.testing import capture_logs

from mindroom.llm.errors import AuthenticationFailed, ProviderError, ProviderUnavailable
from mindroom.llm.provider import ToolSpec
from mindroom.providers import live_sessions
from mindroom.providers.github_copilot import session
from mindroom.providers.github_copilot.session import SESSIONS

if TYPE_CHECKING:
    from copilot import ClientGitHubOptions, CopilotClientMode, CreateSessionOptions, SpawnedStdioRuntimeConnection

    from mindroom.providers.github_copilot.session import LiveSession

pytestmark = pytest.mark.asyncio

_MODEL = "fake-model"
_UNRELATED_ENV = "MINDROOM_SYNTHETIC_UNRELATED"


class _Clients:
    """Substitute the SDK client lifecycle, keeping real connection options, session RPC types, and close latch."""

    def __init__(self) -> None:
        self.lifecycle: list[tuple[str, int]] = []
        self.runtimes: list[SpawnedStdioRuntimeConnection] = []
        self.modes: list[CopilotClientMode] = []
        self.use_login: list[bool | None] = []
        self.auth: GetAuthStatusResponse | Exception = GetAuthStatusResponse(True)
        self.delete_error: JsonRpcError | None = None
        self.metadata: list[dict[str, object]] | None = []
        self.rpcs: list[JsonRpcClient] = []
        self.created: list[CreateSessionOptions] = []
        self.close_callback = Mock()

    def __call__(
        self,
        *,
        mode: CopilotClientMode,
        runtime: SpawnedStdioRuntimeConnection,
        github: ClientGitHubOptions,
    ) -> CopilotClient:
        index = len(self.runtimes)
        self.runtimes.append(runtime)
        self.modes.append(mode)
        self.use_login.append(github.get("use_logged_in_user"))
        rpc = JsonRpcClient(None)
        self.rpcs.append(rpc)
        rpc.on_close = self.close_callback
        rpc._running = True
        rpc.request = AsyncMock(side_effect=self.request)
        client = create_autospec(CopilotClient, instance=True)
        client._client = rpc
        client.start.side_effect = lambda: self.lifecycle.append(("start", index))
        client.stop.side_effect = lambda: self.lifecycle.append(("stop", index))

        def delete(_session_id: str) -> None:
            self.lifecycle.append(("delete", index))
            if self.delete_error is not None:
                raise self.delete_error

        client.delete_session.side_effect = delete
        if isinstance(self.auth, Exception):
            client.get_auth_status.side_effect = self.auth
        else:
            client.get_auth_status.return_value = self.auth
        client.list_models.return_value = [Model(id=_MODEL, name="Fake Model", capabilities=ModelCapabilities())]

        def create(**options: Unpack[CreateSessionOptions]) -> CopilotSession:
            self.created.append(options)
            session_id = options["session_id"]
            assert session_id is not None
            return CopilotSession(session_id, rpc)

        client.create_session.side_effect = create
        return client

    def request(self, method: str, _params: dict[str, object]) -> dict[str, object]:
        """Respond to real SDK option, inventory, and dead-session detach RPCs."""
        if method == "session.tools.getCurrentMetadata":
            return {"tools": self.metadata}
        if method == "session.tools.initializeAndValidate":
            return {}
        assert method in {"session.options.update", "session.detach"}
        return {"success": True}


@pytest.fixture
def clients(monkeypatch: pytest.MonkeyPatch) -> _Clients:
    """Replace local SDK transport creation without depending on a CLI or account."""
    fake = _Clients()
    monkeypatch.setattr(session, "CopilotClient", fake)
    return fake


async def _start(root: Path, *tools: ToolSpec) -> LiveSession:
    return await SESSIONS.start(
        provider="github_copilot",
        storage_root=root,
        model=_MODEL,
        system="Synthetic system message.",
        tools=tools,
        api_key=None,
        cli_path="fake-copilot",
        reasoning_effort=None,
    )


async def test_evicts_oldest_idle_before_parked_without_evicting_active(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    clients: _Clients,
) -> None:
    """Admission waits for the chosen idle predecessor to stop before launching another runtime."""
    monkeypatch.setattr(SESSIONS, "max_processes", 4)
    parked, oldest_idle, newer_idle, active = [await _start(tmp_path) for _ in range(4)]
    with pytest.raises(ProviderUnavailable, match="limit of 4"):
        await _start(tmp_path)
    parked_key, oldest_key, newer_key = ("room", "first", ("call",)), ("room", "second", ()), ("room", "third", ())
    SESSIONS.rest(parked_key, parked)
    SESSIONS.rest(oldest_key, oldest_idle)
    SESSIONS.rest(newer_key, newer_idle)
    successor = await _start(tmp_path)

    assert SESSIONS.claim(oldest_key) is None
    assert SESSIONS.claim(newer_key) is newer_idle
    assert SESSIONS.claim(parked_key) is parked
    assert SESSIONS.live == {parked, newer_idle, active, successor}
    assert clients.lifecycle[-3:] == [("delete", 1), ("stop", 1), ("start", 4)]


async def test_idle_and_parked_sessions_have_distinct_expiry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    clients: _Clients,
) -> None:
    """Pending tool calls outlive idle answers, but both eventually release their processes."""
    clock = 0.0
    monkeypatch.setattr(live_sessions, "monotonic", lambda: clock)
    idle, parked = await _start(tmp_path), await _start(tmp_path)
    idle_key, parked_key = ("room", "idle", ()), ("room", "parked", ("call",))
    SESSIONS.rest(idle_key, idle)
    SESSIONS.rest(parked_key, parked)

    clock = 5 * 60.0
    await SESSIONS.close_expired()
    assert SESSIONS.claim(idle_key) is None
    assert SESSIONS.resting[parked_key] is parked
    clock = 30 * 60.0
    await SESSIONS.close_expired()
    assert SESSIONS.claim(parked_key) is None
    assert not list((tmp_path / "github_copilot").iterdir())
    assert clients.lifecycle[-4:] == [("delete", 0), ("stop", 0), ("delete", 1), ("stop", 1)]


async def test_close_cleans_up_when_delete_cannot_find_session(tmp_path: Path, clients: _Clients) -> None:
    """The delete RPC can miss state stored under the session's private config directory."""
    live = await _start(tmp_path)
    session_id = live.session.session_id
    config = clients.created[0]["config_directory"]
    assert config is not None
    scratch = Path(config).parent
    state = Path(config) / "session-state" / session_id
    state.mkdir(parents=True)
    clients.delete_error = JsonRpcError(
        -32603,
        f"Request session.delete failed with message: Session file not found for {session_id}",
    )

    with capture_logs() as logs:
        await SESSIONS.close_all()

    request = clients.rpcs[0].request
    assert isinstance(request, AsyncMock)
    request.assert_any_await("session.detach", {"sessionId": session_id})
    assert clients.lifecycle == [("start", 0), ("delete", 0), ("stop", 0)]
    assert not any(entry["event"] == "github_copilot_session_delete_failed" for entry in logs)
    assert not scratch.exists()


async def test_stdio_close_wakes_a_waiting_consumer(tmp_path: Path, clients: _Clients) -> None:
    """The actual transport's reader-thread close callback is chained without waiting for any model event."""
    live = await _start(tmp_path)
    sdk_rpc = clients.rpcs[0]
    await asyncio.to_thread(sdk_rpc._report_close)

    async with asyncio.timeout(1):
        failure = await live.queue.get()
    assert isinstance(failure, ProviderUnavailable)
    assert "disconnected unexpectedly" in str(failure)
    clients.close_callback.assert_called_once_with()
    events = clients.created[0]["events"]
    assert events is not None
    assert events["on_event"] == live.queue.put_nowait


@pytest.mark.parametrize(
    ("offered", "metadata"),
    [
        pytest.param(False, None, id="not-initialized"),
        pytest.param(False, {"name": "lookup", "description": "Tool"}, id="extra-tool"),
        pytest.param(True, {"name": "lookup", "description": "Tool", "mcpServerName": "rogue"}, id="mcp"),
        pytest.param(True, {"name": "lookup", "description": "Tool", "deferLoading": True}, id="deferred"),
    ],
)
async def test_refuses_untrusted_tool_inventory(
    tmp_path: Path,
    offered: bool,
    metadata: dict[str, object] | None,
    clients: _Clients,
) -> None:
    """Require a known inventory of exactly the non-deferred tools MindRoom offered."""
    clients.metadata = None if metadata is None else [metadata]
    tools = (
        (ToolSpec(name="lookup", description="Tool", parameters={"type": "object"}, strict=None),) if offered else ()
    )

    with pytest.raises(ProviderError, match="did not expose exactly MindRoom's tools"):
        await _start(tmp_path, *tools)

    assert clients.lifecycle == [("start", 0), ("delete", 0), ("stop", 0)]
    assert not list((tmp_path / "github_copilot").iterdir())


@pytest.mark.parametrize("api_key", [None, "synthetic-token"], ids=["host-login", "explicit-token"])
async def test_preflight_isolates_auth_environment_without_creating_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    clients: _Clients,
    api_key: str | None,
) -> None:
    """Keep host login facilities only for host login and never inherit unrelated values."""
    monkeypatch.setenv("HOME", str(tmp_path / "host-home"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "host-config"))
    monkeypatch.setenv(_UNRELATED_ENV, "synthetic value")
    await _preflight(tmp_path, api_key)
    runtime = clients.runtimes[0]
    assert runtime.env is not None
    assert _UNRELATED_ENV not in runtime.env
    assert runtime.working_directory is not None
    assert runtime.args == ("--log-dir", str(Path(runtime.working_directory).parent / "logs"))
    assert runtime.session_idle_timeout_seconds == 0
    assert clients.lifecycle == [("start", 0), ("stop", 0)]
    assert not clients.created
    if api_key is None:
        assert clients.modes == ["coding-agent"]
        assert clients.use_login == [True]
        assert runtime.base_directory is None
        assert runtime.env["HOME"] == str(tmp_path / "host-home")
        assert runtime.env["XDG_CONFIG_HOME"] == str(tmp_path / "host-config")
    else:
        assert clients.modes == ["empty"]
        assert clients.use_login == [False]
        assert runtime.base_directory is not None
        assert runtime.env["HOME"] == runtime.env["USERPROFILE"]
        assert Path(runtime.env["HOME"]).parent == Path(runtime.base_directory).parent
        assert "XDG_CONFIG_HOME" not in runtime.env


async def _preflight(root: Path, api_key: str | None = None) -> None:
    await SESSIONS.preflight(
        provider="github_copilot",
        storage_root=root,
        model=_MODEL,
        api_key=api_key,
        cli_path="fake-copilot",
        reasoning_effort=None,
    )


async def test_gh_cli_token_failure_is_classified_as_authentication_failure(tmp_path: Path, clients: _Clients) -> None:
    """A token lookup failure gives login guidance without passing through the RPC diagnostics."""
    clients.auth = JsonRpcError(-32603, "gh CLI could not provide a token; synthetic diagnostics")
    with pytest.raises(AuthenticationFailed, match="copilot login") as caught:
        await _preflight(tmp_path)
    assert "synthetic diagnostics" not in str(caught.value)
    assert not clients.created


async def test_refuses_symlink_scratch_parent_without_spawning(tmp_path: Path, clients: _Clients) -> None:
    """An existing symlink at the shared scratch parent is never followed."""
    outside = tmp_path / "outside"
    outside.mkdir()
    (tmp_path / "github_copilot").symlink_to(outside, target_is_directory=True)

    with pytest.raises(ProviderUnavailable, match="did not start"):
        await _start(tmp_path)

    assert not clients.lifecycle
    assert not list(outside.iterdir())
