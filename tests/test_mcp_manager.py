"""Tests for MCP server manager behavior."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import contextvars
import gc
import hashlib
import json
import pickle
import threading
import time
import traceback
import weakref
from collections.abc import AsyncIterator, Awaitable, Callable, Collection, Mapping
from contextlib import asynccontextmanager
from dataclasses import replace
from types import MappingProxyType, SimpleNamespace
from typing import TYPE_CHECKING, Any, ClassVar, Self
from unittest.mock import patch

import httpx2
import mcp.types as mcp_types
import pytest
from authlib.integrations.base_client.errors import OAuthError
from mcp import MCPError as SdkMCPError
from mcp.types import CallToolResult, Implementation, ListToolsResult, Tool, ToolListChangedNotification

import mindroom.matrix.state as matrix_state_module
import mindroom.mcp.manager as mcp_manager_module
import mindroom.oauth.service as oauth_service_module
from mindroom.agent_loop.tools import MAX_CONSECUTIVE_TOOL_FAILURES
from mindroom.agents import create_agent
from mindroom.config.auth import AuthorizationConfig
from mindroom.config.runtime import validate_config_with_runtime
from mindroom.constants import resolve_runtime_paths
from mindroom.credentials.manager import (
    CredentialsManager,
    get_runtime_credentials_manager,
)
from mindroom.llm.messages import Message
from mindroom.mcp.config import MCPServerConfig
from mindroom.mcp.errors import (
    MCPConnectionError,
    MCPError,
    MCPProtocolError,
    MCPTimeoutError,
    MCPToolCallError,
    MCPToolUnavailableError,
)
from mindroom.mcp.manager import (
    MCPServerManager,
    _discovery_retry_delay_seconds,
    _MCPAuthorizationChangedError,
    _MCPConfigurationChangedError,
)
from mindroom.mcp.oauth import mcp_oauth_provider
from mindroom.mcp.toolkit import MindRoomMCPToolkit, bind_mcp_server_manager
from mindroom.mcp.transports import _MCPTransportHandle
from mindroom.mcp.types import MCPServerState
from mindroom.oauth.credential_lifecycle import (
    OAuthCredentialContext,
    load_oauth_credentials_snapshot,
    load_oauth_credentials_snapshot_sync,
    refresh_oauth_credentials,
)
from mindroom.oauth.credential_store import _oauth_credential_database_path, oauth_credential_transaction
from mindroom.oauth.providers import (
    OAuthClientConfig,
    OAuthClientConfigResolution,
    OAuthConnectionRequired,
    OAuthProviderError,
    OAuthRefreshRejectedError,
    oauth_connection_required_payload,
)
from mindroom.oauth.service import oauth_connection_required
from mindroom.tool_system.plugins import config_plugins
from mindroom.tool_system.tool_function import ToolOutcome
from mindroom.tool_system.toolkits import adapt_toolkit
from mindroom.tool_system.worker_routing import ToolExecutionIdentity, resolve_worker_target
from tests.agent_loop.helpers import run_loop, spec
from tests.fakes.scripted_model import ScriptedModel, answer, calls, tool_call
from tests.identity_helpers import persist_entity_accounts
from tests.oauth_test_utils import corrupt_oauth_credential_payload, publish_oauth_credentials
from tests.support.common import loop_runs_while_blocked
from tests.turn_model_helpers import turn_model

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.agent_loop.build import AgentBuild
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.mcp.manager import _MCPAuthorizationLease
    from mindroom.mcp.types import MCPServerCatalog
    from mindroom.oauth.credential_lifecycle import OAuthCredentialsSnapshot
    from mindroom.tool_system.tool_function import ToolValue
    from mindroom.tool_system.worker_routing import ResolvedWorkerTarget, WorkerScope


_MessageHandler = Callable[[object], Awaitable[None]]
ACCESS_0 = "access-refresh-0"
ACCESS_1 = "access-refresh-1"
CHAIN_0 = "refresh-0"
CHAIN_1 = "refresh-1"
CHAIN_2 = "refresh-2"
ALICE_ACCESS_0 = "access-alice-refresh-0"


class _CapturingLogger:
    def __init__(self) -> None:
        self.debug_calls: list[tuple[str, dict[str, object]]] = []
        self.warning_calls: list[tuple[str, dict[str, object]]] = []

    def debug(self, event: str, **kwargs: object) -> None:
        self.debug_calls.append((event, kwargs))

    @staticmethod
    def info(_event: str, **_kwargs: object) -> None:
        return

    def warning(self, event: str, **kwargs: object) -> None:
        self.warning_calls.append((event, kwargs))


async def _publish_oauth_credentials(
    context: OAuthCredentialContext,
    credentials: Mapping[str, Any],
) -> None:
    """Publish test credentials through the SQLite transaction owner."""
    async with oauth_credential_transaction(context) as transaction:
        await transaction.publish(credentials, advance_connection_generation=True)
        await transaction.commit()


ALICE_ACCESS_1 = "access-alice-refresh-1"
ALICE_CHAIN_0 = "alice-refresh-0"
BOB_ACCESS_0 = "access-bob-refresh-0"
BOB_ACCESS_1 = "access-bob-refresh-1"
BOB_CHAIN_0 = "bob-refresh-0"
INVALID_GRANT = "invalid_grant"
INVALID_ROTATION = "invalid_refresh_token"


class _ConfigStub:
    def __init__(
        self,
        mcp_servers: dict[str, MCPServerConfig],
        *,
        authorization: AuthorizationConfig | None = None,
    ) -> None:
        self.mcp_servers = mcp_servers
        self.authorization = authorization or AuthorizationConfig()
        self.bot_accounts: list[str] = []
        self.plugins: list[object] = []
        self.agents: dict[str, object] = {}
        self.teams: dict[str, object] = {}
        self.mindroom_user = None
        self.defaults = type("_DefaultsStub", (), {"allow_self_config": False})()

    def get_entities_referencing_tools(self, _tool_names: set[str]) -> set[str]:
        return set()

    @staticmethod
    def agent_has_tool_at_execution_scope(
        _agent_name: str,
        _tool_name: str,
        _execution_scope: WorkerScope | None,
    ) -> bool:
        return True


class _FakeClientSession:
    sessions: ClassVar[list[_FakeClientSession]] = []
    planned_tool_results: ClassVar[list[CallToolResult | Exception]] = []
    planned_tool_pages: ClassVar[list[ListToolsResult]] = []
    tool_list: ClassVar[list[Tool]] = []
    listed_cursors: ClassVar[list[str | None]] = []
    call_tool_arguments: ClassVar[list[dict[str, object] | None]] = []
    initialize_delay_seconds: ClassVar[float] = 0.0
    list_tools_delay_seconds: ClassVar[float] = 0.0
    parallel_call_gate: ClassVar[asyncio.Event | None] = None
    parallel_call_target_count: ClassVar[int] = 0
    call_tool_invocation_count: ClassVar[int] = 0
    call_started_event: ClassVar[asyncio.Event | None] = None
    call_continue_event: ClassVar[asyncio.Event | None] = None
    transport_extra_headers: ClassVar[list[dict[str, str]]] = []
    enforce_same_task_exit: ClassVar[bool] = False
    close_exception: ClassVar[BaseException | None] = None
    close_attempt_count: ClassVar[int] = 0
    authorization_rejected: ClassVar[bool] = False
    reject_authorization_on_tool_error: ClassVar[bool] = False

    def __init__(
        self,
        _read_stream: object,
        _write_stream: object,
        *,
        read_timeout_seconds: float | None = None,
        message_handler: _MessageHandler | None = None,
        **_: object,
    ) -> None:
        self.message_handler = message_handler
        self.read_timeout_seconds = read_timeout_seconds
        self.closed = False
        self.entered_task: asyncio.Task[object] | None = None
        _FakeClientSession.sessions.append(self)

    async def __aenter__(self) -> Self:
        """Return the fake session as an async context manager."""
        self.entered_task = asyncio.current_task()
        return self

    async def __aexit__(self, *_args: object) -> None:
        """Mark the fake session as closed when the context exits."""
        _FakeClientSession.close_attempt_count += 1
        if _FakeClientSession.enforce_same_task_exit and asyncio.current_task() is not self.entered_task:
            msg = "Attempted to exit cancel scope in a different task than it was entered in"
            raise RuntimeError(msg)
        if _FakeClientSession.close_exception is not None:
            raise _FakeClientSession.close_exception
        self.closed = True

    async def initialize(self) -> mcp_types.InitializeResult:
        """Return a minimal MCP initialize response."""
        if _FakeClientSession.initialize_delay_seconds > 0:
            await asyncio.sleep(_FakeClientSession.initialize_delay_seconds)
        return mcp_types.InitializeResult(
            protocol_version="2025-03-26",
            capabilities=mcp_types.ServerCapabilities(),
            server_info=Implementation(name="demo", version="1.0"),
            instructions="demo server",
        )

    async def list_tools(self, *, params: mcp_types.PaginatedRequestParams | None = None) -> ListToolsResult:
        """Return the planned tool list, including paginated responses when configured."""
        cursor = params.cursor if params is not None else None
        _FakeClientSession.listed_cursors.append(cursor)
        if _FakeClientSession.list_tools_delay_seconds > 0:
            await asyncio.sleep(_FakeClientSession.list_tools_delay_seconds)
        if _FakeClientSession.planned_tool_pages:
            return _FakeClientSession.planned_tool_pages.pop(0)
        assert cursor is None
        return ListToolsResult(tools=list(_FakeClientSession.tool_list))

    async def call_tool(
        self,
        _name: str,
        arguments: dict[str, object] | None = None,
        read_timeout_seconds: float | None = None,
        progress_callback: object | None = None,
    ) -> CallToolResult:
        """Pop and return the next planned tool result."""
        assert callable(progress_callback)
        _FakeClientSession.call_tool_arguments.append(arguments)
        assert read_timeout_seconds is not None
        _FakeClientSession.call_tool_invocation_count += 1
        if _FakeClientSession.call_started_event is not None:
            _FakeClientSession.call_started_event.set()
        if _FakeClientSession.call_continue_event is not None:
            await _FakeClientSession.call_continue_event.wait()
        next_result = _FakeClientSession.planned_tool_results.pop(0)
        if (
            _FakeClientSession.parallel_call_gate is not None
            and _FakeClientSession.call_tool_invocation_count <= _FakeClientSession.parallel_call_target_count
        ):
            if _FakeClientSession.call_tool_invocation_count == _FakeClientSession.parallel_call_target_count:
                _FakeClientSession.parallel_call_gate.set()
            await _FakeClientSession.parallel_call_gate.wait()
        if isinstance(next_result, Exception):
            if _FakeClientSession.reject_authorization_on_tool_error:
                _FakeClientSession.authorization_rejected = True
            raise next_result
        assert isinstance(next_result, CallToolResult)
        return next_result


@pytest.fixture(autouse=True)
def _reset_fake_session_state() -> None:
    _FakeClientSession.sessions = []
    _FakeClientSession.planned_tool_results = []
    _FakeClientSession.planned_tool_pages = []
    _FakeClientSession.tool_list = []
    _FakeClientSession.listed_cursors = []
    _FakeClientSession.call_tool_arguments = []
    _FakeClientSession.initialize_delay_seconds = 0.0
    _FakeClientSession.list_tools_delay_seconds = 0.0
    _FakeClientSession.parallel_call_gate = None
    _FakeClientSession.parallel_call_target_count = 0
    _FakeClientSession.call_tool_invocation_count = 0
    _FakeClientSession.call_started_event = None
    _FakeClientSession.call_continue_event = None
    _FakeClientSession.transport_extra_headers = []
    _FakeClientSession.enforce_same_task_exit = False
    _FakeClientSession.close_exception = None
    _FakeClientSession.close_attempt_count = 0
    _FakeClientSession.authorization_rejected = False
    _FakeClientSession.reject_authorization_on_tool_error = False


@pytest.fixture(autouse=True)
def _allow_example_test_dns(monkeypatch: pytest.MonkeyPatch) -> None:
    """Resolve fake public OAuth hostnames through the shared server-fetch validator."""
    monkeypatch.setattr(
        "mindroom.outbound_http.server_fetch.socket.getaddrinfo",
        lambda *_args, **_kwargs: [(0, 0, 0, "", ("93.184.216.34", 0))],
    )


def _runtime_paths(tmp_path: Path, process_env: Mapping[str, str] | None = None) -> RuntimePaths:
    return resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path,
        process_env=process_env or {},
    )


def _tool(name: str) -> Tool:
    return Tool(name=name, description=f"{name} tool", input_schema={"type": "object", "properties": {}})


@asynccontextmanager
async def _fake_transport() -> AsyncIterator[tuple[object, object]]:
    yield object(), object()


def _patch_manager(monkeypatch: pytest.MonkeyPatch) -> None:
    def _build_fake_handle(
        _server_id: str,
        server_config: MCPServerConfig,
        _runtime_paths: RuntimePaths,
        *,
        extra_headers: Mapping[str, str] | None = None,
        close_request: asyncio.Future[float] | None = None,  # noqa: ARG001 - match deferred transport builder
    ) -> _MCPTransportHandle:
        _FakeClientSession.transport_extra_headers.append(dict(extra_headers or {}))
        return _MCPTransportHandle(
            transport=server_config.transport,
            opener=lambda: _fake_transport(),
            authorization_rejected=lambda: _FakeClientSession.authorization_rejected,
        )

    monkeypatch.setattr("mindroom.mcp.manager._AnnotationSafeClientSession", _FakeClientSession)
    monkeypatch.setattr(
        "mindroom.mcp.manager.build_transport_handle",
        _build_fake_handle,
    )


def _oauth_mcp_config() -> MCPServerConfig:
    return MCPServerConfig(
        transport="streamable-http",
        url="https://mcp.example.test/mcp",
        auth={
            "type": "oauth",
            "discovery": "manual",
            "authorization_url": "https://auth.example.test/authorize",
            "token_url": "https://auth.example.test/token",
        },
    )


def _cross_server_collision_config(runtime_paths: RuntimePaths, *, include_other: bool = True) -> Config:
    servers: dict[str, object] = {
        "demo": {"transport": "stdio", "command": "npx", "tool_prefix": "shared"},
    }
    tools = ["mcp_demo"]
    if include_other:
        servers["other"] = {"transport": "stdio", "command": "npx", "tool_prefix": "shared"}
        tools.append("mcp_other")
    return validate_config_with_runtime(
        {
            "defaults": {"tools": []},
            "mcp_servers": servers,
            "models": {"default": {"provider": "openai", "id": "test-model"}},
            "agents": {
                "code": {
                    "display_name": "Code",
                    "role": "Write code",
                    "tools": tools,
                },
            },
        },
        runtime_paths,
    )


def _oauth_non_oauth_collision_config(runtime_paths: RuntimePaths) -> Config:
    oauth_server = _oauth_mcp_config().model_copy(update={"tool_prefix": "shared"})
    return validate_config_with_runtime(
        {
            "mcp_servers": {
                "demo": oauth_server.model_dump(exclude_none=True),
                "other": {
                    "transport": "stdio",
                    "command": "npx",
                    "tool_prefix": "shared",
                },
            },
            "models": {"default": {"provider": "openai", "id": "test-model"}},
            "agents": {
                "code": {
                    "display_name": "Code",
                    "role": "Use MCP",
                    "tools": ["mcp_demo", "mcp_other"],
                    "worker_scope": "user",
                },
            },
        },
        runtime_paths,
    )


def _worker_target(
    requester_id: str,
    *,
    worker_scope: WorkerScope = "user",
    agent_name: str = "code",
) -> ResolvedWorkerTarget:
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name=agent_name,
        requester_id=requester_id,
        room_id="!room:example.test",
        thread_id="$thread",
        resolved_thread_id="$thread",
        session_id=None,
        tenant_id="tenant",
        account_id=None,
    )
    return resolve_worker_target(worker_scope, agent_name, identity)


def _shared_worker_target(requester_id: str, *, agent_name: str = "code") -> ResolvedWorkerTarget:
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name=agent_name,
        requester_id=requester_id,
        room_id="!room:example.test",
        thread_id="$thread",
        resolved_thread_id="$thread",
        session_id=None,
        tenant_id="tenant",
        account_id=None,
    )
    return resolve_worker_target("shared", agent_name, identity)


def _save_mcp_oauth_credentials(
    runtime_paths: RuntimePaths,
    worker_target: ResolvedWorkerTarget,
    token: str,
    *,
    refresh_token: str | None = None,
    expires_at: float | None = None,
) -> None:
    credentials_manager = get_runtime_credentials_manager(runtime_paths)
    credentials_manager.save_credentials("mcp_demo_oauth_client", {"client_id": "public-client"})
    credentials: dict[str, Any] = {
        "token": token,
        "client_id": "public-client",
        "scopes": [],
        "_source": "oauth",
        "_oauth_provider": "mcp_demo",
    }
    if refresh_token is not None:
        credentials["refresh_token"] = refresh_token
    if expires_at is not None:
        credentials["expires_at"] = expires_at
    publish_oauth_credentials(
        mcp_oauth_provider("demo", _oauth_mcp_config()),
        credentials,
        credentials_manager=credentials_manager,
        worker_target=worker_target,
    )


def _scoped_worker_keys(manager: MCPServerManager) -> set[tuple[str, str]]:
    return {(key.credential_scope.worker_scope, key.credential_scope.worker_key) for key in manager._scoped_states}


def _save_expiring_mcp_oauth_credentials(
    runtime_paths: RuntimePaths,
    worker_target: ResolvedWorkerTarget,
    *,
    token: str,
    refresh_token: str,
    expires_at: float,
) -> None:
    credentials_manager = get_runtime_credentials_manager(runtime_paths)
    credentials_manager.save_credentials("mcp_demo_oauth_client", {"client_id": "public-client"})
    publish_oauth_credentials(
        mcp_oauth_provider("demo", _oauth_mcp_config()),
        {
            "token": token,
            "token_uri": "https://auth.example.test/token",
            "refresh_token": refresh_token,
            "client_id": "public-client",
            "scopes": [],
            "_source": "oauth",
            "_oauth_provider": "mcp_demo",
            "expires_at": expires_at,
        },
        credentials_manager=credentials_manager,
        worker_target=worker_target,
    )


class _FakeMcpOAuthProvider:
    id = "mcp_demo"
    display_name = "Demo MCP"
    credential_service = "mcp_demo_oauth"
    scopes: tuple[str, ...] = ()
    required_scopes = scopes
    optional_scopes: Mapping[str, str] = MappingProxyType({})
    claim_validator = None
    requester_scoped_credentials = True
    legacy_credentials = None

    def __init__(self, refresh: Callable[[Mapping[str, Any]], Awaitable[dict[str, Any] | None]]) -> None:
        self._refresh = refresh

    def client_config(self, runtime_paths: RuntimePaths) -> OAuthClientConfig:
        return self.client_config_resolution(runtime_paths).config

    def client_config_resolution(self, _runtime_paths: RuntimePaths) -> OAuthClientConfigResolution:
        return OAuthClientConfigResolution(
            config=OAuthClientConfig(
                client_id="public-client",
                client_secret=None,
                redirect_uri="http://localhost/callback",
            ),
            service="mcp_demo_oauth_client",
        )

    def resolved_allowed_email_domains(self, _runtime_paths: RuntimePaths) -> tuple[str, ...]:
        return ()

    def resolved_allowed_hosted_domains(self, _runtime_paths: RuntimePaths) -> tuple[str, ...]:
        return ()

    async def refresh_token_data(
        self,
        token_data: Mapping[str, Any],
        _runtime_paths: RuntimePaths,
    ) -> dict[str, Any] | None:
        return await self._refresh(token_data)


def _refresh_needed(credentials: Mapping[str, Any]) -> bool:
    expires_at = credentials.get("expires_at")
    return (
        not isinstance(expires_at, bool)
        and isinstance(expires_at, int | float)
        and time.time() + 60 >= float(expires_at)
        and isinstance(credentials.get("refresh_token"), str)
    )


def _refreshed_credentials(refresh_token: str, *, expires_at: float | None = None) -> dict[str, Any]:
    return {
        "token": f"access-{refresh_token}",
        "refresh_token": refresh_token,
        "client_id": "public-client",
        "scopes": [],
        "expires_at": expires_at if expires_at is not None else time.time() + 3600,
        "_source": "oauth",
        "_oauth_provider": "mcp_demo",
    }


def _rotation_index(refresh_token: object) -> int:
    if refresh_token == CHAIN_0:
        return 0
    if refresh_token == CHAIN_1:
        return 1
    if refresh_token == CHAIN_2:
        return 2
    pytest.fail(f"unexpected refresh token: {refresh_token}")


@pytest.mark.asyncio
async def test_mcp_manager_syncs_catalog_and_calls_tool(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Discover a catalog and forward tool calls through the cached session."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    _FakeClientSession.planned_tool_results = [
        CallToolResult(content=[mcp_types.TextContent(type="text", text="pong")]),
    ]
    manager = MCPServerManager(_runtime_paths(tmp_path))
    config = _ConfigStub({"demo": MCPServerConfig(transport="stdio", command="npx")})
    changed = await manager.sync_servers(config)
    assert changed == {"demo"}
    result = await manager.call_tool("demo", "echo", {"value": "ping"})
    assert result.content == "pong"


@pytest.mark.asyncio
async def test_mcp_manager_sync_reports_a_stale_server_changed_only_when_its_catalog_changed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Rediscovering a stale server reports it changed only when its tools differ."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    manager = MCPServerManager(_runtime_paths(tmp_path))
    config = _ConfigStub({"demo": MCPServerConfig(transport="stdio", command="npx")})
    assert await manager.sync_servers(config) == {"demo"}

    manager._states["demo"].stale = True
    assert await manager.sync_servers(config) == set()

    _FakeClientSession.tool_list = [_tool("echo"), _tool("safe")]
    manager._states["demo"].stale = True
    assert await manager.sync_servers(config) == {"demo"}


@pytest.mark.asyncio
async def test_mcp_manager_enforces_call_filters_before_remote_dispatch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The manager-owned dispatch path must reject a tool removed by runtime filters."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo"), _tool("safe")]
    manager = MCPServerManager(_runtime_paths(tmp_path))
    await manager.sync_servers(_ConfigStub({"demo": MCPServerConfig(transport="stdio", command="npx")}))

    with pytest.raises(MCPToolUnavailableError):
        await manager.call_tool(
            "demo",
            "echo",
            {},
            include_tools=("safe",),
        )

    assert _FakeClientSession.call_tool_invocation_count == 0


@pytest.mark.asyncio
async def test_mcp_reconnect_link_does_not_block_event_loop(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A blocked credential snapshot must not stop unrelated loop callbacks."""
    runtime_paths = _runtime_paths(tmp_path)
    manager = MCPServerManager(runtime_paths)
    await manager.sync_servers(_ConfigStub({"demo": _oauth_mcp_config()}))
    loop = asyncio.get_running_loop()
    snapshot = load_oauth_credentials_snapshot_sync

    def snapshot_waiting_for_loop(context: OAuthCredentialContext) -> OAuthCredentialsSnapshot:
        assert loop_runs_while_blocked(loop), "Reconnect link blocked the event loop"
        return snapshot(context)

    monkeypatch.setattr(oauth_service_module, "load_oauth_credentials_snapshot_sync", snapshot_waiting_for_loop)
    try:
        with pytest.raises(OAuthConnectionRequired) as exc_info:
            await manager.get_request_catalog(
                "demo",
                credentials_manager=get_runtime_credentials_manager(runtime_paths),
                worker_target=_worker_target("@alice:example.test"),
            )
        payload = oauth_connection_required_payload(exc_info.value)
        assert payload["provider"] == "mcp_demo"
        assert "connect_token=" in str(payload["connect_url"])
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_cancelled_reconnect_link_evicts_rejected_session(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Cancellation during link construction still closes the rejected bearer session."""
    _patch_manager(monkeypatch)
    runtime_paths = _runtime_paths(tmp_path)
    worker_target = _worker_target("@alice:example.test")
    _save_mcp_oauth_credentials(runtime_paths, worker_target, "stale-token")
    credentials_manager = get_runtime_credentials_manager(runtime_paths)
    manager = MCPServerManager(runtime_paths)
    await manager.sync_servers(_ConfigStub({"demo": _oauth_mcp_config()}))
    await manager.get_request_catalog(
        "demo",
        credentials_manager=credentials_manager,
        worker_target=worker_target,
    )
    cached_session = _FakeClientSession.sessions[-1]
    loop = asyncio.get_running_loop()
    link_started = asyncio.Event()
    release_link = threading.Event()
    build_link = oauth_connection_required

    async def reject_refresh(_context: OAuthCredentialContext) -> object:
        message = "dead refresh grant"
        raise OAuthRefreshRejectedError(message, oauth_error=INVALID_GRANT)

    def blocked_link(context: OAuthCredentialContext, *, reason: str) -> OAuthConnectionRequired:
        loop.call_soon_threadsafe(link_started.set)
        assert release_link.wait(timeout=5)
        return build_link(context, reason=reason)

    monkeypatch.setattr(mcp_manager_module, "refresh_oauth_credentials_with_result", reject_refresh)
    monkeypatch.setattr(mcp_manager_module, "oauth_connection_required", blocked_link)
    request = asyncio.create_task(
        manager.get_request_catalog(
            "demo",
            credentials_manager=credentials_manager,
            worker_target=worker_target,
        ),
    )
    try:
        await asyncio.wait_for(link_started.wait(), timeout=5)
        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request
        assert cached_session.closed
        assert not manager._scoped_states
    finally:
        release_link.set()
        await manager.shutdown()


@pytest.mark.asyncio
async def test_mcp_manager_non_oauth_calls_use_shared_session_without_requester_credentials(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Non-OAuth MCP calls from isolating scopes share one session and never resolve requester credentials."""
    _patch_manager(monkeypatch)

    def _fail_credential_resolution(*_args: object, **_kwargs: object) -> object:
        pytest.fail("non-OAuth MCP calls must not resolve requester-scoped credentials")

    monkeypatch.setattr(
        "mindroom.mcp.manager.refresh_oauth_credentials_with_result",
        _fail_credential_resolution,
    )
    monkeypatch.setattr("mindroom.mcp.manager.load_oauth_credentials_snapshot", _fail_credential_resolution)
    _FakeClientSession.tool_list = [_tool("echo")]
    _FakeClientSession.planned_tool_results = [
        CallToolResult(content=[mcp_types.TextContent(type="text", text="pong-alice")]),
        CallToolResult(content=[mcp_types.TextContent(type="text", text="pong-bob")]),
    ]
    runtime_paths = _runtime_paths(tmp_path)
    credentials_manager = get_runtime_credentials_manager(runtime_paths)
    manager = MCPServerManager(runtime_paths)
    config = _ConfigStub({"demo": MCPServerConfig(transport="stdio", command="npx")})
    await manager.sync_servers(config)

    alice_result = await manager.call_tool(
        "demo",
        "echo",
        {"value": "ping"},
        credentials_manager=credentials_manager,
        worker_target=_worker_target("@alice:example.test", worker_scope="user_agent"),
    )
    bob_result = await manager.call_tool(
        "demo",
        "echo",
        {"value": "ping"},
        credentials_manager=credentials_manager,
        worker_target=_worker_target("@bob:example.test", worker_scope="user_agent"),
    )

    assert alice_result.content == "pong-alice"
    assert bob_result.content == "pong-bob"
    assert len(_FakeClientSession.sessions) == 1
    assert _FakeClientSession.transport_extra_headers == [{}]
    assert manager._scoped_states == {}


@pytest.mark.asyncio
async def test_mcp_manager_uses_requester_oauth_bearer_token(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """OAuth-backed MCP sessions send the current requester's bearer token."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    _FakeClientSession.planned_tool_results = [
        CallToolResult(content=[mcp_types.TextContent(type="text", text="pong")]),
    ]
    runtime_paths = _runtime_paths(tmp_path)
    worker_target = _worker_target("@alice:example.test")
    _save_mcp_oauth_credentials(runtime_paths, worker_target, "alice-token")
    credentials_manager = get_runtime_credentials_manager(runtime_paths)
    manager = MCPServerManager(runtime_paths)
    config = _ConfigStub({"demo": _oauth_mcp_config()})

    changed = await manager.sync_servers(config)
    catalog = await manager.get_request_catalog(
        "demo",
        credentials_manager=credentials_manager,
        worker_target=worker_target,
    )
    result = await manager.call_tool(
        "demo",
        "echo",
        {"value": "ping"},
        credentials_manager=credentials_manager,
        worker_target=worker_target,
    )

    assert changed == set()
    assert [tool.remote_name for tool in catalog.tools] == ["echo"]
    assert result.content == "pong"
    assert _FakeClientSession.transport_extra_headers == [{"Authorization": "Bearer alice-token"}]


_TURN_OWNER: contextvars.ContextVar[object | None] = contextvars.ContextVar("test_mcp_turn_owner", default=None)


@pytest.mark.asyncio
async def test_requester_mcp_session_opened_during_a_turn_does_not_inherit_the_turn_context(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A lazily opened requester session outlives its turn, whose contextvars hold the turn's Agent and tools."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    runtime_paths = _runtime_paths(tmp_path)
    worker_target = _worker_target("@alice:example.test")
    _save_mcp_oauth_credentials(runtime_paths, worker_target, "alice-token")
    credentials_manager = get_runtime_credentials_manager(runtime_paths)
    manager = MCPServerManager(runtime_paths)
    await manager.sync_servers(_ConfigStub({"demo": _oauth_mcp_config()}))

    token = _TURN_OWNER.set(object())
    try:
        await manager.get_request_catalog("demo", credentials_manager=credentials_manager, worker_target=worker_target)
    finally:
        _TURN_OWNER.reset(token)

    session_task = _FakeClientSession.sessions[-1].entered_task
    assert session_task is not None
    assert not session_task.done()
    assert _TURN_OWNER not in session_task.get_context()
    await manager.shutdown()


@pytest.mark.asyncio
async def test_mcp_tool_call_during_a_turn_does_not_hand_the_turn_context_to_the_session(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The SDK keeps each sent call's context until the session's next message, and a turn's contextvars hold its Agent."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    _FakeClientSession.planned_tool_results = [
        CallToolResult(content=[mcp_types.TextContent(type="text", text="pong")]),
    ]
    call_contexts: list[contextvars.Context] = []
    original_call_tool = _FakeClientSession.call_tool

    async def recording_call_tool(self: _FakeClientSession, *args: object, **kwargs: object) -> CallToolResult:
        # The SDK's context stream snapshots exactly this context when the call is sent.
        call_contexts.append(contextvars.copy_context())
        return await original_call_tool(self, *args, **kwargs)

    monkeypatch.setattr(_FakeClientSession, "call_tool", recording_call_tool)
    manager = MCPServerManager(_runtime_paths(tmp_path))
    await manager.sync_servers(_ConfigStub({"demo": MCPServerConfig(transport="stdio", command="npx")}))

    token = _TURN_OWNER.set(object())
    try:
        result = await manager.call_tool("demo", "echo", {"value": "ping"})
    finally:
        _TURN_OWNER.reset(token)

    assert result.content == "pong"
    [call_context] = call_contexts
    assert _TURN_OWNER not in call_context
    await manager.shutdown()


@pytest.mark.asyncio
async def test_unscoped_mcp_oauth_uses_installation_credential_and_session(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """An unscoped MCP server uses its installation-level SQLite OAuth credential."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    runtime_paths = _runtime_paths(tmp_path)
    credentials_manager = get_runtime_credentials_manager(runtime_paths)
    credentials_manager.save_credentials("mcp_demo_oauth_client", {"client_id": "public-client"})
    publish_oauth_credentials(
        mcp_oauth_provider("demo", _oauth_mcp_config()),
        {
            "token": "installation-token",
            "client_id": "public-client",
            "scopes": [],
            "_source": "oauth",
            "_oauth_provider": "mcp_demo",
        },
        credentials_manager=credentials_manager,
        worker_target=None,
    )
    manager = MCPServerManager(runtime_paths)
    await manager.sync_servers(_ConfigStub({"demo": _oauth_mcp_config()}))

    await manager.get_request_catalog(
        "demo",
        credentials_manager=credentials_manager,
        worker_target=None,
    )

    assert _FakeClientSession.transport_extra_headers == [{"Authorization": "Bearer installation-token"}]
    assert _scoped_worker_keys(manager) == {("unscoped", "global")}


@pytest.mark.asyncio
async def test_mcp_manager_rejects_stale_oauth_session_publication_and_retries_current_token(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A candidate built with stale headers must close before catalog publication or tool use."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    _FakeClientSession.planned_tool_results = [
        CallToolResult(content=[mcp_types.TextContent(type="text", text="pong-b")]),
    ]
    runtime_paths = _runtime_paths(tmp_path)
    worker_target = _worker_target("@alice:example.test")
    _save_mcp_oauth_credentials(runtime_paths, worker_target, "account-a-token")
    credentials_manager = get_runtime_credentials_manager(runtime_paths)
    manager = MCPServerManager(runtime_paths)
    await manager.sync_servers(_ConfigStub({"demo": _oauth_mcp_config()}))
    original_connect = manager._connect_and_discover
    original_call = manager._call_tool_once_or_reconnect
    changed_during_first_connect = False
    replacement_task: asyncio.Task[None] | None = None
    credential_context = manager._oauth_credential_context(
        manager._require_state("demo"),
        worker_target=worker_target,
        credentials_manager=credentials_manager,
    )

    async def connect_with_authorization_change(
        state: MCPServerState,
        *,
        auth_headers: Mapping[str, str] | None = None,
    ) -> MCPServerCatalog:
        nonlocal changed_during_first_connect, replacement_task
        catalog = await original_connect(state, auth_headers=auth_headers)
        if not changed_during_first_connect:
            changed_during_first_connect = True
            replacement_task = asyncio.create_task(replace_credentials())
        return catalog

    async def replace_credentials() -> None:
        await _publish_oauth_credentials(
            credential_context,
            {
                "token": "account-b-token",
                "client_id": "public-client",
                "scopes": [],
                "_source": "oauth",
                "_oauth_provider": "mcp_demo",
            },
        )

    async def call_after_authorization_change(
        state: MCPServerState,
        remote_tool_name: str,
        arguments: dict[str, object],
        *,
        timeout_seconds: float,
        authorization_lease: _MCPAuthorizationLease | None = None,
        include_tools: Collection[str] | None = None,
        exclude_tools: Collection[str] | None = None,
        before_dispatch: Callable[[], Awaitable[None]] | None = None,
    ) -> ToolValue:
        if replacement_task is not None:
            await replacement_task
        return await original_call(
            state,
            remote_tool_name,
            arguments,
            timeout_seconds=timeout_seconds,
            authorization_lease=authorization_lease,
            include_tools=include_tools,
            exclude_tools=exclude_tools,
            before_dispatch=before_dispatch,
        )

    monkeypatch.setattr(manager, "_connect_and_discover", connect_with_authorization_change)
    monkeypatch.setattr(manager, "_call_tool_once_or_reconnect", call_after_authorization_change)

    result = await manager.call_tool(
        "demo",
        "echo",
        {},
        credentials_manager=credentials_manager,
        worker_target=worker_target,
    )

    request_state = next(iter(manager._scoped_states.values()))
    account_b_hash = hashlib.sha256(b"account-b-token").hexdigest()
    assert result.content == "pong-b"
    assert _FakeClientSession.transport_extra_headers == [
        {"Authorization": "Bearer account-a-token"},
        {"Authorization": "Bearer account-b-token"},
    ]
    assert _FakeClientSession.sessions[0].closed is True
    assert _FakeClientSession.call_tool_invocation_count == 1
    assert request_state.oauth_lease_version is not None
    assert request_state.oauth_lease_version.token_hash == account_b_hash
    assert request_state.oauth_session_lease_version == request_state.oauth_lease_version


@pytest.mark.asyncio
async def test_mcp_manager_does_not_replay_ambiguous_call_after_authorization_change(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A failed remote dispatch on one account cannot be replayed after credential replacement."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("write")]
    _FakeClientSession.planned_tool_results = [
        BrokenPipeError("transport closed after dispatch"),
        CallToolResult(content=[mcp_types.TextContent(type="text", text="replayed")]),
    ]
    runtime_paths = _runtime_paths(tmp_path)
    worker_target = _worker_target("@alice:example.test")
    _save_mcp_oauth_credentials(runtime_paths, worker_target, "account-a-token")
    credentials_manager = get_runtime_credentials_manager(runtime_paths)
    manager = MCPServerManager(runtime_paths)
    await manager.sync_servers(_ConfigStub({"demo": _oauth_mcp_config()}))
    credential_context = manager._oauth_credential_context(
        manager._require_state("demo"),
        worker_target=worker_target,
        credentials_manager=credentials_manager,
    )
    original_refresh = manager._refresh_server_catalog
    replaced = False

    async def replace_before_reconnect(
        state: MCPServerState,
        *,
        notify: bool,
        expected_refresh_revision: int | None = None,
        authorization_lease: _MCPAuthorizationLease | None = None,
        request_refresh_stale: bool | None = None,
    ) -> bool:
        nonlocal replaced
        if expected_refresh_revision is not None and not replaced:
            replaced = True
            await _publish_oauth_credentials(
                credential_context,
                {
                    "token": "account-b-token",
                    "client_id": "public-client",
                    "scopes": [],
                    "_source": "oauth",
                    "_oauth_provider": "mcp_demo",
                },
            )
        return await original_refresh(
            state,
            notify=notify,
            expected_refresh_revision=expected_refresh_revision,
            authorization_lease=authorization_lease,
            request_refresh_stale=request_refresh_stale,
        )

    monkeypatch.setattr(manager, "_refresh_server_catalog", replace_before_reconnect)

    with pytest.raises(MCPConnectionError, match="authorization changed after remote dispatch"):
        await manager.call_tool(
            "demo",
            "write",
            {"value": "once"},
            credentials_manager=credentials_manager,
            worker_target=worker_target,
        )

    assert replaced is True
    assert _FakeClientSession.call_tool_invocation_count == 1


@pytest.mark.asyncio
async def test_mcp_manager_does_not_replay_when_authorization_changes_during_rejection_classification(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Authorization drift discovered after dispatch must require manual retry without replay."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("write")]
    _FakeClientSession.planned_tool_results = [
        BrokenPipeError("transport closed after dispatch"),
        CallToolResult(content=[mcp_types.TextContent(type="text", text="replayed")]),
    ]
    runtime_paths = _runtime_paths(tmp_path)
    worker_target = _worker_target("@alice:example.test")
    _save_mcp_oauth_credentials(runtime_paths, worker_target, "account-a-token")
    credentials_manager = get_runtime_credentials_manager(runtime_paths)
    manager = MCPServerManager(runtime_paths)
    await manager.sync_servers(_ConfigStub({"demo": _oauth_mcp_config()}))

    async def authorization_changed_after_dispatch(
        _state: MCPServerState,
        _authorization_lease: _MCPAuthorizationLease,
        exc: BaseException | None = None,
    ) -> None:
        if exc is not None:
            raise _MCPAuthorizationChangedError

    monkeypatch.setattr(manager, "_oauth_transport_rejection", authorization_changed_after_dispatch)

    with pytest.raises(MCPConnectionError, match="authorization changed after remote dispatch"):
        await manager.call_tool(
            "demo",
            "write",
            {"value": "once"},
            credentials_manager=credentials_manager,
            worker_target=worker_target,
        )

    assert _FakeClientSession.call_tool_invocation_count == 1


@pytest.mark.asyncio
async def test_mcp_manager_logs_rejected_oauth_refresh_and_requires_reconnect(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Rejected refreshes retain safe diagnostics and reconnect without rereading credentials."""
    runtime_paths = _runtime_paths(tmp_path)
    worker_target = _worker_target("@alice:example.test")
    _save_expiring_mcp_oauth_credentials(
        runtime_paths,
        worker_target,
        token="expired-access-token-secret",  # noqa: S106
        refresh_token="stored-refresh-token-secret",  # noqa: S106
        expires_at=900.0,
    )
    credentials_manager = get_runtime_credentials_manager(runtime_paths)
    manager = MCPServerManager(runtime_paths)
    await manager.sync_servers(_ConfigStub({"demo": _oauth_mcp_config()}))

    class RejectingOAuth2Client:
        def __init__(self, **_kwargs: object) -> None:
            pass

        async def __aenter__(self) -> RejectingOAuth2Client:
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

        def register_compliance_hook(self, _hook_type: str, _hook: object) -> None:
            return None

        async def refresh_token(self, _url: str, **_kwargs: object) -> dict[str, object]:
            error = " Invalid_Grant "
            description = "refresh grant rejected: provider-token-value"
            raise OAuthError(error, description)

    async def fail_diagnostic_load(_context: OAuthCredentialContext) -> object:
        message = "diagnostic credential storage is unavailable"
        raise OAuthProviderError(message)

    monkeypatch.setattr("authlib.integrations.httpx_client.AsyncOAuth2Client", RejectingOAuth2Client)
    monkeypatch.setattr("mindroom.mcp.manager.load_oauth_credentials_snapshot", fail_diagnostic_load)

    with patch("mindroom.mcp.manager.logger") as mock_logger, pytest.raises(OAuthConnectionRequired) as exc_info:
        await manager.get_request_catalog(
            "demo",
            credentials_manager=credentials_manager,
            worker_target=worker_target,
        )

    assert "session for this agent expired or is no longer valid" in str(exc_info.value)
    assert exc_info.value.reason == "refresh_rejected"
    assert oauth_connection_required_payload(exc_info.value)["reason"] == "refresh_rejected"
    warning_call = mock_logger.warning.call_args
    assert warning_call is not None
    assert warning_call.args == ("MCP OAuth token refresh failed",)
    assert warning_call.kwargs == {
        "provider_id": "mcp_demo",
        "server_id": "demo",
        "has_refresh_token": True,
        "expires_at": 900.0,
        "error_type": "OAuthRefreshRejectedError",
        "refresh_rejected": True,
    }


@pytest.mark.asyncio
async def test_mcp_manager_does_not_reread_credentials_after_transient_refresh_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Diagnostic storage reads must not mask the sanitized retry error or discard credentials."""
    runtime_paths = _runtime_paths(tmp_path)
    worker_target = _worker_target("@alice:example.test")
    _save_mcp_oauth_credentials(runtime_paths, worker_target, "retained-token")
    credentials_manager = get_runtime_credentials_manager(runtime_paths)
    manager = MCPServerManager(runtime_paths)
    await manager.sync_servers(_ConfigStub({"demo": _oauth_mcp_config()}))
    state = manager._states["demo"]
    credential_context = manager._oauth_credential_context(
        state,
        worker_target=worker_target,
        credentials_manager=credentials_manager,
    )
    leaked_detail = "provider unavailable with secret detail"

    async def fail_refresh(_context: OAuthCredentialContext) -> object:
        raise OAuthProviderError(leaked_detail, oauth_error="temporarily_unavailable")

    async def fail_diagnostic_load(_context: OAuthCredentialContext) -> object:
        message = "diagnostic credential storage is unavailable"
        raise OAuthProviderError(message)

    logger = _CapturingLogger()
    monkeypatch.setattr("mindroom.mcp.manager.refresh_oauth_credentials_with_result", fail_refresh)
    monkeypatch.setattr("mindroom.mcp.manager.load_oauth_credentials_snapshot", fail_diagnostic_load)
    monkeypatch.setattr("mindroom.mcp.manager.logger", logger)

    with pytest.raises(MCPConnectionError, match=r"OAuth token refresh failed.*retry shortly") as exc_info:
        await manager._oauth_authorization_material(state, credential_context=credential_context)

    assert exc_info.value.server_id == "demo"
    assert "connect_url" not in str(exc_info.value)
    assert "http" not in str(exc_info.value)
    assert leaked_detail not in str(exc_info.value)
    assert (await load_oauth_credentials_snapshot(credential_context)).credentials is not None
    assert logger.warning_calls == [
        (
            "MCP OAuth token refresh failed",
            {
                "provider_id": "mcp_demo",
                "server_id": "demo",
                "has_refresh_token": None,
                "expires_at": None,
                "error_type": "OAuthProviderError",
                "refresh_rejected": False,
            },
        ),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "function_name",
    ["demo_connection_status", "demo_list_tools", "demo_call_tool"],
)
@pytest.mark.parametrize("oauth_error", ["server_error", "temporarily_unavailable"])
async def test_mcp_bridge_preserves_credentials_and_retries_transient_refresh_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    function_name: str,
    oauth_error: str,
) -> None:
    """Transient refresh errors must not reconnect, dispatch tools, or prevent a later retry."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    _FakeClientSession.planned_tool_results = [
        CallToolResult(content=[mcp_types.TextContent(type="text", text="pong")]),
    ]
    runtime_paths = _runtime_paths(tmp_path)
    worker_target = _worker_target("@alice:example.test")
    _save_expiring_mcp_oauth_credentials(
        runtime_paths,
        worker_target,
        token="expired-access-token",  # noqa: S106
        refresh_token="retained-refresh-token",  # noqa: S106
        expires_at=time.time() - 60,
    )
    credentials_manager = get_runtime_credentials_manager(runtime_paths)
    manager = MCPServerManager(runtime_paths)
    server_config = _oauth_mcp_config()
    await manager.sync_servers(_ConfigStub({"demo": server_config}))
    provider_detail = "provider-controlled detail"
    refresh_calls = 0

    class RecoveringOAuth2Client:
        def __init__(self, **_kwargs: object) -> None:
            pass

        async def __aenter__(self) -> RecoveringOAuth2Client:
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

        def register_compliance_hook(self, _hook_type: str, _hook: object) -> None:
            return None

        async def refresh_token(self, _url: str, **_kwargs: object) -> dict[str, object]:
            nonlocal refresh_calls
            refresh_calls += 1
            if refresh_calls == 1:
                raise OAuthError(oauth_error, provider_detail)
            return {
                "access_token": "refreshed-access-token",
                "refresh_token": "refreshed-refresh-token",
                "expires_in": 300,
            }

    monkeypatch.setattr("authlib.integrations.httpx_client.AsyncOAuth2Client", RecoveringOAuth2Client)
    toolkit = MindRoomMCPToolkit(
        server_id="demo",
        manager=manager,
        catalog=None,
        server_config=server_config,
        runtime_paths=runtime_paths,
        credentials_manager=credentials_manager,
        worker_target=worker_target,
    )
    credential_context = manager._oauth_credential_context(
        manager._states["demo"],
        worker_target=worker_target,
        credentials_manager=credentials_manager,
    )
    function = toolkit.functions[function_name]
    arguments = {"tool_name": "echo", "arguments": {}} if function_name == "demo_call_tool" else {}
    initial_snapshot = await load_oauth_credentials_snapshot(credential_context)
    try:
        with pytest.raises(MCPConnectionError, match=r"OAuth token refresh failed.*retry shortly") as exc_info:
            await function(**arguments)

        assert refresh_calls == 1
        assert _FakeClientSession.sessions == []
        assert _FakeClientSession.call_tool_invocation_count == 0
        assert (await load_oauth_credentials_snapshot(credential_context)) == initial_snapshot
        assert all(
            detail not in str(exc_info.value)
            for detail in (provider_detail, "oauth_connection_required", "connect_url", "http")
        )

        result = await function(**arguments)
        assert refresh_calls == 2
        if function_name == "demo_call_tool":
            assert result.content == "pong"
            assert _FakeClientSession.call_tool_invocation_count == 1
        else:
            payload = json.loads(result)
            assert payload["server_id"] == "demo"
            assert not {"oauth_connection_required", "connect_url"} & payload.keys()
            if function_name == "demo_connection_status":
                assert payload["connected"] is True
            else:
                assert [tool["name"] for tool in payload["tools"]] == ["echo"]
            assert _FakeClientSession.call_tool_invocation_count == 0
        refreshed_credentials = (await load_oauth_credentials_snapshot(credential_context)).credentials
        assert refreshed_credentials is not None
        assert refreshed_credentials["token"] == "refreshed-access-token"  # noqa: S105
        assert refreshed_credentials["refresh_token"] == "refreshed-refresh-token"  # noqa: S105
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("unreadable_kind", ["corrupt_plaintext", "wrong_key"])
@pytest.mark.parametrize(
    "function_name",
    ["demo_connection_status", "demo_list_tools", "demo_call_tool"],
)
async def test_mcp_bridge_returns_reset_guidance_for_unreadable_credentials(
    tmp_path: Path,
    unreadable_kind: str,
    function_name: str,
) -> None:
    """Every MCP bridge entrypoint must route unreadable state to the reset flow."""
    active_key = base64.urlsafe_b64encode(b"a" * 32).decode()
    wrong_key = base64.urlsafe_b64encode(b"b" * 32).decode()
    runtime_paths = _runtime_paths(
        tmp_path,
        {"MINDROOM_CREDENTIALS_ENCRYPTION_KEY": active_key},
    )
    worker_target = _worker_target("@alice:example.test")
    credentials_manager = get_runtime_credentials_manager(runtime_paths)
    credentials_manager.save_credentials("mcp_demo_oauth_client", {"client_id": "public-client"})
    credentials = {
        "token": "unreadable-access-token",
        "client_id": "public-client",
        "scopes": [],
        "_source": "oauth",
        "_oauth_provider": "mcp_demo",
    }
    server_config = _oauth_mcp_config()
    provider = mcp_oauth_provider("demo", server_config)
    if unreadable_kind == "wrong_key":
        wrong_key_manager = CredentialsManager(
            credentials_manager.base_path,
            shared_base_path=credentials_manager.shared_base_path,
            encryption_key=wrong_key,
        )
        publish_oauth_credentials(
            provider,
            credentials,
            credentials_manager=wrong_key_manager,
            worker_target=worker_target,
        )
    else:
        publish_oauth_credentials(
            provider,
            credentials,
            credentials_manager=credentials_manager,
            worker_target=worker_target,
        )
        context = OAuthCredentialContext(
            provider=provider,
            runtime_paths=runtime_paths,
            credentials_manager=credentials_manager,
            worker_target=worker_target,
        )
        corrupt_oauth_credential_payload(_oauth_credential_database_path(context), b"corrupt-plaintext-secret")

    manager = MCPServerManager(runtime_paths)
    await manager.sync_servers(_ConfigStub({"demo": server_config}))
    toolkit = MindRoomMCPToolkit(
        server_id="demo",
        manager=manager,
        catalog=None,
        server_config=server_config,
        runtime_paths=runtime_paths,
        credentials_manager=credentials_manager,
        worker_target=worker_target,
    )
    function = toolkit.functions[function_name]
    try:
        if function_name == "demo_call_tool":
            result = await function(tool_name="echo", arguments={})
        else:
            result = await function()
    finally:
        await manager.shutdown()

    payload = json.loads(result)
    assert payload["oauth_connection_required"] is True
    assert payload["provider"] == "mcp_demo"
    assert payload["reason"] == "reset_required"
    assert payload["reset_required"] is True
    assert payload["connect_url"] is None
    assert "authenticated MindRoom dashboard" in payload["error"]
    assert "reset_oauth_connection" not in payload["error"]


@pytest.mark.asyncio
@pytest.mark.parametrize("reset", [False, True], ids=["replace", "reset"])
async def test_oauth_change_during_dispatch_callback_never_uses_stale_session(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    reset: bool,
) -> None:
    """Gateway admission may wait, so upstream credential authority must be checked afterward."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    _FakeClientSession.planned_tool_results = [
        CallToolResult(content=[mcp_types.TextContent(type="text", text="pong")]),
    ]
    runtime_paths = _runtime_paths(tmp_path)
    worker_target = _worker_target("@alice:example.test")
    _save_mcp_oauth_credentials(runtime_paths, worker_target, "old-token")
    credentials_manager = get_runtime_credentials_manager(runtime_paths)
    manager = MCPServerManager(runtime_paths)
    entered, release = asyncio.Event(), asyncio.Event()

    async def before_dispatch() -> None:
        entered.set()
        await release.wait()

    try:
        await manager.sync_servers(_ConfigStub({"demo": _oauth_mcp_config()}))
        await manager.get_request_catalog("demo", credentials_manager=credentials_manager, worker_target=worker_target)
        old_session = _FakeClientSession.sessions[-1]
        credential_context = manager._oauth_credential_context(
            manager._require_state("demo"),
            worker_target=worker_target,
            credentials_manager=credentials_manager,
        )
        pending = asyncio.create_task(
            manager.call_tool(
                "demo",
                "echo",
                {},
                credentials_manager=credentials_manager,
                worker_target=worker_target,
                before_dispatch=before_dispatch,
            ),
        )
        try:
            await asyncio.wait_for(entered.wait(), timeout=10)
            if reset:
                async with oauth_credential_transaction(credential_context) as transaction:
                    await transaction.reset(operation_id=None)
                    await transaction.commit()
            else:
                _save_mcp_oauth_credentials(runtime_paths, worker_target, "new-token")
        finally:
            release.set()
        if reset:
            with pytest.raises(OAuthConnectionRequired):
                await asyncio.wait_for(pending, timeout=10)
            assert _FakeClientSession.call_tool_invocation_count == 0
        else:
            assert (await asyncio.wait_for(pending, timeout=10)).content == "pong"
            assert old_session.closed
            assert _FakeClientSession.sessions[-1] is not old_session
            assert _FakeClientSession.transport_extra_headers[-1] == {"Authorization": "Bearer new-token"}
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_terminal_oauth_refresh_rejection_disconnects_and_evicts_cached_session(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A deleted terminal credential must not leave its old bearer session callable."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    runtime_paths = _runtime_paths(tmp_path)
    worker_target = _worker_target("@alice:example.test")
    _save_mcp_oauth_credentials(runtime_paths, worker_target, "stale-account-token")
    credentials_manager = get_runtime_credentials_manager(runtime_paths)
    manager = MCPServerManager(runtime_paths)
    await manager.sync_servers(_ConfigStub({"demo": _oauth_mcp_config()}))
    await manager.get_request_catalog(
        "demo",
        credentials_manager=credentials_manager,
        worker_target=worker_target,
    )
    cached_session = _FakeClientSession.sessions[-1]

    async def reject_refresh(_context: OAuthCredentialContext) -> object:
        message = "dead refresh grant"
        raise OAuthRefreshRejectedError(message, oauth_error=INVALID_GRANT)

    monkeypatch.setattr("mindroom.mcp.manager.refresh_oauth_credentials_with_result", reject_refresh)

    with pytest.raises(OAuthConnectionRequired):
        await manager.get_request_catalog(
            "demo",
            credentials_manager=credentials_manager,
            worker_target=worker_target,
        )

    assert cached_session.closed is True
    assert manager._scoped_states == {}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "dispatch_error",
    [BrokenPipeError("Connection closed"), SdkMCPError(mcp_types.REQUEST_TIMEOUT, "Request 'tools/call' timed out")],
    ids=["connection-closed", "request-timeout"],
)
async def test_mcp_http_401_disconnects_without_replaying_ambiguous_tool_call(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    dispatch_error: Exception,
) -> None:
    """A structured bearer rejection takes precedence even when only the request timed out."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    _FakeClientSession.planned_tool_results = [dispatch_error]
    runtime_paths = _runtime_paths(tmp_path)
    worker_target = _worker_target("@alice:example.test")
    _save_mcp_oauth_credentials(runtime_paths, worker_target, "rejected-token")
    credentials_manager = get_runtime_credentials_manager(runtime_paths)
    manager = MCPServerManager(runtime_paths)
    await manager.sync_servers(_ConfigStub({"demo": _oauth_mcp_config()}))
    await manager.get_request_catalog(
        "demo",
        credentials_manager=credentials_manager,
        worker_target=worker_target,
    )
    cached_session = _FakeClientSession.sessions[-1]
    _FakeClientSession.reject_authorization_on_tool_error = True

    with pytest.raises(OAuthConnectionRequired) as exc_info:
        await manager.call_tool(
            "demo",
            "echo",
            {},
            credentials_manager=credentials_manager,
            worker_target=worker_target,
        )

    assert exc_info.value.reason == "access_rejected"
    expected_cause = MCPTimeoutError if isinstance(dispatch_error, SdkMCPError) else MCPConnectionError
    assert isinstance(exc_info.value.__cause__, expected_cause)
    assert exc_info.value.__cause__.__cause__ is dispatch_error
    assert _FakeClientSession.call_tool_invocation_count == 1
    assert cached_session.closed is True
    assert manager._scoped_states == {}


@pytest.mark.asyncio
async def test_mcp_catalog_retires_live_streamable_http_session_after_late_401(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A cancellation POST can reject the bearer after the timeout without closing the writer."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    _FakeClientSession.planned_tool_results = [SdkMCPError(mcp_types.REQUEST_TIMEOUT, "tool request timed out")]
    runtime_paths = _runtime_paths(tmp_path)
    worker_target = _worker_target("@alice:example.test")
    _save_mcp_oauth_credentials(runtime_paths, worker_target, "first-token")
    credentials_manager = get_runtime_credentials_manager(runtime_paths)
    manager = MCPServerManager(runtime_paths)

    async def request_catalog() -> MCPServerCatalog:
        return await manager.get_request_catalog(
            "demo",
            credentials_manager=credentials_manager,
            worker_target=worker_target,
        )

    try:
        await manager.sync_servers(_ConfigStub({"demo": _oauth_mcp_config()}))
        catalog = await request_catalog()
        rejected_state = next(iter(manager._scoped_states.values()))
        first_session = _FakeClientSession.sessions[0]
        with pytest.raises(MCPTimeoutError):
            await manager.call_tool(
                "demo",
                "echo",
                {},
                credentials_manager=credentials_manager,
                worker_target=worker_target,
            )

        _FakeClientSession.authorization_rejected = True
        assert mcp_manager_module._session_is_alive(rejected_state)
        with pytest.raises(OAuthConnectionRequired) as exc:
            await request_catalog()
        assert exc.value.reason == "access_rejected"
        assert first_session.closed
        assert rejected_state.retired
        assert manager._scoped_states == {}
        assert _FakeClientSession.sessions == [first_session]

        _save_mcp_oauth_credentials(runtime_paths, worker_target, "rotated-token")
        _FakeClientSession.authorization_rejected = False
        assert await request_catalog() == catalog
        assert _FakeClientSession.transport_extra_headers == [
            {"Authorization": "Bearer first-token"},
            {"Authorization": "Bearer rotated-token"},
        ]
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_mcp_discovery_http_401_returns_reconnect_and_evicts_requester_state(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A bearer rejection hidden during discovery remains a requester-scoped reconnect failure."""
    _patch_manager(monkeypatch)
    _FakeClientSession.authorization_rejected = True

    async def fail_list_tools(
        _self: object,
        cursor: str | None = None,
    ) -> ListToolsResult:
        del cursor
        connection_closed = "Connection closed"
        raise BrokenPipeError(connection_closed)

    monkeypatch.setattr(_FakeClientSession, "list_tools", fail_list_tools)
    runtime_paths = _runtime_paths(tmp_path)
    worker_target = _worker_target("@alice:example.test")
    _save_mcp_oauth_credentials(runtime_paths, worker_target, "rejected-token")
    credentials_manager = get_runtime_credentials_manager(runtime_paths)
    manager = MCPServerManager(runtime_paths)
    await manager.sync_servers(_ConfigStub({"demo": _oauth_mcp_config()}))

    with pytest.raises(OAuthConnectionRequired) as exc_info:
        await manager.get_request_catalog(
            "demo",
            credentials_manager=credentials_manager,
            worker_target=worker_target,
        )

    assert exc_info.value.reason == "access_rejected"
    assert manager._scoped_states == {}
    assert _FakeClientSession.sessions[0].closed is True


@pytest.mark.asyncio
async def test_terminal_oauth_refresh_rejection_finishes_cleanup_before_cancellation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Caller cancellation must not orphan an evicted terminal-rejection session."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    runtime_paths = _runtime_paths(tmp_path)
    worker_target = _worker_target("@alice:example.test")
    _save_mcp_oauth_credentials(runtime_paths, worker_target, "stale-account-token")
    credentials_manager = get_runtime_credentials_manager(runtime_paths)
    manager = MCPServerManager(runtime_paths)
    await manager.sync_servers(_ConfigStub({"demo": _oauth_mcp_config()}))
    await manager.get_request_catalog(
        "demo",
        credentials_manager=credentials_manager,
        worker_target=worker_target,
    )
    cached_session = _FakeClientSession.sessions[-1]
    cleanup_started = asyncio.Event()
    allow_cleanup = asyncio.Event()
    original_disconnect = manager._disconnect_state

    async def reject_refresh(_context: OAuthCredentialContext) -> object:
        message = "dead refresh grant"
        raise OAuthRefreshRejectedError(message, oauth_error=INVALID_GRANT)

    async def delayed_disconnect(state: MCPServerState) -> None:
        cleanup_started.set()
        await allow_cleanup.wait()
        await original_disconnect(state)

    monkeypatch.setattr("mindroom.mcp.manager.refresh_oauth_credentials_with_result", reject_refresh)
    monkeypatch.setattr(manager, "_disconnect_state", delayed_disconnect)
    request = asyncio.create_task(
        manager.get_request_catalog(
            "demo",
            credentials_manager=credentials_manager,
            worker_target=worker_target,
        ),
    )
    await cleanup_started.wait()
    request.cancel()
    await asyncio.sleep(0)
    assert request.done() is False
    allow_cleanup.set()

    with pytest.raises(asyncio.CancelledError):
        await request
    assert cached_session.closed is True
    assert manager._scoped_states == {}


@pytest.mark.asyncio
async def test_oauth_discovery_failure_surfaces_without_authorization_retry_loop(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Endpoint failure remains authoritative after disconnect clears the session lease."""
    runtime_paths = _runtime_paths(tmp_path)
    worker_target = _worker_target("@alice:example.test")
    _save_mcp_oauth_credentials(runtime_paths, worker_target, "alice-token")
    credentials_manager = get_runtime_credentials_manager(runtime_paths)
    manager = MCPServerManager(runtime_paths)
    await manager.sync_servers(_ConfigStub({"demo": _oauth_mcp_config()}))
    connect_calls = 0

    async def fail_discovery(*_args: object, **_kwargs: object) -> MCPServerCatalog:
        nonlocal connect_calls
        connect_calls += 1
        server_id = "demo"
        message = "endpoint unavailable"
        raise MCPConnectionError(server_id, message)

    monkeypatch.setattr(manager, "_connect_and_discover", fail_discovery)

    with pytest.raises(MCPConnectionError, match="endpoint unavailable"):
        await asyncio.wait_for(
            manager.call_tool(
                "demo",
                "echo",
                {},
                credentials_manager=credentials_manager,
                worker_target=worker_target,
            ),
            timeout=1,
        )

    assert connect_calls == 1


@pytest.mark.asyncio
async def test_mcp_manager_logs_successful_oauth_refresh_and_persists_credentials(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Successful MCP OAuth refreshes should update storage and emit one refresh log line."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    runtime_paths = _runtime_paths(tmp_path)
    worker_target = _worker_target("@alice:example.test")
    _save_expiring_mcp_oauth_credentials(
        runtime_paths,
        worker_target,
        token="expired-access-token",  # noqa: S106
        refresh_token="stored-refresh-token",  # noqa: S106
        expires_at=900.0,
    )
    credentials_manager = get_runtime_credentials_manager(runtime_paths)
    manager = MCPServerManager(runtime_paths)
    await manager.sync_servers(_ConfigStub({"demo": _oauth_mcp_config()}))

    class RefreshingOAuth2Client:
        def __init__(self, **_kwargs: object) -> None:
            pass

        async def __aenter__(self) -> RefreshingOAuth2Client:
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

        def register_compliance_hook(self, _hook_type: str, _hook: object) -> None:
            return None

        async def refresh_token(self, _url: str, **_kwargs: object) -> dict[str, object]:
            return {
                "access_token": "refreshed-access-token",
                "refresh_token": "refreshed-refresh-token",
                "expires_in": 300,
            }

    monkeypatch.setattr("authlib.integrations.httpx_client.AsyncOAuth2Client", RefreshingOAuth2Client)
    monkeypatch.setattr("mindroom.oauth.providers.time.time", lambda: 1000.0)

    with patch("mindroom.mcp.manager.logger") as mock_logger:
        catalog = await manager.get_request_catalog(
            "demo",
            credentials_manager=credentials_manager,
            worker_target=worker_target,
        )

    credential_context = manager._oauth_credential_context(
        manager._require_state("demo"),
        worker_target=worker_target,
        credentials_manager=credentials_manager,
    )
    refreshed_credentials = (await load_oauth_credentials_snapshot(credential_context)).credentials
    assert refreshed_credentials is not None
    assert refreshed_credentials["token"] == "refreshed-access-token"  # noqa: S105
    assert refreshed_credentials["refresh_token"] == "refreshed-refresh-token"  # noqa: S105
    assert refreshed_credentials["expires_at"] == 1300.0
    assert [tool.remote_name for tool in catalog.tools] == ["echo"]
    assert _FakeClientSession.transport_extra_headers == [{"Authorization": "Bearer refreshed-access-token"}]
    assert any(
        call.args == ("MCP OAuth token refreshed",)
        and call.kwargs == {"provider_id": "mcp_demo", "server_id": "demo", "expires_at": 1300.0}
        for call in mock_logger.info.call_args_list
    )


@pytest.mark.asyncio
async def test_mcp_manager_does_not_eagerly_load_oauth_credentials_for_success_logging(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Successful OAuth resolution should not do a second load just for failure diagnostics."""
    runtime_paths = _runtime_paths(tmp_path)
    worker_target = _worker_target("@alice:example.test", worker_scope="user")
    _save_mcp_oauth_credentials(runtime_paths, worker_target, ACCESS_0, expires_at=time.time() + 3600)
    credentials_manager = get_runtime_credentials_manager(runtime_paths)
    manager = MCPServerManager(runtime_paths)
    await manager.sync_servers(_ConfigStub({"demo": _oauth_mcp_config()}))

    def fail_eager_diagnostic_load(*_args: object, **_kwargs: object) -> dict[str, Any]:
        pytest.fail("manager should not eagerly load credentials only for failure logging")

    monkeypatch.setattr("mindroom.mcp.manager.load_oauth_credentials_snapshot", fail_eager_diagnostic_load)

    access_token, _generation = await manager._oauth_authorization_material(
        manager._require_state("demo"),
        credential_context=manager._oauth_credential_context(
            manager._require_state("demo"),
            worker_target=worker_target,
            credentials_manager=credentials_manager,
        ),
    )

    assert access_token == ACCESS_0


@pytest.mark.asyncio
async def test_mcp_manager_serializes_oauth_refresh_read_modify_write_per_scope(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Concurrent refreshes for one credential scope should share one persisted rotation head."""
    runtime_paths = _runtime_paths(tmp_path)
    worker_target = _shared_worker_target("@alice:example.test")
    credential_target = _worker_target("@alice:example.test", worker_scope="user")
    _save_mcp_oauth_credentials(
        runtime_paths,
        credential_target,
        ACCESS_0,
        refresh_token=CHAIN_0,
        expires_at=900.0,
    )
    manager = MCPServerManager(runtime_paths)
    await manager.sync_servers(_ConfigStub({"demo": _oauth_mcp_config()}))
    credentials_manager = get_runtime_credentials_manager(runtime_paths)
    seen_refresh_tokens: list[str] = []
    active_refreshes = 0
    max_active_refreshes = 0

    async def refresh(credentials: Mapping[str, Any]) -> dict[str, Any] | None:
        nonlocal active_refreshes, max_active_refreshes
        if not _refresh_needed(credentials):
            return None
        refresh_token = str(credentials["refresh_token"])
        seen_refresh_tokens.append(refresh_token)
        active_refreshes += 1
        max_active_refreshes = max(max_active_refreshes, active_refreshes)
        await asyncio.sleep(0.05)
        active_refreshes -= 1
        if refresh_token == CHAIN_0:
            return _refreshed_credentials(CHAIN_1)
        if refresh_token == CHAIN_1:
            return _refreshed_credentials(CHAIN_2)
        pytest.fail(f"unexpected refresh token: {refresh_token}")

    provider = _FakeMcpOAuthProvider(refresh)
    monkeypatch.setattr("mindroom.mcp.manager.mcp_oauth_provider", lambda *_args: provider)
    state = manager._require_state("demo")
    credential_context = manager._oauth_credential_context(
        state,
        worker_target=worker_target,
        credentials_manager=credentials_manager,
    )

    with patch("mindroom.mcp.manager.logger") as mock_logger:
        first_result, second_result = await asyncio.gather(
            manager._oauth_authorization_material(state, credential_context=credential_context),
            manager._oauth_authorization_material(state, credential_context=credential_context),
        )
    first_token, _first_generation = first_result
    second_token, _second_generation = second_result

    stored_credentials = (await load_oauth_credentials_snapshot(credential_context)).credentials
    assert first_token == ACCESS_1
    assert second_token == ACCESS_1
    assert stored_credentials is not None
    assert stored_credentials["refresh_token"] == CHAIN_1
    assert _rotation_index(CHAIN_1) - _rotation_index(stored_credentials["refresh_token"]) < 2
    assert seen_refresh_tokens == [CHAIN_0]
    assert max_active_refreshes == 1
    refresh_log_calls = [
        call for call in mock_logger.info.call_args_list if call.args == ("MCP OAuth token refreshed",)
    ]
    assert len(refresh_log_calls) == 1


@pytest.mark.asyncio
async def test_mcp_manager_surfaces_connection_required_for_terminal_oauth_refresh_rejection(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A dead refresh token should not retry indefinitely when storage has no newer token."""
    runtime_paths = _runtime_paths(tmp_path)
    worker_target = _shared_worker_target("@alice:example.test")
    credential_target = _worker_target("@alice:example.test", worker_scope="user")
    _save_mcp_oauth_credentials(
        runtime_paths,
        credential_target,
        ACCESS_0,
        refresh_token=CHAIN_0,
        expires_at=900.0,
    )
    credentials_manager = get_runtime_credentials_manager(runtime_paths)
    manager = MCPServerManager(runtime_paths)
    await manager.sync_servers(_ConfigStub({"demo": _oauth_mcp_config()}))
    seen_refresh_tokens: list[str] = []

    async def refresh(credentials: Mapping[str, Any]) -> dict[str, Any] | None:
        seen_refresh_tokens.append(str(credentials["refresh_token"]))
        message = INVALID_ROTATION
        raise OAuthRefreshRejectedError(message, oauth_error=INVALID_ROTATION)

    provider = _FakeMcpOAuthProvider(refresh)
    monkeypatch.setattr("mindroom.mcp.manager.mcp_oauth_provider", lambda *_args: provider)

    with pytest.raises(OAuthConnectionRequired) as exc_info:
        await manager._oauth_authorization_material(
            manager._require_state("demo"),
            credential_context=manager._oauth_credential_context(
                manager._require_state("demo"),
                worker_target=worker_target,
                credentials_manager=credentials_manager,
            ),
        )

    assert exc_info.value.reason == "refresh_rejected"
    assert len(seen_refresh_tokens) == 1
    assert seen_refresh_tokens == [CHAIN_0]


@pytest.mark.asyncio
async def test_scoped_oauth_refresh_lock_releases_after_noop_returns(
    tmp_path: Path,
) -> None:
    """The per-scope refresh lock should release after missing or unusable credentials."""
    runtime_paths = _runtime_paths(tmp_path)
    worker_target = _shared_worker_target("@alice:example.test")
    credentials_manager = get_runtime_credentials_manager(runtime_paths)
    refresh_calls = 0

    async def refresh(_credentials: Mapping[str, Any]) -> dict[str, Any] | None:
        nonlocal refresh_calls
        refresh_calls += 1
        return _refreshed_credentials(CHAIN_1)

    provider = _FakeMcpOAuthProvider(refresh)
    context = OAuthCredentialContext(
        provider=provider,
        runtime_paths=runtime_paths,
        credentials_manager=credentials_manager,
        worker_target=worker_target,
    )

    missing_credentials = await asyncio.wait_for(
        refresh_oauth_credentials(context),
        timeout=1,
    )
    assert missing_credentials is None

    await _publish_oauth_credentials(
        context,
        {
            "token": ACCESS_0,
            "refresh_token": CHAIN_0,
            "client_id": "wrong-client",
            "scopes": [],
            "_source": "oauth",
            "_oauth_provider": "mcp_demo",
            "expires_at": 900.0,
        },
    )
    unusable_credentials = await asyncio.wait_for(
        refresh_oauth_credentials(context),
        timeout=1,
    )
    assert unusable_credentials is not None
    assert unusable_credentials["client_id"] == "wrong-client"

    await _publish_oauth_credentials(
        context,
        {
            "token": ACCESS_0,
            "refresh_token": CHAIN_0,
            "client_id": "public-client",
            "scopes": [],
            "_source": "oauth",
            "_oauth_provider": "mcp_demo",
            "expires_at": 900.0,
        },
    )
    refreshed_credentials = await asyncio.wait_for(
        refresh_oauth_credentials(context),
        timeout=1,
    )

    assert refreshed_credentials is not None
    assert refreshed_credentials["refresh_token"] == CHAIN_1
    assert refresh_calls == 1


@pytest.mark.asyncio
async def test_mcp_manager_preserves_non_rotating_oauth_refresh_tokens(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Providers that do not rotate refresh tokens should keep the existing token."""
    runtime_paths = _runtime_paths(tmp_path)
    worker_target = _shared_worker_target("@alice:example.test")
    credential_target = _worker_target("@alice:example.test", worker_scope="user")
    _save_mcp_oauth_credentials(
        runtime_paths,
        credential_target,
        ACCESS_0,
        refresh_token=CHAIN_0,
        expires_at=900.0,
    )
    credentials_manager = get_runtime_credentials_manager(runtime_paths)
    manager = MCPServerManager(runtime_paths)
    await manager.sync_servers(_ConfigStub({"demo": _oauth_mcp_config()}))

    async def refresh(credentials: Mapping[str, Any]) -> dict[str, Any] | None:
        assert credentials["refresh_token"] == CHAIN_0
        return _refreshed_credentials(CHAIN_0)

    provider = _FakeMcpOAuthProvider(refresh)
    monkeypatch.setattr("mindroom.mcp.manager.mcp_oauth_provider", lambda *_args: provider)

    credential_context = manager._oauth_credential_context(
        manager._require_state("demo"),
        worker_target=worker_target,
        credentials_manager=credentials_manager,
    )
    access_token, _generation = await manager._oauth_authorization_material(
        manager._require_state("demo"),
        credential_context=credential_context,
    )

    stored_credentials = (await load_oauth_credentials_snapshot(credential_context)).credentials
    assert access_token == ACCESS_0
    assert stored_credentials is not None
    assert stored_credentials["refresh_token"] == CHAIN_0


@pytest.mark.asyncio
async def test_mcp_manager_oauth_refresh_lock_is_per_scope(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Different credential scopes should refresh concurrently instead of sharing one global lock."""
    runtime_paths = _runtime_paths(tmp_path)
    alice_target = _worker_target("@alice:example.test")
    bob_target = _worker_target("@bob:example.test")
    _save_mcp_oauth_credentials(
        runtime_paths,
        alice_target,
        ALICE_ACCESS_0,
        refresh_token=ALICE_CHAIN_0,
        expires_at=900.0,
    )
    _save_mcp_oauth_credentials(
        runtime_paths,
        bob_target,
        BOB_ACCESS_0,
        refresh_token=BOB_CHAIN_0,
        expires_at=900.0,
    )
    credentials_manager = get_runtime_credentials_manager(runtime_paths)
    manager = MCPServerManager(runtime_paths)
    await manager.sync_servers(_ConfigStub({"demo": _oauth_mcp_config()}))
    both_refreshes_entered = threading.Event()
    release_refreshes = threading.Event()
    active_refreshes = 0
    max_active_refreshes = 0

    async def refresh(credentials: Mapping[str, Any]) -> dict[str, Any] | None:
        nonlocal active_refreshes, max_active_refreshes
        refresh_token = str(credentials["refresh_token"])
        active_refreshes += 1
        max_active_refreshes = max(max_active_refreshes, active_refreshes)
        if active_refreshes == 2:
            both_refreshes_entered.set()
        await asyncio.to_thread(both_refreshes_entered.wait)
        release_refreshes.set()
        active_refreshes -= 1
        if refresh_token == ALICE_CHAIN_0:
            return _refreshed_credentials(ALICE_CHAIN_0.replace("-0", "-1"))
        if refresh_token == BOB_CHAIN_0:
            return _refreshed_credentials(BOB_CHAIN_0.replace("-0", "-1"))
        pytest.fail(f"unexpected refresh token: {refresh_token}")

    provider = _FakeMcpOAuthProvider(refresh)
    monkeypatch.setattr("mindroom.mcp.manager.mcp_oauth_provider", lambda *_args: provider)
    state = manager._require_state("demo")
    alice_context = manager._oauth_credential_context(
        state,
        worker_target=alice_target,
        credentials_manager=credentials_manager,
    )
    bob_context = manager._oauth_credential_context(
        state,
        worker_target=bob_target,
        credentials_manager=credentials_manager,
    )

    alice_task = asyncio.create_task(
        manager._oauth_authorization_material(state, credential_context=alice_context),
    )
    bob_task = asyncio.create_task(
        manager._oauth_authorization_material(state, credential_context=bob_context),
    )
    await asyncio.to_thread(release_refreshes.wait)
    (alice_token, _alice_generation), (bob_token, _bob_generation) = await asyncio.gather(alice_task, bob_task)

    assert alice_token == ALICE_ACCESS_1
    assert bob_token == BOB_ACCESS_1
    assert max_active_refreshes == 2


@pytest.mark.asyncio
async def test_mcp_manager_serializes_requester_oauth_token_resolution(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Concurrent calls for one requester should share one locked OAuth state."""
    runtime_paths = _runtime_paths(tmp_path)
    worker_target = _worker_target("@alice:example.test")
    manager = MCPServerManager(runtime_paths)
    await manager.sync_servers(_ConfigStub({"demo": _oauth_mcp_config()}))
    _save_mcp_oauth_credentials(runtime_paths, worker_target, "alice-token")
    first_token_started = asyncio.Event()
    allow_first_token = asyncio.Event()
    active_token_resolutions = 0
    max_active_token_resolutions = 0

    async def fake_oauth_authorization_material(
        _state: MCPServerState,
        *,
        credential_context: object,
    ) -> tuple[str, str]:
        del credential_context
        nonlocal active_token_resolutions, max_active_token_resolutions
        active_token_resolutions += 1
        max_active_token_resolutions = max(max_active_token_resolutions, active_token_resolutions)
        if active_token_resolutions == 1:
            first_token_started.set()
            await allow_first_token.wait()
        await asyncio.sleep(0)
        active_token_resolutions -= 1
        return "alice-token", "credential-generation"

    monkeypatch.setattr(manager, "_oauth_authorization_material", fake_oauth_authorization_material)

    first_call = asyncio.create_task(
        manager._request_state_and_headers(
            "demo",
            credentials_manager=None,
            worker_target=worker_target,
        ),
    )
    await first_token_started.wait()
    second_call = asyncio.create_task(
        manager._request_state_and_headers(
            "demo",
            credentials_manager=None,
            worker_target=worker_target,
        ),
    )
    await asyncio.sleep(0)
    assert len(manager._scoped_states) == 1
    assert max_active_token_resolutions == 1

    allow_first_token.set()
    first_result, second_result = await asyncio.gather(first_call, second_call)

    assert first_result[0] is second_result[0]
    assert first_result[1].headers == {"Authorization": "Bearer alice-token"}
    assert second_result[1].headers == {"Authorization": "Bearer alice-token"}
    assert first_result[1].version == second_result[1].version
    assert max_active_token_resolutions == 1


@pytest.mark.asyncio
async def test_mcp_alias_reload_retires_sessions_and_uses_published_identity_policy(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Alias-only reloads must retire sessions and publish the new identity policy."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    runtime_paths = _runtime_paths(tmp_path)
    credentials_manager = get_runtime_credentials_manager(runtime_paths)
    manager = MCPServerManager(runtime_paths)
    bridge_target = _worker_target("@bridge:example.test")
    canonical_a_target = _worker_target("@canonical-a:example.test")
    canonical_b_target = _worker_target("@canonical-b:example.test")
    _save_mcp_oauth_credentials(runtime_paths, canonical_a_target, "canonical-a-token")
    _save_mcp_oauth_credentials(runtime_paths, canonical_b_target, "canonical-b-token")
    initial_authorization = AuthorizationConfig(
        aliases={"@canonical-a:example.test": ["@bridge:example.test"]},
    )
    replacement_authorization = AuthorizationConfig(
        aliases={"@canonical-b:example.test": ["@bridge:example.test"]},
    )
    server_config = _oauth_mcp_config()
    await manager.sync_servers(
        _ConfigStub({"demo": server_config}, authorization=initial_authorization),
    )
    await manager.get_request_catalog(
        "demo",
        credentials_manager=credentials_manager,
        worker_target=bridge_target,
    )
    initial_state = next(iter(manager._scoped_states.values()))
    initial_session = initial_state.session
    initial_generation = manager._states["demo"].config_generation

    await manager.sync_servers(
        _ConfigStub({"demo": server_config}, authorization=replacement_authorization),
    )

    assert initial_state.retired is True
    assert initial_session is not None
    assert initial_session.closed is True
    assert manager._states["demo"].config_generation != initial_generation
    assert manager._scoped_states == {}

    _state, lease = await manager._request_state_and_headers(
        "demo",
        credentials_manager=credentials_manager,
        worker_target=bridge_target,
    )

    assert lease.headers == {"Authorization": "Bearer canonical-b-token"}
    assert lease.session_key.credential_scope.worker_key == canonical_b_target.worker_key


@pytest.mark.asyncio
async def test_mcp_manager_refreshes_stale_requester_oauth_session_before_tool_call(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """OAuth tool calls should refresh requester catalogs marked stale by server notifications."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    _FakeClientSession.planned_tool_results = [
        CallToolResult(content=[mcp_types.TextContent(type="text", text="pong")]),
    ]
    runtime_paths = _runtime_paths(tmp_path)
    worker_target = _worker_target("@alice:example.test")
    _save_mcp_oauth_credentials(runtime_paths, worker_target, "alice-token")
    credentials_manager = get_runtime_credentials_manager(runtime_paths)
    manager = MCPServerManager(runtime_paths)
    await manager.sync_servers(_ConfigStub({"demo": _oauth_mcp_config()}))
    await manager.get_request_catalog(
        "demo",
        credentials_manager=credentials_manager,
        worker_target=worker_target,
    )
    request_state = next(iter(manager._scoped_states.values()))
    request_state.stale = True

    result = await manager.call_tool(
        "demo",
        "echo",
        {},
        credentials_manager=credentials_manager,
        worker_target=worker_target,
    )

    assert result.content == "pong"
    assert request_state.stale is False
    assert len(_FakeClientSession.sessions) == 2
    assert _FakeClientSession.transport_extra_headers == [
        {"Authorization": "Bearer alice-token"},
        {"Authorization": "Bearer alice-token"},
    ]


@pytest.mark.asyncio
async def test_mcp_manager_separates_oauth_sessions_by_requester(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Two requesters should get separate OAuth MCP sessions and bearer tokens."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    runtime_paths = _runtime_paths(tmp_path)
    alice_target = _worker_target("@alice:example.test")
    bob_target = _worker_target("@bob:example.test")
    _save_mcp_oauth_credentials(runtime_paths, alice_target, "alice-token")
    _save_mcp_oauth_credentials(runtime_paths, bob_target, "bob-token")
    credentials_manager = get_runtime_credentials_manager(runtime_paths)
    manager = MCPServerManager(runtime_paths)
    await manager.sync_servers(_ConfigStub({"demo": _oauth_mcp_config()}))

    await manager.get_request_catalog("demo", credentials_manager=credentials_manager, worker_target=alice_target)
    await manager.get_request_catalog("demo", credentials_manager=credentials_manager, worker_target=bob_target)

    assert _FakeClientSession.transport_extra_headers == [
        {"Authorization": "Bearer alice-token"},
        {"Authorization": "Bearer bob-token"},
    ]
    assert len(manager._scoped_states) == 2


@pytest.mark.asyncio
async def test_mcp_manager_allows_same_oauth_typed_tools_for_multiple_requesters(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Equivalent requester-scoped catalogs should not collide within one OAuth server."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    runtime_paths = _runtime_paths(tmp_path)
    alice_target = _worker_target("@alice:example.test")
    bob_target = _worker_target("@bob:example.test")
    _save_mcp_oauth_credentials(runtime_paths, alice_target, "alice-token")
    _save_mcp_oauth_credentials(runtime_paths, bob_target, "bob-token")
    credentials_manager = get_runtime_credentials_manager(runtime_paths)
    manager = MCPServerManager(runtime_paths)
    config = validate_config_with_runtime(
        {
            "mcp_servers": {
                "demo": _oauth_mcp_config().model_dump(exclude_none=True),
            },
            "models": {"default": {"provider": "openai", "id": "test-model"}},
            "agents": {
                "code": {
                    "display_name": "Code",
                    "role": "Use MCP",
                    "tools": ["mcp_demo"],
                    "worker_scope": "user",
                },
            },
        },
        runtime_paths,
    )
    await manager.sync_servers(config)

    alice_catalog = await manager.get_request_catalog(
        "demo",
        credentials_manager=credentials_manager,
        worker_target=alice_target,
    )
    bob_catalog = await manager.get_request_catalog(
        "demo",
        credentials_manager=credentials_manager,
        worker_target=bob_target,
    )

    assert [tool.function_name for tool in alice_catalog.tools] == ["demo_echo"]
    assert [tool.function_name for tool in bob_catalog.tools] == ["demo_echo"]
    assert manager.failed_server_ids() == set()
    assert len(manager._scoped_states) == 2


@pytest.mark.asyncio
async def test_oauth_mcp_shared_agent_reuses_agent_bearer_across_requesters(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A shared agent owns one MCP OAuth account used by every authorized requester."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    runtime_paths = _runtime_paths(tmp_path)
    alice_request_target = _shared_worker_target("@alice:example.test")
    bob_request_target = _shared_worker_target("@bob:example.test")
    _save_mcp_oauth_credentials(runtime_paths, alice_request_target, "agent-token")
    credentials_manager = get_runtime_credentials_manager(runtime_paths)
    manager = MCPServerManager(runtime_paths)
    await manager.sync_servers(_ConfigStub({"demo": _oauth_mcp_config()}))

    await manager.get_request_catalog(
        "demo",
        credentials_manager=credentials_manager,
        worker_target=alice_request_target,
    )
    await manager.get_request_catalog(
        "demo",
        credentials_manager=credentials_manager,
        worker_target=bob_request_target,
    )

    assert _FakeClientSession.transport_extra_headers == [{"Authorization": "Bearer agent-token"}]
    assert _scoped_worker_keys(manager) == {
        ("shared", alice_request_target.worker_key),
    }


@pytest.mark.asyncio
async def test_oauth_mcp_shared_scope_keeps_accounts_separate_per_agent(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Distinct shared agents can own different MCP OAuth accounts."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    runtime_paths = _runtime_paths(tmp_path)
    first_target = _shared_worker_target("@alice:example.test", agent_name="foo")
    second_target = _shared_worker_target("@alice:example.test", agent_name="_foo_")
    assert first_target.worker_key == second_target.worker_key
    _save_mcp_oauth_credentials(runtime_paths, first_target, "foo-token")
    _save_mcp_oauth_credentials(runtime_paths, second_target, "underscored-token")
    credentials_manager = get_runtime_credentials_manager(runtime_paths)
    manager = MCPServerManager(runtime_paths)
    await manager.sync_servers(_ConfigStub({"demo": _oauth_mcp_config()}))

    await manager.get_request_catalog(
        "demo",
        credentials_manager=credentials_manager,
        worker_target=first_target,
    )
    await manager.get_request_catalog(
        "demo",
        credentials_manager=credentials_manager,
        worker_target=second_target,
    )

    assert _FakeClientSession.transport_extra_headers == [
        {"Authorization": "Bearer foo-token"},
        {"Authorization": "Bearer underscored-token"},
    ]
    assert len(manager._scoped_states) == 2
    assert _scoped_worker_keys(manager) == {
        ("shared", first_target.worker_key),
    }


@pytest.mark.asyncio
async def test_oauth_mcp_bridge_gives_the_cached_input_schema_when_the_arguments_may_be_at_fault(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A refused call, or a failed one that sent names the schema does not list, ends with the cached schema.

    A generic failure first names the unlisted arguments, and one whose names the schema lists stays as the server
    wrote it. Every call reaches the server, the tools are listed only once, and nothing reads the Matrix state from
    disk once the server has answered: the schema is the one the call was sent against.
    """
    _patch_manager(monkeypatch)
    answered = False
    read_state = matrix_state_module._matrix_state_cache_key
    dispatch = _FakeClientSession.call_tool

    def state_key_before_the_answer(state_file: Path) -> object:
        assert not answered, "the error hint read the Matrix state"
        return read_state(state_file)

    async def answer(self: _FakeClientSession, *args: object, **kwargs: object) -> CallToolResult:
        nonlocal answered
        result = await dispatch(self, *args, **kwargs)
        answered = True
        return result

    monkeypatch.setattr(matrix_state_module, "_matrix_state_cache_key", state_key_before_the_answer)
    monkeypatch.setattr(_FakeClientSession, "call_tool", answer)
    schema = {
        "type": "object",
        "properties": {"kind": {"type": "string", "enum": ["document", "collection"]}},
        "required": ["kind"],
        "additionalProperties": True,
    }
    _FakeClientSession.tool_list = [Tool(name="fetch", description="Fetch one item", input_schema=schema)]
    refusal = 'MCP error -32602: Input validation error: Invalid arguments for tool fetch: expected one of "document"'
    generic = "An unexpected error occurred. Please try again."
    _FakeClientSession.planned_tool_results = [
        CallToolResult(content=[mcp_types.TextContent(type="text", text=text)], is_error=True)
        for text in (refusal, generic, generic)
    ]
    runtime_paths = _runtime_paths(tmp_path)
    worker_target = _worker_target("@alice:example.test")
    _save_mcp_oauth_credentials(runtime_paths, worker_target, "alice-token")
    server_config = _oauth_mcp_config()
    manager = MCPServerManager(runtime_paths)
    await manager.sync_servers(_ConfigStub({"demo": server_config}))
    toolkit = MindRoomMCPToolkit(
        server_id="demo",
        manager=manager,
        catalog=None,
        server_config=server_config,
        runtime_paths=runtime_paths,
        credentials_manager=get_runtime_credentials_manager(runtime_paths),
        worker_target=worker_target,
    )
    call_tool = toolkit.functions["demo_call_tool"]
    calls = [{"kind": "page"}, {"kind": "document", "limit": 5, "offset": 0}, {"kind": "document"}]
    outcomes: list[ToolOutcome] = []
    try:
        for arguments in calls:
            answered = False
            outcomes.append(await call_tool(tool_name="fetch", arguments=arguments))
    finally:
        await manager.shutdown()

    schema_text = f"Input schema of 'fetch': {json.dumps(schema)}"
    expected = [
        f"{refusal}\n\n{schema_text}",
        f"{generic}\n\nArguments not listed in the properties of the input schema of 'fetch': 'limit', 'offset'.\n"
        f"{schema_text}",
        generic,
    ]
    assert outcomes == [
        ToolOutcome(content=text, is_error=True, counts_as_tool_failure=False, keep_output_inline=True)
        for text in expected
    ]
    assert _FakeClientSession.call_tool_arguments == calls
    assert _FakeClientSession.listed_cursors == [None]


@pytest.mark.asyncio
async def test_mcp_invalid_params_error_gives_the_server_message_and_schema_without_reconnecting(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A JSON-RPC invalid-params error is the server's refusal of the arguments, not an unknown remote outcome.

    Through the bridge and through a typed function, the model gets the server's message and the input schema the call
    was sent against, and the session neither reconnects nor lists its tools again.
    """
    _patch_manager(monkeypatch)
    schema = {"type": "object", "properties": {"url": {"type": "string", "format": "uri"}}, "required": ["url"]}
    _FakeClientSession.tool_list = [Tool(name="fetch", description="Fetch one URL", input_schema=schema)]
    refusal = "'url' must be an absolute URL"
    _FakeClientSession.planned_tool_results = [SdkMCPError(mcp_types.INVALID_PARAMS, refusal) for _ in range(2)]
    runtime_paths = _runtime_paths(tmp_path)
    worker_target = _worker_target("@alice:example.test")
    _save_mcp_oauth_credentials(runtime_paths, worker_target, "alice-token")
    server_config = _oauth_mcp_config()
    manager = MCPServerManager(runtime_paths)
    await manager.sync_servers(_ConfigStub({"demo": server_config}))

    def toolkit() -> MindRoomMCPToolkit:
        return MindRoomMCPToolkit(
            server_id="demo",
            manager=manager,
            catalog=None,
            server_config=server_config,
            runtime_paths=runtime_paths,
            credentials_manager=get_runtime_credentials_manager(runtime_paths),
            worker_target=worker_target,
        )

    try:
        bridge_failure = await toolkit().functions["demo_call_tool"](tool_name="fetch", arguments={"url": "example"})
        # The bridge call cached the catalog, so a toolkit built now also has the typed function.
        typed_failure = await toolkit().functions["demo_fetch"](url="example")
    finally:
        await manager.shutdown()

    expected = f"MCP error -32602: {refusal}\n\nInput schema of 'fetch': {json.dumps(schema)}"
    assert (
        bridge_failure
        == typed_failure
        == ToolOutcome(content=expected, is_error=True, counts_as_tool_failure=False, keep_output_inline=True)
    )
    assert _FakeClientSession.call_tool_arguments == [{"url": "example"}, {"url": "example"}]
    assert len(_FakeClientSession.sessions) == 1
    assert _FakeClientSession.listed_cursors == [None]


@pytest.mark.asyncio
@pytest.mark.parametrize("worker_scope", ["shared", "user", "user_agent"])
async def test_requestless_scoped_oauth_mcp_toolkit_keeps_bridge_surface(
    tmp_path: Path,
    worker_scope: WorkerScope,
) -> None:
    """A scoped OAuth MCP toolkit without request identity should remain constructible."""
    runtime_paths = _runtime_paths(tmp_path)
    server_config = _oauth_mcp_config()
    manager = MCPServerManager(runtime_paths)
    await manager.sync_servers(_ConfigStub({"demo": server_config}))
    worker_target = resolve_worker_target(worker_scope, "code", None)
    assert worker_target.worker_key is None

    toolkit = MindRoomMCPToolkit(
        server_id="demo",
        manager=manager,
        catalog=None,
        server_config=server_config,
        runtime_paths=runtime_paths,
        credentials_manager=get_runtime_credentials_manager(runtime_paths),
        worker_target=worker_target,
    )

    assert set(toolkit.functions) == {
        "demo_call_tool",
        "demo_connection_status",
        "demo_list_tools",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("worker_scope", "expected_error"),
    [
        pytest.param(
            "shared",
            "MCP OAuth provider 'mcp_demo' requires a complete credential target",
            id="shared",
        ),
        pytest.param(
            "user",
            "MCP OAuth provider 'mcp_demo' requires a requester identity",
            id="user",
        ),
        pytest.param(
            "user_agent",
            "MCP OAuth provider 'mcp_demo' requires a requester identity",
            id="user-agent",
        ),
    ],
)
async def test_requestless_incomplete_oauth_mcp_bridges_return_connection_required(
    tmp_path: Path,
    worker_scope: WorkerScope,
    expected_error: str,
) -> None:
    """Bridge calls without a complete scope target must return their structured recovery payload."""
    runtime_paths = _runtime_paths(tmp_path)
    server_config = _oauth_mcp_config()
    manager = MCPServerManager(runtime_paths)
    await manager.sync_servers(_ConfigStub({"demo": server_config}))
    toolkit = MindRoomMCPToolkit(
        server_id="demo",
        manager=manager,
        catalog=None,
        server_config=server_config,
        runtime_paths=runtime_paths,
        credentials_manager=get_runtime_credentials_manager(runtime_paths),
        worker_target=resolve_worker_target(worker_scope, "code", None),
    )
    calls = {
        "demo_call_tool": {"tool_name": "echo", "arguments": {}},
        "demo_connection_status": {},
        "demo_list_tools": {},
    }
    try:
        for function_name, kwargs in calls.items():
            payload = json.loads(await toolkit.functions[function_name](**kwargs))
            assert payload == {
                "error": expected_error,
                "oauth_connection_required": True,
                "provider": "mcp_demo",
                "connect_url": None,
            }
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_oauth_mcp_user_scope_reuses_account_across_agents(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A user-scoped MCP OAuth account is shared across that requester's agents."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    runtime_paths = _runtime_paths(tmp_path)
    first_target = _worker_target("@alice:example.test", agent_name="code")
    second_target = _worker_target("@alice:example.test", agent_name="research")
    assert first_target.worker_key == second_target.worker_key
    _save_mcp_oauth_credentials(runtime_paths, first_target, "alice-token")
    credentials_manager = get_runtime_credentials_manager(runtime_paths)
    manager = MCPServerManager(runtime_paths)
    await manager.sync_servers(_ConfigStub({"demo": _oauth_mcp_config()}))

    await manager.get_request_catalog(
        "demo",
        credentials_manager=credentials_manager,
        worker_target=first_target,
    )
    await manager.get_request_catalog(
        "demo",
        credentials_manager=credentials_manager,
        worker_target=second_target,
    )

    assert _FakeClientSession.transport_extra_headers == [{"Authorization": "Bearer alice-token"}]
    assert _scoped_worker_keys(manager) == {
        ("user", first_target.worker_key),
    }


@pytest.mark.asyncio
async def test_oauth_mcp_user_agent_scope_keeps_accounts_separate_per_agent(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """One requester can connect distinct MCP OAuth accounts for different agents."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    runtime_paths = _runtime_paths(tmp_path)
    first_target = _worker_target(
        "@alice:example.test",
        worker_scope="user_agent",
        agent_name="foo",
    )
    second_target = _worker_target(
        "@alice:example.test",
        worker_scope="user_agent",
        agent_name="_foo_",
    )
    assert first_target.worker_key == second_target.worker_key
    _save_mcp_oauth_credentials(runtime_paths, first_target, "foo-token")
    _save_mcp_oauth_credentials(runtime_paths, second_target, "underscored-token")
    credentials_manager = get_runtime_credentials_manager(runtime_paths)
    manager = MCPServerManager(runtime_paths)
    await manager.sync_servers(_ConfigStub({"demo": _oauth_mcp_config()}))

    await manager.get_request_catalog(
        "demo",
        credentials_manager=credentials_manager,
        worker_target=first_target,
    )
    await manager.get_request_catalog(
        "demo",
        credentials_manager=credentials_manager,
        worker_target=second_target,
    )

    assert _FakeClientSession.transport_extra_headers == [
        {"Authorization": "Bearer foo-token"},
        {"Authorization": "Bearer underscored-token"},
    ]
    assert len(manager._scoped_states) == 2
    assert _scoped_worker_keys(manager) == {
        ("user_agent", first_target.worker_key),
    }


@pytest.mark.asyncio
async def test_mcp_config_reload_retries_request_resolution_on_new_generation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A request racing config replacement cannot publish the retired URL/token pair."""
    runtime_paths = _runtime_paths(tmp_path)
    worker_target = _worker_target("@alice:example.test")
    _save_mcp_oauth_credentials(runtime_paths, worker_target, "stored-token")
    credentials_manager = get_runtime_credentials_manager(runtime_paths)
    manager = MCPServerManager(runtime_paths)
    original_config = _oauth_mcp_config()
    replacement_config = original_config.model_copy(update={"url": "https://replacement.example.test/mcp"})
    await manager.sync_servers(_ConfigStub({"demo": original_config}))
    first_authorization_started = asyncio.Event()
    release_first_authorization = asyncio.Event()
    replacement_published = asyncio.Event()
    authorization_calls = 0
    publish_server_config = manager._publish_server_config

    async def publish_and_signal(
        config: Config,
        desired_servers: Mapping[str, MCPServerConfig],
    ) -> list[MCPServerState] | None:
        retired_states = await publish_server_config(config, desired_servers)
        replacement_published.set()
        return retired_states

    async def authorization_material(
        _state: MCPServerState,
        *,
        credential_context: OAuthCredentialContext,
    ) -> tuple[str, str]:
        del credential_context
        nonlocal authorization_calls
        authorization_calls += 1
        if authorization_calls == 1:
            first_authorization_started.set()
            await release_first_authorization.wait()
            return "retired-token", "retired-generation"
        return "replacement-token", "replacement-generation"

    monkeypatch.setattr(manager, "_oauth_authorization_material", authorization_material)
    monkeypatch.setattr(manager, "_publish_server_config", publish_and_signal)
    request_task = asyncio.create_task(
        manager._request_state_and_headers(
            "demo",
            credentials_manager=credentials_manager,
            worker_target=worker_target,
        ),
    )
    await first_authorization_started.wait()
    sync_task = asyncio.create_task(manager.sync_servers(_ConfigStub({"demo": replacement_config})))
    await asyncio.wait_for(replacement_published.wait(), timeout=1)
    release_first_authorization.set()
    request_state, lease = await request_task
    await sync_task

    assert authorization_calls == 2
    assert request_state.config == replacement_config
    assert request_state.config_generation == manager._states["demo"].config_generation
    assert lease.headers == {"Authorization": "Bearer replacement-token"}
    assert lease.session_key.config_generation == request_state.config_generation
    assert tuple(manager._scoped_states.values()) == (request_state,)


@pytest.mark.asyncio
async def test_mcp_provider_move_retires_current_provider_owner_not_old_server_id(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Reset follows provider/requester ownership when a provider moves between servers."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    runtime_paths = _runtime_paths(tmp_path)
    worker_target = _worker_target("@alice:example.test")
    credentials_manager = get_runtime_credentials_manager(runtime_paths)

    def oauth_config(*, provider_id: str, url: str) -> MCPServerConfig:
        config = _oauth_mcp_config()
        assert config.auth is not None
        return config.model_copy(
            update={
                "url": url,
                "auth": config.auth.model_copy(update={"provider_id": provider_id}),
            },
        )

    def save_provider_credentials(provider_id: str, token: str) -> None:
        credentials_manager.save_credentials(f"{provider_id}_oauth_client", {"client_id": "public-client"})
        provider = replace(
            mcp_oauth_provider("demo", _oauth_mcp_config()),
            id=provider_id,
            credential_service=f"{provider_id}_oauth",
        )
        publish_oauth_credentials(
            provider,
            {
                "token": token,
                "client_id": "public-client",
                "scopes": [],
                "_source": "oauth",
                "_oauth_provider": provider_id,
            },
            credentials_manager=credentials_manager,
            worker_target=worker_target,
        )

    shared_provider = "mcp_shared"
    replacement_provider = "mcp_replacement"
    save_provider_credentials(shared_provider, "shared-token")
    save_provider_credentials(replacement_provider, "replacement-token")
    old_alpha = oauth_config(provider_id=shared_provider, url="https://old-alpha.example.test/mcp")
    manager = MCPServerManager(runtime_paths)
    await manager.sync_servers(_ConfigStub({"alpha": old_alpha}))
    await manager.get_request_catalog(
        "alpha",
        credentials_manager=credentials_manager,
        worker_target=worker_target,
    )
    old_context = manager._oauth_credential_context(
        manager._states["alpha"],
        worker_target=worker_target,
        credentials_manager=credentials_manager,
    )
    new_alpha = oauth_config(
        provider_id=replacement_provider,
        url="https://new-alpha.example.test/mcp",
    )
    new_beta = oauth_config(provider_id=shared_provider, url="https://new-beta.example.test/mcp")
    await manager.sync_servers(_ConfigStub({"alpha": new_alpha, "beta": new_beta}))
    await manager.get_request_catalog(
        "alpha",
        credentials_manager=credentials_manager,
        worker_target=worker_target,
    )
    await manager.get_request_catalog(
        "beta",
        credentials_manager=credentials_manager,
        worker_target=worker_target,
    )
    replacement_key = next(key for key in manager._scoped_states if key.provider_id == replacement_provider)
    shared_key = next(key for key in manager._scoped_states if key.provider_id == shared_provider)
    replacement_session = manager._scoped_states[replacement_key].session
    shared_session = manager._scoped_states[shared_key].session
    assert replacement_session is not None
    assert shared_session is not None

    async with manager.retire_oauth_scope_session(credential_context=old_context):
        assert replacement_key in manager._scoped_states
        assert shared_key not in manager._scoped_states

    assert replacement_session.closed is False
    assert shared_session.closed is True


@pytest.mark.asyncio
async def test_mcp_manager_retires_requester_oauth_session(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Retirement should close only the current requester's OAuth-backed MCP session."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    runtime_paths = _runtime_paths(tmp_path)
    alice_target = _worker_target("@alice:example.test")
    bob_target = _worker_target("@bob:example.test")
    _save_mcp_oauth_credentials(runtime_paths, alice_target, "alice-token")
    _save_mcp_oauth_credentials(runtime_paths, bob_target, "bob-token")
    credentials_manager = get_runtime_credentials_manager(runtime_paths)
    manager = MCPServerManager(runtime_paths)
    await manager.sync_servers(_ConfigStub({"demo": _oauth_mcp_config()}))
    await manager.get_request_catalog("demo", credentials_manager=credentials_manager, worker_target=alice_target)
    await manager.get_request_catalog("demo", credentials_manager=credentials_manager, worker_target=bob_target)
    alice_session = _FakeClientSession.sessions[0]
    bob_session = _FakeClientSession.sessions[1]
    credential_context = manager._oauth_credential_context(
        manager._states["demo"],
        worker_target=alice_target,
        credentials_manager=credentials_manager,
    )

    async with manager.retire_oauth_scope_session(credential_context=credential_context):
        pass

    assert alice_session.closed is True
    assert bob_session.closed is False
    assert len(manager._scoped_states) == 1


@pytest.mark.asyncio
async def test_mcp_manager_retires_shared_agent_session_without_touching_other_agent(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Reset retirement follows the shared agent credential owner."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    runtime_paths = _runtime_paths(tmp_path)
    code_target = _shared_worker_target("@alice:example.test", agent_name="foo")
    research_target = _shared_worker_target("@alice:example.test", agent_name="_foo_")
    assert code_target.worker_key == research_target.worker_key
    _save_mcp_oauth_credentials(runtime_paths, code_target, "foo-token")
    _save_mcp_oauth_credentials(runtime_paths, research_target, "underscored-token")
    credentials_manager = get_runtime_credentials_manager(runtime_paths)
    manager = MCPServerManager(runtime_paths)
    await manager.sync_servers(_ConfigStub({"demo": _oauth_mcp_config()}))
    await manager.get_request_catalog("demo", credentials_manager=credentials_manager, worker_target=code_target)
    await manager.get_request_catalog(
        "demo",
        credentials_manager=credentials_manager,
        worker_target=research_target,
    )
    code_session = _FakeClientSession.sessions[0]
    research_session = _FakeClientSession.sessions[1]
    credential_context = manager._oauth_credential_context(
        manager._states["demo"],
        worker_target=code_target,
        credentials_manager=credentials_manager,
    )

    async with manager.retire_oauth_scope_session(credential_context=credential_context):
        pass

    assert code_session.closed is True
    assert research_session.closed is False
    assert _scoped_worker_keys(manager) == {
        ("shared", research_target.worker_key),
    }


@pytest.mark.asyncio
async def test_mcp_manager_retirement_waits_for_in_flight_requester_call(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Reset retirement cannot close a requester transport during an admitted remote call."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    _FakeClientSession.planned_tool_results = [
        CallToolResult(content=[mcp_types.TextContent(type="text", text="pong")]),
    ]
    _FakeClientSession.call_started_event = asyncio.Event()
    _FakeClientSession.call_continue_event = asyncio.Event()
    runtime_paths = _runtime_paths(tmp_path)
    worker_target = _worker_target("@alice:example.test")
    _save_mcp_oauth_credentials(runtime_paths, worker_target, "alice-token")
    credentials_manager = get_runtime_credentials_manager(runtime_paths)
    manager = MCPServerManager(runtime_paths)
    await manager.sync_servers(_ConfigStub({"demo": _oauth_mcp_config()}))
    await manager.get_request_catalog(
        "demo",
        credentials_manager=credentials_manager,
        worker_target=worker_target,
    )
    session = _FakeClientSession.sessions[0]
    credential_context = manager._oauth_credential_context(
        manager._states["demo"],
        worker_target=worker_target,
        credentials_manager=credentials_manager,
    )
    retirement_entered = asyncio.Event()

    async def retire() -> None:
        async with manager.retire_oauth_scope_session(credential_context=credential_context):
            retirement_entered.set()

    call_task = asyncio.create_task(
        manager.call_tool(
            "demo",
            "echo",
            {"value": "ping"},
            credentials_manager=credentials_manager,
            worker_target=worker_target,
        ),
    )
    await _FakeClientSession.call_started_event.wait()
    retirement_task = asyncio.create_task(retire())
    await asyncio.sleep(0)

    assert not retirement_task.done()
    assert not retirement_entered.is_set()
    assert session.closed is False

    _FakeClientSession.call_continue_event.set()
    result = await call_task
    await retirement_task

    assert result.content == "pong"
    assert retirement_entered.is_set()
    assert session.closed is True


@pytest.mark.asyncio
async def test_mcp_manager_retirement_fences_captured_state_and_new_requesters(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Reset retirement must prevent detached stale-token reconnects until deletion commits."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    runtime_paths = _runtime_paths(tmp_path)
    worker_target = _worker_target("@alice:example.test")
    _save_mcp_oauth_credentials(runtime_paths, worker_target, "alice-token")
    credentials_manager = get_runtime_credentials_manager(runtime_paths)
    manager = MCPServerManager(runtime_paths)
    await manager.sync_servers(_ConfigStub({"demo": _oauth_mcp_config()}))
    await manager.get_request_catalog(
        "demo",
        credentials_manager=credentials_manager,
        worker_target=worker_target,
    )
    captured_state, authorization_lease = await manager._request_state_and_headers(
        "demo",
        credentials_manager=credentials_manager,
        worker_target=worker_target,
    )
    credential_context = manager._oauth_credential_context(
        manager._states["demo"],
        worker_target=worker_target,
        credentials_manager=credentials_manager,
    )

    async with manager.retire_oauth_scope_session(credential_context=credential_context):
        assert captured_state.retired is True
        with pytest.raises(_MCPAuthorizationChangedError):
            await manager._refresh_server_catalog(captured_state, notify=False, authorization_lease=authorization_lease)
        with pytest.raises(OAuthConnectionRequired):
            await manager.get_request_catalog(
                "demo",
                credentials_manager=credentials_manager,
                worker_target=worker_target,
            )
        assert manager._scoped_states == {}

    assert len(_FakeClientSession.sessions) == 1
    assert _FakeClientSession.sessions[0].closed is True


@pytest.mark.asyncio
async def test_mcp_manager_retirement_allows_new_catalog_after_cancellation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Cancellation after reset work cannot leave the requester key retired forever."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    runtime_paths = _runtime_paths(tmp_path)
    worker_target = _worker_target("@alice:example.test")
    _save_mcp_oauth_credentials(runtime_paths, worker_target, "alice-token")
    credentials_manager = get_runtime_credentials_manager(runtime_paths)
    manager = MCPServerManager(runtime_paths)
    await manager.sync_servers(_ConfigStub({"demo": _oauth_mcp_config()}))
    await manager.get_request_catalog(
        "demo",
        credentials_manager=credentials_manager,
        worker_target=worker_target,
    )
    base_state = manager._states["demo"]
    credential_context = manager._oauth_credential_context(
        base_state,
        worker_target=worker_target,
        credentials_manager=credentials_manager,
    )
    body_entered = asyncio.Event()
    finish_body = asyncio.Event()

    async def retire() -> None:
        async with manager.retire_oauth_scope_session(credential_context=credential_context):
            body_entered.set()
            await finish_body.wait()

    task = asyncio.create_task(retire())
    await body_entered.wait()
    finish_body.set()
    await asyncio.sleep(0)
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task

    catalog = await manager.get_request_catalog(
        "demo",
        credentials_manager=credentials_manager,
        worker_target=worker_target,
    )

    assert catalog is not None


@pytest.mark.asyncio
async def test_mcp_manager_retirement_finishes_pre_yield_cleanup_before_cancellation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A detached requester session must close before retirement cancellation propagates."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    runtime_paths = _runtime_paths(tmp_path)
    worker_target = _worker_target("@alice:example.test")
    _save_mcp_oauth_credentials(runtime_paths, worker_target, "alice-token")
    credentials_manager = get_runtime_credentials_manager(runtime_paths)
    manager = MCPServerManager(runtime_paths)
    await manager.sync_servers(_ConfigStub({"demo": _oauth_mcp_config()}))
    await manager.get_request_catalog(
        "demo",
        credentials_manager=credentials_manager,
        worker_target=worker_target,
    )
    state = next(iter(manager._scoped_states.values()))
    session = _FakeClientSession.sessions[0]
    base_state = manager._states["demo"]
    credential_context = manager._oauth_credential_context(
        base_state,
        worker_target=worker_target,
        credentials_manager=credentials_manager,
    )
    request_key = manager._scope_session_key(
        base_state,
        credential_context.worker_target,
        provider_id=credential_context.provider.id,
    ).oauth_scope_key
    cleanup_started = asyncio.Event()
    allow_cleanup = asyncio.Event()
    cancellation_turn = asyncio.Event()
    body_entered = False
    original_disconnect = manager._disconnect_state_when_idle

    async def delayed_disconnect(candidate: MCPServerState) -> None:
        cleanup_started.set()
        await allow_cleanup.wait()
        await original_disconnect(candidate)

    async def retire() -> None:
        nonlocal body_entered
        async with manager.retire_oauth_scope_session(credential_context=credential_context):
            body_entered = True

    monkeypatch.setattr(manager, "_disconnect_state_when_idle", delayed_disconnect)
    retirement = asyncio.create_task(retire())
    await cleanup_started.wait()
    retirement.cancel()
    asyncio.get_running_loop().call_soon(cancellation_turn.set)
    await cancellation_turn.wait()

    assert retirement.done() is False
    assert manager._scoped_states == {}
    assert manager._retiring_states == {id(state): state}
    assert request_key in manager._retired_scope_keys
    with pytest.raises(OAuthConnectionRequired):
        await manager.get_request_catalog(
            "demo",
            credentials_manager=credentials_manager,
            worker_target=worker_target,
        )
    assert len(_FakeClientSession.sessions) == 1

    allow_cleanup.set()
    with pytest.raises(asyncio.CancelledError):
        await retirement

    assert body_entered is False
    assert session.closed is True
    assert manager._retiring_states == {}
    assert request_key not in manager._retired_scope_keys


@pytest.mark.asyncio
async def test_mcp_manager_retires_stale_cached_session_for_current_connection_generation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A stale cached revision cannot survive reset of its current connection lineage."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    runtime_paths = _runtime_paths(tmp_path)
    worker_target = _worker_target("@alice:example.test")
    _save_mcp_oauth_credentials(runtime_paths, worker_target, "alice-token")
    credentials_manager = get_runtime_credentials_manager(runtime_paths)
    manager = MCPServerManager(runtime_paths)
    await manager.sync_servers(_ConfigStub({"demo": _oauth_mcp_config()}))
    await manager.get_request_catalog(
        "demo",
        credentials_manager=credentials_manager,
        worker_target=worker_target,
    )
    state = next(iter(manager._scoped_states.values()))
    session = _FakeClientSession.sessions[0]
    credential_context = manager._oauth_credential_context(
        manager._states["demo"],
        worker_target=worker_target,
        credentials_manager=credentials_manager,
    )
    approved_connection_generation = (await load_oauth_credentials_snapshot(credential_context)).connection_generation
    assert state.oauth_lease_version is not None
    state.oauth_lease_version = replace(
        state.oauth_lease_version,
        credential_generation="stale-cached-generation",
    )

    async with manager.retire_oauth_scope_session(
        credential_context=credential_context,
        expected_connection_generation=approved_connection_generation,
    ):
        assert state.retired is True

    assert session.closed is True
    assert manager._scoped_states == {}


@pytest.mark.asyncio
async def test_mcp_manager_does_not_retire_session_from_later_connection_generation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """An old reset must not disconnect a session from a replacement connection."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    runtime_paths = _runtime_paths(tmp_path)
    worker_target = _worker_target("@alice:example.test")
    _save_mcp_oauth_credentials(runtime_paths, worker_target, "alice-token")
    credentials_manager = get_runtime_credentials_manager(runtime_paths)
    manager = MCPServerManager(runtime_paths)
    await manager.sync_servers(_ConfigStub({"demo": _oauth_mcp_config()}))
    await manager.get_request_catalog(
        "demo",
        credentials_manager=credentials_manager,
        worker_target=worker_target,
    )
    state = next(iter(manager._scoped_states.values()))
    session = _FakeClientSession.sessions[0]
    assert state.oauth_lease_version is not None
    credential_context = manager._oauth_credential_context(
        manager._states["demo"],
        worker_target=worker_target,
        credentials_manager=credentials_manager,
    )

    async with manager.retire_oauth_scope_session(
        credential_context=credential_context,
        expected_connection_generation="older-approved-connection-generation",
    ):
        assert state.retired is False

    assert session.closed is False
    assert next(iter(manager._scoped_states.values())) is state


@pytest.mark.asyncio
async def test_mcp_manager_preserves_empty_tool_arguments(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Forward zero-argument MCP calls as {} instead of omitting arguments entirely."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    _FakeClientSession.planned_tool_results = [
        CallToolResult(content=[mcp_types.TextContent(type="text", text="pong")]),
    ]
    manager = MCPServerManager(_runtime_paths(tmp_path))
    config = _ConfigStub({"demo": MCPServerConfig(transport="stdio", command="npx")})
    await manager.sync_servers(config)

    result = await manager.call_tool("demo", "echo", {})

    assert result.content == "pong"
    assert _FakeClientSession.call_tool_arguments == [{}]


@pytest.mark.asyncio
@pytest.mark.parametrize("queue_owner", ["semaphore", "catalog"])
async def test_mcp_call_timings_separate_queue_preflight_and_remote(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    queue_owner: str,
) -> None:
    """Separate local contention from authorization and the remote response wait."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    manager = MCPServerManager(_runtime_paths(tmp_path))
    await manager.sync_servers(_ConfigStub({"demo": MCPServerConfig(transport="stdio", command="npx")}))
    state = manager._states["demo"]
    clock = [10.0]
    monkeypatch.setattr(mcp_manager_module, "monotonic", lambda: clock[0], raising=False)

    async def preflight() -> None:
        clock[0] = 15.0

    async def remote_call(
        _self: _FakeClientSession,
        _name: str,
        arguments: dict[str, object],
        read_timeout_seconds: float,
        progress_callback: Callable[[float, float | None, str | None], Awaitable[None]] | None = None,
    ) -> CallToolResult:
        assert arguments == {"private_argument": "never log me"}
        assert read_timeout_seconds == 123
        if progress_callback is not None:
            clock[0] = 17.0
            await progress_callback(1, 2, "private progress message")
            clock[0] = 19.0
            await progress_callback(2, 2, "private progress message")
        clock[0] = 22.0
        return CallToolResult(content=[mcp_types.TextContent(type="text", text="private result")])

    monkeypatch.setattr(_FakeClientSession, "call_tool", remote_call)
    queue_lock = state.semaphore if queue_owner == "semaphore" else state.call_lock.write()
    with patch.object(mcp_manager_module, "logger") as log:
        async with queue_lock:
            pending = asyncio.create_task(
                manager.call_tool(
                    "demo",
                    "echo",
                    {"private_argument": "never log me"},
                    timeout_seconds=123,
                    before_dispatch=preflight,
                ),
            )
            await asyncio.sleep(0)
            assert not pending.done()
            clock[0] = 13.0
        result = await pending

    assert result.content == "private result"
    dispatch = [call.kwargs for call in log.info.call_args_list if call.args == ("MCP tool call dispatched",)]
    finished = [call.kwargs for call in log.info.call_args_list if call.args == ("MCP tool call attempt finished",)]
    assert len(dispatch) == len(finished) == 1
    assert dispatch[0]["mcp_call_id"] == finished[0]["mcp_call_id"]
    assert finished[0] == {
        "server_id": "demo",
        "tool_name": "echo",
        "mcp_call_id": dispatch[0]["mcp_call_id"],
        "timeout_seconds": 123,
        "queue_wait_ms": 3000.0,
        "pre_dispatch_ms": 2000.0,
        "remote_call_ms": 7000.0,
        "attempt_total_ms": 12000.0,
        "dispatched": True,
        "outcome": "success",
        "error_type": None,
        "progress_count": 2,
        "first_progress_ms": 2000.0,
        "last_progress_ms": 4000.0,
    }
    assert "private" not in str(log.mock_calls)
    await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("after_dispatch", [False, True])
async def test_mcp_call_timings_preserve_cancellation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    after_dispatch: bool,
) -> None:
    """Cancellation records whether a request reached the transport, without replay."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    _FakeClientSession.call_started_event = asyncio.Event()
    _FakeClientSession.call_continue_event = asyncio.Event()
    manager = MCPServerManager(_runtime_paths(tmp_path))
    await manager.sync_servers(_ConfigStub({"demo": MCPServerConfig(transport="stdio", command="npx")}))
    state = manager._states["demo"]
    if not after_dispatch:
        await state.semaphore.acquire()
    with patch.object(mcp_manager_module, "logger") as log:
        pending = asyncio.create_task(manager.call_tool("demo", "echo", {}))
        if after_dispatch:
            await asyncio.wait_for(_FakeClientSession.call_started_event.wait(), timeout=1)
        else:
            await asyncio.sleep(0)
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
    if not after_dispatch:
        state.semaphore.release()
    finished = [call.kwargs for call in log.info.call_args_list if call.args == ("MCP tool call attempt finished",)]
    assert len(finished) == 1
    assert finished[0]["outcome"] == "cancelled"
    assert finished[0]["dispatched"] is after_dispatch
    assert _FakeClientSession.call_tool_invocation_count == int(after_dispatch)
    assert len(_FakeClientSession.sessions) == 1
    assert state.session_owner_task is not None
    assert not state.session_owner_task.done()
    await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("result", "expected_error", "expected_outcome"),
    [
        (
            CallToolResult(content=[mcp_types.TextContent(type="text", text="private error")], is_error=True),
            MCPToolCallError,
            "tool_error",
        ),
        (SdkMCPError(mcp_types.INVALID_PARAMS, "private argument detail"), MCPToolCallError, "tool_error"),
        (BrokenPipeError("private transport detail"), MCPConnectionError, "connection_error"),
        (TimeoutError("private timeout detail"), MCPTimeoutError, "timeout"),
    ],
)
async def test_mcp_call_timings_classify_failures_without_replaying(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    result: CallToolResult | Exception,
    expected_error: type[MCPConnectionError | MCPTimeoutError | MCPToolCallError],
    expected_outcome: str,
) -> None:
    """A server error response differs from an unknown remote outcome."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    _FakeClientSession.planned_tool_results = [result]
    manager = MCPServerManager(_runtime_paths(tmp_path))
    await manager.sync_servers(
        _ConfigStub(
            {
                "demo": MCPServerConfig(transport="stdio", command="npx", auto_reconnect=False),
            },
        ),
    )
    with patch.object(mcp_manager_module, "logger") as log, pytest.raises(expected_error):
        await manager.call_tool("demo", "echo", {"private": "argument"})
    finished = [call.kwargs for call in log.info.call_args_list if call.args == ("MCP tool call attempt finished",)]
    assert len(finished) == 1
    assert finished[0]["outcome"] == expected_outcome
    assert finished[0]["error_type"] == expected_error.__name__
    assert finished[0]["dispatched"] is True
    assert "private" not in str(log.mock_calls)
    assert _FakeClientSession.call_tool_invocation_count == 1
    await manager.shutdown()


@pytest.mark.asyncio
async def test_mcp_call_timings_classify_unavailable_tools_as_protocol_errors(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A protocol-error subtype keeps its family and concrete type before dispatch."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    manager = MCPServerManager(_runtime_paths(tmp_path))
    await manager.sync_servers(_ConfigStub({"demo": MCPServerConfig(transport="stdio", command="npx")}))
    with patch.object(mcp_manager_module, "logger") as log, pytest.raises(MCPToolUnavailableError):
        await manager.call_tool("demo", "missing", {})
    finished = [call.kwargs for call in log.info.call_args_list if call.args == ("MCP tool call attempt finished",)]
    assert len(finished) == 1
    assert finished[0]["outcome"] == "protocol_error"
    assert finished[0]["error_type"] == "MCPToolUnavailableError"
    assert finished[0]["dispatched"] is False
    assert _FakeClientSession.call_tool_invocation_count == 0
    await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "dispatch_error",
    [
        BrokenPipeError("transport closed"),
        httpx2.ReadTimeout("transport read timed out"),
        # The SDK raises these codes for transport failures too, so they stay ambiguous.
        SdkMCPError(mcp_types.CONNECTION_CLOSED, "Connection closed"),
        SdkMCPError(mcp_types.INTERNAL_ERROR, "Server returned an error response"),
    ],
    ids=["transport", "http-read-timeout", "connection-closed", "internal-error"],
)
async def test_mcp_manager_reconnects_for_future_calls_without_replaying_ambiguous_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    dispatch_error: Exception,
) -> None:
    """Reconnect the transport but require an explicit retry after ambiguous dispatch, saying what failed."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    _FakeClientSession.planned_tool_results = [
        dispatch_error,
        CallToolResult(content=[mcp_types.TextContent(type="text", text="pong")]),
    ]
    manager = MCPServerManager(_runtime_paths(tmp_path))
    config = _ConfigStub({"demo": MCPServerConfig(transport="stdio", command="npx")})
    await manager.sync_servers(config)
    with pytest.raises(MCPConnectionError) as raised:
        await manager.call_tool("demo", "echo", {"value": "ping"})
    reason = f"MCP operation failed: {dispatch_error}"
    assert str(raised.value) == f"MCP server 'demo' remote call outcome is unknown; retry manually ({reason})"
    assert _FakeClientSession.call_tool_invocation_count == 1
    assert len(_FakeClientSession.sessions) == 2


@pytest.mark.asyncio
async def test_mcp_request_timeout_keeps_live_session_for_parallel_and_later_calls(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """An SDK timeout is an ambiguous outcome for one call, not a session failure."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    _FakeClientSession.parallel_call_gate = asyncio.Event()
    _FakeClientSession.parallel_call_target_count = 2
    sdk_timeout = SdkMCPError(mcp_types.REQUEST_TIMEOUT, "Request 'tools/call' timed out")
    pong = CallToolResult(content=[mcp_types.TextContent(type="text", text="pong")])
    _FakeClientSession.planned_tool_results = [sdk_timeout, pong, pong]
    manager = MCPServerManager(_runtime_paths(tmp_path))
    server = MCPServerConfig(transport="stdio", command="npx", max_concurrent_calls=2)

    try:
        await manager.sync_servers(_ConfigStub({"demo": server}))
        session = _FakeClientSession.sessions[0]
        catalog = manager.get_catalog("demo")

        async def timed_call() -> None:
            message = r"'echo' timed out \(limit 2s\); remote call outcome is unknown"
            with pytest.raises(MCPTimeoutError, match=message) as exc:
                await manager.call_tool("demo", "echo", {}, timeout_seconds=2)
            assert exc.value.__cause__ is sdk_timeout

        async with asyncio.timeout(5), asyncio.TaskGroup() as group:
            group.create_task(timed_call())
            sibling = group.create_task(manager.call_tool("demo", "echo", {}))
        assert sibling.result().content == "pong"
        assert (await manager.call_tool("demo", "echo", {})).content == "pong"
        assert _FakeClientSession.sessions == [session]
        assert not session.closed
        assert manager.get_catalog("demo") is catalog
        assert _FakeClientSession.call_tool_invocation_count == 3
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_mcp_request_timeout_reconnects_if_session_owner_has_exited(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """When a timeout and owner exit coincide, repair the session without replaying the call."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    pong = CallToolResult(content=[mcp_types.TextContent(type="text", text="pong")])
    _FakeClientSession.planned_tool_results = [pong]
    manager = MCPServerManager(_runtime_paths(tmp_path))
    server = MCPServerConfig(transport="stdio", command="npx")

    try:
        await manager.sync_servers(_ConfigStub({"demo": server}))
        state = manager._states["demo"]
        owner, close_request = state.session_owner_task, state.session_close_request
        assert owner is not None
        assert close_request is not None
        sdk_timeout = SdkMCPError(mcp_types.REQUEST_TIMEOUT, "Request 'tools/call' timed out")

        async def timeout_as_owner_exits(*_args: object, **_kwargs: object) -> CallToolResult:
            _FakeClientSession.call_tool_invocation_count += 1
            close_request.set_result(asyncio.get_running_loop().time() + server.close_timeout_seconds)
            await owner
            raise sdk_timeout

        monkeypatch.setattr(_FakeClientSession.sessions[0], "call_tool", timeout_as_owner_exits)
        with pytest.raises(MCPConnectionError, match="outcome is unknown; retry manually") as exc:
            await manager.call_tool("demo", "echo", {})
        assert isinstance(exc.value.__cause__, MCPTimeoutError)
        assert exc.value.__cause__.__cause__ is sdk_timeout
        assert _FakeClientSession.call_tool_invocation_count == 1
        assert len(_FakeClientSession.sessions) == 2
        assert (await manager.call_tool("demo", "echo", {})).content == "pong"
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_mcp_manager_closes_session_context_in_owner_task_during_reconnect(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """MCP session context managers must exit in the same task that entered them."""
    _patch_manager(monkeypatch)
    _FakeClientSession.enforce_same_task_exit = True
    _FakeClientSession.tool_list = [_tool("echo")]
    _FakeClientSession.planned_tool_results = [
        BrokenPipeError("transport closed"),
        CallToolResult(content=[mcp_types.TextContent(type="text", text="pong")]),
    ]
    manager = MCPServerManager(_runtime_paths(tmp_path))
    config = _ConfigStub({"demo": MCPServerConfig(transport="stdio", command="npx")})

    await asyncio.create_task(manager.sync_servers(config))
    with pytest.raises(MCPConnectionError, match="outcome is unknown; retry manually"):
        await manager.call_tool("demo", "echo", {"value": "ping"})

    assert _FakeClientSession.call_tool_invocation_count == 1
    assert _FakeClientSession.sessions[0].closed is True
    assert len(_FakeClientSession.sessions) == 2


def test_mcp_manager_wraps_exception_group_with_inner_message(tmp_path: Path) -> None:
    """ExceptionGroup wrappers should expose the useful nested failure text."""
    manager = MCPServerManager(_runtime_paths(tmp_path))
    exc = ExceptionGroup("unhandled errors in a TaskGroup", [RuntimeError("transport handshake failed")])

    with pytest.raises(MCPConnectionError) as raised:
        manager._raise_runtime_exception("demo", exc)

    assert "unhandled errors in a TaskGroup" in str(raised.value)
    assert "transport handshake failed" in str(raised.value)
    assert raised.value.__cause__ is exc


def test_mcp_manager_classifies_sdk_timeout_outside_tool_dispatch(tmp_path: Path) -> None:
    """Non-tool requests use the same timeout category and retain the SDK cause."""
    exc = SdkMCPError(mcp_types.REQUEST_TIMEOUT, "Request 'tools/list' timed out")
    with pytest.raises(MCPTimeoutError, match="MCP operation timed out:") as raised:
        MCPServerManager(_runtime_paths(tmp_path))._raise_runtime_exception("demo", exc)
    assert raised.value.__cause__ is exc


@pytest.mark.parametrize(
    ("exc", "kind", "text"),
    [
        (TimeoutError(), MCPTimeoutError, "MCP operation timed out: TimeoutError"),
        (ConnectionResetError(), MCPConnectionError, "MCP operation failed: ConnectionResetError"),
        (
            ExceptionGroup("unhandled errors in a TaskGroup", [ConnectionResetError()]),
            MCPConnectionError,
            "MCP operation failed: unhandled errors in a TaskGroup: ConnectionResetError",
        ),
    ],
    ids=["timeout", "connection", "group"],
)
def test_mcp_manager_names_a_failure_without_text_by_its_type(
    tmp_path: Path,
    exc: Exception,
    kind: type[Exception],
    text: str,
) -> None:
    """A runtime failure without text reads as its exception's type name, never as a sentence ending in a colon."""
    with pytest.raises(kind) as raised:
        MCPServerManager(_runtime_paths(tmp_path))._raise_runtime_exception("demo", exc)

    assert (type(raised.value), str(raised.value)) == (kind, text)


def test_mcp_manager_raises_an_mcp_failure_as_it_is(tmp_path: Path) -> None:
    """An MCP error keeps its own cause instead of becoming its own, which would make its cause chain endless."""
    cause = ValueError("name too long")
    exc = MCPProtocolError("demo", "MCP function name for server 'demo' is invalid")
    exc.__cause__ = cause

    with pytest.raises(MCPProtocolError) as raised:
        MCPServerManager(_runtime_paths(tmp_path))._raise_runtime_exception("demo", exc)

    assert raised.value is exc
    assert raised.value.__cause__ is cause


@pytest.mark.asyncio
async def test_mcp_manager_reconnect_notifies_when_catalog_changes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Propagate reconnect-time catalog changes through the configured callback."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    catalog_changes: list[str] = []

    async def on_catalog_change(server_id: str) -> None:
        catalog_changes.append(server_id)

    manager = MCPServerManager(_runtime_paths(tmp_path), on_catalog_change=on_catalog_change)
    config = _ConfigStub({"demo": MCPServerConfig(transport="stdio", command="npx")})
    await manager.sync_servers(config)

    _FakeClientSession.tool_list = [_tool("echo"), _tool("ping")]
    _FakeClientSession.planned_tool_results = [
        BrokenPipeError("transport closed"),
        CallToolResult(content=[mcp_types.TextContent(type="text", text="pong")]),
    ]

    with pytest.raises(MCPConnectionError, match="outcome is unknown; retry manually"):
        await manager.call_tool("demo", "echo", {"value": "ping"})

    assert _FakeClientSession.call_tool_invocation_count == 1
    assert catalog_changes == ["demo"]
    assert [tool.remote_name for tool in manager.get_catalog("demo").tools] == ["echo", "ping"]


@pytest.mark.asyncio
async def test_mcp_manager_does_not_retry_explicit_tool_errors(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Do not replay non-idempotent MCP tool failures as reconnect retries."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    _FakeClientSession.planned_tool_results = [
        CallToolResult(
            content=[mcp_types.TextContent(type="text", text="tool exploded")],
            is_error=True,
        ),
    ]
    manager = MCPServerManager(_runtime_paths(tmp_path))
    config = _ConfigStub({"demo": MCPServerConfig(transport="stdio", command="npx")})
    await manager.sync_servers(config)
    with pytest.raises(MCPToolCallError, match="tool exploded"):
        await manager.call_tool("demo", "echo", {"value": "ping"})
    assert len(_FakeClientSession.sessions) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("response", "fatal_error"),
    [
        (CallToolResult(content=[mcp_types.TextContent(type="text", text="not accepted")], is_error=True), None),
        (SdkMCPError(mcp_types.INVALID_PARAMS, "invalid arguments"), None),
        (BrokenPipeError("transport closed"), MCPConnectionError),
        (TimeoutError("no response"), MCPTimeoutError),
        (SdkMCPError(mcp_types.REQUEST_TIMEOUT, "Request 'tools/call' timed out"), MCPTimeoutError),
    ],
    ids=["application-error", "invalid-params", "connection-error", "timeout", "sdk-timeout"],
)
async def test_mcp_tool_failure_breaker_distinguishes_application_and_transport_errors(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    response: CallToolResult | Exception,
    fatal_error: type[MCPError] | None,
) -> None:
    """Models see MCP application errors without losing access to the tool; transport errors still trip the breaker."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    attempts = MAX_CONSECUTIVE_TOOL_FAILURES + 1
    _FakeClientSession.planned_tool_results = [response] * (attempts + 1)
    manager = MCPServerManager(_runtime_paths(tmp_path))
    server = MCPServerConfig(transport="stdio", command="npx", auto_reconnect=False)
    await manager.sync_servers(_ConfigStub({"demo": server}))
    toolkit = MindRoomMCPToolkit(server_id="demo", manager=manager, catalog=manager.get_catalog("demo"))
    model = ScriptedModel([*(calls(tool_call("demo_echo", str(n))) for n in range(attempts)), answer("done")])
    try:
        if fatal_error is not None:
            with pytest.raises(fatal_error):
                await toolkit.functions["demo_echo"]()
        _, record = await run_loop(spec(model, adapt_toolkit(toolkit)), [Message(role="user", content="Echo")])
    finally:
        await manager.shutdown()

    assert record.tools
    assert all(tool.is_error for tool in record.tools)
    assert all(tool.counts_as_tool_failure is (fatal_error is not None) for tool in record.tools)
    assert _FakeClientSession.call_tool_invocation_count == attempts
    final = model.requests[-1].messages[-1]
    assert final.role == "tool"
    assert final.tool_call_error
    if fatal_error is None:
        assert record.failing_tools == {}
        assert len(record.tools) == attempts
        assert final.content == record.tools[-1].result
    else:
        assert record.failing_tools["demo_echo"].failures == MAX_CONSECUTIVE_TOOL_FAILURES
        assert "this call was not executed" in final.content


@pytest.mark.asyncio
async def test_mcp_manager_enforces_startup_timeout(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Bound transport open, initialize, and discovery under startup_timeout_seconds."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    _FakeClientSession.initialize_delay_seconds = 0.05
    manager = MCPServerManager(_runtime_paths(tmp_path))
    config = _ConfigStub(
        {
            "demo": MCPServerConfig(
                transport="stdio",
                command="npx",
                startup_timeout_seconds=0.01,
                call_timeout_seconds=5.0,
            ),
        },
    )
    changed = await manager.sync_servers(config)
    assert changed == set()
    state = manager._states["demo"]
    assert isinstance(state.last_error, MCPTimeoutError)
    assert "startup timed out" in str(state.last_error)
    assert state.refresh_task is not None
    await manager.shutdown()


@pytest.mark.asyncio
async def test_mcp_manager_reraises_recorded_failure_without_growing_its_traceback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Each read of a failed server raises a fresh chained error, leaving the stored traceback untouched."""
    _patch_manager(monkeypatch)
    _FakeClientSession.initialize_delay_seconds = 0.05
    manager = MCPServerManager(_runtime_paths(tmp_path))
    config = _ConfigStub(
        {"demo": MCPServerConfig(transport="stdio", command="npx", startup_timeout_seconds=0.01)},
    )
    await manager.sync_servers(config)
    stored_error = manager._states["demo"].last_error
    assert isinstance(stored_error, MCPTimeoutError)
    stored_traceback_depth = len(traceback.extract_tb(stored_error.__traceback__))

    for _ in range(3):
        with pytest.raises(MCPTimeoutError) as exc_info:
            manager.get_catalog("demo")
        assert exc_info.value is not stored_error
        assert exc_info.value.__cause__ is stored_error
        assert str(exc_info.value) == str(stored_error)
        assert exc_info.value.server_id == "demo"

    assert len(traceback.extract_tb(stored_error.__traceback__)) == stored_traceback_depth
    await manager.shutdown()


@pytest.mark.parametrize(
    "error",
    [
        MCPConnectionError("demo", "connection failed"),
        MCPTimeoutError("demo", "timed out"),
        MCPProtocolError("demo", "invalid response"),
        MCPToolUnavailableError("demo", "missing", ("demo_echo",)),
        MCPToolCallError("demo", "bad arguments", input_schema={"type": "object"}),
    ],
)
def test_mcp_errors_round_trip_through_pickle(error: MCPError) -> None:
    """Process-pool callers can receive every typed error with its message and MCP-specific fields."""
    restored = pickle.loads(pickle.dumps(error))  # noqa: S301 - trusted exception serialized by this test.
    assert type(restored) is type(error)
    assert restored.args == error.args
    assert vars(restored) == vars(error)


@pytest.mark.asyncio
async def test_mcp_manager_reraised_recorded_failure_keeps_subclass_fields(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Fresh re-raises preserve recorded error subclasses whose constructors take extra fields."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    manager = MCPServerManager(_runtime_paths(tmp_path))
    await manager.sync_servers(_ConfigStub({"demo": MCPServerConfig(transport="stdio", command="npx")}))
    state = manager._states["demo"]
    stored_error = MCPToolUnavailableError("demo", "missing", ("demo_echo",))
    state.last_error = stored_error

    with pytest.raises(MCPToolUnavailableError) as exc_info:
        manager.get_catalog("demo")

    assert exc_info.value is not stored_error
    assert exc_info.value.__cause__ is stored_error
    assert str(exc_info.value) == "MCP tool 'missing' is not available for server 'demo'"
    assert exc_info.value.server_id == "demo"
    assert exc_info.value.tool_name == "missing"
    assert exc_info.value.available_tools == ("demo_echo",)
    assert stored_error.__traceback__ is None
    await manager.shutdown()


@pytest.mark.asyncio
async def test_mcp_manager_retries_failed_discovery_and_notifies_on_recovery(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Failed discovery schedules a background retry that notifies catalog consumers on recovery."""
    _patch_manager(monkeypatch)
    monkeypatch.setattr("mindroom.mcp.manager._discovery_retry_delay_seconds", lambda _failures: 0.01)
    _FakeClientSession.tool_list = [_tool("echo")]
    _FakeClientSession.initialize_delay_seconds = 0.05
    recovered: list[str] = []

    async def on_catalog_change(server_id: str) -> None:
        recovered.append(server_id)

    manager = MCPServerManager(_runtime_paths(tmp_path), on_catalog_change=on_catalog_change)
    config = _ConfigStub(
        {"demo": MCPServerConfig(transport="stdio", command="npx", startup_timeout_seconds=0.01)},
    )
    changed = await manager.sync_servers(config)
    assert changed == set()
    state = manager._states["demo"]
    assert isinstance(state.last_error, MCPTimeoutError)
    assert state.consecutive_failures == 1
    retry_task = state.refresh_task
    assert retry_task is not None

    _FakeClientSession.initialize_delay_seconds = 0.0
    await asyncio.wait_for(retry_task, timeout=5)

    assert state.last_error is None
    assert state.catalog is not None
    assert state.consecutive_failures == 0
    assert manager.failed_server_ids() == set()
    assert recovered == ["demo"]
    await manager.shutdown()


@pytest.mark.asyncio
async def test_mcp_manager_shutdown_is_terminal_for_later_sync(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A completed shutdown must reject later reconciliation without recreating sessions."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    manager = MCPServerManager(_runtime_paths(tmp_path))
    config = _ConfigStub({"demo": MCPServerConfig(transport="stdio", command="npx")})
    await manager.sync_servers(config)

    await manager.shutdown()
    assert await manager.sync_servers(config) == set()

    assert manager._config is None
    assert manager._states == {}
    assert manager._scoped_states == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("reload_kind", ["agent_removed", "tool_removed", "scope_changed"])
async def test_mcp_config_reload_retires_unreachable_oauth_scope(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    reload_kind: str,
) -> None:
    """Hot reload should close a scoped OAuth session after its configured access disappears."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    runtime_paths = _runtime_paths(tmp_path)
    server_config = _oauth_mcp_config()
    initial_config = validate_config_with_runtime(
        {
            "defaults": {"tools": []},
            "mcp_servers": {"demo": server_config.model_dump(exclude_none=True)},
            "models": {"default": {"provider": "openai", "id": "test-model"}},
            "agents": {
                "code": {
                    "display_name": "Code",
                    "role": "Use MCP",
                    "tools": ["mcp_demo"],
                    "worker_scope": "shared",
                },
            },
        },
        runtime_paths,
    )
    worker_target = _shared_worker_target("@alice:example.test")
    _save_mcp_oauth_credentials(runtime_paths, worker_target, "code-token")
    credentials_manager = get_runtime_credentials_manager(runtime_paths)
    manager = MCPServerManager(runtime_paths)
    await manager.sync_servers(initial_config)
    await manager.get_request_catalog(
        "demo",
        credentials_manager=credentials_manager,
        worker_target=worker_target,
    )
    base_state = manager._states["demo"]
    scoped_state = next(iter(manager._scoped_states.values()))
    session = scoped_state.session
    assert isinstance(session, _FakeClientSession)

    reloaded_agents: dict[str, object]
    if reload_kind == "agent_removed":
        reloaded_agents = {}
    else:
        reloaded_agents = {
            "code": {
                "display_name": "Code",
                "role": "Use MCP",
                "tools": [] if reload_kind == "tool_removed" else ["mcp_demo"],
                "worker_scope": "shared" if reload_kind == "tool_removed" else "user",
            },
        }
    reloaded_config = validate_config_with_runtime(
        {
            "defaults": {"tools": []},
            "mcp_servers": {"demo": server_config.model_dump(exclude_none=True)},
            "models": {"default": {"provider": "openai", "id": "test-model"}},
            "agents": reloaded_agents,
        },
        runtime_paths,
    )

    try:
        await manager.sync_servers(reloaded_config)

        assert manager._states["demo"] is base_state
        assert manager._scoped_states == {}
        assert manager._retiring_states == {}
        assert scoped_state.retired is True
        assert session.closed is True
        transport_count = len(_FakeClientSession.transport_extra_headers)

        with pytest.raises(MCPConnectionError, match="credential target is no longer configured"):
            await manager.get_request_catalog(
                "demo",
                credentials_manager=credentials_manager,
                worker_target=worker_target,
            )

        assert manager._scoped_states == {}
        assert len(_FakeClientSession.transport_extra_headers) == transport_count
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_mcp_config_reload_keeps_user_scope_reachable_from_another_agent(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A requester-wide session should survive while another user-scoped agent can use it."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    runtime_paths = _runtime_paths(tmp_path)
    server_config = _oauth_mcp_config()

    def config_for_agents(agent_names: tuple[str, ...]) -> Config:
        return validate_config_with_runtime(
            {
                "defaults": {"tools": []},
                "mcp_servers": {"demo": server_config.model_dump(exclude_none=True)},
                "models": {"default": {"provider": "openai", "id": "test-model"}},
                "agents": {
                    agent_name: {
                        "display_name": agent_name.title(),
                        "role": "Use MCP",
                        "tools": ["mcp_demo"],
                        "worker_scope": "user",
                    }
                    for agent_name in agent_names
                },
            },
            runtime_paths,
        )

    worker_target = _worker_target("@alice:example.test", agent_name="code")
    _save_mcp_oauth_credentials(runtime_paths, worker_target, "alice-token")
    credentials_manager = get_runtime_credentials_manager(runtime_paths)
    manager = MCPServerManager(runtime_paths)
    await manager.sync_servers(config_for_agents(("code", "research")))
    await manager.get_request_catalog(
        "demo",
        credentials_manager=credentials_manager,
        worker_target=worker_target,
    )
    scoped_state = next(iter(manager._scoped_states.values()))
    session = scoped_state.session
    assert isinstance(session, _FakeClientSession)

    try:
        await manager.sync_servers(config_for_agents(("research",)))

        assert tuple(manager._scoped_states.values()) == (scoped_state,)
        assert scoped_state.retired is False
        assert session.closed is False
        assert manager.cached_request_catalog("demo", worker_target=worker_target) is None

        with pytest.raises(MCPConnectionError, match="credential target is no longer configured"):
            await manager.get_request_catalog(
                "demo",
                credentials_manager=credentials_manager,
                worker_target=worker_target,
            )

        research_target = _worker_target("@alice:example.test", agent_name="research")
        assert manager.cached_request_catalog("demo", worker_target=research_target) is scoped_state.catalog
        assert (
            await manager.get_request_catalog(
                "demo",
                credentials_manager=credentials_manager,
                worker_target=research_target,
            )
        ).server_id == "demo"
        assert tuple(manager._scoped_states.values()) == (scoped_state,)
        assert session.closed is False
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_mcp_manager_shutdown_drains_every_state_when_one_close_fails(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """One teardown failure cannot strand later captured sessions."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    manager = MCPServerManager(_runtime_paths(tmp_path))
    config = _ConfigStub(
        {
            "first": MCPServerConfig(transport="stdio", command="npx"),
            "second": MCPServerConfig(transport="stdio", command="npx"),
        },
    )
    await manager.sync_servers(config)
    _FakeClientSession.close_exception = RuntimeError("close failed")

    await manager.shutdown()

    assert _FakeClientSession.close_attempt_count == 2
    assert manager._states == {}
    assert manager._scoped_states == {}
    assert await manager.sync_servers(config) == set()


@pytest.mark.asyncio
async def test_mcp_config_reload_drains_every_retired_state_when_one_close_fails(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """One old-generation close failure cannot strand later detached sessions."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    manager = MCPServerManager(_runtime_paths(tmp_path))
    config = _ConfigStub(
        {
            "first": MCPServerConfig(transport="stdio", command="npx"),
            "second": MCPServerConfig(transport="stdio", command="npx"),
        },
    )
    await manager.sync_servers(config)
    _FakeClientSession.close_exception = RuntimeError("close failed")

    assert await manager.sync_servers(_ConfigStub({})) == set()

    assert _FakeClientSession.close_attempt_count == 2
    assert manager._states == {}
    assert manager._retiring_states == {}


@pytest.mark.asyncio
async def test_request_retirement_drains_later_states_before_propagating_cleanup_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """One requester teardown failure cannot prevent cleanup of later detached states."""
    manager = MCPServerManager(_runtime_paths(tmp_path))
    config = MCPServerConfig(transport="stdio", command="npx")
    first = MCPServerState(server_id="first", config=config, retired=True)
    second = MCPServerState(server_id="second", config=config, retired=True)
    manager._retiring_states = {id(first): first, id(second): second}
    drained: list[str] = []

    async def disconnect(state: MCPServerState) -> None:
        drained.append(state.server_id)
        if state is first:
            message = "first cleanup failed"
            raise RuntimeError(message)

    monkeypatch.setattr(manager, "_disconnect_state_when_idle", disconnect)

    with pytest.raises(MCPConnectionError, match="credential-scope session cleanup failed"):
        await manager._drain_retired_oauth_scope_states((first, second))

    assert drained == ["first", "second"]
    assert manager._retiring_states == {id(first): first}


@pytest.mark.asyncio
async def test_mcp_manager_shutdown_finishes_drain_before_propagating_cancellation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Caller cancellation cannot abandon later sessions or make shutdown retry a no-op."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    manager = MCPServerManager(_runtime_paths(tmp_path))
    config = _ConfigStub(
        {
            "first": MCPServerConfig(transport="stdio", command="npx"),
            "second": MCPServerConfig(transport="stdio", command="npx"),
        },
    )
    await manager.sync_servers(config)
    original_disconnect = manager._disconnect_state_when_idle
    first_disconnect_started = asyncio.Event()
    release_first_disconnect = asyncio.Event()
    drained: list[str] = []

    async def delayed_disconnect(state: MCPServerState) -> None:
        drained.append(state.server_id)
        if len(drained) == 1:
            first_disconnect_started.set()
            await release_first_disconnect.wait()
        await original_disconnect(state)

    monkeypatch.setattr(manager, "_disconnect_state_when_idle", delayed_disconnect)
    shutdown_task = asyncio.create_task(manager.shutdown())
    await first_disconnect_started.wait()
    shutdown_task.cancel()
    await asyncio.sleep(0)

    assert not shutdown_task.done()
    release_first_disconnect.set()
    with pytest.raises(asyncio.CancelledError):
        await shutdown_task

    assert drained == ["first", "second"]
    assert manager._states == {}
    assert manager._scoped_states == {}
    await manager.shutdown()


@pytest.mark.asyncio
async def test_mcp_manager_shutdown_fences_sync_resuming_after_await(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Reconciliation paused during old-generation drain must not survive shutdown."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    manager = MCPServerManager(_runtime_paths(tmp_path))
    await manager.sync_servers(_ConfigStub({"old": MCPServerConfig(transport="stdio", command="npx")}))
    drain_entered = asyncio.Event()
    allow_drain = asyncio.Event()
    original_drain = manager._drain_retired_states

    async def delayed_drain(states: tuple[MCPServerState, ...]) -> None:
        drain_entered.set()
        await allow_drain.wait()
        await original_drain(states)

    monkeypatch.setattr(manager, "_drain_retired_states", delayed_drain)
    sync_task = asyncio.create_task(
        manager.sync_servers(_ConfigStub({"new": MCPServerConfig(transport="stdio", command="npx")})),
    )
    await drain_entered.wait()
    await manager.shutdown()
    allow_drain.set()
    assert await sync_task == set()

    assert manager._config is None
    assert manager._states == {}
    assert manager._scoped_states == {}


def _pause_before_publication(
    monkeypatch: pytest.MonkeyPatch,
    manager: MCPServerManager,
) -> tuple[asyncio.Event, asyncio.Event]:
    """Pause ``manager`` once it discovers a catalog, at the last suspension before the catalog publishes.

    Return the event set once discovery finished, and the event that lets the publication go on.
    """
    discovered = asyncio.Event()
    release = asyncio.Event()
    original_connect = manager._connect_and_discover
    original_validate = manager._validate_authoritative_oauth_lease

    async def observed_connect(
        state: MCPServerState,
        *,
        auth_headers: Mapping[str, str] | None = None,
    ) -> MCPServerCatalog:
        catalog = await original_connect(state, auth_headers=auth_headers)
        discovered.set()
        return catalog

    async def paused_validate(state: MCPServerState, authorization_lease: object) -> None:
        # Its call after discovery is the last suspension before the catalog publishes.
        if discovered.is_set():
            await release.wait()
        await original_validate(state, authorization_lease)

    monkeypatch.setattr(manager, "_connect_and_discover", observed_connect)
    monkeypatch.setattr(manager, "_validate_authoritative_oauth_lease", paused_validate)
    return discovered, release


@pytest.mark.asyncio
async def test_mcp_manager_shutdown_fences_catalog_publication_after_discovery(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A discovered catalog must not publish after shutdown retires its state."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    manager = MCPServerManager(_runtime_paths(tmp_path))
    config = _ConfigStub({"demo": MCPServerConfig(transport="stdio", command="npx")})
    discovery_finished, release = _pause_before_publication(monkeypatch, manager)
    sync_task = asyncio.create_task(manager.sync_servers(config))
    await discovery_finished.wait()
    captured_state = manager._states["demo"]
    shutdown_started = asyncio.Event()
    original_disconnect = manager._disconnect_state_when_idle

    async def observed_disconnect(state: MCPServerState) -> None:
        shutdown_started.set()
        await original_disconnect(state)

    monkeypatch.setattr(manager, "_disconnect_state_when_idle", observed_disconnect)
    shutdown_task = asyncio.create_task(manager.shutdown())
    await shutdown_started.wait()
    release.set()

    await shutdown_task
    assert await sync_task == set()
    assert captured_state.retired is True
    assert captured_state.catalog is None
    assert captured_state.connected is False


@pytest.mark.asyncio
async def test_mcp_manager_shutdown_waits_for_state_already_removed_for_retirement(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Shutdown must retain ownership of a state popped before its awaited drain."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    manager = MCPServerManager(_runtime_paths(tmp_path))
    await manager.sync_servers(_ConfigStub({"demo": MCPServerConfig(transport="stdio", command="npx")}))
    drain_started = asyncio.Event()
    allow_drain = asyncio.Event()
    original_disconnect = manager._disconnect_state_when_idle

    async def delayed_disconnect(state: MCPServerState) -> None:
        drain_started.set()
        await allow_drain.wait()
        await original_disconnect(state)

    monkeypatch.setattr(manager, "_disconnect_state_when_idle", delayed_disconnect)
    removal_task = asyncio.create_task(manager.sync_servers(_ConfigStub({})))
    await drain_started.wait()
    shutdown_task = asyncio.create_task(manager.shutdown())
    await asyncio.sleep(0)

    assert not shutdown_task.done()
    allow_drain.set()
    await removal_task
    await shutdown_task
    assert _FakeClientSession.sessions[0].closed is True


def test_discovery_retry_delay_saturates_for_long_outages() -> None:
    """The backoff delay must stay at the cap for arbitrarily long outages instead of overflowing."""
    delays = [_discovery_retry_delay_seconds(failures) for failures in (1, 2, 3, 4, 5)]
    assert delays == [5.0, 10.0, 20.0, 40.0, 60.0]
    assert _discovery_retry_delay_seconds(100_000) == 60.0


@pytest.mark.asyncio
async def test_mcp_manager_failed_required_server_ids(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Only servers marked required should block dependent entity startup when failed."""
    _patch_manager(monkeypatch)
    _FakeClientSession.initialize_delay_seconds = 0.05
    manager = MCPServerManager(_runtime_paths(tmp_path))
    config = _ConfigStub(
        {
            "optional": MCPServerConfig(transport="stdio", command="npx", startup_timeout_seconds=0.01),
            "mandatory": MCPServerConfig(
                transport="stdio",
                command="npx",
                startup_timeout_seconds=0.01,
                required=True,
            ),
        },
    )
    await manager.sync_servers(config)
    assert manager.failed_server_ids() == {"optional", "mandatory"}
    assert manager.failed_required_server_ids() == {"mandatory"}
    await manager.shutdown()


@pytest.mark.asyncio
async def test_mcp_manager_paginates_catalog_discovery(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Follow MCP pagination cursors until the full tool catalog is collected."""
    _patch_manager(monkeypatch)
    _FakeClientSession.planned_tool_pages = [
        ListToolsResult(tools=[_tool("echo")], next_cursor="page-2"),
        ListToolsResult(tools=[_tool("ping")]),
    ]
    manager = MCPServerManager(_runtime_paths(tmp_path))
    config = _ConfigStub({"demo": MCPServerConfig(transport="stdio", command="npx")})
    changed = await manager.sync_servers(config)
    assert changed == {"demo"}
    catalog = manager.get_catalog("demo")
    assert [tool.remote_name for tool in catalog.tools] == ["echo", "ping"]
    assert _FakeClientSession.listed_cursors == [None, "page-2"]


@pytest.mark.asyncio
async def test_mcp_manager_deduplicates_reconnects_without_replaying_concurrent_calls(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Reconnect once, but never replay ambiguous concurrent remote dispatches."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    _FakeClientSession.parallel_call_gate = asyncio.Event()
    _FakeClientSession.parallel_call_target_count = 2
    _FakeClientSession.planned_tool_results = [
        BrokenPipeError("transport closed"),
        BrokenPipeError("transport closed"),
        CallToolResult(content=[mcp_types.TextContent(type="text", text="pong")]),
        CallToolResult(content=[mcp_types.TextContent(type="text", text="pong")]),
    ]
    manager = MCPServerManager(_runtime_paths(tmp_path))
    config = _ConfigStub(
        {"demo": MCPServerConfig(transport="stdio", command="npx", max_concurrent_calls=2)},
    )
    await manager.sync_servers(config)
    results = await asyncio.gather(
        manager.call_tool("demo", "echo", {"value": "ping-1"}),
        manager.call_tool("demo", "echo", {"value": "ping-2"}),
        return_exceptions=True,
    )
    assert all(isinstance(result, MCPConnectionError) for result in results)
    assert all("outcome is unknown; retry manually" in str(result) for result in results)
    assert _FakeClientSession.call_tool_invocation_count == 2
    assert len(_FakeClientSession.sessions) == 2


@pytest.mark.asyncio
async def test_mcp_manager_refresh_waits_for_in_flight_calls(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Do not disconnect one catalog while an in-flight tool call still holds the transport."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    _FakeClientSession.planned_tool_results = [
        CallToolResult(content=[mcp_types.TextContent(type="text", text="pong")]),
    ]
    _FakeClientSession.call_started_event = asyncio.Event()
    _FakeClientSession.call_continue_event = asyncio.Event()
    manager = MCPServerManager(_runtime_paths(tmp_path))
    config = _ConfigStub({"demo": MCPServerConfig(transport="stdio", command="npx")})
    await manager.sync_servers(config)
    initial_session = _FakeClientSession.sessions[0]

    call_task = asyncio.create_task(manager.call_tool("demo", "echo", {"value": "ping"}))
    await _FakeClientSession.call_started_event.wait()

    message_handler = initial_session.message_handler
    assert message_handler is not None
    await message_handler(
        ToolListChangedNotification(method="notifications/tools/list_changed"),
    )
    refresh_task = manager._states["demo"].refresh_task
    assert refresh_task is not None
    await asyncio.sleep(0)
    assert not initial_session.closed
    assert not refresh_task.done()

    _FakeClientSession.call_continue_event.set()
    result = await call_task
    assert result.content == "pong"

    await refresh_task
    assert initial_session.closed
    assert len(_FakeClientSession.sessions) == 2


@pytest.mark.asyncio
async def test_mcp_manager_handles_tools_list_changed_notifications(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Schedule a catalog refresh when the server sends a tools-changed notification."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    manager = MCPServerManager(_runtime_paths(tmp_path))
    config = _ConfigStub({"demo": MCPServerConfig(transport="stdio", command="npx")})
    await manager.sync_servers(config)
    refreshed: list[str] = []

    async def fake_refresh(state: MCPServerState, *, notify: bool) -> bool:
        assert notify is True
        state.stale = False
        refreshed.append(state.server_id)
        return False

    monkeypatch.setattr(manager, "_refresh_server_catalog", fake_refresh)
    message_handler = _FakeClientSession.sessions[0].message_handler
    assert message_handler is not None
    await message_handler(
        ToolListChangedNotification(method="notifications/tools/list_changed"),
    )
    refresh_task = manager._states["demo"].refresh_task
    assert refresh_task is not None
    await refresh_task
    assert refreshed == ["demo"]


@pytest.mark.asyncio
async def test_mcp_manager_spaces_refreshes_for_repeated_tools_list_changed_notifications(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A server repeating tools-changed notifications gets at most one catalog refresh per interval."""
    _patch_manager(monkeypatch)
    monkeypatch.setattr(mcp_manager_module, "_STALE_REFRESH_MIN_INTERVAL_SECONDS", 0.5)
    _FakeClientSession.tool_list = [_tool("echo")]
    manager = MCPServerManager(_runtime_paths(tmp_path))
    config = _ConfigStub({"demo": MCPServerConfig(transport="stdio", command="npx")})
    await manager.sync_servers(config)
    refreshed_at: list[float] = []

    async def fake_refresh(state: MCPServerState, *, notify: bool) -> bool:
        assert notify is True
        state.stale = False
        refreshed_at.append(time.monotonic())
        return True

    monkeypatch.setattr(manager, "_refresh_server_catalog", fake_refresh)
    message_handler = _FakeClientSession.sessions[0].message_handler
    assert message_handler is not None
    for _ in range(20):
        await message_handler(
            ToolListChangedNotification(method="notifications/tools/list_changed"),
        )
        for _ in range(3):
            await asyncio.sleep(0)

    assert len(refreshed_at) == 1
    deferred_refresh = manager._states["demo"].refresh_task
    assert deferred_refresh is not None
    assert not deferred_refresh.done()
    await asyncio.wait_for(deferred_refresh, timeout=5)
    assert len(refreshed_at) == 2
    assert refreshed_at[1] - refreshed_at[0] >= 0.5


@pytest.mark.asyncio
async def test_mcp_manager_spaces_the_next_refresh_from_a_delayed_refresh_end(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A refresh that waited past its slot for a running call is not followed by an immediate reconnect."""
    _patch_manager(monkeypatch)
    monkeypatch.setattr(mcp_manager_module, "_STALE_REFRESH_MIN_INTERVAL_SECONDS", 0.2)
    _FakeClientSession.tool_list = [_tool("echo")]
    manager = MCPServerManager(_runtime_paths(tmp_path))
    config = _ConfigStub({"demo": MCPServerConfig(transport="stdio", command="npx")})
    await manager.sync_servers(config)
    state = manager._states["demo"]
    discovered_at: list[float] = []
    original_connect = manager._connect_and_discover

    async def observed_connect(
        discovered: MCPServerState,
        *,
        auth_headers: Mapping[str, str] | None = None,
    ) -> MCPServerCatalog:
        discovered_at.append(time.monotonic())
        return await original_connect(discovered, auth_headers=auth_headers)

    monkeypatch.setattr(manager, "_connect_and_discover", observed_connect)

    async def send_tools_changed() -> None:
        message_handler = _FakeClientSession.sessions[-1].message_handler
        assert message_handler is not None
        await message_handler(
            ToolListChangedNotification(method="notifications/tools/list_changed"),
        )

    async with state.call_lock.read():
        await send_tools_changed()
        async with asyncio.timeout(5):
            while state.stale:  # noqa: ASYNC110
                await asyncio.sleep(0)
        # The first refresh now waits for this call; a second notification arrives meanwhile.
        await send_tools_changed()
        await asyncio.sleep(0.3)
    async with asyncio.timeout(5):
        while (refresh_task := state.refresh_task) is not None:
            await refresh_task

    assert len(discovered_at) == 2
    assert discovered_at[1] - discovered_at[0] >= 0.2


@pytest.mark.asyncio
async def test_mcp_manager_notifies_deferred_change_already_published_by_a_request(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A request that publishes a changed catalog while its refresh is deferred must not hide the change."""
    _patch_manager(monkeypatch)
    monkeypatch.setattr(mcp_manager_module, "_STALE_REFRESH_MIN_INTERVAL_SECONDS", 0.5)
    _FakeClientSession.tool_list = [_tool("echo")]
    catalog_changes: list[str] = []

    async def on_catalog_change(server_id: str) -> None:
        catalog_changes.append(server_id)

    manager = MCPServerManager(_runtime_paths(tmp_path), on_catalog_change=on_catalog_change)
    config = _ConfigStub({"demo": MCPServerConfig(transport="stdio", command="npx")})
    await manager.sync_servers(config)
    state = manager._states["demo"]

    async def send_tools_changed() -> asyncio.Task[None]:
        message_handler = _FakeClientSession.sessions[-1].message_handler
        assert message_handler is not None
        await message_handler(
            ToolListChangedNotification(method="notifications/tools/list_changed"),
        )
        assert state.refresh_task is not None
        return state.refresh_task

    await asyncio.wait_for(await send_tools_changed(), timeout=5)
    assert catalog_changes == []

    _FakeClientSession.tool_list = [_tool("echo"), _tool("ping")]
    deferred_refresh = await send_tools_changed()
    catalog = await manager.get_request_catalog("demo", credentials_manager=None, worker_target=None)
    assert [tool.remote_name for tool in catalog.tools] == ["echo", "ping"]
    assert not deferred_refresh.done()
    assert catalog_changes == []

    await asyncio.wait_for(deferred_refresh, timeout=5)
    assert catalog_changes == ["demo"]


@pytest.mark.asyncio
async def test_mcp_manager_notifies_change_published_silently_after_a_failed_refresh(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A request that recovers a catalog lost to a failed refresh must not hide a tool change from dependents."""
    _patch_manager(monkeypatch)
    monkeypatch.setattr(mcp_manager_module, "_STALE_REFRESH_MIN_INTERVAL_SECONDS", 0.5)
    _FakeClientSession.tool_list = [_tool("echo")]
    catalog_changes: list[str] = []

    async def on_catalog_change(server_id: str) -> None:
        catalog_changes.append(server_id)

    manager = MCPServerManager(_runtime_paths(tmp_path), on_catalog_change=on_catalog_change)
    config = _ConfigStub({"demo": MCPServerConfig(transport="stdio", command="npx")})
    await manager.sync_servers(config)
    state = manager._states["demo"]

    async def send_tools_changed() -> asyncio.Task[None]:
        message_handler = _FakeClientSession.sessions[-1].message_handler
        assert message_handler is not None
        await message_handler(
            ToolListChangedNotification(method="notifications/tools/list_changed"),
        )
        assert state.refresh_task is not None
        return state.refresh_task

    await asyncio.wait_for(await send_tools_changed(), timeout=5)
    _FakeClientSession.tool_list = [_tool("echo"), _tool("ping")]
    deferred_refresh = await send_tools_changed()
    state.catalog = None
    catalog = await manager.get_request_catalog("demo", credentials_manager=None, worker_target=None)
    assert [tool.remote_name for tool in catalog.tools] == ["echo", "ping"]
    assert catalog_changes == []

    await asyncio.wait_for(deferred_refresh, timeout=5)
    assert catalog_changes == ["demo"]


@pytest.mark.asyncio
async def test_mcp_manager_reschedules_refresh_when_catalog_goes_stale_mid_refresh(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A second tools-changed notification during refresh should schedule a follow-up refresh."""
    _patch_manager(monkeypatch)
    monkeypatch.setattr(mcp_manager_module, "_STALE_REFRESH_MIN_INTERVAL_SECONDS", 0.0)
    _FakeClientSession.tool_list = [_tool("echo")]
    manager = MCPServerManager(_runtime_paths(tmp_path))
    config = _ConfigStub({"demo": MCPServerConfig(transport="stdio", command="npx")})
    await manager.sync_servers(config)

    refresh_started = asyncio.Event()
    second_refresh_started = asyncio.Event()
    allow_first_refresh_to_finish = asyncio.Event()
    allow_second_refresh_to_finish = asyncio.Event()
    refresh_calls: list[bool] = []

    async def fake_refresh(
        state: MCPServerState,
        *,
        notify: bool,
        expected_refresh_revision: int | None = None,
    ) -> bool:
        del expected_refresh_revision
        refresh_calls.append(notify)
        state.stale = False
        if len(refresh_calls) == 1:
            refresh_started.set()
            await allow_first_refresh_to_finish.wait()
        if len(refresh_calls) == 2:
            second_refresh_started.set()
            await allow_second_refresh_to_finish.wait()
        return False

    monkeypatch.setattr(manager, "_refresh_server_catalog", fake_refresh)
    message_handler = _FakeClientSession.sessions[0].message_handler
    assert message_handler is not None

    await message_handler(
        ToolListChangedNotification(method="notifications/tools/list_changed"),
    )
    first_refresh_task = manager._states["demo"].refresh_task
    assert first_refresh_task is not None
    await refresh_started.wait()

    await message_handler(
        ToolListChangedNotification(method="notifications/tools/list_changed"),
    )

    allow_first_refresh_to_finish.set()
    await asyncio.wait_for(second_refresh_started.wait(), timeout=1)
    second_refresh_task = manager._states["demo"].refresh_task
    assert second_refresh_task is not None
    assert second_refresh_task is not first_refresh_task
    allow_second_refresh_to_finish.set()
    await asyncio.wait_for(first_refresh_task, timeout=1)
    await asyncio.wait_for(second_refresh_task, timeout=1)

    assert refresh_calls == [True, True]


@pytest.mark.asyncio
async def test_mcp_manager_marks_colliding_catalogs_as_failed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Record discovery failures when remote tool names collide after prefixing."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo"), _tool("echo")]
    manager = MCPServerManager(_runtime_paths(tmp_path))
    config = _ConfigStub({"demo": MCPServerConfig(transport="stdio", command="npx")})
    changed = await manager.sync_servers(config)
    assert changed == set()
    assert manager.failed_server_ids() == {"demo"}


def _code_agent(
    config: Config,
    runtime_paths: RuntimePaths,
    execution_identity: ToolExecutionIdentity | None = None,
) -> AgentBuild:
    """Build agent ``code`` on its model with the published plugins, as a turn without questions or knowledge does."""
    return create_agent(
        "code",
        config,
        runtime_paths,
        execution_identity=execution_identity,
        include_interactive_questions=False,
        knowledge=None,
        model=turn_model(config, runtime_paths, "code"),
        plugins=config_plugins(config, runtime_paths),
    )


def _function_names(agent: AgentBuild) -> list[str]:
    return [function.name for toolkit in agent.spec.toolkits for function in toolkit.functions]


@pytest.mark.asyncio
async def test_a_cross_server_collision_keeps_both_servers_and_leaves_the_name_out_of_the_agent(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Two servers offering one function name both stay connected; an agent with both offers neither copy."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    runtime_paths = _runtime_paths(tmp_path)
    manager = MCPServerManager(runtime_paths)
    config = _cross_server_collision_config(runtime_paths)
    persist_entity_accounts(config, runtime_paths)
    assert await manager.sync_servers(config) == {"demo", "other"}
    assert manager.failed_server_ids() == set()

    bind_mcp_server_manager(manager)
    try:
        agent = _code_agent(config, runtime_paths)
        assert manager.get_catalog("demo").tools[0].function_name == "shared_echo"
        assert manager.get_catalog("other").tools[0].function_name == "shared_echo"
    finally:
        await manager.shutdown()
    assert "shared_echo" not in _function_names(agent)


@pytest.mark.asyncio
async def test_a_requester_catalog_sharing_a_name_with_another_server_keeps_both_catalogs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A requester's OAuth catalog that repeats another server's function name publishes, and neither session drains."""
    _patch_manager(monkeypatch)
    runtime_paths = _runtime_paths(tmp_path)
    worker_target = _worker_target("@alice:example.test")
    _save_mcp_oauth_credentials(runtime_paths, worker_target, "alice-token")
    credentials_manager = get_runtime_credentials_manager(runtime_paths)
    config = _oauth_non_oauth_collision_config(runtime_paths)
    manager = MCPServerManager(runtime_paths)
    _FakeClientSession.tool_list = [_tool("echo")]
    try:
        assert await manager.sync_servers(config) == {"other"}
        other_state = manager._states["other"]
        other_session = other_state.session

        catalog = await manager.get_request_catalog(
            "demo",
            credentials_manager=credentials_manager,
            worker_target=worker_target,
        )

        assert [tool.function_name for tool in catalog.tools] == ["shared_echo"]
        oauth_state = next(state for state in manager._scoped_states.values() if state.server_id == "demo")
        assert oauth_state.last_error is None
        assert other_state.last_error is None
        assert other_state.catalog is not None
        assert other_state.session is other_session
        assert isinstance(other_session, _FakeClientSession)
        assert other_session.closed is False
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("operation", "message"),
    [
        ("catalog", "authorization changed repeatedly during catalog resolution"),
        ("tool", "authorization changed repeatedly during tool dispatch"),
    ],
)
async def test_mcp_manager_bounds_repeated_authorization_changes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    operation: str,
    message: str,
) -> None:
    """Credential churn eventually fails one request instead of retrying forever."""
    manager = MCPServerManager(_runtime_paths(tmp_path))
    await manager.sync_servers(_ConfigStub({"demo": _oauth_mcp_config()}))
    monkeypatch.setattr(mcp_manager_module, "_MAX_REQUEST_STATE_RETRIES", 2)
    state = manager._states["demo"]
    authorization_lease = SimpleNamespace(headers={})
    attempts = 0

    async def request_state_and_headers(*_args: object, **_kwargs: object) -> tuple[object, object]:
        return state, authorization_lease

    async def reject_changed_authorization(*_args: object, **_kwargs: object) -> bool:
        nonlocal attempts
        attempts += 1
        raise _MCPAuthorizationChangedError

    monkeypatch.setattr(manager, "_request_state_and_headers", request_state_and_headers)
    monkeypatch.setattr(manager, "_refresh_server_catalog", reject_changed_authorization)

    if operation == "catalog":
        operation_call = manager.get_request_catalog("demo", credentials_manager=None, worker_target=None)
    else:
        operation_call = manager.call_tool("demo", "echo", {})
    with pytest.raises(MCPConnectionError, match=message):
        await operation_call

    assert attempts == 2


@pytest.mark.asyncio
async def test_mcp_manager_bounds_repeated_configuration_changes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Config churn eventually fails one request instead of retrying forever."""
    manager = MCPServerManager(_runtime_paths(tmp_path))
    monkeypatch.setattr(mcp_manager_module, "_MAX_REQUEST_STATE_RETRIES", 2)
    attempts = 0

    async def reject_changed_configuration(*_args: object, **_kwargs: object) -> tuple[object, object]:
        nonlocal attempts
        attempts += 1
        raise _MCPConfigurationChangedError

    monkeypatch.setattr(manager, "_request_state_and_headers_once", reject_changed_configuration)

    with pytest.raises(MCPConnectionError, match="configuration changed repeatedly during request resolution"):
        await manager._request_state_and_headers("demo", credentials_manager=None, worker_target=None)

    assert attempts == 2


@pytest.mark.asyncio
async def test_agent_creation_hides_catalogless_oauth_bridge_collisions(tmp_path: Path) -> None:
    """Failed OAuth bridge collisions must not survive the final agent projection."""
    runtime_paths = _runtime_paths(tmp_path)
    manager = MCPServerManager(runtime_paths)
    oauth_server = _oauth_mcp_config().model_copy(update={"tool_prefix": "shared"})
    config = validate_config_with_runtime(
        {
            "mcp_servers": {
                "demo": oauth_server.model_dump(exclude_none=True),
                "other": oauth_server.model_dump(exclude_none=True),
            },
            "models": {
                "default": {
                    "provider": "openai",
                    "id": "gpt-4o-mini",
                },
            },
            "agents": {
                "code": {
                    "display_name": "Code",
                    "role": "Use MCP",
                    "tools": ["mcp_demo", "mcp_other"],
                    "worker_scope": "user",
                },
            },
        },
        runtime_paths,
    )
    persist_entity_accounts(config, runtime_paths)
    await manager.sync_servers(config)
    worker_target = _worker_target("@alice:example.test")

    bind_mcp_server_manager(manager)
    try:
        agent = _code_agent(config, runtime_paths, worker_target.execution_identity)
    finally:
        await manager.shutdown()

    function_names = _function_names(agent)
    assert "shared_connection_status" not in function_names
    assert "shared_list_tools" not in function_names
    assert "shared_call_tool" not in function_names


@pytest.mark.asyncio
async def test_mcp_manager_rejects_overlong_function_names(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Fail discovery when one provider-visible function name exceeds the model limit."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("x" * 60)]
    manager = MCPServerManager(_runtime_paths(tmp_path))
    config = _ConfigStub({"demo": MCPServerConfig(transport="stdio", command="npx", tool_prefix="demo")})
    changed = await manager.sync_servers(config)
    assert changed == set()
    assert manager.failed_server_ids() == {"demo"}
    error = manager._states["demo"].last_error
    assert isinstance(error, MCPProtocolError)
    assert "at most 64 characters" in str(error)


@pytest.mark.asyncio
async def test_a_local_collision_keeps_the_server_and_leaves_out_only_its_mcp_function(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The local function keeps its name whatever the tool order, and the server's other functions stay offered."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("shell_command"), _tool("status")]
    runtime_paths = _runtime_paths(tmp_path)
    config = validate_config_with_runtime(
        {
            "mcp_servers": {
                "demo": {
                    "transport": "stdio",
                    "command": "npx",
                    "tool_prefix": "run",
                },
            },
            "models": {"default": {"provider": "openai", "id": "test-model"}},
            "agents": {
                "code": {
                    "display_name": "Code",
                    "role": "Write code",
                    "tools": ["mcp_demo", "shell"],
                },
            },
        },
        runtime_paths,
    )
    persist_entity_accounts(config, runtime_paths)
    manager = MCPServerManager(runtime_paths)
    assert await manager.sync_servers(config) == {"demo"}
    assert manager.failed_server_ids() == set()

    bind_mcp_server_manager(manager)
    try:
        agent = _code_agent(config, runtime_paths)
    finally:
        await manager.shutdown()
    owners = {function.name: toolkit.name for toolkit in agent.spec.toolkits for function in toolkit.functions}
    assert owners["run_shell_command"] == "shell_tools"
    assert owners["run_status"] == "mcp_demo"


@pytest.mark.asyncio
async def test_mcp_manager_allows_memory_mcp_function_when_memory_backend_none(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Do not reserve memory function names when the agent memory backend is disabled."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("memory")]
    runtime_paths = _runtime_paths(tmp_path)
    config = validate_config_with_runtime(
        {
            "mcp_servers": {
                "demo": {
                    "transport": "stdio",
                    "command": "npx",
                    "tool_prefix": "add",
                },
            },
            "models": {"default": {"provider": "openai", "id": "test-model"}},
            "agents": {
                "code": {
                    "display_name": "Code",
                    "role": "Write code",
                    "tools": ["memory", "mcp_demo"],
                    "memory_backend": "none",
                },
            },
        },
        runtime_paths,
    )
    manager = MCPServerManager(runtime_paths)

    changed = await manager.sync_servers(config)

    assert changed == {"demo"}
    assert manager.failed_server_ids() == set()


@pytest.mark.asyncio
async def test_oauth_mcp_catalog_projection_hides_function_colliding_with_deferred_local_tool(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Late OAuth discovery hides the MCP function that collides with an always-attached deferred local tool."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("shell_command")]
    runtime_paths = _runtime_paths(tmp_path)
    worker_target = _worker_target("@alice:example.test")
    _save_mcp_oauth_credentials(runtime_paths, worker_target, "alice-token")
    config = validate_config_with_runtime(
        {
            "mcp_servers": {
                "demo": {
                    **_oauth_mcp_config().model_dump(exclude_none=True),
                    "tool_prefix": "run",
                },
            },
            "models": {
                "default": {
                    "provider": "openai",
                    "id": "gpt-4o-mini",
                },
            },
            "agents": {
                "code": {
                    "display_name": "Code",
                    "role": "Write code",
                    "tools": ["mcp_demo", {"shell": {"defer": True}}],
                    "worker_scope": "user",
                },
            },
        },
        runtime_paths,
    )
    persist_entity_accounts(config, runtime_paths)
    manager = MCPServerManager(runtime_paths)
    await manager.sync_servers(config)

    bind_mcp_server_manager(manager)
    try:
        await manager.get_request_catalog(
            "demo",
            credentials_manager=get_runtime_credentials_manager(runtime_paths),
            worker_target=worker_target,
        )

        agent = _code_agent(config, runtime_paths, worker_target.execution_identity)
    finally:
        await manager.shutdown()

    mcp_toolkit = next(toolkit for toolkit in agent.spec.toolkits if toolkit.name == "mcp_demo")
    mcp_functions = {function.name for function in mcp_toolkit.functions}
    function_names = _function_names(agent)
    assert function_names.count("run_shell_command") == 1
    assert "run_shell_command" not in mcp_functions
    assert "run_call_tool" in mcp_functions


@pytest.mark.asyncio
async def test_failed_deferred_non_oauth_mcp_server_is_left_out_of_agent_construction(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A failed deferred-only MCP server attaches nothing, so the agent gets no empty search toolkit."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("x" * 60)]
    runtime_paths = _runtime_paths(tmp_path)
    config = validate_config_with_runtime(
        {
            "mcp_servers": {
                "demo": {
                    "transport": "stdio",
                    "command": "npx",
                },
            },
            "models": {
                "default": {
                    "provider": "openai",
                    "id": "gpt-4o-mini",
                },
            },
            "agents": {
                "code": {
                    "display_name": "Code",
                    "role": "Write code",
                    "tools": [{"mcp_demo": {"defer": True}}],
                },
            },
        },
        runtime_paths,
    )
    persist_entity_accounts(config, runtime_paths)
    manager = MCPServerManager(runtime_paths)

    changed = await manager.sync_servers(config)

    assert changed == set()
    assert manager.failed_server_ids() == {"demo"}

    bind_mcp_server_manager(manager)
    agent = _code_agent(config, runtime_paths)
    tool_names = [toolkit.name for toolkit in agent.spec.toolkits]
    assert "mcp_demo" not in tool_names
    assert "dynamic_tools" not in tool_names


@pytest.mark.asyncio
async def test_agent_creation_omits_tools_of_failed_optional_mcp_server(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A timed-out optional MCP server must not break agent construction, only drop its toolkit."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    _FakeClientSession.initialize_delay_seconds = 0.05
    runtime_paths = _runtime_paths(tmp_path)
    config = validate_config_with_runtime(
        {
            "mcp_servers": {
                "demo": {
                    "transport": "stdio",
                    "command": "npx",
                    "startup_timeout_seconds": 0.01,
                },
            },
            "models": {
                "default": {
                    "provider": "openai",
                    "id": "gpt-4o-mini",
                },
            },
            "agents": {
                "code": {
                    "display_name": "Code",
                    "role": "Write code",
                    "tools": ["mcp_demo"],
                },
            },
        },
        runtime_paths,
    )
    persist_entity_accounts(config, runtime_paths)
    manager = MCPServerManager(runtime_paths)

    changed = await manager.sync_servers(config)

    assert changed == set()
    assert manager.failed_server_ids() == {"demo"}
    assert manager.failed_required_server_ids() == set()

    bind_mcp_server_manager(manager)
    try:
        agent = _code_agent(config, runtime_paths)
    finally:
        await manager.shutdown()

    assert not any(toolkit.name == "mcp_demo" for toolkit in agent.spec.toolkits)


@pytest.mark.asyncio
async def test_an_oauth_catalog_reusing_a_bridge_function_name_fails_its_discovery(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A remote tool named like an OAuth bridge function fails that requester's discovery, not the server."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("list_tools")]
    runtime_paths = _runtime_paths(tmp_path)
    worker_target = _worker_target("@alice:example.test")
    _save_mcp_oauth_credentials(runtime_paths, worker_target, "alice-token")
    credentials_manager = get_runtime_credentials_manager(runtime_paths)
    manager = MCPServerManager(runtime_paths)
    config = validate_config_with_runtime(
        {
            "mcp_servers": {
                "demo": _oauth_mcp_config().model_dump(exclude_none=True),
            },
            "models": {"default": {"provider": "openai", "id": "test-model"}},
            "agents": {
                "code": {
                    "display_name": "Code",
                    "role": "Use MCP",
                    "tools": ["mcp_demo"],
                    "worker_scope": "user",
                },
            },
        },
        runtime_paths,
    )
    await manager.sync_servers(config)

    with pytest.raises(MCPProtocolError, match="demo_list_tools"):
        await manager.get_request_catalog(
            "demo",
            credentials_manager=credentials_manager,
            worker_target=worker_target,
        )

    assert manager.failed_server_ids() == set()
    assert manager._states["demo"].last_error is None
    error = next(iter(manager._scoped_states.values())).last_error
    assert isinstance(error, MCPProtocolError)
    assert str(error) == "MCP server 'demo' exposes duplicate function name 'demo_list_tools'"


@pytest.mark.asyncio
async def test_mcp_manager_cancellation_closes_transport_during_discovery(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Cancelling discovery should still close the in-flight session transport."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    _FakeClientSession.initialize_delay_seconds = 0.1
    manager = MCPServerManager(_runtime_paths(tmp_path))
    config = _ConfigStub({"demo": MCPServerConfig(transport="stdio", command="npx", startup_timeout_seconds=5.0)})

    sync_task = asyncio.create_task(manager.sync_servers(config))
    await asyncio.sleep(0.01)
    sync_task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await sync_task

    assert _FakeClientSession.sessions
    assert _FakeClientSession.sessions[0].closed is True


@pytest.mark.asyncio
async def test_mcp_manager_cancellation_closes_transport_after_discovery_before_publication(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Cancelling lease validation or catalog publication cannot orphan a discovered session."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    manager = MCPServerManager(_runtime_paths(tmp_path))
    config = _ConfigStub({"demo": MCPServerConfig(transport="stdio", command="npx")})
    discovered, _release = _pause_before_publication(monkeypatch, manager)
    sync_task = asyncio.create_task(manager.sync_servers(config))
    await discovered.wait()
    sync_task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await sync_task

    assert _FakeClientSession.sessions[0].closed is True


@pytest.fixture
def stuck_mcp_close(monkeypatch: pytest.MonkeyPatch) -> tuple[asyncio.Event, asyncio.Event]:
    """Hold the first session's exit even after cancellation; report and fail its late exit."""
    _patch_manager(monkeypatch)
    cancelled, release = asyncio.Event(), asyncio.Event()
    original_exit = _FakeClientSession.__aexit__

    async def delayed_exit(session: _FakeClientSession, *args: object) -> None:
        if session is not _FakeClientSession.sessions[0]:
            await original_exit(session, *args)
            return
        assert session.entered_task is asyncio.current_task()
        while not release.is_set():
            try:
                await release.wait()
            except asyncio.CancelledError:
                cancelled.set()
        msg = "late MCP cleanup error"
        raise RuntimeError(msg)

    monkeypatch.setattr(_FakeClientSession, "__aexit__", delayed_exit)
    return cancelled, release


@pytest.mark.asyncio
@pytest.mark.parametrize("close_failure", ["error", "timeout", "oauth-timeout"])
async def test_mcp_reconnect_survives_failed_teardown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stuck_mcp_close: tuple[asyncio.Event, asyncio.Event],
    close_failure: str,
) -> None:
    """Reconnect without replaying the failed call or letting an abandoned OAuth owner escape retirement."""
    cancelled, release = stuck_mcp_close
    if close_failure == "error":
        release.set()
    paths = _runtime_paths(tmp_path)
    oauth = close_failure == "oauth-timeout"
    worker = _worker_target("@alice:example.test") if oauth else None
    if worker is not None:
        _save_mcp_oauth_credentials(paths, worker, ACCESS_0)
    server = (
        _oauth_mcp_config() if oauth else MCPServerConfig(transport="streamable-http", url="https://mcp.example.test")
    )
    server = server.model_copy(update={"close_timeout_seconds": 0.05})
    logger = _CapturingLogger()
    monkeypatch.setattr(mcp_manager_module, "logger", logger)
    _FakeClientSession.tool_list = [_tool("echo")]
    _FakeClientSession.planned_tool_results = [
        BrokenPipeError("transport closed"),
        CallToolResult(content=[mcp_types.TextContent(type="text", text="pong")]),
    ]
    manager = MCPServerManager(paths)
    await manager.sync_servers(_ConfigStub({"demo": server}))
    await manager.get_request_catalog("demo", credentials_manager=None, worker_target=worker)
    state = next(iter(manager._scoped_states.values())) if oauth else manager._states["demo"]
    owner = state.session_owner_task
    assert owner is not None
    try:
        with pytest.raises(MCPConnectionError, match="outcome is unknown; retry manually"):
            await manager.call_tool("demo", "echo", {}, worker_target=worker)
        assert state.last_error is None
        assert state.connected
        assert state.session is _FakeClientSession.sessions[1]
        assert (
            "MCP reconnect teardown failed; opening a new session",
            {
                "server_id": "demo",
                "transport": "streamable-http",
                "error_type": "RuntimeError" if close_failure == "error" else "MCPTimeoutError",
            },
        ) in logger.warning_calls
        assert _FakeClientSession.call_tool_invocation_count == 1
        assert (await manager.call_tool("demo", "echo", {}, worker_target=worker)).content == "pong"
        assert len(_FakeClientSession.sessions) == 2
        if oauth:
            assert cancelled.is_set()
            assert not owner.done()
            context = manager._oauth_credential_context(manager._states["demo"], worker_target=worker)
            with pytest.raises(MCPTimeoutError, match="still has a session owner"):
                async with manager.retire_oauth_scope_session(credential_context=context):
                    pytest.fail("retired OAuth credentials while the old owner was alive")
    finally:
        release.set()
        await asyncio.wait_for(asyncio.gather(owner, return_exceptions=True), timeout=0.5)
        await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("during_call", [False, True], ids=["before-call", "mid-call"])
async def test_mcp_call_recovers_when_session_owner_exits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    during_call: bool,
) -> None:
    """Detect a dead owner before dispatch or interrupt a blocked call without replaying it."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    pong = CallToolResult(content=[mcp_types.TextContent(type="text", text="pong")])
    manager = MCPServerManager(_runtime_paths(tmp_path))
    server = MCPServerConfig(transport="streamable-http", url="https://mcp.example.test", call_timeout_seconds=30)
    await manager.sync_servers(_ConfigStub({"demo": server}))
    state = manager._states["demo"]
    owner, close_request = state.session_owner_task, state.session_close_request
    assert owner is not None
    assert close_request is not None
    started = asyncio.Event()
    remote_task: asyncio.Task[CallToolResult] | None = None

    async def call_tool(session: _FakeClientSession, *_args: object, **_kwargs: object) -> CallToolResult:
        nonlocal remote_task
        if session is _FakeClientSession.sessions[0]:
            assert during_call, "dispatched to a dead session"
            remote_task = asyncio.current_task()
            started.set()
            await asyncio.Future()
        return pong

    monkeypatch.setattr(_FakeClientSession, "call_tool", call_tool)
    pending = None
    try:
        async with asyncio.timeout(0.5):
            if during_call:
                pending = asyncio.create_task(manager.call_tool("demo", "echo", {}))
                await started.wait()
            _FakeClientSession.close_exception = BrokenPipeError("transport closed")
            close_request.set_result(asyncio.get_running_loop().time() + 0.5)
            with pytest.raises(BrokenPipeError, match="transport closed"):
                await asyncio.shield(owner)
            _FakeClientSession.close_exception = None
            if pending is None:
                assert (await manager.call_tool("demo", "echo", {})).content == "pong"
            else:
                with pytest.raises(MCPConnectionError, match="outcome is unknown; retry manually"):
                    await pending
                assert remote_task is not None
                assert remote_task.cancelled()
        assert state.connected
        assert state.last_error is None
        assert state.session is _FakeClientSession.sessions[1]
        assert (await manager.call_tool("demo", "echo", {})).content == "pong"
    finally:
        _FakeClientSession.close_exception = None
        if pending is not None:
            pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)
        await manager.shutdown()


@pytest.mark.asyncio
async def test_mcp_oauth_detects_401_when_session_owner_exits_during_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 401 from the owner task alone must trigger OAuth reconnect without replaying the call."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    started = asyncio.Event()
    _FakeClientSession.call_started_event = started
    _FakeClientSession.call_continue_event = asyncio.Event()
    paths = _runtime_paths(tmp_path)
    worker = _worker_target("@alice:example.test")
    _save_mcp_oauth_credentials(paths, worker, ACCESS_0)
    manager = MCPServerManager(paths)
    await manager.sync_servers(_ConfigStub({"demo": _oauth_mcp_config()}))
    await manager.get_request_catalog("demo", credentials_manager=None, worker_target=worker)
    state = next(iter(manager._scoped_states.values()))
    close_request = state.session_close_request
    assert close_request is not None
    request = httpx2.Request("GET", "https://mcp.example.test/mcp")
    detail = "HTTP 401 from MCP transport"
    unauthorized = httpx2.HTTPStatusError(detail, request=request, response=httpx2.Response(401, request=request))
    owner_error = ExceptionGroup("MCP transport failed", [unauthorized])
    pending = asyncio.create_task(manager.call_tool("demo", "echo", {}, worker_target=worker))
    try:
        async with asyncio.timeout(2):
            await started.wait()
            close_request.set_exception(owner_error)
            with pytest.raises(OAuthConnectionRequired) as exc_info:
                await pending
        assert exc_info.value.reason == "access_rejected"
        dispatch_error = exc_info.value.__cause__
        assert isinstance(dispatch_error, MCPConnectionError)
        assert detail in str(dispatch_error)
        assert dispatch_error.__cause__ is owner_error
        assert _FakeClientSession.call_tool_invocation_count == 1
        assert len(_FakeClientSession.sessions) == 1
        assert manager._scoped_states == {}
    finally:
        pending.cancel()
        await asyncio.gather(pending, return_exceptions=True)
        await manager.shutdown()


@pytest.mark.asyncio
async def test_mcp_concurrent_calls_share_recovered_session(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A second caller waiting for recovery can dispatch without draining the first call."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    _FakeClientSession.parallel_call_gate = asyncio.Event()
    _FakeClientSession.parallel_call_target_count = 2
    pong = CallToolResult(content=[mcp_types.TextContent(type="text", text="pong")])
    _FakeClientSession.planned_tool_results = [pong, pong]
    manager = MCPServerManager(_runtime_paths(tmp_path))
    server = MCPServerConfig(transport="streamable-http", url="https://mcp.example.test", max_concurrent_calls=2)

    try:
        await manager.sync_servers(_ConfigStub({"demo": server}))
        owner = manager._states["demo"].session_owner_task
        assert owner is not None
        owner.cancel()
        with pytest.raises(asyncio.CancelledError):
            await owner

        # The fake holds the first dispatch open until the second one starts.
        async with asyncio.timeout(1):
            results = await asyncio.gather(
                manager.call_tool("demo", "echo", {}),
                manager.call_tool("demo", "echo", {}),
            )
        assert [result.content for result in results] == ["pong", "pong"]
        assert len(_FakeClientSession.sessions) == 2
        assert not _FakeClientSession.sessions[1].closed
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("entrypoint", ["tool", "catalog"])
@pytest.mark.parametrize("auto_reconnect", [False, True], ids=["disabled", "enabled"])
async def test_mcp_request_after_owner_exit(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    entrypoint: str,
    *,
    auto_reconnect: bool,
) -> None:
    """Both request paths honor the reconnect opt-out and notify dependents of recovered catalog changes."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    pong = CallToolResult(content=[mcp_types.TextContent(type="text", text="pong")])
    _FakeClientSession.planned_tool_results = [pong, pong]
    catalog_changes: list[str] = []

    async def on_catalog_change(server_id: str) -> None:
        catalog_changes.append(server_id)

    manager = MCPServerManager(_runtime_paths(tmp_path), on_catalog_change=on_catalog_change)
    server = MCPServerConfig(transport="streamable-http", url="https://mcp.example.test", auto_reconnect=auto_reconnect)
    config = _ConfigStub({"demo": server})

    async def request() -> None:
        if entrypoint == "catalog":
            await manager.get_request_catalog("demo", credentials_manager=None, worker_target=None)
        else:
            assert (await manager.call_tool("demo", "echo", {})).content == "pong"

    try:
        await manager.sync_servers(config, discover=False)
        await request()
        assert len(_FakeClientSession.sessions) == 1
        assert catalog_changes == []

        state = manager._states["demo"]
        owner, close_request = state.session_owner_task, state.session_close_request
        assert owner is not None
        assert close_request is not None
        _FakeClientSession.close_exception = BrokenPipeError("transport closed")
        close_request.set_result(asyncio.get_running_loop().time() + server.close_timeout_seconds)
        with pytest.raises(BrokenPipeError, match="transport closed"):
            await owner
        _FakeClientSession.close_exception = None
        _FakeClientSession.tool_list = [_tool("echo"), _tool("ping")]

        if auto_reconnect:
            await request()
            assert catalog_changes == ["demo"]
        else:
            with pytest.raises(MCPConnectionError, match="not connected"):
                await request()
            assert len(_FakeClientSession.sessions) == 1
            assert _FakeClientSession.call_tool_invocation_count == int(entrypoint == "tool")
            assert await manager.sync_servers(config) == {"demo"}
            assert catalog_changes == []
        assert len(_FakeClientSession.sessions) == 2
        assert [tool.remote_name for tool in manager.get_catalog("demo").tools] == ["echo", "ping"]
    finally:
        _FakeClientSession.close_exception = None
        await manager.shutdown()


@pytest.mark.asyncio
async def test_mcp_disconnect_bounds_stuck_close_and_fences_old_notifications(
    tmp_path: Path,
    stuck_mcp_close: tuple[asyncio.Event, asyncio.Event],
) -> None:
    """Disconnect detaches a stuck owner, and its handler cannot invalidate the replacement session."""
    cancelled, release = stuck_mcp_close
    manager = MCPServerManager(_runtime_paths(tmp_path))
    config = _ConfigStub({"demo": MCPServerConfig(transport="stdio", command="npx", close_timeout_seconds=0.05)})
    await manager.sync_servers(config)
    state = manager._states["demo"]
    session = _FakeClientSession.sessions[0]
    owner = session.entered_task
    assert owner is not None
    assert session.message_handler is not None
    loop = asyncio.get_running_loop()
    unhandled: list[dict[str, object]] = []
    original_handler = loop.get_exception_handler()
    loop.set_exception_handler(lambda _, context: unhandled.append(context))
    disconnect = asyncio.create_task(manager._disconnect_state_when_idle(state))
    try:
        assert (await asyncio.wait((disconnect,), timeout=0.5))[0] == {disconnect}
        with pytest.raises(MCPTimeoutError, match="close timed out"):
            disconnect.result()
        assert cancelled.is_set()
        assert not owner.done()
        assert state.session is None
        assert not state.connected
        await manager.sync_servers(config)
        assert state.session is _FakeClientSession.sessions[1]
        await session.message_handler(ToolListChangedNotification(method="notifications/tools/list_changed"))
        assert not state.stale
        assert state.refresh_task is None
    finally:
        try:
            release.set()
            await asyncio.gather(disconnect, return_exceptions=True)
            assert (await asyncio.wait((owner,), timeout=0.5))[0] == {owner}
            assert not manager._abandoned_session_owners
            session.entered_task = None
            owner_ref = weakref.ref(owner)
            del disconnect, owner
            gc.collect()
            assert owner_ref() is None
            assert not unhandled
        finally:
            loop.set_exception_handler(original_handler)
            await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_startup", [False, True], ids=["failed", "cancelled"])
async def test_mcp_startup_preserves_original_failure_despite_stuck_teardown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stuck_mcp_close: tuple[asyncio.Event, asyncio.Event],
    *,
    cancel_startup: bool,
) -> None:
    """A stuck exit must not hide the startup error or delay cancellation without bound."""
    _, release = stuck_mcp_close
    started = asyncio.Event()

    async def initialize(_session: _FakeClientSession) -> mcp_types.InitializeResult:
        started.set()
        if cancel_startup:
            await asyncio.Future()
        msg = "original startup failure"
        raise BrokenPipeError(msg)

    monkeypatch.setattr(_FakeClientSession, "initialize", initialize)
    manager = MCPServerManager(_runtime_paths(tmp_path))
    state = MCPServerState("demo", MCPServerConfig(transport="stdio", command="npx", close_timeout_seconds=0.05))
    startup = asyncio.create_task(manager._connect_and_discover(state))
    try:
        async with asyncio.timeout(1):
            await started.wait()
        if cancel_startup:
            startup.cancel("caller cancelled MCP startup")
        assert (await asyncio.wait((startup,), timeout=0.5))[0] == {startup}
        error, message = (
            (asyncio.CancelledError, "caller cancelled MCP startup")
            if cancel_startup
            else (MCPConnectionError, "original startup failure")
        )
        with pytest.raises(error, match=message):
            startup.result()
        assert state.session is None
        assert state.session_owner_task is None
        assert manager._abandoned_session_owners
        session = _FakeClientSession.sessions[0]
        assert session.entered_task is not None
        assert not session.entered_task.done()
    finally:
        release.set()
        await asyncio.gather(startup, return_exceptions=True)
        owner = _FakeClientSession.sessions[0].entered_task
        assert owner is not None
        assert (await asyncio.wait((owner,), timeout=0.5))[0] == {owner}
    assert not manager._abandoned_session_owners


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["rotate", "reset"])
async def test_mcp_oauth_cleans_up_already_failed_session_owner(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
) -> None:
    """Rotation and retirement must not fail on an old exception after the owner has finished."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    paths = _runtime_paths(tmp_path)
    worker = _worker_target("@alice:example.test")
    _save_mcp_oauth_credentials(paths, worker, ACCESS_0)
    manager = MCPServerManager(paths)
    await manager.sync_servers(_ConfigStub({"demo": _oauth_mcp_config()}))
    try:
        await manager.get_request_catalog("demo", credentials_manager=None, worker_target=worker)
        state, previous_lease = await manager._request_state_and_headers(
            "demo",
            credentials_manager=None,
            worker_target=worker,
        )
        owner, close_request = state.session_owner_task, state.session_close_request
        assert owner is not None
        assert close_request is not None
        close_request.set_exception(BrokenPipeError("transport closed"))
        # Establish that the owner is already done without consuming its exception.
        assert (await asyncio.wait((owner,), timeout=2))[0] == {owner}
        assert not owner.cancelled()
        assert _FakeClientSession.sessions[0].closed

        if operation == "rotate":
            _save_mcp_oauth_credentials(paths, worker, ACCESS_1)
            rotated_state, rotated_lease = await manager._request_state_and_headers(
                "demo",
                credentials_manager=None,
                worker_target=worker,
            )
            assert rotated_state is state
            assert state.catalog is None
            assert state.oauth_lease_version == rotated_lease.version != previous_lease.version
            assert rotated_lease.headers == {"Authorization": f"Bearer {ACCESS_1}"}
        else:
            async with manager.retire_oauth_scope_session(credential_context=previous_lease.credential_context):
                assert state.retired
                assert manager._scoped_states == {}
                assert manager._retiring_states == {}
            assert not manager._retired_scope_keys

        assert state.session_owner_task is None
        assert state.session is None
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_mcp_oauth_retirement_stays_closed_until_a_stuck_owner_exits(
    tmp_path: Path,
    stuck_mcp_close: tuple[asyncio.Event, asyncio.Event],
) -> None:
    """A second credential reset must not proceed while a timed-out session still owns the old transport."""
    _, release = stuck_mcp_close
    paths = _runtime_paths(tmp_path)
    worker = _worker_target("@alice:example.test")
    _save_mcp_oauth_credentials(paths, worker, "alice-token")
    credentials = get_runtime_credentials_manager(paths)
    manager = MCPServerManager(paths)
    server = _oauth_mcp_config().model_copy(update={"close_timeout_seconds": 0.05})
    await manager.sync_servers(_ConfigStub({"demo": server}))
    await manager.get_request_catalog("demo", credentials_manager=credentials, worker_target=worker)
    context = manager._oauth_credential_context(
        manager._states["demo"],
        worker_target=worker,
        credentials_manager=credentials,
    )
    owner = _FakeClientSession.sessions[0].entered_task
    assert owner is not None
    try:
        for _attempt in range(2):
            with pytest.raises(MCPTimeoutError):
                async with manager.retire_oauth_scope_session(credential_context=context):
                    pytest.fail("credential reset proceeded before the MCP owner exited")
        release.set()
        assert (await asyncio.wait((owner,), timeout=0.5))[0] == {owner}
        async with manager.retire_oauth_scope_session(credential_context=context):
            assert owner.done()
    finally:
        release.set()
        assert (await asyncio.wait((owner,), timeout=0.5))[0] == {owner}
        await manager.shutdown()


@pytest.mark.asyncio
async def test_mcp_manager_disconnect_clears_state_even_when_close_fails(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A close failure should not leave the state holding a poisoned session owner."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    manager = MCPServerManager(_runtime_paths(tmp_path))
    config = _ConfigStub({"demo": MCPServerConfig(transport="stdio", command="npx")})
    await manager.sync_servers(config)
    state = manager._states["demo"]
    close_failed_message = "close failed"
    _FakeClientSession.close_exception = RuntimeError(close_failed_message)

    with pytest.raises(RuntimeError, match=close_failed_message):
        await manager._disconnect_state(state)

    assert state.session_owner_task is None
    assert state.session_close_request is None
    assert state.session is None
    assert state.connected is False


@pytest.mark.asyncio
async def test_mcp_manager_disconnect_clears_a_state_whose_owner_task_was_cancelled(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """An owner task cancelled before disconnect has nothing left to close, so disconnect raises nothing."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    manager = MCPServerManager(_runtime_paths(tmp_path))
    config = _ConfigStub({"demo": MCPServerConfig(transport="stdio", command="npx")})
    await manager.sync_servers(config)
    state = manager._states["demo"]
    owner_task = state.session_owner_task
    assert owner_task is not None
    owner_task.cancel()
    await asyncio.gather(owner_task, return_exceptions=True)

    await manager._disconnect_state(state)

    assert state.session_owner_task is None
    assert state.session_close_request is None
    assert state.session is None
    assert state.connected is False


@pytest.mark.asyncio
async def test_mcp_manager_disconnect_cancels_owner_task_when_close_request_missing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A corrupted owner handle should fail closed instead of hanging disconnect."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    manager = MCPServerManager(_runtime_paths(tmp_path))
    config = _ConfigStub({"demo": MCPServerConfig(transport="stdio", command="npx")})
    await manager.sync_servers(config)
    state = manager._states["demo"]
    owner_task = state.session_owner_task
    assert owner_task is not None
    state.session_close_request = None

    with pytest.raises(RuntimeError, match="missing close request"):
        await asyncio.wait_for(manager._disconnect_state(state), timeout=1)

    assert owner_task.cancelled()
    assert state.session_owner_task is None
    assert state.session_close_request is None
    assert state.session is None
    assert state.connected is False


@pytest.mark.asyncio
async def test_mcp_manager_sync_servers_connects_servers_concurrently(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """sync_servers connects independent enabled servers concurrently instead of sequentially."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    entered: list[str] = []
    both_entered = asyncio.Event()
    release = asyncio.Event()
    original_connect = MCPServerManager._connect_and_discover

    async def barrier_connect(
        self: MCPServerManager,
        state: MCPServerState,
        *,
        auth_headers: Mapping[str, str] | None = None,
    ) -> MCPServerCatalog:
        entered.append(state.server_id)
        if len(entered) == 2:
            both_entered.set()
        await release.wait()
        return await original_connect(self, state, auth_headers=auth_headers)

    monkeypatch.setattr(MCPServerManager, "_connect_and_discover", barrier_connect)
    manager = MCPServerManager(_runtime_paths(tmp_path))
    config = _ConfigStub(
        {
            "alpha": MCPServerConfig(transport="stdio", command="npx"),
            "beta": MCPServerConfig(transport="stdio", command="npx"),
        },
    )
    sync_task = asyncio.create_task(manager.sync_servers(config))
    try:
        async with asyncio.timeout(2):
            await both_entered.wait()
        assert set(entered) == {"alpha", "beta"}
    finally:
        release.set()
        changed = await sync_task

    assert changed == {"alpha", "beta"}
    await manager.shutdown()


@pytest.mark.asyncio
async def test_mcp_manager_shutdown_disconnects_servers_concurrently(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Shutdown disconnects live server sessions concurrently while closing each in its own owner task."""
    _patch_manager(monkeypatch)
    _FakeClientSession.tool_list = [_tool("echo")]
    _FakeClientSession.enforce_same_task_exit = True
    manager = MCPServerManager(_runtime_paths(tmp_path))
    config = _ConfigStub(
        {
            "alpha": MCPServerConfig(transport="stdio", command="npx"),
            "beta": MCPServerConfig(transport="stdio", command="npx"),
        },
    )
    await manager.sync_servers(config)
    assert len(_FakeClientSession.sessions) == 2

    disconnecting: list[str] = []
    both_disconnecting = asyncio.Event()
    release = asyncio.Event()
    original_disconnect = manager._disconnect_state_when_idle

    async def barrier_disconnect(state: MCPServerState) -> None:
        disconnecting.append(state.server_id)
        if len(disconnecting) == 2:
            both_disconnecting.set()
        await release.wait()
        await original_disconnect(state)

    monkeypatch.setattr(manager, "_disconnect_state_when_idle", barrier_disconnect)
    shutdown_task = asyncio.create_task(manager.shutdown())
    try:
        async with asyncio.timeout(2):
            await both_disconnecting.wait()
        assert set(disconnecting) == {"alpha", "beta"}
    finally:
        release.set()
        await shutdown_task

    assert all(session.closed for session in _FakeClientSession.sessions)
