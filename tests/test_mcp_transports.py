"""Tests for MCP transport helpers."""

from __future__ import annotations

import asyncio
import ipaddress
import socket
import threading
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, cast

import httpcore2
import httpx2
import mcp.client.sse as mcp_sse_client
import pytest
from httpcore2._backends.anyio import AnyIOBackend
from mcp import ClientSession, MCPError
from mcp.server.mcpserver import MCPServer
from mcp.types import CONNECTION_CLOSED, INTERNAL_ERROR, REQUEST_TIMEOUT
from starlette.requests import Request
from starlette.responses import Response

import mindroom.mcp.transports as transport_module
from mindroom.config.runtime import validate_config_with_runtime
from mindroom.constants import resolve_runtime_paths
from mindroom.credentials.manager import get_runtime_credentials_manager
from mindroom.mcp.config import MCPServerConfig
from mindroom.mcp.errors import MCPConnectionError, MCPTimeoutError
from mindroom.mcp.manager import MCPServerManager, _session_is_alive
from mindroom.mcp.oauth import mcp_oauth_provider
from mindroom.mcp.toolkit import MindRoomMCPToolkit
from mindroom.mcp.transports import (
    _build_stdio_server_parameters,
    _interpolate_mcp_env,
    _interpolate_mcp_headers,
    _MCPTransportHandle,
    _server_fetch_mcp_http_client,
    build_transport_handle,
)
from mindroom.oauth.providers import OAuthConnectionRequired
from mindroom.outbound_http.httpx2_transport import ServerFetchAsyncHTTPX2Transport
from mindroom.outbound_http.server_fetch import ServerFetchUrlError
from tests.oauth_test_utils import publish_oauth_credentials
from tests.support.common import SETTLE_TIMEOUT_SECONDS

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable
    from pathlib import Path

    from mcp.client._transport import TransportStreams as _TransportStreams
    from starlette.types import ASGIApp, Message, Receive, Scope, Send

    from mindroom.constants import RuntimePaths
    from mindroom.mcp.config import MCPTransport

_REMOTE_TRANSPORT_URLS: dict[MCPTransport, str] = {
    "sse": "https://mcp.example/sse",
    "streamable-http": "https://mcp.example/mcp",
}


def _runtime_paths(tmp_path: Path) -> RuntimePaths:
    return resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path,
        process_env={"API_TOKEN": "secret-token", "EXTRA_ARG": "value"},
    )


@pytest.fixture(autouse=True)
def _public_dns_for_mcp_transport_tests(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep remote transport tests focused on URL policy instead of live DNS."""
    monkeypatch.setattr(
        "mindroom.outbound_http.server_fetch.socket.getaddrinfo",
        lambda *_args, **_kwargs: [(0, 0, 0, "", ("93.184.216.34", 443))],
    )


def _addrinfo(ip_address: str) -> list[tuple[int, int, int, str, tuple[str, int]]]:
    return [(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", (ip_address, 443))]


def _nested_exceptions(exc: BaseException) -> list[BaseException]:
    """Flatten task-group and cause chains the SDK transports raise through."""
    found = [exc]
    if isinstance(exc, BaseExceptionGroup):
        for nested in exc.exceptions:
            found.extend(_nested_exceptions(nested))
    if exc.__cause__ is not None:
        found.extend(_nested_exceptions(exc.__cause__))
    return found


async def _initialize_over(handle: _MCPTransportHandle) -> None:
    """Drive the SDK's own client stack over one MindRoom transport handle."""
    async with (
        asyncio.timeout(SETTLE_TIMEOUT_SECONDS),
        handle.opener() as (read_stream, write_stream),
        ClientSession(read_stream, write_stream) as session,
    ):
        await session.initialize()


def test_interpolate_mcp_env_and_headers(tmp_path: Path) -> None:
    """Resolve environment placeholders in env vars and HTTP headers."""
    runtime_paths = _runtime_paths(tmp_path)
    assert _interpolate_mcp_env({"TOKEN": "${API_TOKEN}"}, runtime_paths) == {"TOKEN": "secret-token"}
    assert _interpolate_mcp_headers({"Authorization": "Bearer ${API_TOKEN}"}, runtime_paths) == {
        "Authorization": "Bearer secret-token",
    }


def test_build_stdio_server_parameters_interpolates_env(tmp_path: Path) -> None:
    """Interpolate stdio env vars while leaving argv entries unchanged."""
    runtime_paths = _runtime_paths(tmp_path)
    params = _build_stdio_server_parameters(
        MCPServerConfig(
            transport="stdio",
            command="npx",
            args=["-y", "${EXTRA_ARG}"],
            env={"TOKEN": "${API_TOKEN}"},
        ),
        runtime_paths,
    )
    assert params.command == "npx"
    assert params.args == ["-y", "${EXTRA_ARG}"]
    assert params.env is not None
    assert params.env["TOKEN"] == runtime_paths.env_value("API_TOKEN")


def test_build_transport_handle_returns_expected_transport(tmp_path: Path) -> None:
    """Return the deferred opener matching the configured transport."""
    runtime_paths = _runtime_paths(tmp_path)
    assert (
        build_transport_handle(
            "demo",
            MCPServerConfig(transport="stdio", command="npx"),
            runtime_paths,
        ).transport
        == "stdio"
    )
    assert (
        build_transport_handle(
            "demo",
            MCPServerConfig(transport="sse", url="http://localhost:8000/sse"),
            runtime_paths,
        ).transport
        == "sse"
    )


@pytest.mark.asyncio
async def test_open_sse_interpolates_headers_and_passes_timeouts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Open SSE transports with interpolated headers and configured timeouts."""
    runtime_paths = _runtime_paths(tmp_path)
    streams = cast("_TransportStreams", (object(), object()))
    captured: dict[str, object] = {}

    @asynccontextmanager
    async def fake_sse_client(
        url: str,
        **kwargs: object,
    ) -> AsyncIterator[_TransportStreams]:
        captured.update(url=url, **kwargs)
        yield streams

    monkeypatch.setattr(transport_module, "sse_client", fake_sse_client)
    server_config = MCPServerConfig(
        transport="sse",
        url="https://mcp.example/sse",
        headers={"Authorization": "Bearer ${API_TOKEN}"},
        startup_timeout_seconds=1.5,
        call_timeout_seconds=2.5,
    )

    handle = build_transport_handle("demo", server_config, runtime_paths)

    async with handle.opener() as opened_streams:
        assert opened_streams == streams

    httpx_client_factory = cast("Callable[..., httpx2.AsyncClient]", captured.pop("httpx_client_factory"))
    async with httpx_client_factory() as client:
        assert isinstance(client._transport, ServerFetchAsyncHTTPX2Transport)
        assert client.timeout == httpx2.Timeout(1.5, read=None)
    sdk_timeout = httpx2.Timeout(connect=1.0, write=2.0, pool=3.0, read=4.0)
    async with httpx_client_factory(timeout=sdk_timeout, headers=captured["headers"]) as client:
        assert client.timeout == httpx2.Timeout(connect=1.0, write=2.0, pool=3.0, read=None)
        assert client.headers["Authorization"] == "Bearer secret-token"
    assert captured == {
        "url": "https://mcp.example/sse",
        "headers": {"Authorization": "Bearer secret-token"},
        "timeout": 1.5,
        "max_sse_event_size": None,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("close_after", "close_timeout_seconds"),
    [(None, 0.25), (0.1, 0.25), (-1.0, 0.25), (None, 5.0)],
    ids=["fallback", "deadline", "expired", "startup-shorter-than-close"],
)
async def test_open_streamable_http_interpolates_headers_and_passes_timeouts_on_http_client(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    close_after: float | None,
    close_timeout_seconds: float,
) -> None:
    """An unbounded read acquires a finite close budget before the SDK sends its teardown DELETE."""
    runtime_paths = _runtime_paths(tmp_path)
    read_stream = object()
    write_stream = object()
    captured: dict[str, object] = {}

    @asynccontextmanager
    async def fake_streamable_http_client(
        url: str,
        *,
        http_client: httpx2.AsyncClient,
        max_sse_event_size: int | None,
    ) -> AsyncIterator[tuple[object, object]]:
        captured.update(url=url, http_client_closed=http_client.is_closed, max_sse_event_size=max_sse_event_size)
        assert isinstance(http_client._transport, ServerFetchAsyncHTTPX2Transport)
        assert http_client.headers["X-Token"] == "secret-token"
        assert http_client.timeout == httpx2.Timeout(3.5, read=None)
        yield read_stream, write_stream
        # The SDK sends its session-termination DELETE at this point, with the client still open.
        assert not http_client.is_closed
        if close_after is None:
            assert http_client.timeout == httpx2.Timeout(
                min(3.5, close_timeout_seconds),
                read=close_timeout_seconds,
            )
        else:
            budget = max(0.01, close_after)
            assert all(value is not None and 0 < value <= budget for value in http_client.timeout.as_dict().values())

    monkeypatch.setattr(transport_module, "streamable_http_client", fake_streamable_http_client)
    server_config = MCPServerConfig(
        transport="streamable-http",
        url="https://mcp.example/mcp",
        headers={"X-Token": "${API_TOKEN}"},
        startup_timeout_seconds=3.5,
        call_timeout_seconds=4.5,
        close_timeout_seconds=close_timeout_seconds,
    )

    loop = asyncio.get_running_loop()
    close_request = loop.create_future()
    handle = build_transport_handle("demo", server_config, runtime_paths, close_request=close_request)

    async with handle.opener() as streams:
        assert streams == (read_stream, write_stream)
        if close_after is not None:
            close_request.set_result(loop.time() + close_after)

    assert captured == {"url": "https://mcp.example/mcp", "http_client_closed": False, "max_sse_event_size": None}


@pytest.mark.asyncio
async def test_remote_transport_latches_http_401_without_response_content(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The handle retains structured bearer rejection after the MCP SDK closes its streams."""
    runtime_paths = _runtime_paths(tmp_path)
    captured: dict[str, object] = {}

    @asynccontextmanager
    async def fake_streamable_http_client(
        _url: str,
        *,
        http_client: httpx2.AsyncClient,
        max_sse_event_size: int | None,  # noqa: ARG001
    ) -> AsyncIterator[tuple[object, object]]:
        captured.update(http_client=http_client)
        yield object(), object()

    monkeypatch.setattr(transport_module, "streamable_http_client", fake_streamable_http_client)
    handle = build_transport_handle(
        "demo",
        MCPServerConfig(transport="streamable-http", url="https://mcp.example/mcp"),
        runtime_paths,
    )

    async with handle.opener():
        client = cast("httpx2.AsyncClient", captured["http_client"])
        request = httpx2.Request("POST", "https://mcp.example/mcp")
        for hook in client.event_hooks["response"]:
            await hook(httpx2.Response(401, request=request, content=b"secret provider response"))

    assert handle.authorization_rejected()


@pytest.mark.asyncio
async def test_open_sse_requires_runtime_url(tmp_path: Path) -> None:
    """Keep the SSE runtime guard for configs that bypass model validation."""
    runtime_paths = _runtime_paths(tmp_path)
    server_config = MCPServerConfig.model_construct(transport="sse", url=None)
    handle = build_transport_handle("demo", server_config, runtime_paths)

    with pytest.raises(ValueError, match="sse MCP servers require url"):
        async with handle.opener():
            pass


@pytest.mark.asyncio
async def test_open_streamable_http_requires_runtime_url(tmp_path: Path) -> None:
    """Keep the streamable HTTP runtime guard for configs that bypass model validation."""
    runtime_paths = _runtime_paths(tmp_path)
    server_config = MCPServerConfig.model_construct(transport="streamable-http", url=None)
    handle = build_transport_handle("demo", server_config, runtime_paths)

    with pytest.raises(ValueError, match="streamable-http MCP servers require url"):
        async with handle.opener():
            pass


@pytest.mark.asyncio
async def test_open_sse_validates_transport_url_off_event_loop(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Offload URL validation because DNS resolution can block."""
    runtime_paths = _runtime_paths(tmp_path)
    loop_thread_id = threading.get_ident()
    validator_thread_ids: list[int] = []
    streams = cast("_TransportStreams", (object(), object()))

    def fake_validate_server_fetch_url(url: str, **_kwargs: object) -> str:
        validator_thread_ids.append(threading.get_ident())
        if threading.get_ident() == loop_thread_id:
            msg = "URL validation should not run on the event-loop thread"
            raise AssertionError(msg)
        return url

    @asynccontextmanager
    async def fake_sse_client(
        url: str,
        **kwargs: object,
    ) -> AsyncIterator[_TransportStreams]:
        del url, kwargs
        yield streams

    monkeypatch.setattr(transport_module, "validate_server_fetch_url", fake_validate_server_fetch_url)
    monkeypatch.setattr(transport_module, "sse_client", fake_sse_client)
    server_config = MCPServerConfig(transport="sse", url="https://mcp.example/sse")
    handle = build_transport_handle("demo", server_config, runtime_paths)

    async with handle.opener() as opened_streams:
        assert opened_streams == streams

    assert validator_thread_ids
    assert loop_thread_id not in validator_thread_ids


@pytest.mark.asyncio
async def test_open_sse_rejects_private_transport_url(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Remote MCP transports should reject private-network URLs before opening clients."""
    runtime_paths = _runtime_paths(tmp_path)

    @asynccontextmanager
    async def fake_sse_client(
        url: str,
        **kwargs: object,
    ) -> AsyncIterator[_TransportStreams]:
        del url, kwargs
        msg = "unsafe MCP URL should be rejected before the SSE client opens"
        raise AssertionError(msg)
        yield cast("_TransportStreams", (object(), object()))

    monkeypatch.setattr(transport_module, "sse_client", fake_sse_client)
    server_config = MCPServerConfig(transport="sse", url="http://127.0.0.1:8000/sse")
    handle = build_transport_handle("demo", server_config, runtime_paths)

    with pytest.raises(ServerFetchUrlError) as exc_info:
        async with handle.opener():
            pass

    assert exc_info.value.reason == "private_address"


@pytest.mark.asyncio
async def test_open_streamable_http_rejects_metadata_transport_url(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Remote MCP transports should reject cloud metadata URLs before opening clients."""
    runtime_paths = _runtime_paths(tmp_path)

    @asynccontextmanager
    async def fake_streamable_http_client(
        url: str,
        **kwargs: object,
    ) -> AsyncIterator[tuple[object, object]]:
        del url, kwargs
        msg = "unsafe MCP URL should be rejected before the streamable HTTP client opens"
        raise AssertionError(msg)
        yield object(), object()

    monkeypatch.setattr(transport_module, "streamable_http_client", fake_streamable_http_client)
    server_config = MCPServerConfig(
        transport="streamable-http",
        url="http://169.254.169.254/latest/meta-data/",
    )
    handle = build_transport_handle("demo", server_config, runtime_paths)

    with pytest.raises(ServerFetchUrlError) as exc_info:
        async with handle.opener():
            pass

    assert exc_info.value.reason == "metadata_address"


@pytest.mark.asyncio
@pytest.mark.parametrize("private_networks", [(), transport_module._PRIVATE_NETWORKS])
@pytest.mark.parametrize(
    ("request_url", "reason"),
    [
        ("http://127.0.0.1:8000/mcp", "private_address"),
        ("http://[::1]:8000/mcp", "blocked_address"),
        ("http://localhost:8000/mcp", "private_hostname"),
        ("http://mcp.localhost:8000/mcp", "private_hostname"),
        ("http://mcp.tools.svc.cluster.local:8000/mcp", "private_hostname"),
        ("http://169.254.1.1/mcp", "blocked_address"),
        ("http://169.254.169.254/latest/meta-data/", "metadata_address"),
    ],
)
async def test_mcp_http_client_factory_rejects_unsafe_request_url(
    private_networks: tuple[object, ...],
    request_url: str,
    reason: str,
) -> None:
    """The MCP HTTP client refuses unsafe request URLs, with or without private networks allowed."""
    async with _server_fetch_mcp_http_client(
        follow_redirects=False,
        verify=False,
        future_sdk_option=True,
        private_networks=private_networks,
    ) as client:
        with pytest.raises(ServerFetchUrlError) as exc_info:
            await client.get(request_url)

    assert exc_info.value.reason == reason


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", ["sse", "streamable-http"])
@pytest.mark.parametrize(
    ("dialed_address", "reason"),
    [
        ("10.0.0.5", "private_address"),
        ("169.254.1.1", "blocked_address"),
        ("169.254.169.254", "metadata_address"),
    ],
)
async def test_sdk_http_client_refuses_rebound_dial_address(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    transport: MCPTransport,
    dialed_address: str,
    reason: str,
) -> None:
    """A hostname that passes the open-time check but resolves internally when the SDK dials is never connected."""
    lookups: list[str] = []
    dialed: list[str] = []

    def rebinding_getaddrinfo(host: str, *_args: object, **_kwargs: object) -> list[tuple[object, ...]]:
        lookups.append(host)
        return _addrinfo("93.184.216.34" if len(lookups) == 1 else dialed_address)

    async def record_connect(_backend: object, host: str, *_args: object, **_kwargs: object) -> object:
        dialed.append(host)
        msg = "connection refused"
        raise httpcore2.ConnectError(msg)

    monkeypatch.setattr("mindroom.outbound_http.server_fetch.socket.getaddrinfo", rebinding_getaddrinfo)
    monkeypatch.setattr(AnyIOBackend, "connect_tcp", record_connect)
    handle = build_transport_handle(
        "demo",
        MCPServerConfig(transport=transport, url=_REMOTE_TRANSPORT_URLS[transport]),
        _runtime_paths(tmp_path),
    )

    with pytest.raises(BaseException) as exc_info:  # noqa: PT011 - SSE raises directly, streamable HTTP in a group
        await _initialize_over(handle)

    errors = [exc for exc in _nested_exceptions(exc_info.value) if isinstance(exc, ServerFetchUrlError)]
    assert [error.reason for error in errors] == [reason]
    assert lookups == ["mcp.example", "mcp.example"]
    assert dialed == []


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", ["sse", "streamable-http"])
async def test_sdk_http_client_dials_only_the_validated_address(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    transport: MCPTransport,
) -> None:
    """The SDK's connection goes to the address validated at dial time, not to a fresh hostname lookup."""
    dialed: list[tuple[str, int]] = []

    async def record_connect(_backend: object, host: str, port: int, *_args: object, **_kwargs: object) -> object:
        dialed.append((host, port))
        msg = "connection refused"
        raise httpcore2.ConnectError(msg)

    monkeypatch.setattr(AnyIOBackend, "connect_tcp", record_connect)
    handle = build_transport_handle(
        "demo",
        MCPServerConfig(transport=transport, url=_REMOTE_TRANSPORT_URLS[transport]),
        _runtime_paths(tmp_path),
    )

    with pytest.raises(BaseException) as exc_info:  # noqa: PT011 - SSE raises directly, streamable HTTP in a group
        await _initialize_over(handle)

    assert any(isinstance(exc, httpx2.ConnectError) for exc in _nested_exceptions(exc_info.value))
    assert dialed == [("93.184.216.34", 443)]


def _internal_url(transport: MCPTransport, host: str = "internal-mcp") -> str:
    return f"http://{host}:8000/{'sse' if transport == 'sse' else 'mcp'}"


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", ["sse", "streamable-http"])
@pytest.mark.parametrize(
    ("host", "dialed_host"),
    [("internal-mcp", "10.0.0.5"), ("10.0.0.5", "10.0.0.5"), ("[fd12::5]", "fd12::5")],
)
async def test_private_network_server_is_refused_unless_it_opts_in(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    transport: MCPTransport,
    host: str,
    dialed_host: str,
) -> None:
    """A private server, by name or address literal, is refused by default and dialed after opting in.

    An address literal also passes the per-request URL check, which does not resolve names.
    """
    dialed: list[tuple[str, int]] = []

    async def record_connect(_backend: object, host: str, port: int, *_args: object, **_kwargs: object) -> object:
        dialed.append((host, port))
        msg = "connection refused"
        raise httpcore2.ConnectError(msg)

    monkeypatch.setattr(
        "mindroom.outbound_http.server_fetch.socket.getaddrinfo",
        lambda *_args, **_kwargs: _addrinfo("10.0.0.5"),
    )
    monkeypatch.setattr(AnyIOBackend, "connect_tcp", record_connect)
    default = build_transport_handle(
        "demo",
        MCPServerConfig(transport=transport, url=_internal_url(transport, host)),
        _runtime_paths(tmp_path),
    )
    with pytest.raises(ServerFetchUrlError) as exc_info:
        async with default.opener():
            pass
    assert exc_info.value.reason == "private_address"

    opted_in = build_transport_handle(
        "demo",
        MCPServerConfig(transport=transport, url=_internal_url(transport, host), allow_private_network=True),
        _runtime_paths(tmp_path),
    )
    with pytest.raises(BaseException) as exc_info:  # noqa: PT011 - SSE raises directly, streamable HTTP in a group
        await _initialize_over(opted_in)

    assert any(isinstance(exc, httpx2.ConnectError) for exc in _nested_exceptions(exc_info.value))
    assert dialed == [(dialed_host, 8000)]


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", ["sse", "streamable-http"])
@pytest.mark.parametrize(
    ("host", "dialed_host", "allow_private_network"),
    [
        ("127.0.0.1", "127.0.0.1", False),
        ("127.0.0.2", "127.0.0.2", False),
        ("[::1]", "::1", False),
        ("[::ffff:127.0.0.1]", "::ffff:127.0.0.1", False),
        ("localhost", "127.0.0.1", False),
        ("sub.localhost", "127.0.0.1", False),
        ("localhost", "127.0.0.1", True),
        ("10.0.0.5", "10.0.0.5", True),
        ("[fc00::1]", "fc00::1", True),
    ],
)
async def test_loopback_opt_in_admits_loopback_at_open_and_dial_time(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    transport: MCPTransport,
    host: str,
    dialed_host: str,
    allow_private_network: bool,
) -> None:
    """The SDK dials loopback literals and names after opt-in, independently of private networks."""
    dialed: list[tuple[str, int]] = []

    async def record_connect(_backend: object, host: str, port: int, *_args: object, **_kwargs: object) -> object:
        dialed.append((host, port))
        msg = "connection refused"
        raise httpcore2.ConnectError(msg)

    monkeypatch.setattr(
        "mindroom.outbound_http.server_fetch.socket.getaddrinfo",
        lambda *_args, **_kwargs: _addrinfo("127.0.0.1"),
    )
    monkeypatch.setattr(AnyIOBackend, "connect_tcp", record_connect)
    server_config = MCPServerConfig(
        transport=transport,
        url=_internal_url(transport, host),
        allow_loopback=True,
        allow_private_network=allow_private_network,
    )
    with pytest.raises(BaseException) as exc_info:  # noqa: PT011 - SSE raises directly, streamable HTTP in a group
        await _initialize_over(build_transport_handle("demo", server_config, _runtime_paths(tmp_path)))

    assert any(isinstance(exc, httpx2.ConnectError) for exc in _nested_exceptions(exc_info.value))
    assert dialed == [(ipaddress.ip_address(dialed_host).compressed, 8000)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("host", "reason", "allow_private_network"),
    [
        ("10.0.0.5", "private_address", False),
        ("192.168.1.1", "private_address", False),
        ("[fc00::1]", "private_address", False),
        ("169.254.1.1", "blocked_address", False),
        ("[fe80::1]", "blocked_address", False),
        ("169.254.169.254", "metadata_address", False),
        ("[fd00:ec2::254]", "metadata_address", False),
        ("[fd00:ec2::254]", "metadata_address", True),
        ("0.0.0.0", "blocked_address", False),  # noqa: S104 - A URL to reject, not a bind address.
        ("[::]", "blocked_address", False),
        ("localhost.localdomain", "private_hostname", False),
        ("mcp.local", "private_hostname", True),
    ],
)
async def test_loopback_opt_in_still_refuses_unsafe_urls(
    tmp_path: Path,
    host: str,
    reason: str,
    allow_private_network: bool,
) -> None:
    """Opening a server and validating subsequent request URLs enforce the same address policy."""
    url = _internal_url("streamable-http", host)
    server_config = MCPServerConfig(
        transport="streamable-http",
        url=url,
        allow_loopback=True,
        allow_private_network=allow_private_network,
    )
    with pytest.raises(ServerFetchUrlError) as open_error:
        async with build_transport_handle("demo", server_config, _runtime_paths(tmp_path)).opener():
            pass
    assert open_error.value.reason == reason

    private_networks = transport_module._PRIVATE_NETWORKS if allow_private_network else ()
    async with _server_fetch_mcp_http_client(allow_loopback=True, private_networks=private_networks) as client:
        with pytest.raises(ServerFetchUrlError) as request_error:
            await client.get(url)
    assert request_error.value.reason == reason


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", ["sse", "streamable-http"])
@pytest.mark.parametrize(
    ("host", "unsafe_address", "reason", "allow_private_network", "allow_loopback"),
    [
        ("internal-mcp", "127.0.0.1", "private_address", True, False),
        ("internal-mcp", "169.254.1.1", "blocked_address", True, False),
        ("internal-mcp", "169.254.169.254", "metadata_address", True, False),
        ("evil.example", "127.0.0.1", "private_address", False, True),
        ("evil.example", "127.0.0.1", "private_address", True, True),
        ("localhost", "10.0.0.5", "private_hostname", False, True),
        ("localhost", "93.184.216.34", "private_hostname", False, True),
        ("localhost", "10.0.0.5", "private_hostname", True, True),
        ("internal-mcp", "10.0.0.5", "private_address", False, True),
        ("internal-mcp", "fc00::1", "private_address", False, True),
        ("internal-mcp", "169.254.1.1", "blocked_address", False, True),
        ("internal-mcp", "169.254.169.254", "metadata_address", False, True),
        ("internal-mcp", "169.254.1.1", "blocked_address", True, True),
        ("internal-mcp", "169.254.169.254", "metadata_address", True, True),
    ],
)
async def test_opted_in_server_still_refuses_unsafe_dns_answers(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    transport: MCPTransport,
    host: str,
    unsafe_address: str,
    reason: str,
    allow_private_network: bool,
    allow_loopback: bool,
) -> None:
    """An unsafe DNS answer is refused whether it arrives at open time or when the SDK dials."""
    server_config = MCPServerConfig(
        transport=transport,
        url=_internal_url(transport, host),
        allow_private_network=allow_private_network,
        allow_loopback=allow_loopback,
    )
    monkeypatch.setattr(
        "mindroom.outbound_http.server_fetch.socket.getaddrinfo",
        lambda *_args, **_kwargs: _addrinfo(unsafe_address),
    )
    with pytest.raises(ServerFetchUrlError) as open_error:
        async with build_transport_handle("demo", server_config, _runtime_paths(tmp_path)).opener():
            pass
    assert open_error.value.reason == reason

    lookups: list[str] = []
    dialed: list[str] = []
    initial_address = "10.0.0.5" if allow_private_network else "93.184.216.34"
    if host == "localhost":
        initial_address = "127.0.0.1"

    def rebinding_getaddrinfo(host: str, *_args: object, **_kwargs: object) -> list[tuple[object, ...]]:
        lookups.append(host)
        return _addrinfo(initial_address if len(lookups) == 1 else unsafe_address)

    async def record_connect(_backend: object, host: str, *_args: object, **_kwargs: object) -> object:
        dialed.append(host)
        msg = "connection refused"
        raise httpcore2.ConnectError(msg)

    monkeypatch.setattr("mindroom.outbound_http.server_fetch.socket.getaddrinfo", rebinding_getaddrinfo)
    monkeypatch.setattr(AnyIOBackend, "connect_tcp", record_connect)
    with pytest.raises(BaseException) as dial_error:  # noqa: PT011 - SSE raises directly, streamable HTTP in a group
        await _initialize_over(build_transport_handle("demo", server_config, _runtime_paths(tmp_path)))

    errors = [exc for exc in _nested_exceptions(dial_error.value) if isinstance(exc, ServerFetchUrlError)]
    assert [error.reason for error in errors] == [reason]
    assert lookups == [host, host]
    assert dialed == []


@pytest.mark.asyncio
async def test_streamable_http_401_is_latched_through_the_sdk(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A bearer rejection the SDK reports only as a per-request JSON-RPC error still marks the handle rejected."""

    def unauthorized(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(401, text="secret provider response", request=request)

    monkeypatch.setattr(
        transport_module,
        "ServerFetchAsyncHTTPX2Transport",
        lambda **_kwargs: httpx2.MockTransport(unauthorized),
    )
    handle = build_transport_handle(
        "demo",
        MCPServerConfig(transport="streamable-http", url="https://mcp.example/mcp"),
        _runtime_paths(tmp_path),
    )

    with pytest.raises(BaseException) as exc_info:  # noqa: PT011 - the session's task group wraps the request error
        await _initialize_over(handle)

    errors = [exc for exc in _nested_exceptions(exc_info.value) if isinstance(exc, MCPError)]
    assert [error.code for error in errors] == [INTERNAL_ERROR]
    assert "secret provider response" not in str(errors[0])
    assert handle.authorization_rejected()


@pytest.mark.asyncio
async def test_sse_401_is_latched_and_classified_through_the_sdk(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A rejected SSE stream open keeps its structured HTTP status for OAuth reconnect classification."""

    def unauthorized(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(401, text="secret provider response", request=request)

    monkeypatch.setattr(
        transport_module,
        "ServerFetchAsyncHTTPX2Transport",
        lambda **_kwargs: httpx2.MockTransport(unauthorized),
    )
    handle = build_transport_handle(
        "demo",
        MCPServerConfig(transport="sse", url="https://mcp.example/sse"),
        _runtime_paths(tmp_path),
    )

    with pytest.raises(httpx2.HTTPStatusError) as exc_info:
        await _initialize_over(handle)

    assert MCPServerManager._runtime_exception_has_http_status(exc_info.value, 401)
    assert handle.authorization_rejected()


@pytest.mark.asyncio
async def test_mcp_sse_open_does_not_change_other_sdk_clients_limits(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """MindRoom opens without a cap, but even a host stream opened while its session is live keeps the SDK limit."""
    limits: list[int | None] = []
    real_source = httpx2.EventSource

    def event_source(response: httpx2.Response, *, max_event_size: int | None) -> httpx2.EventSource:
        limits.append(max_event_size)
        return real_source(response, max_event_size=max_event_size)

    def sse_response(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            text="event: endpoint\ndata: /messages\n\n",
            request=request,
        )

    monkeypatch.setattr(httpx2, "EventSource", event_source)
    monkeypatch.setattr(
        transport_module,
        "ServerFetchAsyncHTTPX2Transport",
        lambda **_kwargs: httpx2.MockTransport(sse_response),
    )
    url = "https://mcp.example/events"
    handle = build_transport_handle("demo", MCPServerConfig(transport="sse", url=url), _runtime_paths(tmp_path))

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(sse_response)) as host_client:
        async with handle.opener(), mcp_sse_client.sse_within_origin(host_client, url):
            pass
        async with mcp_sse_client.sse_within_origin(host_client, url):
            pass
        async with mcp_sse_client.sse_within_origin(host_client, url, max_event_size=4096):
            pass

    assert limits == [None, 1048576, 1048576, 4096]


@asynccontextmanager
async def _serve_loopback(app: ASGIApp, path: str) -> AsyncIterator[str]:
    """Serve a real MCP endpoint on an ephemeral loopback port."""
    import uvicorn  # noqa: PLC0415
    from sse_starlette.sse import AppStatus  # noqa: PLC0415

    # sse-starlette latches a process-wide flag once it sees a uvicorn server in this process exiting, and then ends
    # every SSE response at once; an earlier test's server shutdown in this worker can have set it.
    AppStatus.should_exit = False
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    uvicorn_server = uvicorn.Server(uvicorn.Config(app, log_level="error", ws="none"))
    serving = asyncio.create_task(uvicorn_server.serve(sockets=[sock]))
    while not uvicorn_server.started:  # noqa: ASYNC110 - uvicorn exposes startup only as a flag
        await asyncio.sleep(0.01)
    try:
        yield f"http://127.0.0.1:{sock.getsockname()[1]}{path}"
    finally:
        uvicorn_server.should_exit = True
        await serving
        sock.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", ["sse", "streamable-http"])
async def test_remote_transports_deliver_results_larger_than_one_mebibyte(
    tmp_path: Path,
    transport: MCPTransport,
) -> None:
    """Opting in enables a real loopback tool call without the SDK's per-event SSE cap."""
    server = MCPServer("Large result")

    @server.tool()
    def large() -> str:
        return "x" * (2 * 1024 * 1024)

    app, path = (server.sse_app(), "/sse") if transport == "sse" else (server.streamable_http_app(), "/mcp")
    async with _serve_loopback(app, path) as url:
        runtime_paths = _runtime_paths(tmp_path)
        blocked = build_transport_handle("large", MCPServerConfig(transport=transport, url=url), runtime_paths)
        with pytest.raises(ServerFetchUrlError) as exc_info:
            async with blocked.opener():
                pass
        assert exc_info.value.reason == "private_address"

        handle = build_transport_handle(
            "large",
            MCPServerConfig(transport=transport, url=url, allow_loopback=True),
            runtime_paths,
        )
        async with (
            asyncio.timeout(SETTLE_TIMEOUT_SECONDS),
            handle.opener() as (read_stream, write_stream),
            ClientSession(read_stream, write_stream) as session,
        ):
            await session.initialize()
            result = await session.call_tool("large", {})
    assert result.is_error is False
    assert len(result.content[0].text) == 2 * 1024 * 1024  # type: ignore[union-attr]


@pytest.mark.asyncio
async def test_streamable_http_teardown_does_not_wait_for_stalled_delete(tmp_path: Path) -> None:
    """The SDK's actual teardown DELETE times out even though live reads had no deadline."""
    mcp_app = MCPServer("Stalled DELETE").streamable_http_app()
    delete_started = asyncio.Event()
    release_delete = asyncio.Event()

    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope["method"] == "DELETE":
            delete_started.set()
            await release_delete.wait()
        await mcp_app(scope, receive, send)

    async with _serve_loopback(app, "/mcp") as url:
        config = MCPServerConfig(
            transport="streamable-http",
            url=url,
            allow_loopback=True,
            close_timeout_seconds=0.15,
        )
        handle = build_transport_handle("demo", config, _runtime_paths(tmp_path))
        try:
            async with asyncio.timeout(3):
                await _initialize_over(handle)
            assert delete_started.is_set()
        finally:
            release_delete.set()


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", ["sse", "streamable-http"])
async def test_stalled_remote_post_acknowledgment_closes_the_serial_writer(
    tmp_path: Path,
    transport: MCPTransport,
) -> None:
    """A stuck ACK fails the connection instead of leaving the next call waiting to start its SDK deadline."""
    server = MCPServer("Stalled ACK")
    stall_ack = asyncio.Event()
    ack_started = asyncio.Event()
    release = asyncio.Event()

    @server.tool()
    async def slow() -> str:
        await release.wait()
        return "too late"

    mcp_app, path = (server.sse_app(), "/sse") if transport == "sse" else (server.streamable_http_app(), "/mcp")

    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        async def send_with_stall(message: Message) -> None:
            # SSE acknowledges the tool POST; legacy Streamable HTTP acknowledges its cancellation POST.
            if stall_ack.is_set() and message["type"] == "http.response.start" and message["status"] == 202:
                ack_started.set()
                await release.wait()
            await send(message)

        await mcp_app(scope, receive, send_with_stall)

    async def time_out_tool(session: ClientSession) -> None:
        with pytest.raises(MCPError) as exc_info:
            await session.call_tool("slow", {}, read_timeout_seconds=0.2)
        assert exc_info.value.code == REQUEST_TIMEOUT

    async with _serve_loopback(app, path) as url:
        config = MCPServerConfig(transport=transport, url=url, allow_loopback=True, startup_timeout_seconds=1)
        handle = build_transport_handle("demo", config, _runtime_paths(tmp_path))
        async with (
            asyncio.timeout(5),
            handle.opener() as (read_stream, write_stream),
            ClientSession(read_stream, write_stream) as session,
            asyncio.TaskGroup() as calls,
        ):
            try:
                await session.initialize()  # Negotiate the legacy wire so Streamable HTTP POSTs cancellations.
                await session.list_tools()  # Let the initialized notification's ACK finish before stalling one.
                stall_ack.set()
                calls.create_task(time_out_tool(session))
                await ack_started.wait()
                with pytest.raises(MCPError) as exc_info:
                    await session.call_tool("later", {}, read_timeout_seconds=0.2)
                assert exc_info.value.code == CONNECTION_CLOSED
            finally:
                release.set()


@pytest.mark.asyncio
async def test_manager_recovers_after_one_sse_message_post_fails(tmp_path: Path) -> None:
    """Reconnect after a rejected POST closes the writer without replaying the failed call."""
    server = MCPServer("SSE writer failure")
    calls: list[str] = []
    fail_next_post = False

    @server.tool()
    def echo(text: str) -> str:
        calls.append(text)
        return text

    mcp_app = server.sse_app()

    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        nonlocal fail_next_post
        if fail_next_post and scope["type"] == "http" and scope["method"] == "POST":
            fail_next_post = False
            await Response(status_code=503)(scope, receive, send)
            return
        await mcp_app(scope, receive, send)

    async with _serve_loopback(app, "/sse") as url:
        runtime_paths = _runtime_paths(tmp_path)
        config = validate_config_with_runtime(
            {
                "models": {"default": {"provider": "openai", "id": "test-model"}},
                "mcp_servers": {"demo": {"transport": "sse", "url": url, "allow_loopback": True}},
            },
            runtime_paths,
        )
        manager = MCPServerManager(runtime_paths)
        try:
            async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
                await manager.sync_servers(config)
                fail_next_post = True
                with pytest.raises(MCPConnectionError, match="remote call outcome is unknown; retry manually") as exc:
                    await manager.call_tool("demo", "echo", {"text": "do not replay"}, timeout_seconds=0.2)
                assert isinstance(exc.value.__cause__, MCPTimeoutError)
                result = await manager.call_tool("demo", "echo", {"text": "next call"})
            assert result.content.startswith("next call")
            assert calls == ["next call"]
        finally:
            await manager.shutdown()


async def _cancel_tool_and_wait_for_sse_writer_close(manager: MCPServerManager, started: asyncio.Event) -> None:
    async with asyncio.TaskGroup() as group:
        call = group.create_task(manager.call_tool("demo", "echo", {"wait": True}))
        await started.wait()
        call.cancel()

    state = next(iter(manager._scoped_states.values()))
    while _session_is_alive(state):  # noqa: ASYNC110 - The SDK exposes no writer-close event.
        await asyncio.sleep(0.01)
    assert call.cancelled()
    assert state.session_owner_task is not None
    assert not state.session_owner_task.done()
    assert state.oauth_transport_authorization_rejected is not None
    assert state.oauth_transport_authorization_rejected()


@pytest.mark.asyncio
@pytest.mark.parametrize("next_request", ["tool", "catalog", "rotated-tool"])
async def test_sse_cancel_post_401_blocks_reconnect_with_rejected_bearer(tmp_path: Path, next_request: str) -> None:
    """A rejected cancellation must not reopen the SSE channel under the same credential generation."""
    server = MCPServer("Rejected SSE cancellation")
    started = asyncio.Event()
    release = asyncio.Event()
    session_bearers: list[str] = []
    calls: list[bool] = []

    @server.tool()
    async def echo(wait: bool = False) -> str:
        calls.append(wait)
        if wait:
            started.set()
            await release.wait()
        return "pong"

    mcp_app = server.sse_app()

    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            request = Request(scope, receive)
            if request.method == "GET":
                session_bearers.append(request.headers["authorization"])
            elif request.method == "POST" and started.is_set() and not release.is_set():
                assert (await request.json())["method"] == "notifications/cancelled"
                await Response(status_code=401)(scope, receive, send)
                release.set()
                return
        await mcp_app(scope, receive, send)

    async with _serve_loopback(app, "/sse") as url:
        runtime_paths = _runtime_paths(tmp_path)
        config = validate_config_with_runtime(
            {
                "models": {"default": {"provider": "openai", "id": "test-model"}},
                "mcp_servers": {
                    "demo": {
                        "transport": "sse",
                        "url": url,
                        "allow_loopback": True,
                        "auth": {
                            "type": "oauth",
                            "discovery": "manual",
                            "authorization_url": "https://auth.example.test/authorize",
                            "token_url": "https://auth.example.test/token",
                        },
                    },
                },
            },
            runtime_paths,
        )
        credentials_manager = get_runtime_credentials_manager(runtime_paths)
        credentials_manager.save_credentials("mcp_demo_oauth_client", {"client_id": "public-client"})

        def publish(token: str) -> None:
            publish_oauth_credentials(
                mcp_oauth_provider("demo", config.mcp_servers["demo"]),
                {"token": token, "client_id": "public-client", "scopes": []},
                credentials_manager=credentials_manager,
                worker_target=None,
            )

        publish("first-token")
        manager = MCPServerManager(runtime_paths)
        try:
            async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
                await manager.sync_servers(config)
                await _cancel_tool_and_wait_for_sse_writer_close(manager, started)
                if next_request == "rotated-tool":
                    publish("new-token")
                    await manager.call_tool("demo", "echo", {})
                    assert session_bearers == ["Bearer first-token", "Bearer new-token"]
                    assert calls == [True, False]
                    return

                operation = (
                    manager.get_request_catalog("demo", credentials_manager=None, worker_target=None)
                    if next_request == "catalog"
                    else manager.call_tool("demo", "echo", {})
                )
                with pytest.raises(OAuthConnectionRequired) as exc:
                    await operation
                assert exc.value.reason == "access_rejected"
                assert session_bearers == ["Bearer first-token"]
                assert calls == [True]
        finally:
            release.set()
            await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", ["sse", "streamable-http"])
async def test_remote_tool_timeout_preserves_parallel_call_with_longer_agent_override(
    tmp_path: Path,
    transport: MCPTransport,
) -> None:
    """Keep the same session when one deadline expires while an agent's longer override is still in effect."""
    server = MCPServer("Parallel calls")
    echo_started = asyncio.Event()
    release = asyncio.Event()
    calls: list[str] = []

    @server.tool()
    async def echo() -> str:
        calls.append("echo")
        echo_started.set()
        await release.wait()
        return "pong"

    @server.tool()
    async def slow() -> str:
        calls.append("slow")
        await release.wait()
        return "too late"

    app, path = (server.sse_app(), "/sse") if transport == "sse" else (server.streamable_http_app(), "/mcp")
    async with _serve_loopback(app, path) as url:
        runtime_paths = _runtime_paths(tmp_path)
        config = validate_config_with_runtime(
            {
                "models": {"default": {"provider": "openai", "id": "test-model"}},
                "mcp_servers": {
                    "demo": {
                        "transport": transport,
                        "url": url,
                        "allow_loopback": True,
                        "startup_timeout_seconds": 1,
                        "call_timeout_seconds": 0.5,
                        "max_concurrent_calls": 2,
                    },
                },
            },
            runtime_paths,
        )
        manager = MCPServerManager(runtime_paths)
        try:
            await manager.sync_servers(config)
            agent_toolkit = MindRoomMCPToolkit(
                server_id="demo",
                manager=manager,
                catalog=manager.get_catalog("demo"),
                call_timeout_seconds=5,
            )
            session = manager._states["demo"].session
            async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS), asyncio.TaskGroup() as group:
                sibling = group.create_task(agent_toolkit.functions["demo_echo"]())
                await echo_started.wait()
                with pytest.raises(
                    MCPTimeoutError,
                    match=r"'slow' timed out \(limit 1\.5s\); remote call outcome is unknown",
                ):
                    await manager.call_tool("demo", "slow", {}, timeout_seconds=1.5)
                assert not sibling.done()
                release.set()

            assert sibling.result().content.startswith("pong")
            assert (await agent_toolkit.functions["demo_echo"]()).content.startswith("pong")
            assert manager._states["demo"].session is session
            assert calls == ["echo", "slow", "echo"]
        finally:
            release.set()
            await manager.shutdown()
