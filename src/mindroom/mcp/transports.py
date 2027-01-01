"""Transport builders for MindRoom MCP client sessions."""

from __future__ import annotations

import asyncio
import ipaddress
import json
import re
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING

import httpx2
from mcp.client.sse import sse_client
from mcp.client.stdio import StdioServerParameters, get_default_environment
from mcp.client.streamable_http import streamable_http_client

from mindroom.mcp.stdio import open_stdio
from mindroom.outbound_http.httpx2_transport import ServerFetchAsyncHTTPX2Transport
from mindroom.outbound_http.server_fetch import validate_server_fetch_url

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Mapping
    from contextlib import AbstractAsyncContextManager
    from typing import Any

    from mcp.client._transport import TransportStreams as _TransportStreams

    from mindroom.constants import RuntimePaths
    from mindroom.mcp.config import MCPServerConfig, MCPTransport

    _IPNetwork = ipaddress.IPv4Network | ipaddress.IPv6Network

__all__ = ["build_transport_handle"]

_ENV_REFERENCE_PATTERN = re.compile(r"\$\{([^}]+)\}")

# The private networks a server with `allow_private_network` may reach: RFC 1918 and IPv6 unique-local addresses.
# Server-fetch validation never opens loopback, link-local or cloud metadata addresses through them.
_PRIVATE_NETWORKS = tuple(
    ipaddress.ip_network(network) for network in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "fc00::/7")
)


@dataclass(frozen=True)
class _MCPTransportHandle:
    """Deferred transport opener for one configured server."""

    transport: MCPTransport
    opener: Callable[[], AbstractAsyncContextManager[_TransportStreams]]
    authorization_rejected: Callable[[], bool] = lambda: False


@dataclass
class _MCPHTTPAuthorizationTracker:
    """Latch structured HTTP bearer rejection before the MCP SDK hides it."""

    rejected: bool = False

    async def observe_response(self, response: httpx2.Response) -> None:
        """Remember only the status class; never retain provider-controlled content."""
        if response.status_code == 401:
            self.rejected = True

    def is_rejected(self) -> bool:
        """Return whether this exact transport observed HTTP 401."""
        return self.rejected


def _interpolate_value(value: str, runtime_paths: RuntimePaths) -> str:
    def replace(match: re.Match[str]) -> str:
        return runtime_paths.env_value(match.group(1), default="")

    return _ENV_REFERENCE_PATTERN.sub(replace, value)


def _interpolate_mcp_env(values: Mapping[str, str], runtime_paths: RuntimePaths) -> dict[str, str]:
    """Resolve `${ENV_VAR}` placeholders in MCP env config."""
    return {name: _interpolate_value(value, runtime_paths) for name, value in values.items()}


def _interpolate_mcp_headers(values: Mapping[str, str], runtime_paths: RuntimePaths) -> dict[str, str]:
    """Resolve `${ENV_VAR}` placeholders in MCP header config."""
    return {name: _interpolate_value(value, runtime_paths) for name, value in values.items()}


def _server_fetch_mcp_http_client(
    headers: dict[str, str] | None = None,
    timeout: httpx2.Timeout | None = None,
    auth: httpx2.Auth | None = None,
    authorization_tracker: _MCPHTTPAuthorizationTracker | None = None,
    allow_loopback: bool = False,
    private_networks: tuple[_IPNetwork, ...] = (),
    **_ignored: object,
) -> httpx2.AsyncClient:
    """Create an MCP HTTP client that validates requests, redirects, and dialed addresses."""
    kwargs: dict[str, Any] = {
        "follow_redirects": True,
        "transport": ServerFetchAsyncHTTPX2Transport(allow_loopback=allow_loopback, private_networks=private_networks),
    }
    if timeout is not None:
        kwargs["timeout"] = timeout
    if headers is not None:
        kwargs["headers"] = headers
    if auth is not None:
        kwargs["auth"] = auth
    if authorization_tracker is not None:
        kwargs["event_hooks"] = {"response": [authorization_tracker.observe_response]}
    return httpx2.AsyncClient(**kwargs)


def _tracked_mcp_http_client_factory(
    server_config: MCPServerConfig,
    authorization_tracker: _MCPHTTPAuthorizationTracker,
    private_networks: tuple[_IPNetwork, ...],
    *,
    allow_loopback: bool,
) -> Callable[..., httpx2.AsyncClient]:
    """Bind one response-status latch and one server's network policy to one deferred remote transport."""

    async def bound_serial_post_reads(request: httpx2.Request) -> None:
        if request.method != "POST":
            return
        timeouts = request.extensions["timeout"]
        if timeouts["read"] is not None:
            return
        if server_config.transport == "streamable-http":
            # Only a JSON-RPC request (both method and id) carries its result on this POST.
            try:
                message = json.loads(await request.aread())
            except (json.JSONDecodeError, UnicodeDecodeError):
                message = None
            if isinstance(message, dict) and "method" in message and "id" in message:
                return
        # SSE message POSTs and Streamable HTTP notifications/replies only await an ACK.
        # A stalled ACK must not block the SDK writer from accepting the next request.
        request.extensions["timeout"] = {**timeouts, "read": server_config.startup_timeout_seconds}

    def factory(
        headers: dict[str, str] | None = None,
        timeout: httpx2.Timeout | None = None,
        auth: httpx2.Auth | None = None,
        **kwargs: object,
    ) -> httpx2.AsyncClient:
        client = _server_fetch_mcp_http_client(
            headers=headers,
            timeout=timeout,
            auth=auth,
            authorization_tracker=authorization_tracker,
            allow_loopback=allow_loopback,
            private_networks=private_networks,
            **kwargs,
        )
        client.event_hooks["request"].append(bound_serial_post_reads)
        return client

    return factory


def _build_stdio_server_parameters(
    server_config: MCPServerConfig,
    runtime_paths: RuntimePaths | None = None,
) -> StdioServerParameters:
    """Build stdio launch parameters for the pinned MCP client."""
    if server_config.command is None:
        msg = "stdio MCP servers require command"
        raise ValueError(msg)
    env = server_config.env
    if runtime_paths is not None:
        env = _interpolate_mcp_env(server_config.env, runtime_paths)
    return StdioServerParameters(
        command=server_config.command,
        args=list(server_config.args),
        env={
            **get_default_environment(),
            **env,
        },
        cwd=server_config.cwd,
    )


@asynccontextmanager
async def _streamable_http_client(
    url: str,
    *,
    headers: dict[str, str],
    startup_timeout_seconds: float,
    close_timeout_seconds: float,
    close_request: asyncio.Future[float] | None,
    httpx_client_factory: Callable[..., httpx2.AsyncClient],
) -> AsyncIterator[_TransportStreams]:
    """Open streamable HTTP with no HTTP read deadline for result streams."""
    http_timeout = httpx2.Timeout(startup_timeout_seconds, read=None)
    async with (
        httpx_client_factory(headers=headers, timeout=http_timeout) as http_client,
        # Tool results may exceed the SDK's default 1 MiB per-event cap, which 1.x did not have.
        streamable_http_client(url, http_client=http_client, max_sse_event_size=None) as streams,
    ):
        try:
            yield streams
        finally:
            # The SDK sends its session-termination DELETE as the context exits.
            remaining = close_timeout_seconds
            if close_request is not None and close_request.done() and not close_request.cancelled():
                remaining = close_request.result() - asyncio.get_running_loop().time()
            budget = max(0.001, remaining)
            http_client.timeout = httpx2.Timeout(min(startup_timeout_seconds, budget), read=budget)


@asynccontextmanager
async def _open_remote_transport(
    server_config: MCPServerConfig,
    runtime_paths: RuntimePaths,
    *,
    httpx_client_factory: Callable[..., httpx2.AsyncClient],
    allow_loopback: bool,
    private_networks: tuple[_IPNetwork, ...],
    extra_headers: Mapping[str, str] | None = None,
    close_request: asyncio.Future[float] | None = None,
) -> AsyncIterator[_TransportStreams]:
    transport = server_config.transport
    if server_config.url is None:
        msg = f"{transport} MCP servers require url"
        raise ValueError(msg)
    url = await asyncio.to_thread(
        validate_server_fetch_url,
        server_config.url,
        allow_loopback=allow_loopback,
        private_networks=private_networks,
    )
    headers = {
        **_interpolate_mcp_headers(server_config.headers, runtime_paths),
        **(dict(extra_headers) if extra_headers is not None else {}),
    }
    startup_timeout_seconds = server_config.startup_timeout_seconds
    async with AsyncExitStack() as sessions:
        if transport == "sse":

            def sse_httpx_client_factory(
                headers: dict[str, str] | None = None,
                timeout: httpx2.Timeout | None = None,
                auth: httpx2.Auth | None = None,
            ) -> httpx2.AsyncClient:
                # The shared SSE stream must not expire while the SDK is tracking per-call deadlines.
                timeout = timeout if timeout is not None else httpx2.Timeout(startup_timeout_seconds)
                return httpx_client_factory(
                    headers=headers,
                    timeout=httpx2.Timeout(connect=timeout.connect, read=None, write=timeout.write, pool=timeout.pool),
                    auth=auth,
                )

            streams = await sessions.enter_async_context(
                sse_client(
                    url,
                    headers=headers,
                    timeout=startup_timeout_seconds,
                    httpx_client_factory=sse_httpx_client_factory,
                    max_sse_event_size=None,
                ),
            )
        else:
            streams = await sessions.enter_async_context(
                _streamable_http_client(
                    url,
                    headers=headers,
                    startup_timeout_seconds=startup_timeout_seconds,
                    close_timeout_seconds=server_config.close_timeout_seconds,
                    close_request=close_request,
                    httpx_client_factory=httpx_client_factory,
                ),
            )
        yield streams


def build_transport_handle(
    server_id: str,
    server_config: MCPServerConfig,
    runtime_paths: RuntimePaths,
    *,
    extra_headers: Mapping[str, str] | None = None,
    close_request: asyncio.Future[float] | None = None,
) -> _MCPTransportHandle:
    """Build a deferred transport opener for one configured MCP server."""
    if server_config.transport == "stdio":
        return _MCPTransportHandle(
            transport="stdio",
            opener=lambda: open_stdio(
                _build_stdio_server_parameters(server_config, runtime_paths),
                close_timeout_seconds=server_config.close_timeout_seconds,
                close_request=close_request,
            ),
        )
    private_networks = _PRIVATE_NETWORKS if server_config.allow_private_network else ()
    allow_loopback = server_config.allow_loopback
    if server_config.transport in ("sse", "streamable-http"):
        authorization_tracker = _MCPHTTPAuthorizationTracker()
        return _MCPTransportHandle(
            transport=server_config.transport,
            opener=lambda: _open_remote_transport(
                server_config,
                runtime_paths,
                httpx_client_factory=_tracked_mcp_http_client_factory(
                    server_config,
                    authorization_tracker,
                    private_networks,
                    allow_loopback=allow_loopback,
                ),
                allow_loopback=allow_loopback,
                private_networks=private_networks,
                extra_headers=extra_headers,
                close_request=close_request,
            ),
            authorization_rejected=authorization_tracker.is_rejected,
        )
    msg = f"Unsupported MCP transport for server '{server_id}': {server_config.transport}"
    raise ValueError(msg)
