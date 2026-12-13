"""Transport builders for MindRoom MCP client sessions."""

from __future__ import annotations

import asyncio
import functools
import ipaddress
import json
import re
from contextlib import AsyncExitStack, asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import anyio
import httpx2
import mcp.client.sse as mcp_sse_client
from mcp.client.sse import sse_client
from mcp.client.stdio import StdioServerParameters, get_default_environment
from mcp.client.streamable_http import streamable_http_client

from mindroom.mcp.stdio import open_stdio
from mindroom.server_fetch_httpx2 import ServerFetchAsyncHTTPX2Transport
from mindroom.server_fetch_url import validate_server_fetch_url

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping
    from contextlib import AbstractAsyncContextManager
    from typing import Any

    from mcp.client._transport import TransportStreams as _TransportStreams

    from mindroom.constants import RuntimePaths
    from mindroom.mcp.config import MCPServerConfig, MCPTransport

    _IPNetwork = ipaddress.IPv4Network | ipaddress.IPv6Network

__all__ = ["build_transport_handle", "call_with_streamable_http_cleanup"]

_ENV_REFERENCE_PATTERN = re.compile(r"\$\{([^}]+)\}")
_UNBOUNDED_SSE_EVENTS: ContextVar[bool] = ContextVar("mindroom_unbounded_sse_events", default=False)
_TOOL_POST: ContextVar[_StreamableHTTPToolPost | None] = ContextVar("mindroom_streamable_http_tool_post", default=None)
_TOOL_POST_EXTENSION = "mindroom_tool_post"
_installed_sse_opener: Callable[..., AbstractAsyncContextManager[httpx2.EventSource]] | None = None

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


class _StreamableHTTPToolPost:
    """Tie a tool call to its own HTTP exchange, not the session or the SDK's cancel notification."""

    def __init__(self) -> None:
        self._io: anyio.CancelScope | None = None
        self.abandoned = False

    def abandon(self) -> None:
        """Release an exchange whose caller no longer needs its response."""
        self.abandoned = True
        if self._io is not None:
            self._io.cancel()

    @contextmanager
    def interruptible_io(self) -> Iterator[None]:
        """Allow local cancellation to end I/O without escaping into the SDK task group."""
        # Cancellation must not escape into the SDK task group, which also owns sibling POSTs.
        with anyio.CancelScope() as scope:
            self._io = scope
            try:
                if self.abandoned:
                    scope.cancel()
                yield
            finally:
                self._io = None


class _ToolPostResponseStream(httpx2.AsyncByteStream):
    def __init__(self, response: httpx2.Response, post: _StreamableHTTPToolPost) -> None:
        self._stream = cast("httpx2.AsyncByteStream", response.stream)
        self._post = post
        self._is_sse = response.is_success and (
            response.headers.get("content-type", "").lower().startswith("text/event-stream")
        )

    async def __aiter__(self) -> AsyncIterator[bytes]:
        chunks = self._stream.__aiter__()
        while not self._post.abandoned:
            chunk = None
            with self._post.interruptible_io():
                chunk = await anext(chunks, None)
            if chunk is None:
                break
            yield chunk
        if self._post.abandoned and self._is_sse:
            # A clean EOF on an SSE response with an event ID would make the SDK try to resume it.
            msg = "MCP tool POST abandoned"
            raise httpx2.SSEError(msg)

    async def aclose(self) -> None:
        """Release the original HTTP response stream."""
        await self._stream.aclose()


class _StreamableHTTPTransport(ServerFetchAsyncHTTPX2Transport):
    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        """Allow only the tagged tool exchange to be abandoned by its caller."""
        post = request.extensions.get(_TOOL_POST_EXTENSION)
        if not isinstance(post, _StreamableHTTPToolPost):
            return await super().handle_async_request(request)
        response = None
        if not post.abandoned:
            with post.interruptible_io():
                response = await super().handle_async_request(request)
        if response is None:
            # The SDK has already abandoned the request. End its POST bookkeeping without failing siblings.
            return httpx2.Response(202)
        response.stream = _ToolPostResponseStream(response, post)
        return response


async def call_with_streamable_http_cleanup[ResultT](call: Callable[[], Awaitable[ResultT]]) -> ResultT:
    """Release a tool's HTTP POST when the SDK call exits, including after advisory cancellation."""
    post = _StreamableHTTPToolPost()
    # The SDK copies the sender's context to the HTTP request task. No wire IDs or shared state are needed.
    token = _TOOL_POST.set(post)
    try:
        return await call()
    finally:
        _TOOL_POST.reset(token)
        post.abandon()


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
    streamable_http: bool = False,
    **_ignored: object,
) -> httpx2.AsyncClient:
    """Create an MCP HTTP client that validates requests, redirects, and dialed addresses."""
    transport_cls = _StreamableHTTPTransport if streamable_http else ServerFetchAsyncHTTPX2Transport
    kwargs: dict[str, Any] = {
        "follow_redirects": True,
        "transport": transport_cls(allow_loopback=allow_loopback, private_networks=private_networks),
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
            message = json.loads(await request.aread())
            if "method" in message and "id" in message:
                if message["method"] == "tools/call" and (post := _TOOL_POST.get()) is not None:
                    request.extensions[_TOOL_POST_EXTENSION] = post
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
            streamable_http=server_config.transport == "streamable-http",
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


@contextmanager
def _unbounded_sse_events() -> Iterator[None]:
    """Allow larger MindRoom results without changing any other client's SSE limit."""
    global _installed_sse_opener
    original = mcp_sse_client.sse_within_origin
    if original is not _installed_sse_opener:
        # sse_client doesn't expose the limit. Install this adapter only when MindRoom opens an SSE connection.
        @asynccontextmanager
        async def scoped(
            client: httpx2.AsyncClient,
            url: httpx2.URL | str,
            **kwargs: Any,  # noqa: ANN401 - Forward the SDK's keyword arguments without narrowing them.
        ) -> AsyncIterator[httpx2.EventSource]:
            if _UNBOUNDED_SSE_EVENTS.get():
                kwargs.setdefault("max_event_size", None)
            async with original(client, url, **kwargs) as source:
                yield source

        functools.update_wrapper(scoped, original)
        mcp_sse_client.sse_within_origin = _installed_sse_opener = scoped
    token = _UNBOUNDED_SSE_EVENTS.set(True)
    try:
        yield
    finally:
        _UNBOUNDED_SSE_EVENTS.reset(token)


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

            # Limit the override to the SDK's open, not code that runs in the caller while the transport is in use.
            with _unbounded_sse_events():
                streams = await sessions.enter_async_context(
                    sse_client(
                        url,
                        headers=headers,
                        timeout=startup_timeout_seconds,
                        httpx_client_factory=sse_httpx_client_factory,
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
