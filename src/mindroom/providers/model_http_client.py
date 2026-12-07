"""The runtime-owned HTTP client that model provider SDK clients send their requests through."""

from __future__ import annotations

import asyncio
import socket
from typing import TYPE_CHECKING, Any

import httpx2
from httpx2._client import _is_https_redirect
from httpx2._utils import get_environment_proxies

from mindroom.llm.request_context import check_model_dispatch

if TYPE_CHECKING:
    from collections.abc import Awaitable

__all__ = ["MODEL_HTTP_CLIENT", "aclose_model_http_client", "closing_model_connections", "guard_model_http_client"]

# The connection limits and TCP keep-alive probes the Anthropic SDK gives the client it builds when none is passed
# in; the probes keep long silent requests alive through NAT idle timeouts. macOS names TCP_KEEPIDLE TCP_KEEPALIVE.
_TRANSPORT_OPTIONS: dict[str, Any] = {
    "limits": httpx2.Limits(max_connections=1000, max_keepalive_connections=100),
    "socket_options": [(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)]
    + [
        (socket.IPPROTO_TCP, getattr(socket, name), value)
        for name, value in (("TCP_KEEPIDLE", 60), ("TCP_KEEPALIVE", 60), ("TCP_KEEPINTVL", 60), ("TCP_KEEPCNT", 5))
        if hasattr(socket, name)
    ],
}
# Beside a fresh request's headers, a redirect to another origin keeps its new host and the body headers httpx2 left.
_TARGET_AND_BODY_HEADERS = frozenset({"host", "content-type", "content-length", "transfer-encoding"})


class _PooledClient(httpx2.AsyncClient):
    """One event loop's pooled client, which keeps a request's own headers from a redirect to another origin."""

    def _redirect_headers(self, request: httpx2.Request, url: httpx2.URL, method: str) -> httpx2.Headers:
        """Return the request's headers within its origin, else a fresh request's plus its host and body headers.

        httpx2 drops only ``Authorization`` on a redirect to another origin, but model requests also carry keys in
        headers such as ``x-api-key`` and ``api-key``, and headers their config or caller set. A redirect from a host's
        HTTP port to its HTTPS port reaches the same server, so it keeps them, as httpx2 keeps ``Authorization`` there.
        """
        headers = super()._redirect_headers(request, url, method)
        if url.origin == request.url.origin or _is_https_redirect(request.url, url):
            return headers
        fresh = httpx2.Headers(self.headers)
        fresh.update({name: value for name, value in headers.items() if name in _TARGET_AND_BODY_HEADERS})
        return fresh


_LOOP_CLIENTS: dict[asyncio.AbstractEventLoop, httpx2.AsyncClient] = {}


def _loop_client() -> httpx2.AsyncClient:
    """Return the running event loop's pooled client, since pooled connections belong to one loop."""
    # A finished loop's client cannot be closed anymore; dropping it lets its idle sockets be collected.
    for finished in [other for other in list(_LOOP_CLIENTS) if other.is_closed()]:
        _LOOP_CLIENTS.pop(finished, None)
    loop = asyncio.get_running_loop()
    client = _LOOP_CLIENTS.get(loop)
    if client is None:
        # A custom transport turns off httpx2's proxy environment variables, so mount them as the SDKs do.
        mounts = {
            key: None if url is None else httpx2.AsyncHTTPTransport(proxy=url, **_TRANSPORT_OPTIONS)
            for key, url in get_environment_proxies().items()
        }
        transport = httpx2.AsyncHTTPTransport(**_TRANSPORT_OPTIONS)
        client = _LOOP_CLIENTS[loop] = _PooledClient(transport=transport, mounts=mounts, follow_redirects=True)
    return client


class _ModelHttpClient(httpx2.AsyncClient):
    """Send each model request through the running event loop's pooled client.

    Given no client, the provider SDKs build one per model, and its garbage-collection finalizer closes it
    late, after its sockets' descriptors can belong to new connections, which then hang (#2976).
    Models are built in worker threads, so the loop's pool is picked per request. An SDK client closes the
    client it was given when it closes, so closing this shared one is a no-op.
    """

    async def send(self, request: httpx2.Request, **kwargs: Any) -> httpx2.Response:  # noqa: ANN401
        """Send the request through the running event loop's pool."""
        return await guard_model_http_client(_loop_client()).send(request, **kwargs)

    async def aclose(self) -> None:
        """Keep the shared pools open when one model's SDK client closes."""


# Requests go through the loops' pooled clients, so this one needs no transport or proxy settings of its own.
MODEL_HTTP_CLIENT: httpx2.AsyncClient = _ModelHttpClient(transport=httpx2.AsyncBaseTransport(), trust_env=False)


async def _check_dispatch(_request: httpx2.Request) -> None:
    check_model_dispatch()


def guard_model_http_client(client: httpx2.AsyncClient) -> httpx2.AsyncClient:
    """Check just before each HTTP request, after any HTTPX auth flow has prepared it."""
    if client is not MODEL_HTTP_CLIENT:
        hooks = client.event_hooks["request"]
        if _check_dispatch not in hooks:
            hooks.append(_check_dispatch)
    return client


async def aclose_model_http_client() -> None:
    """Close the running event loop's pooled model connections before the loop stops."""
    client = _LOOP_CLIENTS.pop(asyncio.get_running_loop(), None)
    if client is not None:
        await client.aclose()


async def closing_model_connections[T](work: Awaitable[T]) -> T:
    """Await work on a loop that finishes afterwards, then close that loop's pooled model connections."""
    try:
        return await work
    finally:
        await aclose_model_http_client()
