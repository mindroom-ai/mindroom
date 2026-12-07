"""Stateless outbound HTTP pools, with connections scoped to their event loop."""

from __future__ import annotations

import asyncio
import os
from http.cookiejar import CookieJar, DefaultCookiePolicy
from typing import TYPE_CHECKING

import httpx

from mindroom.tls_trust import verifying_ssl_context

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = ["LoopHttpClient", "stateless_http_client"]


def stateless_http_client(*, timeout: float | None, trust_env: bool = True) -> httpx.AsyncClient:
    """Share connections but never replay a response cookie on a different caller's request."""
    return httpx.AsyncClient(
        verify=verifying_ssl_context(os.environ, shared=True),
        timeout=timeout,
        trust_env=trust_env,
        follow_redirects=False,
        # HTTPX's five-second idle limit expires before the next 15-second PR poll tick.
        limits=httpx.Limits(max_connections=100, max_keepalive_connections=20, keepalive_expiry=60.0),
        cookies=CookieJar(policy=DefaultCookiePolicy(allowed_domains=())),
    )


class LoopHttpClient:
    """Open a client on first use; its owner closes it before the loop stops."""

    def __init__(self, factory: Callable[[], httpx.AsyncClient]) -> None:
        self._factory = factory
        self._clients: dict[asyncio.AbstractEventLoop, httpx.AsyncClient] = {}

    def get(self) -> httpx.AsyncClient:
        """Return the client for this loop, never one whose sockets belong to another loop."""
        loop = asyncio.get_running_loop()
        client = self._clients.get(loop)
        if client is None:
            # Standalone callers may have exited without calling aclose(); never carry their pool into a new loop.
            for other in tuple(self._clients):
                if other.is_closed():
                    self._clients.pop(other, None)
            client = self._clients[loop] = self._factory()
        return client

    async def aclose(self) -> None:
        """Close this loop's client, if it was used."""
        client = self._clients.pop(asyncio.get_running_loop(), None)
        if client is not None:
            await client.aclose()
