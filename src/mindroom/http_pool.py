"""Stateless outbound HTTP pools, with connections scoped to their event loop."""

from __future__ import annotations

import asyncio
import os
from contextlib import asynccontextmanager, nullcontext
from dataclasses import dataclass, field
from http.cookiejar import CookieJar, DefaultCookiePolicy
from typing import TYPE_CHECKING

import httpx

from mindroom.tls_trust import certifi_ssl_context, verifying_ssl_context

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable
    from contextlib import AbstractAsyncContextManager

__all__ = ["LoopHttpPool", "runtime_http_pool", "stateless_http_client"]


def stateless_http_client(*, timeout: float | None, trust_env: bool = True) -> httpx.AsyncClient:
    """Share connections but never replay a response cookie on a different caller's request."""
    return httpx.AsyncClient(
        # Match HTTPX's certifi-only trust when environment configuration is disabled.
        verify=verifying_ssl_context(os.environ, shared=True) if trust_env else certifi_ssl_context(),
        timeout=timeout,
        trust_env=trust_env,
        follow_redirects=False,
        # Cover nearby PR poll ticks without holding idle sockets for sparsely polled watches.
        limits=httpx.Limits(max_connections=100, max_keepalive_connections=20, keepalive_expiry=60.0),
        cookies=CookieJar(policy=DefaultCookiePolicy(allowed_domains=())),
    )


type _ClientFactory = Callable[[], httpx.AsyncClient]


@dataclass(slots=True)
class _LoopScope:
    owners: int = 0
    clients: dict[_ClientFactory, httpx.AsyncClient] = field(default_factory=dict)


class LoopHttpPool:
    """Reuse clients within an owner scope; standalone calls own only their current request's client."""

    def __init__(self) -> None:
        self._scopes: dict[asyncio.AbstractEventLoop, _LoopScope] = {}

    @asynccontextmanager
    async def connections(self) -> AsyncIterator[None]:
        """Keep this loop's clients open until its last owner exits."""
        loop = asyncio.get_running_loop()
        scope = self._scopes.setdefault(loop, _LoopScope())
        scope.owners += 1
        try:
            yield
        finally:
            scope.owners -= 1
            if not scope.owners:
                del self._scopes[loop]
                await asyncio.gather(*(client.aclose() for client in scope.clients.values()))

    def client(self, factory: _ClientFactory) -> AbstractAsyncContextManager[httpx.AsyncClient]:
        """Borrow a pooled client, or create a client the caller's context will close."""
        scope = self._scopes.get(asyncio.get_running_loop())
        if scope is None:
            return factory()
        client = scope.clients.get(factory)
        if client is None:
            client = scope.clients[factory] = factory()
        return nullcontext(client)


runtime_http_pool = LoopHttpPool()
