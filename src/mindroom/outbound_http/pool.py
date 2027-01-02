"""Stateless outbound HTTP pools, with connections scoped to their event loop."""

from __future__ import annotations

import asyncio
import os
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from http.cookiejar import CookieJar, DefaultCookiePolicy
from typing import TYPE_CHECKING

import httpx
from httpx._utils import get_environment_proxies

from mindroom.background_tasks import run_coroutine_until_complete
from mindroom.outbound_http.tls_trust import httpx_ssl_context, httpx_trust_stamp

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable

__all__ = ["LoopHttpPool", "runtime_http_pool", "stateless_http_client"]


def stateless_http_client(*, timeout: float | None, trust_env: bool = True) -> httpx.AsyncClient:
    """Share connections but never replay a response cookie on a different caller's request."""
    return httpx.AsyncClient(
        verify=httpx_ssl_context(os.environ if trust_env else {}),
        timeout=timeout,
        trust_env=trust_env,
        follow_redirects=False,
        # Cover nearby PR poll ticks without holding idle sockets for sparsely polled watches.
        limits=httpx.Limits(max_connections=100, max_keepalive_connections=20, keepalive_expiry=60.0),
        cookies=CookieJar(policy=DefaultCookiePolicy(allowed_domains=())),
    )


type _ClientFactory = Callable[[], httpx.AsyncClient]


@dataclass(slots=True, eq=False)
class _PooledClient:
    stamp: tuple[object, ...] = field(repr=False)  # Proxy URLs can contain credentials.
    client: httpx.AsyncClient
    in_use: int = 0
    retired: bool = False


@dataclass(slots=True)
class _LoopScope:
    owners: int = 0
    clients: dict[_ClientFactory, _PooledClient] = field(default_factory=dict)
    retired: set[_PooledClient] = field(default_factory=set)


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
                try:
                    entries = (*scope.clients.values(), *scope.retired)
                    if entries:
                        await run_coroutine_until_complete(_close_clients(entries))
                finally:
                    scope.clients.clear()
                    scope.retired.clear()

    @asynccontextmanager
    async def client(self, factory: _ClientFactory, *, trust_env: bool = True) -> AsyncIterator[httpx.AsyncClient]:
        """Borrow a client using the same trust_env setting as its factory."""
        scope = self._scopes.get(asyncio.get_running_loop())
        ca_stamp = httpx_trust_stamp(os.environ if trust_env else {}) if scope is not None else None
        if scope is None or ca_stamp is None:
            async with factory() as standalone:
                yield standalone
            return

        # Reuse HTTPX's routing map, including NO_PROXY bypass rules, rather than parsing the environment again.
        stamp = (ca_stamp, tuple(get_environment_proxies().items()) if trust_env else ())
        stale = None
        entry = scope.clients.get(factory)
        if entry is None or entry.stamp != stamp:
            # Leave the current entry intact if the new trust store fails to load.
            new_client = factory()
            if entry is not None:
                entry.retired = True
                if entry.in_use == 0:
                    stale = entry.client
                else:
                    scope.retired.add(entry)
            entry = scope.clients[factory] = _PooledClient(stamp=stamp, client=new_client)

        entry.in_use += 1
        try:
            if stale is not None:
                await run_coroutine_until_complete(stale.aclose())
            yield entry.client
        finally:
            entry.in_use -= 1
            if entry.retired and entry.in_use == 0:
                scope.retired.discard(entry)
                await run_coroutine_until_complete(entry.client.aclose())


async def _close_clients(entries: tuple[_PooledClient, ...]) -> None:
    results = await asyncio.gather(*(entry.client.aclose() for entry in entries), return_exceptions=True)
    for result in results:
        if isinstance(result, BaseException):
            raise result


runtime_http_pool = LoopHttpPool()
