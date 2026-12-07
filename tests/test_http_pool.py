"""HTTP clients live no longer than a request or an explicit owner scope."""

from __future__ import annotations

import httpx
import pytest

from mindroom.http_pool import LoopHttpPool


@pytest.mark.asyncio
async def test_pool_is_lazy_and_only_reuses_clients_with_a_live_owner() -> None:
    """Standalone calls close immediately; overlapping owners share a client until the last one exits."""
    pool = LoopHttpPool()
    created: list[httpx.AsyncClient] = []

    def factory() -> httpx.AsyncClient:
        client = httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200)))
        created.append(client)
        return client

    async with pool.client(factory) as standalone:
        assert not standalone.is_closed
    assert standalone.is_closed

    async with pool.connections():
        assert created == [standalone]
        async with pool.connections(), pool.client(factory) as pooled:
            assert not pooled.is_closed
        async with pool.client(factory) as reused:
            assert reused is pooled
        assert not pooled.is_closed
    assert pooled.is_closed

    async with pool.client(factory) as later:
        assert created == [standalone, pooled, later]
    assert later.is_closed
