"""HTTP clients live no longer than a request or an explicit owner scope."""

from __future__ import annotations

import ssl
from typing import TYPE_CHECKING
from unittest.mock import Mock

import httpx
import pytest

from mindroom.http_pool import LoopHttpPool, stateless_http_client

if TYPE_CHECKING:
    from pathlib import Path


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


@pytest.mark.asyncio
async def test_http_clients_use_only_the_ca_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An empty CA directory must not pull in the system bundle, even when the context is reused."""
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.setenv("SSL_CERT_DIR", str(tmp_path))
    create_client = Mock(wraps=httpx.AsyncClient)
    monkeypatch.setattr(httpx, "AsyncClient", create_client)

    async with stateless_http_client(timeout=20.0), stateless_http_client(timeout=30.0):
        first, second = create_client.call_args_list
        context = first.kwargs["verify"]
        assert isinstance(context, ssl.SSLContext)
        assert context is second.kwargs["verify"]
        assert context.cert_store_stats()["x509_ca"] == 0
