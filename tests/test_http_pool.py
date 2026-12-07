"""HTTP clients live no longer than a request or an explicit owner scope."""

from __future__ import annotations

import ssl
from typing import TYPE_CHECKING
from unittest.mock import Mock

import certifi
import httpx
import pytest

from mindroom.http_pool import LoopHttpPool, stateless_http_client

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.asyncio
@pytest.mark.usefixtures("default_httpx_ca")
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
    """An empty CA directory must not add system roots or share its context across clients."""
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.setenv("SSL_CERT_DIR", str(tmp_path))
    create_client = Mock(wraps=httpx.AsyncClient)
    monkeypatch.setattr(httpx, "AsyncClient", create_client)

    async with stateless_http_client(timeout=20.0), stateless_http_client(timeout=30.0):
        first, second = create_client.call_args_list
        context = first.kwargs["verify"]
        assert isinstance(context, ssl.SSLContext)
        assert context is not second.kwargs["verify"]
        assert context.cert_store_stats()["x509_ca"] == 0


@pytest.mark.asyncio
async def test_pool_uses_replaced_ca_bundle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An active pool must see a replaced bundle on the next request."""
    roots = ssl.create_default_context(cafile=certifi.where()).get_ca_certs(binary_form=True)
    ca_file = tmp_path / "ca.pem"
    ca_file.write_text(ssl.DER_cert_to_PEM_cert(roots[0]))
    monkeypatch.setenv("SSL_CERT_FILE", str(ca_file))
    create_client = Mock(wraps=httpx.AsyncClient)
    monkeypatch.setattr(httpx, "AsyncClient", create_client)

    def factory() -> httpx.AsyncClient:
        return stateless_http_client(timeout=20.0)

    pool = LoopHttpPool()
    async with pool.connections():
        async with pool.client(factory) as first:
            assert create_client.call_args.kwargs["verify"].get_ca_certs(binary_form=True) == [roots[0]]

        replacement = tmp_path / "replacement.pem"
        replacement.write_text(ssl.DER_cert_to_PEM_cert(roots[1]))
        replacement.replace(ca_file)
        async with pool.client(factory) as second:
            assert create_client.call_args.kwargs["verify"].get_ca_certs(binary_form=True) == [roots[1]]
        assert first.is_closed
        assert second.is_closed
