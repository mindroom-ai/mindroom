"""HTTP clients live no longer than a request or an explicit owner scope."""

from __future__ import annotations

import asyncio
import os
import ssl
from contextlib import AsyncExitStack
from functools import partial
from typing import TYPE_CHECKING
from unittest.mock import Mock, call

import certifi
import httpx
import pytest

from mindroom.outbound_http.pool import LoopHttpPool, stateless_http_client
from mindroom.outbound_http.tls_trust import httpx_ssl_context

if TYPE_CHECKING:
    from pathlib import Path

_client_factory = partial(stateless_http_client, timeout=20.0)


@pytest.fixture
def ca_bundle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, bytes, bytes]:
    """Point HTTPX at a bundle containing a single root, with a second root available for rotation."""
    first_root, next_root = ssl.create_default_context(cafile=certifi.where()).get_ca_certs(binary_form=True)[:2]
    ca_file = tmp_path / "ca.pem"
    ca_file.write_text(ssl.DER_cert_to_PEM_cert(first_root))
    monkeypatch.setenv("SSL_CERT_FILE", str(ca_file))
    return ca_file, first_root, next_root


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
    """An empty CA directory must not add system roots or share its context or client across borrows."""
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.setenv("SSL_CERT_DIR", str(tmp_path))
    create_client = Mock(wraps=httpx.AsyncClient)
    monkeypatch.setattr(httpx, "AsyncClient", create_client)

    pool = LoopHttpPool()
    async with pool.connections():
        async with pool.client(_client_factory) as first:
            context = create_client.call_args.kwargs["verify"]
            assert context.cert_store_stats()["x509_ca"] == 0
        assert first.is_closed
        async with pool.client(_client_factory) as second:
            assert second is not first
            assert create_client.call_args.kwargs["verify"] is not context
        assert second.is_closed


@pytest.mark.asyncio
async def test_pool_reuses_unchanged_ca_bundle(
    ca_bundle: tuple[Path, bytes, bytes],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Successive borrows share a client and load the unchanged CA file only once."""
    ca_file, root, _ = ca_bundle
    load_context = Mock(wraps=ssl.create_default_context)
    monkeypatch.setattr(ssl, "create_default_context", load_context)
    create_client = Mock(wraps=httpx.AsyncClient)
    monkeypatch.setattr(httpx, "AsyncClient", create_client)

    pool = LoopHttpPool()
    async with pool.connections():
        async with pool.client(_client_factory) as first:
            context = create_client.call_args.kwargs["verify"]
            assert context.get_ca_certs(binary_form=True) == [root]
        async with pool.client(_client_factory) as second:
            assert second is first
            assert httpx_ssl_context(os.environ) is context
        assert not first.is_closed
    assert first.is_closed
    load_context.assert_called_once_with(cafile=str(ca_file))


@pytest.mark.asyncio
@pytest.mark.parametrize("in_flight", [False, True], ids=["idle", "in-flight"])
async def test_pool_uses_replaced_ca_bundle(
    ca_bundle: tuple[Path, bytes, bytes],
    monkeypatch: pytest.MonkeyPatch,
    *,
    in_flight: bool,
) -> None:
    """The next borrow sees the new roots; only a still-borrowed client survives retirement."""
    ca_file, first_root, next_root = ca_bundle
    create_client = Mock(wraps=httpx.AsyncClient)
    monkeypatch.setattr(httpx, "AsyncClient", create_client)

    pool = LoopHttpPool()
    async with pool.connections(), AsyncExitStack() as previous_borrow:
        first = await previous_borrow.enter_async_context(pool.client(_client_factory))
        assert create_client.call_args.kwargs["verify"].get_ca_certs(binary_form=True) == [first_root]
        if not in_flight:
            await previous_borrow.aclose()
            assert not first.is_closed

        replacement = ca_file.with_name("replacement.pem")
        replacement.write_text(ssl.DER_cert_to_PEM_cert(next_root))
        replacement.replace(ca_file)
        async with pool.client(_client_factory) as second:
            assert second is not first
            assert create_client.call_args.kwargs["verify"].get_ca_certs(binary_form=True) == [next_root]
            assert first.is_closed == (not in_flight)
        await previous_borrow.aclose()
        assert first.is_closed
        async with pool.client(_client_factory) as reused:
            assert reused is second
            assert not reused.is_closed
    assert second.is_closed


@pytest.mark.asyncio
@pytest.mark.usefixtures("default_httpx_ca")
async def test_pool_uses_updated_certifi_bundle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Overwriting certifi's bundle at the same path refreshes both the context and the pooled client."""
    first_root, next_root = httpx_ssl_context({}).get_ca_certs(binary_form=True)[:2]
    ca_file = tmp_path / "certifi.pem"
    ca_file.write_text(ssl.DER_cert_to_PEM_cert(first_root))
    monkeypatch.setattr(certifi, "where", lambda: str(ca_file))
    create_client = Mock(wraps=httpx.AsyncClient)
    monkeypatch.setattr(httpx, "AsyncClient", create_client)

    pool = LoopHttpPool()
    async with pool.connections():
        async with pool.client(_client_factory) as first:
            original = httpx_ssl_context({})
            assert create_client.call_args.kwargs["verify"] is original
            assert original.get_ca_certs(binary_form=True) == [first_root]

        ca_file.write_text(ssl.DER_cert_to_PEM_cert(next_root))
        refreshed = httpx_ssl_context({})
        assert refreshed is not original
        assert refreshed.get_ca_certs(binary_form=True) == [next_root]
        async with pool.client(_client_factory) as second:
            assert second is not first
            assert create_client.call_args.kwargs["verify"] is refreshed
        assert first.is_closed


@pytest.mark.asyncio
@pytest.mark.usefixtures("default_httpx_ca")
@pytest.mark.parametrize("variable", ["https_proxy", "no_proxy"])
@pytest.mark.parametrize("trust_env", [True, False], ids=["trust-env", "ignore-env"])
async def test_pool_tracks_environment_proxy_routes(
    monkeypatch: pytest.MonkeyPatch,
    variable: str,
    *,
    trust_env: bool,
) -> None:
    """Only environment-trusting clients rotate when the proxy or its bypass rules change."""
    for name in tuple(os.environ):
        if name.lower() in {"http_proxy", "https_proxy", "all_proxy", "no_proxy"}:
            monkeypatch.delenv(name)
    monkeypatch.setenv("https_proxy", "http://proxy.example:8080")
    monkeypatch.setenv("no_proxy", "direct.example")

    pool = LoopHttpPool()
    factory = partial(stateless_http_client, timeout=20.0, trust_env=trust_env)
    async with pool.connections():
        async with pool.client(factory, trust_env=trust_env) as first:
            assert not first.is_closed
        monkeypatch.setenv(variable, "http://proxy.example:8081" if variable == "https_proxy" else "other.example")
        async with pool.client(factory, trust_env=trust_env) as second:
            assert (second is not first) == trust_env
            assert first.is_closed == trust_env


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["idle-retirement", "borrower-release", "owner-exit"])
async def test_pool_drains_close_before_propagating_cancellation(
    ca_bundle: tuple[Path, bytes, bytes],
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
) -> None:
    """Cancelling the task that closes a client must not interrupt the close or leave it running in the background."""
    ca_file, _, next_root = ca_bundle
    close_started = asyncio.Event()
    finish_close = asyncio.Event()
    pool = LoopHttpPool()

    async def borrow_once() -> None:
        async with pool.client(_client_factory):
            pass

    async with AsyncExitStack() as owner, AsyncExitStack() as borrow:
        await owner.enter_async_context(pool.connections())
        first = await borrow.enter_async_context(pool.client(_client_factory))
        original_close = first.aclose

        async def paused_close() -> None:
            close_started.set()
            await finish_close.wait()
            await original_close()

        monkeypatch.setattr(first, "aclose", paused_close)
        if phase == "owner-exit":
            await borrow.aclose()
            close_task = asyncio.create_task(owner.aclose())
        else:
            ca_file.write_text(ssl.DER_cert_to_PEM_cert(next_root))
            if phase == "idle-retirement":
                await borrow.aclose()
                close_task = asyncio.create_task(borrow_once())
            else:
                await borrow_once()
                close_task = asyncio.create_task(borrow.aclose())

        try:
            await asyncio.wait_for(close_started.wait(), timeout=5)
            close_task.cancel()
            await asyncio.sleep(0)
            assert not close_task.done()
        finally:
            finish_close.set()
            (outcome,) = await asyncio.gather(close_task, return_exceptions=True)
        assert isinstance(outcome, asyncio.CancelledError)
        assert first.is_closed


@pytest.mark.asyncio
@pytest.mark.parametrize("error_type", [FileNotFoundError, PermissionError], ids=["missing", "unreadable"])
async def test_pool_surfaces_ca_file_errors_without_reusing_or_retiring_a_client(
    ca_bundle: tuple[Path, bytes, bytes],
    monkeypatch: pytest.MonkeyPatch,
    error_type: type[OSError],
) -> None:
    """A failed load is retried, never replaced with existing trust, and does not evict a usable entry."""
    ca_file, _, _ = ca_bundle
    unavailable = ca_file.with_name("unavailable.pem")
    pool = LoopHttpPool()
    async with pool.connections():
        async with pool.client(_client_factory) as original:
            assert not original.is_closed

        # Model a file that can be stat'ed but which OpenSSL cannot read, even when running as root.
        denied = PermissionError() if error_type is PermissionError else None
        if denied is not None:
            unavailable.touch()
        load_context = Mock(wraps=ssl.create_default_context, side_effect=denied)
        monkeypatch.setattr(ssl, "create_default_context", load_context)
        monkeypatch.setenv("SSL_CERT_FILE", str(unavailable))
        monkeypatch.setenv("SSL_CERT_DIR", str(ca_file.parent))
        for _ in range(2):
            with pytest.raises(error_type):
                async with pool.client(_client_factory):
                    pytest.fail("must not borrow a client when the configured CA file cannot load")
        assert load_context.call_args_list == [call(cafile=str(unavailable))] * 2

        monkeypatch.setenv("SSL_CERT_FILE", str(ca_file))
        async with pool.client(_client_factory) as reused:
            assert reused is original
            assert not reused.is_closed
    assert original.is_closed
