"""Tests for server-side fetch URL validation."""

from __future__ import annotations

import asyncio
import socket
from typing import get_type_hints

import httpx
import httpx2
import pytest

from mindroom.outbound_http.httpx2_transport import ServerFetchAsyncHTTPX2Transport
from mindroom.outbound_http.server_fetch import (
    ServerFetchAsyncHTTPTransport,
    ServerFetchUrlError,
    _is_loopback_hostname,
    is_loopback_url_target,
    validate_server_fetch_url,
    validated_connect_addresses,
)
from tests.support.common import loop_runs_while_blocked


def _addrinfo(ip_address: str) -> list[tuple[int, int, int, str, tuple[str, int]]]:
    family = socket.AF_INET6 if ":" in ip_address else socket.AF_INET
    return [(family, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", (ip_address, 443))]


@pytest.mark.parametrize(
    "transport_cls",
    [ServerFetchAsyncHTTPTransport, ServerFetchAsyncHTTPX2Transport],
)
def test_server_fetch_transport_type_hints_resolve_at_runtime(transport_cls: type[object]) -> None:
    """Transport constructor annotations should support runtime type inspection."""
    hints = get_type_hints(transport_cls.__init__)

    assert "verify" in hints
    assert "socket_options" in hints


def test_validate_server_fetch_url_allows_public_http_urls(monkeypatch: pytest.MonkeyPatch) -> None:
    """Public HTTP(S) URLs should remain valid fetch targets."""
    monkeypatch.setattr(
        "mindroom.outbound_http.server_fetch.socket.getaddrinfo",
        lambda *_args, **_kwargs: _addrinfo("93.184.216.34"),
    )

    assert validate_server_fetch_url("https://example.com/path?token=value") == "https://example.com/path?token=value"


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1/",
        "http://[::1]/",
        "http://10.0.0.10/",
        "http://169.254.169.254/latest/meta-data/",
        "http://224.0.0.1/",
        "http://0.0.0.0/",
    ],
)
def test_validate_server_fetch_url_rejects_direct_internal_addresses(url: str) -> None:
    """Direct private, loopback, link-local, multicast, reserved, and metadata IP targets are blocked."""
    with pytest.raises(ServerFetchUrlError):
        validate_server_fetch_url(url)


@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "ftp://example.com/file",
        "http:///missing-host",
    ],
)
def test_validate_server_fetch_url_rejects_unsupported_or_invalid_urls(url: str) -> None:
    """Only absolute HTTP(S) URLs with hosts should be accepted."""
    with pytest.raises(ServerFetchUrlError):
        validate_server_fetch_url(url)


@pytest.mark.parametrize("url", ["https://example.com:notaport/", "http://example.com:99999/"])
def test_validate_server_fetch_url_rejects_invalid_ports_with_generic_error(url: str) -> None:
    """Malformed ports should use the server-fetch validation error type."""
    with pytest.raises(ServerFetchUrlError) as exc_info:
        validate_server_fetch_url(url)

    assert exc_info.value.reason == "invalid_port"


@pytest.mark.parametrize("url", ["http://[not-ip]/", "http://[::1/"])
def test_validate_server_fetch_url_rejects_malformed_hosts_with_generic_error(url: str) -> None:
    """Malformed bracketed hosts should use the server-fetch validation error type."""
    with pytest.raises(ServerFetchUrlError) as exc_info:
        validate_server_fetch_url(url)

    assert exc_info.value.reason == "invalid_host"


@pytest.mark.parametrize(
    "url",
    [
        "http://localhost:8123/",
        "http://metadata.google.internal/computeMetadata/v1/",
        "http://metadata/latest/meta-data/",
    ],
)
def test_validate_server_fetch_url_rejects_local_and_metadata_hostnames(url: str) -> None:
    """Local and cloud metadata hostnames should be denied before DNS resolution."""
    with pytest.raises(ServerFetchUrlError):
        validate_server_fetch_url(url)


def test_validate_server_fetch_url_rejects_private_dns_results(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hostnames resolving to private network addresses should be blocked."""
    monkeypatch.setattr(
        "mindroom.outbound_http.server_fetch.socket.getaddrinfo",
        lambda *_args, **_kwargs: _addrinfo("10.0.0.8"),
    )

    with pytest.raises(ServerFetchUrlError):
        validate_server_fetch_url("https://private.example.com/")


def test_validate_server_fetch_url_allows_private_when_explicitly_enabled() -> None:
    """Integrations with a deliberate local-network opt-in can allow private Home Assistant hosts."""
    assert (
        validate_server_fetch_url("http://192.168.1.10:8123/", allow_private_networks=True)
        == "http://192.168.1.10:8123/"
    )


def test_validate_server_fetch_url_allows_localhost_when_private_is_enabled() -> None:
    """The local-network opt-in should support local dev servers."""
    assert validate_server_fetch_url("http://localhost:5173/", allow_private_networks=True) == "http://localhost:5173/"


@pytest.mark.parametrize("host", ["localhost", "127.0.0.1", "127.0.0.2", "[::1]", "[::ffff:127.0.0.1]"])
def test_loopback_opt_in_allows_local_preview_addresses(host: str) -> None:
    """Local previews need no access to the rest of the private network."""
    url = f"http://{host}:5173/preview"
    assert validate_server_fetch_url(url, allow_loopback=True) == url
    addresses = validated_connect_addresses(
        host.strip("[]"),
        port=5173,
        allow_private_networks=False,
        allow_loopback=True,
    )
    assert addresses


@pytest.mark.parametrize(
    "host",
    [
        "10.0.0.1",
        "172.16.0.1",
        "192.168.1.1",
        "169.254.169.254",
        "100.100.100.200",
        "metadata.google.internal",
        "[fd00::1]",
        "[fe80::1]",
        "0.0.0.0",  # noqa: S104 - denied destination, not a listening address
        "224.0.0.1",
        "[::ffff:10.0.0.1]",
        "[::ffff:169.254.169.254]",
    ],
)
def test_loopback_opt_in_keeps_non_loopback_internal_destinations_blocked(host: str) -> None:
    """Permitting a local app must not permit other workers or metadata endpoints."""
    with pytest.raises(ServerFetchUrlError):
        validate_server_fetch_url(f"http://{host}/", allow_loopback=True)
    with pytest.raises(ServerFetchUrlError):
        validated_connect_addresses(host.strip("[]"), port=80, allow_private_networks=False, allow_loopback=True)


@pytest.mark.parametrize("host", ["localhost", "preview.localhost", "preview.example"])
def test_loopback_opt_in_validates_every_dns_address(host: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """A loopback answer cannot mask a second forbidden DNS answer."""
    monkeypatch.setattr(
        "mindroom.outbound_http.server_fetch.socket.getaddrinfo",
        lambda *_args, **_kwargs: _addrinfo("127.0.0.1") + _addrinfo("10.0.0.8"),
    )
    with pytest.raises(ServerFetchUrlError):
        validate_server_fetch_url(f"http://{host}/", allow_loopback=True)
    with pytest.raises(ServerFetchUrlError):
        validated_connect_addresses(host, port=80, allow_private_networks=False, allow_loopback=True)


@pytest.mark.parametrize("host", ["localhost", "localhost.localdomain", "preview.localhost"])
@pytest.mark.parametrize("answer", ["8.8.8.8", "10.0.0.8"])
def test_loopback_bypass_names_require_loopback_dns(
    host: str,
    answer: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A proxy-bypassed local name cannot resolve to an external destination."""
    monkeypatch.setattr(
        "mindroom.outbound_http.server_fetch.socket.getaddrinfo",
        lambda *_args, **_kwargs: _addrinfo("127.0.0.1") + _addrinfo(answer),
    )
    with pytest.raises(ServerFetchUrlError):
        validate_server_fetch_url(f"http://{host}/", allow_loopback=True)


def test_loopback_only_keeps_ordinary_local_aliases_blocked(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only browser-guaranteed localhost names may receive the loopback exemption."""
    monkeypatch.setattr(
        "mindroom.outbound_http.server_fetch.socket.getaddrinfo",
        lambda *_args, **_kwargs: _addrinfo("127.0.0.1"),
    )
    with pytest.raises(ServerFetchUrlError):
        validate_server_fetch_url("http://localhost.localdomain/", allow_loopback=True)
    assert validate_server_fetch_url("http://localhost.localdomain/", allow_private_networks=True)


@pytest.mark.parametrize("host", ["evil.com", "127.0.0.1.nip.io", "localhost.evil.com"])
@pytest.mark.parametrize(
    ("resolved_ip", "expected_reason"),
    [("127.0.0.1", "private_address"), ("::1", "blocked_address"), ("::ffff:127.0.0.1", "private_address")],
)
def test_loopback_opt_in_blocks_dns_rebinding_from_external_domains(
    host: str,
    resolved_ip: str,
    expected_reason: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """External domains resolving to loopback remain blocked even when allow_loopback=True."""
    monkeypatch.setattr(
        "mindroom.outbound_http.server_fetch.socket.getaddrinfo",
        lambda *_args, **_kwargs: _addrinfo(resolved_ip),
    )
    with pytest.raises(ServerFetchUrlError) as url_err:
        validate_server_fetch_url(f"http://{host}:3000/", allow_loopback=True)
    assert url_err.value.reason == expected_reason

    with pytest.raises(ServerFetchUrlError) as connect_err:
        validated_connect_addresses(host, port=3000, allow_private_networks=False, allow_loopback=True)
    assert connect_err.value.reason == expected_reason


def test_loopback_opt_in_blocks_mixed_public_and_loopback_dns_rebinding(monkeypatch: pytest.MonkeyPatch) -> None:
    """A public answer cannot mask a second loopback answer on an external domain."""
    monkeypatch.setattr(
        "mindroom.outbound_http.server_fetch.socket.getaddrinfo",
        lambda *_args, **_kwargs: _addrinfo("93.184.216.34") + _addrinfo("127.0.0.1"),
    )
    with pytest.raises(ServerFetchUrlError) as exc_info:
        validate_server_fetch_url("https://rebind.example/api", allow_loopback=True)
    assert exc_info.value.reason == "private_address"


@pytest.mark.parametrize(
    ("url", "resolved_ip"),
    [
        ("http://localhost:3000/", "127.0.0.1"),
        ("http://foo.localhost:5173/", "::1"),
        ("http://127.0.0.1:8080/", "127.0.0.1"),
        ("http://[::1]:8080/", "::1"),
        ("https://public.example/", "93.184.216.34"),
    ],
)
def test_loopback_opt_in_allows_localhost_subdomains_direct_literals_and_public_hosts(
    url: str,
    resolved_ip: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """allow_loopback permits localhost, *.localhost, 127.0.0.1, [::1], and public hosts while keeping private blocked."""
    monkeypatch.setattr(
        "mindroom.outbound_http.server_fetch.socket.getaddrinfo",
        lambda *_args, **_kwargs: _addrinfo(resolved_ip),
    )
    assert validate_server_fetch_url(url, allow_loopback=True) == url


@pytest.mark.parametrize(
    ("hostname", "expected"),
    [
        ("localhost", True),
        ("LOCALHOST.", True),
        ("app.localhost", True),
        ("sub.app.localhost.", True),
        ("localhost.localdomain", False),
        ("localhost.evil.com", False),
        (".localhost", False),
        ("foo%20.localhost", False),
        ("127.0.0.1", False),
        ("::1", False),
        ("", False),
    ],
)
def test_is_loopback_hostname_classifies_localhost_and_subdomains(hostname: str, expected: bool) -> None:
    """Shared loopback hostname classifier matches localhost and valid *.localhost subdomains only."""
    assert _is_loopback_hostname(hostname) is expected


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("http://localhost:3000/app", True),
        ("https://SUB.LOCALHOST.:5173/", True),
        ("http://127.0.0.1:8080/", True),
        ("http://127.0.0.2:8080/", True),
        ("http://[::1]:8000/", True),
        ("http://[::ffff:127.0.0.1]:8080/", True),
        ("http://localhost.localdomain:3000/", False),
        ("http://localhost.evil.com/", False),
        ("http://10.0.0.1/", False),
        ("http://0.0.0.0:8080/", False),
        ("http://169.254.169.254/", False),
        ("http://[::1%25lo0]:8080/", False),
        ("http://.localhost:3000/", False),
        ("ws://localhost:3000/", False),
        ("file:///etc/passwd", False),
    ],
)
def test_is_loopback_url_target_classifies_http_loopback_urls(url: str, expected: bool) -> None:
    """Shared loopback URL target classifier matches HTTP(S) localhost, *.localhost, and loopback IP literals."""
    assert is_loopback_url_target(url) is expected


def test_validate_server_fetch_url_keeps_metadata_blocked_when_private_is_enabled() -> None:
    """The local-network opt-in should not open cloud metadata endpoints."""
    with pytest.raises(ServerFetchUrlError):
        validate_server_fetch_url("http://169.254.169.254/latest/meta-data/", allow_private_networks=True)


def test_validate_server_fetch_url_keeps_ipv4_mapped_metadata_blocked_when_private_is_enabled() -> None:
    """The local-network opt-in should not open IPv4-mapped cloud metadata endpoints."""
    with pytest.raises(ServerFetchUrlError) as exc_info:
        validate_server_fetch_url("http://[::ffff:100.100.100.200]/", allow_private_networks=True)

    assert exc_info.value.reason == "metadata_address"


@pytest.mark.parametrize(
    "host",
    [
        "168.63.129.16",
        "[::ffff:168.63.129.16]",
        "[2002:a83f:8110::]",
        "[2001:0:4136:e378::57c0:7eef]",
        "[fd00:ec2::23]",
        "[fd20:ce::254]",
        "[fd00:c1::a9fe:a9fe]",
    ],
)
@pytest.mark.parametrize("allow_private_networks", [False, True])
def test_platform_agent_endpoints_are_metadata_addresses(host: str, *, allow_private_networks: bool) -> None:
    """Host agent and credential endpoints are blocked on every port, in every embedded IPv4 form, under both policies."""
    for url in (f"http://{host}/machine?comp=goalstate", f"http://{host}:32526/vmSettings"):
        with pytest.raises(ServerFetchUrlError) as exc_info:
            validate_server_fetch_url(url, allow_private_networks=allow_private_networks)
        assert exc_info.value.reason == "metadata_address"

    with pytest.raises(ServerFetchUrlError) as exc_info:
        validated_connect_addresses(host.strip("[]"), port=80, allow_private_networks=allow_private_networks)
    assert exc_info.value.reason == "metadata_address"


@pytest.mark.parametrize("allow_private_networks", [False, True])
def test_dns_names_resolving_to_a_host_agent_endpoint_are_blocked_at_dial_time(
    monkeypatch: pytest.MonkeyPatch,
    *,
    allow_private_networks: bool,
) -> None:
    """A public hostname that resolves to the Azure host agent must not be dialed."""
    monkeypatch.setattr(
        "mindroom.outbound_http.server_fetch.socket.getaddrinfo",
        lambda *_args, **_kwargs: _addrinfo("168.63.129.16"),
    )

    with pytest.raises(ServerFetchUrlError) as exc_info:
        validated_connect_addresses("wireserver.example", port=80, allow_private_networks=allow_private_networks)

    assert exc_info.value.reason == "metadata_address"


@pytest.mark.parametrize("url", ["http://169.254.1.1/", "http://[fe80::1]/"])
def test_validate_server_fetch_url_keeps_link_local_blocked_when_private_is_enabled(url: str) -> None:
    """The local-network opt-in should not open link-local addresses."""
    with pytest.raises(ServerFetchUrlError) as exc_info:
        validate_server_fetch_url(url, allow_private_networks=True)

    assert exc_info.value.reason == "blocked_address"


def test_validate_server_fetch_url_blocks_metadata_dns_when_private_is_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The local-network opt-in should still reject hostnames resolving to metadata endpoints."""
    monkeypatch.setattr(
        "mindroom.outbound_http.server_fetch.socket.getaddrinfo",
        lambda *_args, **_kwargs: _addrinfo("169.254.169.254"),
    )

    with pytest.raises(ServerFetchUrlError) as exc_info:
        validate_server_fetch_url("https://metadata-by-dns.example/", allow_private_networks=True)

    assert exc_info.value.reason == "metadata_address"


def test_validate_server_fetch_url_blocks_link_local_dns_when_private_is_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The local-network opt-in should still reject hostnames resolving to link-local addresses."""
    monkeypatch.setattr(
        "mindroom.outbound_http.server_fetch.socket.getaddrinfo",
        lambda *_args, **_kwargs: _addrinfo("169.254.1.1"),
    )

    with pytest.raises(ServerFetchUrlError) as exc_info:
        validate_server_fetch_url("https://link-local-by-dns.example/", allow_private_networks=True)

    assert exc_info.value.reason == "blocked_address"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("transport_cls", "request_cls"),
    [(ServerFetchAsyncHTTPTransport, httpx.Request), (ServerFetchAsyncHTTPX2Transport, httpx2.Request)],
)
async def test_transport_rejects_private_request_url_without_network(
    transport_cls: type[ServerFetchAsyncHTTPTransport | ServerFetchAsyncHTTPX2Transport],
    request_cls: type[httpx.Request | httpx2.Request],
) -> None:
    """The HTTPX transport, and the httpx2 one handed to the MCP SDK, deny unsafe request URLs before opening a socket."""
    transport = transport_cls()
    request = request_cls("GET", "http://127.0.0.1/admin")

    with pytest.raises(ServerFetchUrlError) as exc_info:
        await transport.handle_async_request(request)

    assert exc_info.value.reason == "private_address"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("dialed_address", "reason"),
    [("10.0.0.5", "private_address"), ("169.254.1.1", "blocked_address")],
)
async def test_httpx2_transport_rejects_dns_results_that_change_to_internal_addresses(
    monkeypatch: pytest.MonkeyPatch,
    dialed_address: str,
    reason: str,
) -> None:
    """The httpx2 transport validates the address resolved at dial time, not only the request URL."""
    monkeypatch.setattr(
        "mindroom.outbound_http.server_fetch.socket.getaddrinfo",
        lambda *_args, **_kwargs: _addrinfo(dialed_address),
    )

    async with httpx2.AsyncClient(transport=ServerFetchAsyncHTTPX2Transport()) as client:
        with pytest.raises(ServerFetchUrlError) as exc_info:
            await client.get("https://rebinding.example/")

    assert exc_info.value.reason == reason


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("client_cls", "transport_cls"),
    [(httpx.AsyncClient, ServerFetchAsyncHTTPTransport), (httpx2.AsyncClient, ServerFetchAsyncHTTPX2Transport)],
)
async def test_async_transport_resolves_the_dialed_host_off_the_event_loop(
    monkeypatch: pytest.MonkeyPatch,
    client_cls: type[httpx.AsyncClient | httpx2.AsyncClient],
    transport_cls: type[ServerFetchAsyncHTTPTransport | ServerFetchAsyncHTTPX2Transport],
) -> None:
    """A slow DNS lookup for one connection must not stall other work on the event loop."""
    loop = asyncio.get_running_loop()
    lookup_saw_loop_running: list[bool] = []

    def slow_getaddrinfo(*_args: object, **_kwargs: object) -> list[tuple[int, int, int, str, tuple[str, int]]]:
        lookup_saw_loop_running.append(loop_runs_while_blocked(loop))
        raise socket.gaierror

    monkeypatch.setattr("mindroom.outbound_http.server_fetch.socket.getaddrinfo", slow_getaddrinfo)

    async with client_cls(transport=transport_cls()) as client:
        with pytest.raises(ServerFetchUrlError) as exc_info:
            await client.get("https://slow-dns.example/")

    assert exc_info.value.reason == "dns_resolution_failed"
    assert lookup_saw_loop_running == [True]
