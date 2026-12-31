"""The guarded public URL fetch that core tools and plugins share."""

from __future__ import annotations

import asyncio
import socket
import threading
import time

import httpcore
import httpx
import pytest

from mindroom.outbound_http import public_fetch
from mindroom.outbound_http.public_fetch import (
    PublicFetchError,
    PublicFetchResult,
    fetch_public_url,
    fetch_public_url_sync,
)
from tests.public_fetch_helpers import PUBLIC_ADDRESS, public_dns, serve

_PROXY_HOST = "10.0.0.10"


def _page(status: int, body: bytes = b"", headers: dict[str, str] | None = None) -> httpx.Response:
    """A response whose body streams like one off the network, so the fetch reads it raw."""
    return httpx.Response(status, headers=headers, stream=httpx.ByteStream(body))


async def _refusal(url: str, *, max_bytes: int = 1024) -> PublicFetchError:
    with pytest.raises(PublicFetchError) as exc_info:
        await fetch_public_url(url, max_bytes=max_bytes)
    return exc_info.value


@pytest.mark.asyncio
async def test_a_fetch_follows_public_redirects_and_returns_the_final_page(monkeypatch: pytest.MonkeyPatch) -> None:
    """Relative and cross-host redirects are followed, and the result names the page they ended on."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/start":
            return httpx.Response(302, headers={"Location": "/moved"})
        if request.url.path == "/moved":
            return httpx.Response(301, headers={"Location": "https://www.example.com/final"})
        return _page(200, b"<p>page</p>", {"Content-Type": "text/html; charset=utf-8"})

    requests = serve(monkeypatch, handler)

    result = await fetch_public_url(" https://example.com/start ", max_bytes=1024)

    assert result == PublicFetchResult(
        url="https://www.example.com/final",
        content_type="text/html; charset=utf-8",
        content=b"<p>page</p>",
    )
    assert [str(request.url) for request in requests] == [
        "https://example.com/start",
        "https://example.com/moved",
        "https://www.example.com/final",
    ]
    assert [request.headers["accept-encoding"] for request in requests] == ["identity"] * 3


@pytest.mark.asyncio
async def test_a_fetch_sends_the_given_user_agent_on_every_hop(monkeypatch: pytest.MonkeyPatch) -> None:
    """A caller can name itself to the server, while the body is still requested unencoded."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/start":
            return httpx.Response(302, headers={"Location": "/final"})
        return _page(200, b"page")

    requests = serve(monkeypatch, handler)

    await fetch_public_url("https://example.com/start", max_bytes=1024, user_agent="feed-reader/1.0")

    assert [request.headers["user-agent"] for request in requests] == ["feed-reader/1.0"] * 2
    assert [request.headers["accept-encoding"] for request in requests] == ["identity"] * 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1/admin",
        "http://10.0.0.1/",
        "http://169.254.169.254/latest/meta-data",
        "http://[::1]/",
        "http://localhost/",
        "file:///etc/passwd",
        "ftp://example.com/file",
        "http://[::1",
        "http://xn--/",
        "http://xn--zz.example/",
    ],
)
async def test_a_url_that_is_not_public_http_is_refused_before_any_request(
    monkeypatch: pytest.MonkeyPatch,
    url: str,
) -> None:
    """Loopback, private, link-local, local names, other schemes, and malformed URLs never reach the network."""
    requests = serve(monkeypatch, lambda _request: _page(200, b"secret"))

    error = await _refusal(url)

    assert error.code == "url_not_allowed"
    assert requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("location", "reason"),
    [("http://127.0.0.1/admin", "private_address"), ("http://xn--zz.example/", "invalid_url")],
)
async def test_a_redirect_to_a_url_that_is_not_public_http_is_refused_before_it_is_followed(
    monkeypatch: pytest.MonkeyPatch,
    location: str,
    reason: str,
) -> None:
    """A public page can hand the fetch neither to a loopback service nor to a host that is not a valid name."""
    requests = serve(monkeypatch, lambda _request: httpx.Response(302, headers={"Location": location}))

    error = await _refusal("https://example.com/redirect")

    assert error.code == "url_not_allowed"
    assert reason in str(error)
    assert [str(request.url) for request in requests] == ["https://example.com/redirect"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("url", "requested"),
    [
        ("https://user:secret@example.com/", []),
        ("https://example.com/redirect", ["https://example.com/redirect"]),
    ],
)
async def test_credentials_in_a_url_or_a_redirect_are_refused(
    monkeypatch: pytest.MonkeyPatch,
    url: str,
    requested: list[str],
) -> None:
    """A fetch sends no credentials, so a URL carrying them is refused instead of sent."""
    requests = serve(
        monkeypatch,
        lambda _request: httpx.Response(302, headers={"Location": "https://user:secret@example.com/next"}),
    )

    error = await _refusal(url)

    assert error.code == "url_not_allowed"
    assert [str(request.url) for request in requests] == requested


@pytest.mark.asyncio
@pytest.mark.parametrize("encoding", ["gzip", "br", "identity, gzip", "unknown"])
async def test_a_body_with_a_content_encoding_is_refused(monkeypatch: pytest.MonkeyPatch, encoding: str) -> None:
    """Only identity bodies come back, so no caller receives bytes it would have to decode."""
    serve(monkeypatch, lambda _request: _page(200, b"x", {"Content-Encoding": encoding}))

    error = await _refusal("https://example.com/")

    assert error.code == "content_encoding"


@pytest.mark.asyncio
@pytest.mark.parametrize("encoding", ["identity", "Identity, identity"])
async def test_an_identity_body_is_returned(monkeypatch: pytest.MonkeyPatch, encoding: str) -> None:
    """An explicit identity coding is the plain body."""
    serve(monkeypatch, lambda _request: _page(200, b"plain", {"Content-Encoding": encoding}))

    result = await fetch_public_url("https://example.com/", max_bytes=1024)

    assert result.content == b"plain"


@pytest.mark.asyncio
async def test_a_body_within_the_limit_is_returned_and_a_larger_one_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The byte limit is inclusive and bounds the raw body."""
    bodies = {"/five": b"12345", "/six": b"123456"}
    serve(monkeypatch, lambda request: _page(200, bodies[request.url.path]))

    assert (await fetch_public_url("https://example.com/five", max_bytes=5)).content == b"12345"
    error = await _refusal("https://example.com/six", max_bytes=5)

    assert error.code == "too_large"


@pytest.mark.asyncio
@pytest.mark.parametrize(("redirects", "succeeds"), [(10, True), (11, False)])
async def test_ten_redirects_are_followed_and_an_eleventh_is_refused(
    monkeypatch: pytest.MonkeyPatch,
    redirects: int,
    succeeds: bool,
) -> None:
    """A redirect chain stops after ten hops without sending a twelfth request."""

    def handler(request: httpx.Request) -> httpx.Response:
        hop = int(request.url.path.removeprefix("/hop-"))
        if hop < redirects:
            return httpx.Response(302, headers={"Location": f"/hop-{hop + 1}"})
        return _page(200, b"end")

    requests = serve(monkeypatch, handler)

    if succeeds:
        assert (await fetch_public_url("https://example.com/hop-0", max_bytes=1024)).content == b"end"
    else:
        assert (await _refusal("https://example.com/hop-0")).code == "too_many_redirects"
    assert len(requests) == 11


@pytest.mark.asyncio
async def test_an_error_status_is_refused_with_its_status_code(monkeypatch: pytest.MonkeyPatch) -> None:
    """A page the server does not serve is a failure the caller can tell apart by status."""
    serve(monkeypatch, lambda _request: _page(404, b"missing"))

    error = await _refusal("https://example.com/missing")

    assert (error.code, error.status_code) == ("http_status", 404)


@pytest.mark.asyncio
async def test_a_hostname_that_does_not_resolve_is_a_request_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed lookup is a network failure the caller may retry, not a refused URL."""

    def fail(*_args: object, **_kwargs: object) -> object:
        raise socket.gaierror(socket.EAI_AGAIN, "Temporary failure in name resolution")

    monkeypatch.setattr(socket, "getaddrinfo", fail)

    error = await _refusal("https://unresolvable.example/")

    assert error.code == "request_failed"
    assert "dns_resolution_failed" in str(error)


@pytest.mark.asyncio
async def test_a_connection_failure_is_a_request_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """Network errors keep their own code, apart from refusals."""

    def refuse_connection(request: httpx.Request) -> httpx.Response:
        msg = "connection refused"
        raise httpx.ConnectError(msg, request=request)

    serve(monkeypatch, refuse_connection)

    error = await _refusal("https://example.com/")

    assert error.code == "request_failed"


class _TrickleStream(httpcore.AsyncMockStream):
    """A server that sends `prefix` at once, then one more byte every 20 ms for as long as it is read."""

    def __init__(self, prefix: bytes) -> None:
        super().__init__([])
        self._prefix = prefix

    async def read(self, max_bytes: int, timeout: float | None = None) -> bytes:  # noqa: ASYNC109
        del max_bytes, timeout
        if self._prefix:
            prefix, self._prefix = self._prefix, b""
            return prefix
        await asyncio.sleep(0.02)
        return b"x"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "prefix",
    [b"HTTP/1.1 200 OK\r\nX-Slow: ", b"HTTP/1.1 200 OK\r\nContent-Length: 100000\r\n\r\n"],
    ids=["headers", "body"],
)
async def test_a_server_that_trickles_bytes_fails_at_the_deadline(
    monkeypatch: pytest.MonkeyPatch,
    prefix: bytes,
) -> None:
    """One deadline bounds the whole fetch, however steadily a slow server keeps sending."""
    monkeypatch.setattr(public_fetch, "_DEADLINE_SECONDS", 0.3)
    public_dns(monkeypatch)

    async def connect(_backend: httpcore.AnyIOBackend, *_args: object, **_kwargs: object) -> _TrickleStream:
        return _TrickleStream(prefix)

    monkeypatch.setattr(httpcore.AnyIOBackend, "connect_tcp", connect)
    started = time.monotonic()

    error = await _refusal("http://slow.example/", max_bytes=1_000_000)

    assert error.code == "timeout"
    assert time.monotonic() - started < 2


@pytest.mark.asyncio
async def test_a_page_read_in_time_is_returned_when_closing_the_connection_outlasts_the_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The deadline bounds the request, so a page read before it is returned however long closing the client takes."""
    monkeypatch.setattr(public_fetch, "_DEADLINE_SECONDS", 0.2)
    serve(monkeypatch, lambda _request: _page(200, b"page"))

    async def close_slowly(_transport: httpx.AsyncHTTPTransport, *_exc_info: object) -> None:
        await asyncio.sleep(0.5)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "__aexit__", close_slowly)

    result = await fetch_public_url("https://example.com/", max_bytes=1024)

    assert result.content == b"page"


@pytest.mark.asyncio
async def test_a_host_whose_first_address_never_answers_is_reached_at_its_next(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each address gets its own connect timeout, so a dead first address leaves the deadline for the next one."""
    monkeypatch.setattr(public_fetch, "_DEADLINE_SECONDS", 1.0)
    monkeypatch.setattr(public_fetch, "CONNECT_TIMEOUT_SECONDS", 0.1)
    dead, live = "93.184.216.34", "93.184.216.35"

    public_dns(monkeypatch, (dead, live))
    attempts: list[str] = []

    async def connect(
        _backend: httpcore.AnyIOBackend,
        host: str,
        _port: int,
        timeout: float | None = None,  # noqa: ASYNC109
        **_kwargs: object,
    ) -> httpcore.AsyncMockStream:
        attempts.append(host)
        if host == dead:
            # The real backend gives up on a silent address only when the connect timeout it was handed runs out.
            if timeout is None:
                await asyncio.Event().wait()
            await asyncio.sleep(timeout)
            msg = "connect timed out"
            raise httpcore.ConnectTimeout(msg)
        return httpcore.AsyncMockStream([b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\n\r\npage"])

    monkeypatch.setattr(httpcore.AnyIOBackend, "connect_tcp", connect)

    result = await fetch_public_url("http://two-addresses.example/", max_bytes=1024)

    assert result.content == b"page"
    assert attempts == [dead, live]


def test_a_synchronous_fetch_returns_at_the_deadline_while_a_lookup_hangs(monkeypatch: pytest.MonkeyPatch) -> None:
    """A hostname lookup that outlives the deadline does not hold a synchronous caller."""
    monkeypatch.setattr(public_fetch, "_DEADLINE_SECONDS", 0.3)
    released = threading.Event()

    def hang(*_args: object, **_kwargs: object) -> object:
        released.wait(10)
        raise socket.gaierror(socket.EAI_NONAME, "lookup released")

    monkeypatch.setattr(socket, "getaddrinfo", hang)
    started = time.monotonic()
    try:
        with pytest.raises(PublicFetchError) as exc_info:
            fetch_public_url_sync("https://hanging-lookup.example/", max_bytes=1024)
        elapsed = time.monotonic() - started
    finally:
        released.set()

    assert exc_info.value.code == "timeout"
    assert elapsed < 2


class _RecordingStream(httpcore.AsyncMockStream):
    def __init__(self, responses: list[bytes]) -> None:
        super().__init__(responses)
        self.written = bytearray()

    async def write(self, buffer: bytes, timeout: float | None = None) -> None:  # noqa: ASYNC109
        del timeout
        self.written.extend(buffer)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("use_env_proxy", "no_proxy", "url", "direct_host"),
    [
        (False, "", "http://media.example/page", PUBLIC_ADDRESS),
        (True, "", "http://media.example/page", None),
        (True, "*.example.com", "http://files.example.com/page", PUBLIC_ADDRESS),
        (True, "*.example.com", "http://example.com/page", None),
        (True, "fd00::/8", "http://media.example/page", None),
        (True, "2606:4700::/32", "http://[2606:4700::1111]/page", "2606:4700::1111"),
    ],
    ids=["direct", "proxy", "wildcard-subdomain", "wildcard-apex", "unrelated-ipv6-cidr", "matching-ipv6-cidr"],
)
async def test_environment_proxy_routing_is_applied_to_each_hop(
    monkeypatch: pytest.MonkeyPatch,
    use_env_proxy: bool,
    no_proxy: str,
    url: str,
    direct_host: str | None,
) -> None:
    """The opt-in enables proxy routing, and a redirect still honors wildcard and CIDR bypasses."""
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.lower(), raising=False)
    monkeypatch.delenv("REQUEST_METHOD", raising=False)
    monkeypatch.setenv("HTTP_PROXY", f"http://{_PROXY_HOST}:3128")
    if no_proxy:
        monkeypatch.setenv("NO_PROXY", no_proxy)
    public_dns(monkeypatch)
    streams: list[tuple[tuple[str, int], _RecordingStream]] = []
    start = "http://start.test/start" if no_proxy else url

    async def connect(_backend: httpcore.AnyIOBackend, host: str, port: int, **_kwargs: object) -> _RecordingStream:
        response = (
            f"HTTP/1.1 302 Found\r\nLocation: {url}\r\nContent-Length: 0\r\n\r\n".encode()
            if no_proxy and not streams
            else b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\n\r\npage"
        )
        stream = _RecordingStream([response])
        streams.append(((host, port), stream))
        return stream

    monkeypatch.setattr(httpcore.AnyIOBackend, "connect_tcp", connect)

    result = await fetch_public_url(start, max_bytes=1024, use_env_proxy=use_env_proxy)

    assert result.content == b"page"
    proxy_address = (_PROXY_HOST, 3128)
    dialed = [proxy_address] if no_proxy else []
    dialed.append((direct_host, 80) if direct_host is not None else proxy_address)
    assert [address for address, _stream in streams] == dialed
    target = "/page" if direct_host is not None else url
    assert streams[-1][1].written.startswith(f"GET {target} HTTP/1.1\r\n".encode())
