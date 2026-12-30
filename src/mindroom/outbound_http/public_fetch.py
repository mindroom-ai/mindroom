"""Fetch one public HTTP(S) URL under MindRoom's server-side fetch rules, for core tools and plugins."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import httpx
import idna

from mindroom.bounded_bytes import ByteLimitExceededError, collect_bounded_bytes
from mindroom.outbound_http.server_fetch import (
    ServerFetchAsyncHTTPTransport,
    ServerFetchUrlError,
    validate_server_fetch_url,
)

if TYPE_CHECKING:
    import ssl
    from collections.abc import Callable, Coroutine

__all__ = [
    "CONNECT_TIMEOUT_SECONDS",
    "PublicFetchError",
    "PublicFetchResult",
    "fetch_public_url",
    "fetch_public_url_sync",
    "fetch_public_url_with_tls_context",
    "run_fetch_sync",
]

type _PublicFetchErrorCode = Literal[
    "url_not_allowed",
    "timeout",
    "too_many_redirects",
    "too_large",
    "content_encoding",
    "http_status",
    "request_failed",
]

# One deadline covers the whole request: every redirect hop, its connection, and the body, but not closing the client.
_DEADLINE_SECONDS = 30.0
# Each address a hostname resolves to gets this long to connect, so a silent one leaves time to try the next.
CONNECT_TIMEOUT_SECONDS = 10.0
_MAX_REDIRECTS = 10


@dataclass(frozen=True)
class PublicFetchResult:
    """The body of a fetched page or file, with the URL its redirects ended on and its declared Content-Type."""

    url: str
    content_type: str | None
    content: bytes


class PublicFetchError(ValueError):
    """A public fetch failed; `code` names why, and the message explains it without repeating the URL."""

    def __init__(self, message: str, *, code: _PublicFetchErrorCode, status_code: int | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code


class _ProxyTransport(httpx.AsyncHTTPTransport):
    """Refuse each destination before the proxy, which resolves the hostname itself, receives it."""

    def __init__(self, proxy: str, ssl_context: ssl.SSLContext | None) -> None:
        proxy_url = httpx.URL(proxy)
        proxy_context = ssl_context if proxy_url.scheme == "https" else None
        super().__init__(proxy=httpx.Proxy(proxy_url, ssl_context=proxy_context), verify=ssl_context or True)

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        """Check every hop, redirects included, against the resolved addresses."""
        await asyncio.to_thread(validate_server_fetch_url, str(request.url))
        return await super().handle_async_request(request)


class _ProxyRoutingTransport(httpx.AsyncBaseTransport):
    """Use the model clients' httpx2 proxy matcher, while keeping both routes guarded."""

    def __init__(self, direct: httpx.AsyncBaseTransport, ssl_context: ssl.SSLContext | None) -> None:
        # Keep httpx2 out of the built-in tool and sandbox runner import graphs.
        from httpx2 import _utils as httpx2_utils  # noqa: PLC0415

        self._direct = direct
        mounts = {
            httpx2_utils.URLPattern(pattern): None if proxy is None else _ProxyTransport(proxy, ssl_context)
            for pattern, proxy in httpx2_utils.get_environment_proxies().items()
        }
        self._mounts = dict(sorted(mounts.items()))

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        """Select the most specific route for this hop, including any NO_PROXY bypass."""
        import httpx2  # noqa: PLC0415 - Proxy routing is opt-in.

        try:
            url = httpx2.URL(str(request.url))
        except httpx2.InvalidURL:
            raise ServerFetchUrlError(reason="invalid_url") from None
        proxy = next((proxy for pattern, proxy in self._mounts.items() if pattern.matches(url)), None)
        return await (proxy or self._direct).handle_async_request(request)

    async def aclose(self) -> None:
        """Close the direct and proxy connection pools."""
        await self._direct.aclose()
        for proxy in self._mounts.values():
            if proxy is not None:
                await proxy.aclose()


async def _read_final_response(response: httpx.Response, max_bytes: int) -> PublicFetchResult:
    if not response.is_success:
        msg = f"The server answered with HTTP status {response.status_code}."
        raise PublicFetchError(msg, code="http_status", status_code=response.status_code)
    codings = response.headers.get_list("content-encoding", split_commas=True)
    if any(coding.lower() not in {"", "identity"} for coding in codings):
        msg = "The response must use identity content encoding."
        raise PublicFetchError(msg, code="content_encoding")
    try:
        content = await collect_bounded_bytes(response.aiter_raw(), max_bytes=max_bytes)
    except ByteLimitExceededError:
        msg = f"The response exceeds the {max_bytes}-byte limit."
        raise PublicFetchError(msg, code="too_large") from None
    return PublicFetchResult(url=str(response.url), content_type=response.headers.get("content-type"), content=content)


async def _fetch(
    url: str,
    max_bytes: int,
    use_env_proxy: bool,
    user_agent: str | None,
    ssl_context: ssl.SSLContext | None,
) -> PublicFetchResult:
    headers = {"Accept-Encoding": "identity"}
    if user_agent is not None:
        headers["User-Agent"] = user_agent
    direct = ServerFetchAsyncHTTPTransport(verify=ssl_context or True)
    async with (
        httpx.AsyncClient(
            transport=_ProxyRoutingTransport(direct, ssl_context) if use_env_proxy else direct,
            headers=headers,
            timeout=httpx.Timeout(None, connect=CONNECT_TIMEOUT_SECONDS),
        ) as client,
        asyncio.timeout(_DEADLINE_SECONDS),
    ):
        request = client.build_request("GET", url.strip())
        for _hop in range(_MAX_REDIRECTS + 1):
            if request.url.userinfo:
                raise ServerFetchUrlError(reason="credentials_in_url")
            response = await client.send(request, stream=True)
            try:
                if response.next_request is None:
                    return await _read_final_response(response, max_bytes)
                # A redirect is left unread; its body could be endless.
                request = response.next_request
            finally:
                await response.aclose()
    msg = f"The fetch stopped after {_MAX_REDIRECTS} redirects."
    raise PublicFetchError(msg, code="too_many_redirects")


async def fetch_public_url(
    url: str,
    *,
    max_bytes: int,
    use_env_proxy: bool = False,
    user_agent: str | None = None,
) -> PublicFetchResult:
    """Fetch a public HTTP(S) URL with GET, following up to ten redirects, within one 30-second deadline.

    Every hop must be a public address: loopback, private, link-local, and metadata targets are refused, including
    an address the hostname resolves to when the connection is made.
    The fetch sends no credentials, refuses a URL that carries them, and returns only an identity-encoded body of at
    most `max_bytes` bytes from a 2xx response.
    With `use_env_proxy`, a hop goes through the proxy that `HTTP_PROXY`, `HTTPS_PROXY`, or `ALL_PROXY` names, unless
    `NO_PROXY` excludes it; that proxy resolves the hostname again itself, so it must refuse private addresses too.
    `user_agent` replaces HTTPX's `User-Agent` header on every hop.
    Every failure raises `PublicFetchError`.
    """
    return await fetch_public_url_with_tls_context(
        url,
        max_bytes=max_bytes,
        ssl_context_factory=None,
        use_env_proxy=use_env_proxy,
        user_agent=user_agent,
    )


async def fetch_public_url_with_tls_context(
    url: str,
    *,
    max_bytes: int,
    ssl_context_factory: Callable[[], ssl.SSLContext] | None,
    use_env_proxy: bool = False,
    user_agent: str | None = None,
) -> PublicFetchResult:
    """Apply the public-fetch rules with optional custom TLS trust for the destination and any HTTPS proxy."""
    try:
        ssl_context = ssl_context_factory() if ssl_context_factory is not None else None
        return await _fetch(url, max_bytes, use_env_proxy, user_agent, ssl_context)
    except TimeoutError:
        msg = f"The fetch did not finish within {_DEADLINE_SECONDS:g} seconds."
        raise PublicFetchError(msg, code="timeout") from None
    except ServerFetchUrlError as error:
        if error.reason == "dns_resolution_failed":
            # A failed lookup is a network failure the caller may retry, not a refused URL.
            msg = "The request failed (dns_resolution_failed)."
            raise PublicFetchError(msg, code="request_failed") from None
        msg = f"The URL is not allowed for a public fetch ({error.reason})."
        raise PublicFetchError(msg, code="url_not_allowed") from None
    except (httpx.InvalidURL, idna.IDNAError):
        msg = "The URL is not allowed for a public fetch (invalid_url)."
        raise PublicFetchError(msg, code="url_not_allowed") from None
    except (httpx.HTTPError, OSError) as error:
        msg = f"The request failed ({error.__class__.__name__})."
        raise PublicFetchError(msg, code="request_failed") from None


def run_fetch_sync[T](fetch: Coroutine[object, object, T]) -> T:
    """Run an async fetch from synchronous code, such as a synchronous tool, never from an event loop's thread."""
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(fetch)
    finally:
        # Unlike `asyncio.run`, closing the loop does not wait for its executor, so a hostname lookup still running
        # past the deadline finishes on its own instead of holding the caller.
        loop.run_until_complete(loop.shutdown_asyncgens())
        loop.close()


def fetch_public_url_sync(
    url: str,
    *,
    max_bytes: int,
    use_env_proxy: bool = False,
    user_agent: str | None = None,
) -> PublicFetchResult:
    """Run `fetch_public_url` from synchronous code, such as a synchronous tool, never from an event loop's thread."""
    return run_fetch_sync(
        fetch_public_url(url, max_bytes=max_bytes, use_env_proxy=use_env_proxy, user_agent=user_agent),
    )
