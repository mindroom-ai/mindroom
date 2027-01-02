"""Shared Playwright request guard for server-side browser tools."""

from __future__ import annotations

import asyncio
import functools
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING
from urllib.parse import urlsplit, urlunsplit

from mindroom.outbound_http.server_fetch import ServerFetchUrlError, validate_server_fetch_url

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from playwright.async_api import Route, WebSocketRoute

__all__ = [
    "BROWSER_WORKER_BLOCK_SCRIPT",
    "browser_paused_request_blocked",
    "continue_or_abort_browser_fetch",
    "continue_or_abort_browser_websocket",
    "run_browser_dns_lookup",
    "run_browser_tool_url_check",
    "validate_browser_fetch_url",
    "validate_browser_websocket_url",
]

_BROWSER_INTERNAL_SCHEMES = frozenset({"about", "blob", "data"})
_WEBSOCKET_TO_HTTP_SCHEME = {
    "ws": "http",
    "wss": "https",
}
_WS_BLOCKED_CLOSE_CODE = 1008
_WS_BLOCKED_CLOSE_REASON = "Destination blocked"
# Playwright route handlers never see redirect hops, and service or shared workers fetch outside the page's
# request interception. Guarded pages therefore get this script, which mirrors Playwright's own
# ``service_workers="block"`` approach, plus a CDP-level paused request check. The properties stay
# non-configurable so page scripts cannot restore them. Install once, before site scripts run.
BROWSER_WORKER_BLOCK_SCRIPT = """(() => {
  const lock = (target, name, value) => {
    Object.defineProperty(target, name, { value, writable: false, configurable: false });
  };
  if (typeof ServiceWorkerContainer !== "undefined") {
    let container;
    try {
      container = navigator.serviceWorker;
    } catch (error) {
      // Chromium exposes the interface in secure sandboxed frames, but denies access to the container.
      if (globalThis.origin !== "null" || error.name !== "SecurityError") throw error;
    }
    for (const [name, value] of Object.entries({
      register: () => Promise.reject(new DOMException(
        "Service workers are blocked by the desktop browser policy.", "SecurityError")),
      getRegistration: () => Promise.resolve(undefined),
      getRegistrations: () => Promise.resolve([]),
      ready: new Promise(() => {}),
      controller: null,
    })) {
      lock(ServiceWorkerContainer.prototype, name, value);
      if (container) lock(container, name, value);
    }
  }
  if ("SharedWorker" in globalThis) lock(globalThis, "SharedWorker", undefined);
  return true;
})();"""
# A page can open many connections to hostnames whose nameservers never answer. Browser lookups therefore
# run on their own threads, so they cannot exhaust the default executor the rest of the runtime shares, and each
# destination relay holds at most a few of them at once.
_BROWSER_DNS_EXECUTOR = ThreadPoolExecutor(max_workers=16, thread_name_prefix="mindroom-browser-dns")
# Model-requested URLs (open, navigate, desktop open) resolve on separate threads that page traffic cannot occupy.
_BROWSER_TOOL_URL_EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix="mindroom-browser-url")


async def run_browser_dns_lookup[**P, T](function: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs) -> T:
    """Run one blocking page-driven destination lookup on the threads reserved for browser DNS."""
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(_BROWSER_DNS_EXECUTOR, functools.partial(function, *args, **kwargs))


async def run_browser_tool_url_check[**P, T](function: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs) -> T:
    """Run one blocking validation of a model-requested URL on threads pages cannot exhaust."""
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(_BROWSER_TOOL_URL_EXECUTOR, functools.partial(function, *args, **kwargs))


def validate_browser_fetch_url(
    url: str,
    *,
    allow_private_networks: bool = False,
    allow_loopback: bool | None = None,
    resolve_hostnames: bool = True,
) -> str:
    """Validate a browser request URL while allowing non-network browser internals."""
    try:
        scheme = urlsplit(url).scheme.lower()
    except ValueError as exc:
        raise ServerFetchUrlError(reason="invalid_host") from exc
    if scheme in _BROWSER_INTERNAL_SCHEMES:
        return url
    return validate_server_fetch_url(
        url,
        allow_private_networks=allow_private_networks,
        allow_loopback=allow_loopback,
        resolve_hostnames=resolve_hostnames,
    )


def validate_browser_websocket_url(
    url: str,
    *,
    allow_private_networks: bool = False,
    allow_loopback: bool | None = None,
    resolve_hostnames: bool = True,
) -> str:
    """Validate a browser WebSocket URL against server-side destination rules."""
    normalized_url = url.strip()
    try:
        parsed = urlsplit(normalized_url)
    except ValueError as exc:
        raise ServerFetchUrlError(reason="invalid_host") from exc
    http_scheme = _WEBSOCKET_TO_HTTP_SCHEME.get(parsed.scheme.lower())
    if http_scheme is None:
        raise ServerFetchUrlError(reason="unsupported_scheme")
    http_url = urlunsplit((http_scheme, parsed.netloc, parsed.path, parsed.query, parsed.fragment))
    validate_server_fetch_url(
        http_url,
        allow_private_networks=allow_private_networks,
        allow_loopback=allow_loopback,
        resolve_hostnames=resolve_hostnames,
    )
    return normalized_url


async def browser_paused_request_blocked(
    paused: Mapping[str, object],
    *,
    allow_private_networks: bool = False,
    allow_loopback: bool | None = None,
    resolve_hostnames: bool = True,
) -> bool:
    """Return whether one CDP ``Fetch.requestPaused`` event targets a blocked destination.

    Every paused request is checked, not only redirect hops: Chromium restarts cross-origin CORS redirects as a
    new interception without ``redirectedRequestId``, and Playwright continues those without its route guard.
    Missing URLs and unexpected lookup failures fail closed so a paused request is never left hanging.
    """
    request = paused.get("request")
    url = request.get("url") if isinstance(request, dict) else None
    if not isinstance(url, str):
        return True
    try:
        await run_browser_dns_lookup(
            validate_browser_fetch_url,
            url,
            allow_private_networks=allow_private_networks,
            allow_loopback=allow_loopback,
            resolve_hostnames=resolve_hostnames,
        )
    except Exception:
        return True
    return False


async def continue_or_abort_browser_fetch(
    route: Route,
    *,
    allow_private_networks: bool = False,
    allow_loopback: bool | None = None,
    resolve_hostnames: bool = False,
) -> None:
    """Continue public browser fetches and abort unsafe server-side destinations.

    When a destination relay validates every address Chromium dials, callers keep ``resolve_hostnames=False``
    so this first filter checks schemes, address literals, and local or metadata names without stalling on DNS.
    Direct CDP tabs have no destination proxy and pass ``resolve_hostnames=True`` to resolve hostnames off the
    event loop via ``_BROWSER_DNS_EXECUTOR``.
    """
    try:
        if resolve_hostnames:
            await run_browser_dns_lookup(
                validate_browser_fetch_url,
                route.request.url,
                allow_private_networks=allow_private_networks,
                allow_loopback=allow_loopback,
                resolve_hostnames=True,
            )
        else:
            validate_browser_fetch_url(
                route.request.url,
                allow_private_networks=allow_private_networks,
                allow_loopback=allow_loopback,
                resolve_hostnames=False,
            )
    except ServerFetchUrlError:
        await route.abort("blockedbyclient")
        return
    await route.continue_()


async def continue_or_abort_browser_websocket(
    ws_route: WebSocketRoute,
    *,
    allow_private_networks: bool = False,
    allow_loopback: bool | None = None,
    resolve_hostnames: bool = True,
) -> None:
    """Close blocked browser WebSocket routes and connect allowed ones to their upstream server."""
    try:
        if resolve_hostnames:
            await run_browser_dns_lookup(
                validate_browser_websocket_url,
                ws_route.url,
                allow_private_networks=allow_private_networks,
                allow_loopback=allow_loopback,
                resolve_hostnames=True,
            )
        else:
            validate_browser_websocket_url(
                ws_route.url,
                allow_private_networks=allow_private_networks,
                allow_loopback=allow_loopback,
                resolve_hostnames=False,
            )
    except ServerFetchUrlError:
        await ws_route.close(code=_WS_BLOCKED_CLOSE_CODE, reason=_WS_BLOCKED_CLOSE_REASON)
        return
    ws_route.connect_to_server()
