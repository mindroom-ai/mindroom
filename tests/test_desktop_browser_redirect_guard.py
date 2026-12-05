"""Redirect-hop, worker, and readback guards for agent-owned desktop browser tabs in cdp and extension modes."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, Mock

import pytest

from mindroom.browser import fetch_guard
from mindroom.browser.fetch_guard import BROWSER_WORKER_BLOCK_SCRIPT, browser_paused_request_blocked
from mindroom.desktop.browser_contract import PlaywrightBrowserError
from mindroom.desktop.local_browser import _LocalPlaywrightDesktopBrowser
from mindroom.desktop.local_browser_runtime import install_browser_page_guards
from tests.desktop_extension_sim import extension_e2e_harness, wait_for_condition
from tests.test_desktop_local_browser import _launch_cdp_chromium, _patch_fake_dns, _probe_page_fetch

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from playwright.async_api import Page


_PUBLIC_HOST = "public-redirect.example.test"
_REDIRECT_CODES = (301, 302, 307, 308)
_PRIVATE_TITLE = "Private page"
_SERVICE_WORKER_JS = """
self.addEventListener("install", (event) => {
  event.waitUntil(fetch("http://127.0.0.1:PORT/secret?from-sw", {mode: "no-cors"}).catch(() => null));
  self.skipWaiting();
});
self.addEventListener("activate", (event) => event.waitUntil(self.clients.claim()));
self.addEventListener("fetch", (event) => {
  if (new URL(event.request.url).pathname === "/probe") event.respondWith(new Response("from-sw"));
});
"""
_OWNED_WORKER_STATE_JS = """async () => {
  let registered = "resolved";
  try { await navigator.serviceWorker.register("/sw.js"); } catch (err) { registered = err.name; }
  return {
    registered,
    registrations: (await navigator.serviceWorker.getRegistrations()).length,
    controlled: navigator.serviceWorker.controller !== null,
    sharedWorker: typeof SharedWorker,
    probe: await (await fetch("/probe")).text(),
  };
}"""


def _make_redirect_handler(hits: list[str]) -> Callable[[asyncio.StreamReader, asyncio.StreamWriter], Any]:
    """Serve ``/r<code>`` redirects to this server's loopback ``/secret`` while recording every request path."""

    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            raw = await reader.readuntil(b"\r\n\r\n")
        except (asyncio.IncompleteReadError, OSError):
            writer.close()
            return
        lines = raw.decode("latin1").split("\r\n")
        path = lines[0].split(" ")[1]
        host = next((line.split(":", 1)[1].strip() for line in lines[1:] if line.lower().startswith("host:")), "")
        port = host.rsplit(":", 1)[-1]
        hits.append(path)
        route = path.split("?", 1)[0]
        status, extra, content_type, body = "200 OK", "", "text/html", f"<title>Public page</title>{route}"
        if (code := route.removeprefix("/r")).isdigit():
            status, extra, body = f"{code} Redirect", f"Location: http://127.0.0.1:{port}/secret\r\n", ""
        elif route == "/secret":
            body = f"<title>{_PRIVATE_TITLE}</title>secret"
        elif route == "/sw.js":
            content_type, body = "application/javascript", _SERVICE_WORKER_JS.replace("PORT", port)
        elif route == "/probe":
            content_type, body = "text/plain", "from-network"
        payload = body.encode()
        writer.write(
            (
                f"HTTP/1.1 {status}\r\n{extra}"
                "Access-Control-Allow-Origin: *\r\nCache-Control: no-store\r\n"
                f"Content-Type: {content_type}\r\nContent-Length: {len(payload)}\r\nConnection: close\r\n\r\n"
            ).encode()
            + payload,
        )
        with suppress(OSError):
            await writer.drain()
        writer.close()

    return handle


def _secret_hits(hits: list[str]) -> list[str]:
    return [hit for hit in hits if hit.startswith("/secret")]


_PROBE_XHR_JS = """(url) => new Promise((resolve) => {
  const xhr = new XMLHttpRequest();
  xhr.open("GET", url);
  xhr.onload = () => resolve("ok:" + xhr.status);
  xhr.onerror = () => resolve("blocked");
  xhr.send();
})"""
_POPUP_WORKER_STATE_JS = """async () => {
  let registered = "resolved";
  try { await navigator.serviceWorker.register("/sw.js"); } catch (err) { registered = err.name; }
  return {registered, sharedWorker: typeof SharedWorker};
}"""

_RESTORE_WORKERS_JS = """() => {
  const result = [];
  try {
    Object.defineProperty(ServiceWorkerContainer.prototype, "register", { value: () => Promise.resolve() });
    result.push("redefined");
  } catch {
    result.push("locked");
  }
  globalThis.SharedWorker = function SharedWorker() {};
  result.push(typeof SharedWorker);
  return result;
}"""


def _chromium_args(*extra: str) -> tuple[str, ...]:
    # No proxy, so a host HTTP(S)_PROXY cannot intercept the mapped test hostname.
    return ("--no-proxy-server", f"--host-resolver-rules=MAP {_PUBLIC_HOST} 127.0.0.1", *extra)


async def _wait_for_user_tab(provider: _LocalPlaywrightDesktopBrowser) -> tuple[str, Page]:
    """Return the user-attached tab once its initial ``/user`` navigation has committed."""

    def user_tabs() -> list[tuple[str, Page]]:
        return [(target_id, tab.page) for target_id, tab in provider.registry.tabs.items() if "/user" in tab.page.url]

    await wait_for_condition(lambda: bool(user_tabs()))
    return user_tabs()[0]


async def _redirect_outcomes(provider: _LocalPlaywrightDesktopBrowser, public: str, code: int) -> list[str]:
    """Follow one redirect through open, navigate, and an in-page fetch, returning a short outcome per path."""
    redirect_url = f"{public}/r{code}"
    outcomes: list[str] = []
    try:
        opened = await provider.execute("open", {"targetUrl": redirect_url})
        outcomes.append(f"open:{opened.payload['title']}")
    except PlaywrightBrowserError as exc:
        outcomes.append("open:leaked" if _PRIVATE_TITLE in str(exc) else "open:blocked")
    start = await provider.execute("open", {"targetUrl": f"{public}/page"})
    target_id = str(start.payload["targetId"])
    page = provider.registry.tabs[target_id].page
    # Same-origin requests that redirect cross-origin restart as CORS requests in Chromium.
    fetched = await _probe_page_fetch(page, redirect_url)
    outcomes.append("fetch:blocked" if fetched.startswith("blocked:") else f"fetch:{fetched[:6]}")
    outcomes.append(f"xhr:{await page.evaluate(_PROBE_XHR_JS, redirect_url)}")
    try:
        navigated = await provider.execute("navigate", {"targetId": target_id, "targetUrl": redirect_url})
        outcomes.append(f"navigate:{navigated.payload['title']}")
    except PlaywrightBrowserError as exc:
        outcomes.append("navigate:leaked" if _PRIVATE_TITLE in str(exc) else "navigate:blocked")
    return outcomes


@pytest.mark.asyncio
async def test_paused_request_check_blocks_disallowed_destinations_and_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every paused request is checked, missing URLs and failed checks block, and the loopback opt-in is honored."""
    loopback_hop = {"redirectedRequestId": "job-1.0", "request": {"url": "http://127.0.0.1:9/secret"}}
    assert await browser_paused_request_blocked(loopback_hop) is True
    assert await browser_paused_request_blocked(loopback_hop, allow_loopback=True) is False
    # Chromium restarts cross-origin CORS redirects as a new interception without ``redirectedRequestId``.
    assert await browser_paused_request_blocked({"request": {"url": "http://127.0.0.1:9/secret"}}) is True
    assert await browser_paused_request_blocked({"redirectedRequestId": "job-1.0"}) is True
    public_hop = {"request": {"url": "http://93.184.216.34/page"}}
    assert await browser_paused_request_blocked(public_hop) is False

    def broken_check(*_args: object, **_kwargs: object) -> str:
        msg = "executor shut down"
        raise RuntimeError(msg)

    monkeypatch.setattr(fetch_guard, "validate_browser_fetch_url", broken_check)
    assert await browser_paused_request_blocked(public_hop) is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("intercept_redirects", "fail_on", "detached"),
    [
        (False, None, True),
        (True, None, False),
        (True, "Fetch.enable", True),
        (False, "Network.setBypassServiceWorker", True),
    ],
)
async def test_page_guard_cdp_session_is_detached_unless_it_intercepts(
    *,
    intercept_redirects: bool,
    fail_on: str | None,
    detached: bool,
) -> None:
    """The extra page session lives only while it intercepts requests, and a failed setup never leaks it."""

    async def send(method: str, _params: object = None) -> dict[str, Any]:
        if method == fail_on:
            msg = f"{method} failed"
            raise RuntimeError(msg)
        return {}

    session = Mock(send=AsyncMock(side_effect=send), detach=AsyncMock(), on=Mock())
    frame = Mock(evaluate=AsyncMock())
    main_frame = Mock(evaluate=AsyncMock())
    page = Mock(
        main_frame=main_frame,
        route=AsyncMock(),
        route_web_socket=AsyncMock(),
        add_init_script=AsyncMock(),
        frames=[main_frame, frame],
        context=Mock(new_cdp_session=AsyncMock(return_value=session)),
    )
    if fail_on is None:
        await install_browser_page_guards(page, intercept_redirects=intercept_redirects)
    else:
        with pytest.raises(RuntimeError, match="failed"):
            await install_browser_page_guards(page, intercept_redirects=intercept_redirects)
    assert session.detach.await_count == int(detached)
    # The main frame is reached through the page session; child frames through Playwright.
    main_frame.evaluate.assert_not_awaited()
    if fail_on is None:
        frame.evaluate.assert_awaited_once()
        session.send.assert_any_await("Runtime.evaluate", {"expression": BROWSER_WORKER_BLOCK_SCRIPT})
    else:
        # Request checks are armed before the bounded document pass, so a failed setup never reaches it.
        frame.evaluate.assert_not_awaited()
    if intercept_redirects and fail_on is None:
        session.send.assert_any_await("Network.enable", {"maxTotalBufferSize": 0, "maxResourceBufferSize": 0})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "final_url", "allow_loopback", "blanked"),
    [
        ("cdp", "http://127.0.0.1:9/secret", False, True),
        ("cdp", "http://127.0.0.1:9/secret", True, False),
        ("cdp", "http://93.184.216.34/page", False, False),
        ("cdp", "chrome-error://chromewebdata/", False, False),
        ("profile", "http://127.0.0.1:9/secret", False, False),
    ],
)
async def test_reject_redirected_url_blanks_only_blocked_cdp_destinations(
    tmp_path: Path,
    mode: str,
    final_url: str,
    allow_loopback: bool,
    blanked: bool,
) -> None:
    """Readback blanks a blocked final URL in cdp mode, honors the opt-in, and leaves profile mode unchanged."""
    provider = _LocalPlaywrightDesktopBrowser(
        mode=mode,  # type: ignore[arg-type]
        output_dir=tmp_path,
        cdp_url="http://127.0.0.1:9222" if mode == "cdp" else None,
        allow_loopback=allow_loopback,
        headless=True,
    )
    page = SimpleNamespace(url=final_url, goto=AsyncMock())
    if blanked:
        with pytest.raises(PlaywrightBrowserError, match="redirected to a destination blocked"):
            await provider.reject_redirected_url(page, "http://93.184.216.34/start")  # type: ignore[arg-type]
        page.goto.assert_awaited_once_with("about:blank")
    else:
        await provider.reject_redirected_url(page, "http://93.184.216.34/start")  # type: ignore[arg-type]
        page.goto.assert_not_awaited()
    # A final URL equal to the already validated request is never rechecked.
    await provider.reject_redirected_url(page, final_url)  # type: ignore[arg-type]


_STRICT_OUTCOMES = ["open:blocked", "fetch:blocked", "xhr:blocked", "navigate:blocked"]
_PERMISSIVE_OUTCOMES = [f"open:{_PRIVATE_TITLE}", "fetch:ok:200", "xhr:ok:200", f"navigate:{_PRIVATE_TITLE}"]


@pytest.mark.asyncio
async def test_cdp_owned_tab_blocks_redirect_hops_to_loopback_in_real_chromium(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Real Chromium in cdp mode fails loopback redirects for navigations, fetch, and XHR unless loopback is allowed."""
    hits: list[str] = []
    server = await asyncio.start_server(_make_redirect_handler(hits), "127.0.0.1", 0)
    public = f"http://{_PUBLIC_HOST}:{server.sockets[0].getsockname()[1]}"
    _patch_fake_dns(monkeypatch, {_PUBLIC_HOST: "93.184.216.34"})
    results: dict[bool, tuple[list[list[str]], list[str]]] = {}
    try:
        async with _launch_cdp_chromium(
            tmp_path,
            "about:blank",
            name="redirect",
            extra_args=_chromium_args(),
        ) as cdp_url:
            for allow_loopback in (False, True):
                provider = _LocalPlaywrightDesktopBrowser(
                    mode="cdp",
                    output_dir=tmp_path / f"out-{allow_loopback}",
                    cdp_url=cdp_url,
                    allow_loopback=allow_loopback,
                )
                try:
                    await provider.execute("start", {})
                    hits.clear()
                    outcomes = [await _redirect_outcomes(provider, public, code) for code in _REDIRECT_CODES]
                    results[allow_loopback] = (outcomes, _secret_hits(hits))
                finally:
                    await provider.close()
    finally:
        server.close()
        await server.wait_closed()

    assert results[False] == ([_STRICT_OUTCOMES] * 4, [])
    # Permissive control: the same redirects reach the loopback server and its title is returned.
    assert results[True] == ([_PERMISSIVE_OUTCOMES] * 4, ["/secret"] * 16)


@pytest.mark.asyncio
async def test_cdp_owned_tab_bypasses_service_workers_while_user_tab_stays_exempt(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Owned cdp tabs cannot register or use service workers; a user-attached tab keeps them and is not intercepted."""
    hits: list[str] = []
    server = await asyncio.start_server(_make_redirect_handler(hits), "127.0.0.1", 0)
    public = f"http://{_PUBLIC_HOST}:{server.sockets[0].getsockname()[1]}"
    _patch_fake_dns(monkeypatch, {_PUBLIC_HOST: "93.184.216.34"})
    extra_args = _chromium_args(f"--unsafely-treat-insecure-origin-as-secure={public}")
    try:
        async with _launch_cdp_chromium(tmp_path, f"{public}/user", name="sw", extra_args=extra_args) as cdp_url:
            provider = _LocalPlaywrightDesktopBrowser(mode="cdp", output_dir=tmp_path / "out", cdp_url=cdp_url)
            try:
                await provider.execute("start", {})
                user_id, user_page = await _wait_for_user_tab(provider)

                # Control: the user tab registers a worker that reaches loopback and then serves its fetches.
                await user_page.evaluate(
                    "async () => { await navigator.serviceWorker.register('/sw.js'); await navigator.serviceWorker.ready; }",
                )
                await user_page.wait_for_function("() => navigator.serviceWorker.controller !== null")
                assert await user_page.evaluate("async () => (await fetch('/probe')).text()") == "from-sw"
                assert "/secret?from-sw" in hits
                # D3: the user tab's own redirect hops are not intercepted.
                assert (await _probe_page_fetch(user_page, f"{public}/r302")).startswith("ok:200")

                opened = await provider.execute("open", {"targetUrl": f"{public}/owned"})
                owned_page = provider.registry.tabs[str(opened.payload["targetId"])].page
                assert await owned_page.evaluate(_OWNED_WORKER_STATE_JS) == {
                    "registered": "SecurityError",
                    "registrations": 0,
                    "controlled": False,
                    "sharedWorker": "undefined",
                    "probe": "from-network",
                }

                # A redirect on the user tab still reaches the server, but its blocked result is never returned.
                hits.clear()
                with pytest.raises(PlaywrightBrowserError, match="redirected to a destination blocked"):
                    await provider.execute("navigate", {"targetId": user_id, "targetUrl": f"{public}/r302"})
                assert _secret_hits(hits) == ["/secret"]
                assert user_page.url == "about:blank"
            finally:
                await provider.close()
    finally:
        server.close()
        await server.wait_closed()


@pytest.mark.asyncio
async def test_extension_owned_tab_blocks_redirect_hops_to_loopback_in_real_chromium(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The extension relay fails loopback redirect hops on owned tabs for every redirect code unless loopback is allowed."""
    hits: list[str] = []
    server = await asyncio.start_server(_make_redirect_handler(hits), "127.0.0.1", 0)
    public = f"http://{_PUBLIC_HOST}:{server.sockets[0].getsockname()[1]}"
    _patch_fake_dns(monkeypatch, {_PUBLIC_HOST: "93.184.216.34"})
    results: dict[bool, tuple[list[list[str]], list[str]]] = {}
    try:
        async with extension_e2e_harness(
            tmp_path,
            allow_private_networks=False,
            extra_chromium_args=_chromium_args(),
        ) as (hub, _sim, strict_provider):
            await strict_provider.execute("start", {})
            strict = [await _redirect_outcomes(strict_provider, public, code) for code in _REDIRECT_CODES]
            results[False] = (strict, _secret_hits(hits))
            await strict_provider.execute("stop", {})

            hits.clear()
            permissive_provider = _LocalPlaywrightDesktopBrowser(
                mode="extension",
                output_dir=tmp_path / "permissive-out",
                allow_loopback=True,
                extension_hub=hub,
            )
            try:
                await permissive_provider.execute("start", {})
                permissive = [await _redirect_outcomes(permissive_provider, public, code) for code in _REDIRECT_CODES]
                results[True] = (permissive, _secret_hits(hits))
            finally:
                await permissive_provider.close()
    finally:
        server.close()
        await server.wait_closed()

    assert results[False] == ([_STRICT_OUTCOMES] * 4, [])
    assert results[True] == ([_PERMISSIVE_OUTCOMES] * 4, ["/secret"] * 16)


async def _open_owned_popup(provider: _LocalPlaywrightDesktopBrowser, opener: Page, url: str) -> Page:
    """Open a popup from an owned tab and wait until MindRoom has adopted and guarded it."""
    async with opener.expect_popup() as popup_info:
        await opener.evaluate("(url) => { window.open(url); }", url)
    popup = await popup_info.value
    await wait_for_condition(lambda: popup in provider._guarded_pages)
    return popup


@pytest.mark.asyncio
async def test_cdp_owned_popup_landing_on_blocked_destination_is_blanked_in_real_chromium(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A popup's first load still runs unguarded, but an owned popup that lands on a blocked page is blanked."""
    hits: list[str] = []
    server = await asyncio.start_server(_make_redirect_handler(hits), "127.0.0.1", 0)
    public = f"http://{_PUBLIC_HOST}:{server.sockets[0].getsockname()[1]}"
    _patch_fake_dns(monkeypatch, {_PUBLIC_HOST: "93.184.216.34"})
    final_urls: dict[bool, str] = {}
    try:
        async with _launch_cdp_chromium(tmp_path, "about:blank", name="popup", extra_args=_chromium_args()) as cdp_url:
            for allow_loopback in (False, True):
                provider = _LocalPlaywrightDesktopBrowser(
                    mode="cdp",
                    output_dir=tmp_path / f"popup-out-{allow_loopback}",
                    cdp_url=cdp_url,
                    allow_loopback=allow_loopback,
                )
                try:
                    await provider.execute("start", {})
                    opened = await provider.execute("open", {"targetUrl": f"{public}/opener"})
                    opener = provider.registry.tabs[str(opened.payload["targetId"])].page
                    hits.clear()
                    popup = await _open_owned_popup(provider, opener, f"{public}/r302")
                    if not allow_loopback:
                        await wait_for_condition(lambda popup=popup: popup.url == "about:blank")
                    final_urls[allow_loopback] = popup.url
                    assert _secret_hits(hits) == ["/secret"]
                finally:
                    await provider.close()
    finally:
        server.close()
        await server.wait_closed()

    assert final_urls[False] == "about:blank"
    # Permissive control: the same popup keeps its loopback destination.
    assert final_urls[True].endswith("/secret")


@pytest.mark.asyncio
async def test_cdp_adopted_popup_cannot_start_workers_in_its_current_document(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Adoption blocks workers in the popup's already loaded document, while an unguarded user tab keeps them."""
    hits: list[str] = []
    server = await asyncio.start_server(_make_redirect_handler(hits), "127.0.0.1", 0)
    public = f"http://{_PUBLIC_HOST}:{server.sockets[0].getsockname()[1]}"
    _patch_fake_dns(monkeypatch, {_PUBLIC_HOST: "93.184.216.34"})
    extra_args = _chromium_args(f"--unsafely-treat-insecure-origin-as-secure={public}")
    try:
        async with _launch_cdp_chromium(tmp_path, f"{public}/user", name="popup-sw", extra_args=extra_args) as cdp_url:
            provider = _LocalPlaywrightDesktopBrowser(mode="cdp", output_dir=tmp_path / "out", cdp_url=cdp_url)
            try:
                await provider.execute("start", {})
                _user_id, user_page = await _wait_for_user_tab(provider)
                opened = await provider.execute("open", {"targetUrl": f"{public}/opener"})
                opener = provider.registry.tabs[str(opened.payload["targetId"])].page
                popup = await _open_owned_popup(provider, opener, f"{public}/popup")
                assert popup.url == f"{public}/popup"
                blocked = {"registered": "SecurityError", "sharedWorker": "undefined"}
                assert await popup.evaluate(_POPUP_WORKER_STATE_JS) == blocked
                # Running the block again on the same document keeps it and does not throw.
                await popup.evaluate(BROWSER_WORKER_BLOCK_SCRIPT)
                assert await popup.evaluate(_POPUP_WORKER_STATE_JS) == blocked
                # Page scripts can neither redefine nor overwrite the blocked APIs.
                assert await popup.evaluate(_RESTORE_WORKERS_JS) == ["locked", "undefined"]
                # Control: the unguarded user tab on the same origin can still use both worker kinds.
                assert await user_page.evaluate(_POPUP_WORKER_STATE_JS) == {
                    "registered": "resolved",
                    "sharedWorker": "function",
                }
            finally:
                await provider.close()
    finally:
        server.close()
        await server.wait_closed()
