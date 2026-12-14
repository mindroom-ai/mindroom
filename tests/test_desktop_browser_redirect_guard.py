"""Redirect-hop, worker, and readback guards for agent-owned desktop browser tabs in cdp and extension modes."""

from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack, suppress
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, Mock

import pytest
from playwright.async_api import async_playwright

from mindroom.browser import fetch_guard
from mindroom.browser.fetch_guard import BROWSER_WORKER_BLOCK_SCRIPT, browser_paused_request_blocked
from mindroom.desktop import local_browser_page_guard
from mindroom.desktop.browser_contract import PlaywrightBrowserError
from mindroom.desktop.local_browser import _LocalPlaywrightDesktopBrowser
from mindroom.desktop.local_browser_runtime import install_browser_page_guards
from tests.desktop_extension_sim import wait_for_condition
from tests.support.playwright_browser import playwright_driver_only  # noqa: F401 - pytest fixture
from tests.test_desktop_local_browser import (
    _FakeBrowser,
    _FakeContext,
    _FakePage,
    _launch_cdp_chromium,
    _patch_fake_dns,
    _probe_page_fetch,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from playwright.async_api import Page


pytestmark = pytest.mark.usefixtures("playwright_driver_only")

_PUBLIC_HOST = "public-redirect.example.test"
_CHILD_HOST = "isolated-child.other.test"
_REDIRECT_CODES = (301, 302, 307, 308)
_PRIVATE_TITLE = "Private page"
_INTERACTION_PAGES = {
    "/confirm": "<title>Confirmation page</title><script>window.confirmed = confirm('Confirmation text');</script>",
    "/confirm-start": '<a id="advance" href="/confirm">Advance</a>',
    "/beforeunload": "<button>Activate</button><script>onbeforeunload = () => 'Leave?';</script>",
    "/batch": '<a id="advance" href="/batch-next">Advance</a>',
    "/batch-next": '<label>Next view <input id="next"></label>',
}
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
_SANDBOXED_PAGE = """<title>Sandboxed frame fixture</title>
<script>
const define = Object.defineProperty;
// The old document can make an attempted SharedWorker lock a no-op without throwing.
Object.defineProperty = (target, name, descriptor) =>
    name === "SharedWorker" ? target : define(target, name, descriptor);
window.lockedBeforePageScript = typeof SharedWorker === "undefined";
</script>
<iframe name="sandboxed" sandbox="allow-scripts" srcdoc="<p>Sandboxed child</p>"></iframe>"""
_OWNED_WORKER_STATE_JS = """async () => {
  const sw = navigator.serviceWorker;
  const registrationError = await sw.register('/sw.js').catch(error => error.name);
  const locks = {register: sw.register, getRegistration: sw.getRegistration, getRegistrations: sw.getRegistrations,
                 ready: sw.ready, controller: null};
  const locked = (object, key, value) => {
    const d = Object.getOwnPropertyDescriptor(object, key);
    return d && "value" in d && d.value === value && !d.writable && !d.configurable;
  };
  return registrationError === "SecurityError" && await sw.getRegistration() === undefined &&
    (await sw.getRegistrations()).length === 0 && sw.ready instanceof Promise &&
    locked(globalThis, "SharedWorker", undefined) && Object.entries(locks).every(([key, value]) =>
    locked(ServiceWorkerContainer.prototype, key, value) && locked(sw, key, value) && sw[key] === value
  );
}"""


def _make_redirect_handler(
    hits: list[str],
    *,
    hold_allowed: tuple[asyncio.Event, asyncio.Event] | None = None,
) -> Callable[[asyncio.StreamReader, asyncio.StreamWriter], Any]:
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
        status, extra, content_type = "200 OK", "", "text/html"
        body = _INTERACTION_PAGES.get(path, f"<title>Public page</title>{route}")
        if (code := route.removeprefix("/r")).isdigit():
            status, extra, body = f"{code} Redirect", f"Location: http://127.0.0.1:{port}/secret\r\n", ""
        elif route == "/secret":
            body = f"<title>{_PRIVATE_TITLE}</title>secret"
        elif route == "/sw.js":
            content_type, body = "application/javascript", _SERVICE_WORKER_JS.replace("PORT", port)
        elif route == "/probe":
            content_type, body = "text/plain", "from-network"
        elif route == "/sandboxed":
            body = _SANDBOXED_PAGE + f'<input id="draft"><p id="method">{lines[0].split()[0]}</p>'
            body += f'<iframe src="http://{_CHILD_HOST}:{port}/child"></iframe>'
        elif route == "/allowed" and hold_allowed is not None:
            requested, respond = hold_allowed
            requested.set()
            await respond.wait()
        payload = body.encode()
        cache = "max-age=120" if route in {"/guarded", "/unguarded"} else "no-store"
        writer.write(
            (
                f"HTTP/1.1 {status}\r\n{extra}"
                f"Access-Control-Allow-Origin: *\r\nCache-Control: {cache}\r\n"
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
        return {"result": {"value": True}} if method == "Runtime.evaluate" else {}

    session = Mock(send=AsyncMock(side_effect=send), detach=AsyncMock(), on=Mock())
    main_frame = Mock(evaluate=AsyncMock())
    page = Mock(
        url="about:blank",
        main_frame=main_frame,
        is_closed=Mock(return_value=False),
        route=AsyncMock(),
        route_web_socket=AsyncMock(),
        add_init_script=AsyncMock(),
        frames=[main_frame],
        context=Mock(new_cdp_session=AsyncMock(return_value=session)),
    )
    if fail_on is None:
        assert await install_browser_page_guards(page, intercept_redirects=intercept_redirects) is None
    else:
        with pytest.raises(RuntimeError, match="failed"):
            await install_browser_page_guards(page, intercept_redirects=intercept_redirects)
    assert session.detach.await_count == int(detached)
    # No verification runs through Playwright's page-controlled evaluator.
    main_frame.evaluate.assert_not_awaited()
    if fail_on is None:
        session.send.assert_any_await(
            "Runtime.evaluate",
            {
                "expression": local_browser_page_guard._WORKER_INIT,
                "returnByValue": True,
            },
        )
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
    context = _FakeContext([_FakePage(url=final_url)])
    [page] = context.pages
    tab = provider.registry.tabs[provider.registry.register(page)]
    if mode == "cdp":
        await provider._cdp_targets.identify(page)
    if blanked:
        with pytest.raises(PlaywrightBrowserError, match="redirected to a destination blocked"):
            await provider.reject_redirected_url(tab, "http://93.184.216.34/start")
        assert page.url == "about:blank"
        assert not provider._is_quarantined(tab)
    else:
        await provider.reject_redirected_url(tab, "http://93.184.216.34/start")
        assert page.url == final_url
    # A final URL equal to the already validated request is never rechecked.
    await provider.reject_redirected_url(tab, page.url)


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
                assert await owned_page.evaluate(_OWNED_WORKER_STATE_JS) is True
                assert await owned_page.evaluate("async () => (await fetch('/probe')).text()") == "from-network"

                # A conflicting own property cannot be hidden by locking only the prototype.
                await user_page.evaluate("""() => { Object.defineProperty(navigator.serviceWorker, 'register', {
                    value: () => {}, writable: false, configurable: false,
                }); }""")
                session = await user_page.context.new_cdp_session(user_page)
                try:
                    with pytest.raises(RuntimeError, match="verify the desktop browser worker guard"):
                        await local_browser_page_guard._evaluate_proof(session, BROWSER_WORKER_BLOCK_SCRIPT)
                finally:
                    await session.detach()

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
async def test_cdp_refuses_owned_popup_in_real_chromium(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Refuse a noopener popup to an allowed URL whose response arrives after the opener is gone."""
    hits: list[str] = []
    request_started, respond = asyncio.Event(), asyncio.Event()
    handle = _make_redirect_handler(hits, hold_allowed=(request_started, respond))
    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    public = f"http://{_PUBLIC_HOST}:{server.sockets[0].getsockname()[1]}"
    _patch_fake_dns(monkeypatch, {_PUBLIC_HOST: "93.184.216.34"})
    async with server, _launch_cdp_chromium(tmp_path, "about:blank", name="popup", extra_args=_chromium_args()) as url:
        provider = _LocalPlaywrightDesktopBrowser(mode="cdp", output_dir=tmp_path, cdp_url=url)
        try:
            opened = await provider.execute("open", {"targetUrl": f"{public}/opener"})
            opener = provider.registry.tabs[str(opened.payload["targetId"])].page
            async with opener.context.expect_page() as popup_info:
                await opener.evaluate(
                    "url => { window.open(url, '_blank', 'noopener'); }",
                    f"{public}/allowed",
                )
                async with asyncio.timeout(5):
                    await request_started.wait()
                    await opener.close()
                respond.set()
            popup = await popup_info.value
            await wait_for_condition(popup.is_closed)
            assert await popup.opener() is None
            assert all(tab.page is not popup for tab in provider.registry.tabs.values())
            assert hits.count("/allowed") == 1
        finally:
            respond.set()
            await provider.close()


@pytest.mark.asyncio
async def test_cdp_refuses_orphaned_owned_popup_after_stop_start(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Chromium's opener frame ID survives while the agent is disconnected and its opener closes."""
    server = await asyncio.start_server(_make_redirect_handler([]), "127.0.0.1", 0)
    public = f"http://{_PUBLIC_HOST}:{server.sockets[0].getsockname()[1]}"
    _patch_fake_dns(monkeypatch, {_PUBLIC_HOST: "93.184.216.34"})
    async with (
        server,
        _launch_cdp_chromium(tmp_path, "about:blank", name="orphaned-popup", extra_args=_chromium_args()) as url,
        async_playwright() as playwright,
        AsyncExitStack() as resources,
    ):
        browser = await playwright.chromium.connect_over_cdp(url, no_defaults=True)
        resources.push_async_callback(browser.close)
        provider = _LocalPlaywrightDesktopBrowser(mode="cdp", output_dir=tmp_path, cdp_url=url)
        resources.push_async_callback(provider.close)
        opened = await provider.execute("open", {"targetUrl": f"{public}/opener"})
        managed_page = provider.registry.tabs[str(opened.payload["targetId"])].page
        opener_id = provider._cdp_targets.target_for(managed_page)
        assert opener_id is not None
        await provider.execute("stop", {})

        context = browser.contexts[0]
        [opener] = [page for page in context.pages if page.url == f"{public}/opener"]
        async with context.expect_page() as popup_info:
            await opener.evaluate("url => window.open(url, '_blank', 'noopener')", f"{public}/allowed")
        popup = await popup_info.value
        await opener.close()
        assert await popup.opener() is None
        session = await context.new_cdp_session(popup)
        target = (await session.send("Target.getTargetInfo"))["targetInfo"]
        await session.detach()
        assert not target.get("openerId")
        assert target["openerFrameId"] == opener_id

        started = await provider.execute("start", {})
        assert all(entry["url"] != popup.url for entry in started.payload["tabs"])
        await wait_for_condition(popup.is_closed)


@pytest.mark.asyncio
async def test_cdp_failed_redirect_blanking_survives_stop_start(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Stopping Playwright doesn't close user tabs or make a previously blocked document observable."""
    server = await asyncio.start_server(_make_redirect_handler([]), "127.0.0.1", 0)
    public = f"http://{_PUBLIC_HOST}:{server.sockets[0].getsockname()[1]}"
    _patch_fake_dns(monkeypatch, {_PUBLIC_HOST: "93.184.216.34"})
    async with (
        server,
        _launch_cdp_chromium(tmp_path, f"{public}/user", name="quarantine", extra_args=_chromium_args()) as url,
    ):
        cdp_instances = {}
        provider = _LocalPlaywrightDesktopBrowser(
            mode="cdp",
            output_dir=tmp_path,
            cdp_url=url,
            cdp_instances=cdp_instances,
        )
        sibling = _LocalPlaywrightDesktopBrowser(
            mode="cdp",
            output_dir=tmp_path / "sibling",
            cdp_url=url,
            cdp_instances=cdp_instances,
        )
        try:
            await provider.execute("start", {})
            await sibling.execute("start", {})
            sibling_id, _ = await _wait_for_user_tab(sibling)
            user_id, page = await _wait_for_user_tab(provider)
            goto = page.goto

            async def fail_to_blank(destination: str, **kwargs: Any) -> object:  # noqa: ANN401 - forward Playwright options
                if destination == "about:blank":
                    msg = "Blanking failed"
                    raise RuntimeError(msg)
                return await goto(destination, **kwargs)

            monkeypatch.setattr(page, "goto", fail_to_blank)
            with pytest.raises(PlaywrightBrowserError, match="redirected to a destination blocked"):
                await provider.execute("navigate", {"targetId": user_id, "targetUrl": f"{public}/r302"})
            with pytest.raises(PlaywrightBrowserError, match="admission policy"):
                await sibling.execute("snapshot", {"targetId": sibling_id})
            await provider.execute("stop", {})
            assert (await provider.execute("start", {})).payload["tabs"] == []
            [tab] = provider.registry.tabs.values()
            assert tab.page is not page
            assert tab.page.url.endswith("/secret")
            assert not tab.page.is_closed()
            with pytest.raises(PlaywrightBrowserError, match="admission policy"):
                await provider.execute("snapshot", {"targetId": tab.target_id})
            assert not (await provider.execute("tabs", {})).authoritative_empty_tabs
        finally:
            await provider.close()
            await sibling.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["exception-with-result", "non-boolean-true", "timeout"])
async def test_owned_page_worker_verification_failure_leaves_it_unadmitted(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    failure: str,
) -> None:
    """Only an actual boolean true from the fresh page's native worker check admits it."""
    context = _FakeContext()
    provider = _LocalPlaywrightDesktopBrowser(mode="cdp", output_dir=tmp_path, cdp_url="http://localhost:9222")
    provider._browser = _FakeBrowser([context])

    async def send(method: str, _params: object = None) -> dict[str, Any]:
        if method != "Runtime.evaluate":
            return {}
        if failure == "timeout":
            await asyncio.Event().wait()
        if failure == "exception-with-result":
            return {"exceptionDetails": {}, "result": {"value": True}}
        return {"result": {"value": 1}}

    session = Mock(send=AsyncMock(side_effect=send), detach=AsyncMock(), on=Mock())
    identity = Mock(send=AsyncMock(return_value={"targetInfo": {"targetId": "owned"}}), detach=AsyncMock())
    monkeypatch.setattr(context, "new_cdp_session", AsyncMock(side_effect=[identity, session]))
    monkeypatch.setattr(local_browser_page_guard, "_WORKER_BLOCK_TIMEOUT_SECONDS", 0.05)
    try:
        with pytest.raises(PlaywrightBrowserError, match="admission policy"):
            await provider.open_tab(focus=True)
        assert await provider.list_tabs() == ([], False)
        assert any(call.args[0] == "Runtime.evaluate" for call in session.send.await_args_list)
        session.detach.assert_awaited_once()
    finally:
        await provider.close()
