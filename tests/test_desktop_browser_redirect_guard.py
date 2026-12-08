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
from mindroom.browser.input_authority import BROWSER_INPUT_GUARD, BrowserInputGuard
from mindroom.desktop import local_browser_page_guard
from mindroom.desktop.browser_contract import PlaywrightActionOutcomeUnknownError, PlaywrightBrowserError
from mindroom.desktop.local_browser import _LocalPlaywrightDesktopBrowser
from mindroom.desktop.local_browser_runtime import install_browser_page_guards
from tests.desktop_extension_sim import extension_e2e_harness, wait_for_condition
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

    from playwright.async_api import Frame, Page

    from mindroom.desktop.browser_contract import BrowserProviderResult
    from tests.desktop_extension_sim import SimulatedChromeExtension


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
_REMEMBER_CACHE_RESTORE = "addEventListener('pageshow', event => { window.restoredFromCache = event.persisted; })"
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


@pytest.mark.asyncio
@pytest.mark.parametrize("blanking_succeeds", [False, True], ids=["blanking-fails", "blanking-succeeds"])
async def test_extension_quarantines_committed_failed_navigation_across_accounts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    blanking_succeeds: bool,
) -> None:
    """Sibling relays neither read a quarantined tab nor retain its logs after successful blanking."""
    server = await asyncio.start_server(_make_redirect_handler([]), "127.0.0.1", 0)
    public = f"http://{_PUBLIC_HOST}:{server.sockets[0].getsockname()[1]}"
    _patch_fake_dns(monkeypatch, {_PUBLIC_HOST: "93.184.216.34"})
    async with (
        server,
        extension_e2e_harness(
            tmp_path,
            initial_url=f"{public}/user",
            allow_private_networks=False,
            scoped_cleanup=True,
            extra_chromium_args=_chromium_args(),
        ) as (hub, _sim, provider),
        AsyncExitStack() as resources,
    ):
        sibling = _LocalPlaywrightDesktopBrowser(
            mode="extension",
            output_dir=tmp_path / "sibling",
            extension_hub=hub,
            scoped_extension_cleanup=True,
        )
        resources.push_async_callback(sibling.close)
        [entry] = (await provider.execute("tabs", {})).payload["tabs"]
        params = {"targetId": entry["targetId"]}
        await provider.execute("snapshot", params)
        await sibling.execute("snapshot", params)
        page = provider.registry.tabs[entry["targetId"]].page
        sibling_tab = sibling.registry.tabs[entry["targetId"]]
        goto = page.goto

        async def fail_after_commit(url: str, **_kwargs: object) -> None:
            if url == "about:blank":
                if blanking_succeeds:
                    await goto(url)
                    return
                msg = "Could not blank the page"
                raise RuntimeError(msg)
            await goto(url, wait_until="commit")
            if blanking_succeeds:
                log = "blocked landing log"
                await page.evaluate("text => console.log(text)", log)
                await wait_for_condition(lambda: any(row["text"] == log for row in sibling_tab.console))
            msg = "Renderer did not finish loading"
            raise TimeoutError(msg)

        monkeypatch.setattr(page, "goto", fail_after_commit)
        with pytest.raises(PlaywrightBrowserError, match=r"^Navigation was redirected to a destination blocked"):
            await provider.execute("navigate", {**params, "targetUrl": f"{public}/r302", "settleMs": 0})
        if blanking_succeeds:
            assert page.url == "about:blank"
            assert (await sibling.execute("console", params)).payload["entries"] == []
            assert (await provider.execute("console", params)).payload["entries"] == []
            return
        assert page.url.endswith("/secret")
        with pytest.raises(PlaywrightBrowserError, match="admission policy"):
            await sibling.execute("snapshot", params)
        await sibling.execute("stop", {})
        assert (await sibling.execute("start", {})).payload["tabs"] == []
        tabs = await sibling.execute("tabs", {})
        assert tabs.payload["tabs"] == []
        assert not tabs.authoritative_empty_tabs
        with pytest.raises(PlaywrightBrowserError, match=r"tab.*was not found"):
            await sibling.execute("snapshot", params)
        assert not page.is_closed()


@pytest.mark.asyncio
async def test_extension_readmits_sandboxed_post_result_without_navigating(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Rebind preserves the POST result with sandboxed and OOPIF children, but refuses an unstamped child."""
    hits: list[str] = []
    server = await asyncio.start_server(_make_redirect_handler(hits), "127.0.0.1", 0)
    public = f"http://{_PUBLIC_HOST}:{server.sockets[0].getsockname()[1]}"
    url = f"{public}/sandboxed"
    _patch_fake_dns(monkeypatch, {_PUBLIC_HOST: "93.184.216.34", _CHILD_HOST: "93.184.216.34"})
    mapping = f"--host-resolver-rules=MAP {_PUBLIC_HOST} 127.0.0.1,MAP {_CHILD_HOST} 127.0.0.1"
    async with (
        server,
        extension_e2e_harness(
            tmp_path,
            allow_private_networks=False,
            extra_chromium_args=("--no-proxy-server", mapping, f"--unsafely-treat-insecure-origin-as-secure={public}"),
        ) as (_hub, sim, provider),
    ):
        opened = await provider.open_tab(focus=True)
        [tab_id] = sim.attached_tab_ids
        page = opened.page
        await page.goto(f"{public}/before")
        async with page.expect_navigation():
            await page.evaluate(
                """url => {
              const form = document.createElement('form');
              form.method = 'POST';
              form.action = url;
              document.body.append(form);
              form.submit();
            }""",
                url,
            )
        await page.locator("#draft").fill("unsaved draft")
        history = await page.evaluate("history.length")

        async def detach_bridge() -> None:
            assert provider._playwright is not None
            await provider._playwright.stop()
            await wait_for_condition(lambda: not provider.running and not sim.attached_tab_ids)

        params = {"targetId": opened.target_id}
        await detach_bridge()
        assert (await provider.execute("snapshot", params)).payload["targetId"] == opened.target_id
        rebound = provider.registry.tabs[opened.target_id].page
        assert rebound is not page
        assert rebound.url == url
        assert len(rebound.main_frame.child_frames) == 2
        assert rebound.frame(name="sandboxed") is not None
        assert await rebound.locator("#draft").input_value() == "unsaved draft"
        assert await rebound.locator("#method").text_content() == "POST"
        assert await rebound.evaluate("history.length") == history
        assert await rebound.evaluate("window.lockedBeforePageScript") is True

        # Load a real unstamped child while detached, leaving the stamped root and existing children in place.
        await detach_bridge()
        await sim._attach_tab_cdp(tab_id)
        result = await sim._cdp_send(
            "Runtime.evaluate",
            {
                "expression": """new Promise(resolve => {
                    const child = document.createElement('iframe');
                    child.srcdoc = '<p>Late child</p>';
                    child.onload = () => resolve(typeof child.contentWindow.SharedWorker === 'function');
                    document.body.append(child);
                })""",
                "awaitPromise": True,
                "returnByValue": True,
            },
            session_id=sim._tab_to_cdp_sid[tab_id],
        )
        assert result["result"]["value"] is True
        with pytest.raises(PlaywrightBrowserError, match="admission policy"):
            await provider.execute("snapshot", params)
        assert provider.registry.tabs[opened.target_id].page.url == url
        assert hits.count("/sandboxed") == 1
        assert hits.count("/child") == 1


async def _with_browser_grant(
    provider: _LocalPlaywrightDesktopBrowser,
    action: str,
    parameters: dict[str, object],
) -> BrowserProviderResult:
    token = BROWSER_INPUT_GUARD.set(BrowserInputGuard(lambda: None, lambda: False, lambda _: None))
    try:
        return await provider.execute(action, parameters)
    finally:
        BROWSER_INPUT_GUARD.reset(token)


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["navigate", "act"])
async def test_extension_can_answer_navigation_confirmation(tmp_path: Path, action: str) -> None:
    """Both navigate and a click that navigates let a granted answer resolve the resulting dialog on the same tab."""
    server = await asyncio.start_server(_make_redirect_handler([]), "127.0.0.1", 0)
    base = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
    async with server, extension_e2e_harness(tmp_path) as (_hub, _sim, provider):
        tab = await provider.open_tab(focus=True)
        target = {"targetId": tab.target_id}
        params: dict[str, object]
        if action == "act":
            await _with_browser_grant(provider, "navigate", {**target, "targetUrl": f"{base}/confirm-start"})
            params = {**target, "request": {"kind": "click", "ref": "#advance"}}
        else:
            params = {**target, "targetUrl": f"{base}/confirm"}

        result = await _with_browser_grant(provider, action, params)
        assert result.payload["targetId"] == tab.target_id
        assert result.payload["interruptedByDialog"] is True
        assert result.payload["dialog"] == {"type": "confirm", "message": "Confirmation text", "defaultValue": ""}
        assert (await _with_browser_grant(provider, "dialog", {**target, "accept": True})).payload["resolved"] is True
        assert tab.active_dialog is None
        assert tab.page.url == f"{base}/confirm"
        assert await tab.page.evaluate("window.confirmed") is True
        assert (await provider.execute("snapshot", target)).payload["targetId"] == tab.target_id


@pytest.mark.asyncio
async def test_extension_checks_redirect_after_accepting_beforeunload(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The explicit goto remains responsible for its redirect after the dialog is answered."""
    server = await asyncio.start_server(_make_redirect_handler([]), "127.0.0.1", 0)
    public = f"http://{_PUBLIC_HOST}:{server.sockets[0].getsockname()[1]}"
    _patch_fake_dns(monkeypatch, {_PUBLIC_HOST: "93.184.216.34"})
    async with (
        server,
        extension_e2e_harness(
            tmp_path,
            initial_url=f"{public}/beforeunload",
            allow_private_networks=False,
            extra_chromium_args=_chromium_args(),
        ) as (_hub, _sim, provider),
    ):
        [entry] = (await provider.execute("tabs", {})).payload["tabs"]
        params = {"targetId": entry["targetId"]}
        await provider.execute("snapshot", params)
        tab = provider.registry.tabs[entry["targetId"]]
        await tab.page.locator("button").click()
        interrupted = await _with_browser_grant(provider, "navigate", {**params, "targetUrl": f"{public}/r302"})
        assert interrupted.payload["dialog"]["type"] == "beforeunload"
        try:
            answered = await _with_browser_grant(provider, "dialog", {**params, "accept": True})
        except PlaywrightBrowserError:
            assert not provider.tab_is_admitted(tab)
        else:
            assert answered.payload["url"] == "about:blank"
        assert tab.active_dialog is None


@pytest.mark.asyncio
@pytest.mark.parametrize("refused", [False, True], ids=["ordinary-navigation", "target-refused"])
async def test_extension_batch_navigation_then_input(tmp_path: Path, *, refused: bool) -> None:
    """Ordinary navigation allows the next input; a transport refusal exposes no failure snapshot or further input."""
    server = await asyncio.start_server(_make_redirect_handler([]), "127.0.0.1", 0)
    url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/batch"
    async with server, extension_e2e_harness(tmp_path) as (_hub, _sim, provider):
        tab = await provider.open_tab(focus=True)
        target = {"targetId": tab.target_id}
        await _with_browser_grant(provider, "navigate", {**target, "targetUrl": url})
        params: dict[str, object] = {
            **target,
            "request": {
                "kind": "batch",
                "steps": [
                    {"kind": "click", "ref": "#advance"},
                    {"kind": "wait", "text": "Next view"},
                    {"kind": "fill", "fields": [{"ref": "#next", "value": "filled"}]},
                ],
            },
        }
        if refused:
            controller = provider._extension
            assert controller is not None
            quarantine = controller.bind_redirect_quarantine(tab.target_id, tab.page)
            assert quarantine is not None

            def block_on_commit(frame: Frame) -> None:
                if frame is tab.page.main_frame and frame.url == f"{url}-next":
                    # Leave the real redirect quarantine unsettled to simulate a transport refusal.
                    quarantine()

            tab.page.on("framenavigated", block_on_commit)
            with pytest.raises(PlaywrightActionOutcomeUnknownError, match="admission policy"):
                await _with_browser_grant(provider, "act", params)
            assert controller.is_target_blocked(tab.target_id)
            assert await tab.page.locator("#next").input_value() == ""
        else:
            result = await _with_browser_grant(provider, "act", params)
            assert result.payload["status"] == "ok"
            assert result.payload["completedSteps"] == 3
            assert await tab.page.locator("#next").input_value() == "filled"
        assert tab.page.url == f"{url}-next"


async def _prepare_extension_cached_entry(
    provider: _LocalPlaywrightDesktopBrowser,
    sim: SimulatedChromeExtension,
    guarded: str,
    unguarded: str,
) -> str:
    opened = await provider.open_tab(focus=True)
    [tab_id] = sim.attached_tab_ids
    await opened.page.goto(guarded)
    assert provider._playwright is not None
    await provider._playwright.stop()
    await wait_for_condition(lambda: not provider.running and not sim.attached_tab_ids)
    await sim.navigate_as_user(tab_id, unguarded)
    session_id = sim._tab_to_cdp_sid[tab_id]
    await wait_for_condition(lambda: sim._target_infos[sim._tab_to_target[tab_id]]["url"] == unguarded)
    await sim._cdp_send("Runtime.evaluate", {"expression": _REMEMBER_CACHE_RESTORE}, session_id=session_id)
    history = await sim._cdp_send("Page.getNavigationHistory", {}, session_id=session_id)
    [entry] = [entry for entry in history["entries"] if entry["url"] == guarded]
    await sim._cdp_send("Page.navigateToHistoryEntry", {"entryId": entry["id"]}, session_id=session_id)
    await wait_for_condition(lambda: sim._target_infos[sim._tab_to_target[tab_id]]["url"] == guarded)
    return opened.target_id


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["extension", "cdp"])
async def test_cached_restore_on_rebound_owned_tab_refuses_target_without_navigation(  # noqa: PLR0915
    tmp_path: Path,
    mode: str,
) -> None:
    """Restoring a cached document on a rebound owned tab permanently refuses that target without changing history."""
    hits: list[str] = []
    server = await asyncio.start_server(_make_redirect_handler(hits), "127.0.0.1", 0)
    base = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
    guarded, unguarded = (f"{base}/{path}" for path in ("guarded", "unguarded"))
    flags = ("--enable-features=BackForwardCache", "--disable-features=BackForwardCacheMemoryControls")
    async with server, AsyncExitStack() as stack:
        if mode == "extension":
            _, sim, provider = await stack.enter_async_context(
                extension_e2e_harness(tmp_path, extra_chromium_args=flags),
            )
            target_id = await _prepare_extension_cached_entry(provider, sim, guarded, unguarded)
        else:
            cdp_url = await stack.enter_async_context(
                _launch_cdp_chromium(tmp_path, "about:blank", name="bfcache", extra_args=flags),
            )
            provider = _LocalPlaywrightDesktopBrowser(
                mode="cdp",
                cdp_url=cdp_url,
                output_dir=tmp_path,
                allow_loopback=True,
            )
            stack.push_async_callback(provider.close)
            original = await provider.execute("open", {"targetUrl": guarded, "focus": True})
            await provider.execute("stop", {})
            async with async_playwright() as playwright:
                browser = await playwright.chromium.connect_over_cdp(cdp_url, no_defaults=True)
                [user_page] = [page for page in browser.contexts[0].pages if page.url == guarded]
                await user_page.goto(unguarded)
                await user_page.evaluate(_REMEMBER_CACHE_RESTORE)
                await user_page.go_back(wait_until="commit")
            await provider.execute("start", {})
            [target_id] = [key for key, tab in provider.registry.tabs.items() if tab.page.url == guarded]
            assert target_id != original.payload["targetId"]

        params = {"targetId": target_id}
        assert (await provider.execute("snapshot", params)).payload["targetId"] == target_id
        tab = provider.registry.tabs[target_id]
        history_length = await tab.page.evaluate("history.length")
        navigation_hits = [path for path in hits if path in {"/guarded", "/unguarded"}]
        assert navigation_hits.count("/unguarded") == 1
        await tab.page.go_forward(wait_until="commit")
        assert [path for path in hits if path in {"/guarded", "/unguarded"}] == navigation_hits
        await tab.page.wait_for_function("window.restoredFromCache === true", polling=50)
        assert tab.page.url == unguarded
        await wait_for_condition(lambda: not provider.tab_is_admitted(tab))
        async with tab.page.expect_console_message(lambda message: message.text == "restored cached entry"):
            await tab.page.evaluate("console.log('restored cached entry')")
        with pytest.raises(PlaywrightBrowserError, match="admission policy"):
            await provider.execute("snapshot", params)
        tabs = (await provider.execute("tabs", {})).payload["tabs"]
        assert isinstance(tabs, list)
        assert all(entry["targetId"] != target_id for entry in tabs)
        assert (await provider.execute("console", {})).payload["entries"] == []
        assert await tab.page.evaluate("history.length") == history_length
        assert [path for path in hits if path in {"/guarded", "/unguarded"}] == navigation_hits

        await tab.page.go_back(wait_until="commit")
        assert tab.page.url == guarded
        post_back_hits = [path for path in hits if path in {"/guarded", "/unguarded"}]
        # On BFCache eviction, go_back may refetch /guarded because Playwright routing disables the HTTP cache.
        assert post_back_hits in (navigation_hits, [*navigation_hits, "/guarded"])
        with pytest.raises(PlaywrightBrowserError, match="admission policy"):
            await provider.execute("snapshot", params)
        assert await tab.page.evaluate("history.length") == history_length
        assert [path for path in hits if path in {"/guarded", "/unguarded"}] == post_back_hits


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
