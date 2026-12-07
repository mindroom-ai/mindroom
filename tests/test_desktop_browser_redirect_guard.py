"""Redirect-hop, worker, and readback guards for agent-owned desktop browser tabs in cdp and extension modes."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, Mock

import pytest

from mindroom.browser import fetch_guard
from mindroom.browser.fetch_guard import BROWSER_WORKER_BLOCK_SCRIPT, browser_paused_request_blocked
from mindroom.browser.input_authority import BROWSER_INPUT_GUARD, BrowserInputDeniedError, BrowserInputGuard
from mindroom.desktop import local_browser_page_guard
from mindroom.desktop.browser_contract import PlaywrightBrowserError
from mindroom.desktop.local_browser import _LocalPlaywrightDesktopBrowser
from mindroom.desktop.local_browser_page_guard import install_browser_page_guards
from tests.desktop_extension_sim import extension_e2e_harness, wait_for_condition
from tests.test_desktop_local_browser import (
    _FakeBrowser,
    _FakeContext,
    _launch_cdp_chromium,
    _patch_fake_dns,
    _probe_page_fetch,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from playwright.async_api import Page

    from mindroom.desktop.browser_contract import BrowserProviderResult


_PUBLIC_HOST = "public-redirect.example.test"
_CHILD_HOST = "isolated-child.other.test"
_REDIRECT_CODES = (301, 302, 307, 308)
_PRIVATE_TITLE = "Private page"
_BATCH_INPUT = '<label>Next view <input id="next"></label>'
_INTERACTION_PAGES = {
    "/confirm": "<title>Confirmation page</title><script>window.confirmed = confirm('Confirmation text');</script>",
    "/batch": '<a id="advance" href="/batch-next">Advance</a>',
    "/batch?fragment": '<a id="advance" href="#next">Advance</a>' + _BATCH_INPUT,
    "/batch-next": _BATCH_INPUT,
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
<iframe sandbox="allow-scripts" srcdoc="<p>Sandboxed child</p>"></iframe>"""
_OWNED_WORKER_STATE_JS = """() => {
  const locks = {register: undefined, getRegistration: undefined, getRegistrations: undefined,
                ready: undefined, controller: null};
  const locked = (object, key, value) => {
    const d = Object.getOwnPropertyDescriptor(object, key);
    return d && "value" in d && d.value === value && !d.writable && !d.configurable;
  };
  const sw = navigator.serviceWorker;
  return locked(globalThis, "SharedWorker", undefined) && Object.entries(locks).every(([key, value]) =>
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
            if path.endswith("?oopif"):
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
        route=AsyncMock(),
        route_web_socket=AsyncMock(),
        add_init_script=AsyncMock(),
        frames=[main_frame],
        context=Mock(new_cdp_session=AsyncMock(return_value=session)),
    )
    if fail_on is None:
        await install_browser_page_guards(page, intercept_redirects=intercept_redirects)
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
    page = Mock(url=final_url, goto=AsyncMock())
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
                assert await owned_page.evaluate(_OWNED_WORKER_STATE_JS) is True
                assert await owned_page.evaluate(BROWSER_WORKER_BLOCK_SCRIPT) is True
                assert await owned_page.evaluate(_OWNED_WORKER_STATE_JS) is True
                assert await owned_page.evaluate("async () => (await fetch('/probe')).text()") == "from-network"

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
@pytest.mark.parametrize("oopif", [False, True])
async def test_extension_readmits_sandboxed_post_result_without_navigating(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    oopif: bool,
) -> None:
    """A lazy read preserves a verified POST result, unsaved input, and navigation history."""
    hits: list[str] = []
    server = await asyncio.start_server(_make_redirect_handler(hits), "127.0.0.1", 0)
    public = f"http://{_PUBLIC_HOST}:{server.sockets[0].getsockname()[1]}"
    path = "/sandboxed?oopif" if oopif else "/sandboxed"
    url = f"{public}{path}"
    _patch_fake_dns(monkeypatch, {_PUBLIC_HOST: "93.184.216.34", _CHILD_HOST: "93.184.216.34"})
    mapping = f"--host-resolver-rules=MAP {_PUBLIC_HOST} 127.0.0.1,MAP {_CHILD_HOST} 127.0.0.1"
    async with (
        server,
        extension_e2e_harness(
            tmp_path,
            allow_private_networks=False,
            extra_chromium_args=("--no-proxy-server", mapping, f"--unsafely-treat-insecure-origin-as-secure={public}"),
        ) as (_hub, _sim, provider),
    ):
        opened = await provider.open_tab(focus=True)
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
        assert await page.locator("#method").text_content() == "POST"
        assert provider._playwright is not None
        await provider._playwright.stop()
        await wait_for_condition(lambda: not provider.running)

        assert (await provider.execute("snapshot", {"targetId": opened.target_id})).payload[
            "targetId"
        ] == opened.target_id
        tab = provider.registry.tabs[opened.target_id]
        assert tab.page is not page
        assert await tab.page.locator("#draft").input_value() == "unsaved draft"
        assert await tab.page.locator("#method").text_content() == "POST"
        assert await tab.page.evaluate("history.length") == history
        await tab.page.wait_for_load_state()
        assert tab.page.url == url
        assert await tab.page.evaluate("window.lockedBeforePageScript") is True
        assert await tab.page.evaluate(_OWNED_WORKER_STATE_JS) is True
        children = tab.page.main_frame.child_frames
        assert len(children) == 1 + int(oopif)
        child = next(frame for frame in children if frame.url == "about:srcdoc")
        assert (
            await child.evaluate("""() => {
          try { navigator.serviceWorker; } catch (error) {
            const shared = Object.getOwnPropertyDescriptor(globalThis, 'SharedWorker');
            return error.name === 'SecurityError' && shared.value === undefined && !shared.configurable &&
              !Object.getOwnPropertyDescriptor(ServiceWorkerContainer.prototype, 'register').configurable;
          }
          return false;
        }""")
            is True
        )
        assert (await provider.execute("snapshot", {"targetId": opened.target_id})).payload[
            "targetId"
        ] == opened.target_id
        assert hits.count(path) == 1


async def _with_browser_grant(
    provider: _LocalPlaywrightDesktopBrowser,
    action: str,
    parameters: dict[str, object],
    *,
    check: Callable[[], None] = lambda: None,
) -> BrowserProviderResult:
    token = BROWSER_INPUT_GUARD.set(BrowserInputGuard(check, lambda: False, lambda _: None))
    try:
        return await provider.execute(action, parameters)
    finally:
        BROWSER_INPUT_GUARD.reset(token)


@pytest.mark.asyncio
@pytest.mark.parametrize("armed", [True, False])
async def test_extension_can_answer_navigation_confirmation(tmp_path: Path, *, armed: bool) -> None:
    """A navigation modal cannot prevent an authorized answer or expose an unverified document."""
    server = await asyncio.start_server(_make_redirect_handler([]), "127.0.0.1", 0)
    url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/confirm"
    async with server, extension_e2e_harness(tmp_path) as (_hub, _sim, provider):
        tab = await provider.open_tab(focus=True)
        target = {"targetId": tab.target_id}
        answer = {**target, "accept": True}
        if armed:
            assert (await _with_browser_grant(provider, "dialog", answer)).payload["armed"] is True

        result = await _with_browser_grant(provider, "navigate", {**target, "targetUrl": url})
        if armed:
            assert result.payload["url"] == url
        else:
            assert result.payload["interruptedByDialog"] is True
            assert not {"url", "title", "dialog", "snapshot"} & result.payload.keys()
            with pytest.raises(PlaywrightBrowserError, match="admission policy"):
                await provider.execute("snapshot", target)

            def deny() -> None:
                msg = "Control grant revoked"
                raise BrowserInputDeniedError(msg)

            with pytest.raises(BrowserInputDeniedError, match="Control grant revoked"):
                await _with_browser_grant(provider, "dialog", answer, check=deny)
            assert tab.active_dialog is not None
            assert (await _with_browser_grant(provider, "dialog", answer)).payload["resolved"] is True

        assert tab.active_dialog is None
        assert await tab.page.evaluate("window.confirmed") is True
        assert (await provider.execute("snapshot", target)).payload["targetId"] == tab.target_id


@pytest.mark.asyncio
@pytest.mark.parametrize("transition", ["fragment", "document", "unverified-document"])
async def test_extension_batch_rechecks_document_before_next_step(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    transition: str,
) -> None:
    """Continue a batch on a proven document and report only completed steps if proof fails."""
    server = await asyncio.start_server(_make_redirect_handler([]), "127.0.0.1", 0)
    query = "?fragment" if transition == "fragment" else ""
    url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/batch{query}"
    async with server, extension_e2e_harness(tmp_path) as (_hub, _sim, provider):
        tab = await provider.open_tab(focus=True)
        target = {"targetId": tab.target_id}
        await _with_browser_grant(provider, "navigate", {**target, "targetUrl": url})
        if transition == "unverified-document":
            proof = provider._page_admission(tab.page)
            assert isinstance(proof, local_browser_page_guard.BrowserDocumentGuard)
            monkeypatch.setattr(proof, "refresh", AsyncMock())  # Simulate an unavailable native proof.
        result = await _with_browser_grant(
            provider,
            "act",
            {
                **target,
                "request": {
                    "kind": "batch",
                    "steps": [
                        {"kind": "click", "ref": "#advance"},
                        {"kind": "wait", "text": "Next view"},
                        {"kind": "fill", "fields": [{"ref": "#next", "value": "filled"}]},
                    ],
                },
            },
        )
        if transition == "unverified-document":
            assert result.payload["status"] == "error"
            assert result.payload["action_outcome"] == "partial"
            assert result.payload["completedSteps"] in {1, 2}
            assert "snapshot" not in result.payload
            assert await tab.page.locator("#next").input_value() == ""
        else:
            assert result.payload["status"] == "ok"
            assert result.payload["completedSteps"] == 3
            assert await tab.page.locator("#next").input_value() == "filled"


@pytest.mark.asyncio
async def test_extension_rechecks_documents_restored_from_bfcache(tmp_path: Path) -> None:
    """Reattaching on a guarded history entry must not authorize other cached documents."""
    hits: list[str] = []
    server = await asyncio.start_server(_make_redirect_handler(hits), "127.0.0.1", 0)
    base = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
    guarded, unguarded = (f"{base}/{path}" for path in ("guarded", "unguarded"))
    async with (
        server,
        extension_e2e_harness(
            tmp_path,
            extra_chromium_args=("--enable-features=BackForwardCache",),
        ) as (_hub, sim, provider),
    ):
        opened = await provider.open_tab(focus=True)
        [tab_id] = sim.attached_tab_ids
        await opened.page.goto(guarded)
        assert provider._playwright is not None
        await provider._playwright.stop()
        await wait_for_condition(lambda: not provider.running)
        await sim.navigate_as_user(tab_id, unguarded)
        session_id = sim._tab_to_cdp_sid[tab_id]
        await sim._cdp_send(
            "Runtime.evaluate",
            {
                "expression": "addEventListener('pageshow', event => { window.restoredFromCache = event.persisted; })",
            },
            session_id=session_id,
        )
        history = await sim._cdp_send("Page.getNavigationHistory", {}, session_id=session_id)
        [guarded_entry] = [entry for entry in history["entries"] if entry["url"] == guarded]
        await sim._cdp_send("Page.navigateToHistoryEntry", {"entryId": guarded_entry["id"]}, session_id=session_id)
        await wait_for_condition(lambda: sim._target_infos[sim._tab_to_target[tab_id]]["url"] == guarded)

        params = {"targetId": opened.target_id}
        assert (await provider.execute("snapshot", params)).payload["targetId"] == opened.target_id
        tab = provider.registry.tabs[opened.target_id]
        await tab.page.go_forward(wait_until="commit")
        await tab.page.wait_for_function("window.restoredFromCache === true")
        assert tab.page.url == unguarded
        assert not provider.tab_is_admitted(tab)
        await tab.page.evaluate("console.log('unverified history entry')")
        with pytest.raises(PlaywrightBrowserError, match="admission policy"):
            await provider.execute("snapshot", params)
        tabs = (await provider.execute("tabs", {})).payload["tabs"]
        assert isinstance(tabs, list)
        assert all(entry["targetId"] != opened.target_id for entry in tabs)
        assert (await provider.execute("console", {})).payload["entries"] == []
        with pytest.raises(PlaywrightBrowserError, match="admission policy"):
            await provider.execute("focus", params)

        await tab.page.go_back(wait_until="commit")
        assert (await provider.execute("snapshot", params)).payload["targetId"] == opened.target_id
        assert "unverified history entry" not in str((await provider.execute("console", params)).payload["entries"])
        assert await tab.page.evaluate("history.length") == len(history["entries"])
        assert hits.count("/unguarded") == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("landing", "close_opener", "features"),
    [("/allowed", False, ""), ("/r302", False, ""), ("/allowed", True, ""), ("/allowed", True, "noopener")],
)
async def test_cdp_refuses_owned_popup_in_real_chromium(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    landing: str,
    features: str,
    *,
    close_opener: bool,
) -> None:
    """Refuse popups even when their first response comes after the opener has closed."""
    hits: list[str] = []
    request_started, respond = asyncio.Event(), asyncio.Event()
    handle = _make_redirect_handler(hits, hold_allowed=(request_started, respond) if close_opener else None)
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
                    "([url, features]) => { window.open(url, '_blank', features); }",
                    [f"{public}{landing}", features],
                )
                if close_opener:
                    async with asyncio.timeout(5):
                        await request_started.wait()
                        await opener.close()
                    respond.set()
            popup = await popup_info.value
            await wait_for_condition(popup.is_closed)
            if close_opener:
                assert await popup.opener() is None
            assert all(tab.page is not popup for tab in provider.registry.tabs.values())
            assert hits.count(landing) == 1
        finally:
            respond.set()
            await provider.close()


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
        provider = _LocalPlaywrightDesktopBrowser(mode="cdp", output_dir=tmp_path, cdp_url=url)
        try:
            await provider.execute("start", {})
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


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["exception", "non-true", "timeout", "child"])
async def test_owned_page_worker_verification_failure_leaves_it_unadmitted(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    failure: str,
) -> None:
    """Incomplete CDP or child-frame verification is never enough to admit an owned Page."""
    context = _FakeContext()
    provider = _LocalPlaywrightDesktopBrowser(mode="cdp", output_dir=tmp_path, cdp_url="http://localhost:9222")
    provider._browser = _FakeBrowser([context])

    async def send(method: str, _params: object = None) -> dict[str, Any]:
        if method != "Runtime.evaluate":
            return {
                "Page.getFrameTree": {
                    "frameTree": {"frame": {"id": "root"}, "childFrames": [{"frame": {"id": "child"}}]},
                },
                "DOM.getFrameOwner": {"backendNodeId": 1},
                "DOM.describeNode": {"node": {"contentDocument": {"backendNodeId": 2}}},
                "DOM.resolveNode": {"object": {"objectId": "child-document"}},
                "Runtime.getProperties": {"privateProperties": []},
            }.get(method, {})
        if failure == "timeout":
            await asyncio.Event().wait()
        return {
            "exception": {"exceptionDetails": {}, "result": {"value": True}},
            "non-true": {"result": {"value": 1}},
        }.get(failure, {"result": {"value": True}})

    session = Mock(send=AsyncMock(side_effect=send), detach=AsyncMock(), on=Mock())
    identity = Mock(send=AsyncMock(return_value={"targetInfo": {"targetId": "owned"}}), detach=AsyncMock())
    monkeypatch.setattr(context, "new_cdp_session", AsyncMock(side_effect=[identity, session]))
    monkeypatch.setattr(local_browser_page_guard, "_WORKER_BLOCK_TIMEOUT_SECONDS", 0.05)
    page = await context.new_page()
    if failure == "child":
        page.frames.append(Mock())
    provider.registry.register(page)
    try:
        await provider.sync_contexts()
        [target_id] = provider.registry.tabs
        with pytest.raises(PlaywrightBrowserError, match="admission policy"):
            await provider.execute("snapshot", {"targetId": target_id})
        assert await provider.list_tabs() == ([], False)
        session.detach.assert_awaited_once()
    finally:
        await provider.close()


@pytest.mark.asyncio
async def test_worker_script_rejects_conflicting_own_property_in_real_chromium(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A conflicting own property cannot be hidden by locking only the prototype."""
    server = await asyncio.start_server(_make_redirect_handler([]), "127.0.0.1", 0)
    url = f"http://{_PUBLIC_HOST}:{server.sockets[0].getsockname()[1]}"
    _patch_fake_dns(monkeypatch, {_PUBLIC_HOST: "93.184.216.34"})
    args = _chromium_args(f"--unsafely-treat-insecure-origin-as-secure={url}")
    async with server, _launch_cdp_chromium(tmp_path, f"{url}/user", name="worker-conflict", extra_args=args) as cdp:
        provider = _LocalPlaywrightDesktopBrowser(mode="cdp", output_dir=tmp_path, cdp_url=cdp)
        try:
            await provider.execute("start", {})
            _, page = await _wait_for_user_tab(provider)
            await page.evaluate("""() => { Object.defineProperty(navigator.serviceWorker, "register", {
                value: () => {}, writable: false, configurable: false,
            }); }""")
            session = await page.context.new_cdp_session(page)
            try:
                with pytest.raises(RuntimeError, match="verify the desktop browser worker guard"):
                    await local_browser_page_guard._evaluate_proof(session, BROWSER_WORKER_BLOCK_SCRIPT)
            finally:
                await session.detach()
        finally:
            await provider.close()
