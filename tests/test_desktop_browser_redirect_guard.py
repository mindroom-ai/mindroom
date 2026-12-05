"""Redirect-hop, worker, and readback guards for agent-owned desktop browser tabs in cdp and extension modes."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock

import pytest

from mindroom.browser.fetch_guard import browser_redirect_hop_blocked
from mindroom.desktop.browser_contract import PlaywrightBrowserError
from mindroom.desktop.local_browser import _LocalPlaywrightDesktopBrowser
from tests.desktop_extension_sim import extension_e2e_harness, wait_for_condition
from tests.test_desktop_local_browser import _launch_cdp_chromium, _patch_fake_dns, _probe_page_fetch

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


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


def _host_rule() -> str:
    return f"--host-resolver-rules=MAP {_PUBLIC_HOST} 127.0.0.1"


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
    fetched = await _probe_page_fetch(page, redirect_url)
    outcomes.append("fetch:blocked" if fetched.startswith("blocked:") else f"fetch:{fetched[:6]}")
    try:
        navigated = await provider.execute("navigate", {"targetId": target_id, "targetUrl": redirect_url})
        outcomes.append(f"navigate:{navigated.payload['title']}")
    except PlaywrightBrowserError as exc:
        outcomes.append("navigate:leaked" if _PRIVATE_TITLE in str(exc) else "navigate:blocked")
    return outcomes


@pytest.mark.asyncio
async def test_redirect_hop_check_only_blocks_redirects_to_disallowed_destinations() -> None:
    """Only paused redirect hops are checked, missing URLs fail closed, and the loopback opt-in is honored."""
    loopback_hop = {"redirectedRequestId": "job-1.0", "request": {"url": "http://127.0.0.1:9/secret"}}
    assert await browser_redirect_hop_blocked(loopback_hop) is True
    assert await browser_redirect_hop_blocked(loopback_hop, allow_loopback=True) is False
    assert await browser_redirect_hop_blocked({"request": {"url": "http://127.0.0.1:9/secret"}}) is False
    assert await browser_redirect_hop_blocked({"redirectedRequestId": "job-1.0"}) is True
    public_hop = {"redirectedRequestId": "job-1.0", "request": {"url": "http://93.184.216.34/page"}}
    assert await browser_redirect_hop_blocked(public_hop) is False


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


@pytest.mark.asyncio
@pytest.mark.parametrize("code", _REDIRECT_CODES)
async def test_cdp_owned_tab_blocks_redirect_hops_to_loopback_in_real_chromium(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    code: int,
) -> None:
    """Real Chromium in cdp mode fails loopback redirect hops for navigations and fetches unless loopback is allowed."""
    hits: list[str] = []
    server = await asyncio.start_server(_make_redirect_handler(hits), "127.0.0.1", 0)
    public = f"http://{_PUBLIC_HOST}:{server.sockets[0].getsockname()[1]}"
    _patch_fake_dns(monkeypatch, {_PUBLIC_HOST: "93.184.216.34"})
    try:
        async with _launch_cdp_chromium(
            tmp_path,
            "about:blank",
            name=f"r{code}",
            extra_args=(_host_rule(),),
        ) as cdp_url:
            results: dict[bool, tuple[list[str], list[str]]] = {}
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
                    outcomes = await _redirect_outcomes(provider, public, code)
                    results[allow_loopback] = (outcomes, _secret_hits(hits))
                finally:
                    await provider.close()
    finally:
        server.close()
        await server.wait_closed()

    assert results[False] == (["open:blocked", "fetch:blocked", "navigate:blocked"], [])
    # Permissive control: the same redirects reach the loopback server and its title is returned.
    assert results[True] == (
        [f"open:{_PRIVATE_TITLE}", "fetch:ok:200", f"navigate:{_PRIVATE_TITLE}"],
        ["/secret", "/secret", "/secret"],
    )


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
    extra_args = (_host_rule(), f"--unsafely-treat-insecure-origin-as-secure={public}")
    try:
        async with _launch_cdp_chromium(tmp_path, f"{public}/user", name="sw", extra_args=extra_args) as cdp_url:
            provider = _LocalPlaywrightDesktopBrowser(mode="cdp", output_dir=tmp_path / "out", cdp_url=cdp_url)
            try:
                await provider.execute("start", {})
                user_id, user_tab = next(
                    (target_id, tab) for target_id, tab in provider.registry.tabs.items() if "/user" in tab.page.url
                )
                user_page = user_tab.page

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
            extra_chromium_args=(_host_rule(),),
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

    assert results[False] == ([["open:blocked", "fetch:blocked", "navigate:blocked"]] * 4, [])
    assert results[True] == (
        [[f"open:{_PRIVATE_TITLE}", "fetch:ok:200", f"navigate:{_PRIVATE_TITLE}"]] * 4,
        ["/secret"] * 12,
    )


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
        async with _launch_cdp_chromium(tmp_path, "about:blank", name="popup", extra_args=(_host_rule(),)) as cdp_url:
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
                    async with opener.expect_popup() as popup_info:
                        await opener.evaluate("(url) => { window.open(url); }", f"{public}/r302")
                    popup = await popup_info.value
                    await wait_for_condition(lambda popup=popup, provider=provider: popup in provider.owned_pages)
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
