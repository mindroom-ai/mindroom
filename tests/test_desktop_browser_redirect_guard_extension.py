"""Real Chromium redirect guards through the simulated extension's native-messaging socket.

The Unix socket is deliberately visible to TIA as a possible connection to a worker.
"""

from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack
from typing import TYPE_CHECKING

import pytest
from playwright.async_api import async_playwright

from mindroom.browser.input_authority import BROWSER_INPUT_GUARD, BrowserInputGuard
from mindroom.desktop.browser_contract import PlaywrightActionOutcomeUnknownError, PlaywrightBrowserError
from mindroom.desktop.local_browser import _LocalPlaywrightDesktopBrowser
from tests.desktop_extension_sim import extension_e2e_harness, wait_for_condition
from tests.support.playwright_browser import playwright_driver_only  # noqa: F401 - pytest fixture
from tests.test_desktop_browser_redirect_guard import (
    _CHILD_HOST,
    _PERMISSIVE_OUTCOMES,
    _PUBLIC_HOST,
    _REDIRECT_CODES,
    _STRICT_OUTCOMES,
    _chromium_args,
    _make_redirect_handler,
    _redirect_outcomes,
    _secret_hits,
)
from tests.test_desktop_local_browser import _launch_cdp_chromium, _patch_fake_dns

if TYPE_CHECKING:
    from pathlib import Path

    from playwright.async_api import Frame

    from mindroom.desktop.browser_contract import BrowserProviderResult
    from tests.desktop_extension_sim import SimulatedChromeExtension

pytestmark = pytest.mark.usefixtures("playwright_driver_only")

_REMEMBER_CACHE_RESTORE = "addEventListener('pageshow', event => { window.restoredFromCache = event.persisted; })"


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
