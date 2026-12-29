"""End-to-end tests of ExtensionCDPRelay + LocalPlaywrightDesktopBrowser(mode='extension') on real Chromium."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock, Mock
from urllib.parse import urlsplit

import httpx
import pytest
from PIL import Image
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import async_playwright

from mindroom.browser.cdp_session import detach_cdp_session
from mindroom.browser.page_controller import BrowserTabRegistry
from mindroom.browser.page_snapshot import give_chromium_a_short_tmpdir, record_active_dialog
from mindroom.desktop.browser_contract import PlaywrightBrowserError
from mindroom.desktop.browser_extension_hub import BrowserExtensionHub, ExtensionPeer, ExtensionRPCError
from mindroom.desktop.browser_extension_install import _bundled_browser_extension_dir
from mindroom.desktop.extension_cdp_relay import ExtensionCDPRelay
from mindroom.desktop.filesystem import DesktopFilesystem
from mindroom.desktop.local_browser import _LocalPlaywrightDesktopBrowser
from mindroom.desktop.local_browser_extension import ExtensionBrowserController
from tests.desktop_extension_sim import (
    SimulatedChromeExtension,
    extension_e2e_harness,
    find_chromium_binary,
    launch_headless_chromium,
    start_fixture_http_server,
    wait_for_condition,
)
from tests.test_desktop_local_browser import (
    _FakeBrowser,
    _FakeContext,
    _FakePage,
    _make_loopback_http_ws_handler,
    _patch_fake_dns,
    _probe_page_fetch,
    _probe_page_websocket,
    _stop_cdp_chromium,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from playwright.async_api import Browser, CDPSession, Frame, Page

    from mindroom.desktop.browser_contract import BrowserProviderResult

_FIXTURE_HTML = """<!doctype html>
<html>
<head><title>MindRoom Extension Fixture</title></head>
<body>
  <h1 id="heading">Hello Extension</h1>
  <input id="name-input" type="text" placeholder="Your name" />
  <button id="log-btn" onclick="console.log('clicked-log:' + document.getElementById('name-input').value)">Log</button>
  <input id="file-input" type="file" />
  <canvas id="noise" width="900" height="700"></canvas>
  <script>
    const c = document.getElementById('noise');
    const ctx = c.getContext('2d');
    const img = ctx.createImageData(c.width, c.height);
    let seed = 1337;
    for (let i = 0; i < img.data.length; i += 4) {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      img.data[i] = seed & 255;
      img.data[i + 1] = (seed >>> 8) & 255;
      img.data[i + 2] = (seed >>> 16) & 255;
      img.data[i + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  </script>
</body>
</html>"""


@pytest.fixture(scope="module", autouse=True)
def _playwright_browser_env() -> Iterator[None]:
    """Resolve the real browser cache before the function-scoped HOME isolation."""
    with pytest.MonkeyPatch.context() as patch:
        if not os.environ.get("PLAYWRIGHT_BROWSERS_PATH"):
            if sys.platform == "darwin":
                cache = Path.home() / "Library" / "Caches"
            elif os.name == "nt":
                cache = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
            else:
                cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
            patch.setenv("PLAYWRIGHT_BROWSERS_PATH", str((cache / "ms-playwright").absolute()))
        if "MINDROOM_TEST_BROWSER_EXECUTABLE" not in os.environ and (browser := find_chromium_binary()):
            patch.setenv("MINDROOM_TEST_BROWSER_EXECUTABLE", browser)
        yield


def _listed_tabs(result: BrowserProviderResult) -> list[dict[str, Any]]:
    tabs = result.payload["tabs"]
    assert isinstance(tabs, list)
    return tabs


async def _verify_artifacts_and_lifecycle(
    provider: _LocalPlaywrightDesktopBrowser,
    sim: SimulatedChromeExtension,
    *,
    pre_id: str,
    http_port: int,
    sample_upload: Path,
) -> None:
    shot = await provider.execute("screenshot", {"targetId": pre_id, "fullPage": True})
    assert shot.image is not None
    assert len(shot.image.content) > 400 * 1024
    assert sim.chunked_frames_sent >= 2
    with Image.open(io.BytesIO(shot.image.content)) as img:
        assert img.format == "PNG"

    console = await provider.execute("console", {"targetId": pre_id})
    entries = console.payload["entries"]
    assert isinstance(entries, list)
    assert any("clicked-log:Ada" in str(entry.get("text")) for entry in entries)

    pdf_path = Path(str((await provider.execute("pdf", {"targetId": pre_id})).payload["path"]))
    assert pdf_path.read_bytes().startswith(b"%PDF-")
    assert stat.S_IMODE(pdf_path.stat().st_mode) == 0o600

    await provider.execute("upload", {"targetId": pre_id, "paths": [str(sample_upload)], "ref": "#file-input"})
    uploaded = await provider.execute(
        "act",
        {
            "targetId": pre_id,
            "request": {"kind": "evaluate", "fn": "() => document.getElementById('file-input').files[0].name"},
        },
    )
    assert uploaded.payload["result"] == "report.txt"

    nav = await provider.execute("navigate", {"targetId": pre_id, "targetUrl": f"http://127.0.0.1:{http_port}/second"})
    assert nav.payload["targetId"] == pre_id
    assert nav.payload["title"] == "Second Tab"

    opened = await provider.execute("open", {"targetUrl": f"http://127.0.0.1:{http_port}/fixture"})
    opened_id = str(opened.payload["targetId"])
    assert opened_id != pre_id
    assert provider.registry.tabs[opened_id].owns_tab
    await provider.execute("close", {"targetId": opened_id})
    assert opened_id in provider.registry.retired_target_ids
    with pytest.raises(PlaywrightBrowserError, match="not found or is already closed"):
        await provider.execute("snapshot", {"targetId": opened_id})


async def _assert_unattached_close(
    provider: _LocalPlaywrightDesktopBrowser,
    sim: SimulatedChromeExtension,
    second_id: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Invalid requests and rejected removes leave the unattached tab available."""
    close_request = {"kind": "close", "targetId": second_id}
    with pytest.raises(PlaywrightBrowserError, match="settle_ms"):
        await provider.execute("act", {"request": {**close_request, "settle_ms": "bad"}})
    dispatch = sim._dispatch_tab_rpc

    async def refuse_remove(method: str, tab_id: int) -> dict[str, Any]:
        if method == "tabs.remove":
            msg = "Browser refused to close the tab."
            raise RuntimeError(msg)
        return await dispatch(method, tab_id)

    with monkeypatch.context() as patch:
        patch.setattr(sim, "_dispatch_tab_rpc", refuse_remove)
        with pytest.raises(PlaywrightBrowserError, match="refused to close"):
            await provider.execute("close", {"targetId": second_id})
    assert second_id not in provider.registry.retired_target_ids
    assert provider._playwright is not None
    await provider._playwright.stop()
    await wait_for_condition(lambda: not provider.running)
    list_calls = sim.list_tabs_calls
    # Closing is the first action after reset: rebuild the catalog, but never attach to the tab.
    assert (await provider.execute("act", {"request": close_request})).payload["targetId"] == second_id
    assert sim.list_tabs_calls == list_calls + 1
    assert sim.attach_calls == 0
    assert second_id in provider.registry.retired_target_ids


@pytest.mark.asyncio
async def test_extension_attached_close_retries_tabs_api_on_the_same_target(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A refused close is reported immediately and does not discard the active tab or its ownership."""
    async with extension_e2e_harness(tmp_path) as (_hub, sim, provider):
        await provider.execute("start", {})
        with pytest.raises(PlaywrightBrowserError, match="No live desktop browser tab is currently active"):
            await provider.execute("close", {})
        tab = await provider.open_tab(focus=False)
        target_id = tab.target_id
        await provider.execute("focus", {"targetId": target_id})
        page_close = AsyncMock(side_effect=AssertionError("Extension close must not call Page.close()"))
        monkeypatch.setattr(tab.page, "close", page_close)
        dispatch = sim._dispatch_tab_rpc
        removes: list[int] = []

        async def refuse_first_remove(method: str, tab_id: int) -> dict[str, Any]:
            if method == "tabs.remove":
                removes.append(tab_id)
                if len(removes) == 1:
                    msg = "Browser refused to close the tab."
                    raise RuntimeError(msg)
            return await dispatch(method, tab_id)

        monkeypatch.setattr(sim, "_dispatch_tab_rpc", refuse_first_remove)
        with pytest.raises(PlaywrightBrowserError, match="refused to close"):
            await asyncio.wait_for(provider.execute("close", {}), timeout=3)
        assert provider.registry.tabs[target_id] is tab
        assert tab.owns_tab
        assert target_id not in provider.registry.retired_target_ids
        closed = await provider.execute("act", {"request": {"kind": "close", "targetId": target_id}})
        assert closed.payload["targetId"] == target_id
        assert target_id in provider.registry.retired_target_ids
        assert target_id not in provider.registry.tabs
        assert len(removes) == 2
        assert removes[0] == removes[1]
        page_close.assert_not_called()
        with pytest.raises(PlaywrightBrowserError, match="not found or is already closed"):
            await provider.execute("close", {"targetId": target_id})
        assert len(removes) == 2


async def _assert_pause_resume_preserves_chrome_target(
    provider: _LocalPlaywrightDesktopBrowser,
    sim: SimulatedChromeExtension,
    target: str,
) -> None:
    assert provider._extension is not None
    relay = provider._extension.relay
    assert relay is not None
    old = provider.registry.tabs[target].page
    cdp = await old.context.new_cdp_session(old)
    try:
        real_target = (await cdp.send("Page.getFrameTree"))["frameTree"]["frame"]["id"]
        tab_id = next(
            chrome_id for chrome_id in sim.attached_tab_ids if relay._tab_sessions[chrome_id].target_id == real_target
        )
        old_session = relay._tab_sessions[tab_id].session_id
        await sim.trigger_user_detach_tab(tab_id)
        await wait_for_condition(old.is_closed)
        await sim.trigger_user_attach_tab(tab_id)
        await wait_for_condition(lambda: target in provider.registry.tabs)
        assert provider._extension.relay is relay
        successor = relay._tab_sessions[tab_id]
        assert successor.target_id == real_target
        assert successor.session_id != old_session
        assert provider.registry.tabs[target].page is not old
        assert await provider._extension.bind_new_page(old, relay) is None
        with pytest.raises(PlaywrightError, match=r"closed|Session with given id not found"):
            await cdp.send("Page.getFrameTree")
        with pytest.raises(ExtensionRPCError, match="Session with given id not found"):
            await relay._handle_session_command(old_session, "Page.getFrameTree", {})
        await relay._handle_root_command("Target.detachFromTarget", {"sessionId": old_session, "targetId": real_target})
        assert relay.tab_for_page_identity(real_target, successor.session_id) == tab_id
        snapshot = await provider.execute("snapshot", {"targetId": target})
        assert snapshot.payload["title"] == "MindRoom Extension Fixture"
    finally:
        await detach_cdp_session(cdp, fast=True)


@pytest.mark.asyncio
async def test_extension_e2e_lazy_attach_chunked_screenshot_pdf_upload_and_close(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real Chromium + Playwright exercises zero-attach discovery, lazy attach ID reuse, >512KiB chunking, console/PDF/upload, and close."""
    runner, http_port = await start_fixture_http_server(
        {"/fixture": _FIXTURE_HTML, "/second": "<html><title>Second Tab</title><body>Two</body></html>"},
    )
    allowed_root = tmp_path / "allowed"
    allowed_root.mkdir()
    sample_upload = allowed_root / "report.txt"
    sample_upload.write_text("upload-body", encoding="utf-8")
    filesystem = DesktopFilesystem((allowed_root,))
    try:
        async with extension_e2e_harness(
            tmp_path,
            initial_url=f"http://127.0.0.1:{http_port}/fixture",
            filesystem=filesystem,
        ) as (_hub, sim, provider):
            await sim.create_unattached_tab(f"http://127.0.0.1:{http_port}/second")
            await sim.create_unattached_tab(f"http://127.0.0.1:{http_port}/second?unused")

            # 1. status & tabs auto-connect relay with ZERO debugger sessions attached.
            status = await provider.execute("status", {})
            assert status.payload["running"] is True
            assert status.payload["stable_targeting"] is True
            assert status.payload["parallel_explicit_targets"] is True
            assert sim.attach_calls == 0
            assert sim.attached_tab_ids == set()

            tabs = _listed_tabs(await provider.execute("tabs", {}))
            fixture_tab = next(t for t in tabs if "/fixture" in t["url"])
            second_tab = next(t for t in tabs if t["url"].endswith("/second"))
            unused_id = next(str(t["targetId"]) for t in tabs if t["url"].endswith("?unused"))
            assert fixture_tab["attached"] is False
            assert second_tab["attached"] is False
            pre_id, second_id = str(fixture_tab["targetId"]), str(second_tab["targetId"])
            assert re.fullmatch(r"[0-9a-f]{12}", pre_id)

            # 2. Close directly without attaching a debugger, only after full request validation.
            await _assert_unattached_close(provider, sim, unused_id, monkeypatch)

            # 3. Lazy attach via snapshot/focus/act preserves the EXACT same targetId.
            fixture, second = await asyncio.gather(
                provider.execute("snapshot", {"targetId": pre_id}),
                provider.execute("snapshot", {"targetId": second_id}),
            )
            assert fixture.payload["title"] == "MindRoom Extension Fixture"
            assert second.payload["title"] == "Second Tab"
            assert sim.attach_calls == 2
            assert provider.registry.active_target_id is None
            tabs_after = _listed_tabs(await provider.execute("tabs", {}))
            assert next(t for t in tabs_after if t["targetId"] == pre_id)["attached"] is True

            await _assert_pause_resume_preserves_chrome_target(provider, sim, pre_id)
            assert (await provider.execute("focus", {"targetId": pre_id})).payload["targetId"] == pre_id
            await provider.execute(
                "act",
                {
                    "targetId": pre_id,
                    "request": {"kind": "fill", "fields": [{"selector": "#name-input", "value": "Ada"}]},
                },
            )
            await provider.execute("act", {"targetId": pre_id, "request": {"kind": "click", "ref": "#log-btn"}})
            await provider.execute(
                "act",
                {"targetId": pre_id, "request": {"kind": "resize", "width": 1000, "height": 800}},
            )
            eval_res = await provider.execute(
                "act",
                {
                    "targetId": pre_id,
                    "request": {"kind": "evaluate", "fn": "() => document.getElementById('name-input').value"},
                },
            )
            assert eval_res.payload["result"] == "Ada"

            await _verify_artifacts_and_lifecycle(
                provider,
                sim,
                pre_id=pre_id,
                http_port=http_port,
                sample_upload=sample_upload,
            )
            await provider.execute("stop", {})
            assert sim.detach_all_calls >= 1
            assert sim.attached_tab_ids == set()
    finally:
        filesystem.close()
        await runner.cleanup()


@pytest.mark.asyncio
async def test_extension_e2e_dialog_protection_oopif_child_sessions_and_private_network_guard(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Extension mode preserves unarmed dialogs on user tabs, routes cross-origin OOPIFs, and blocks private fetches on owned tabs."""
    child_runner, child_port = await start_fixture_http_server(
        {"/child": "<html><title>Child</title><body><p id='child-text'>from-oopif-frame</p></body></html>"},
    )
    parent_html = (
        f"<html><title>Parent</title><body><h1>Parent</h1>"
        f"<iframe id='xorigin' src='http://localhost:{child_port}/child'></iframe></body></html>"
    )
    parent_runner, parent_port = await start_fixture_http_server(
        {"/parent": parent_html, "/user": "<html><title>User</title><body>User Tab</body></html>"},
    )
    server_hits: list[bytes] = []
    tcp_server = await asyncio.start_server(_make_loopback_http_ws_handler(server_hits), "127.0.0.1", 0)
    local_guard_port = tcp_server.sockets[0].getsockname()[1]
    _patch_fake_dns(monkeypatch, {"private-ext.example.test": "127.0.0.1"})

    try:
        async with extension_e2e_harness(tmp_path, initial_url=f"http://127.0.0.1:{parent_port}/user") as (
            hub,
            sim,
            provider,
        ):
            # 1. Dialog protection on lazily attached pre-existing user tab: unarmed alert is NOT auto-dismissed.
            user_tab = next(t for t in _listed_tabs(await provider.execute("tabs", {})) if "/user" in t["url"])
            user_id = str(user_tab["targetId"])
            await provider.execute("focus", {"targetId": user_id})
            tab_page = provider.registry.tabs[user_id].page
            seen_unarmed: list[Any] = []
            tab_page.once("dialog", lambda dialog: seen_unarmed.append(dialog))
            await tab_page.evaluate("() => { setTimeout(() => { window._a = alert('stay'); }, 10); }")
            await wait_for_condition(lambda: len(seen_unarmed) == 1)
            await seen_unarmed[0].dismiss()

            await provider.execute("dialog", {"targetId": user_id, "accept": True, "promptText": "accepted-value"})
            prompt_res = await provider.execute(
                "act",
                {"targetId": user_id, "request": {"kind": "evaluate", "fn": "() => prompt('say?')"}},
            )
            assert prompt_res.payload["result"] == "accepted-value"

            # 2. Cross-origin iframe (127.0.0.1 -> localhost) routes real Chromium OOPIF child sessions!
            opened = await provider.execute("open", {"targetUrl": f"http://127.0.0.1:{parent_port}/parent"})
            parent_page = provider.registry.tabs[str(opened.payload["targetId"])].page
            child_text = await parent_page.frame_locator("#xorigin").locator("#child-text").text_content(timeout=10_000)
            assert child_text == "from-oopif-frame"
            assert sim.child_sessions_seen
            assert sim.child_commands_routed >= 1
            await provider.execute("stop", {})

            # 3. Strict mode (allow_private_networks=False) blocks loopback WS and private-DNS HTTP on owned tab!
            strict_provider = _LocalPlaywrightDesktopBrowser(
                mode="extension",
                output_dir=tmp_path / "strict-out",
                allow_private_networks=False,
                extension_hub=hub,
            )
            try:
                await strict_provider.execute("start", {})
                guarded_page = (await strict_provider.open_tab(focus=True)).page
                await guarded_page.set_content("<html><body>strict-ext-tab</body></html>")
                expected_close = {"event": "close", "code": 1008, "reason": "Destination blocked"}
                assert (
                    await _probe_page_websocket(guarded_page, f"ws://127.0.0.1:{local_guard_port}/ws") == expected_close
                )
                assert (
                    await _probe_page_fetch(guarded_page, f"http://private-ext.example.test:{local_guard_port}/secret")
                ).startswith("blocked:")
                assert server_hits == []
            finally:
                await strict_provider.close()
    finally:
        tcp_server.close()
        await tcp_server.wait_closed()
        await parent_runner.cleanup()
        await child_runner.cleanup()


async def _stop_with_unclosable_tab(
    provider: _LocalPlaywrightDesktopBrowser,
    sim: SimulatedChromeExtension,
    target_id: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Simulate a failed removal during Stop and confirm that reconnect doesn't lose ownership."""
    assert provider._extension is not None
    chrome_id = provider._extension._target_id_to_chrome_tab[target_id]
    group = sim.tab_group_id(chrome_id)
    dispatch = sim._dispatch_tab_rpc
    refused = []

    async def refuse_remove(method: str, tab_id: int) -> dict[str, Any]:
        if method == "tabs.remove" and tab_id == chrome_id:
            refused.append(tab_id)
            msg = "Browser refused to close the tab."
            raise RuntimeError(msg)
        return await dispatch(method, tab_id)

    with monkeypatch.context() as patch:
        patch.setattr(sim, "_dispatch_tab_rpc", refuse_remove)
        await provider.execute("stop", {})
    assert refused == [chrome_id]
    assert target_id not in provider.registry.retired_target_ids
    assert sim.tab_group_id(chrome_id) == group
    with pytest.raises(PlaywrightBrowserError, match="not running"):
        await provider.execute("close", {"targetId": target_id})
    started = await provider.execute("start", {})
    assert all(tab["targetId"] != target_id for tab in _listed_tabs(started))  # Not observed before readmission.


@pytest.mark.asyncio
@pytest.mark.parametrize("explicit_stop", [False, True], ids=["driver-exit", "close-refused-on-stop"])
async def test_extension_e2e_restores_owned_tab_guards_after_reconnect(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    explicit_stop: bool,
) -> None:
    """Reattaching the same agent-created tab restores ownership and both network guards."""
    server_hits: list[bytes] = []
    server = await asyncio.start_server(_make_loopback_http_ws_handler(server_hits), "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    probe_url = f"http://127.0.0.1:{port}/probe"
    try:
        async with extension_e2e_harness(tmp_path, allow_private_networks=False) as (_hub, sim, provider):
            assert provider.capabilities()["allow_loopback"] is False
            started = await provider.execute("start", {})
            user_id = _listed_tabs(started)[0]["targetId"]
            await provider.execute("snapshot", {"targetId": user_id})
            assert await _probe_page_fetch(provider.registry.tabs[user_id].page, probe_url) == "ok:200:ok"
            server_hits.clear()

            # Creates a real agent-owned tab through tabs.create; leave it blank under the strict URL policy.
            opened = await provider.open_tab(focus=True)
            page, target_id = opened.page, opened.target_id
            tabs = _listed_tabs(await provider.execute("tabs", {}))
            assert next(tab for tab in tabs if tab["targetId"] == target_id)["owned"] is True
            assert (await _probe_page_fetch(page, probe_url)).startswith("blocked:")
            assert server_hits == []

            if explicit_stop:
                await _stop_with_unclosable_tab(provider, sim, target_id, monkeypatch)
            else:
                assert provider._playwright is not None
                await provider._playwright.stop()
                await wait_for_condition(lambda: not provider.running)
            assert not provider.registry.tabs

            probe = await provider.execute(
                "act",
                {
                    "targetId": target_id,
                    "request": {
                        "kind": "evaluate",
                        "fn": f"() => fetch({json.dumps(probe_url)}).then(() => 'reachable', () => 'blocked')",
                    },
                },
            )
            assert probe.payload["result"] == "blocked"
            snapshot = await provider.execute("snapshot", {"targetId": target_id})
            assert snapshot.payload["targetId"] == target_id
            tab = provider.registry.tabs[target_id]
            assert tab.page is not page
            assert tab.owns_tab is True
            assert await _probe_page_websocket(tab.page, f"ws://127.0.0.1:{port}/ws") == {
                "event": "close",
                "code": 1008,
                "reason": "Destination blocked",
            }
            assert server_hits == []
    finally:
        server.close()
        await server.wait_closed()


@pytest.mark.asyncio
async def test_page_guard_callers_share_inflight_installation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Finish installing the shared guards even if one caller is cancelled."""
    installing, waiting, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def install_guards(*_args: object, **_kwargs: object) -> None:
        installing.set()
        await release.wait()

    install = AsyncMock(side_effect=install_guards)
    monkeypatch.setattr("mindroom.desktop.local_browser.install_browser_page_guards", install)
    cdp = Mock(
        send=AsyncMock(return_value={"targetInfo": {"targetId": "fresh"}}),
        detach=AsyncMock(),
    )
    page = cast(
        "Page",
        Mock(
            url="about:blank",
            is_closed=Mock(return_value=False),
            context=Mock(new_cdp_session=AsyncMock(return_value=cdp)),
        ),
    )
    provider = _LocalPlaywrightDesktopBrowser(
        mode="cdp",
        output_dir=tmp_path,
        cdp_url="http://localhost:9222",
    )

    tab = provider.registry.tabs[provider.registry.register(page)]
    provider._cdp_targets.targets.owned.add("fresh")
    provider._admission_task(tab)

    async def join_installation() -> None:
        waiting.set()
        await provider.ensure_tab_admitted(tab)

    try:
        async with asyncio.timeout(5), asyncio.TaskGroup() as tasks:
            first = tasks.create_task(provider.ensure_tab_admitted(tab))
            await installing.wait()
            second = tasks.create_task(join_installation())
            await waiting.wait()
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
            assert not second.done()
            release.set()
    finally:
        release.set()
        await provider.close()

    install.assert_awaited_once()


@pytest.mark.asyncio
async def test_extension_e2e_refuses_owned_popup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An explicitly owned popup is never announced, even after the opener is gone."""
    server = await asyncio.start_server(_make_loopback_http_ws_handler([]), "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    popup_url = f"http://127.0.0.1:{port}/popup"
    async with server, extension_e2e_harness(tmp_path) as (_hub, sim, provider):
        opener = await provider.open_tab(focus=True)
        [opener_tab_id] = sim.attached_tab_ids
        assert provider._extension is not None
        relay = provider._extension.relay
        assert relay is not None
        announce = Mock(wraps=relay._emit_attached)
        monkeypatch.setattr(relay, "_emit_attached", announce)

        async def close_before_event() -> None:
            await provider.execute("close", {"targetId": opener.target_id})
            assert opener_tab_id not in relay._tab_sessions

        await opener.page.evaluate("url => { window.open(url); }", popup_url)
        popup = await sim.attach_agent_popup(
            opener_tab_id,
            popup_url,
            before_announce=close_before_event,
        )
        await wait_for_condition(lambda: popup not in sim._tab_to_target)
        assert all(call.args[0].chrome_tab_id != popup for call in announce.call_args_list)
        assert all("/popup" not in tab["url"] for tab in _listed_tabs(await provider.execute("tabs", {})))


@pytest.mark.asyncio
async def test_extension_e2e_unproved_reattach_is_not_reloaded(tmp_path: Path) -> None:
    """Legacy attach without ownership fields must not expose or reload an unstamped document."""
    hits: list[bytes] = []
    server = await asyncio.start_server(_make_loopback_http_ws_handler(hits), "127.0.0.1", 0)
    url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/"
    async with server, extension_e2e_harness(tmp_path) as (_hub, sim, provider):
        opened = await provider.open_tab(focus=True)
        [chrome_id] = sim.attached_tab_ids
        assert provider._playwright is not None
        await provider._playwright.stop()
        await wait_for_condition(lambda: not provider.running)
        await sim.navigate_as_user(chrome_id, url)
        await provider.execute("start", {})
        before = sim.list_tabs_calls
        await sim.trigger_user_attach_tab(chrome_id, include_ownership=False)
        await wait_for_condition(lambda: opened.target_id in provider.registry.tabs)
        with pytest.raises(PlaywrightBrowserError, match="admission policy"):
            await provider.execute("snapshot", {"targetId": opened.target_id})
        assert provider.registry.tabs[opened.target_id].page.url == url
        assert sum(b"GET / " in hit for hit in hits) == 1
        assert sim.list_tabs_calls == before + 1


@pytest.mark.asyncio
async def test_extension_relay_security_user_attach_id_reuse_and_peer_disconnect(tmp_path: Path) -> None:
    """Relay rejects Origin/wrong-token/json-version/concurrent-WS, preserves ID on user attach, and recovers after peer disconnect."""
    runner, http_port = await start_fixture_http_server(
        {"/page": "<html><title>User Tab</title><body>Hi</body></html>"},
    )
    try:
        async with extension_e2e_harness(tmp_path, initial_url=f"http://127.0.0.1:{http_port}/page") as (
            hub,
            sim,
            provider,
        ):
            user_tab = next(t for t in _listed_tabs(await provider.execute("tabs", {})) if "/page" in t["url"])
            assert user_tab["attached"] is False
            pre_id = str(user_tab["targetId"])

            # 1. Verify loopback relay HTTP/WS security controls while Playwright is connected.
            assert provider._extension is not None
            assert provider._extension.relay is not None
            parsed = urlsplit(provider._extension.relay.ws_url)
            http_base = f"http://{parsed.netloc}"
            async with httpx.AsyncClient(trust_env=False) as client:
                assert (await client.get(f"{http_base}/json/version")).status_code == 404
                assert (await client.get(f"{http_base}/devtools/browser/wrong-token")).status_code == 404
                assert (await client.get(f"{http_base}/devtools/browser/%C3%A9")).status_code == 404
                assert (
                    await client.get(f"{http_base}{parsed.path}", headers={"Origin": "https://evil.example"})
                ).status_code == 403
                assert (await client.get(f"{http_base}{parsed.path}")).status_code == 409

            # 2. Proactive popup attach (`extension.userAttachTab`) reuses the exact unattached targetId.
            await sim.trigger_user_attach_tab(provider._extension.unattached_tab_ids[pre_id])
            await wait_for_condition(lambda: pre_id in provider.registry.tabs)
            await provider.ensure_tab_admitted(provider.registry.tabs[pre_id])
            tabs_after = _listed_tabs(await provider.execute("tabs", {}))
            assert next(t for t in tabs_after if t["targetId"] == pre_id)["attached"] is True

            # 3. A dead Playwright driver must not require the caller to rediscover targets.
            assert provider._playwright is not None
            await provider._playwright.stop()
            await wait_for_condition(lambda: not provider.running)
            assert (await provider.execute("snapshot", {"targetId": pre_id})).payload["targetId"] == pre_id

            # 4. The same target also works after an EOF and replacement hello from the same browser.
            await sim.disconnect_uds()
            await wait_for_condition(lambda: not provider.running)
            with pytest.raises(PlaywrightBrowserError, match="not connected"):
                await provider.execute("start", {})

            await sim.connect_uds()
            await wait_for_condition(lambda: hub.active_peer is not None)
            assert (await provider.execute("snapshot", {"targetId": pre_id})).payload["targetId"] == pre_id
    finally:
        await runner.cleanup()


@pytest.mark.asyncio
async def test_extension_e2e_active_peer_switching_and_failover_across_two_browsers(tmp_path: Path) -> None:
    """Switching active browser peer via extension.activatePeer or failover tears down the old relay and routes actions to the new browser."""
    runner, http_port = await start_fixture_http_server(
        {
            "/browser-a": "<html><title>Browser A</title><body>From Browser A</body></html>",
            "/browser-b": "<html><title>Browser B</title><body>From Browser B</body></html>",
        },
    )
    proc_a, port_a = await launch_headless_chromium(
        tmp_path / "chrome-a",
        initial_url=f"http://127.0.0.1:{http_port}/browser-a",
    )
    proc_b, port_b = await launch_headless_chromium(
        tmp_path / "chrome-b",
        initial_url=f"http://127.0.0.1:{http_port}/browser-b",
    )
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="mr-2br-") as sock_dir:
        sock_path = Path(sock_dir) / "relay.sock"
        hub = BrowserExtensionHub(socket_path=sock_path)
        sim_a = SimulatedChromeExtension(port_a, sock_path, browser_name="Chrome", instance_id="sim-a")
        sim_b = SimulatedChromeExtension(port_b, sock_path, browser_name="Brave", instance_id="sim-b")
        provider = _LocalPlaywrightDesktopBrowser(
            mode="extension",
            output_dir=tmp_path / "out",
            allow_loopback=True,
            extension_hub=hub,
            scoped_extension_cleanup=True,
        )
        try:
            await hub.start()
            await sim_a.start()
            await wait_for_condition(lambda: hub.active_peer is not None)
            await sim_b.start()
            await wait_for_condition(lambda: len(hub.peers) == 2)
            assert hub.active_peer is not None
            assert hub.active_peer.browser_name == "Chrome"

            # 1. Provider targets Browser A initially and attaches a tab on Browser A.
            tab_a = next(t for t in _listed_tabs(await provider.execute("tabs", {})) if "/browser-a" in t["url"])
            eval_a = await provider.execute(
                "act",
                {"targetId": tab_a["targetId"], "request": {"kind": "evaluate", "fn": "() => document.title"}},
            )
            assert eval_a.payload["result"] == "Browser A"
            assert sim_a.attached_tab_ids
            assert not sim_b.attached_tab_ids

            # 2. Click "Use This Browser" on Browser B -> tears down Browser A relay & detaches its tabs.
            await sim_b.activate_peer()
            await wait_for_condition(lambda: hub.active_peer is not None and hub.active_peer.browser_name == "Brave")
            await wait_for_condition(lambda: not provider.running and not sim_a.attached_tab_ids)

            # 3. Subsequent tabs/actions seamlessly target Browser B without touching Browser A.
            tabs_b = _listed_tabs(await provider.execute("tabs", {}))
            assert not cast("ExtensionBrowserController", provider._extension)._known_tab_ids
            assert not any("/browser-a" in t["url"] for t in tabs_b)
            tab_b = next(t for t in tabs_b if "/browser-b" in t["url"])
            assert tab_b["targetId"] != tab_a["targetId"]
            with pytest.raises(PlaywrightBrowserError, match="not found or is already closed"):
                await provider.execute("snapshot", {"targetId": tab_a["targetId"]})
            eval_b = await provider.execute(
                "act",
                {"targetId": tab_b["targetId"], "request": {"kind": "evaluate", "fn": "() => document.title"}},
            )
            assert eval_b.payload["result"] == "Browser B"
            assert not sim_a.attached_tab_ids

            # 4. Disconnecting Browser B fails over back to Browser A on the next action.
            await sim_b.disconnect_uds()
            await wait_for_condition(lambda: hub.active_peer is not None and hub.active_peer.browser_name == "Chrome")
            await wait_for_condition(lambda: not provider.running)
            tabs_failover = _listed_tabs(await provider.execute("tabs", {}))
            assert next(t for t in tabs_failover if "/browser-a" in t["url"])["targetId"] == tab_a["targetId"]
        finally:
            await provider.close()
            await sim_b.stop()
            await sim_a.stop()
            await hub.stop()
            await _stop_cdp_chromium(proc_b)
            await _stop_cdp_chromium(proc_a)
            await runner.cleanup()


@pytest.mark.asyncio
async def test_extension_binds_pages_by_current_cdp_identity() -> None:
    """Out-of-order readiness preserves listed IDs; a closed tab or stale relay cannot bind a Page."""
    registry = BrowserTabRegistry(fallback_active_on_close=False, fallback_to_any_tab=False, retire_on_page_close=False)
    relay, peer, _, _ = _make_fake_relay_with_announced_tab()
    controller = ExtensionBrowserController(
        registry,
        extension_hub=Mock(spec=BrowserExtensionHub, active_peer=peer),
        is_admitted=lambda _: True,
    )
    relay.list_tabs = AsyncMock(
        return_value=[{"tabId": tab, "attachable": True, "agentCreated": False} for tab in (7, 8, 10)],
    )
    controller.relay = relay
    first, second, closed = [entry["targetId"] for entry in (await controller.list_tabs())[0]]
    relay._on_tab_removed = lambda tab: controller._drop_tab(relay, tab)

    def page_for(tab_id: int, *, owned: bool = False, opener: str | None = None) -> _FakePage:
        session = relay._register_tab_session(
            tab_id,
            {"targetInfo": {"targetId": f"t-{tab_id}"}, "agentCreated": owned},
            opener_target_id=opener,
        )
        relay._emit_attached(session)
        cdp = Mock(
            send=lambda method: relay._handle_session_command(session.session_id, method, {}),
            detach=AsyncMock(),
        )
        page = _FakePage()
        page.context = Mock(new_cdp_session=AsyncMock(return_value=cdp), pages=[page])
        return page

    async def bind_page(page: _FakePage) -> str | None:
        return await controller.bind_new_page(cast("Page", page), relay)

    closed_page = page_for(10, owned=True)
    relay._on_peer_event(peer, "chrome.tabs.onRemoved", [10])
    assert closed in registry.retired_target_ids
    assert await bind_page(closed_page) is None
    second_page, popup, first_page = page_for(8), page_for(9, owned=True, opener="t-7"), page_for(7)
    assert await bind_page(second_page) == second
    assert await controller.classify_bound_tab(second, cast("Page", second_page)) == "user"
    popup_id = await bind_page(popup)
    assert popup_id not in {None, first, second}
    assert await controller.classify_bound_tab(popup_id, cast("Page", popup)) == "popup"
    quarantine = controller.bind_redirect_quarantine(popup_id, cast("Page", popup))
    assert quarantine is not None
    first_cleanup = quarantine()
    second_cleanup = quarantine()
    assert first_cleanup is not None
    assert second_cleanup is not None
    first_cleanup()
    assert controller.is_target_blocked(popup_id)
    await controller.refuse_popup(popup_id, cast("Page", popup))
    second_cleanup()
    assert controller.is_target_blocked(popup_id)
    assert await bind_page(first_page) == first
    first_page.url = "https://example.org/reloaded"
    assert await bind_page(first_page) == first
    assert registry.active_target_id is None
    controller.reset_session_state()
    assert await bind_page(second_page) is None


@pytest.mark.asyncio
async def test_extension_controller_wraps_hub_start_error(tmp_path: Path) -> None:
    """Report a hub startup error as a browser error."""
    occupied = tmp_path / "occupied" / "relay.sock"
    occupied.parent.mkdir(mode=0o700)
    occupied.write_text("not-a-socket", encoding="utf-8")
    hub = BrowserExtensionHub(socket_path=occupied)
    controller = ExtensionBrowserController(BrowserTabRegistry(), extension_hub=hub, is_admitted=lambda _: True)
    with pytest.raises(PlaywrightBrowserError, match="Failed to start browser extension relay hub"):
        await controller.start_relay(on_relay_invalidated=lambda _relay: None)


@pytest.mark.asyncio
async def test_legacy_peer_detaches_but_does_not_publish_refused_popup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Legacy detach leaves the physical popup; even a later user row cannot admit it."""
    server = await asyncio.start_server(_make_loopback_http_ws_handler([]), "127.0.0.1", 0)
    popup_url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/popup"
    async with server, extension_e2e_harness(tmp_path, extension_version="1.2.0") as (hub, sim, provider):
        dispatch = sim._dispatch_rpc
        requested_closes: list[int] = []

        async def legacy_dispatch(method: str, params: dict[str, Any]) -> Any:  # noqa: ANN401
            if method == "tabs.detach" and params.get("closeAgentTab") is True:
                requested_closes.append(params["tabId"])
                params = {"tabId": params["tabId"]}  # Old workers ignore closeAgentTab.
            return await dispatch(method, params)

        monkeypatch.setattr(sim, "_dispatch_rpc", legacy_dispatch)
        [user] = _listed_tabs(await provider.execute("start", {}))
        opener = await provider.open_tab(focus=True)
        [opener_id] = sim.attached_tab_ids
        await opener.page.evaluate("url => { window.open(url); }", popup_url)
        popup = await sim.attach_agent_popup(opener_id, popup_url)
        await wait_for_condition(lambda: requested_closes == [popup] and popup not in sim.attached_tab_ids)
        assert popup in sim._tab_to_target
        assert provider._extension is not None
        assert provider._extension.relay is not None
        assert not provider._extension.relay.has_announced_page(popup)

        # Quarantine, not just hidden ownership, protects the same tab after transport replacement.
        sim._keep_tab(popup)
        await sim.disconnect_uds()
        await wait_for_condition(lambda: not provider.running)
        await sim.connect_uds()
        await wait_for_condition(lambda: hub.active_peer is not None)
        [visible] = _listed_tabs(await provider.execute("tabs", {}))
        assert visible["targetId"] == user["targetId"]
        popup_id = provider._extension._chrome_tab_to_target_id[popup]
        for action in ("snapshot", "focus", "close"):
            with pytest.raises(PlaywrightBrowserError, match="not found or is already closed"):
                await provider.execute(action, {"targetId": popup_id})
        assert popup in sim._tab_to_target
        assert popup not in sim.attached_tab_ids
        user_snapshot = await provider.execute("snapshot", {"targetId": user["targetId"]})
        assert user_snapshot.payload["targetId"] == user["targetId"]


def _make_fake_relay_with_announced_tab() -> tuple[Any, Any, Any, list[tuple[str, dict[str, Any]]]]:
    rpc_calls: list[tuple[str, dict[str, Any]]] = []

    class _FakePeer:
        peer_id = "peer-1"
        user_agent = "Mozilla/5.0 Chrome/135.0.0.0"
        extension_version = "1.2.1"
        connected = True
        instance_id = "chrome-1"
        relay_retirement = asyncio.Lock()

        async def request(
            self,
            method: str,
            params: dict[str, Any],
            *,
            timeout_seconds: float = 30.0,
            on_response: Any = None,  # noqa: ANN401
            before_send: Callable[[], None] | None = None,
        ) -> dict[str, Any]:
            _ = timeout_seconds
            if before_send is not None:
                before_send()
            rpc_calls.append((method, dict(params)))
            if method == "tabs.create":
                tid = 8 + len(rpc_calls)
                res = {
                    "tabId": tid,
                    "targetInfo": {"targetId": f"t-{tid}", "type": "page", "url": params.get("url", "about:blank")},
                }
            else:
                res = {"ok": True}
            if on_response is not None:
                on_response(res, None)
            return res

    peer = _FakePeer()
    relay = ExtensionCDPRelay(BrowserExtensionHub(), peer)  # type: ignore[arg-type]
    session = relay._register_tab_session(
        7,
        {"targetInfo": {"targetId": "t-7", "type": "page", "title": "Tab 7", "url": "https://a.test"}},
    )
    return relay, peer, session, rpc_calls


@pytest.mark.asyncio
@pytest.mark.parametrize("replies", [True, False], ids=["responsive", "timeout"])
async def test_extension_relay_waits_for_cancelled_attach_before_legacy_detach_all(*, replies: bool) -> None:
    """A healthy legacy worker only detaches its completed list; keep the sent RPC owned until it replies."""
    writer = Mock(is_closing=lambda: False, drain=AsyncMock())
    peer = ExtensionPeer("peer", writer)
    calls: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    writer.write.side_effect = lambda framed: calls.put_nowait(json.loads(framed[4:]))
    relay = ExtensionCDPRelay(BrowserExtensionHub(), peer, rpc_timeout_seconds=1 if replies else 0.2)
    primary = relay._register_tab_session(6, {"targetInfo": {"targetId": "primary", "type": "page"}})
    await relay._handle_root_command("Target.setAutoAttach", {"autoAttach": True})
    browser_session = (await relay._handle_root_command("Target.attachToBrowserTarget", {}))["sessionId"]
    async with asyncio.timeout(3), asyncio.TaskGroup() as group:
        waiter = group.create_task(relay.attach_tab(7, before_send=lambda: None))
        sent = await calls.get()
        assert sent["method"] == "tabs.attach"
        # Virtual CDP proof for an already attached Page cannot wait on another physical attach.
        params = {"targetId": primary.target_id, "flatten": True}
        session = (await relay._handle_session_command(browser_session, "Target.attachToTarget", params))["sessionId"]
        assert session != primary.session_id
        info = await relay._handle_session_command(session, "Target.getTargetInfo", {})
        assert info["targetInfo"]["targetId"] == "primary"
        assert not waiter.done()
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        stop = group.create_task(relay.stop())
        await asyncio.sleep(0)
        assert calls.empty()
        with pytest.raises(ExtensionRPCError, match="no longer current"):
            await relay.attach_tab(8, before_send=lambda: None)
        if replies:
            peer._resolve_response(sent["id"], {"result": {"tabId": 7, "targetInfo": {"targetId": "late"}}})
        detach = await calls.get()
        assert detach["method"] == "tabs.detachAll"
        assert 7 not in relay._tab_sessions
        peer._resolve_response(detach["id"], {"result": {}})
        await stop


@pytest.mark.asyncio
async def test_extension_cdp_relay_root_attach_preserves_primary_and_browser_session_mints_virtual() -> None:
    """Root attachToTarget keeps primary sessionId; browser-session attachToTarget mints virtual sessions with clean detach/cleanup."""
    relay, peer, session, rpc_calls = _make_fake_relay_with_announced_tab()
    await relay._handle_root_command("Target.setAutoAttach", {"autoAttach": True, "flatten": True})
    assert session.announced is True
    relay._pending_events.clear()

    # 1. Root Target.attachToTarget on an already-announced tab returns the primary sessionId without duplicate root events.
    root_attached = await relay._handle_root_command("Target.attachToTarget", {"targetId": "t-7", "flatten": True})
    assert root_attached == {"sessionId": session.session_id}
    assert list(relay._pending_events) == []

    # 2. Browser-session Target.attachToTarget mints a distinct virtual sessionId scoped to browser_sid.
    browser_sid = (await relay._handle_root_command("Target.attachToBrowserTarget", {}))["sessionId"]
    vsid = (
        await relay._handle_session_command(browser_sid, "Target.attachToTarget", {"targetId": "t-7", "flatten": True})
    )["sessionId"]
    assert vsid != session.session_id
    attached_ev = relay._pending_events.popleft()
    assert attached_ev["sessionId"] == browser_sid
    assert attached_ev["method"] == "Target.attachedToTarget"
    assert attached_ev["params"]["sessionId"] == vsid
    assert attached_ev["params"]["targetInfo"]["attached"] is True

    # Commands on the virtual session route to chrome tab 7 WITHOUT passing virtual sessionId to debugger.sendCommand.
    assert (await relay._handle_session_command(vsid, "Target.getTargetInfo", {}))["targetInfo"]["targetId"] == "t-7"
    assert rpc_calls == []
    await relay._handle_session_command(vsid, "Page.getFrameTree", {})
    assert rpc_calls[-1] == ("debugger.sendCommand", {"tabId": 7, "method": "Page.getFrameTree", "params": {}})

    # Detaching the virtual session emits scoped Target.detachedFromTarget without calling tabs.detach or breaking primary session.
    relay._pending_events.clear()
    await relay._handle_session_command(browser_sid, "Target.detachFromTarget", {"sessionId": vsid})
    assert relay._pending_events.popleft() == {
        "method": "Target.detachedFromTarget",
        "params": {"sessionId": vsid, "targetId": "t-7"},
        "sessionId": browser_sid,
    }
    assert not any(method == "tabs.detach" for method, _ in rpc_calls)
    await relay._handle_session_command(session.session_id, "Runtime.evaluate", {"expression": "1+1"})
    assert rpc_calls[-1][1]["tabId"] == 7

    # 3. Tab debugger detach cleans up remaining virtual sessions and emits detached events for both virtual and primary.
    vsid2 = (
        await relay._handle_session_command(browser_sid, "Target.attachToTarget", {"targetId": "t-7", "flatten": True})
    )["sessionId"]
    relay._pending_events.clear()
    relay._on_peer_event(peer, "chrome.debugger.onDetach", [{"tabId": 7}, "target_closed"])
    detached_sids = [
        ev["params"]["sessionId"] for ev in relay._pending_events if ev["method"] == "Target.detachedFromTarget"
    ]
    assert vsid2 in detached_sids
    assert session.session_id in detached_sids
    with pytest.raises(ExtensionRPCError, match="Session with given id not found"):
        await relay._handle_session_command(vsid2, "Page.getFrameTree", {})


@pytest.mark.asyncio
async def test_extension_cdp_relay_oopif_virtual_sessions_and_browser_session_detach() -> None:
    """OOPIF virtual sessions route to real Chrome child sessionIds and browser-session detach cleans up its children."""
    relay, _peer, _session, rpc_calls = _make_fake_relay_with_announced_tab()
    await relay._handle_root_command("Target.setAutoAttach", {"autoAttach": True, "flatten": True})
    browser_sid = (await relay._handle_root_command("Target.attachToBrowserTarget", {}))["sessionId"]

    relay._handle_debugger_event(
        {"tabId": 7},
        "Target.attachedToTarget",
        {
            "sessionId": "real-child-1",
            "targetInfo": {"targetId": "oopif-1", "type": "iframe", "url": "https://b.test"},
        },
    )
    # The renderer can replace the session before the old one detaches.
    relay._handle_debugger_event(
        {"tabId": 7},
        "Target.attachedToTarget",
        {
            "sessionId": "real-child-2",
            "targetInfo": {"targetId": "oopif-1", "type": "iframe", "url": "https://b.test"},
        },
    )
    relay._pending_events.clear()
    vsid_oopif = (
        await relay._handle_session_command(
            browser_sid,
            "Target.attachToTarget",
            {"targetId": "oopif-1", "flatten": True},
        )
    )["sessionId"]
    relay._handle_debugger_event({"tabId": 7}, "Target.detachedFromTarget", {"sessionId": "real-child-1"})
    await relay._handle_session_command(vsid_oopif, "DOM.getBoxModel", {"backendNodeId": 5})
    assert rpc_calls[-1] == (
        "debugger.sendCommand",
        {"tabId": 7, "method": "DOM.getBoxModel", "params": {"backendNodeId": 5}, "sessionId": "real-child-2"},
    )

    # Detaching the OOPIF virtual session preserves the real Chrome child session.
    relay._pending_events.clear()
    await relay._handle_session_command(browser_sid, "Target.detachFromTarget", {"sessionId": vsid_oopif})
    assert relay._pending_events.popleft() == {
        "method": "Target.detachedFromTarget",
        "params": {"sessionId": vsid_oopif, "targetId": "oopif-1"},
        "sessionId": browser_sid,
    }
    assert "real-child-2" in relay._child_sessions

    # Detaching browser_sid from root cleans up any still-attached virtual sessions under it.
    vsid_tab = (
        await relay._handle_session_command(browser_sid, "Target.attachToTarget", {"targetId": "t-7", "flatten": True})
    )["sessionId"]
    relay._pending_events.clear()
    await relay._handle_root_command("Target.detachFromTarget", {"sessionId": browser_sid})
    detached = [(ev.get("sessionId"), ev["params"]["sessionId"]) for ev in relay._pending_events]
    assert (browser_sid, vsid_tab) in detached
    assert (None, browser_sid) in detached
    assert vsid_tab not in relay._virtual_sessions
    assert browser_sid not in relay._browser_sessions


@pytest.mark.asyncio
async def test_extension_e2e_cdp_ax_snapshot_shadow_dom_and_oopif_targeting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Extension mode uses full CDP AX snapshots (not DOM fallback) and targets Shadow DOM + cross-origin OOPIFs."""
    child_runner, child_port = await start_fixture_http_server(
        {
            "/child": (
                "<!doctype html><html><body>"
                "<button id='oopif-btn' onclick='window.__oopifClicks=(window.__oopifClicks||0)+1'>OOPIF Action</button>"
                "</body></html>"
            ),
        },
    )
    parent_html = f"""<!doctype html><html><head><title>Extension CDP AX</title></head><body>
      <button id="main-btn">Main Action</button>
      <div id="sh-host"></div>
      <script>
        const sh = document.getElementById("sh-host").attachShadow({{ mode: "open" }});
        sh.innerHTML = '<button id="sh-btn" onclick="window.__shClicks=(window.__shClicks||0)+1">Shadow Action</button>';
        const frames = document.createElement('div');
        sh.append(frames);
        for (let i = 0; i < 5; i++) {{
          frames.insertAdjacentHTML('beforeend', `<iframe src="http://localhost:{child_port}/child?i=${{i}}" width="180" height="65"></iframe>`);
        }}
      </script>
    </body></html>"""
    parent_runner, parent_port = await start_fixture_http_server({"/parent": parent_html})
    try:
        async with extension_e2e_harness(tmp_path, initial_url=f"http://127.0.0.1:{parent_port}/parent") as (
            _hub,
            _sim,
            provider,
        ):
            tabs = _listed_tabs(await provider.execute("tabs", {}))
            target_id = str(next(t for t in tabs if "/parent" in t["url"])["targetId"])
            snap = await provider.execute("snapshot", {"targetId": target_id})
            assert snap.payload["status"] == "ok"
            tab = provider.registry.tabs[target_id]
            for index in range(5):
                await tab.page.frame_locator("iframe").nth(index).locator("#oopif-btn").wait_for(timeout=5_000)
            children = [frame for frame in tab.page.frames if "/child" in frame.url]

            # Model slow sibling attaches deterministically; all must be in flight within one capture budget.
            acquire = tab.page.context.new_cdp_session
            started = asyncio.Event()
            frames: set[Page | Frame] = set()

            async def attach(target: Page | Frame) -> CDPSession:
                if target in children:
                    frames.add(target)
                    if len(frames) == 5:
                        started.set()
                    await started.wait()
                return await acquire(target)

            monkeypatch.setattr(tab.page.context, "new_cdp_session", attach)
            scoped = await provider.execute("snapshot", {"targetId": target_id, "selector": "#sh-host"})
            assert str(scoped.payload["snapshot"]).count("OOPIF Action") == 5
            assert "Main Action" not in str(scoped.payload["snapshot"])

            sh_ref = next(ref for ref, target in tab.ref_targets.items() if target.in_shadow_dom)
            oopif_ref = next(ref for ref, target in tab.ref_targets.items() if target.is_oopif)
            await provider.execute(
                "act",
                {"targetId": target_id, "request": {"kind": "click", "ref": sh_ref}, "observation": "none"},
            )
            await provider.execute("act", {"targetId": target_id, "request": {"kind": "click", "ref": oopif_ref}})
            assert await tab.page.evaluate("() => window.__shClicks") == 1
            clicks = await asyncio.gather(*(frame.evaluate("() => window.__oopifClicks || 0") for frame in children))
            assert sum(clicks) == 1
            assert await tab.page.title() == "Extension CDP AX"
    finally:
        await parent_runner.cleanup()
        await child_runner.cleanup()


_RUN_EXTENSION_SCRIPT_JS = r"""
async function runExtensionScript(file, sandbox, expose = "") {
  const path = require("node:path");
  const context = vm.createContext(sandbox);
  const script = new vm.SourceTextModule(fs.readFileSync(file, "utf8") + "\n" + expose, { context, identifier: file });
  await script.link((specifier, importer) => {
    const filename = path.join(path.dirname(importer.identifier), specifier);
    return new vm.SourceTextModule(fs.readFileSync(filename, "utf8"), { context, identifier: filename });
  });
  await script.evaluate();
}
"""


@pytest.mark.asyncio
async def test_extension_background_open_focus_emulation_no_focus_steal_and_explicit_focus(tmp_path: Path) -> None:
    """Extension tabs open in background with focus emulation, never steal focus implicitly, and activate only on focus."""
    # 1. ExtensionCDPRelay._cdp_create_target defaults active=False unless background is explicitly False; activate_tab sends tabs.activate.
    relay, _peer, _session, rpc_calls = _make_fake_relay_with_announced_tab()
    created_bg = await relay._handle_root_command("Target.createTarget", {"url": "https://bg.example"})
    assert created_bg["targetId"]
    assert rpc_calls[-1] == ("tabs.create", {"url": "https://bg.example", "active": False})

    await relay._handle_root_command("Target.createTarget", {"url": "https://fg.example", "background": False})
    assert rpc_calls[-1] == ("tabs.create", {"url": "https://fg.example", "active": True})

    await relay._handle_root_command("Target.activateTarget", {"targetId": "t-7"})
    assert rpc_calls[-1] == ("tabs.activate", {"tabId": 7})

    # 2. Verify actual background.js behavior (focus emulation on attach, background tabs.create default, no focus steal on Page.bringToFront, explicit tabs.activate).
    if shutil.which("node") is not None:
        harness = r"""
const fs = require("fs"), vm = require("vm");
const calls = { create: [], updateTab: [], updateWin: [], sendCmd: [] };
const noop = () => {};
const fakeEvent = () => ({ addListener: noop });
const sandbox = {
  TextEncoder, TextDecoder, URL, crypto, btoa, atob, setTimeout, clearTimeout,
  setInterval: () => 0, clearInterval: noop, navigator: { userAgent: "Chrome/130" },
  chrome: {
    action: { setBadgeText: async () => {}, setBadgeBackgroundColor: async () => {}, setTitle: async () => {} },
    alarms: { get: async () => ({}), create: async () => {}, onAlarm: fakeEvent() },
    debugger: {
      attach: async () => {},
      detach: async () => {},
      sendCommand: async (d, method, params) => {
        calls.sendCmd.push({ d, method, params });
        if (method === "Target.getTargetInfo") return { targetInfo: { targetId: "t-" + d.tabId, type: "page" } };
        return {};
      },
      onEvent: fakeEvent(), onDetach: fakeEvent(),
    },
    tabs: {
      create: async (opts) => { calls.create.push(opts); return { id: 10 + calls.create.length, windowId: 1 }; },
      update: async (id, opts) => { calls.updateTab.push({ id, opts }); return { id, windowId: 1 }; },
      get: async (id) => ({ id, windowId: 1, url: "https://example.org" }),
      query: async () => [],
      remove: async () => {},
      onCreated: fakeEvent(), onUpdated: fakeEvent(), onRemoved: fakeEvent(),
    },
    windows: { update: async (id, opts) => calls.updateWin.push({ id, opts }) },
    runtime: {
      getManifest: () => ({ version: "1.0.0" }),
      connectNative: () => ({ onMessage: fakeEvent(), onDisconnect: fakeEvent(), postMessage: noop }),
      sendMessage: async () => {},
      onMessage: fakeEvent(), onStartup: fakeEvent(), onInstalled: fakeEvent(),
    },
  },
};
(async () => {
  await runExtensionScript(process.argv[1], sandbox, ";globalThis.__handleRpc = handleRpc;");
  const bg = await sandbox.__handleRpc("tabs.create", { url: "https://bg.example" });
  const fg = await sandbox.__handleRpc("tabs.create", { url: "https://fg.example", active: true });
  await sandbox.__handleRpc("debugger.sendCommand", { tabId: bg.tabId, method: "Page.bringToFront", params: {} });
  const afterBringToFront = { tabs: calls.updateTab.length, wins: calls.updateWin.length };
  await sandbox.__handleRpc("tabs.activate", { tabId: bg.tabId });
  console.log(JSON.stringify({ calls, afterBringToFront, bgTabId: bg.tabId, fgTabId: fg.tabId }));
})();
"""
        out = await _run_extension_js_harness(harness)
        assert out["calls"]["create"] == [
            {"url": "https://bg.example", "active": False},
            {"url": "https://fg.example", "active": True},
        ]
        focus_cmds = [c for c in out["calls"]["sendCmd"] if c["method"] == "Emulation.setFocusEmulationEnabled"]
        assert focus_cmds == [
            {
                "d": {"tabId": out["bgTabId"]},
                "method": "Emulation.setFocusEmulationEnabled",
                "params": {"enabled": True},
            },
            {
                "d": {"tabId": out["fgTabId"]},
                "method": "Emulation.setFocusEmulationEnabled",
                "params": {"enabled": True},
            },
        ]
        assert out["afterBringToFront"] == {"tabs": 0, "wins": 0}
        assert out["calls"]["updateTab"] == [{"id": out["bgTabId"], "opts": {"active": True}}]
        assert out["calls"]["updateWin"] == [{"id": 1, "opts": {"focused": True}}]

    # 3. End-to-end extension harness: open defaults to background (no tabs.activate), open(focus=True) and focus activate explicitly.
    runner, port = await start_fixture_http_server(
        {
            "/a": "<!doctype html><html><head><title>Tab A</title></head><body><button id='a'>A</button></body></html>",
            "/b": "<!doctype html><html><head><title>Tab B</title></head><body><button id='b'>B</button></body></html>",
        },
    )
    try:
        async with extension_e2e_harness(tmp_path, initial_url=f"http://127.0.0.1:{port}/a") as (
            _hub,
            _sim,
            provider,
        ):
            await provider.execute("tabs", {})
            assert provider._extension is not None
            assert provider._extension.relay is not None
            activated_tabs: list[int] = []
            orig_activate = provider._extension.relay.activate_tab

            async def _spy_activate(chrome_tab_id: int, *, before_send: Callable[[], None]) -> None:
                activated_tabs.append(chrome_tab_id)
                await orig_activate(chrome_tab_id, before_send=before_send)

            provider._extension.relay.activate_tab = _spy_activate  # type: ignore[method-assign]

            bg_open = await provider.execute("open", {"targetUrl": f"http://127.0.0.1:{port}/b"})
            assert activated_tabs == []
            assert "snapshot" in bg_open.payload

            fg_open = await provider.execute("open", {"targetUrl": f"http://127.0.0.1:{port}/a", "focus": True})
            assert len(activated_tabs) == 1
            assert fg_open.payload["targetId"]

            await provider.execute("focus", {"targetId": str(bg_open.payload["targetId"])})
            assert len(activated_tabs) == 2
    finally:
        await runner.cleanup()


_BG_CREATE_ENV_JS = r"""
const fs = require("fs"), vm = require("vm");
const assert = require("node:assert/strict");

async function createEnv({ withTabGroups = true, existingGroups = [], windowTypes = {}, groupFailModes = [], sharedTabs, sharedGroups, sessionStore, localStore, onWindowsGet, failLocalRemove = false, installType = "development", readDiskManifest = () => null } = {}) {
  const tabs = sharedTabs || new Map([[1, { id: 1, windowId: 1, active: true, url: "https://user.example", title: "User Tab" }]]);
  let nextTabId = Math.max(9, ...tabs.keys()) + 1;
  const groups = sharedGroups || new Map(existingGroups.map((g) => [g.id, { ...g }]));
  let nextGroupId = Math.max(99, ...groups.keys()) + 1;
  const listeners = { created: [], updated: [], removed: [], groupRemoved: [], msg: [], portMsg: [], portDisc: [] };
  const calls = { group: [], ungroup: [], groupUpdate: [], groupQuery: [], remove: [], attach: [], detach: [],
    storageGet: [], storageSet: [], frames: [], badges: [], reload: 0 };
  const makeEv = (bucket) => ({ addListener: (fn) => bucket.push(fn) });
  const noop = () => {};
  const port = { onMessage: makeEv(listeners.portMsg), onDisconnect: makeEv(listeners.portDisc), postMessage: (m) => calls.frames.push(m) };

  const chrome = {
    action: { setBadgeText: async ({ text }) => calls.badges.push(text), setBadgeBackgroundColor: async () => {} },
    alarms: { create: async () => {}, onAlarm: { addListener: noop } },
    debugger: {
      attach: async (d) => calls.attach.push(d.tabId),
      detach: async (d) => { calls.detach.push(d.tabId); },
      sendCommand: async (d, m) => (m === "Target.getTargetInfo" ? { targetInfo: { targetId: "t-" + d.tabId, type: "page" } } : {}),
      onEvent: { addListener: noop }, onDetach: { addListener: noop },
    },
    tabs: {
      create: async (opts) => {
        const id = nextTabId++;
        const tab = { id, windowId: opts.windowId ?? 1, active: Boolean(opts.active), url: opts.url, title: opts.url, groupId: -1 };
        tabs.set(id, tab);
        return tab;
      },
      get: async (id) => { if (!tabs.has(id)) throw new Error("No tab " + id); return tabs.get(id); },
      query: async (q = {}) => Array.from(tabs.values()).filter((t) => (!q.active || t.active)),
      update: async (id, opts) => ({ ...(tabs.get(id) || { id, windowId: 1 }), ...opts }),
      remove: async (id) => { calls.remove.push(id); tabs.delete(id); listeners.removed.forEach((fn) => fn(id)); },
      onCreated: makeEv(listeners.created), onUpdated: makeEv(listeners.updated), onRemoved: makeEv(listeners.removed),
    },
    windows: { get: async (id) => { if (onWindowsGet) await onWindowsGet(id); return { id, type: windowTypes[id] || "normal" }; }, update: async () => {} },
    management: { getSelf: async () => ({ installType }) },
    runtime: {
      getManifest: () => ({ version: "1.1", key: "unpacked-key" }),
      getURL: (path) => `chrome-extension://test/${path}`,
      reload: () => { calls.reload++; sessionStore?.clear(); },
      connectNative: () => port,
      onMessage: makeEv(listeners.msg), onStartup: { addListener: noop }, onInstalled: { addListener: noop },
    },
  };
  function storageArea(store, record = false) {
    return store && {
      get: async (keys) => {
        if (record) calls.storageGet.push(keys);
        if (typeof keys === "string") keys = [keys];
        return Object.fromEntries(keys.filter((key) => store.has(key)).map((key) => [key, JSON.parse(store.get(key))]));
      },
      set: async (items) => {
        if (record) calls.storageSet.push(items);
        await Promise.resolve();
        for (const [k, v] of Object.entries(items)) store.set(k, JSON.stringify(v));
      },
      remove: async (key) => {
        if (store === localStore && failLocalRemove) throw new Error("local remove failed");
        store.delete(key);
      },
    };
  }
  chrome.storage = { session: storageArea(sessionStore, true), local: storageArea(localStore) };
  if (withTabGroups) {
    chrome.tabs.group = async (opts) => {
      calls.group.push(opts);
      const mode = groupFailModes.shift();
      if (mode) throw new Error(mode);
      let gid = opts.groupId;
      if (typeof gid !== "number") {
        gid = nextGroupId++;
        const tab = tabs.get(opts.tabIds[0]);
        groups.set(gid, { id: gid, windowId: tab ? tab.windowId : 1, title: "", color: "grey" });
      } else if (!groups.has(gid)) {
        throw new Error("No group with id: " + gid);
      }
      for (const id of opts.tabIds) if (tabs.has(id)) tabs.get(id).groupId = gid;
      return gid;
    };
    chrome.tabs.ungroup = async (id) => { calls.ungroup.push(id); if (tabs.has(id)) tabs.get(id).groupId = -1; };
    chrome.tabGroups = {
      TAB_GROUP_ID_NONE: -1,
      query: async (q = {}) => {
        calls.groupQuery.push(q);
        return Array.from(groups.values()).filter((g) => (q.windowId === undefined || g.windowId === q.windowId) && (q.title === undefined || g.title === q.title));
      },
      update: async (gid, props) => {
        calls.groupUpdate.push({ gid, props });
        const g = { ...(groups.get(gid) || { id: gid }), ...props };
        groups.set(gid, g);
        return g;
      },
      onRemoved: makeEv(listeners.groupRemoved),
    };
  }
  const sandbox = {
    TextEncoder, TextDecoder, URL, crypto, btoa, atob, clearTimeout,
    fetch: async (url, options) => {
      assert.equal(url, "chrome-extension://test/manifest.json");
      assert.equal(options.cache, "no-store");
      const manifest = readDiskManifest();
      return { ok: manifest !== null, json: async () => manifest };
    },
    setTimeout: (fn) => { fn(); return 0; },
    setInterval: () => 0, clearInterval: noop, navigator: { userAgent: "Chrome/135" }, chrome,
  };
  await runExtensionScript(process.argv[1], sandbox,
    ";globalThis.__api = { handleRpc, handleIncomingMessage, agentCreatedTabs, userKeptTabs, agentTabGroupIds, windowGroupIds };");
  const popupMsg = (msg) => new Promise((resolve) => listeners.msg[0](msg, {}, resolve));
  return { api: sandbox.__api, chrome, tabs, groups, listeners, calls, popupMsg, debugger: chrome.debugger };
}

async function openPopup(chrome, sendMessage) {
  const makeEl = (tag = "div") => {
    const classes = new Set();
    const el = {
      tag, textContent: "", title: "", type: "", disabled: false, children: [], listeners: {},
      classList: {
        add: (c) => classes.add(c), remove: (c) => classes.delete(c),
        toggle: (c, force) => (force ? classes.add(c) : classes.delete(c)),
        contains: (c) => classes.has(c),
      },
      set className(v) { classes.clear(); String(v).split(/\s+/).filter(Boolean).forEach((c) => classes.add(c)); },
      get className() { return Array.from(classes).join(" "); },
      append: (...nodes) => el.children.push(...nodes),
      replaceChildren: (...nodes) => { el.children = [...nodes]; },
      addEventListener: (ev, fn) => { (el.listeners[ev] ||= []).push(fn); },
    };
    return el;
  };
  const dom = {};
  const html = fs.readFileSync(process.argv[2].replace(/\.js$/, ".html"), "utf8");
  for (const [, id, classes] of html.matchAll(/ id="([^"]+)"(?: class="([^"]+)")?/g)) {
    dom[id] = makeEl();
    dom[id].className = classes || "";
  }
  let poll, notify;
  const sent = [];
  const sandbox = {
    setInterval: (fn, ms) => { assert.equal(ms, 2000); poll = fn; },
    document: { getElementById: (id) => dom[id], createElement: makeEl },
    chrome: { ...chrome, runtime: { ...chrome.runtime,
      onMessage: { addListener: (fn) => { notify = fn; } },
      sendMessage: (msg) => { sent.push(msg); return sendMessage(msg); },
    } },
  };
  await runExtensionScript(process.argv[2], sandbox);
  return {
    dom, sent, poll, notify,
    visible: (id) => Boolean(dom[id] && !dom[id].classList.contains("hidden")),
    click: (id) => dom[id].listeners.click[0](),
  };
}

const flushMessages = () => new Promise((r) => setImmediate(r));
const missingReceiverMessage = "Could not establish connection. Receiving end does not exist.";
const missingReceiver = () => { throw new Error(missingReceiverMessage); };

"""

_BG_ATTACHMENT_TEARDOWN_HARNESS = (
    _BG_CREATE_ENV_JS
    + r"""
(async () => {
  const env = await createEnv();
  const { api, calls, debugger: driver } = env;
  const attach = () => api.handleRpc("tabs.attach", { tabId: 1 });
  let release, releaseDetach;
  const pending = new Promise(resolve => { release = resolve; });
  const detaching = new Promise(resolve => { releaseDetach = resolve; });
  let attaches = 0;
  let pageWork = 0;
  driver.attach = async () => { if (++attaches === 1) await pending; };
  const detach = driver.detach;
  driver.detach = async (debuggee) => { await detach(debuggee); await detaching; };
  const send = driver.sendCommand;
  driver.sendCommand = (...args) => { pageWork += 1; return send(...args); };
  const retired = attach().then(() => false, () => true);
  await new Promise(resolve => setImmediate(resolve));
  await env.popupMsg({ action: "detachAll" });
  const later = attach();
  await new Promise(resolve => setImmediate(resolve));
  const submittedBeforeCleanup = attaches;
  release();
  await new Promise(resolve => setImmediate(resolve));
  const submittedWhileDetaching = attaches;
  releaseDetach();
  const rejected = await retired;
  await later;
  console.log(JSON.stringify({ submittedBeforeCleanup, submittedWhileDetaching, rejected, attaches, pageWork, detached: calls.detach }));
})();
"""
)

_BG_TAB_GROUPS_HARNESS = (
    _BG_CREATE_ENV_JS
    + r"""
(async () => {
  const e1 = await createEnv({
    localStore: new Map(),
    readDiskManifest: () => ({ manifest_version: 3, version: "1.2.0", key: "unpacked-key" }),
    windowTypes: { 1: "normal", 2: "popup" },
    groupFailModes: ["Tabs cannot be edited right now (user may be dragging a tab)."],
  });
  await e1.api.handleIncomingMessage({ t: "relay_status", connected: true });
  await e1.api.handleRpc("tabs.attach", { tabId: 1 });
  await e1.popupMsg({ action: "detachTab", tabId: 1 });
  await e1.popupMsg({ action: "attachActiveTab" });
  const userAttachedGroupCalls = e1.calls.group.length;

  const t1 = await e1.api.handleRpc("tabs.create", { url: "https://a.example" });
  const t2 = await e1.api.handleRpc("tabs.create", { url: "https://b.example" });
  const t3 = await e1.api.handleRpc("tabs.create", { url: "https://c.example" });
  const listBefore = await e1.api.handleRpc("tabs.list", {});

  const popupNormal = { id: 30, windowId: 1, openerTabId: t1.tabId, url: "https://pop1.example", title: "Pop 1", groupId: -1 };
  const popupWin = { id: 31, windowId: 2, openerTabId: t1.tabId, url: "https://pop2.example", title: "Pop 2", groupId: -1 };
  e1.tabs.set(30, popupNormal);
  e1.tabs.set(31, popupWin);
  e1.listeners.created.forEach((fn) => { fn(popupNormal); fn(popupWin); });
  await new Promise((r) => setImmediate(r));

  e1.listeners.updated.forEach((fn) => fn(31, { groupId: -1 }, popupWin));
  const popupWinStillAgent = e1.api.agentCreatedTabs.has(31);
  e1.listeners.updated.forEach((fn) => fn(t2.tabId, { groupId: -1 }, e1.tabs.get(t2.tabId)));
  const draggedKept = !e1.api.agentCreatedTabs.has(t2.tabId) && e1.api.userKeptTabs.has(t2.tabId);

  const statusAfterKeep = await e1.popupMsg({ action: "keepTab", tabId: t3.tabId });

  await e1.api.handleRpc("tabs.detachAll", { closeAgentTabs: false });
  await e1.popupMsg({ action: "detachAll" });
  await e1.popupMsg({ action: "togglePause" });
  await e1.popupMsg({ action: "togglePause" });
  await e1.api.handleIncomingMessage({ t: "relay_status", connected: false });
  e1.listeners.portDisc.forEach((fn) => fn());
  const removedOnDetachOnly = [...e1.calls.remove];

  await e1.api.handleRpc("tabs.attach", { tabId: 1 });
  await e1.api.handleRpc("tabs.detachAll", { closeAgentTabs: true });
  const survivingAfterClose = Array.from(e1.tabs.keys()).sort((a, b) => a - b);

  const gidBeforePrune = e1.api.windowGroupIds.get(1);
  e1.groups.delete(gidBeforePrune);
  e1.listeners.groupRemoved.forEach((fn) => fn({ id: gidBeforePrune, windowId: 1 }));
  const t4 = await e1.api.handleRpc("tabs.create", { url: "https://d.example" });
  const gidAfterPrune = e1.api.windowGroupIds.get(1);
  const statusAfterCloseAgent = await e1.popupMsg({ action: "closeAgentTabs" });
  const ungroupCalls = [...e1.calls.ungroup];

  const old = await e1.api.handleRpc("tabs.create", { url: "https://old.example" });
  const kept = await e1.api.handleRpc("tabs.create", { url: "https://keep.example" });
  const reused = await e1.api.handleRpc("tabs.create", { url: "https://reuse.example" });
  let release, entered;
  const draining = new Promise(resolve => { release = resolve; });
  const detaching = new Promise(resolve => { entered = resolve; });
  const detach = e1.debugger.detach;
  e1.debugger.detach = async (d) => {
    if (d.tabId === old.tabId) { entered(); await draining; }
    await detach(d);
  };
  const retiring = e1.api.handleRpc("tabs.detachAll", { closeAgentTabs: true });
  await detaching;
  await e1.popupMsg({ action: "keepTab", tabId: kept.tabId });
  await e1.api.handleRpc("tabs.attach", { tabId: reused.tabId });
  await e1.api.handleRpc("tabs.detach", { tabId: reused.tabId });
  const successor = await e1.api.handleRpc("tabs.create", { url: "https://successor.example" });
  release();
  await retiring;
  const safelyRetired = !e1.tabs.has(old.tabId) && [kept, reused, successor].every(t => e1.tabs.has(t.tabId)) &&
    !e1.calls.detach.includes(successor.tabId);

  const e2 = await createEnv({ existingGroups: [{ id: 77, windowId: 1, title: "MindRoom", color: "blue" }] });
  await e2.api.handleRpc("tabs.create", { url: "https://reused.example" });

  const e3 = await createEnv({ withTabGroups: false });
  const arcTab = await e3.api.handleRpc("tabs.create", { url: "https://arc.example" });
  await e3.api.handleRpc("tabs.keep", { tabId: arcTab.tabId });
  await e3.api.handleRpc("tabs.detachAll", { closeAgentTabs: true });

  let current = false;
  let attached = false;
  let refusedPopup = false;
  await e1.api.handleIncomingMessage({ t: "relay_status", connected: true });
  const { dom: domIds, sent: popupSent, notify: popupListener } = await openPopup(e1.chrome, async (msg) => {
    if (msg.action === "togglePause") throw new Error("Connection lost.");
    if (msg.action === "reloadExtension") await e1.popupMsg(msg);
    return {
      ok: true,
      status: {
        connected: true, relayConnected: true, paused: false, browserName: "Chrome",
        reloadVersion: current ? null : "1.2.0", isActivePeer: !current,
        agentCreatedCount: msg.action === "closeAgentTabs" ? 0 : 1,
        attachedTabs: [
          { tabId: 1, title: "User", url: "https://u.test", agentCreated: false, attachable: true, attached: true },
          { tabId: 2, title: "Agent", url: "https://a.test", agentCreated: true, attachable: true, attached: true },
        ],
        activeTab: { attached, attachable: current, agentPopup: refusedPopup },
      },
    };
  });
  assert.equal(domIds["version-label"].textContent, "v1.1");
  await new Promise((r) => setImmediate(r));
  assert.equal(domIds["version-label"].textContent, "v1.1");
  assert(!domIds["update-banner"].classList.contains("hidden"));
  assert.equal(domIds["update-text"].textContent, "Extension v1.2.0 available");
  assert.equal(domIds["activate-btn"].textContent, "Active Browser");
  assert(domIds["activate-btn"].disabled);
  assert.equal(domIds["attach-btn"].textContent, "Restricted Page");
  assert(domIds["attach-btn"].disabled);
  const renderedItems = domIds["attached-list"].children.map((li) => ({
    texts: li.children.flatMap((c) => c.children.map((n) => n.textContent)),
    buttons: li.children[1].children.map((b) => b.textContent),
  }));
  domIds["attached-list"].children[1].children[1].children[0].listeners.click[0]();
  domIds["close-agent-tabs-btn"].listeners.click[0]();
  await new Promise((r) => setImmediate(r));
  const closeAgentHidden = domIds["close-agent-tabs-btn"].classList.contains("hidden");
  await domIds["reload-btn"].listeners.click[0]();
  assert.equal(e1.calls.reload, 1);
  current = attached = true;
  popupListener({ t: "hubInfoChanged" });
  await new Promise((r) => setImmediate(r));
  assert(domIds["update-banner"].classList.contains("hidden"));
  assert.equal(domIds["activate-btn"].textContent, "Use This Browser");
  assert(!domIds["activate-btn"].disabled);
  assert.equal(domIds["attach-btn"].textContent, "Active Tab Attached");
  attached = false;
  refusedPopup = true;
  popupListener({ t: "hubInfoChanged" });
  await new Promise((r) => setImmediate(r));
  assert.equal(domIds["attach-btn"].textContent, "Refused Popup");
  assert(domIds["attach-btn"].disabled);
  await domIds["pause-btn"].listeners.click[0]();
  assert.equal(domIds["error-banner"].textContent, "Connection lost.");
  assert(!domIds["error-banner"].classList.contains("hidden"));

  console.log(JSON.stringify({
    userAttachedGroupCalls,
    groupUpdates: e1.calls.groupUpdate,
    ungroupCalls,
    listBefore: listBefore.map((t) => ({ id: t.tabId, agentCreated: t.agentCreated })),
    popupNormalGroupId: popupNormal.groupId,
    popupWinGroupId: popupWin.groupId,
    popupWinStillAgent,
    draggedKept,
    statusAfterKeepAgentCount: statusAfterKeep.status.agentCreatedCount,
    removedOnDetachOnly,
    survivingAfterClose,
    gidBeforePrune,
    gidAfterPrune,
    t4ClosedByPopup: !e1.tabs.has(t4.tabId) && statusAfterCloseAgent.status.agentCreatedCount === 0,
    safelyRetired,
    reusedGroupId: e2.api.windowGroupIds.get(1),
    reusedQuery: e2.calls.groupQuery,
    reusedUpdates: e2.calls.groupUpdate,
    arcTabStillOpen: e3.tabs.has(arcTab.tabId) && e3.api.userKeptTabs.has(arcTab.tabId),
    renderedItems,
    closeAgentHiddenAfterClick: closeAgentHidden,
    popupSent,
  }));
})();
"""
)

_BG_CROSS_WINDOW_AND_DETACH_HARNESS = (
    _BG_CREATE_ENV_JS
    + r"""
(async () => {
  const e = await createEnv({ windowTypes: { 1: "normal", 2: "normal" } });
  const tDragUngrouped = await e.api.handleRpc("tabs.create", { url: "https://drag-ungrouped.example" });
  const tDragOtherGroup = await e.api.handleRpc("tabs.create", { url: "https://drag-other-group.example" });
  const tPopupDetach = await e.api.handleRpc("tabs.create", { url: "https://popup-detach.example" });
  const tRpcDetach = await e.api.handleRpc("tabs.create", { url: "https://rpc-detach.example" });
  const tRemainAgent = await e.api.handleRpc("tabs.create", { url: "https://remain-agent.example" });
  const initialGroupIds = [
    tDragUngrouped.tabId, tDragOtherGroup.tabId, tPopupDetach.tabId, tRpcDetach.tabId, tRemainAgent.tabId,
  ].map((id) => e.api.agentTabGroupIds.get(id));

  const ungroupedTab = e.tabs.get(tDragUngrouped.tabId);
  ungroupedTab.windowId = 2;
  ungroupedTab.groupId = -1;
  e.listeners.updated.forEach((fn) => fn(tDragUngrouped.tabId, { groupId: -1 }, ungroupedTab));
  const dragUngroupedPromoted =
    !e.api.agentCreatedTabs.has(tDragUngrouped.tabId) &&
    e.api.userKeptTabs.has(tDragUngrouped.tabId) &&
    !e.api.agentTabGroupIds.has(tDragUngrouped.tabId);

  const otherGroupTab = e.tabs.get(tDragOtherGroup.tabId);
  otherGroupTab.windowId = 2;
  otherGroupTab.groupId = 99;
  e.listeners.updated.forEach((fn) => fn(tDragOtherGroup.tabId, { groupId: 99 }, otherGroupTab));
  const dragOtherGroupPromoted =
    !e.api.agentCreatedTabs.has(tDragOtherGroup.tabId) &&
    e.api.userKeptTabs.has(tDragOtherGroup.tabId) &&
    !e.api.agentTabGroupIds.has(tDragOtherGroup.tabId);

  await e.api.handleRpc("tabs.attach", { tabId: 1 });
  await e.popupMsg({ action: "detachTab", tabId: 1 });
  const userTabUntouched = !e.api.userKeptTabs.has(1);
  const popupDetachStatus = await e.popupMsg({ action: "detachTab", tabId: tPopupDetach.tabId });
  const popupDetachPromoted =
    !e.api.agentCreatedTabs.has(tPopupDetach.tabId) &&
    e.api.userKeptTabs.has(tPopupDetach.tabId) &&
    !e.api.agentTabGroupIds.has(tPopupDetach.tabId);
  await e.api.handleRpc("tabs.detach", { tabId: tRpcDetach.tabId });
  const rpcDetachStillAgent =
    e.api.agentCreatedTabs.has(tRpcDetach.tabId) &&
    !e.api.userKeptTabs.has(tRpcDetach.tabId) &&
    e.api.agentTabGroupIds.get(tRpcDetach.tabId) === 100;

  await e.api.handleRpc("tabs.detachAll", { closeAgentTabs: true });
  const survivingAfterClose = Array.from(e.tabs.keys()).sort((a, b) => a - b);
  const agentTabGroupIdsEmptyAfterClose = e.api.agentTabGroupIds.size === 0;

  const tGroupRemoved = await e.api.handleRpc("tabs.create", { url: "https://group-removed.example" });
  const groupRemovedId = e.api.agentTabGroupIds.get(tGroupRemoved.tabId);
  e.groups.delete(groupRemovedId);
  e.listeners.groupRemoved.forEach((fn) => fn({ id: groupRemovedId, windowId: 1 }));
  const clearedOnGroupRemoved = !e.api.agentTabGroupIds.has(tGroupRemoved.tabId) && !e.api.windowGroupIds.has(1);

  const tRemoved = await e.api.handleRpc("tabs.create", { url: "https://removed.example" });
  const trackedBeforeRemove = typeof e.api.agentTabGroupIds.get(tRemoved.tabId) === "number";
  await e.api.handleRpc("tabs.remove", { tabId: tRemoved.tabId });
  const clearedOnTabRemove = trackedBeforeRemove && !e.api.agentTabGroupIds.has(tRemoved.tabId);

  console.log(JSON.stringify({
    initialGroupIds,
    dragUngroupedPromoted,
    dragOtherGroupPromoted,
    userTabUntouched,
    popupDetachPromoted,
    popupDetachAgentCount: popupDetachStatus.status.agentCreatedCount,
    popupDetachAttachedIds: popupDetachStatus.status.attachedTabs.map((t) => t.tabId).sort((a, b) => a - b),
    rpcDetachStillAgent,
    survivingAfterClose,
    expectedSurvivors: [1, tDragUngrouped.tabId, tDragOtherGroup.tabId, tPopupDetach.tabId].sort((a, b) => a - b),
    agentTabGroupIdsEmptyAfterClose,
    clearedOnGroupRemoved,
    clearedOnTabRemove,
  }));
})();
"""
)


_BG_SW_RESTART_HARNESS = (
    _BG_CREATE_ENV_JS
    + r"""
(async () => {
  const sharedTabs = new Map([[1, { id: 1, windowId: 1, active: true, url: "https://user.example", title: "User Tab", groupId: -1 }]]);
  const sharedGroups = new Map();
  const sessionStore = new Map();

  const sw1 = await createEnv({ sharedTabs, sharedGroups, sessionStore });
  const tAgent = await sw1.api.handleRpc("tabs.create", { url: "https://agent.example" });
  const tKept = await sw1.api.handleRpc("tabs.create", { url: "https://kept.example" });
  const tStale = await sw1.api.handleRpc("tabs.create", { url: "https://stale.example" });
  await sw1.popupMsg({ action: "keepTab", tabId: tKept.tabId });
  sharedTabs.delete(tStale.tabId);
  await sw1.popupMsg({ action: "togglePause" });

  const sw2 = await createEnv({ sharedTabs, sharedGroups, sessionStore });
  await sw2.api.handleIncomingMessage({ t: "relay_status", connected: true });
  const [listAfterRestart, statusAfterRestart] = await Promise.all([
    sw2.api.handleRpc("tabs.list", {}),
    sw2.popupMsg({ action: "getStatus" }),
  ]);
  const groupRestored = sw2.api.agentTabGroupIds.get(tAgent.tabId);
  const keptRestored = sw2.api.userKeptTabs.has(tKept.tabId);
  const persistedAfterPrune = JSON.parse(sessionStore.get("mindroomTabOwnership"));
  assert.equal(statusAfterRestart.status.paused, true);
  assert.equal(sw2.calls.frames.filter((m) => m.t === "hello").at(-1).paused, true);
  const instanceId = sw1.calls.frames.find((m) => m.t === "hello").instanceId;
  assert.equal(sw2.calls.frames.find((m) => m.t === "hello").instanceId, instanceId);
  assert.equal(JSON.parse(sessionStore.get("mindroomInstanceId")), instanceId);
  assert.equal(sw2.calls.badges.at(-1), "II");
  assert.deepEqual(JSON.parse(JSON.stringify(sw2.calls.storageGet)), [["mindroomTabOwnership", "mindroomInstanceId", "mindroomPaused"]]);
  await sw2.popupMsg({ action: "togglePause" });
  assert.equal(sessionStore.get("mindroomPaused"), "false");

  await sw2.api.handleRpc("tabs.detachAll", { closeAgentTabs: true });
  const survivingAfterClose = Array.from(sharedTabs.keys()).sort((a, b) => a - b);
  const persistedAfterClose = JSON.parse(sessionStore.get("mindroomTabOwnership"));

  const tDrag = await sw2.api.handleRpc("tabs.create", { url: "https://drag-after-restart.example" });
  const sw3 = await createEnv({ sharedTabs, sharedGroups, sessionStore });
  sharedTabs.get(tDrag.tabId).groupId = -1;
  await Promise.all(sw3.listeners.updated.map((fn) => fn(tDrag.tabId, { groupId: -1 }, sharedTabs.get(tDrag.tabId))));
  const dragAfterRestartPromoted = !sw3.api.agentCreatedTabs.has(tDrag.tabId) && sw3.api.userKeptTabs.has(tDrag.tabId);
  await sw3.api.handleRpc("tabs.detachAll", { closeAgentTabs: true });
  const dragTabSurvivedClose = sharedTabs.has(tDrag.tabId);

  let raceEnv;
  raceEnv = await createEnv({
    onWindowsGet: async () => {
      await raceEnv.popupMsg({ action: "keepTab", tabId: 10 });
    },
  });
  await raceEnv.api.handleRpc("tabs.create", { url: "https://race-keep.example" });

  console.log(JSON.stringify({
    storageGetCountOnWake: sw2.calls.storageGet.length,
    listAfterRestart: listAfterRestart.map((t) => ({ id: t.tabId, agentCreated: t.agentCreated })),
    agentCreatedCountAfterRestart: statusAfterRestart.status.agentCreatedCount,
    groupRestored,
    keptRestored,
    persistedAfterPrune,
    survivingAfterClose,
    persistedAfterClose,
    dragAfterRestartPromoted,
    dragTabSurvivedClose,
    concurrentKeepGroupCalls: raceEnv.calls.group.length,
    concurrentKeepPromoted: !raceEnv.api.agentCreatedTabs.has(10) && raceEnv.api.userKeptTabs.has(10),
  }));
})();
"""
)


async def _run_extension_js_harness(script: str) -> dict[str, Any]:
    node_bin = shutil.which("node")
    if node_bin is None:
        pytest.skip("node binary required to execute extension JS harness")
    ext_dir = Path(__file__).resolve().parents[1] / "src/mindroom/desktop/browser_extension"
    proc = await asyncio.to_thread(
        subprocess.run,
        [
            node_bin,
            "--experimental-vm-modules",
            "-e",
            _RUN_EXTENSION_SCRIPT_JS + script,
            str(ext_dir / "background.js"),
            str(ext_dir / "popup.js"),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    result: dict[str, Any] = json.loads(proc.stdout)
    return result


@pytest.mark.asyncio
async def test_extension_worker_retires_pending_attachment_without_touching_next_one() -> None:
    """The late fake driver's result is dropped and drained before a new attachment on the same tab."""
    assert await _run_extension_js_harness(_BG_ATTACHMENT_TEARDOWN_HARNESS) == {
        "submittedBeforeCleanup": 1,
        "submittedWhileDetaching": 1,
        "rejected": True,
        "attaches": 2,
        "pageWork": 2,
        "detached": [1],
    }


@pytest.mark.asyncio
async def test_extension_background_and_popup_tab_groups_ownership_and_cleanup() -> None:
    """Real background.js & popup.js handle MindRoom tab groups, retry, Arc/Vivaldi fallback, drag-out keep, and teardown cleanup."""
    out = await _run_extension_js_harness(_BG_TAB_GROUPS_HARNESS)

    assert out["userAttachedGroupCalls"] == 0
    assert out["groupUpdates"] == [
        {"gid": 100, "props": {"title": "MindRoom", "color": "blue"}},
        {"gid": 101, "props": {"title": "MindRoom", "color": "blue"}},
    ]
    assert out["listBefore"] == [
        {"id": 1, "agentCreated": False},
        {"id": 10, "agentCreated": True},
        {"id": 11, "agentCreated": True},
        {"id": 12, "agentCreated": True},
    ]
    assert out["popupNormalGroupId"] == 100
    assert out["popupWinGroupId"] == -1
    assert out["popupWinStillAgent"] is True
    assert out["draggedKept"] is True
    assert out["ungroupCalls"] == [12]
    assert out["statusAfterKeepAgentCount"] == 3
    assert out["removedOnDetachOnly"] == []
    assert out["survivingAfterClose"] == [1, 11, 12]
    assert out["gidBeforePrune"] == 100
    assert out["gidAfterPrune"] == 101
    assert out["t4ClosedByPopup"] is True
    assert out["safelyRetired"] is True
    assert out["reusedGroupId"] == 77
    assert out["reusedQuery"] == [{"windowId": 1, "title": "MindRoom"}]
    assert out["reusedUpdates"] == []
    assert out["arcTabStillOpen"] is True
    assert out["renderedItems"] == [
        {"texts": ["User", "Detach"], "buttons": ["Detach"]},
        {"texts": ["Agent", "Agent", "Keep", "Detach"], "buttons": ["Keep", "Detach"]},
    ]
    assert out["closeAgentHiddenAfterClick"] is True
    assert out["popupSent"] == [
        {"action": "getStatus"},
        {"action": "keepTab", "tabId": 2},
        {"action": "closeAgentTabs"},
        {"action": "reloadExtension"},
        {"action": "getStatus"},
        {"action": "getStatus"},
        {"action": "togglePause"},
    ]


@pytest.mark.asyncio
async def test_extension_cross_window_drag_and_popup_detach_promote_agent_tabs() -> None:
    """Cross-window drag-out (ungrouped or other group) and popup single-tab detach promote agent tabs to userKeptTabs."""
    out = await _run_extension_js_harness(_BG_CROSS_WINDOW_AND_DETACH_HARNESS)

    assert out["initialGroupIds"] == [100, 100, 100, 100, 100]
    assert out["dragUngroupedPromoted"] is True
    assert out["dragOtherGroupPromoted"] is True
    assert out["userTabUntouched"] is True
    assert out["popupDetachPromoted"] is True
    assert out["popupDetachAgentCount"] == 2
    assert 12 not in out["popupDetachAttachedIds"]
    assert out["rpcDetachStillAgent"] is True
    assert out["survivingAfterClose"] == out["expectedSurvivors"]
    assert out["agentTabGroupIdsEmptyAfterClose"] is True
    assert out["clearedOnGroupRemoved"] is True
    assert out["clearedOnTabRemove"] is True


@pytest.mark.asyncio
async def test_extension_service_worker_only_clears_ownership_for_confirmed_removals() -> None:
    """The detach RPC returns removed or absent IDs but persists ownership for a rejected Chrome removal."""
    await _run_extension_js_harness(
        _BG_CREATE_ENV_JS
        + r"""
(async () => {
  const sessionStore = new Map();
  const e = await createEnv({ sessionStore });
  const refused = (await e.api.handleRpc("tabs.create", { url: "https://refused.example" })).tabId;
  const removed = (await e.api.handleRpc("tabs.create", { url: "https://removed.example" })).tabId;
  const absent = (await e.api.handleRpc("tabs.create", { url: "https://absent.example" })).tabId;
  const remove = e.chrome.tabs.remove;
  e.chrome.tabs.remove = async (id) => {
    assert(e.calls.detach.includes(id));
    if (id === refused) throw new Error("Tabs cannot be edited right now.");
    if (id === absent) throw new Error(`No tab with id: ${id}.`);
    return remove(id);
  };
  e.tabs.delete(absent);
  const result = await e.api.handleRpc("tabs.detachAll", { closeAgentTabs: true });
  assert.deepEqual(Array.from(result.removedTabIds).sort(), [removed, absent]);
  assert(e.tabs.has(refused));
  assert(!e.tabs.has(removed));
  const stored = JSON.parse(sessionStore.get("mindroomTabOwnership"));
  assert.deepEqual(stored.agentCreatedTabs, [refused]);
  assert.deepEqual(stored.agentTabGroupIds.map(([id]) => id), [refused]);
  const tabs = await e.api.handleRpc("tabs.list", {});
  assert(tabs.find((tab) => tab.tabId === refused).agentCreated);
  console.log(JSON.stringify({ ok: true }));
})().catch((err) => { console.error(err); process.exit(1); });
""",
    )


@pytest.mark.asyncio
async def test_extension_service_worker_scoped_detach_respects_current_ownership() -> None:
    """The browser can close an agent popup but must preserve a popup the user has kept."""
    await _run_extension_js_harness(
        _BG_CREATE_ENV_JS
        + r"""
(async () => {
  const e = await createEnv();
  const opener = (await e.api.handleRpc("tabs.create", { url: "https://opener.example" })).tabId;
  const [exclusive, kept, sibling] = [30, 31, 32];
  for (const id of [exclusive, kept, sibling]) {
    const popup = { id, windowId: 1, openerTabId: opener, url: "https://popup.example", groupId: -1 };
    e.tabs.set(id, popup);
    e.listeners.created.forEach((fn) => fn(popup));
  }
  await new Promise((resolve) => setImmediate(resolve));
  assert(e.api.agentCreatedTabs.has(kept));
  await e.api.handleRpc("tabs.keep", { tabId: kept });
  const result = await e.api.handleRpc("tabs.detach", { tabId: exclusive, closeAgentTab: true });
  await e.api.handleRpc("tabs.detach", { tabId: kept, closeAgentTab: true });
  assert.deepEqual(Array.from(result.removedTabIds), [exclusive]);
  assert(!e.tabs.has(exclusive));
  assert(e.tabs.has(kept));
  assert(e.tabs.has(sibling));
  assert.deepEqual(e.calls.detach, [exclusive, kept]);
  console.log(JSON.stringify({ ok: true }));
})().catch((err) => { console.error(err); process.exit(1); });
""",
    )


@pytest.mark.asyncio
async def test_extension_service_worker_restart_preserves_tab_ownership() -> None:
    """Persisted chrome.storage.session ownership survives MV3 service-worker restarts, prunes stale tabs, and respects Keep."""
    out = await _run_extension_js_harness(_BG_SW_RESTART_HARNESS)

    assert out["storageGetCountOnWake"] == 1
    assert out["listAfterRestart"] == [
        {"id": 1, "agentCreated": False},
        {"id": 10, "agentCreated": True},
        {"id": 11, "agentCreated": False},
    ]
    assert out["agentCreatedCountAfterRestart"] == 1
    assert out["groupRestored"] == 100
    assert out["keptRestored"] is True
    assert out["persistedAfterPrune"] == {
        "agentCreatedTabs": [10],
        "agentPopupTabs": [],
        "userKeptTabs": [11],
        "agentTabGroupIds": [[10, 100]],
    }
    assert out["survivingAfterClose"] == [1, 11]
    assert out["persistedAfterClose"] == {
        "agentCreatedTabs": [],
        "agentPopupTabs": [],
        "userKeptTabs": [11],
        "agentTabGroupIds": [],
    }
    assert out["dragAfterRestartPromoted"] is True
    assert out["dragTabSurvivedClose"] is True
    assert out["concurrentKeepGroupCalls"] == 0
    assert out["concurrentKeepPromoted"] is True


@pytest.mark.asyncio
async def test_popup_recovers_missing_receiver_without_replaying_actions() -> None:
    """Only a missing receiver activates recovery; the timer and recovery click recheck status."""
    await _run_extension_js_harness(
        _BG_CREATE_ENV_JS
        + r"""
(async () => {
  const e = await createEnv();
  let reachable = false;
  const { dom, sent, poll, visible, click } = await openPopup(e.chrome, async (msg) => {
    if (!reachable) missingReceiver();
    // Even a similarly worded application error is not a transport rejection.
    if (msg.action === "attachActiveTab") return { ok: false, error: missingReceiverMessage };
    return e.popupMsg(msg);
  });
  await flushMessages();
  assert(!visible("error-banner"), "A missing receiver should not show a raw transport error");
  assert(visible("recovery-banner"), "Reload must be available without a worker");
  assert(!visible("actions") && !visible("tabs-section") && !visible("update-banner"));
  assert.equal(e.calls.reload, 0);

  reachable = true;
  await poll();
  assert.equal(sent.at(-1).action, "getStatus");
  assert.equal(dom["status-pill"].textContent, "Waiting for MindRoom");
  assert(visible("actions") && visible("tabs-section") && !visible("recovery-banner"));
  await poll();
  assert.equal(sent.at(-1).action, "checkReload");

  await e.api.handleIncomingMessage({ t: "relay_status", connected: true });
  await click("attach-btn");
  assert(visible("error-banner") && !visible("recovery-banner"));
  assert.equal(e.calls.badges.at(-1), "ON");
  reachable = false;
  await poll();
  assert.equal(sent.at(-1).action, "checkReload");
  assert(visible("recovery-banner") && !visible("actions") && !visible("error-banner"));
  assert.equal(e.calls.badges.at(-1), "");
  await poll();
  assert.equal(sent.at(-1).action, "getStatus");
  assert.equal(e.calls.reload, 0);

  // This explicit click races a recovery: it must not reload a responding worker.
  reachable = true;
  await click("recover-btn");
  assert.equal(sent.at(-1).action, "getStatus");
  assert.equal(e.calls.reload, 0);
  assert.equal(e.calls.badges.at(-1), "ON");
  assert.equal(dom["status-pill"].textContent, "Connected");
  assert(!visible("recovery-banner") && !visible("error-banner"));

  reachable = false;
  await click("pause-btn");
  reachable = true;
  await poll();
  assert.equal(sent.filter((msg) => msg.action === "togglePause").length, 1);
  assert.equal(dom["status-pill"].textContent, "Connected");
  console.log("{}");
})();
""",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("recover", [False, True], ids=["session-restart", "popup-reload"])
async def test_extension_keeps_tab_moved_while_worker_unreachable(*, recover: bool) -> None:
    """Keep a tab dragged out of the MindRoom group even if the worker misses onUpdated."""
    await _run_extension_js_harness(
        _BG_CREATE_ENV_JS
        + f"const recover = {json.dumps(recover)};\n"
        + r"""
(async () => {
  const stores = { sessionStore: new Map(), localStore: new Map() };
  const first = await createEnv(stores);
  const { tabId: moved } = await first.api.handleRpc("tabs.create");
  const { tabId: peer } = await first.api.handleRpc("tabs.create");
  const groupId = first.tabs.get(moved).groupId;
  assert(groupId >= 0 && first.tabs.get(peer).groupId === groupId);
  await first.chrome.tabs.ungroup(moved); // The unreachable worker misses tabs.onUpdated.
  if (recover) {
    const popup = await openPopup(first.chrome, async () => missingReceiver());
    await flushMessages();
    await popup.click("recover-btn");
    assert.equal(first.calls.reload, 1);
  }
  const second = await createEnv({ ...stores, sharedTabs: first.tabs, sharedGroups: first.groups });
  assert((await second.popupMsg({ action: "closeAgentTabs" })).ok);
  assert(second.tabs.has(moved), "Close agent tabs must spare the tab moved out of the MindRoom group");
  assert(!second.tabs.has(peer));
  console.log("{}");
})();
""",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("fail_local_remove", [False, True], ids=["handoff-removed", "handoff-remove-failed"])
@pytest.mark.parametrize("worker_missing", [False, True], ids=["staged-update", "popup-recovery"])
async def test_extension_reload_preserves_pause_instance_and_live_tab_ownership(
    *,
    fail_local_remove: bool,
    worker_missing: bool,
) -> None:
    """Reload restores the handoff, but a worker restart preserves subsequent ownership changes."""
    await _run_extension_js_harness(
        _BG_CREATE_ENV_JS
        + f"const failLocalRemove = {json.dumps(fail_local_remove)}, workerMissing = {json.dumps(worker_missing)};\n"
        + r"""
(async () => {
  const sessionStore = new Map(), localStore = new Map();
  const first = await createEnv({ sessionStore, localStore, readDiskManifest: () => ({ manifest_version: 3, version: "1.2.0", key: "unpacked-key" }) });
  await first.api.handleIncomingMessage({ t: "relay_status", connected: true });
  const agent = await first.api.handleRpc("tabs.create", { url: "https://agent.example" });
  const kept = await first.api.handleRpc("tabs.create", { url: "https://kept.example" });
  const stale = await first.api.handleRpc("tabs.create", { url: "https://stale.example" });
  const keptAfterReload = await first.api.handleRpc("tabs.create", { url: "https://kept-after-reload.example" });
  await first.popupMsg({ action: "keepTab", tabId: kept.tabId });
  const groupId = first.api.agentTabGroupIds.get(agent.tabId);
  const instanceId = first.calls.frames.find((m) => m.t === "hello").instanceId;
  assert((await first.popupMsg({ action: "togglePause" })).status.paused);
  const popup = { id: 30, openerTabId: agent.tabId, url: "chrome://settings/", windowId: 1 };
  first.tabs.set(popup.id, popup);
  await first.listeners.created[0](popup);
  assert.equal(first.calls.frames.find((m) => m.method === "chrome.tabs.onCreated").params[0].agentPopup, true);
  for (const calls of [first.calls.attach, first.calls.remove]) assert(!calls.includes(popup.id));
  if (workerMissing) {
    const { click, visible, dom, sent } = await openPopup(first.chrome, async () => missingReceiver());
    await flushMessages();
    const save = first.chrome.storage.local.set;
    first.chrome.storage.local.set = async () => { throw new Error("Storage write failed"); };
    assert(visible("recovery-banner"), "Reload must be available without a worker");
    await click("recover-btn");
    assert.equal(first.calls.reload, 0);
    assert(visible("error-banner"));
    assert.match(dom["error-banner"].textContent, /restart your browser/i);
    assert(!localStore.has("mindroomReloadHandoff"));
    first.chrome.storage.local.set = save;
    await click("recover-btn");
    assert.deepEqual(sent.map(({ action }) => action), ["getStatus", "getStatus", "getStatus"]);
  } else {
    assert((await first.popupMsg({ action: "reloadExtension" })).ok);
  }
  assert.equal(first.calls.reload, 1);
  assert.equal(sessionStore.size, 0);
  first.tabs.delete(stale.tabId);

  const second = await createEnv({ sessionStore, localStore, sharedTabs: first.tabs, sharedGroups: first.groups, failLocalRemove });
  await second.api.handleIncomingMessage({ t: "relay_status", connected: true });
  assert.equal(second.calls.frames.find((m) => m.t === "hello").instanceId, instanceId);
  assert.equal(JSON.parse(sessionStore.get("mindroomInstanceId")), instanceId);
  assert((await second.popupMsg({ action: "getStatus" })).status.paused);
  for (const method of ["tabs.attach", "tabs.remove", "tabs.activate"]) {
    await assert.rejects(second.api.handleRpc(method, { tabId: agent.tabId }), /paused/);
  }
  await second.api.handleRpc("tabs.detach", { tabId: agent.tabId, closeAgentTab: true });
  assert(second.tabs.has(agent.tabId));
  await second.api.handleRpc("tabs.detachAll", { closeAgentTabs: true });
  assert((await second.api.handleRpc("tabs.list")).some((tab) => tab.tabId === agent.tabId));
  const popupRow = (await second.api.handleRpc("tabs.list")).find((tab) => tab.tabId === popup.id);
  assert.equal(popupRow.agentCreated, true);
  assert.equal(popupRow.agentPopup, true);
  assert.equal(popupRow.attached, false);
  assert(!(await second.popupMsg({ action: "togglePause" })).status.paused);
  second.tabs.get(1).active = false;
  popup.active = true;
  popup.url = "https://popup.example/";
  await assert.rejects(second.api.handleRpc("tabs.attach", { tabId: popup.id }), /refused popup/);
  const rejected = await second.popupMsg({ action: "attachActiveTab" });
  assert.equal(rejected.ok, false);
  assert.match(rejected.error, /refused popup/);
  assert(!second.calls.attach.includes(popup.id));
  assert.deepEqual(JSON.parse(sessionStore.get("mindroomTabOwnership")), {
    agentCreatedTabs: [agent.tabId, keptAfterReload.tabId, popup.id], agentPopupTabs: [popup.id],
    userKeptTabs: [kept.tabId], agentTabGroupIds: [[agent.tabId, groupId], [keptAfterReload.tabId, groupId]],
  });
  assert.deepEqual(JSON.parse(JSON.stringify(second.calls.storageGet)), [["mindroomTabOwnership", "mindroomInstanceId"]]);
  assert((await second.popupMsg({ action: "keepTab", tabId: keptAfterReload.tabId })).ok);
  assert.equal(localStore.has("mindroomReloadHandoff"), failLocalRemove);

  const third = await createEnv({ sessionStore, localStore, sharedTabs: second.tabs, sharedGroups: second.groups });
  assert((await third.popupMsg({ action: "closeAgentTabs" })).ok);
  assert(!third.tabs.has(agent.tabId));
  assert(!third.tabs.has(popup.id));
  assert(third.tabs.has(kept.tabId));
  assert(third.tabs.has(keptAfterReload.tabId));
  assert(!localStore.has("mindroomReloadHandoff"));
  console.log("{}");
})();
""",
    )


@pytest.mark.asyncio
async def test_overlapping_detach_preserves_unpaused_close() -> None:
    """A detach-only operation must not retire an in-flight request to close an owned tab."""
    await _run_extension_js_harness(
        _BG_CREATE_ENV_JS
        + r"""
(async () => {
  for (const method of ["tabs.detach", "tabs.detachAll"]) {
    const { api, tabs, debugger: driver } = await createEnv();
    const { tabId } = await api.handleRpc("tabs.create");
    let enter, release;
    const entered = new Promise(resolve => { enter = resolve; });
    const gate = new Promise(resolve => { release = resolve; });
    driver.detach = async () => { enter(); await gate; };
    const closing = api.handleRpc(method, { tabId, closeAgentTab: true, closeAgentTabs: true });
    await entered;
    await api.handleRpc("tabs.detachAll");
    release();
    assert.deepEqual(Array.from((await closing).removedTabIds), [tabId]);
    assert(!tabs.has(tabId));
  }
  console.log("{}");
})();
""",
    )


@pytest.mark.asyncio
async def test_extension_uses_hub_info_and_coalesces_debugger_attach() -> None:
    """Popup status follows hub connectivity; RPC and popup attach share one debugger operation."""
    await _run_extension_js_harness(
        _BG_CREATE_ENV_JS
        + r"""
(async () => {
  const e = await createEnv();
  for (const action of ["attachActiveTab", "activatePeer"]) {
    const failed = await e.popupMsg({ action });
    assert(!failed.ok);
    assert.equal(failed.error, "MindRoom Desktop is not connected.");
  }
  await e.api.handleIncomingMessage({ t: "relay_status", connected: true });
  for (const outdated of [false, true]) {
    await e.api.handleIncomingMessage({ t: "hub_info", bundledExtensionVersion: "1.2.0", activePeer: true, outdated });
    const { status } = await e.popupMsg({ action: "getStatus" });
    assert.equal(status.reloadVersion, null); // An older helper cannot verify which files would reload.
    assert.equal(status.isActivePeer, true);
    assert.equal(status.bundledExtensionVersion, "1.2.0");
  }
  await assert.rejects(e.api.handleRpc("tabs.create", { url: "chrome://settings" }), /restricted browser URL/);
  assert.equal(e.tabs.size, 1);
  const [rpc, popup] = await Promise.all([
    e.api.handleRpc("tabs.attach", { tabId: 1 }), e.popupMsg({ action: "attachActiveTab" }),
  ]);
  assert.equal(rpc.targetInfo.targetId, "t-1");
  assert.equal(rpc.agentCreated, false);
  assert(popup.ok && popup.status.activeTab.attached);
  assert.deepEqual(e.calls.attach, [1]);
  assert.deepEqual(e.calls.detach, []);
  const agent = await e.api.handleRpc("tabs.create", { active: true });
  e.tabs.get(1).active = false;
  assert.equal((await e.api.handleRpc("tabs.attach", { tabId: agent.tabId })).agentCreated, true);
  assert((await e.popupMsg({ action: "attachActiveTab" })).ok);
  assert.equal(e.calls.frames.findLast((m) => m.method === "extension.userAttachTab").params[0].agentCreated, true);
  const child = { id: 30, windowId: 1, openerTabId: agent.tabId, url: "https://child.example" };
  e.tabs.set(child.id, child);
  e.listeners.created.forEach((fn) => fn(child));
  await new Promise((r) => setImmediate(r));
  assert.equal(e.calls.frames.find((m) => m.method === "chrome.tabs.onPopupAttached").params[0].agentCreated, true);
  await e.api.handleIncomingMessage({ t: "relay_status", connected: false });
  const checkReset = async () => {
    const { status } = await e.popupMsg({ action: "getStatus" });
    assert(!status.relayConnected && !status.isActivePeer && !status.reloadVersion);
    assert.equal(status.bundledExtensionVersion, null);
  };
  await checkReset();
  await e.api.handleIncomingMessage({ t: "relay_status", connected: true });
  await e.api.handleIncomingMessage({ t: "hub_info", bundledExtensionVersion: "1.2.0", activePeer: true, outdated: true });
  e.listeners.portDisc[0]();
  await checkReset();
  console.log("{}");
})();
""",
    )


@pytest.mark.asyncio
async def test_reload_is_verified_against_each_extensions_own_manifest() -> None:
    """An unpacked update is independent of the installer; store and unchanged copies cannot reload it."""
    await _run_extension_js_harness(
        _BG_CREATE_ENV_JS
        + r"""
(async () => {
  const manifest = (version, key = "unpacked-key") => ({ manifest_version: 3, version, key });
  let staged = manifest("1.1.0");
  const managed = await createEnv({ localStore: new Map(), readDiskManifest: () => staged });
  const store = await createEnv({ localStore: new Map(), installType: "normal", readDiskManifest: () => staged });
  const otherUnpacked = await createEnv({ localStore: new Map(), readDiskManifest: () => manifest("1.1") });
  const peers = [managed, store, otherUnpacked];
  for (const peer of peers) {
    await peer.api.handleIncomingMessage({ t: "relay_status", connected: true });
    assert.equal((await peer.popupMsg({ action: "getStatus" })).status.reloadVersion, null);
  }

  // Chat copies the newer bundle, without a stamp or a message from the helper.
  staged = manifest("1.10.0");
  assert.equal((await managed.popupMsg({ action: "checkReload" })).status.reloadVersion, "1.10.0");
  for (const peer of [store, otherUnpacked]) {
    assert.equal((await peer.popupMsg({ action: "getStatus" })).status.reloadVersion, null);
    assert(!(await peer.popupMsg({ action: "reloadExtension" })).ok);
    assert.equal(peer.calls.reload, 0);
  }
  assert((await managed.popupMsg({ action: "reloadExtension" })).ok);
  assert.equal(managed.calls.reload, 1);
  // A stale popup must not trigger Reload after the update is removed or replaced.
  for (const replacement of [null, manifest("1.0"), manifest("1.2", "another-key"), manifest("1.99999")]) {
    staged = replacement;
    assert(!(await managed.popupMsg({ action: "reloadExtension" })).ok);
    assert.equal(managed.calls.reload, 1);
  }
  console.log("{}");
})();
""",
    )


@pytest.mark.asyncio
async def test_unpacked_popup_detects_chat_first_update_in_chromium(tmp_path: Path) -> None:
    """Copy only the bundle files, just as Chat can do without a running helper."""
    bundle = _bundled_browser_extension_dir()
    installed = shutil.copytree(bundle, tmp_path / "extension")
    manifest_file = installed / "manifest.json"
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    manifest_file.write_text(json.dumps({**manifest, "version": "1.0.0"}), encoding="utf-8")

    launch_options: dict[str, Any] = {}
    give_chromium_a_short_tmpdir(launch_options)
    async with async_playwright() as playwright:
        # Branded Chrome cannot sideload extensions; CI provisions the full Playwright Chromium build.
        if os.environ.get("GITHUB_ACTIONS") != "true" and not Path(playwright.chromium.executable_path).is_file():
            pytest.skip("Run `uv run playwright install --no-shell chromium` to test unpacked extensions")
        context = await playwright.chromium.launch_persistent_context(
            tmp_path / "profile",
            channel="chromium",
            args=[f"--disable-extensions-except={installed}", f"--load-extension={installed}"],
            ignore_default_args=["--disable-extensions"],
            **launch_options,
        )
        try:
            worker = next(iter(context.service_workers), None) or await context.wait_for_event("serviceworker")
            popup = await context.new_page()
            await popup.goto(worker.url.rsplit("/", 1)[0] + "/popup.html")
            await popup.locator("#version-label").filter(has_text="v1.0.0").wait_for()
            assert not await popup.locator("#update-banner").is_visible()

            shutil.copytree(bundle, installed, dirs_exist_ok=True)

            await (
                popup.locator("#update-text").filter(has_text=f"Extension v{manifest['version']} available").wait_for()
            )
            assert await popup.locator("#version-label").inner_text() == "v1.0.0"
        finally:
            await context.close()


@pytest.mark.asyncio
async def test_relay_ignores_boolean_tab_ids() -> None:
    """Boolean wire values must not alias real Chrome tab IDs 0 and 1."""
    relay, peer, _, _ = _make_fake_relay_with_announced_tab()
    tab = relay._register_tab_session(1, {"targetInfo": {"targetId": "one"}})
    tab.announced = True
    relay._on_peer_event(peer, "chrome.debugger.onEvent", [{"tabId": True}, "Page.loadEventFired", {}])
    relay._on_peer_event(peer, "chrome.debugger.onDetach", [{"tabId": True}])
    relay._on_peer_event(peer, "chrome.tabs.onRemoved", [True])
    relay._attach_from_payload({"tabId": False, "targetInfo": {"targetId": "invalid"}})
    assert relay._tab_sessions[1] is tab
    assert 0 not in relay._tab_sessions
    assert not relay._pending_events


@pytest.mark.asyncio
async def test_extension_target_id_recovers_from_catalogue_and_is_retired_on_removal(  # noqa: PLR0915 - one target lifecycle
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A slow shared attach can bind a catalogue ID, and only removal retires it."""
    registry = BrowserTabRegistry(retire_on_page_close=False)
    relay = AsyncMock(spec=ExtensionCDPRelay)
    relay.peer = Mock(instance_id="chrome-1", connected=True)
    controller = ExtensionBrowserController(
        registry,
        extension_hub=Mock(spec=BrowserExtensionHub, active_peer=relay.peer),
        is_admitted=lambda _: True,
    )
    controller.relay = cast("ExtensionCDPRelay", relay)
    relay.list_tabs.return_value = [
        {"tabId": 7, "attachable": True, "active": False, "agentCreated": True},
        {"tabId": 8, "attachable": True, "active": True, "agentCreated": False},
    ]
    expected = hashlib.sha256(b"chrome-1:7").hexdigest()[:12]
    fake_page = _FakePage()
    cdp = AsyncMock()
    cdp.send.return_value = {"targetInfo": {"targetId": "page-proof"}, "mindroomAttachmentId": "attachment"}
    fake_page.context = Mock(new_cdp_session=AsyncMock(return_value=cdp))
    page = cast("Page", fake_page)
    relay.tab_for_page_identity.return_value = None
    assert await controller.bind_new_page(page, relay) is None

    loop = asyncio.get_running_loop()
    now = loop.time()
    monkeypatch.setattr(loop, "time", lambda: now)
    queued, send, attached = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def attach(tab_id: int, *, before_send: Callable[[], None]) -> None:
        queued.set()
        await send.wait()
        before_send()
        assert tab_id == 7
        relay.tab_for_page_identity.return_value = 7
        relay.tab_ownership.return_value = True
        attached.set()

    async def prove_page() -> None:
        await attached.wait()
        assert await controller.bind_new_page(page, relay) == expected

    relay.attach_tab.side_effect = attach
    relay.has_announced_page.return_value = False
    async with asyncio.TaskGroup() as group:
        group.create_task(controller.ensure_target_attached(expected, live_pages=tuple))
        await queued.wait()
        group.create_task(controller.ensure_target_attached(expected, live_pages=tuple))
        group.create_task(prove_page())
        await asyncio.sleep(0)  # Let the co-waiter join before advancing the clock.
        loop.call_later(20, send.set)
        now += 20  # Attachment alone exceeds the 15-second Page budget.
    relay.attach_tab.assert_awaited_once()
    registry.active_target_id = expected
    [bound, unattached], empty = await controller.list_tabs()
    assert not empty
    assert (bound["targetId"], bound["active"], bound["attached"], bound["owned"]) == (expected, False, True, True)
    assert (unattached["active"], unattached["attached"]) == (True, False)
    assert registry.active_target_id == expected
    await controller.activate_tab(expected, page)
    relay.activate_tab.assert_awaited_once()
    assert relay.activate_tab.call_args.args == (7,)

    # A Keep decision updates ownership without changing the address or Page proof.
    relay.list_tabs.return_value[0]["agentCreated"] = False
    assert not (await controller.list_tabs())[0][0]["owned"]
    assert not registry.tabs[expected].owns_tab
    controller._drop_tab(relay, 7, retire=False)
    assert (await controller.list_tabs())[0][0]["targetId"] == expected
    assert expected not in registry.retired_target_ids
    controller._drop_tab(relay, 7)
    assert expected in registry.retired_target_ids
    replacement = (await controller.list_tabs())[0][0]["targetId"]
    assert replacement != expected
    relay.list_tabs.return_value = []
    assert await controller.list_tabs() == ([], True)
    assert replacement in registry.retired_target_ids


@pytest.mark.asyncio
async def test_explicit_read_rechecks_unbound_page_for_announced_tab(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retry proof on a new read without a new Page event, and never publish a different tab's proof."""
    relay, _, session, calls = _make_fake_relay_with_announced_tab()
    provider = _LocalPlaywrightDesktopBrowser(
        mode="extension",
        output_dir=tmp_path,
        call_timeout_seconds=1,
        extension_hub=Mock(spec=BrowserExtensionHub, active_peer=relay.peer),
    )
    other = relay._register_tab_session(8, {"targetInfo": {"targetId": "other"}})
    relay._emit_attached(other)
    relay.list_tabs = AsyncMock(return_value=[{"tabId": 7, "attachable": True, "agentCreated": False}])
    extension = provider._extension
    assert extension is not None
    extension.relay = relay
    page = _FakePage()
    context = _FakeContext([page])
    provider._browser = cast("Browser", _FakeBrowser([context]))
    cdp = AsyncMock()
    monkeypatch.setattr(context, "new_cdp_session", AsyncMock(return_value=cdp), raising=False)
    cdp.send.return_value = {}
    [tab], empty = await provider.list_tabs()
    assert not empty
    target_id = tab["targetId"]
    relay._emit_attached(session)
    await provider.sync_contexts()  # The ordinary event path could not prove this Page.
    assert await provider.list_tabs() == ([], False)
    cdp.send.return_value = await relay._handle_session_command(other.session_id, "Target.getTargetInfo", {})
    with pytest.raises(PlaywrightBrowserError):
        await provider.execute("console", {"targetId": target_id})
    assert not provider.registry.tabs
    cdp.send.return_value = await relay._handle_session_command(session.session_id, "Target.getTargetInfo", {})
    result = await provider.execute("console", {"targetId": target_id})
    assert result.payload["targetId"] == target_id
    assert provider.registry.tabs[target_id].page is page
    assert cdp.send.await_count == 3
    assert not calls


@pytest.mark.asyncio
@pytest.mark.parametrize("during", ["detach", "websocket-close"])
async def test_relay_releases_accepting_site_before_slow_teardown(monkeypatch: pytest.MonkeyPatch, during: str) -> None:
    """Even cancellation during peer or WebSocket teardown cannot strand an accepting relay listener."""
    _, peer, _, _ = _make_fake_relay_with_announced_tab()
    relay = ExtensionCDPRelay(BrowserExtensionHub(), peer)
    entered = asyncio.Event()

    async def pause() -> None:
        entered.set()
        await asyncio.Future()

    async def detach(method: str, params: object, **_kwargs: object) -> None:
        assert (method, params) == ("tabs.detachAll", {"closeAgentTabs": False})
        if during == "detach":
            await pause()

    monkeypatch.setattr(peer, "request", detach)
    url = urlsplit(await relay.start())
    runner = relay._runner
    assert runner is not None
    if during == "websocket-close":
        relay._ws = Mock(close=pause, closed=False)
    stop = asyncio.create_task(relay.stop())
    try:
        await asyncio.wait_for(entered.wait(), 3)
        assert runner.addresses == []
        with pytest.raises(ConnectionRefusedError):
            await asyncio.wait_for(asyncio.open_connection(url.hostname, url.port), 3)
    finally:
        stop.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(stop, 3)
        await relay.stop()
        await runner.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize(("peer_version", "close_tabs"), [("", False), ("1.2.0", False), ("1.2.1", True)])
async def test_extension_relay_stop_only_closes_tabs_with_safe_worker(peer_version: str, *, close_tabs: bool) -> None:
    """Old or unversioned peers must not run the unsafe automatic removal path."""
    relay, peer, _session, calls = _make_fake_relay_with_announced_tab()
    peer.extension_version = peer_version
    assert await relay.stop(close_agent_tabs=True) == frozenset()
    assert calls == [("tabs.detachAll", {"closeAgentTabs": close_tabs})]


async def _keep_tab_with_dialog_and_stop(
    sim: SimulatedChromeExtension,
    provider: _LocalPlaywrightDesktopBrowser,
    target_id: str,
    chrome_tab_id: int,
) -> None:
    """A dialog must survive Stop even though Python hasn't seen that the user kept its tab."""
    sim.simulate_tab_updated(chrome_tab_id, group_id=-1)
    assert chrome_tab_id in sim.user_kept_tab_ids
    tab = provider.registry.tabs[target_id]
    assert tab.owns_tab
    dialog = Mock(type="confirm", message="Continue?", default_value="", dismiss=AsyncMock())
    record_active_dialog(tab, dialog)

    await provider.execute("stop", {})
    dialog.dismiss.assert_not_called()
    assert tab.active_dialog is None


@pytest.mark.asyncio
@pytest.mark.parametrize("scoped_cleanup", [False, True], ids=["standalone", "native-account"])
async def test_extension_e2e_reconnect_and_teardown_cleanup(tmp_path: Path, *, scoped_cleanup: bool) -> None:
    """E2E extension mode surfaces owned tabs, groups agent tabs, preserves user/kept tabs on disconnect, and cleans up on stop/close."""
    pages = {
        "/user": "<html><title>User</title><body>User</body></html>",
        "/agent-temp": "<html><title>Agent Temp</title><body>Temp</body></html>",
        "/agent-kept": "<html><title>Agent Kept</title><body>Kept</body></html>",
        "/agent-teardown": "<html><title>Agent Teardown</title><body>Teardown</body></html>",
    }
    runner, port = await start_fixture_http_server(pages)
    base = f"http://127.0.0.1:{port}"
    try:
        async with extension_e2e_harness(
            tmp_path,
            initial_url=f"{base}/user",
            scoped_cleanup=scoped_cleanup,
        ) as (hub, sim, provider):
            user_tab = next(t for t in _listed_tabs(await provider.execute("tabs", {})) if "/user" in t["url"])
            user_id = str(user_tab["targetId"])
            temp_id = str((await provider.execute("open", {"targetUrl": f"{base}/agent-temp"})).payload["targetId"])
            kept_id = str((await provider.execute("open", {"targetUrl": f"{base}/agent-kept"})).payload["targetId"])
            assert provider._extension is not None
            tid_map = provider._extension._target_id_to_chrome_tab
            user_cid, temp_cid, kept_cid = tid_map[user_id], tid_map[temp_id], tid_map[kept_id]

            by_id = {str(t["targetId"]): t for t in _listed_tabs(await provider.execute("tabs", {}))}
            assert (by_id[user_id]["owned"], by_id[temp_id]["owned"], by_id[kept_id]["owned"]) == (False, True, True)
            assert sim.tab_group_id(user_cid) == -1
            assert sim.tab_group_id(temp_cid) == sim.tab_group_id(kept_cid) != -1
            assert (
                sim.tab_groups[sim.tab_group_id(temp_cid)]["title"],
                sim.tab_groups[sim.tab_group_id(temp_cid)]["color"],
            ) == ("MindRoom", "blue")

            await sim.disconnect_uds()
            await wait_for_condition(lambda: not provider.running)
            await sim.connect_uds()
            await wait_for_condition(lambda: hub.active_peer is not None)
            tabs = _listed_tabs(await provider.execute("tabs", {}))
            assert all(tab["targetId"] != temp_id for tab in tabs)
            await provider.execute("snapshot", {"targetId": user_id})
            await provider.execute("snapshot", {"targetId": kept_id})
            if scoped_cleanup:
                # The account reattaches after reconnect; Chrome still owns the creation record.
                await provider.execute("snapshot", {"targetId": temp_id})

            await _keep_tab_with_dialog_and_stop(sim, provider, kept_id, kept_cid)
            assert sim.detach_all_close_flags == ([] if scoped_cleanup else [True])
            await wait_for_condition(
                lambda: not any("/agent-temp" in str(i.get("url")) for i in sim._target_infos.values()),
            )
            assert temp_id in provider.registry.retired_target_ids
            assert temp_cid not in sim._agent_created_tabs
            assert not {user_id, kept_id} & provider.registry.retired_target_ids
            started = await provider.execute("start", {})
            by_id = {str(t["targetId"]): t for t in _listed_tabs(started)}
            assert (by_id[user_id]["owned"], by_id[kept_id]["owned"]) == (False, False)
            for target_id in (user_id, kept_id):
                assert (await provider.execute("snapshot", {"targetId": target_id})).payload["targetId"] == target_id
            with pytest.raises(PlaywrightBrowserError, match="not found or is already closed"):
                await provider.execute("snapshot", {"targetId": temp_id})

            await provider.execute("open", {"targetUrl": f"{base}/agent-teardown"})
            await provider.close()
            assert sim.detach_all_close_flags == ([] if scoped_cleanup else [True, True])
            await wait_for_condition(
                lambda: not any("/agent-teardown" in str(i.get("url")) for i in sim._target_infos.values()),
            )
            remaining_paths = {urlsplit(str(i.get("url"))).path for i in sim._target_infos.values()}
            assert {"/user", "/agent-kept"} <= remaining_paths
    finally:
        await runner.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("scoped_cleanup", [False, True], ids=["standalone", "native-account"])
async def test_stop_while_paused_preserves_agent_tabs(tmp_path: Path, *, scoped_cleanup: bool) -> None:
    """Even on an older worker, Pause lets the agent stop without closing its tabs."""
    async with extension_e2e_harness(tmp_path, scoped_cleanup=scoped_cleanup) as (hub, sim, provider):
        assert provider._extension is not None
        tab = await provider.open_tab(focus=True)
        chrome_id = provider._extension._target_id_to_chrome_tab[tab.target_id]
        peer = hub.active_peer
        assert peer is not None
        await sim.pause()
        await wait_for_condition(lambda: peer.paused)

        stopped = await provider.execute("stop", {})

        assert stopped.payload["running"] is False
        assert chrome_id in sim._agent_created_tabs
        assert chrome_id in sim._tab_to_target
        assert not sim.attached_tab_ids


@pytest.mark.asyncio
async def test_scoped_stop_closes_agent_tabs_without_live_attachments(tmp_path: Path) -> None:
    """Reconnecting drops the attachment without ending the unpaused account's cleanup responsibility."""
    async with extension_e2e_harness(tmp_path, scoped_cleanup=True) as (hub, sim, provider):
        assert provider._extension is not None
        first = await provider.open_tab(focus=True)
        first_id = provider._extension._target_id_to_chrome_tab[first.target_id]
        chrome_ids = {first_id}
        original_relay = provider._extension.relay
        original_peer = hub.active_peer
        assert original_relay is not None
        assert original_peer is not None

        await sim.disconnect_uds()
        await wait_for_condition(lambda: not provider.running)
        await sim.connect_uds()
        await wait_for_condition(lambda: hub.active_peer is not None and hub.active_peer is not original_peer)
        second = await provider.open_tab(focus=True)
        chrome_ids.add(provider._extension._target_id_to_chrome_tab[second.target_id])
        assert len(chrome_ids) == 2
        assert provider._extension.relay is not original_relay

        relay = provider._extension.relay
        assert relay is not None
        assert first_id not in relay._attached_tab_ids
        assert chrome_ids <= sim._agent_created_tabs
        await provider.execute("stop", {})
        await wait_for_condition(lambda: not chrome_ids.intersection(sim._tab_to_target))
        assert sim.detach_all_calls == 0
        assert not provider._extension._known_tab_ids


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["close", "act"])
async def test_owned_tab_can_be_closed_directly_after_extension_reconnect(tmp_path: Path, action: str) -> None:
    """Close can rebind a known owned tab without requiring a prior snapshot."""
    async with extension_e2e_harness(tmp_path, scoped_cleanup=True) as (hub, sim, provider):
        tab = await provider.open_tab(focus=True)
        assert provider._extension is not None
        chrome_id = provider._extension._target_id_to_chrome_tab[tab.target_id]
        peer = hub.active_peer
        await sim.disconnect_uds()
        await wait_for_condition(lambda: not provider.running)
        await sim.connect_uds()
        await wait_for_condition(lambda: hub.active_peer is not None and hub.active_peer is not peer)
        assert tab.target_id not in provider.registry.tabs
        params: dict[str, object] = {"targetId": tab.target_id}
        if action == "act":
            params["request"] = {"kind": "close"}
        assert (await provider.execute(action, params)).payload["targetId"] == tab.target_id
        await wait_for_condition(lambda: chrome_id not in sim._tab_to_target)


@pytest.mark.asyncio
async def test_scoped_relay_stop_retries_unconfirmed_tab_removal(monkeypatch: pytest.MonkeyPatch) -> None:
    """A replacement relay can retry closing an agent tab when Chrome didn't confirm its removal."""
    peer = ExtensionPeer("shared", Mock(is_closing=lambda: False), extension_version="1.3.1")
    detach = AsyncMock(side_effect=[{"removedTabIds": []}, {"removedTabIds": [1]}])
    monkeypatch.setattr(peer, "request", detach)
    hub = BrowserExtensionHub()
    known_tabs = {1}

    first = ExtensionCDPRelay(hub, peer, scoped_cleanup=True, known_tab_ids=known_tabs)
    assert await first.stop(close_agent_tabs=True) == frozenset()

    replacement = ExtensionCDPRelay(hub, peer, scoped_cleanup=True, known_tab_ids=known_tabs)
    assert await replacement.stop(close_agent_tabs=True) == frozenset({1})
    assert not known_tabs
    assert detach.await_count == 2
    detach.assert_awaited_with("tabs.detach", {"tabId": 1, "closeAgentTab": True})


@pytest.mark.asyncio
async def test_shared_peer_relay_stop_closes_only_exclusive_agent_tabs() -> None:
    """Only the last account attached to an agent-created tab may close it."""
    writer = Mock(is_closing=lambda: False, drain=AsyncMock())
    peer = ExtensionPeer("shared", writer, extension_version="1.3.1")
    hub = BrowserExtensionHub()
    calls: list[tuple[str, dict[str, Any]]] = []
    created = iter([1, 2, 4])
    open_tabs = {1, 2, 3, 4, 5}

    def respond(frame: bytes) -> None:
        sent = json.loads(frame[4:])
        method, params = sent["method"], sent["params"]
        calls.append((method, params))
        result: dict[str, Any] = {}
        if method in {"tabs.attach", "tabs.create"}:
            tab_id = next(created) if method == "tabs.create" else params["tabId"]
            result = {"tabId": tab_id, "targetInfo": {"targetId": f"tab-{tab_id}"}, "agentCreated": tab_id in {1, 2, 4}}
        elif method == "tabs.detach" and params.get("closeAgentTab") and params["tabId"] in {1, 2}:
            # Chrome reports that tab 4 has since been kept by the user; 3 and 5 were user tabs.
            open_tabs.remove(params["tabId"])
            result = {"removedTabIds": [params["tabId"]]}
        peer._resolve_response(sent["id"], {"result": result})

    writer.write.side_effect = respond
    first, second = (ExtensionCDPRelay(hub, peer, scoped_cleanup=True) for _ in range(2))
    try:
        await first.start()
        await second.start()
        for _ in range(3):
            await first._attach_via_rpc("tabs.create", {"url": "about:blank"})
        await first.attach_tab(5, before_send=lambda: None)
        for tab_id in (2, 3):
            await second.attach_tab(tab_id, before_send=lambda: None)
        calls.clear()
        assert await first.stop(close_agent_tabs=True) == frozenset({1})
        await second.attach_tab(2, before_send=lambda: None)  # The shared attachment needs no new RPC.
        assert open_tabs == {2, 3, 4, 5}
        assert await second.stop(close_agent_tabs=True) == frozenset({2})
        assert calls == [("tabs.detach", {"tabId": tab_id, "closeAgentTab": True}) for tab_id in (1, 4, 5, 2, 3)]
        assert open_tabs == {3, 4, 5}
    finally:
        await asyncio.gather(first.stop(), second.stop())


@pytest.mark.asyncio
async def test_shared_peer_relays_refuse_popup_without_adopting_it() -> None:
    """Even an unclosed popup is refused on every relay, without publishing a Page."""
    writer = Mock(is_closing=lambda: False, drain=AsyncMock())
    peer = ExtensionPeer("shared", writer, extension_version="1.3.1")
    hub = BrowserExtensionHub()
    calls: list[tuple[str, dict[str, Any]]] = []

    def respond(frame: bytes) -> None:
        sent = json.loads(frame[4:])
        method, params = sent["method"], sent["params"]
        calls.append((method, params))
        result: dict[str, Any] = {}
        if method == "tabs.create":
            result = {"tabId": 1, "targetInfo": {"targetId": "tab-1"}, "agentCreated": True}
        elif method == "tabs.list":
            peer._resolve_response(
                sent["id"],
                {"result": [{"tabId": 3, "agentCreated": True, "agentPopup": True, "attachable": True}]},
            )
            return
        peer._resolve_response(sent["id"], {"result": result})

    writer.write.side_effect = respond
    first, second = ExtensionCDPRelay(hub, peer), ExtensionCDPRelay(hub, peer)
    try:
        await first.start()
        await second.start()
        await first._handle_root_command("Target.createTarget", {"url": "about:blank"})
        popup = {
            "tabId": 2,
            "openerTabId": 1,
            "targetInfo": {"targetId": "tab-2"},
            "agentCreated": True,
        }
        hub._handle_peer_event(peer, "chrome.tabs.onPopupAttached", [popup])
        await wait_for_condition(lambda: any(method == "tabs.detach" for method, _ in calls))
        for relay in (first, second):
            assert 2 not in relay._tab_sessions
            with pytest.raises(ExtensionRPCError, match="admission policy"):
                await relay.attach_tab(2, before_send=lambda: None)
        # A popup created while paused need not have an onPopupAttached event at all.
        await first.list_tabs()
        with pytest.raises(ExtensionRPCError, match="admission policy"):
            await second.attach_tab(3, before_send=lambda: None)
    finally:
        await asyncio.gather(first.stop(), second.stop())


@pytest.mark.asyncio
async def test_scoped_relay_stop_does_not_close_tabs_left_by_an_earlier_relay() -> None:
    """A sole surviving account must not clean up another account's disconnected tabs."""
    writer = Mock(is_closing=lambda: False, drain=AsyncMock())
    peer = ExtensionPeer("shared", writer, extension_version="1.3.1")
    hub = BrowserExtensionHub()
    calls: list[tuple[str, dict[str, Any]]] = []
    open_tabs: set[int] = set()
    created = iter((1, 2))

    def respond(frame: bytes) -> None:
        sent = json.loads(frame[4:])
        method, params = sent["method"], sent["params"]
        calls.append((method, params))
        result: dict[str, Any] = {}
        if method == "tabs.create":
            tab_id = next(created)
            open_tabs.add(tab_id)
            result = {"tabId": tab_id, "targetInfo": {"targetId": f"tab-{tab_id}"}, "agentCreated": True}
        elif method == "tabs.detach" and params.get("closeAgentTab"):
            open_tabs.remove(params["tabId"])
            result = {"removedTabIds": [params["tabId"]]}
        elif method == "tabs.detachAll" and params["closeAgentTabs"]:
            result = {"removedTabIds": list(open_tabs)}
            open_tabs.clear()
        peer._resolve_response(sent["id"], {"result": result})

    writer.write.side_effect = respond
    first = ExtensionCDPRelay(hub, peer, scoped_cleanup=True)
    second = ExtensionCDPRelay(hub, peer, scoped_cleanup=True)
    try:
        for relay in (first, second):
            await relay.start()
            await relay._handle_root_command("Target.createTarget", {"url": "about:blank"})
        await second.stop()
        calls.clear()
        assert await first.stop(close_agent_tabs=True) == frozenset({1})
        assert calls == [("tabs.detach", {"tabId": 1, "closeAgentTab": True})]
        assert open_tabs == {2}
    finally:
        await asyncio.gather(first.stop(), second.stop())
