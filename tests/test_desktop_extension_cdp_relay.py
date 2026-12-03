"""End-to-end tests of ExtensionCDPRelay + LocalPlaywrightDesktopBrowser(mode='extension') on real Chromium."""

from __future__ import annotations

import asyncio
import io
import json
import re
import shutil
import stat
import subprocess
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, Mock
from urllib.parse import urlsplit

import httpx
import pytest
from PIL import Image

from mindroom.desktop.browser_contract import PlaywrightBrowserError
from mindroom.desktop.browser_extension_hub import BrowserExtensionHub, ExtensionPeer, ExtensionRPCError
from mindroom.desktop.extension_cdp_relay import ExtensionCDPRelay
from mindroom.desktop.filesystem import DesktopFilesystem
from mindroom.desktop.local_browser import LocalPlaywrightDesktopBrowser
from tests.desktop_extension_sim import (
    SimulatedChromeExtension,
    extension_e2e_harness,
    launch_headless_chromium,
    start_fixture_http_server,
    wait_for_condition,
)
from tests.test_desktop_local_browser import (
    _FakePage,
    _make_loopback_http_ws_handler,
    _patch_fake_dns,
    _probe_page_fetch,
    _probe_page_websocket,
    _stop_cdp_chromium,
)

if TYPE_CHECKING:
    from collections.abc import Callable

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


async def _verify_artifacts_and_lifecycle(
    provider: LocalPlaywrightDesktopBrowser,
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
    assert any("clicked-log:Ada" in str(entry.get("text")) for entry in console.payload["entries"])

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
    assert provider.registry.tabs[opened_id].page in provider.owned_pages
    await provider.execute("close", {"targetId": opened_id})
    assert opened_id in provider.registry.retired_target_ids
    with pytest.raises(PlaywrightBrowserError, match="not found or is already closed"):
        await provider.execute("snapshot", {"targetId": opened_id})


@pytest.mark.asyncio
async def test_extension_e2e_lazy_attach_chunked_screenshot_pdf_upload_and_close(tmp_path: Path) -> None:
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

            tabs = (await provider.execute("tabs", {})).payload["tabs"]
            assert isinstance(tabs, list)
            fixture_tab = next(t for t in tabs if "/fixture" in t["url"])
            second_tab = next(t for t in tabs if t["url"].endswith("/second"))
            unused_id = next(str(t["targetId"]) for t in tabs if t["url"].endswith("?unused"))
            assert fixture_tab["attached"] is False
            assert second_tab["attached"] is False
            pre_id, second_id = str(fixture_tab["targetId"]), str(second_tab["targetId"])
            assert re.fullmatch(r"[0-9a-f]{12}", pre_id)

            # 2. Closing an unattached tab calls tabs.remove directly without attaching a debugger.
            assert (await provider.execute("close", {"targetId": unused_id})).payload["targetId"] == unused_id
            assert sim.attach_calls == 0
            assert unused_id in provider.registry.retired_target_ids

            # 3. Lazy attach via snapshot/focus/act preserves the EXACT same targetId.
            fixture, second = await asyncio.gather(
                provider.execute("snapshot", {"targetId": pre_id}),
                provider.execute("snapshot", {"targetId": second_id}),
            )
            assert fixture.payload["title"] == "MindRoom Extension Fixture"
            assert second.payload["title"] == "Second Tab"
            assert sim.attach_calls == 2
            assert provider.registry.active_target_id is None
            tabs_after = (await provider.execute("tabs", {})).payload["tabs"]
            assert next(t for t in tabs_after if t["targetId"] == pre_id)["attached"] is True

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
            user_tab = next(t for t in (await provider.execute("tabs", {})).payload["tabs"] if "/user" in t["url"])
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
            strict_provider = LocalPlaywrightDesktopBrowser(
                mode="extension",
                output_dir=tmp_path / "strict-out",
                allow_private_networks=False,
                extension_hub=hub,
            )
            try:
                await strict_provider.execute("start", {})
                context = await strict_provider.primary_context()
                guarded_page = await context.new_page()
                strict_provider.owned_pages.add(guarded_page)
                await strict_provider.install_page_route(guarded_page)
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
            user_tab = next(t for t in (await provider.execute("tabs", {})).payload["tabs"] if "/page" in t["url"])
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
            tabs_after = (await provider.execute("tabs", {})).payload["tabs"]
            assert next(t for t in tabs_after if t["targetId"] == pre_id)["attached"] is True

            # 3. Mid-session peer disconnect cleanly tears down and reports reconnectable error; reconnecting recovers.
            await sim.disconnect_uds()
            await wait_for_condition(lambda: not provider.running)
            with pytest.raises(PlaywrightBrowserError, match="not connected"):
                await provider.execute("start", {})

            await sim.connect_uds()
            await wait_for_condition(lambda: hub.active_peer is not None)
            recovered = await provider.execute("tabs", {})
            assert recovered.payload["running"] is True
            assert any("/page" in t["url"] for t in recovered.payload["tabs"])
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
        provider = LocalPlaywrightDesktopBrowser(
            mode="extension",
            output_dir=tmp_path / "out",
            allow_private_networks=True,
            extension_hub=hub,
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
            tabs_a = (await provider.execute("tabs", {})).payload["tabs"]
            tab_a = next(t for t in tabs_a if "/browser-a" in t["url"])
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
            tabs_b = (await provider.execute("tabs", {})).payload["tabs"]
            assert any("/browser-b" in t["url"] for t in tabs_b)
            assert not any("/browser-a" in t["url"] for t in tabs_b)
            tab_b = next(t for t in tabs_b if "/browser-b" in t["url"])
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
            tabs_failover = (await provider.execute("tabs", {})).payload["tabs"]
            assert any("/browser-a" in t["url"] for t in tabs_failover)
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
    """Out-of-order page readiness preserves listed IDs; old relay callbacks cannot bind."""
    from types import SimpleNamespace  # noqa: PLC0415
    from unittest.mock import AsyncMock  # noqa: PLC0415

    from mindroom.browser import page_controller as pc  # noqa: PLC0415
    from mindroom.desktop.local_browser_extension import ExtensionBrowserController  # noqa: PLC0415

    registry = pc.BrowserTabRegistry(fallback_active_on_close=False, fallback_to_any_tab=False)
    controller = ExtensionBrowserController(registry)
    relay, peer, first, _ = _make_fake_relay_with_announced_tab()
    second = relay._register_tab_session(8, {"targetId": "t-8"})
    popup = relay._register_tab_session(9, {"targetId": "t-9"}, opener_target_id="t-7")
    for session in (first, second, popup):
        relay._emit_attached(session)
    controller.relay = relay
    relay.list_tabs = AsyncMock(return_value=[{"tabId": n, "attachable": True} for n in (7, 8)])
    first_id, second_id = [tab["targetId"] for tab in await controller.list_tabs()]

    def page_for(session: Any) -> Any:  # noqa: ANN401
        cdp = SimpleNamespace(
            send=lambda method: relay._handle_session_command(session.session_id, method, {}),
            detach=AsyncMock(),
        )
        page = _FakePage()
        page.context = SimpleNamespace(new_cdp_session=AsyncMock(return_value=cdp))
        return page

    first_page, second_page, popup_page = map(page_for, (first, second, popup))
    assert await controller.bind_new_page(second_page, relay) == second_id
    popup_id = await controller.bind_new_page(popup_page, relay)
    assert popup_id not in {None, first_id, second_id}
    assert await controller.bind_new_page(first_page, relay) == first_id
    first_page.url = "https://example.org/reloaded"
    assert await controller.bind_new_page(first_page, relay) == first_id
    assert registry.tabs[first_id].page is first_page
    assert registry.tabs[second_id].page is second_page
    assert registry.active_target_id is None

    relay._on_peer_event(peer, "chrome.debugger.onDetach", [{"tabId": 7}, "detached"])
    relay._register_tab_session(7, {"targetId": "t-7"})
    assert await controller.bind_new_page(first_page, relay) is None
    controller.reset_session_state()
    assert await controller.bind_new_page(page_for(second), relay) is None


@pytest.mark.asyncio
async def test_extension_controller_wraps_hub_start_error(tmp_path: Path) -> None:
    """Report a hub startup error as a browser error."""
    from mindroom.browser import page_controller as pc  # noqa: PLC0415
    from mindroom.desktop.local_browser_extension import ExtensionBrowserController  # noqa: PLC0415

    registry = pc.BrowserTabRegistry()
    # Hub start failure (e.g. non-socket file occupying socket path) maps cleanly to PlaywrightBrowserError.
    occupied = tmp_path / "occupied" / "relay.sock"
    occupied.parent.mkdir(mode=0o700)
    occupied.write_text("not-a-socket", encoding="utf-8")
    broken_controller = ExtensionBrowserController(registry, extension_hub=BrowserExtensionHub(socket_path=occupied))
    with pytest.raises(PlaywrightBrowserError, match="Failed to start browser extension relay hub"):
        await broken_controller.start_relay(on_relay_invalidated=lambda _relay: None)


def _make_fake_relay_with_announced_tab() -> tuple[Any, Any, Any, list[tuple[str, dict[str, Any]]]]:
    from types import SimpleNamespace  # noqa: PLC0415

    rpc_calls: list[tuple[str, dict[str, Any]]] = []

    class _FakePeer:
        peer_id = "peer-1"
        user_agent = "Mozilla/5.0 Chrome/135.0.0.0"
        connected = True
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
    relay = ExtensionCDPRelay(SimpleNamespace(), peer)  # type: ignore[arg-type]
    session = relay._register_tab_session(
        7,
        {"targetId": "t-7", "type": "page", "title": "Tab 7", "url": "https://a.test"},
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
    async with asyncio.timeout(3), asyncio.TaskGroup() as group:
        waiter = group.create_task(relay.attach_tab(7, before_send=lambda: None))
        sent = await calls.get()
        assert sent["method"] == "tabs.attach"
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        stop = group.create_task(relay.stop())
        await asyncio.sleep(0)
        assert calls.empty()
        with pytest.raises(ExtensionRPCError, match="no longer current"):
            await relay.attach_tab(8, before_send=lambda: None)
        if replies:
            peer.resolve_response(sent["id"], {"result": {"tabId": 7, "targetInfo": {"targetId": "late"}}})
        detach = await calls.get()
        assert detach["method"] == "tabs.detachAll"
        assert not relay._tab_sessions
        peer.resolve_response(detach["id"], {"result": {}})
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
    relay._pending_events.clear()
    vsid_oopif = (
        await relay._handle_session_command(
            browser_sid,
            "Target.attachToTarget",
            {"targetId": "oopif-1", "flatten": True},
        )
    )["sessionId"]
    assert vsid_oopif != "real-child-1"
    await relay._handle_session_command(vsid_oopif, "DOM.getBoxModel", {"backendNodeId": 5})
    assert rpc_calls[-1] == (
        "debugger.sendCommand",
        {"tabId": 7, "method": "DOM.getBoxModel", "params": {"backendNodeId": 5}, "sessionId": "real-child-1"},
    )

    # Detaching the OOPIF virtual session preserves the real Chrome child session.
    relay._pending_events.clear()
    await relay._handle_session_command(browser_sid, "Target.detachFromTarget", {"sessionId": vsid_oopif})
    assert relay._pending_events.popleft() == {
        "method": "Target.detachedFromTarget",
        "params": {"sessionId": vsid_oopif, "targetId": "oopif-1"},
        "sessionId": browser_sid,
    }
    assert "real-child-1" in relay._child_sessions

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
async def test_extension_e2e_cdp_ax_snapshot_shadow_dom_and_oopif_targeting(tmp_path: Path) -> None:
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
      <iframe id="xorigin" src="http://localhost:{child_port}/child" width="320" height="120"></iframe>
      <script>
        const sh = document.getElementById("sh-host").attachShadow({{ mode: "open" }});
        sh.innerHTML = '<button id="sh-btn" onclick="window.__shClicks=(window.__shClicks||0)+1">Shadow Action</button>';
      </script>
    </body></html>"""
    parent_runner, parent_port = await start_fixture_http_server({"/parent": parent_html})
    try:
        async with extension_e2e_harness(tmp_path, initial_url=f"http://127.0.0.1:{parent_port}/parent") as (
            _hub,
            _sim,
            provider,
        ):
            tabs = (await provider.execute("tabs", {})).payload["tabs"]
            target_id = str(next(t for t in tabs if "/parent" in t["url"])["targetId"])
            snap = await provider.execute("snapshot", {"targetId": target_id})
            assert snap.payload["status"] == "ok"
            tab = provider.registry.tabs[target_id]
            assert any(ref.backend_dom_node_id is not None for ref in tab.ref_targets.values())

            sh_ref = next(ref for ref, target in tab.ref_targets.items() if target.in_shadow_dom)
            oopif_ref = next(ref for ref, target in tab.ref_targets.items() if target.is_oopif)
            await provider.execute("act", {"targetId": target_id, "request": {"kind": "click", "ref": sh_ref}})
            await provider.execute("act", {"targetId": target_id, "request": {"kind": "click", "ref": oopif_ref}})

            assert await tab.page.evaluate("() => window.__shClicks") == 1
            child_frame = next(frame for frame in tab.page.frames if "/child" in frame.url)
            assert await child_frame.evaluate("() => window.__oopifClicks") == 1
            assert await tab.page.title() == "Extension CDP AX"
    finally:
        await parent_runner.cleanup()
        await child_runner.cleanup()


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
    node_bin = shutil.which("node")
    if node_bin is not None:
        bg_js = Path(__file__).resolve().parents[1] / "src/mindroom/desktop/browser_extension/background.js"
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
const src = fs.readFileSync(process.argv[1], "utf8");
vm.runInNewContext(src + "\n;globalThis.__handleRpc = handleRpc;", sandbox);
(async () => {
  const bg = await sandbox.__handleRpc("tabs.create", { url: "https://bg.example" });
  const fg = await sandbox.__handleRpc("tabs.create", { url: "https://fg.example", active: true });
  await sandbox.__handleRpc("debugger.sendCommand", { tabId: bg.tabId, method: "Page.bringToFront", params: {} });
  const afterBringToFront = { tabs: calls.updateTab.length, wins: calls.updateWin.length };
  await sandbox.__handleRpc("tabs.activate", { tabId: bg.tabId });
  console.log(JSON.stringify({ calls, afterBringToFront, bgTabId: bg.tabId, fgTabId: fg.tabId }));
})();
"""
        proc = await asyncio.to_thread(
            subprocess.run,
            [node_bin, "-e", harness, str(bg_js)],
            capture_output=True,
            text=True,
            check=True,
        )
        out = json.loads(proc.stdout)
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

function createEnv({ withTabGroups = true, existingGroups = [], windowTypes = {}, groupFailModes = [], sharedTabs, sharedGroups, sessionStore, onWindowsGet } = {}) {
  const tabs = sharedTabs || new Map([[1, { id: 1, windowId: 1, active: true, url: "https://user.example", title: "User Tab" }]]);
  let nextTabId = Math.max(9, ...tabs.keys()) + 1;
  const groups = sharedGroups || new Map(existingGroups.map((g) => [g.id, { ...g }]));
  let nextGroupId = Math.max(99, ...groups.keys()) + 1;
  const listeners = { created: [], updated: [], removed: [], groupRemoved: [], msg: [], portMsg: [], portDisc: [] };
  const calls = { group: [], ungroup: [], groupUpdate: [], groupQuery: [], remove: [], detach: [], storageGet: [], storageSet: [] };
  const makeEv = (bucket) => ({ addListener: (fn) => bucket.push(fn) });
  const noop = () => {};
  const port = { onMessage: makeEv(listeners.portMsg), onDisconnect: makeEv(listeners.portDisc), postMessage: noop };

  const chrome = {
    action: { setBadgeText: async () => {}, setBadgeBackgroundColor: async () => {} },
    alarms: { create: async () => {}, onAlarm: { addListener: noop } },
    debugger: {
      attach: async () => {},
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
    runtime: {
      getManifest: () => ({ version: "1.1.0" }),
      connectNative: () => port,
      onMessage: makeEv(listeners.msg), onStartup: { addListener: noop }, onInstalled: { addListener: noop },
    },
  };
  if (sessionStore) {
    chrome.storage = {
      session: {
        get: async (key) => {
          calls.storageGet.push(key);
          return typeof key === "string" && sessionStore.has(key) ? { [key]: JSON.parse(sessionStore.get(key)) } : {};
        },
        set: async (items) => {
          calls.storageSet.push(items);
          for (const [k, v] of Object.entries(items)) sessionStore.set(k, JSON.stringify(v));
        },
      },
    };
  }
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
    setTimeout: (fn) => { fn(); return 0; },
    setInterval: () => 0, clearInterval: noop, navigator: { userAgent: "Chrome/135" }, chrome,
  };
  const src = fs.readFileSync(process.argv[1], "utf8");
  vm.runInNewContext(
    src + "\n;globalThis.__api = { handleRpc, handleIncomingMessage, agentCreatedTabs, userKeptTabs, agentTabGroupIds, windowGroupIds };",
    sandbox,
  );
  const popupMsg = (msg) => new Promise((resolve) => listeners.msg[0](msg, {}, resolve));
  return { api: sandbox.__api, tabs, groups, listeners, calls, popupMsg, debugger: chrome.debugger };
}
"""

_BG_ATTACHMENT_TEARDOWN_HARNESS = (
    _BG_CREATE_ENV_JS
    + r"""
(async () => {
  const env = createEnv();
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
  const e1 = createEnv({
    windowTypes: { 1: "normal", 2: "popup" },
    groupFailModes: ["Tabs cannot be edited right now (user may be dragging a tab)."],
  });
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

  const e2 = createEnv({ existingGroups: [{ id: 77, windowId: 1, title: "MindRoom", color: "blue" }] });
  await e2.api.handleRpc("tabs.create", { url: "https://reused.example" });

  const e3 = createEnv({ withTabGroups: false });
  const arcTab = await e3.api.handleRpc("tabs.create", { url: "https://arc.example" });
  await e3.api.handleRpc("tabs.keep", { tabId: arcTab.tabId });
  await e3.api.handleRpc("tabs.detachAll", { closeAgentTabs: true });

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
  const domIds = {};
  for (const id of ["status-pill", "browser-label", "version-label", "error-banner", "attach-btn", "pause-btn", "activate-btn", "attached-count", "close-agent-tabs-btn", "detach-all-btn", "attached-list", "empty-tabs"]) {
    domIds[id] = makeEl();
  }
  const popupSent = [];
  const popupSandbox = {
    document: { getElementById: (id) => domIds[id], createElement: (tag) => makeEl(tag) },
    chrome: {
      runtime: {
        sendMessage: async (msg) => {
          popupSent.push(msg);
          return {
            ok: true,
            status: {
              connected: true, relayConnected: true, paused: false, browserName: "Chrome", extensionVersion: "1.1.0",
              agentCreatedCount: msg.action === "closeAgentTabs" ? 0 : 1,
              attachedTabs: [
                { tabId: 1, title: "User", url: "https://u.test", agentCreated: false, attachable: true, attached: true },
                { tabId: 2, title: "Agent", url: "https://a.test", agentCreated: true, attachable: true, attached: true },
              ],
              activeTab: null,
            },
          };
        },
      },
    },
  };
  vm.runInNewContext(fs.readFileSync(process.argv[2], "utf8"), popupSandbox);
  await new Promise((r) => setImmediate(r));
  const renderedItems = domIds["attached-list"].children.map((li) => ({
    texts: li.children.flatMap((c) => c.children.map((n) => n.textContent)),
    buttons: li.children[1].children.map((b) => b.textContent),
  }));
  domIds["attached-list"].children[1].children[1].children[0].listeners.click[0]();
  domIds["close-agent-tabs-btn"].listeners.click[0]();
  await new Promise((r) => setImmediate(r));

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
    closeAgentHiddenAfterClick: domIds["close-agent-tabs-btn"].classList.contains("hidden"),
    popupSent,
  }));
})();
"""
)

_BG_CROSS_WINDOW_AND_DETACH_HARNESS = (
    _BG_CREATE_ENV_JS
    + r"""
(async () => {
  const e = createEnv({ windowTypes: { 1: "normal", 2: "normal" } });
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

  const sw1 = createEnv({ sharedTabs, sharedGroups, sessionStore });
  const tAgent = await sw1.api.handleRpc("tabs.create", { url: "https://agent.example" });
  const tKept = await sw1.api.handleRpc("tabs.create", { url: "https://kept.example" });
  const tStale = await sw1.api.handleRpc("tabs.create", { url: "https://stale.example" });
  await sw1.popupMsg({ action: "keepTab", tabId: tKept.tabId });
  sharedTabs.delete(tStale.tabId);

  const sw2 = createEnv({ sharedTabs, sharedGroups, sessionStore });
  const [listAfterRestart, statusAfterRestart] = await Promise.all([
    sw2.api.handleRpc("tabs.list", {}),
    sw2.popupMsg({ action: "getStatus" }),
  ]);
  const groupRestored = sw2.api.agentTabGroupIds.get(tAgent.tabId);
  const keptRestored = sw2.api.userKeptTabs.has(tKept.tabId);
  const persistedAfterPrune = JSON.parse(sessionStore.get("mindroomTabOwnership"));

  await sw2.api.handleRpc("tabs.detachAll", { closeAgentTabs: true });
  const survivingAfterClose = Array.from(sharedTabs.keys()).sort((a, b) => a - b);
  const persistedAfterClose = JSON.parse(sessionStore.get("mindroomTabOwnership"));

  const tDrag = await sw2.api.handleRpc("tabs.create", { url: "https://drag-after-restart.example" });
  const sw3 = createEnv({ sharedTabs, sharedGroups, sessionStore });
  sharedTabs.get(tDrag.tabId).groupId = -1;
  await Promise.all(sw3.listeners.updated.map((fn) => fn(tDrag.tabId, { groupId: -1 }, sharedTabs.get(tDrag.tabId))));
  const dragAfterRestartPromoted = !sw3.api.agentCreatedTabs.has(tDrag.tabId) && sw3.api.userKeptTabs.has(tDrag.tabId);
  await sw3.api.handleRpc("tabs.detachAll", { closeAgentTabs: true });
  const dragTabSurvivedClose = sharedTabs.has(tDrag.tabId);

  let raceEnv;
  raceEnv = createEnv({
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
        [node_bin, "-e", script, str(ext_dir / "background.js"), str(ext_dir / "popup.js")],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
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
        "userKeptTabs": [11],
        "agentTabGroupIds": [[10, 100]],
    }
    assert out["survivingAfterClose"] == [1, 11]
    assert out["persistedAfterClose"] == {
        "agentCreatedTabs": [],
        "userKeptTabs": [11],
        "agentTabGroupIds": [],
    }
    assert out["dragAfterRestartPromoted"] is True
    assert out["dragTabSurvivedClose"] is True
    assert out["concurrentKeepGroupCalls"] == 0
    assert out["concurrentKeepPromoted"] is True


@pytest.mark.asyncio
async def test_extension_relay_stop_flags() -> None:
    """Relay teardown only closes agent tabs when requested."""
    relay_default, _peer1, _session1, calls_default = _make_fake_relay_with_announced_tab()
    await relay_default.stop()
    assert calls_default == [("tabs.detachAll", {"closeAgentTabs": False})]

    relay_close, _peer2, _session2, calls_close = _make_fake_relay_with_announced_tab()
    await relay_close.stop(close_agent_tabs=True)
    assert calls_close == [("tabs.detachAll", {"closeAgentTabs": True})]


@pytest.mark.asyncio
async def test_cancelled_extension_detach_drains_the_relay_listener(monkeypatch: pytest.MonkeyPatch) -> None:
    """One shutdown cancellation must not strand the relay after it marks itself stopped."""
    _, peer, _, _ = _make_fake_relay_with_announced_tab()
    relay = ExtensionCDPRelay(BrowserExtensionHub(), peer)
    entered = asyncio.Event()

    async def detach(method: str, _params: object, **_kwargs: object) -> None:
        assert method == "tabs.detachAll"
        entered.set()
        await asyncio.Future()

    monkeypatch.setattr(peer, "request", detach)
    url = urlsplit(await relay.start())
    runner = relay._runner
    assert runner is not None
    stop = asyncio.create_task(relay.stop())
    try:
        await asyncio.wait_for(entered.wait(), 3)
        stop.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(stop, 3)
        await relay.stop()
        assert runner.addresses == []
        with pytest.raises(ConnectionRefusedError):
            await asyncio.wait_for(asyncio.open_connection(url.hostname, url.port), 3)
    finally:
        await runner.cleanup()


@pytest.mark.asyncio
async def test_extension_e2e_tab_groups_owned_flag_and_teardown_cleanup(tmp_path: Path) -> None:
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
        async with extension_e2e_harness(tmp_path, initial_url=f"{base}/user") as (hub, sim, provider):
            user_tab = next(t for t in (await provider.execute("tabs", {})).payload["tabs"] if "/user" in t["url"])
            user_id = str(user_tab["targetId"])
            temp_id = str((await provider.execute("open", {"targetUrl": f"{base}/agent-temp"})).payload["targetId"])
            kept_id = str((await provider.execute("open", {"targetUrl": f"{base}/agent-kept"})).payload["targetId"])
            assert provider._extension is not None
            tid_map = provider._extension._target_id_to_chrome_tab
            user_cid, temp_cid, kept_cid = tid_map[user_id], tid_map[temp_id], tid_map[kept_id]

            by_id = {str(t["targetId"]): t for t in (await provider.execute("tabs", {})).payload["tabs"]}
            assert (by_id[user_id]["owned"], by_id[temp_id]["owned"], by_id[kept_id]["owned"]) == (False, True, True)
            assert sim.tab_group_id(user_cid) == -1
            assert sim.tab_group_id(temp_cid) == sim.tab_group_id(kept_cid) != -1
            assert (
                sim.tab_groups[sim.tab_group_id(temp_cid)]["title"],
                sim.tab_groups[sim.tab_group_id(temp_cid)]["color"],
            ) == ("MindRoom", "blue")

            sim.simulate_tab_updated(kept_cid, group_id=-1)
            by_id = {str(t["targetId"]): t for t in (await provider.execute("tabs", {})).payload["tabs"]}
            assert kept_cid in sim.user_kept_tab_ids
            assert (by_id[kept_id]["owned"], by_id[temp_id]["owned"]) == (False, True)

            await sim.disconnect_uds()
            await wait_for_condition(lambda: not provider.running)
            await sim.connect_uds()
            await wait_for_condition(lambda: hub.active_peer is not None)
            assert any("/agent-temp" in str(t["url"]) for t in (await provider.execute("tabs", {})).payload["tabs"])

            await provider.execute("stop", {})
            assert sim.detach_all_close_flags[-1] is True
            await wait_for_condition(
                lambda: not any("/agent-temp" in str(i.get("url")) for i in sim._target_infos.values()),
            )
            await provider.execute("start", {})
            stop_paths = {urlsplit(str(t["url"])).path for t in (await provider.execute("tabs", {})).payload["tabs"]}
            assert {"/user", "/agent-kept"} <= stop_paths
            assert "/agent-temp" not in stop_paths

            await provider.execute("open", {"targetUrl": f"{base}/agent-teardown"})
            await provider.close()
            assert sim.detach_all_close_flags[-1] is True
            await wait_for_condition(
                lambda: not any("/agent-teardown" in str(i.get("url")) for i in sim._target_infos.values()),
            )
            remaining_paths = {urlsplit(str(i.get("url"))).path for i in sim._target_infos.values()}
            assert {"/user", "/agent-kept"} <= remaining_paths
    finally:
        await runner.cleanup()
