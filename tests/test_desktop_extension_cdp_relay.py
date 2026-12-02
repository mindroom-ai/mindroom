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
from typing import Any
from urllib.parse import urlsplit

import httpx
import pytest
from PIL import Image

from mindroom.desktop.browser_contract import PlaywrightBrowserError
from mindroom.desktop.browser_extension_hub import BrowserExtensionHub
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
    _make_loopback_http_ws_handler,
    _patch_fake_dns,
    _probe_page_fetch,
    _probe_page_websocket,
    _stop_cdp_chromium,
)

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

            # 1. status & tabs auto-connect relay with ZERO debugger sessions attached.
            status = await provider.execute("status", {})
            assert status.payload["running"] is True
            assert status.payload["stable_targeting"] is True
            assert sim.attach_calls == 0
            assert sim.attached_tab_ids == set()

            tabs = (await provider.execute("tabs", {})).payload["tabs"]
            assert isinstance(tabs, list)
            fixture_tab = next(t for t in tabs if "/fixture" in t["url"])
            second_tab = next(t for t in tabs if "/second" in t["url"])
            assert fixture_tab["attached"] is False
            assert second_tab["attached"] is False
            pre_id, second_id = str(fixture_tab["targetId"]), str(second_tab["targetId"])
            assert re.fullmatch(r"[0-9a-f]{12}", pre_id)

            # 2. Closing an unattached tab calls tabs.remove directly without attaching a debugger.
            assert (await provider.execute("close", {"targetId": second_id})).payload["targetId"] == second_id
            assert sim.attach_calls == 0
            assert second_id in provider.registry.retired_target_ids

            # 3. Lazy attach via snapshot/focus/act preserves the EXACT same targetId.
            assert (await provider.execute("snapshot", {"targetId": pre_id})).payload["status"] == "ok"
            assert sim.attach_calls == 1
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
async def test_extension_controller_drops_closed_pending_attach_and_wraps_hub_start_error(tmp_path: Path) -> None:
    """Closing a tab before page init removes it from pending attaches; hub.start failures raise PlaywrightBrowserError."""
    from types import SimpleNamespace  # noqa: PLC0415

    from mindroom.browser import page_controller as pc  # noqa: PLC0415
    from mindroom.desktop.local_browser_extension import ExtensionBrowserController  # noqa: PLC0415

    registry = pc.BrowserTabRegistry(fallback_active_on_close=False, fallback_to_any_tab=False)
    controller = ExtensionBrowserController(registry)
    controller.unattached_tab_ids["tid-1"] = 101
    controller._chrome_tab_to_target_id[101] = "tid-1"
    controller._target_id_to_chrome_tab["tid-1"] = 101
    controller.unattached_tab_ids["tid-2"] = 202
    controller._chrome_tab_to_target_id[202] = "tid-2"
    controller._target_id_to_chrome_tab["tid-2"] = 202

    controller._on_before_attach_event(101)
    controller._on_before_attach_event(202)
    # Tab 101 closes before its Playwright page arrives; tab 202 must still bind to "tid-2".
    controller._on_tab_removed(101)
    assert list(controller._pending_attached_chrome_tab_ids) == [202]

    fake_page = SimpleNamespace(on=lambda *_args, **_kwargs: None, is_closed=lambda: False)
    bound_id = controller.bind_new_page(fake_page, attach_dialog_handler=False)  # type: ignore[arg-type]
    assert bound_id == "tid-2"
    assert bound_id in registry.tabs

    # Hub start failure (e.g. non-socket file occupying socket path) maps cleanly to PlaywrightBrowserError.
    occupied = tmp_path / "occupied" / "relay.sock"
    occupied.parent.mkdir(mode=0o700)
    occupied.write_text("not-a-socket", encoding="utf-8")
    broken_controller = ExtensionBrowserController(registry, extension_hub=BrowserExtensionHub(socket_path=occupied))
    with pytest.raises(PlaywrightBrowserError, match="Failed to start browser extension relay hub"):
        await broken_controller.start_relay(on_relay_invalidated=lambda _relay: None)


def _make_fake_relay_with_announced_tab() -> tuple[Any, Any, Any, list[tuple[str, dict[str, Any]]]]:
    from types import SimpleNamespace  # noqa: PLC0415

    from mindroom.desktop.extension_cdp_relay import ExtensionCDPRelay  # noqa: PLC0415

    rpc_calls: list[tuple[str, dict[str, Any]]] = []

    class _FakePeer:
        peer_id = "peer-1"
        user_agent = "Mozilla/5.0 Chrome/135.0.0.0"
        connected = True

        async def request(
            self,
            method: str,
            params: dict[str, Any],
            *,
            timeout_seconds: float = 30.0,
            on_response: Any = None,  # noqa: ANN401
        ) -> dict[str, Any]:
            _ = timeout_seconds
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
async def test_extension_cdp_relay_root_attach_preserves_primary_and_browser_session_mints_virtual() -> None:
    """Root attachToTarget keeps primary sessionId; browser-session attachToTarget mints virtual sessions with clean detach/cleanup."""
    from mindroom.desktop.browser_extension_hub import ExtensionRPCError  # noqa: PLC0415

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

    await relay.activate_tab(7)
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

            async def _spy_activate(chrome_tab_id: int) -> None:
                activated_tabs.append(chrome_tab_id)
                await orig_activate(chrome_tab_id)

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
