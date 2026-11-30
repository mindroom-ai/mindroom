"""Real headless Chromium and unit tests for browser actions v2 (settle, batch, form helpers, snapshots, downscaling)."""

from __future__ import annotations

import asyncio
import io
import os
import shutil
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
from aiohttp import web
from PIL import Image as PILImage
from playwright.async_api import async_playwright

from mindroom.browser import page_controller as pc
from mindroom.desktop.browser_settle import (
    DEFAULT_SETTLE_MAX_WAIT_MS,
    MAX_SETTLE_MS,
    normalize_settle_ms,
    wait_for_browser_settle,
)
from mindroom.desktop.local_browser import LocalPlaywrightDesktopBrowser
from mindroom.desktop.playwright_mcp import PlaywrightBrowserError

if TYPE_CHECKING:
    from collections.abc import AsyncIterator


def _chromium_executable() -> Path:
    found = (
        os.environ.get("MINDROOM_TEST_BROWSER_EXECUTABLE")
        or shutil.which("chromium")
        or shutil.which("chromium-browser")
        or shutil.which("google-chrome")
        or shutil.which("google-chrome-stable")
    )
    if found is None:
        pytest.skip("System Chromium binary required for real headless browser tests")
    return Path(found)


@asynccontextmanager
async def _loopback_app(routes: dict[str, Any]) -> AsyncIterator[str]:
    app = web.Application()
    for route_path, handler in routes.items():
        if isinstance(handler, str):
            html = handler

            async def _static(_request: web.Request, body: str = html) -> web.Response:
                return web.Response(text=body, content_type="text/html")

            app.router.add_get(route_path, _static)
        else:
            app.router.add_get(route_path, handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    assert site._server is not None
    port = site._server.sockets[0].getsockname()[1]
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        await runner.cleanup()


@asynccontextmanager
async def _local_browser(tmp_path: Path) -> AsyncIterator[LocalPlaywrightDesktopBrowser]:
    provider = LocalPlaywrightDesktopBrowser(
        mode="profile",
        output_dir=tmp_path / "browser-out",
        executable_path=_chromium_executable(),
        allow_private_networks=True,
        headless=True,
    )
    try:
        yield provider
    finally:
        await provider.close()


def _ref_for_name(snapshot_text: str, name_fragment: str) -> str:
    for line in snapshot_text.splitlines():
        if name_fragment in line and line.startswith("[e"):
            return line.split("]", 1)[0].removeprefix("[")
    msg = f"Ref containing {name_fragment!r} not found in snapshot:\n{snapshot_text}"
    raise AssertionError(msg)


@pytest.mark.asyncio
async def test_batch_form_with_observation_snapshot_and_partial_failure_recovery(tmp_path: Path) -> None:
    """act(kind='batch', observation='snapshot') finishes multi-step forms in 1 call and recovers on failure."""
    html = """<!doctype html><html><head><title>Batch Form</title></head><body>
    <form id="f">
      <input id="name" aria-label="Full Name" type="text" />
      <button id="submit" type="button">Submit Order</button>
    </form>
    <div id="result"></div>
    <button id="vanish" type="button">Vanish Soon</button>
    <script>
      document.getElementById("submit").addEventListener("click", () => {
        const val = document.getElementById("name").value;
        setTimeout(() => {
          const btn = document.createElement("button");
          btn.id = "confirmed";
          btn.textContent = "Confirmed for " + val;
          document.getElementById("result").appendChild(btn);
        }, 40);
      });
      document.getElementById("vanish").addEventListener("click", () => {
        document.getElementById("vanish").remove();
        const extra = document.createElement("button");
        extra.id = "replacement";
        extra.textContent = "Replacement Action";
        document.body.appendChild(extra);
      });
    </script></body></html>"""

    async with _loopback_app({"/": html}) as base_url, _local_browser(tmp_path) as provider:
        opened = await provider.execute("open", {"targetUrl": f"{base_url}/"})
        target_id = str(opened.payload["targetId"])

        # navigate with observation="snapshot" returns snapshot, refCount, url, title in 1 call.
        nav = await provider.execute(
            "navigate",
            {"targetId": target_id, "targetUrl": f"{base_url}/", "observation": "snapshot"},
        )
        assert nav.payload["title"] == "Batch Form"
        assert nav.payload["url"] == f"{base_url}/"
        assert isinstance(nav.payload["refCount"], int)
        assert nav.payload["refCount"] >= 3
        snap_text = str(nav.payload["snapshot"])
        name_ref = _ref_for_name(snap_text, "Full Name")
        submit_ref = _ref_for_name(snap_text, "Submit Order")
        vanish_ref = _ref_for_name(snap_text, "Vanish Soon")

        # Complete fill -> click -> wait in 1 batch round trip with observation="snapshot".
        batch_res = await provider.execute(
            "act",
            {
                "targetId": target_id,
                "request": {
                    "kind": "batch",
                    "observation": "snapshot",
                    "steps": [
                        {"kind": "fill", "fields": [{"ref": name_ref, "value": "Ada Lovelace"}]},
                        {"kind": "click", "ref": submit_ref},
                        {"kind": "wait", "text": "Confirmed for Ada Lovelace"},
                    ],
                },
            },
        )
        assert batch_res.payload["status"] == "ok"
        assert batch_res.payload["kind"] == "batch"
        assert batch_res.payload["completedSteps"] == 3
        assert batch_res.payload["totalSteps"] == 3
        assert "Confirmed for Ada Lovelace" in str(batch_res.payload["snapshot"])
        assert int(str(batch_res.payload["refCount"])) >= 4

        # Pre-validation rejects malformed / >10-step / unsupported batches before running step 0.
        with pytest.raises(PlaywrightBrowserError, match="at most 10 steps"):
            await provider.execute(
                "act",
                {
                    "targetId": target_id,
                    "request": {"kind": "batch", "steps": [{"kind": "wait", "timeMs": 1}] * 11},
                },
            )
        with pytest.raises(PlaywrightBrowserError, match="unsupported step kind 'evaluate'"):
            await provider.execute(
                "act",
                {
                    "targetId": target_id,
                    "request": {
                        "kind": "batch",
                        "steps": [
                            {"kind": "click", "ref": vanish_ref},
                            {"kind": "evaluate", "fn": "1+1"},
                        ],
                    },
                },
            )
        # Verify step 0 never ran (button #vanish is still present in DOM).
        still_there = await provider.execute(
            "act",
            {
                "targetId": target_id,
                "request": {"kind": "evaluate", "fn": "Boolean(document.getElementById('vanish'))"},
            },
        )
        assert still_there.payload["result"] is True

        # Mid-batch failure: step 0 removes #vanish, step 1 tries to click it again -> stops & attaches fresh snapshot!
        refreshed = await provider.execute("snapshot", {"targetId": target_id})
        vanish_ref = _ref_for_name(str(refreshed.payload["snapshot"]), "Vanish Soon")
        partial = await provider.execute(
            "act",
            {
                "targetId": target_id,
                "request": {
                    "kind": "batch",
                    "steps": [
                        {"kind": "click", "ref": vanish_ref},
                        {"kind": "click", "ref": vanish_ref},
                        {"kind": "press", "key": "Escape"},
                    ],
                },
            },
        )
        assert partial.payload["status"] == "error"
        assert partial.payload["completedSteps"] == 1
        assert partial.payload["totalSteps"] == 3
        failed_step = partial.payload["failedStep"]
        assert isinstance(failed_step, dict)
        assert failed_step["index"] == 1
        assert failed_step["kind"] == "click"
        assert "Replacement Action" in str(partial.payload["snapshot"])
        assert int(str(partial.payload["refCount"])) >= 1


@pytest.mark.asyncio
async def test_resilient_form_helpers_in_real_chromium(tmp_path: Path) -> None:
    """Hidden sr-only checkboxes, contenteditable, controlled inputs, :open select, and overlays all work."""
    html = """<!doctype html><html><head><title>Resilient Forms</title><style>
      .sr-only {
        position: absolute; width: 1px; height: 1px; padding: 0; margin: -1px;
        overflow: hidden; clip: rect(0, 0, 0, 0); white-space: nowrap; border: 0;
      }
      .zero-radio { opacity: 0; width: 0; height: 0; position: absolute; }
      #overlay-wrap { position: relative; display: inline-block; margin-top: 12px; }
      #cover { position: absolute; inset: 0; background: rgba(0, 0, 0, 0.01); z-index: 10; }
      dialog::backdrop { background: rgba(0, 0, 0, 0.3); }
    </style></head><body>
      <input id="agree" type="checkbox" class="sr-only" aria-label="Agree Terms" />
      <label for="agree" style="display:inline-block;padding:8px 14px;border:1px solid #333;">Agree Terms</label>

      <label style="display:inline-block;padding:8px 14px;border:1px solid #333;">
        <input id="plan-pro" name="plan" type="radio" class="zero-radio" value="pro" />
        Pro Plan
      </label>

      <div id="editor" contenteditable="true" role="textbox" aria-label="Rich Editor"
           style="min-height:30px;border:1px solid #333;">Old text</div>

      <input id="controlled" type="text" aria-label="Controlled Field" />
      <input id="readonly-ctrl" type="text" aria-label="Rejecting Field" />

      <select id="color" aria-label="Favorite Color">
        <option value="red">Red</option>
        <option value="blue">Blue</option>
        <option value="green">Green</option>
      </select>

      <div id="overlay-wrap">
        <button id="covered-btn" type="button" style="padding:10px 20px;">Covered Button</button>
        <div id="cover"></div>
      </div>

      <button id="behind-modal" type="button" style="padding:10px 20px;">Behind Modal</button>
      <dialog id="blocking-modal" style="position:fixed;inset:0;width:100vw;height:100vh;">Modal Active</dialog>

      <script>
        window.__events = { beforeinput: 0, input: 0, ctrlInput: 0, ctrlChange: 0, coveredClicks: 0, modalBtnClicks: 0 };

        const editor = document.getElementById("editor");
        editor.addEventListener("beforeinput", (e) => {
          if (e instanceof InputEvent) window.__events.beforeinput += 1;
        });
        editor.addEventListener("input", (e) => {
          if (e instanceof InputEvent) window.__events.input += 1;
        });

        // Controlled input that ignores Playwright's trusted fill and commits via native prototype setter + input/change.
        const ctrl = document.getElementById("controlled");
        const nativeDesc = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value");
        let committed = "";
        Object.defineProperty(ctrl, "value", {
          configurable: true,
          get() { return committed; },
          set() { /* ignore direct instance writes */ },
        });
        ctrl.addEventListener("input", (ev) => {
          if (ev.isTrusted) {
            nativeDesc.set.call(ctrl, "");
            committed = "";
            return;
          }
          window.__events.ctrlInput += 1;
          committed = nativeDesc.get.call(ctrl);
        });
        ctrl.addEventListener("change", () => {
          window.__events.ctrlChange += 1;
        });

        // Rejecting controlled input that never retains a value (verifies retention check raises).
        const rej = document.getElementById("readonly-ctrl");
        Object.defineProperty(rej, "value", {
          configurable: true,
          get() { return "locked"; },
          set() {},
        });

        document.getElementById("covered-btn").addEventListener("click", () => {
          window.__events.coveredClicks += 1;
        });
        document.getElementById("behind-modal").addEventListener("click", () => {
          window.__events.modalBtnClicks += 1;
        });
      </script>
    </body></html>"""

    async with _loopback_app({"/": html}) as base_url, _local_browser(tmp_path) as provider:
        opened = await provider.execute("open", {"targetUrl": f"{base_url}/"})
        target_id = str(opened.payload["targetId"])

        # 1. Hidden sr-only checkbox clicked via associated <label for="agree">.
        await provider.execute("act", {"targetId": target_id, "request": {"kind": "click", "ref": "#agree"}})
        checked = await provider.execute(
            "act",
            {"targetId": target_id, "request": {"kind": "evaluate", "fn": "document.getElementById('agree').checked"}},
        )
        assert checked.payload["result"] is True

        # 2. Zero-sized radio inside wrapping <label>.
        await provider.execute("act", {"targetId": target_id, "request": {"kind": "click", "ref": "#plan-pro"}})
        radio_checked = await provider.execute(
            "act",
            {
                "targetId": target_id,
                "request": {"kind": "evaluate", "fn": "document.getElementById('plan-pro').checked"},
            },
        )
        assert radio_checked.payload["result"] is True

        # 3. contenteditable editor updated cleanly with InputEvent('beforeinput') + InputEvent('input').
        await provider.execute(
            "act",
            {"targetId": target_id, "request": {"kind": "type", "ref": "#editor", "text": "Updated rich text"}},
        )
        editor_state = await provider.execute(
            "act",
            {
                "targetId": target_id,
                "request": {
                    "kind": "evaluate",
                    "fn": "() => ({ text: document.getElementById('editor').textContent, ev: window.__events })",
                },
            },
        )
        result_map = editor_state.payload["result"]
        assert isinstance(result_map, dict)
        assert result_map["text"] == "Updated rich text"
        assert result_map["ev"]["beforeinput"] >= 1
        assert result_map["ev"]["input"] >= 1

        # 4. Controlled input with custom setter updated cleanly via native prototype setter fallback.
        await provider.execute(
            "act",
            {
                "targetId": target_id,
                "request": {"kind": "fill", "fields": [{"selector": "#controlled", "value": "react-value"}]},
            },
        )
        ctrl_state = await provider.execute(
            "act",
            {
                "targetId": target_id,
                "request": {
                    "kind": "evaluate",
                    "fn": "() => ({ val: document.getElementById('controlled').value, ev: window.__events })",
                },
            },
        )
        ctrl_map = ctrl_state.payload["result"]
        assert isinstance(ctrl_map, dict)
        assert ctrl_map["val"] == "react-value"
        assert ctrl_map["ev"]["ctrlInput"] >= 1
        assert ctrl_map["ev"]["ctrlChange"] >= 1

        # Retention validation rejects a controlled input that refuses to keep the value.
        with pytest.raises(PlaywrightBrowserError, match="did not retain filled value"):
            await provider.execute(
                "act",
                {
                    "targetId": target_id,
                    "request": {"kind": "fill", "fields": [{"selector": "#readonly-ctrl", "value": "ignored"}]},
                },
            )

        # 5. :open <select> blurred cleanly before selection.
        await provider.execute(
            "act",
            {
                "targetId": target_id,
                "request": {
                    "kind": "evaluate",
                    "fn": "() => { const s = document.getElementById('color'); s.focus(); try { s.showPicker?.(); } catch {} }",
                },
            },
        )
        await provider.execute(
            "act",
            {"targetId": target_id, "request": {"kind": "select", "ref": "#color", "values": ["green"]}},
        )
        selected = await provider.execute(
            "act",
            {"targetId": target_id, "request": {"kind": "evaluate", "fn": "document.getElementById('color').value"}},
        )
        assert selected.payload["result"] == "green"

        # 6. Transparent non-blocking overlay falls back to programmatic .click().
        await provider.execute("act", {"targetId": target_id, "request": {"kind": "click", "ref": "#covered-btn"}})
        covered_clicks = await provider.execute(
            "act",
            {"targetId": target_id, "request": {"kind": "evaluate", "fn": "window.__events.coveredClicks"}},
        )
        assert covered_clicks.payload["result"] == 1

        # 7. Real open <dialog open> modal still blocks programmatic click fallback.
        await provider.execute(
            "act",
            {
                "targetId": target_id,
                "request": {"kind": "evaluate", "fn": "() => document.getElementById('blocking-modal').showModal()"},
            },
        )
        with pytest.raises(PlaywrightBrowserError):
            await provider.execute("act", {"targetId": target_id, "request": {"kind": "click", "ref": "#behind-modal"}})
        modal_clicks = await provider.execute(
            "act",
            {"targetId": target_id, "request": {"kind": "evaluate", "fn": "window.__events.modalBtnClicks"}},
        )
        assert modal_clicks.payload["result"] == 0


@pytest.mark.asyncio
async def test_stale_and_removed_ref_error_attaches_fresh_snapshot_and_updates_refs(tmp_path: Path) -> None:
    """Unknown snapshot ref and detached DOM element both attach a fresh snapshot and refresh live tab.refs."""
    html = """<!doctype html><html><head><title>Stale Refs</title></head><body>
      <button id="old-btn" type="button">Old Button</button>
      <div id="status">waiting</div>
      <script>
        window.swapButton = () => {
          document.getElementById("old-btn")?.remove();
          const btn = document.createElement("button");
          btn.id = "new-btn";
          btn.textContent = "Fresh Button";
          btn.onclick = () => { document.getElementById("status").textContent = "clicked-fresh"; };
          document.body.appendChild(btn);
        };
      </script>
    </body></html>"""

    async with _loopback_app({"/": html}) as base_url, _local_browser(tmp_path) as provider:
        opened = await provider.execute("open", {"targetUrl": f"{base_url}/"})
        target_id = str(opened.payload["targetId"])
        snap = await provider.execute("snapshot", {"targetId": target_id})
        old_ref = _ref_for_name(str(snap.payload["snapshot"]), "Old Button")

        # Case 1: Unknown snapshot ref e999 fails immediately with fresh snapshot attached.
        t0 = time.monotonic()
        with pytest.raises(PlaywrightBrowserError) as missing_exc:
            await provider.execute("act", {"targetId": target_id, "request": {"kind": "click", "ref": "e999"}})
        assert (time.monotonic() - t0) < 2.0
        assert "Fresh page snapshot" in str(missing_exc.value)
        assert "Old Button" in str(missing_exc.value)

        # Case 2: Remove #old-btn from DOM, then click stale ref -> error carries fresh snapshot with Fresh Button!
        await provider.execute(
            "act",
            {"targetId": target_id, "request": {"kind": "evaluate", "fn": "window.swapButton()"}},
        )
        with pytest.raises(PlaywrightBrowserError) as stale_exc:
            await provider.execute("act", {"targetId": target_id, "request": {"kind": "click", "ref": old_ref}})
        err_msg = str(stale_exc.value)
        assert "Fresh page snapshot" in err_msg
        assert "Fresh Button" in err_msg

        # tab.refs was refreshed automatically, so clicking the ref from the error works without another snapshot!
        fresh_ref = _ref_for_name(err_msg, "Fresh Button")
        await provider.execute("act", {"targetId": target_id, "request": {"kind": "click", "ref": fresh_ref}})
        status = await provider.execute(
            "act",
            {
                "targetId": target_id,
                "request": {"kind": "evaluate", "fn": "document.getElementById('status').textContent"},
            },
        )
        assert status.payload["result"] == "clicked-fresh"


@pytest.mark.asyncio
async def test_screenshot_downscales_retina_and_large_viewports_cleanly(tmp_path: Path) -> None:
    """Large/Retina screenshots downscale to <= 1568px (PNG & JPEG), while <= 1568px non-full-page stays untouched."""
    html = "<!doctype html><html><body style='background:linear-gradient(90deg,#123,#def);height:1600px;'><h1>HiDPI</h1></body></html>"

    async with _loopback_app({"/": html}) as base_url, _local_browser(tmp_path) as provider:
        opened = await provider.execute("open", {"targetUrl": f"{base_url}/"})
        target_id = str(opened.payload["targetId"])

        # Default 1280x720 non-full-page stays exact 1280x720.
        normal = await provider.execute("screenshot", {"targetId": target_id, "type": "png"})
        assert normal.image is not None
        with PILImage.open(io.BytesIO(normal.image.content)) as img:
            assert img.size == (1280, 720)
            assert img.format == "PNG"

        # Explicit max_width=800 scales cleanly.
        custom = await provider.execute("screenshot", {"targetId": target_id, "type": "png", "max_width": 800})
        assert custom.image is not None
        with PILImage.open(io.BytesIO(custom.image.content)) as img:
            assert img.size == (800, 450)

        # Resize to 2200x1400 -> default 1568 downscales PNG & JPEG cleanly.
        await provider.execute(
            "act",
            {"targetId": target_id, "request": {"kind": "resize", "width": 2200, "height": 1400}},
        )
        large_png = await provider.execute("screenshot", {"targetId": target_id, "type": "png"})
        assert large_png.image is not None
        with PILImage.open(io.BytesIO(large_png.image.content)) as img:
            assert img.width == 1568
            assert img.height <= 1568
            assert img.format == "PNG"

        large_jpg = await provider.execute("screenshot", {"targetId": target_id, "type": "jpeg"})
        assert large_jpg.image is not None
        with PILImage.open(io.BytesIO(large_jpg.image.content)) as img:
            assert img.width == 1568
            assert img.height <= 1568
            assert img.format == "JPEG"

    # Also verify a real 2x Retina device_scale_factor context (1280x720 CSS -> 2560x1440 px) downscales to 1568x882!
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(headless=True, executable_path=str(_chromium_executable()))
        try:
            context = await browser.new_context(viewport={"width": 1280, "height": 720}, device_scale_factor=2)
            page = await context.new_page()
            await page.set_content(html)
            tab = pc.BrowserTabState(target_id="retina", page=page)
            shot_bytes, resolved_type, _selector = await pc.capture_screenshot(tab, image_type="png")
            assert resolved_type == "png"
            with PILImage.open(io.BytesIO(shot_bytes)) as img:
                assert img.size == (1568, 882)
        finally:
            await browser.close()


@pytest.mark.asyncio
async def test_act_settle_waits_for_delayed_spa_dom_mutation_and_keeps_static_clicks_fast(tmp_path: Path) -> None:
    """Post-action CDP + DOM settle waits for ~150ms SPA fetch DOM updates before returning observation='snapshot'."""

    async def delayed_api(_request: web.Request) -> web.Response:
        await asyncio.sleep(0.15)
        return web.json_response({"label": "SPA Loaded After 150ms"})

    html = """<!doctype html><html><head><title>SPA Settle</title></head><body>
      <button id="load" type="button">Load Async</button>
      <button id="chain" type="button">Chain Mutate</button>
      <button id="static-btn" type="button">Static Ping</button>
      <div id="mount"></div>
      <script>
        document.getElementById("load").addEventListener("click", async () => {
          const resp = await fetch("/api/delayed");
          const data = await resp.json();
          const btn = document.createElement("button");
          btn.id = "spa-ready";
          btn.textContent = data.label;
          document.getElementById("mount").appendChild(btn);
        });
        document.getElementById("chain").addEventListener("click", () => {
          const m = document.getElementById("mount");
          m.dataset.stage = "1";
          setTimeout(() => { m.dataset.stage = "2"; }, 60);
          setTimeout(() => {
            const btn = document.createElement("button");
            btn.id = "chain-ready";
            btn.textContent = "Chained DOM Ready";
            m.appendChild(btn);
          }, 130);
        });
        document.getElementById("static-btn").addEventListener("click", () => {
          document.getElementById("static-btn").dataset.clicked = "1";
        });
      </script>
    </body></html>"""

    async with (
        _loopback_app({"/": html, "/api/delayed": delayed_api}) as base_url,
        _local_browser(tmp_path) as provider,
    ):
        opened = await provider.execute("open", {"targetUrl": f"{base_url}/"})
        target_id = str(opened.payload["targetId"])
        snap = await provider.execute("snapshot", {"targetId": target_id})
        load_ref = _ref_for_name(str(snap.payload["snapshot"]), "Load Async")
        static_ref = _ref_for_name(str(snap.payload["snapshot"]), "Static Ping")

        # Click triggers ~150ms async fetch -> DOM mutation; observation="snapshot" sees the new button!
        res = await provider.execute(
            "act",
            {
                "targetId": target_id,
                "observation": "snapshot",
                "request": {"kind": "click", "ref": load_ref},
            },
        )
        assert "SPA Loaded After 150ms" in str(res.payload["snapshot"])
        assert int(str(res.payload["refCount"])) >= 4

        # Click triggers chained ~130ms DOM mutations; MutationObserver extends quiet window until final render!
        chain_ref = _ref_for_name(str(res.payload["snapshot"]), "Chain Mutate")
        chain_res = await provider.execute(
            "act",
            {
                "targetId": target_id,
                "observation": "snapshot",
                "request": {"kind": "click", "ref": chain_ref},
            },
        )
        assert "Chained DOM Ready" in str(chain_res.payload["snapshot"])

        # Fast static click settles cleanly well below the 750ms cap.
        t0 = time.monotonic()
        await provider.execute("act", {"targetId": target_id, "request": {"kind": "click", "ref": static_ref}})
        elapsed_ms = (time.monotonic() - t0) * 1000
        assert elapsed_ms < 500


class _FakeCDPSession:
    def __init__(self) -> None:
        self.handlers: dict[str, Any] = {}
        self.sent: list[str] = []
        self.detached = False

    async def send(self, method: str, _params: object = None) -> None:
        self.sent.append(method)

    def on(self, event: str, handler: Any) -> None:  # noqa: ANN401
        self.handlers[event] = handler

    async def detach(self) -> None:
        self.detached = True

    def emit(self, event: str, payload: object = None) -> None:
        if event in self.handlers:
            self.handlers[event](payload)


@pytest.mark.asyncio
async def test_wait_for_browser_settle_cdp_lifecycle_events() -> None:
    """wait_for_browser_settle observes CDP navigation/paint/idle events and detaches cleanly."""
    cdp = _FakeCDPSession()

    class _FakeContext:
        async def new_cdp_session(self, _page: object) -> _FakeCDPSession:
            return cdp

    class _FakeCDPPage:
        context = _FakeContext()

        def is_closed(self) -> bool:
            return False

    page: Any = _FakeCDPPage()

    async def drive_events() -> None:
        await asyncio.sleep(0.02)
        cdp.emit("Page.frameNavigated", {"frame": {"id": "main"}})
        await asyncio.sleep(0.04)
        cdp.emit("Page.lifecycleEvent", {"name": "firstContentfulPaint"})
        cdp.emit("Page.loadEventFired", {})
        cdp.emit("Page.lifecycleEvent", {"name": "networkAlmostIdle"})

    driver = asyncio.create_task(drive_events())
    t0 = time.monotonic()
    await wait_for_browser_settle(page, quiet_ms=60, max_wait_ms=500)
    await driver
    elapsed_ms = (time.monotonic() - t0) * 1000
    assert 90 <= elapsed_ms < 450
    assert cdp.detached is True
    assert "Page.setLifecycleEventsEnabled" in cdp.sent


@pytest.mark.asyncio
async def test_settle_ms_capping_and_non_cdp_fallback() -> None:
    """normalize_settle_ms caps at 0..2000 and wait_for_browser_settle falls back on non-CDP pages."""
    assert normalize_settle_ms(None) == DEFAULT_SETTLE_MAX_WAIT_MS
    assert normalize_settle_ms(0) == 0
    assert normalize_settle_ms(5_000) == MAX_SETTLE_MS
    with pytest.raises(ValueError, match="non-negative integer"):
        normalize_settle_ms(-1)
    with pytest.raises(ValueError, match="non-negative integer"):
        normalize_settle_ms(True)

    calls: list[str] = []

    class _NonCDPPage:
        def is_closed(self) -> bool:
            return False

        async def wait_for_load_state(self, state: str, *, timeout: int) -> None:  # noqa: ASYNC109
            calls.append(f"{state}:{timeout}")

    non_cdp: Any = _NonCDPPage()
    await wait_for_browser_settle(non_cdp, quiet_ms=20, max_wait_ms=100)
    assert calls == ["domcontentloaded:100"]
