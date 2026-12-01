"""Real headless Chromium and unit tests for browser actions v2 (settle, batch, form helpers, snapshots, downscaling)."""

from __future__ import annotations

import asyncio
import io
import json
import os
import shutil
import time
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock

import pytest
from aiohttp import web
from PIL import Image as PILImage
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import async_playwright

from mindroom.browser import page_controller as pc
from mindroom.browser.browser_settle import (
    DEFAULT_SETTLE_MAX_WAIT_MS,
    MAX_SETTLE_MS,
    _settle_after_action,
    browser_settle_scope,
    normalize_settle_ms,
    wait_for_browser_settle,
)
from mindroom.browser.cdp_targeting import dispatch_click
from mindroom.browser.page_act import execute_act
from mindroom.browser.page_act_schema import is_stale_ref_error
from mindroom.constants import resolve_primary_runtime_paths
from mindroom.custom_tools.browser import BrowserTools
from mindroom.desktop.browser_contract import PlaywrightBrowserError
from mindroom.desktop.local_browser import LocalPlaywrightDesktopBrowser
from mindroom.desktop.protocol import DesktopResponse, EncryptedDesktopMedia
from mindroom.tool_system.tool_function import ToolValue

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


def _set_tab_timeout(provider: LocalPlaywrightDesktopBrowser, target_id: str, timeout_ms: int) -> None:
    tab = provider.registry.tabs[target_id]
    tab.page.set_default_timeout(timeout_ms)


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
        _set_tab_timeout(provider, target_id, 1_500)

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
async def test_resilient_fill_formatted_readonly_disabled_maxlength_and_controlled(tmp_path: Path) -> None:
    """resilient_fill preserves formatted/maxlength inputs, rejects readonly/disabled, and handles controlled inputs."""
    html = """<!doctype html><html><head><title>Fill Regressions</title></head><body>
      <input id="phone" type="text" aria-label="Phone" />
      <input id="coupon" type="text" aria-label="Coupon" />
      <input id="readonly-in" type="text" readonly value="keep-ro" />
      <input id="disabled-in" type="text" disabled value="keep-dis" />
      <input id="maxlen-native" type="text" maxlength="5" />
      <input id="maxlen-ctrl" type="text" maxlength="5" />
      <input id="controlled" type="text" aria-label="Controlled Field" />
      <input id="slow-in" type="text" value="Hello " />
      <div id="ed-multi" contenteditable="true" style="min-height:40px;border:1px solid #333;">Old</div>
      <div id="ed-slow" contenteditable="true" style="min-height:40px;border:1px solid #333;">Prefix </div>
      <script>
        window.__events = { ctrlInput: 0, ctrlChange: 0 };

        // Formatted phone mask: "5551234567" -> "(555) 123-4567"
        const phone = document.getElementById("phone");
        phone.addEventListener("input", () => {
          const digits = phone.value.replace(/\\D/g, "").slice(0, 10);
          if (digits.length === 10) {
            phone.value = `(${digits.slice(0, 3)}) ${digits.slice(3, 6)}-${digits.slice(6)}`;
          }
        });

        // Uppercase coupon input
        const coupon = document.getElementById("coupon");
        coupon.addEventListener("input", () => { coupon.value = coupon.value.toUpperCase(); });

        // Controlled input that ignores Playwright's trusted fill and commits via native setter + input/change.
        const nativeDesc = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value");
        const wireControlled = (el, trackEvents) => {
          let committed = "";
          Object.defineProperty(el, "value", {
            configurable: true,
            get() { return committed; },
            set() {},
          });
          el.addEventListener("input", (ev) => {
            if (ev.isTrusted) {
              nativeDesc.set.call(el, "");
              committed = "";
              return;
            }
            if (trackEvents) window.__events.ctrlInput += 1;
            committed = nativeDesc.get.call(el);
          });
          el.addEventListener("change", () => {
            if (trackEvents) window.__events.ctrlChange += 1;
          });
        };
        wireControlled(document.getElementById("controlled"), true);
        wireControlled(document.getElementById("maxlen-ctrl"), false);
      </script>
    </body></html>"""

    async with _loopback_app({"/": html}) as base_url, _local_browser(tmp_path) as provider:
        opened = await provider.execute("open", {"targetUrl": f"{base_url}/"})
        target_id = str(opened.payload["targetId"])
        _set_tab_timeout(provider, target_id, 1_500)

        # (a) Formatted phone mask & uppercase coupon succeed (including repeated fill on already-formatted input).
        await provider.execute(
            "act",
            {
                "targetId": target_id,
                "request": {
                    "kind": "fill",
                    "fields": [
                        {"selector": "#phone", "value": "5551234567"},
                        {"selector": "#coupon", "value": "save20"},
                    ],
                },
            },
        )
        await provider.execute(
            "act",
            {
                "targetId": target_id,
                "request": {"kind": "fill", "fields": [{"selector": "#phone", "value": "5551234567"}]},
            },
        )
        formatted = await provider.execute(
            "act",
            {
                "targetId": target_id,
                "request": {
                    "kind": "evaluate",
                    "fn": "() => ({ phone: document.getElementById('phone').value, coupon: document.getElementById('coupon').value })",
                },
            },
        )
        assert formatted.payload["result"] == {"phone": "(555) 123-4567", "coupon": "SAVE20"}

        # (b) readonly and disabled inputs fail cleanly (NOT mislabeled as stale ref) and stay unmodified!
        for sel, expected in (("#readonly-in", "keep-ro"), ("#disabled-in", "keep-dis")):
            with pytest.raises(PlaywrightBrowserError) as exc_info:
                await provider.execute(
                    "act",
                    {
                        "targetId": target_id,
                        "request": {"kind": "fill", "fields": [{"selector": sel, "value": "hacked"}]},
                    },
                )
            assert "Fresh page snapshot" not in str(exc_info.value)
            kept = await provider.execute(
                "act",
                {
                    "targetId": target_id,
                    "request": {"kind": "evaluate", "fn": f"document.querySelector({sel!r}).value"},
                },
            )
            assert kept.payload["result"] == expected

        # (c) maxlength is respected on both native and controlled-fallback inputs.
        await provider.execute(
            "act",
            {
                "targetId": target_id,
                "request": {
                    "kind": "fill",
                    "fields": [
                        {"selector": "#maxlen-native", "value": "abcdefgh"},
                        {"selector": "#maxlen-ctrl", "value": "abcdefgh"},
                        {"selector": "#controlled", "value": "react-value"},
                    ],
                },
            },
        )
        ctrl_vals = await provider.execute(
            "act",
            {
                "targetId": target_id,
                "request": {
                    "kind": "evaluate",
                    "fn": "() => ({ nat: document.getElementById('maxlen-native').value, "
                    "ctrlMax: document.getElementById('maxlen-ctrl').value, "
                    "ctrl: document.getElementById('controlled').value, ev: window.__events })",
                },
            },
        )
        assert ctrl_vals.payload["result"] == {
            "nat": "abcde",
            "ctrlMax": "abcde",
            "ctrl": "react-value",
            "ev": {"ctrlInput": 1, "ctrlChange": 1},
        }

        # (d) Multi-line contenteditable preserves line breaks, and slowly=True preserves existing text.
        await provider.execute(
            "act",
            {"targetId": target_id, "request": {"kind": "type", "ref": "#ed-multi", "text": "Line 1\nLine 2\nLine 3"}},
        )
        await provider.execute(
            "act",
            {"targetId": target_id, "request": {"kind": "type", "ref": "#ed-slow", "text": "Added", "slowly": True}},
        )
        await provider.execute(
            "act",
            {"targetId": target_id, "request": {"kind": "type", "ref": "#slow-in", "text": "World", "slowly": True}},
        )
        ed_res = await provider.execute(
            "act",
            {
                "targetId": target_id,
                "request": {
                    "kind": "evaluate",
                    "fn": "() => ({ multi: document.getElementById('ed-multi').innerText, "
                    "multiHtml: document.getElementById('ed-multi').innerHTML, "
                    "edSlow: document.getElementById('ed-slow').innerText, "
                    "inSlow: document.getElementById('slow-in').value })",
                },
            },
        )
        ed_map = ed_res.payload["result"]
        assert isinstance(ed_map, dict)
        assert ed_map["multi"] == "Line 1\nLine 2\nLine 3"
        assert "<div>" in ed_map["multiHtml"] or "<br" in ed_map["multiHtml"]
        assert "Prefix" in ed_map["edSlow"]
        assert "Added" in ed_map["edSlow"]
        assert "Hello" in ed_map["inSlow"]
        assert "World" in ed_map["inSlow"]


@pytest.mark.asyncio
async def test_hidden_checkbox_safety_overlay_blocking_and_open_select(tmp_path: Path) -> None:
    """Hidden checkboxes toggle safely without clicking label links; full-viewport overlays still block clicks."""
    html = """<!doctype html><html><head><title>Click Safety</title><style>
      .sr-only {
        position: absolute; width: 1px; height: 1px; padding: 0; margin: -1px;
        overflow: hidden; clip: rect(0, 0, 0, 0); white-space: nowrap; border: 0;
      }
      .zero-radio { opacity: 0; width: 0; height: 0; position: absolute; }
      #overlay { position: fixed; inset: 0; background: rgba(0, 0, 0, 0.25); z-index: 999; display: none; }
    </style></head><body>
      <label style="display:inline-block;padding:12px;">
        <input id="terms-cb" type="checkbox" class="sr-only" />
        I agree to <a id="terms-link" href="/terms" style="display:inline-block;padding:8px 40px;">Terms</a>
      </label>

      <input id="plain-cb" type="checkbox" class="sr-only" />
      <label for="plain-cb" style="display:inline-block;padding:8px;">Plain Agree</label>

      <label style="display:inline-block;padding:8px;">
        <input id="plan-pro" name="plan" type="radio" class="zero-radio" value="pro" />
        Pro Plan
      </label>

      <select id="color" aria-label="Favorite Color">
        <option value="red">Red</option>
        <option value="green">Green</option>
      </select>

      <button id="covered-btn" type="button" style="padding:10px 20px;">Covered Button</button>
      <div id="overlay">Consent Gate</div>

      <script>
        window.__coveredClicks = 0;
        document.getElementById("covered-btn").addEventListener("click", () => { window.__coveredClicks += 1; });
      </script>
    </body></html>"""
    terms_html = "<!doctype html><html><head><title>Terms Page</title></head><body>Navigated to Terms!</body></html>"

    async with _loopback_app({"/": html, "/terms": terms_html}) as base_url, _local_browser(tmp_path) as provider:
        opened = await provider.execute("open", {"targetUrl": f"{base_url}/"})
        target_id = str(opened.payload["targetId"])
        _set_tab_timeout(provider, target_id, 1_500)

        # (a) Hidden checkbox inside <label>I agree to <a href="/terms">Terms</a></label> checks WITHOUT navigating!
        await provider.execute("act", {"targetId": target_id, "request": {"kind": "click", "ref": "#terms-cb"}})
        state = await provider.execute(
            "act",
            {
                "targetId": target_id,
                "request": {
                    "kind": "evaluate",
                    "fn": "() => ({ checked: document.getElementById('terms-cb').checked, path: location.pathname })",
                },
            },
        )
        assert state.payload["result"] == {"checked": True, "path": "/"}

        # Plain associated <label> checkbox and wrapping-<label> zero-sized radio also check cleanly.
        await provider.execute("act", {"targetId": target_id, "request": {"kind": "click", "ref": "#plain-cb"}})
        await provider.execute("act", {"targetId": target_id, "request": {"kind": "click", "ref": "#plan-pro"}})
        toggles = await provider.execute(
            "act",
            {
                "targetId": target_id,
                "request": {
                    "kind": "evaluate",
                    "fn": "() => ({ cb: document.getElementById('plain-cb').checked, radio: document.getElementById('plan-pro').checked })",
                },
            },
        )
        assert toggles.payload["result"] == {"cb": True, "radio": True}

        # :open <select> blurs cleanly before selection.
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

        # (b) Fixed full-viewport <div> overlay STILL blocks clicks on covered buttons (and is NOT mislabeled stale).
        await provider.execute(
            "act",
            {
                "targetId": target_id,
                "request": {
                    "kind": "evaluate",
                    "fn": "() => { document.getElementById('overlay').style.display = 'block'; }",
                },
            },
        )
        with pytest.raises(PlaywrightBrowserError) as overlay_exc:
            await provider.execute("act", {"targetId": target_id, "request": {"kind": "click", "ref": "#covered-btn"}})
        assert "Fresh page snapshot" not in str(overlay_exc.value)
        covered_clicks = await provider.execute(
            "act",
            {"targetId": target_id, "request": {"kind": "evaluate", "fn": "window.__coveredClicks"}},
        )
        assert covered_clicks.payload["result"] == 0


@pytest.mark.asyncio
async def test_stale_and_removed_ref_error_attaches_fresh_snapshot_and_updates_refs(tmp_path: Path) -> None:
    """Unknown snapshot ref and detached DOM element attach a fresh snapshot; ordinary timeouts do not."""
    # Narrow stale-ref detection unit checks.
    assert is_stale_ref_error(
        PlaywrightError("Locator.click: Timeout 30000ms exceeded.\nCall log:\n  - waiting for locator('#gone').first"),
    )
    assert is_stale_ref_error(PlaywrightError("Element is not attached to the DOM"))
    assert not is_stale_ref_error(
        PlaywrightError(
            "Locator.click: Timeout 1500ms exceeded.\nCall log:\n  - waiting for locator('#btn').first\n"
            "    - locator resolved to <button id='btn' disabled>Go</button>\n    - element is not enabled",
        ),
    )
    assert not is_stale_ref_error(
        PlaywrightError(
            "Locator.click: Timeout 1500ms exceeded.\nCall log:\n  - waiting for locator('#btn').first\n"
            "    - locator resolved to <button id='btn'>Go</button>\n    - <div></div> intercepts pointer events",
        ),
    )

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
        _set_tab_timeout(provider, target_id, 1_500)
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
    """Model-visible screenshots downscale to <= 1568px while saved host artifacts preserve full resolution."""
    html = "<!doctype html><html><body style='background:linear-gradient(90deg,#123,#def);height:1600px;'><h1>HiDPI</h1></body></html>"

    async with _loopback_app({"/": html}) as base_url, _local_browser(tmp_path) as provider:
        opened = await provider.execute("open", {"targetUrl": f"{base_url}/"})
        target_id = str(opened.payload["targetId"])

        normal = await provider.execute("screenshot", {"targetId": target_id, "type": "png"})
        assert normal.image is not None
        with PILImage.open(io.BytesIO(normal.image.content)) as img:
            assert img.size == (1280, 720)
            assert img.format == "PNG"

        custom = await provider.execute("screenshot", {"targetId": target_id, "type": "png", "max_width": 800})
        assert custom.image is not None
        with PILImage.open(io.BytesIO(custom.image.content)) as img:
            assert img.size == (800, 450)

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


@pytest.mark.asyncio
async def test_host_screenshot_preserves_full_resolution_artifact_on_disk(tmp_path: Path) -> None:
    """Host screenshot saves the full 2200x1400 PNG to disk while returning a <=1568px image to the model."""
    html = "<!doctype html><html><body style='background:linear-gradient(90deg,#123,#def);height:1600px;'><h1>HiDPI</h1></body></html>"
    runtime_paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "host-state",
        process_env={"BROWSER_EXECUTABLE_PATH": str(_chromium_executable())},
    )
    host_tool = BrowserTools(runtime_paths, output_dir=tmp_path / "host-out", allow_private_networks=True)
    try:
        async with _loopback_app({"/": html}) as base_url:
            await host_tool.browser_control(action="open", targetUrl=f"{base_url}/")
            await host_tool.browser_control(action="act", request={"kind": "resize", "width": 2200, "height": 1400})
            shot = await host_tool.browser_read(action="screenshot", type="png")
            assert isinstance(shot, ToolValue)
            assert len(shot.images) == 1
            receipt = json.loads(shot.content)
            saved_path = Path(receipt["path"])
            with PILImage.open(saved_path) as saved_img:
                assert saved_img.size == (2200, 1400)
            with PILImage.open(io.BytesIO(shot.images[0].content)) as model_img:
                assert model_img.width == 1568
                assert model_img.height == 998
    finally:
        await host_tool.aclose()

    # Also verify a real 2x Retina device_scale_factor context (2560x1440 px) downscales to 1568x882!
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
    """Post-action settle waits for ~150ms SPA fetch and chained DOM updates before returning observation='snapshot'."""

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

        t0 = time.monotonic()
        await provider.execute("act", {"targetId": target_id, "request": {"kind": "click", "ref": static_ref}})
        elapsed_ms = (time.monotonic() - t0) * 1000
        assert elapsed_ms < 500


@pytest.mark.asyncio
async def test_browser_settle_tracks_requests_cleans_up_listeners_and_caps_settle_ms() -> None:
    """browser_settle_scope tracks in-flight page requests, removes listeners cleanly, and caps settle_ms."""
    assert normalize_settle_ms(None) == DEFAULT_SETTLE_MAX_WAIT_MS
    assert normalize_settle_ms(0) == 0
    assert normalize_settle_ms(5_000) == MAX_SETTLE_MS
    with pytest.raises(ValueError, match="non-negative integer"):
        normalize_settle_ms(-1)
    with pytest.raises(ValueError, match="non-negative integer"):
        normalize_settle_ms(True)

    class _FakeLoadPage:
        def __init__(self) -> None:
            self.listeners: dict[str, list[Any]] = {}
            self.load_calls: list[str] = []

        def is_closed(self) -> bool:
            return False

        def on(self, event: str, handler: Any) -> None:  # noqa: ANN401
            self.listeners.setdefault(event, []).append(handler)

        def remove_listener(self, event: str, handler: Any) -> None:  # noqa: ANN401
            if event in self.listeners and handler in self.listeners[event]:
                self.listeners[event].remove(handler)

        def emit(self, event: str, payload: object) -> None:
            for handler in list(self.listeners.get(event, ())):
                handler(payload)

        async def wait_for_load_state(self, state: str, *, timeout: int) -> None:  # noqa: ASYNC109
            self.load_calls.append(f"{state}:{timeout}")

    fake = _FakeLoadPage()
    page: Any = fake
    req = object()

    async def finish_later() -> None:
        await asyncio.sleep(0.06)
        fake.emit("requestfinished", req)

    t0 = time.monotonic()
    async with browser_settle_scope(page, quiet_ms=20, max_wait_ms=400):
        fake.emit("request", req)
        finisher = asyncio.create_task(finish_later())
    await finisher
    elapsed_ms = (time.monotonic() - t0) * 1000
    assert 50 <= elapsed_ms < 350
    assert fake.load_calls
    assert all(not handlers for handlers in fake.listeners.values())

    # Standalone wait_for_browser_settle also runs and cleans up listeners.
    await wait_for_browser_settle(page, quiet_ms=20, max_wait_ms=100)
    assert all(not handlers for handlers in fake.listeners.values())


@pytest.mark.asyncio
async def test_batch_and_settle_integrate_with_cdp_shadow_dom_refs_and_untargetable_validation(tmp_path: Path) -> None:
    """Batch, settle, observation='snapshot', and stale-ref recovery integrate cleanly with CDP Shadow DOM refs."""
    html = """<!doctype html><html><head><title>Shadow Batch</title></head><body>
      <input id="main-note" type="text" aria-label="Main Note" />
      <div id="sh-host"></div>
      <div id="out"></div>
      <script>
        const root = document.getElementById("sh-host").attachShadow({ mode: "open" });
        root.innerHTML = `
          <input id="sh-name" type="text" aria-label="Shadow Name" />
          <select id="sh-tier" aria-label="Shadow Tier">
            <option value="basic">Basic</option>
            <option value="pro">Pro</option>
          </select>
          <button id="sh-go" type="button">Shadow Submit</button>
          <button id="sh-vanish" type="button">Shadow Vanish</button>
        `;
        root.getElementById("sh-go").addEventListener("click", () => {
          const note = document.getElementById("main-note").value;
          const name = root.getElementById("sh-name").value;
          const tier = root.getElementById("sh-tier").value;
          setTimeout(() => {
            const btn = document.createElement("button");
            btn.id = "done-btn";
            btn.textContent = `Done ${note}/${name}/${tier}`;
            document.getElementById("out").appendChild(btn);
          }, 40);
        });
      </script>
    </body></html>"""

    async with _loopback_app({"/": html}) as base_url, _local_browser(tmp_path) as provider:
        opened = await provider.execute("open", {"targetUrl": f"{base_url}/"})
        target_id = str(opened.payload["targetId"])
        _set_tab_timeout(provider, target_id, 1_500)

        snap = await provider.execute("snapshot", {"targetId": target_id})
        snap_text = str(snap.payload["snapshot"])
        tab = provider.registry.tabs[target_id]

        main_note_ref = _ref_for_name(snap_text, "Main Note")
        sh_name_ref = _ref_for_name(snap_text, "Shadow Name")
        sh_tier_ref = _ref_for_name(snap_text, "Shadow Tier")
        sh_go_ref = _ref_for_name(snap_text, "Shadow Submit")
        sh_vanish_ref = _ref_for_name(snap_text, "Shadow Vanish")

        assert tab.ref_targets[main_note_ref].needs_cdp_targeting is False
        assert tab.ref_targets[sh_name_ref].needs_cdp_targeting is True
        assert tab.ref_targets[sh_tier_ref].needs_cdp_targeting is True
        assert tab.ref_targets[sh_go_ref].needs_cdp_targeting is True

        # Untargetable ref inside a batch step is rejected cleanly before dispatching any step.
        tab.ref_targets["e99"] = pc.ResolvedRef(ref="e99", selector=None, backend_dom_node_id=None)
        with pytest.raises(PlaywrightBrowserError, match="not targetable"):
            await provider.execute(
                "act",
                {
                    "targetId": target_id,
                    "request": {
                        "kind": "batch",
                        "steps": [
                            {"kind": "fill", "fields": [{"ref": main_note_ref, "value": "should-not-run"}]},
                            {"kind": "click", "ref": "e99"},
                        ],
                    },
                },
            )
        del tab.ref_targets["e99"]
        untouched = await provider.execute(
            "act",
            {
                "targetId": target_id,
                "request": {"kind": "evaluate", "fn": "document.getElementById('main-note').value"},
            },
        )
        assert untouched.payload["result"] == ""

        # Mixed main-DOM + Shadow DOM batch with observation='snapshot' settles and returns fresh refs.
        batch_res = await provider.execute(
            "act",
            {
                "targetId": target_id,
                "observation": "snapshot",
                "request": {
                    "kind": "batch",
                    "steps": [
                        {
                            "kind": "fill",
                            "fields": [
                                {"ref": main_note_ref, "value": "hello"},
                                {"ref": sh_name_ref, "value": "ada"},
                            ],
                        },
                        {"kind": "select", "ref": sh_tier_ref, "values": ["pro"]},
                        {"kind": "click", "ref": sh_go_ref},
                    ],
                },
            },
        )
        assert batch_res.payload["status"] == "ok"
        assert batch_res.payload["completedSteps"] == 3
        assert "Done hello/ada/pro" in str(batch_res.payload["snapshot"])

        # Removing a Shadow DOM node and clicking its stale CDP ref attaches a fresh snapshot.
        sh_vanish_ref = _ref_for_name(str(batch_res.payload["snapshot"]), "Shadow Vanish")
        await provider.execute(
            "act",
            {
                "targetId": target_id,
                "request": {
                    "kind": "evaluate",
                    "fn": "() => document.getElementById('sh-host').shadowRoot.getElementById('sh-vanish').remove()",
                },
            },
        )
        with pytest.raises(PlaywrightBrowserError) as stale_shadow_exc:
            await provider.execute("act", {"targetId": target_id, "request": {"kind": "click", "ref": sh_vanish_ref}})
        assert "Fresh page snapshot" in str(stale_shadow_exc.value)
        assert "Shadow Vanish" not in str(stale_shadow_exc.value)


@pytest.mark.asyncio
async def test_hidden_checkbox_behind_modal_overlay_cannot_be_toggled_but_unobstructed_can(tmp_path: Path) -> None:
    """Hidden checkboxes behind a full-viewport modal overlay fail and stay unchecked; unobstructed ones toggle."""
    html = """<!doctype html><html><head><title>Hidden Overlay Guard</title><style>
      .sr-only {
        position: absolute; width: 1px; height: 1px; padding: 0; margin: -1px;
        overflow: hidden; clip: rect(0, 0, 0, 0); white-space: nowrap; border: 0;
      }
      .disp-none { display: none; }
      .opacity-zero { opacity: 0; }
      #modal-backdrop { position: fixed; inset: 0; background: rgba(0, 0, 0, 0.5); z-index: 9999; display: block; }
    </style></head><body>
      <input id="sr-cb" type="checkbox" class="sr-only" />
      <label for="sr-cb" style="display:inline-block;padding:12px;">SR Only Toggle</label>

      <input id="disp-cb" type="checkbox" class="disp-none" />
      <label for="disp-cb" style="display:inline-block;padding:12px;">Display None Toggle</label>

      <input id="op-cb" type="checkbox" class="opacity-zero" />
      <label for="op-cb" style="display:inline-block;padding:12px;">Opacity Zero Toggle</label>

      <div id="modal-backdrop">Blocking Modal Overlay</div>
    </body></html>"""

    async with _loopback_app({"/": html}) as base_url, _local_browser(tmp_path) as provider:
        opened = await provider.execute("open", {"targetUrl": f"{base_url}/"})
        target_id = str(opened.payload["targetId"])
        _set_tab_timeout(provider, target_id, 1_000)

        # While the modal overlay is covering the viewport, NONE of the hidden checkboxes may toggle.
        for selector in ("#sr-cb", "#disp-cb", "#op-cb"):
            with pytest.raises(PlaywrightBrowserError) as exc_info:
                await provider.execute("act", {"targetId": target_id, "request": {"kind": "click", "ref": selector}})
            assert "Fresh page snapshot" not in str(exc_info.value)
            checked = await provider.execute(
                "act",
                {
                    "targetId": target_id,
                    "request": {"kind": "evaluate", "fn": f"document.querySelector({selector!r}).checked"},
                },
            )
            assert checked.payload["result"] is False

        # Once the overlay is dismissed, all three unobstructed hidden checkboxes toggle cleanly.
        await provider.execute(
            "act",
            {
                "targetId": target_id,
                "request": {
                    "kind": "evaluate",
                    "fn": "() => { document.getElementById('modal-backdrop').style.display = 'none'; }",
                },
            },
        )
        for selector in ("#sr-cb", "#disp-cb", "#op-cb"):
            await provider.execute("act", {"targetId": target_id, "request": {"kind": "click", "ref": selector}})
            checked = await provider.execute(
                "act",
                {
                    "targetId": target_id,
                    "request": {"kind": "evaluate", "fn": f"document.querySelector({selector!r}).checked"},
                },
            )
            assert checked.payload["result"] is True


@pytest.mark.asyncio
async def test_cancelled_contenteditable_beforeinput_fails_and_preserves_original_text(tmp_path: Path) -> None:
    """A contenteditable element whose beforeinput calls preventDefault() must fail without mutating text."""
    html = """<!doctype html><html><head><title>Cancelled BeforeInput</title></head><body>
      <div id="blocked-ed" contenteditable="true" style="min-height:40px;border:1px solid #333;">Keep Original</div>
      <div id="allowed-ed" contenteditable="true" style="min-height:40px;border:1px solid #333;">Before</div>
      <script>
        window.__blockedInputCount = 0;
        const blocked = document.getElementById("blocked-ed");
        blocked.addEventListener("beforeinput", (ev) => { ev.preventDefault(); });
        blocked.addEventListener("input", () => { window.__blockedInputCount += 1; });
      </script>
    </body></html>"""

    async with _loopback_app({"/": html}) as base_url, _local_browser(tmp_path) as provider:
        opened = await provider.execute("open", {"targetUrl": f"{base_url}/"})
        target_id = str(opened.payload["targetId"])
        _set_tab_timeout(provider, target_id, 1_500)

        with pytest.raises(PlaywrightBrowserError, match="contenteditable"):
            await provider.execute(
                "act",
                {"targetId": target_id, "request": {"kind": "type", "ref": "#blocked-ed", "text": "Attempted Write"}},
            )
        state = await provider.execute(
            "act",
            {
                "targetId": target_id,
                "request": {
                    "kind": "evaluate",
                    "fn": "() => ({ text: document.getElementById('blocked-ed').innerText, inputs: window.__blockedInputCount })",
                },
            },
        )
        assert state.payload["result"] == {"text": "Keep Original", "inputs": 0}

        # Non-cancelled contenteditable still fills cleanly.
        await provider.execute(
            "act",
            {"targetId": target_id, "request": {"kind": "type", "ref": "#allowed-ed", "text": "Updated Text"}},
        )
        allowed_text = await provider.execute(
            "act",
            {
                "targetId": target_id,
                "request": {"kind": "evaluate", "fn": "document.getElementById('allowed-ed').innerText"},
            },
        )
        assert allowed_text.payload["result"] == "Updated Text"


@pytest.mark.asyncio
async def test_batch_prevalidation_rejects_malformed_fill_fields_and_invalid_click_button(tmp_path: Path) -> None:
    """Malformed fill entries and unsupported click buttons (including Shadow DOM refs) fail before step 0."""
    html = """<!doctype html><html><head><title>Prevalidation</title></head><body>
      <input id="first" type="text" aria-label="First Field" />
      <input id="second" type="text" aria-label="Second Field" />
      <div id="sh-host"></div>
      <script>
        window.__shadowClicks = 0;
        const root = document.getElementById("sh-host").attachShadow({ mode: "open" });
        root.innerHTML = `<button id="sh-btn" type="button">Shadow Button</button>`;
        root.getElementById("sh-btn").addEventListener("click", () => { window.__shadowClicks += 1; });
      </script>
    </body></html>"""

    async with _loopback_app({"/": html}) as base_url, _local_browser(tmp_path) as provider:
        opened = await provider.execute("open", {"targetUrl": f"{base_url}/"})
        target_id = str(opened.payload["targetId"])
        snap = await provider.execute("snapshot", {"targetId": target_id})
        snap_text = str(snap.payload["snapshot"])
        tab = provider.registry.tabs[target_id]

        first_ref = _ref_for_name(snap_text, "First Field")
        second_ref = _ref_for_name(snap_text, "Second Field")
        sh_btn_ref = _ref_for_name(snap_text, "Shadow Button")
        assert tab.ref_targets[sh_btn_ref].needs_cdp_targeting is True

        # (a) Batch with step 0 valid fill + step 1 fill containing one valid and one malformed field -> zero mutation!
        for bad_field in ("not-a-dict", {"value": "missing-target"}, {"ref": "", "value": "empty-ref"}):
            with pytest.raises(PlaywrightBrowserError, match="valid ref or selector"):
                await provider.execute(
                    "act",
                    {
                        "targetId": target_id,
                        "request": {
                            "kind": "batch",
                            "steps": [
                                {"kind": "fill", "fields": [{"ref": first_ref, "value": "mutated-step-0"}]},
                                {
                                    "kind": "fill",
                                    "fields": [{"ref": second_ref, "value": "valid"}, bad_field],
                                },
                            ],
                        },
                    },
                )
            vals = await provider.execute(
                "act",
                {
                    "targetId": target_id,
                    "request": {
                        "kind": "evaluate",
                        "fn": "() => ({ first: document.getElementById('first').value, second: document.getElementById('second').value })",
                    },
                },
            )
            assert vals.payload["result"] == {"first": "", "second": ""}

        # (b) Single click & batch with button='rigth' (including on Shadow DOM ref) fail pre-validation with zero mutation!
        with pytest.raises(PlaywrightBrowserError, match="Unsupported click button 'rigth'"):
            await provider.execute(
                "act",
                {"targetId": target_id, "request": {"kind": "click", "ref": sh_btn_ref, "button": "rigth"}},
            )
        with pytest.raises(PlaywrightBrowserError, match="Unsupported click button 'rigth'"):
            await provider.execute(
                "act",
                {
                    "targetId": target_id,
                    "request": {
                        "kind": "batch",
                        "steps": [
                            {"kind": "fill", "fields": [{"ref": first_ref, "value": "should-not-mutate"}]},
                            {"kind": "click", "ref": sh_btn_ref, "button": "rigth"},
                        ],
                    },
                },
            )
        # Direct dispatch_click on a CDP target also rejects unsupported buttons rather than defaulting to 'left'.
        with pytest.raises(ValueError, match="Unsupported click button 'rigth'"):
            await dispatch_click(tab.page, tab.ref_targets[sh_btn_ref], {"button": "rigth"})

        state = await provider.execute(
            "act",
            {
                "targetId": target_id,
                "request": {
                    "kind": "evaluate",
                    "fn": "() => ({ first: document.getElementById('first').value, clicks: window.__shadowClicks })",
                },
            },
        )
        assert state.payload["result"] == {"first": "", "clicks": 0}


@pytest.mark.asyncio
async def test_desktop_return_attachment_preserves_full_resolution_and_downscales_model_copy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Desktop returnAttachment=True registers full-resolution bytes while returning a <=1568px model image."""
    html = (
        "<!doctype html><html><body style='margin:0;background:linear-gradient(90deg,#123,#def);'>"
        "<div id='tall-box' style='width:900px;height:1900px;background:#357;'>Tall Element</div>"
        "</body></html>"
    )
    runtime_paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "state",
        process_env={"BROWSER_EXECUTABLE_PATH": str(_chromium_executable())},
    )

    async with _loopback_app({"/": html}) as base_url, _local_browser(tmp_path) as provider:
        opened = await provider.execute("open", {"targetUrl": f"{base_url}/"})
        target_id = str(opened.payload["targetId"])
        await provider.execute(
            "act",
            {"targetId": target_id, "request": {"kind": "resize", "width": 2200, "height": 1400}},
        )

        # Direct local_browser_actions maxWidth=0 returns full 2200x1400 bytes.
        raw_full = await provider.execute("screenshot", {"targetId": target_id, "type": "png", "maxWidth": 0})
        assert raw_full.image is not None
        with PILImage.open(io.BytesIO(raw_full.image.content)) as full_img:
            assert full_img.size == (2200, 1400)

        # Wire BrowserTools(target='desktop', returnAttachment=True) to the real LocalPlaywrightDesktopBrowser.
        recorded_params: list[dict[str, object]] = []
        uploaded_images: dict[str, bytes] = {}

        async def fake_router_request(_target: object, command: Any, *, timeout_seconds: float) -> DesktopResponse:  # noqa: ANN401, ARG001
            action = str(command.parameters["browser_action"])
            params = dict(command.parameters["browser_parameters"])
            recorded_params.append(params)
            if action == "status":
                return DesktopResponse(
                    request_id=command.request_id,
                    session_id=command.session_id,
                    ok=True,
                    result={"stable_targeting": True, "running": True},
                )
            res = await provider.execute(action, params)
            assert res.image is not None
            media_url = f"mxc://example.org/{command.request_id}"
            uploaded_images[media_url] = res.image.content
            return DesktopResponse(
                request_id=command.request_id,
                session_id=command.session_id,
                ok=True,
                result=res.payload,
                screenshot=EncryptedDesktopMedia(
                    url=media_url,
                    key="k",
                    iv="i",
                    sha256="s",
                    mime_type=res.image.mime_type,
                    size=len(res.image.content),
                ),
            )

        context = SimpleNamespace(
            requester_id="@alice:example.org",
            agent_name="computer",
            client=object(),
            storage_path=None,
            attachment_ids=(),
            runtime_attachment_ids=[],
            runtime_media_attachments={},
        )
        monkeypatch.setattr("mindroom.custom_tools.browser.get_tool_runtime_context", lambda: context)
        monkeypatch.setattr(
            "mindroom.custom_tools.browser.desktop_response_router",
            lambda _client: SimpleNamespace(request=fake_router_request),
        )
        monkeypatch.setattr(
            "mindroom.custom_tools.browser.download_encrypted_screenshot",
            AsyncMock(side_effect=lambda _client, media, **_kw: uploaded_images[media.url]),
        )

        desktop_tool = BrowserTools(
            runtime_paths,
            default_target="desktop",
            device_user_id="@desktop:example.org",
            device_id="DESKTOP",
            device_ed25519="fingerprint",
        )
        shot = await desktop_tool.browser_read(
            action="screenshot",
            targetId=target_id,
            type="png",
            returnAttachment=True,
        )
        assert isinstance(shot, ToolValue)
        assert len(shot.images) == 1
        assert any(params.get("maxWidth") == 0 for params in recorded_params)

        receipt = json.loads(shot.content)
        attachment_id = receipt["attachment_id"]
        attachment = context.runtime_media_attachments[attachment_id]
        attachment_bytes = uploaded_images[attachment.url]
        assert attachment.size == len(attachment_bytes)
        with PILImage.open(io.BytesIO(attachment_bytes)) as att_img:
            assert att_img.size == (2200, 1400)
        with PILImage.open(io.BytesIO(shot.images[0].content)) as model_img:
            assert model_img.width == 1568
            assert model_img.height == 998


@pytest.mark.asyncio
async def test_host_element_screenshot_caps_long_edge_even_when_full_page_requested(tmp_path: Path) -> None:
    """Host element screenshot ignores fullPage for downscaling so tall elements cap their long edge at <=1568px."""
    html = (
        "<!doctype html><html><body style='margin:0;'>"
        "<div id='tall-box' style='width:900px;height:1900px;background:#357;'>Tall Element</div>"
        "</body></html>"
    )
    runtime_paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "host-el-state",
        process_env={"BROWSER_EXECUTABLE_PATH": str(_chromium_executable())},
    )
    host_tool = BrowserTools(runtime_paths, output_dir=tmp_path / "host-el-out", allow_private_networks=True)
    try:
        async with _loopback_app({"/": html}) as base_url:
            await host_tool.browser_control(action="open", targetUrl=f"{base_url}/")
            el_shot = await host_tool.browser_read(action="screenshot", fullPage=True, ref="#tall-box", type="png")
            assert isinstance(el_shot, ToolValue)
            el_receipt = json.loads(el_shot.content)
            assert el_receipt["fullPage"] is False
            with PILImage.open(Path(el_receipt["path"])) as saved_el_img:
                assert saved_el_img.size == (900, 1900)
            with PILImage.open(io.BytesIO(el_shot.images[0].content)) as model_el_img:
                assert max(model_el_img.size) == 1568
    finally:
        await host_tool.aclose()


@pytest.mark.asyncio
async def test_settle_never_passes_zero_timeout_and_act_preserves_receipt_on_snapshot_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sub-millisecond settle budget clamps wait_for_load_state timeout to >= 1ms; snapshot failures preserve act receipt."""
    recorded_timeouts: list[int] = []

    class _SubMsPage:
        def is_closed(self) -> bool:
            return False

        async def wait_for_load_state(self, _state: str, *, timeout: int) -> None:  # noqa: ASYNC109
            recorded_timeouts.append(timeout)

        async def evaluate(self, _script: str, _arg: object) -> str:
            return "quiet"

    # Simulate remaining = 0.0004s (0.4ms -> int(remaining * 1000) == 0 before clamping to max(1, ...)).
    times = iter([100.0, 100.0006, 100.002])
    monkeypatch.setattr("mindroom.browser.browser_settle.time.monotonic", lambda: next(times, 100.002))
    page: Any = _SubMsPage()
    await _settle_after_action(
        page,
        inflight=set(),
        request_event=asyncio.Event(),
        quiet_ms=10,
        max_wait_ms=1,
    )
    assert recorded_timeouts == [1]

    # Post-action observation='snapshot' failure attaches snapshotError instead of throwing away a completed action.
    clicked: list[str] = []

    class _ActPage:
        def is_closed(self) -> bool:
            return False

        def locator(self, selector: str) -> Any:  # noqa: ANN401
            async def _click(**_kw: object) -> None:
                clicked.append(selector)

            return SimpleNamespace(first=SimpleNamespace(click=_click))

    tab = pc.BrowserTabState(target_id="tab-1", page=_ActPage(), refs={"e1": "#go"})  # type: ignore[arg-type]
    monkeypatch.setattr(
        "mindroom.browser.page_act.capture_observation_snapshot",
        AsyncMock(side_effect=RuntimeError("renderer busy")),
    )
    kind, extra = await execute_act(
        tab,
        {"kind": "click", "ref": "e1"},
        on_close=lambda: None,
        observation="snapshot",
        settle_ms=0,
    )
    assert kind == "click"
    assert clicked == ["#go"]
    assert extra["snapshotError"] == "renderer busy"


def _install_hidden_tab_raf_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[list[str], list[bool]]:
    from playwright.async_api import Locator, Page  # noqa: PLC0415

    foreground_calls: list[str] = []
    fail_on_raf = [True]
    orig_click, orig_hover, orig_drag = Locator.click, Locator.hover, Page.drag_and_drop

    async def _guarded_click(self: Any, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        if fail_on_raf[0]:
            msg = "Locator.click must not run while document.hidden is true"
            raise AssertionError(msg)
        foreground_calls.append("click")
        return await orig_click(self, *args, **kwargs)

    async def _guarded_hover(self: Any, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        if fail_on_raf[0]:
            msg = "Locator.hover must not run while document.hidden is true"
            raise AssertionError(msg)
        foreground_calls.append("hover")
        return await orig_hover(self, *args, **kwargs)

    async def _guarded_drag(self: Any, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        if fail_on_raf[0]:
            msg = "Page.drag_and_drop must not run while document.hidden is true"
            raise AssertionError(msg)
        foreground_calls.append("drag")
        return await orig_drag(self, *args, **kwargs)

    monkeypatch.setattr(Locator, "click", _guarded_click)
    monkeypatch.setattr(Locator, "hover", _guarded_hover)
    monkeypatch.setattr(Page, "drag_and_drop", _guarded_drag)
    return foreground_calls, fail_on_raf


async def _assert_hidden_tab_error_guards(
    provider: LocalPlaywrightDesktopBrowser,
    page: Any,  # noqa: ANN401
    tab_id: str,
) -> None:
    for selector, expected in (
        ("#dis-btn", "not enabled"),
        ("#aria-dis", "not enabled"),
        ("#inert-btn", "inert"),
        ("#none-btn", "not visible"),
    ):
        with pytest.raises(PlaywrightBrowserError, match=expected):
            await provider.execute("act", {"targetId": tab_id, "request": {"kind": "click", "ref": selector}})
    assert await page.evaluate("() => window.__events.blocked") == 0

    await page.evaluate(
        """() => {
          document.getElementById("sr-cb").checked = false;
          document.getElementById("modal-backdrop").style.display = "block";
        }""",
    )
    for req in (
        {"kind": "click", "ref": "#ok-btn"},
        {"kind": "hover", "ref": "#hover-box"},
        {"kind": "drag", "startRef": "#drag-src", "endRef": "#drag-dst"},
        {"kind": "click", "ref": "#sr-cb"},
    ):
        with pytest.raises(PlaywrightBrowserError, match="intercepts pointer events") as exc_info:
            await provider.execute("act", {"targetId": tab_id, "request": req})
        assert "Fresh page snapshot" not in str(exc_info.value)
    assert await page.evaluate("() => document.getElementById('sr-cb').checked") is False


@pytest.mark.asyncio
async def test_hidden_tab_click_hover_drag_obstruction_errors_and_settle(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Occluded/background tabs dispatch trusted click/hover/drag without rAF hangs while preserving obstruction & disabled guards."""
    html = """<!doctype html><html><head><title>Hidden Tab Actions</title><style>
      .sr-only {
        position: absolute; width: 1px; height: 1px; padding: 0; margin: -1px;
        overflow: hidden; clip: rect(0, 0, 0, 0); white-space: nowrap; border: 0;
      }
      .opacity-zero { opacity: 0; }
      #modal-backdrop { position: fixed; inset: 0; background: rgba(0, 0, 0, 0.4); z-index: 9999; display: none; }
    </style></head><body>
      <button id="ok-btn" type="button" style="padding:10px 20px;">Click Me</button>
      <button id="mod-btn" type="button" style="padding:10px 20px;">Mod Button</button>
      <button id="dis-btn" type="button" disabled style="padding:10px 20px;">Disabled</button>
      <div id="aria-dis" role="button" aria-disabled="true" style="display:inline-block;padding:10px;">Aria Disabled</div>
      <div inert><button id="inert-btn" type="button" style="padding:10px;">Inert Button</button></div>
      <button id="none-btn" type="button" style="display:none;">Hidden Button</button>
      <div id="hover-box" style="width:120px;height:40px;margin:8px 0;background:#ddd;">Hover Me</div>
      <div id="drag-src" style="width:80px;height:40px;display:inline-block;background:#cfe;">Source</div>
      <div id="drag-dst" style="width:80px;height:40px;display:inline-block;margin-left:40px;background:#fec;">Dest</div>
      <div>
        <input id="sr-cb" type="checkbox" class="sr-only" />
        <label for="sr-cb" style="display:inline-block;padding:8px;">SR Toggle</label>
        <input id="op-cb" type="checkbox" class="opacity-zero" />
        <label for="op-cb" style="display:inline-block;padding:8px;">Opacity Toggle</label>
      </div>
      <div style="height:1800px;"></div>
      <button id="far-btn" type="button" style="padding:10px 20px;">Below Fold</button>
      <div id="modal-backdrop">Modal Overlay</div>
      <script>
        window.__events = { clicks: [], dbl: 0, right: 0, hover: 0, drag: [], far: 0, blocked: 0 };
        document.getElementById("ok-btn").addEventListener("click", (e) => {
          window.__events.clicks.push({ trusted: e.isTrusted, shift: e.shiftKey });
        });
        const modBtn = document.getElementById("mod-btn");
        modBtn.addEventListener("click", (e) => {
          window.__events.clicks.push({ id: "mod", trusted: e.isTrusted, shift: e.shiftKey });
        });
        modBtn.addEventListener("dblclick", (e) => { if (e.isTrusted) window.__events.dbl += 1; });
        modBtn.addEventListener("contextmenu", (e) => { e.preventDefault(); if (e.isTrusted) window.__events.right += 1; });
        for (const id of ["dis-btn", "aria-dis", "inert-btn"]) {
          document.getElementById(id).addEventListener("click", () => { window.__events.blocked += 1; });
        }
        document.getElementById("hover-box").addEventListener("mouseenter", () => { window.__events.hover += 1; });
        document.getElementById("drag-src").addEventListener("mousedown", () => { window.__events.drag.push("down"); });
        document.getElementById("drag-dst").addEventListener("mouseup", () => { window.__events.drag.push("up"); });
        document.getElementById("far-btn").addEventListener("click", (e) => { if (e.isTrusted) window.__events.far += 1; });
      </script>
    </body></html>"""

    async with (
        _loopback_app({"/": html, "/tab2": "<html><title>Tab 2</title><body>Foreground</body></html>"}) as base_url,
        _local_browser(tmp_path) as provider,
    ):
        tab1_id = str((await provider.execute("open", {"targetUrl": f"{base_url}/"})).payload["targetId"])
        tab2_id = str((await provider.execute("open", {"targetUrl": f"{base_url}/tab2"})).payload["targetId"])
        await provider.execute("focus", {"targetId": tab2_id})
        page1 = provider.registry.tabs[tab1_id].page

        await page1.evaluate(
            """() => {
              window.__origRaf = window.requestAnimationFrame;
              Object.defineProperty(document, "hidden", { configurable: true, get: () => true });
              window.requestAnimationFrame = () => 0;
            }""",
        )
        foreground_calls, fail_on_raf = _install_hidden_tab_raf_guards(monkeypatch)

        # 1. Trusted click, modifiers, double-click, right-click, scroll, hover, drag, hidden checkboxes, fast settle.
        t0 = time.monotonic()
        await provider.execute("act", {"targetId": tab1_id, "request": {"kind": "click", "ref": "#ok-btn"}})
        assert time.monotonic() - t0 < 5.0
        for req in (
            {"kind": "click", "ref": "#mod-btn", "modifiers": ["Shift"]},
            {"kind": "click", "ref": "#mod-btn", "doubleClick": True},
            {"kind": "click", "ref": "#mod-btn", "button": "right"},
            {"kind": "click", "ref": "#far-btn"},
            {"kind": "hover", "ref": "#hover-box"},
            {"kind": "drag", "startRef": "#drag-src", "endRef": "#drag-dst"},
            {"kind": "click", "ref": "#sr-cb"},
            {"kind": "click", "ref": "#op-cb"},
        ):
            await provider.execute("act", {"targetId": tab1_id, "request": req})

        events = await page1.evaluate("() => window.__events")
        assert events["clicks"][0] == {"trusted": True, "shift": False}
        assert {"id": "mod", "trusted": True, "shift": True} in events["clicks"]
        assert (events["dbl"], events["right"], events["far"]) == (1, 1, 1)
        assert events["hover"] >= 1
        assert events["drag"] == ["down", "up"]
        assert await page1.evaluate(
            "() => [document.getElementById('sr-cb').checked, document.getElementById('op-cb').checked]",
        ) == [True, True]

        # 2. Disabled, inert, hidden, and modal-obscured elements raise clear errors without clicking through.
        await _assert_hidden_tab_error_guards(provider, page1, tab1_id)

        # 3. Restoring foreground visibility (document.hidden === false) preserves normal Playwright actions.
        await provider.execute("focus", {"targetId": tab1_id})
        await page1.evaluate(
            """() => {
              document.getElementById("modal-backdrop").style.display = "none";
              Object.defineProperty(document, "hidden", { configurable: true, get: () => false });
              window.requestAnimationFrame = window.__origRaf;
            }""",
        )
        fail_on_raf[0] = False
        for req in (
            {"kind": "click", "ref": "#ok-btn"},
            {"kind": "hover", "ref": "#hover-box"},
            {"kind": "drag", "startRef": "#drag-src", "endRef": "#drag-dst"},
        ):
            await provider.execute("act", {"targetId": tab1_id, "request": req})
        assert foreground_calls == ["click", "hover", "drag"]


@pytest.mark.asyncio
async def test_hidden_tab_drag_missing_end_ref_triggers_stale_ref_recovery_and_two_tab_background_no_focus_steal(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Hidden-tab drag on a stale/detached endRef raises BrowserRefError with fresh snapshot; real two-tab click/hover keeps Tab 2 active."""
    from mindroom.browser.page_act_schema import BrowserRefError  # noqa: PLC0415

    html = """<!doctype html><html><head><title>Tab One</title></head><body>
      <button id="bg-btn" type="button" style="padding:10px 20px;">Background Click</button>
      <div id="bg-hover" style="width:120px;height:40px;background:#ddd;">Background Hover</div>
      <div id="drag-src" style="width:80px;height:40px;background:#cfe;">Source</div>
      <div id="drag-dst" style="width:80px;height:40px;background:#fec;">Dest</div>
      <script>
        window.__bg = { clicks: 0, hovers: 0, focusedOnClick: null };
        document.getElementById("bg-btn").addEventListener("click", () => {
          window.__bg.clicks += 1;
          window.__bg.focusedOnClick = document.hasFocus();
        });
        document.getElementById("bg-hover").addEventListener("mouseenter", () => { window.__bg.hovers += 1; });
      </script>
    </body></html>"""

    async with (
        _loopback_app({"/": html, "/tab2": "<html><title>Tab Two</title><body>Active Tab</body></html>"}) as base_url,
        _local_browser(tmp_path) as provider,
    ):
        tab1_id = str((await provider.execute("open", {"targetUrl": f"{base_url}/"})).payload["targetId"])
        tab2_id = str((await provider.execute("open", {"targetUrl": f"{base_url}/tab2"})).payload["targetId"])
        await provider.execute("focus", {"targetId": tab2_id})
        tab1 = provider.registry.tabs[tab1_id]
        tab2 = provider.registry.tabs[tab2_id]

        # 1. Genuine two-tab context (Tab 2 active, Tab 1 behind it): click & hover Tab 1 without focusing Tab 1.
        tab1_focus_calls: list[str] = []
        orig_bring_to_front = tab1.page.bring_to_front

        async def _spy_bring_to_front() -> None:
            tab1_focus_calls.append("bring_to_front")
            await orig_bring_to_front()

        monkeypatch.setattr(tab1.page, "bring_to_front", _spy_bring_to_front)
        tab2_focused_before = await tab2.page.evaluate("() => document.hasFocus()")
        await provider.execute("act", {"targetId": tab1_id, "request": {"kind": "click", "ref": "#bg-btn"}})
        await provider.execute("act", {"targetId": tab1_id, "request": {"kind": "hover", "ref": "#bg-hover"}})
        bg_state = await tab1.page.evaluate("() => window.__bg")
        assert bg_state["clicks"] == 1
        assert bg_state["hovers"] >= 1
        assert tab1_focus_calls == []
        assert await tab2.page.evaluate("() => document.hasFocus()") == tab2_focused_before
        assert await tab2.page.evaluate("() => document.title") == "Tab Two"

        # 2. Hidden-tab drag with a detached/stale endRef raises BrowserRefError containing a fresh page snapshot.
        await tab1.page.evaluate(
            """() => {
              Object.defineProperty(document, "hidden", { configurable: true, get: () => true });
              document.getElementById("drag-dst").remove();
            }""",
        )
        with pytest.raises(BrowserRefError, match="Fresh page snapshot") as stale_exc:
            await execute_act(
                tab1,
                {"kind": "drag", "startRef": "#drag-src", "endRef": "#drag-dst"},
                on_close=lambda: None,
                settle_ms=0,
            )
        assert stale_exc.value.snapshot_obs is not None
