"""Unit and real headless Chromium tests for CDP AX + DOMSnapshot snapshots and incremental diffing."""

from __future__ import annotations

import asyncio
import http.server
import os
import shutil
import threading
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock

import pytest
from playwright.async_api import async_playwright

from mindroom.browser import page_controller as pc
from mindroom.browser.browser_ax_snapshot import (
    REDACTED_VALUE,
    ActiveDialog,
    SnapshotElement,
    capture_cdp_ax_snapshot,
    format_virtual_dialog,
    is_luhn_valid,
    is_sensitive_field,
    redact_secrets,
)
from mindroom.browser.browser_dom_snapshot import index_dom_snapshot_documents
from mindroom.browser.browser_state_diff import compute_snapshot_diff
from mindroom.browser.page_snapshot import BrowserTabState, capture_snapshot, give_chromium_a_short_tmpdir

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from playwright.async_api import Browser, BrowserContext, Page


def _find_chromium_executable() -> str | None:
    return (
        os.environ.get("MINDROOM_TEST_BROWSER_EXECUTABLE")
        or shutil.which("chromium")
        or shutil.which("chromium-browser")
        or shutil.which("google-chrome")
        or shutil.which("google-chrome-stable")
    )


class _LocalHtmlServer:
    """Tiny local HTTP server serving route -> HTML mappings on an ephemeral loopback port."""

    def __init__(self, routes: dict[str, str]) -> None:
        self.routes = routes
        routes_ref = routes

        class _Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                body = routes_ref.get(self.path, "<html><body>Not Found</body></html>")
                self.send_response(200 if self.path in routes_ref else 404)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(body.encode("utf-8"))

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                pass

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.port: int = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


async def _launch_headless_chromium(tmp_path: Path) -> AsyncIterator[tuple[Browser, BrowserContext, Page]]:
    chromium = _find_chromium_executable()
    if chromium is None:
        pytest.skip("Chromium binary required for real CDP AX snapshot integration tests")
    launch_kwargs: dict[str, Any] = {
        "executable_path": chromium,
        "headless": True,
        "args": ["--no-sandbox", "--disable-gpu", "--disable-dev-shm-usage"],
    }
    give_chromium_a_short_tmpdir(launch_kwargs)
    _ = tmp_path
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(**launch_kwargs)
        context = await browser.new_context(viewport={"width": 1280, "height": 720})
        page = await context.new_page()
        try:
            yield browser, context, page
        finally:
            await context.close()
            await browser.close()


# ---------------------------------------------------------------------------
# Unit tests: Privacy / Security Redaction
# ---------------------------------------------------------------------------


def test_sensitive_field_detection_covers_password_otp_card_and_ax_flags() -> None:
    """Password, OTP, credit-card autocomplete, and AX password flags trigger redaction."""
    assert is_sensitive_field(input_type="password")
    assert is_sensitive_field(input_type="PASSWORD")
    assert is_sensitive_field(autocomplete="current-password")
    assert is_sensitive_field(autocomplete="section-login new-password")
    assert is_sensitive_field(autocomplete="one-time-code")
    assert is_sensitive_field(autocomplete="cc-number")
    assert is_sensitive_field(autocomplete="cc-csc")
    assert is_sensitive_field(ax_properties={"password": True})
    assert is_sensitive_field(ax_properties={"protected": True})
    assert is_sensitive_field(role="password")

    assert not is_sensitive_field(input_type="text", autocomplete="username")
    assert not is_sensitive_field(input_type="email", autocomplete="email", ax_properties={"focusable": True})


def test_secret_pattern_redaction_and_luhn_validation() -> None:
    """Bearer tokens, AWS keys, sk- API keys, and Luhn-valid cards are redacted without over-redacting."""
    assert is_luhn_valid("4111111111111111")
    assert is_luhn_valid("4532015112830366")
    assert not is_luhn_valid("4111111111111112")
    assert not is_luhn_valid("0000000000000000")
    assert not is_luhn_valid("12345")

    sample = (
        "Auth: Bearer eyJhbGciOiJIUzI1NiJ9.secret.sig "
        "AWS: AKIAIOSFODNN7EXAMPLE "
        "Key: sk-proj-abc123def456ghi789 "
        "Card: 4532-0151-1283-0366 "
        "NotCard: 4111-1111-1111-1112 "
        "Order: 1234567890"
    )
    redacted = redact_secrets(sample)
    assert "eyJhbGciOiJIUzI1NiJ9" not in redacted
    assert "AKIAIOSFODNN7EXAMPLE" not in redacted
    assert "sk-proj-abc123def456ghi789" not in redacted
    assert "4532-0151-1283-0366" not in redacted
    assert f"Bearer {REDACTED_VALUE}" in redacted
    assert REDACTED_VALUE in redacted
    assert "4111-1111-1111-1112" in redacted
    assert "Order: 1234567890" in redacted


# ---------------------------------------------------------------------------
# Unit tests: Incremental Snapshot Diffing
# ---------------------------------------------------------------------------


def _sample_elements(count: int = 8) -> list[SnapshotElement]:
    return [
        SnapshotElement(
            ref=f"e{i}",
            role="button" if i % 2 else "textbox",
            name=f"Control {i}",
            value=f"val-{i}" if i % 2 == 0 else None,
            frame_id="frame-main",
            backend_dom_node_id=100 + i,
            selector=f"#ctrl-{i}",
        )
        for i in range(1, count + 1)
    ]


def test_snapshot_diff_unchanged_minor_change_60pct_fallback_and_url_reset() -> None:
    """Snapshot diffing covers first full, unchanged delta, minor delta, >60% fallback, diff=False, and navigation."""
    elements = _sample_elements(8)

    # 1. First snapshot -> full, revision 1
    first = compute_snapshot_diff(
        None,
        url="https://app.example/dashboard",
        title="Dashboard",
        elements=elements,
        active_dialog=None,
        snapshot_format="ai",
        interactive=True,
        compact=False,
        selector=None,
    )
    assert first.is_diff is False
    assert first.revision == 1
    assert "[e1] button: Control 1" in first.text
    assert "[e8] textbox: Control 8" in first.text

    # 2. Unchanged -> compact delta, revision 2
    second = compute_snapshot_diff(
        first.baseline,
        url="https://app.example/dashboard",
        title="Dashboard",
        elements=elements,
        active_dialog=None,
        snapshot_format="ai",
        interactive=True,
        compact=False,
        selector=None,
    )
    assert second.is_diff is True
    assert second.revision == 2
    assert second.diff is not None
    assert second.diff.unchanged_count == 8
    assert "no changes (8 unchanged)" in second.text
    assert len(second.text) < len(first.text)
    assert [el.ref for el in second.elements] == [f"e{i}" for i in range(1, 9)]

    # 3. Minor change: remove e1, modify e2 value, add a brand new button -> stable refs + compact delta
    mutated = [
        SnapshotElement(
            ref="",
            role="textbox",
            name="Control 2",
            value="updated-value",
            frame_id="frame-main",
            backend_dom_node_id=102,
            selector="#ctrl-2",
        ),
        *elements[2:],
        SnapshotElement(
            ref="",
            role="button",
            name="Save Now",
            frame_id="frame-main",
            backend_dom_node_id=999,
            selector="#save",
        ),
    ]
    third = compute_snapshot_diff(
        second.baseline,
        url="https://app.example/dashboard",
        title="Dashboard",
        elements=mutated,
        active_dialog=None,
        snapshot_format="ai",
        interactive=True,
        compact=False,
        selector=None,
    )
    assert third.is_diff is True
    assert third.revision == 3
    assert third.diff is not None
    assert [el.name for el in third.diff.added] == ["Save Now"]
    assert [el.ref for el in third.diff.added] == ["e9"]
    assert [el.ref for el in third.diff.changed] == ["e2"]
    assert [el.ref for el in third.diff.removed] == ["e1"]
    assert third.diff.unchanged_count == 6
    assert "+ [e9] button: Save Now" in third.text
    assert '~ [e2] textbox: Control 2 = "updated-value"' in third.text
    assert "- [e1] button: Control 1" in third.text
    # Unchanged control 3 kept its exact original ref e3!
    ref_by_name = {el.name: el.ref for el in third.elements}
    assert ref_by_name["Control 3"] == "e3"
    assert ref_by_name["Save Now"] == "e9"

    # 4. >60% change -> automatically falls back to full snapshot and resets refs to e1..eN
    mostly_new = [
        SnapshotElement(
            ref="",
            role="button",
            name=f"Replaced {i}",
            frame_id="frame-main",
            backend_dom_node_id=500 + i,
            selector=f"#rep-{i}",
        )
        for i in range(1, 9)
    ]
    fourth = compute_snapshot_diff(
        third.baseline,
        url="https://app.example/dashboard",
        title="Dashboard",
        elements=mostly_new,
        active_dialog=None,
        snapshot_format="ai",
        interactive=True,
        compact=False,
        selector=None,
    )
    assert fourth.is_diff is False
    assert fourth.revision == 4
    assert [el.ref for el in fourth.elements] == [f"e{i}" for i in range(1, 9)]

    # 5. diff_enabled=False -> full snapshot even when unchanged
    fifth = compute_snapshot_diff(
        fourth.baseline,
        url="https://app.example/dashboard",
        title="Dashboard",
        elements=mostly_new,
        active_dialog=None,
        snapshot_format="ai",
        interactive=True,
        compact=False,
        selector=None,
        diff_enabled=False,
    )
    assert fifth.is_diff is False
    assert fifth.revision == 5

    # 6. URL / origin change -> full snapshot even if elements happen to match
    sixth = compute_snapshot_diff(
        fifth.baseline,
        url="https://other.example/settings",
        title="Settings",
        elements=mostly_new,
        active_dialog=None,
        snapshot_format="ai",
        interactive=True,
        compact=False,
        selector=None,
    )
    assert sixth.is_diff is False
    assert sixth.revision == 6


# ---------------------------------------------------------------------------
# Unit tests: Virtual JS Dialogs, Fallback, CDP Timeouts, DOMSnapshot Indexing
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_virtual_js_dialog_entry_in_ai_and_aria_snapshots_and_blocked_fallback() -> None:
    """Active JS dialogs tracked on PageController appear as prepended virtual [dialog] entries."""
    page: Any = SimpleNamespace(
        evaluate=AsyncMock(
            return_value=[{"selector": "#ok", "role": "button", "name": "OK", "tag": "button", "type": ""}],
        ),
        title=AsyncMock(return_value="Checkout"),
        url="https://shop.example/pay",
    )
    tab = BrowserTabState(target_id="tab-dlg", page=page)
    dialog_obj = SimpleNamespace(type="prompt", message="Confirm token sk-test1234567890abcdef?", default_value="yes")
    recorded = pc.record_active_dialog(tab, dialog_obj)
    assert pc.get_active_dialog(tab) == recorded
    assert "sk-test1234567890abcdef" not in format_virtual_dialog(recorded)

    ai_snap = await capture_snapshot(tab, snapshot_format="ai")
    assert ai_snap["diff"] is False
    assert ai_snap["revision"] == 1
    assert ai_snap["refCount"] == 1
    snap_text = str(ai_snap["snapshot"])
    assert "[dialog] prompt: Confirm token [REDACTED]?" in snap_text
    assert "(actions: dialog(accept=True/False))" in snap_text
    assert snap_text.index("[dialog]") < snap_text.index("[e1]")

    aria_snap = await capture_snapshot(tab, snapshot_format="aria")
    assert aria_snap["elements"][0]["ref"] == "dialog"
    assert aria_snap["elements"][0]["role"] == "dialog"

    # Even if page.evaluate hangs/fails because the modal dialog blocks JS execution, snapshot still surfaces [dialog]!
    blocked_page: Any = SimpleNamespace(
        evaluate=AsyncMock(side_effect=TimeoutError("blocked by modal dialog")),
        title=AsyncMock(side_effect=TimeoutError("blocked")),
        url="https://shop.example/pay",
    )
    blocked_tab = BrowserTabState(target_id="tab-blocked", page=blocked_page)
    pc.record_active_dialog(blocked_tab, SimpleNamespace(type="confirm", message="Delete item?"))
    blocked_snap = await capture_snapshot(blocked_tab)
    assert "[dialog] confirm: Delete item? (actions: dialog(accept=True/False))" in str(blocked_snap["snapshot"])

    pc.clear_active_dialog(tab)
    assert pc.get_active_dialog(tab) is None


@pytest.mark.asyncio
async def test_cdp_unavailable_falls_back_cleanly_and_detaches_on_error() -> None:
    """When new_cdp_session is missing or errors, snapshot falls back to DOM walk and detaches cleanly."""
    # Missing context -> returns None -> capture_snapshot uses DOM walk fallback
    no_cdp_page: Any = SimpleNamespace(
        evaluate=AsyncMock(
            return_value=[
                {
                    "selector": "#pw",
                    "role": "input",
                    "name": "AKIAIOSFODNN7EXAMPLE",
                    "tag": "input",
                    "type": "password",
                    "value": "secret",
                },
            ],
        ),
        title=AsyncMock(return_value="Fallback"),
        url="https://fallback.example/",
    )
    assert await capture_cdp_ax_snapshot(no_cdp_page, limit=50, depth=12, interactive_only=True) is None
    tab = BrowserTabState(target_id="t-fb", page=no_cdp_page)
    fallback_snap = await capture_snapshot(tab)
    assert fallback_snap["refCount"] == 1
    assert "AKIAIOSFODNN7EXAMPLE" not in str(fallback_snap["snapshot"])
    assert "secret" not in str(fallback_snap["snapshot"])
    assert REDACTED_VALUE in str(fallback_snap["snapshot"])

    # CDP session raises during Page.getFrameTree -> cleanly detaches in finally and falls back!
    detached = False

    class _FailingCDP:
        async def send(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
            _ = (method, params)
            msg = "CDP failed"
            raise RuntimeError(msg)

        async def detach(self) -> None:
            nonlocal detached
            detached = True

    failing_ctx = SimpleNamespace(new_cdp_session=AsyncMock(return_value=_FailingCDP()))
    failing_page: Any = SimpleNamespace(context=failing_ctx, url="https://fail.example/")
    assert await capture_cdp_ax_snapshot(failing_page, limit=50, depth=12, interactive_only=True) is None
    assert detached is True


@pytest.mark.asyncio
async def test_cdp_per_frame_timeout_skips_slow_child_frame_and_keeps_main_frame() -> None:
    """A stalled child frame times out within per-frame budget while main frame elements still succeed."""
    detached = False

    class _PartialTimeoutCDP:
        async def send(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
            if method == "Page.getFrameTree":
                return {
                    "frameTree": {
                        "frame": {"id": "main", "url": "https://site.example/"},
                        "childFrames": [
                            {"frame": {"id": "slow-child", "url": "https://slow.example/"}, "childFrames": []},
                        ],
                    },
                }
            if method == "DOMSnapshot.captureSnapshot":
                return {"documents": [], "strings": []}
            if method == "Accessibility.getFullAXTree":
                fid = (params or {}).get("frameId")
                if fid == "slow-child":
                    await asyncio.sleep(5.0)
                return {
                    "nodes": [
                        {
                            "nodeId": "1",
                            "role": {"value": "RootWebArea"},
                            "childIds": ["2"],
                        },
                        {
                            "nodeId": "2",
                            "parentId": "1",
                            "role": {"value": "button"},
                            "name": {"value": "Still Works"},
                            "backendDOMNodeId": 42,
                        },
                    ],
                }
            return {}

        async def detach(self) -> None:
            nonlocal detached
            detached = True

    ctx = SimpleNamespace(new_cdp_session=AsyncMock(return_value=_PartialTimeoutCDP()))
    page: Any = SimpleNamespace(
        context=ctx,
        frames=[],
        main_frame=None,
        url="https://site.example/",
        title=AsyncMock(return_value="Site"),
    )
    captured = await capture_cdp_ax_snapshot(
        page,
        limit=50,
        depth=12,
        interactive_only=True,
        per_frame_timeout_s=0.05,
        total_timeout_s=0.2,
    )
    assert detached is True
    assert captured is not None
    assert len(captured.elements) == 1
    assert captured.elements[0].name == "Still Works"
    assert captured.elements[0].backend_dom_node_id == 42


def test_dom_snapshot_handles_negative_string_index_and_ancestor_opacity_zero() -> None:
    """DOMSnapshot indexing treats -1 string indices as empty and hides children of opacity:0 ancestors."""
    payload = {
        "strings": ["frame-1", "DIV", "BUTTON", "INPUT", "0", "1", "visible", "block", "value", "not-empty"],
        "documents": [
            {
                "frameId": 0,
                "nodes": {
                    "parentIndex": [-1, 0, -1],
                    "nodeType": [1, 1, 1],
                    "nodeName": [1, 2, 3],
                    "backendNodeId": [10, 11, 12],
                    "attributes": [[], [], [8, -1]],
                    "inputValue": {"index": [2], "value": [-1]},
                },
                "layout": {
                    "nodeIndex": [0, 1, 2],
                    "styles": [[4, 6, 7], [5, 6, 7], [5, 6, 7]],
                    "bounds": [[0, 0, 100, 50], [0, 0, 80, 30], [0, 60, 120, 24]],
                },
            },
        ],
    }
    by_frame, _ = index_dom_snapshot_documents(payload)
    nodes = by_frame["frame-1"]
    assert nodes[10].visible is False
    assert nodes[11].visible is False  # Child inherits hiddenness from opacity:0 parent!
    assert nodes[12].visible is True
    assert nodes[12].raw_value == ""  # -1 MUST NOT wrap around to strings[-1] ("not-empty")!


# ---------------------------------------------------------------------------
# Real Headless Chromium Integration Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_chromium_shadow_dom_discovered_and_clicked_and_filled_by_ref(tmp_path: Path) -> None:
    """Real Chromium CDP AX snapshot discovers open Shadow DOM elements and clicks/fills them by ref."""
    server = _LocalHtmlServer(
        {
            "/": """<!doctype html>
            <html><head><title>Shadow Test</title></head><body>
              <div id="host"></div>
              <div style="opacity:0"><button id="ghost">Ghost Button</button></div>
              <div style="display:none"><button id="gone">Gone Button</button></div>
              <div style="visibility:hidden"><button id="invis">Hidden Vis Button</button></div>
              <script>
                window.__shadowClicks = 0;
                const root = document.getElementById("host").attachShadow({ mode: "open" });
                root.innerHTML = `
                  <button id="sh-btn">Shadow Action</button>
                  <input id="sh-input" type="text" aria-label="Shadow Field" value="" />
                `;
                root.getElementById("sh-btn").addEventListener("click", () => {
                  window.__shadowClicks += 1;
                });
              </script>
            </body></html>""",
        },
    )
    try:
        async for _, _, page in _launch_headless_chromium(tmp_path):
            await page.goto(f"http://127.0.0.1:{server.port}/", wait_until="networkidle")
            tab = BrowserTabState(target_id="tab-shadow", page=page)
            snap = await capture_snapshot(tab, snapshot_format="ai")
            text = str(snap["snapshot"])

            assert "Shadow Action" in text
            assert "Shadow Field" in text
            assert "Ghost Button" not in text
            assert "Gone Button" not in text
            assert "Hidden Vis Button" not in text

            btn_ref = next(
                ref
                for ref, target in tab.ref_targets.items()
                if target.in_shadow_dom
                and target.backend_dom_node_id is not None
                and f"[{ref}] button: Shadow Action" in text
            )
            input_ref = next(
                ref
                for ref, target in tab.ref_targets.items()
                if target.in_shadow_dom and f"[{ref}] textbox: Shadow Field" in text
            )

            assert tab.ref_targets[btn_ref].needs_cdp_targeting is True
            assert tab.ref_targets[input_ref].needs_cdp_targeting is True

            await pc.execute_act(tab, {"kind": "click", "ref": btn_ref}, on_close=lambda: None)
            await pc.execute_act(
                tab,
                {"kind": "fill", "fields": [{"ref": input_ref, "value": "hello shadow"}]},
                on_close=lambda: None,
            )

            clicks = await page.evaluate("() => window.__shadowClicks")
            field_val = await page.evaluate(
                "() => document.getElementById('host').shadowRoot.getElementById('sh-input').value",
            )
            assert clicks == 1
            assert field_val == "hello shadow"
    finally:
        server.close()


@pytest.mark.asyncio
async def test_chromium_same_origin_and_cross_origin_iframes_discovered_and_actionable(tmp_path: Path) -> None:
    """Real Chromium discovers elements in same-origin, cross-port, and cross-site OOPIF iframes and clicks them."""
    server_b = _LocalHtmlServer(
        {
            "/cross": """<!doctype html>
            <html><body>
              <button id="xbtn" onclick="window.__clicked=(window.__clicked||0)+1">Cross Origin Button</button>
              <input id="xin" type="text" aria-label="Cross Input" value="" />
            </body></html>""",
        },
    )
    server_a = _LocalHtmlServer(
        {
            "/same": """<!doctype html>
            <html><body>
              <button id="sbtn" onclick="window.__sameClicked=(window.__sameClicked||0)+1">Same Origin Button</button>
            </body></html>""",
            "/": f"""<!doctype html>
            <html><head><title>Iframe Host</title></head><body>
              <button id="main-btn">Main Frame Button</button>
              <iframe src="/same" width="320" height="100"></iframe>
              <iframe src="http://127.0.0.1:{server_b.port}/cross" width="320" height="100"></iframe>
              <iframe src="http://localhost:{server_b.port}/cross" width="320" height="100"></iframe>
            </body></html>""",
        },
    )
    try:
        async for _, _, page in _launch_headless_chromium(tmp_path):
            await page.goto(f"http://127.0.0.1:{server_a.port}/", wait_until="networkidle")
            tab = BrowserTabState(target_id="tab-iframes", page=page)
            snap = await capture_snapshot(tab, snapshot_format="ai")
            text = str(snap["snapshot"])

            assert "Main Frame Button" in text
            assert "Same Origin Button" in text
            assert "Cross Origin Button" in text

            # Identify same-origin iframe button and OOPIF localhost cross-origin button
            same_ref = next(
                ref
                for ref, target in tab.ref_targets.items()
                if not target.is_main_frame
                and target.frame_url
                and "/same" in target.frame_url
                and f"[{ref}] button: Same Origin Button" in text
            )
            oopif_btn_ref = next(
                ref
                for ref, target in tab.ref_targets.items()
                if target.is_oopif and f"[{ref}] button: Cross Origin Button" in text
            )
            oopif_in_ref = next(
                ref
                for ref, target in tab.ref_targets.items()
                if target.is_oopif and f"[{ref}] textbox: Cross Input" in text
            )

            await pc.execute_act(tab, {"kind": "click", "ref": same_ref}, on_close=lambda: None)
            await pc.execute_act(tab, {"kind": "click", "ref": oopif_btn_ref}, on_close=lambda: None)
            await pc.execute_act(
                tab,
                {"kind": "type", "ref": oopif_in_ref, "text": "cross-site-ok"},
                on_close=lambda: None,
            )

            same_frame = next(f for f in page.frames if "/same" in f.url)
            oopif_frame = next(f for f in page.frames if "localhost" in f.url)
            assert await same_frame.evaluate("() => window.__sameClicked") == 1
            assert await oopif_frame.evaluate("() => window.__clicked") == 1
            assert await oopif_frame.evaluate("() => document.getElementById('xin').value") == "cross-site-ok"
    finally:
        server_a.close()
        server_b.close()


@pytest.mark.asyncio
async def test_chromium_password_otp_and_secret_redaction_in_snapshot(tmp_path: Path) -> None:
    """Real Chromium masks password inputs, OTP autocomplete inputs, and secret tokens as [REDACTED]."""
    server = _LocalHtmlServer(
        {
            "/": """<!doctype html>
            <html><head><title>Login</title></head><body>
              <input id="user" type="text" aria-label="Username" value="alice@example.com" />
              <input id="pw" type="password" aria-label="Password" value="SuperSecretPassword99!" />
              <input id="otp" type="text" autocomplete="one-time-code" aria-label="One-Time Code" value="654321" />
              <input id="token" type="text" aria-label="API Key" value="sk-live-1234567890abcdef1234" />
            </body></html>""",
        },
    )
    try:
        async for _, _, page in _launch_headless_chromium(tmp_path):
            await page.goto(f"http://127.0.0.1:{server.port}/", wait_until="networkidle")
            tab = BrowserTabState(target_id="tab-redact", page=page)

            ai_snap = await capture_snapshot(tab, snapshot_format="ai")
            text = str(ai_snap["snapshot"])
            assert "alice@example.com" in text
            assert "SuperSecretPassword99!" not in text
            assert "••••" not in text
            assert "654321" not in text
            assert "sk-live-1234567890abcdef1234" not in text
            assert f'Password = "{REDACTED_VALUE}"' in text
            assert f'One-Time Code = "{REDACTED_VALUE}"' in text
            assert f'API Key = "{REDACTED_VALUE}"' in text

            aria_snap = await capture_snapshot(tab, snapshot_format="aria")
            values_by_name = {el["name"]: el.get("value") for el in aria_snap["elements"]}
            assert values_by_name["Username"] == "alice@example.com"
            assert values_by_name["Password"] == REDACTED_VALUE
            assert values_by_name["One-Time Code"] == REDACTED_VALUE
            assert values_by_name["API Key"] == REDACTED_VALUE
    finally:
        server.close()


@pytest.mark.asyncio
async def test_chromium_incremental_diff_and_navigation_reset(tmp_path: Path) -> None:
    """Real Chromium returns compact deltas on unchanged/minor DOM changes and full snapshot on navigation."""
    buttons_html = "\n".join(f'<button id="btn-{i}">Action Button {i}</button>' for i in range(1, 11))
    server = _LocalHtmlServer(
        {
            "/page1": f"""<!doctype html>
            <html><head><title>Page One</title></head><body>
              {buttons_html}
              <input id="note" type="text" aria-label="Note" value="initial" />
              <div id="extra"></div>
            </body></html>""",
            "/page2": """<!doctype html>
            <html><head><title>Page Two</title></head><body>
              <button id="next-btn">Arrived On Page Two</button>
            </body></html>""",
        },
    )
    try:
        async for _, _, page in _launch_headless_chromium(tmp_path):
            await page.goto(f"http://127.0.0.1:{server.port}/page1", wait_until="networkidle")
            tab = BrowserTabState(target_id="tab-diff", page=page)

            # 1. First snapshot -> full
            s1 = await capture_snapshot(tab)
            assert s1["diff"] is False
            assert s1["revision"] == 1
            assert s1["refCount"] == 11
            assert "Action Button 1" in str(s1["snapshot"])
            assert "Action Button 10" in str(s1["snapshot"])

            # 2. Unchanged -> compact delta
            s2 = await capture_snapshot(tab)
            assert s2["diff"] is True
            assert s2["revision"] == 2
            assert s2["refCount"] == 11
            assert "no changes (11 unchanged)" in str(s2["snapshot"])
            assert len(str(s2["snapshot"])) < len(str(s1["snapshot"]))

            # 3. Minor DOM change: add 1 button -> compact delta referencing only the new button
            await page.evaluate(
                "() => { const b = document.createElement('button'); b.id = 'added'; b.textContent = 'Brand New'; document.getElementById('extra').appendChild(b); }",
            )
            s3 = await capture_snapshot(tab)
            assert s3["diff"] is True
            assert s3["revision"] == 3
            assert s3["refCount"] == 12
            assert "+ [e12] button: Brand New" in str(s3["snapshot"])
            assert "11 unchanged" in str(s3["snapshot"])
            assert len(str(s3["snapshot"])) < len(str(s1["snapshot"]))

            # 4. Explicit diff=False -> full snapshot
            s4 = await capture_snapshot(tab, diff=False)
            assert s4["diff"] is False
            assert s4["revision"] == 4
            assert "Brand New" in str(s4["snapshot"])
            assert "Action Button 1" in str(s4["snapshot"])

            # 5. Navigate to /page2 -> automatic full snapshot reset
            await page.goto(f"http://127.0.0.1:{server.port}/page2", wait_until="networkidle")
            s5 = await capture_snapshot(tab)
            assert s5["diff"] is False
            assert s5["revision"] == 5
            assert s5["refCount"] == 1
            assert "Arrived On Page Two" in str(s5["snapshot"])
    finally:
        server.close()


@pytest.mark.asyncio
async def test_chromium_shadow_select_evaluate_screenshot_selector_and_non_interactive(tmp_path: Path) -> None:
    """Real Chromium supports CDP select/evaluate/screenshot inside Shadow DOM, selector scoping, and interactive=False."""
    server = _LocalHtmlServer(
        {
            "/": """<!doctype html>
            <html><head><title>Extended CDP</title></head><body>
              <h1>Welcome Heading</h1>
              <section id="scoped">
                <button id="inside-btn">Scoped Button</button>
              </section>
              <button id="outside-btn">Outside Button</button>
              <div id="sh-host"></div>
              <script>
                const root = document.getElementById("sh-host").attachShadow({ mode: "open" });
                root.innerHTML = `
                  <select id="sh-select" aria-label="Shadow Plan">
                    <option value="free">Free</option>
                    <option value="pro">Pro</option>
                  </select>
                `;
              </script>
            </body></html>""",
        },
    )
    try:
        async for _, _, page in _launch_headless_chromium(tmp_path):
            await page.goto(f"http://127.0.0.1:{server.port}/", wait_until="networkidle")
            tab = BrowserTabState(target_id="tab-ext", page=page)

            # interactive=False includes semantic headings
            full_content = await capture_snapshot(tab, interactive=False, diff=False)
            assert "Welcome Heading" in str(full_content["snapshot"])

            # selector scoping restricts to descendants of #scoped
            scoped = await capture_snapshot(tab, selector="#scoped", diff=False)
            assert "Scoped Button" in str(scoped["snapshot"])
            assert "Outside Button" not in str(scoped["snapshot"])

            # Shadow DOM <select>: select option, evaluate on element, and element screenshot via CDP
            snap = await capture_snapshot(tab, diff=False)
            text = str(snap["snapshot"])
            select_ref = next(
                ref
                for ref, target in tab.ref_targets.items()
                if target.in_shadow_dom and "Shadow Plan" in text and f"[{ref}]" in text
            )
            await pc.execute_act(tab, {"kind": "select", "ref": select_ref, "values": ["pro"]}, on_close=lambda: None)
            _, eval_extra = await pc.execute_act(
                tab,
                {"kind": "evaluate", "ref": select_ref, "fn": "el => el.value"},
                on_close=lambda: None,
            )
            assert eval_extra["result"] == "pro"

            png_bytes, img_type, display = await pc.capture_screenshot(tab, ref=select_ref, image_type="png")
            assert img_type == "png"
            assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
            assert display == f"ref:{select_ref}"
    finally:
        server.close()


@pytest.mark.asyncio
async def test_local_browser_cdp_passive_dialog_virtualized_in_snapshot_without_auto_dismiss(tmp_path: Path) -> None:
    """CDP passive context dialog listener records open user dialogs for snapshots without dismissing them."""
    from mindroom.desktop.local_browser import LocalPlaywrightDesktopBrowser  # noqa: PLC0415

    provider = LocalPlaywrightDesktopBrowser(
        mode="cdp",
        output_dir=tmp_path / "cdp-out",
        cdp_url="http://127.0.0.1:9222",
    )
    user_page: Any = SimpleNamespace(
        url="https://bank.example/transfer",
        is_closed=lambda: False,
        on=lambda _ev, _fn: None,
        evaluate=AsyncMock(
            return_value=[{"selector": "#send", "role": "button", "name": "Send", "tag": "button", "type": "button"}],
        ),
        title=AsyncMock(return_value="Transfer"),
    )
    target_id = provider.registry.register(user_page, attach_dialog_handler=False)
    tab = provider.registry.tabs[target_id]

    dialog = SimpleNamespace(
        page=user_page,
        type="confirm",
        message="Send $500?",
        default_value="",
        accept=AsyncMock(),
        dismiss=AsyncMock(),
    )
    provider._on_cdp_context_dialog(dialog)
    dialog.accept.assert_not_awaited()
    dialog.dismiss.assert_not_awaited()
    assert pc.get_active_dialog(tab) == ActiveDialog(dialog_type="confirm", message="Send $500?", default_value=None)

    snap = await capture_snapshot(tab, diff=False)
    assert "[dialog] confirm: Send $500? (actions: dialog(accept=True/False))" in str(snap["snapshot"])
    await provider.close()
