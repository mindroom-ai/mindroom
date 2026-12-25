"""Unit and real headless Chromium tests for CDP AX + DOMSnapshot snapshots and opt-in diffing."""

from __future__ import annotations

import asyncio
import http.server
import io
import json
import os
import shutil
import threading
import time
from contextlib import AsyncExitStack, asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock, MagicMock

import pytest
from PIL import Image

from mindroom.browser import browser_ax_snapshot as bas
from mindroom.browser import browser_dom_snapshot as bds
from mindroom.browser import page_act, page_act_schema
from mindroom.browser import page_controller as pc
from mindroom.browser import page_snapshot as ps
from mindroom.browser.browser_ax_snapshot import capture_cdp_ax_snapshot
from mindroom.browser.browser_dom_snapshot import index_dom_snapshot_documents
from mindroom.browser.browser_snapshot_models import (
    _MAX_SNAPSHOT_NAME_CHARS,
    REDACTED_VALUE,
    FrameAXContext,
    SnapshotElement,
    _is_luhn_valid,
    extract_ax_elements,
    is_sensitive_field,
    redact_secrets,
)
from mindroom.browser.browser_state_diff import compute_snapshot_diff
from mindroom.browser.cdp_targeting import ResolvedRef, dispatch_click, dispatch_drag, dispatch_fill, dispatch_select
from mindroom.browser.input_authority import (
    BROWSER_INPUT_GUARD,
    BrowserInputDeniedError,
    BrowserInputGuard,
    dispatch_atomic_browser_gesture,
)
from mindroom.browser.page_act import execute_act
from mindroom.browser.page_snapshot import ActiveDialog, BrowserTabState, capture_snapshot
from mindroom.constants import resolve_primary_runtime_paths
from mindroom.custom_tools.browser import BrowserTools
from mindroom.desktop.browser_contract import PlaywrightBrowserError
from mindroom.desktop.local_browser_actions import ACTION_HANDLERS
from tests.cpu_budget_helpers import cpu_budget
from tests.support.playwright_browser import (  # noqa: F401
    SharedChromium,
    playwright_driver_only,
    shared_chromium_fixture,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
    from pathlib import Path

    from playwright.async_api import BrowserContext, Page


pytestmark = pytest.mark.usefixtures("playwright_driver_only")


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


@asynccontextmanager
async def _headless_chromium_page(
    chromium: SharedChromium,
    *,
    extra_args: Sequence[str] = (),
) -> AsyncIterator[tuple[BrowserContext, Page]]:
    executable = _find_chromium_executable()
    if executable is None:
        pytest.skip("Chromium binary required for real CDP AX snapshot integration tests")
    # On a busy machine Chromium can outlast the production budgets, and the snapshot then omits frames.
    with pytest.MonkeyPatch.context() as patch:
        for name in ("main_frame_timeout_s", "per_frame_timeout_s", "total_timeout_s"):
            patch.setitem(capture_cdp_ax_snapshot.__kwdefaults__, name, 30.0)
        async with chromium.context(
            executable,
            args=("--no-sandbox", "--disable-gpu", "--disable-dev-shm-usage", *extra_args),
            viewport={"width": 1280, "height": 720},
        ) as context:
            yield context, await context.new_page()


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
    assert _is_luhn_valid("4111111111111111")
    assert _is_luhn_valid("4532015112830366")
    assert not _is_luhn_valid("4111111111111112")
    assert not _is_luhn_valid("0000000000000000")
    assert not _is_luhn_valid("12345")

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
# Unit tests: Opt-In Incremental Snapshot Diffing & Query Key Isolation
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
    """Opt-in diffing covers first full, unchanged delta, minor delta, >60% fallback, diff=False, and navigation."""
    elements = _sample_elements(8)

    # 1. First snapshot -> full, revision 1
    first = compute_snapshot_diff(
        None,
        url="https://app.example/dashboard",
        title="Dashboard",
        elements=elements,
        snapshot_format="ai",
        interactive=True,
        compact=False,
        selector=None,
        diff_enabled=True,
    )
    assert first.is_diff is False
    assert first.revision == 1
    assert "[e1] button: Control 1" in first.text
    assert "[e8] textbox: Control 8" in first.text

    # 2. Unchanged with diff_enabled=True -> compact delta, revision 2
    second = compute_snapshot_diff(
        first.baseline,
        url="https://app.example/dashboard",
        title="Dashboard",
        elements=elements,
        snapshot_format="ai",
        interactive=True,
        compact=False,
        selector=None,
        diff_enabled=True,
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
        snapshot_format="ai",
        interactive=True,
        compact=False,
        selector=None,
        diff_enabled=True,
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
        snapshot_format="ai",
        interactive=True,
        compact=False,
        selector=None,
        diff_enabled=True,
    )
    assert fourth.is_diff is False
    assert fourth.revision == 4
    assert [el.ref for el in fourth.elements] == [f"e{i}" for i in range(1, 9)]

    # 5. Default (diff_enabled=False) -> full snapshot even when unchanged; diff_enabled=True opts into compact diff
    fifth = compute_snapshot_diff(
        fourth.baseline,
        url="https://app.example/dashboard",
        title="Dashboard",
        elements=mostly_new,
        snapshot_format="ai",
        interactive=True,
        compact=False,
        selector=None,
    )
    assert fifth.is_diff is False
    assert fifth.revision == 5

    fifth_diff = compute_snapshot_diff(
        fifth.baseline,
        url="https://app.example/dashboard",
        title="Dashboard",
        elements=mostly_new,
        snapshot_format="ai",
        interactive=True,
        compact=False,
        selector=None,
        diff_enabled=True,
    )
    assert fifth_diff.is_diff is True
    assert fifth_diff.revision == 6
    assert "Pass diff=false for full element list." in fifth_diff.text

    # 6. URL / origin change -> full snapshot even when diff_enabled=True
    sixth = compute_snapshot_diff(
        fifth_diff.baseline,
        url="https://other.example/settings",
        title="Settings",
        elements=mostly_new,
        snapshot_format="ai",
        interactive=True,
        compact=False,
        selector=None,
        diff_enabled=True,
    )
    assert sixth.is_diff is False
    assert sixth.revision == 7


@pytest.mark.asyncio
async def test_snapshot_diff_defaults_opt_in_and_resets_on_limit_depth_and_truncation() -> None:
    """Default capture_snapshot returns full snapshots; limit/depth changes and truncated baselines force full snapshots."""
    elements = _sample_elements(6)
    base = compute_snapshot_diff(
        None,
        url="https://app.example/",
        title="App",
        elements=elements,
        snapshot_format="ai",
        interactive=True,
        compact=False,
        selector=None,
        limit=50,
        depth=12,
        diff_enabled=True,
    )
    assert base.is_diff is False

    # Decreasing limit forces full snapshot instead of reporting clipped items as Removed
    smaller_limit = compute_snapshot_diff(
        base.baseline,
        url="https://app.example/",
        title="App",
        elements=elements[:3],
        snapshot_format="ai",
        interactive=True,
        compact=False,
        selector=None,
        limit=3,
        depth=12,
        diff_enabled=True,
    )
    assert smaller_limit.is_diff is False
    assert "Removed:" not in smaller_limit.text

    # Increasing limit forces full snapshot instead of reporting newly included items as Added
    larger_limit = compute_snapshot_diff(
        smaller_limit.baseline,
        url="https://app.example/",
        title="App",
        elements=elements,
        snapshot_format="ai",
        interactive=True,
        compact=False,
        selector=None,
        limit=100,
        depth=12,
        diff_enabled=True,
    )
    assert larger_limit.is_diff is False
    assert "Added:" not in larger_limit.text

    # Decreasing or increasing depth forces full snapshot
    shallower = compute_snapshot_diff(
        larger_limit.baseline,
        url="https://app.example/",
        title="App",
        elements=elements[:4],
        snapshot_format="ai",
        interactive=True,
        compact=False,
        selector=None,
        limit=100,
        depth=4,
        diff_enabled=True,
    )
    assert shallower.is_diff is False

    deeper = compute_snapshot_diff(
        shallower.baseline,
        url="https://app.example/",
        title="App",
        elements=elements,
        snapshot_format="ai",
        interactive=True,
        compact=False,
        selector=None,
        limit=100,
        depth=16,
        diff_enabled=True,
    )
    assert deeper.is_diff is False

    # capture_snapshot defaults to diff=False, allows diff=True opt-in, and never diffs against a truncated baseline
    rows = [
        {"selector": f"#b{i}", "role": "button", "name": f"Long Button Label {i}", "tag": "button", "type": ""}
        for i in range(1, 7)
    ]
    page: Any = SimpleNamespace(
        evaluate=AsyncMock(return_value=rows),
        title=AsyncMock(return_value="Page"),
        url="https://app.example/",
    )
    tab = BrowserTabState(target_id="tab-optin", page=page)
    s1 = await capture_snapshot(tab)
    s2_default = await capture_snapshot(tab)
    s2_diff = await capture_snapshot(tab, diff=True)
    assert s1["diff"] is False
    assert s2_default["diff"] is False
    assert "[e1] button: Long Button Label 1" in str(s2_default["snapshot"])
    assert s2_diff["diff"] is True
    assert "no changes (6 unchanged)" in str(s2_diff["snapshot"])
    assert "Pass diff=false for full element list." in str(s2_diff["snapshot"])

    # Truncated baseline must force full snapshot on subsequent diff=True
    s3 = await capture_snapshot(tab, max_chars=80)
    assert str(s3["snapshot"]).endswith("…")
    assert len(s3["snapshot"]) == 80
    assert tab.snapshot_baseline is not None
    assert tab.snapshot_baseline.truncated is True
    s4 = await capture_snapshot(tab, diff=True)
    assert s4["diff"] is False
    assert "[e6] button: Long Button Label 6" in str(s4["snapshot"])
    assert (await capture_snapshot(tab, max_chars=1))["snapshot"] == "…"
    assert (await capture_snapshot(tab, max_chars=0))["snapshot"] == s1["snapshot"]


# ---------------------------------------------------------------------------
# Unit tests: CDP Fallback, Main-Frame Timeout, Checked CDP Invocation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_main_frame_ax_timeout_falls_back_to_dom_walk_instead_of_zero_elements() -> None:
    """When main-frame Accessibility.getFullAXTree times out, capture_snapshot falls back to SNAPSHOT_JS."""
    detached = False

    class _SlowMainFrameCDP:
        async def send(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
            _ = params
            if method == "Page.getFrameTree":
                return {"frameTree": {"frame": {"id": "main", "url": "https://large.example/"}, "childFrames": []}}
            if method == "DOMSnapshot.captureSnapshot":
                return {"documents": [], "strings": []}
            if method == "Accessibility.getFullAXTree":
                await asyncio.sleep(5.0)
            return {}

        async def detach(self) -> None:
            nonlocal detached
            detached = True

    ctx = SimpleNamespace(new_cdp_session=AsyncMock(return_value=_SlowMainFrameCDP()))
    page: Any = SimpleNamespace(
        context=ctx,
        frames=[],
        main_frame=None,
        url="https://large.example/",
        title=AsyncMock(return_value="Large Page"),
        evaluate=AsyncMock(
            return_value=[
                {"selector": "#btn-1", "role": "button", "name": "Recovered Button", "tag": "button", "type": ""},
            ],
        ),
    )

    # Direct CDP capture reports a timeout and cleanly detaches
    cdp_result = await capture_cdp_ax_snapshot(
        page,
        limit=50,
        depth=12,
        interactive_only=True,
        main_frame_timeout_s=0.05,
        per_frame_timeout_s=0.05,
        total_timeout_s=0.1,
    )
    assert cdp_result == "timeout"
    assert detached is True

    # End-to-end capture_snapshot falls back to SNAPSHOT_JS instead of returning 0 elements
    detached = False
    tab = BrowserTabState(target_id="tab-timeout", page=page)
    orig = capture_cdp_ax_snapshot

    async def _fast_timeout_cdp(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        return await orig(*args, **kwargs, main_frame_timeout_s=0.05, per_frame_timeout_s=0.05, total_timeout_s=0.1)

    ps.capture_cdp_ax_snapshot = _fast_timeout_cdp  # type: ignore[assignment]
    try:
        snap = await capture_snapshot(tab)
    finally:
        ps.capture_cdp_ax_snapshot = orig  # type: ignore[assignment]

    assert detached is True
    assert snap["status"] == "ok"
    assert snap["refCount"] == 1
    assert "[e1] button: Recovered Button" in str(snap["snapshot"])
    assert snap["warning"] == (
        "Accessibility snapshot unavailable (timeout). Frames, shadow DOM, and expanded/collapsed states "
        "may be missing. A re-read may return the full tree."
    )


@pytest.mark.asyncio
async def test_empty_cdp_ax_on_non_empty_dom_falls_back_to_dom_walk() -> None:
    """An empty AX result on a non-empty page reports why DOM fallback was needed."""

    class _EmptyAXCDP:
        async def send(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
            _ = params
            if method == "Page.getFrameTree":
                return {"frameTree": {"frame": {"id": "main", "url": "https://spa.example/"}, "childFrames": []}}
            if method == "DOMSnapshot.captureSnapshot":
                return {
                    "strings": ["main", "DIV", "BUTTON"],
                    "documents": [
                        {
                            "frameId": 0,
                            "nodes": {
                                "parentIndex": [-1, 0],
                                "nodeType": [1, 1],
                                "nodeName": [1, 2],
                                "backendNodeId": [1, 2],
                                "attributes": [[], []],
                            },
                            "layout": {"nodeIndex": [], "styles": [], "bounds": []},
                        },
                    ],
                }
            if method == "Accessibility.getFullAXTree":
                return {"nodes": [{"nodeId": "1", "role": {"value": "RootWebArea"}}]}
            return {}

        async def detach(self) -> None:
            pass

    ctx = SimpleNamespace(new_cdp_session=AsyncMock(return_value=_EmptyAXCDP()))
    page: Any = SimpleNamespace(
        context=ctx,
        frames=[],
        main_frame=None,
        url="https://spa.example/",
        title=AsyncMock(return_value="SPA"),
    )
    assert await capture_cdp_ax_snapshot(page, limit=50, depth=12, interactive_only=True) == "empty"


@pytest.mark.asyncio
async def test_cdp_unavailable_falls_back_cleanly_and_detaches_on_error() -> None:
    """When new_cdp_session is missing or errors, snapshot falls back to DOM walk and detaches cleanly."""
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
    assert await capture_cdp_ax_snapshot(no_cdp_page, limit=50, depth=12, interactive_only=True) == "error"
    tab = BrowserTabState(target_id="t-fb", page=no_cdp_page)
    fallback_snap = await capture_snapshot(tab)
    assert fallback_snap["refCount"] == 1
    assert "AKIAIOSFODNN7EXAMPLE" not in str(fallback_snap["snapshot"])
    assert "secret" not in str(fallback_snap["snapshot"])
    assert REDACTED_VALUE in str(fallback_snap["snapshot"])
    observation = await page_act_schema.capture_observation_snapshot(tab)
    assert observation is not None
    assert observation["snapshotWarning"] == fallback_snap["warning"]
    with pytest.raises(page_act_schema.BrowserRefError, match="Fresh page snapshot") as stale:
        await execute_act(tab, {"kind": "click", "ref": "e999"})
    assert f"Warning: {fallback_snap['warning']}" in str(stale.value)

    detached = False

    class _FailingCDP:
        async def send(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
            _ = params
            if method == "Page.getFrameTree":
                msg = "CDP failed"
                raise RuntimeError(msg)
            return {}

        async def detach(self) -> None:
            nonlocal detached
            detached = True

    failing_ctx = SimpleNamespace(new_cdp_session=AsyncMock(return_value=_FailingCDP()))
    failing_page: Any = SimpleNamespace(context=failing_ctx, url="https://fail.example/")
    assert await capture_cdp_ax_snapshot(failing_page, limit=50, depth=12, interactive_only=True) == "error"
    assert detached is True


async def _stall_frame_tree(method: str) -> None:
    assert method == "Page.getFrameTree"
    await asyncio.sleep(5.0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    ["ax-timeout", "observation", "read", "hidden", "same-process", "oopif-tree-timeout", "oopif-attach-error"],
)
async def test_cdp_iframe_warning_keeps_main_frame_and_warns_only_for_unread_frames(
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    """Warn on a stalled or failed iframe read, but not on read or deliberately excluded frames."""
    slow_ax = case in {"ax-timeout", "observation"}
    oopif = case in {"oopif-tree-timeout", "oopif-attach-error"}
    child_frames = [{"frame": {"id": "child", "url": "https://site.example/child"}, "childFrames": []}]
    clock = MagicMock(return_value=0.0)
    if case == "hidden":
        owner = bds.DomNodeInfo("iframe", "", "", None, False, None, False)
        button = bds.DomNodeInfo("button", "", "", None, True, (0, 0, 50, 20), False)
        monkeypatch.setattr(bas, "time", SimpleNamespace(monotonic=clock))
        monkeypatch.setattr(
            bas,
            "_index_dom_with_owners",
            MagicMock(return_value=({"main": {20: owner, 42: button}}, {}, {"child": ("main", 20)})),
        )

    class _PartialTimeoutCDP:
        async def send(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
            if method == "Page.getFrameTree":
                return {
                    "frameTree": {
                        "frame": {"id": "main", "url": "https://site.example/"},
                        "childFrames": [] if oopif else child_frames,
                    },
                }
            if method == "DOMSnapshot.captureSnapshot":
                return {"documents": [], "strings": []}
            if method == "Accessibility.getFullAXTree":
                fid = (params or {}).get("frameId")
                if fid == "child" and slow_ax:
                    await asyncio.sleep(5.0)
                if case == "hidden" and fid == "main":
                    clock.return_value = 1.0  # The budget expires before the hidden child is considered.
                return {
                    "nodes": [
                        {"nodeId": "1", "role": {"value": "RootWebArea"}, "childIds": ["2"]},
                        {
                            "nodeId": "2",
                            "parentId": "1",
                            "role": {"value": "button"},
                            "name": {"value": "Still Works" if fid == "main" else "Child Button"},
                            "backendDOMNodeId": 42,
                        },
                    ],
                }
            return {}

        async def detach(self) -> None:
            pass

    child_cdp = SimpleNamespace(send=AsyncMock(side_effect=_stall_frame_tree), detach=AsyncMock())
    child_sessions = {
        "same-process": RuntimeError(
            "This frame does not have a separate CDP session, it is a part of the parent frame's session",
        ),
        "oopif-tree-timeout": child_cdp,
        "oopif-attach-error": RuntimeError("Could not attach to target"),
    }
    child = SimpleNamespace()
    attach = AsyncMock(side_effect=[_PartialTimeoutCDP(), child_sessions.get(case)])
    page: Any = SimpleNamespace(
        context=SimpleNamespace(new_cdp_session=attach),
        frames=[child] if case in child_sessions else [],
        main_frame=SimpleNamespace(),
        url="https://site.example/",
        title=AsyncMock(return_value="Site"),
    )

    async def _fast_cdp(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        return await capture_cdp_ax_snapshot(*args, **kwargs, per_frame_timeout_s=0.05, total_timeout_s=0.4)

    monkeypatch.setattr(ps, "capture_cdp_ax_snapshot", _fast_cdp)
    tab = BrowserTabState(target_id="tab-iframes", page=page)
    snapshotter = page_act_schema.capture_observation_snapshot if case == "observation" else capture_snapshot
    try:
        snap = await snapshotter(tab)
    finally:
        await tab.cdp_session.close()
    assert snap is not None
    assert "[e1] button: Still Works" in snap["snapshot"]
    assert ("Child Button" in snap["snapshot"]) == (case in {"read", "same-process"})
    warnings = {key: snap[key] for key in ("warning", "snapshotWarning") if key in snap}
    warning = "Some iframes could not be read and may be missing. A re-read may return them."
    warning_key = "snapshotWarning" if case == "observation" else "warning"
    assert warnings == ({warning_key: warning} if slow_ax or oopif else {})
    assert attach.await_count == (2 if case in child_sessions else 1)
    assert child_cdp.detach.await_count == (1 if case == "oopif-tree-timeout" else 0)


@pytest.mark.asyncio
async def test_cdp_checked_function_call_raises_on_exception_details_and_unmatched_select() -> None:
    """CDP fill and select always check exceptionDetails and reject unmatched options instead of succeeding silently."""

    class _ExceptionCDP:
        def __init__(self, call_response: dict[str, Any]) -> None:
            self._call_response = call_response

        async def send(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
            _ = params
            if method == "DOM.resolveNode":
                return {"object": {"objectId": "obj-1"}}
            if method == "Runtime.callFunctionOn":
                return self._call_response
            return {}

        async def detach(self) -> None:
            pass

    target = ResolvedRef(ref="e1", selector=None, backend_dom_node_id=99, in_shadow_dom=True)

    # 1. JS exception during fill raises RuntimeError
    exc_page: Any = SimpleNamespace(
        context=SimpleNamespace(
            new_cdp_session=AsyncMock(
                return_value=_ExceptionCDP(
                    {"exceptionDetails": {"text": "Uncaught", "exception": {"description": "TypeError: not editable"}}},
                ),
            ),
        ),
    )
    with pytest.raises(RuntimeError, match="TypeError: not editable"):
        await dispatch_fill(exc_page, target, "hello")

    # 2. JS exception during select raises RuntimeError
    with pytest.raises(RuntimeError, match="TypeError: not editable"):
        await dispatch_select(exc_page, target, ["pro"])

    # 3. Unmatched option during select raises ValueError
    unmatched_page: Any = SimpleNamespace(
        context=SimpleNamespace(
            new_cdp_session=AsyncMock(return_value=_ExceptionCDP({"result": {"value": False}})),
        ),
    )
    with pytest.raises(ValueError, match="No matching <option>"):
        await dispatch_select(unmatched_page, target, ["nonexistent"])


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
    assert nodes[11].visible is False
    assert nodes[12].visible is True
    assert nodes[12].raw_value == ""


def test_dom_snapshot_indexes_3000_list_items_in_linear_time_with_lazy_selectors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Index 3,000 <li> items within 0.5s of thread CPU time and build CSS selectors lazily."""
    item_count = 3000
    strings = ["frame-1", "#document", "HTML", "BODY", "UL", "LI", "1", "visible", "block"]
    payload = {
        "strings": strings,
        "documents": [
            {
                "frameId": 0,
                "nodes": {
                    "parentIndex": [-1, 0, 1, 2] + [3] * item_count,
                    "nodeType": [9, 1, 1, 1] + [1] * item_count,
                    "nodeName": [1, 2, 3, 4] + [5] * item_count,
                    "backendNodeId": list(range(1, item_count + 5)),
                    "attributes": [[] for _ in range(item_count + 4)],
                },
                "layout": {
                    "nodeIndex": list(range(1, item_count + 4)),
                    "styles": [[6, 7, 8]] * (item_count + 3),
                    "bounds": [[0, i * 20, 400, 20] for i in range(item_count + 3)],
                },
            },
        ],
    }

    selector_calls = 0
    orig_build = bds._build_dom_selector

    def _counting_build(*args: Any, **kwargs: Any) -> str | None:  # noqa: ANN401
        nonlocal selector_calls
        selector_calls += 1
        return orig_build(*args, **kwargs)

    monkeypatch.setattr(bds, "_build_dom_selector", _counting_build)

    with cpu_budget(0.5):
        by_frame, _ = index_dom_snapshot_documents(payload)
    assert selector_calls == 0

    nodes = by_frame["frame-1"]
    assert len(nodes) == item_count + 4
    assert nodes[5].selector == "html > body > ul > li:nth-of-type(1)"
    assert nodes[1504].selector == "html > body > ul > li:nth-of-type(1500)"
    assert nodes[3004].selector == "html > body > ul > li:nth-of-type(3000)"
    assert selector_calls == 3


@pytest.mark.asyncio
async def test_cdp_snapshot_offloads_cpu_work_to_thread_and_bounds_detach_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """capture_cdp_ax_snapshot runs DOMSnapshot indexing + AX extraction in worker threads and bounds detach()."""
    loop_thread_id = threading.get_ident()
    index_thread_ids: list[int] = []
    extract_thread_ids: list[int] = []
    orig_index = index_dom_snapshot_documents
    orig_extract = extract_ax_elements

    def _wrapped_index(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        index_thread_ids.append(threading.get_ident())
        return orig_index(*args, **kwargs)

    def _wrapped_extract(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        extract_thread_ids.append(threading.get_ident())
        return orig_extract(*args, **kwargs)

    monkeypatch.setattr(bas, "index_dom_snapshot_documents", _wrapped_index)
    monkeypatch.setattr(bas, "extract_ax_elements", _wrapped_extract)
    monkeypatch.setattr("mindroom.browser.cdp_session._CDP_DETACH_TIMEOUT_SECONDS", 0.05)

    class _HangingDetachCDP:
        async def send(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
            _ = params
            if method == "Page.getFrameTree":
                return {"frameTree": {"frame": {"id": "main", "url": "https://site.example/"}, "childFrames": []}}
            if method == "DOMSnapshot.captureSnapshot":
                return {
                    "strings": ["main", "BUTTON", "1", "visible", "block"],
                    "documents": [
                        {
                            "frameId": 0,
                            "nodes": {
                                "parentIndex": [-1],
                                "nodeType": [1],
                                "nodeName": [1],
                                "backendNodeId": [7],
                                "attributes": [[]],
                            },
                            "layout": {
                                "nodeIndex": [0],
                                "styles": [[2, 3, 4]],
                                "bounds": [[0, 0, 80, 30]],
                            },
                        },
                    ],
                }
            if method == "Accessibility.getFullAXTree":
                return {
                    "nodes": [
                        {"nodeId": "1", "role": {"value": "RootWebArea"}, "childIds": ["2"]},
                        {
                            "nodeId": "2",
                            "parentId": "1",
                            "role": {"value": "button"},
                            "name": {"value": "Submit"},
                            "backendDOMNodeId": 7,
                        },
                    ],
                }
            return {}

        async def detach(self) -> None:
            await asyncio.sleep(5.0)

    ctx = SimpleNamespace(new_cdp_session=AsyncMock(return_value=_HangingDetachCDP()))
    page: Any = SimpleNamespace(
        context=ctx,
        frames=[],
        main_frame=None,
        url="https://site.example/",
        title=AsyncMock(return_value="Site"),
    )

    start = time.perf_counter()
    captured = await capture_cdp_ax_snapshot(page, limit=50, depth=12, interactive_only=True)
    elapsed = time.perf_counter() - start

    assert not isinstance(captured, str)
    assert [el.name for el in captured.elements] == ["Submit"]
    assert elapsed < 1.0
    assert index_thread_ids == [tid for tid in index_thread_ids if tid != loop_thread_id]
    assert extract_thread_ids == [tid for tid in extract_thread_ids if tid != loop_thread_id]
    assert len(index_thread_ids) == 1
    assert len(extract_thread_ids) == 1


def test_extract_ax_elements_traverses_preorder_document_order_with_cycle_guard_and_orphan_fallback() -> None:
    """extract_ax_elements follows DFS pre-order via childIds, guards cycles, preserves max_depth, and keeps orphans."""
    ctx = FrameAXContext(
        frame_id="main",
        frame_url="https://shop.example/",
        is_main_frame=True,
        is_oopif=False,
        dom_nodes=None,
        allowed_bids=None,
    )
    # Deliberately arranged in BFS order (shallow footer links appear before deep form controls).
    bfs_nodes: list[dict[str, Any]] = [
        {"nodeId": "root", "role": {"value": "RootWebArea"}, "childIds": ["nav", "deep-1", "footer"]},
        {
            "nodeId": "nav",
            "parentId": "root",
            "role": {"value": "link"},
            "name": {"value": "Home"},
            "backendDOMNodeId": 1,
        },
        {"nodeId": "deep-1", "parentId": "root", "role": {"value": "generic"}, "childIds": ["deep-2"]},
        {
            "nodeId": "footer",
            "parentId": "root",
            "role": {"value": "contentinfo"},
            "childIds": ["f1", "f2", "f3"],
        },
        {"nodeId": "deep-2", "parentId": "deep-1", "role": {"value": "form"}, "childIds": ["email", "order"]},
        {
            "nodeId": "f1",
            "parentId": "footer",
            "role": {"value": "link"},
            "name": {"value": "Footer 1"},
            "backendDOMNodeId": 2,
        },
        {
            "nodeId": "f2",
            "parentId": "footer",
            "role": {"value": "link"},
            "name": {"value": "Footer 2"},
            "backendDOMNodeId": 3,
        },
        {
            "nodeId": "f3",
            "parentId": "footer",
            "role": {"value": "link"},
            "name": {"value": "Footer 3"},
            "backendDOMNodeId": 4,
        },
        {
            "nodeId": "email",
            "parentId": "deep-2",
            "role": {"value": "textbox"},
            "name": {"value": "Email"},
            "backendDOMNodeId": 5,
        },
        {
            "nodeId": "order",
            "parentId": "deep-2",
            "role": {"value": "button"},
            "name": {"value": "Place order"},
            "backendDOMNodeId": 6,
        },
    ]
    ordered = extract_ax_elements(bfs_nodes, ctx, interactive_only=True, max_depth=12, remaining_limit=4)
    assert [el.name for el in ordered] == ["Home", "Email", "Place order", "Footer 1"]

    # Cycles + orphan fallback + deep subtree exceeding max_depth must not leak through orphan pass.
    tricky_nodes: list[dict[str, Any]] = [
        {"nodeId": "root", "role": {"value": "RootWebArea"}, "childIds": ["grp-1", "self-loop", "cyc-entry"]},
        {"nodeId": "grp-1", "parentId": "root", "role": {"value": "group"}, "childIds": ["grp-2"]},
        {"nodeId": "grp-2", "parentId": "grp-1", "role": {"value": "group"}, "childIds": ["too-deep"]},
        {
            "nodeId": "too-deep",
            "parentId": "grp-2",
            "role": {"value": "button"},
            "name": {"value": "Too Deep"},
            "backendDOMNodeId": 10,
        },
        {
            "nodeId": "self-loop",
            "parentId": "root",
            "role": {"value": "button"},
            "name": {"value": "Self Loop"},
            "backendDOMNodeId": 11,
            "childIds": ["self-loop"],
        },
        {
            "nodeId": "cyc-entry",
            "parentId": "root",
            "role": {"value": "button"},
            "name": {"value": "Cycle Entry"},
            "backendDOMNodeId": 12,
            "childIds": ["cyc-back"],
        },
        {
            "nodeId": "cyc-back",
            "parentId": "cyc-entry",
            "role": {"value": "button"},
            "name": {"value": "Cycle Back"},
            "backendDOMNodeId": 13,
            "childIds": ["cyc-entry"],
        },
        {
            "nodeId": "cyc-a",
            "role": {"value": "button"},
            "name": {"value": "Cycle A"},
            "backendDOMNodeId": 14,
            "childIds": ["cyc-b"],
        },
        {
            "nodeId": "cyc-b",
            "role": {"value": "button"},
            "name": {"value": "Cycle B"},
            "backendDOMNodeId": 15,
            "childIds": ["cyc-a"],
        },
        {"role": {"value": "button"}, "name": {"value": "Unkeyed Orphan"}, "backendDOMNodeId": 16},
    ]
    extracted = extract_ax_elements(tricky_nodes, ctx, interactive_only=True, max_depth=2, remaining_limit=20)
    assert [el.name for el in extracted] == [
        "Self Loop",
        "Cycle Entry",
        "Cycle Back",
        "Cycle A",
        "Cycle B",
        "Unkeyed Orphan",
    ]


@pytest.mark.asyncio
async def test_browser_read_forwards_opt_in_diff_and_upload_forwards_resolved_ref(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """browser_read(action='snapshot', diff=True) forwards diff, and BrowserTools._upload forwards ResolvedRef."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={},
    )
    tool = BrowserTools(runtime_paths)
    rows = [{"selector": "#go", "role": "button", "name": "Go", "tag": "button", "type": ""}]
    page: Any = SimpleNamespace(
        evaluate=AsyncMock(return_value=rows),
        title=AsyncMock(return_value="Page"),
        url="https://example.com/",
    )
    tab = BrowserTabState(target_id="tab-1", page=page)
    monkeypatch.setattr(tool, "_running_profile", AsyncMock(return_value=SimpleNamespace(active_target_id=None)))
    monkeypatch.setattr(tool, "_resolve_read_tab", MagicMock(return_value=("tab-1", tab)))

    first = json.loads(await tool.browser_read(action="snapshot"))
    second_default = json.loads(await tool.browser_read(action="snapshot"))
    third_diff = json.loads(await tool.browser_read(action="snapshot", diff=True))
    assert first["diff"] is False
    assert second_default["diff"] is False
    assert "[e1] button: Go" in second_default["snapshot"]
    assert third_diff["diff"] is True
    assert "no changes (1 unchanged)" in third_diff["snapshot"]

    # Host upload resolves Shadow DOM ref via pc.resolve_ref and forwards target=ResolvedRef
    upload_file = tmp_path / "sample.txt"
    upload_file.write_text("payload", encoding="utf-8")
    shadow_target = ResolvedRef(ref="e1", selector=None, backend_dom_node_id=77, in_shadow_dom=True)
    tab.ref_targets["e1"] = shadow_target
    fake_state = SimpleNamespace(tabs={"tab-1": tab}, cleanup_required=False)
    monkeypatch.setattr(tool, "_ensure_profile", AsyncMock(return_value=fake_state))
    monkeypatch.setattr(tool, "_resolve_tab", AsyncMock(return_value=("tab-1", tab)))
    monkeypatch.setattr(
        tool,
        "_resolve_upload_path",
        MagicMock(
            return_value=SimpleNamespace(
                name="sample.txt",
                display_path=str(upload_file),
                open=lambda: upload_file.open("rb"),
            ),
        ),
    )
    attach_mock = AsyncMock()
    monkeypatch.setattr(ps, "attach_staged_upload", attach_mock)

    upload_res = await tool._upload(
        profile_name="mindroom",
        target_id="tab-1",
        paths=[str(upload_file)],
        ref="e1",
        input_ref=None,
        element=None,
        timeout_ms=5000,
    )
    assert upload_res["selector"] == "ref:e1"
    assert attach_mock.await_args is not None
    assert attach_mock.await_args.kwargs["target"] == shadow_target


# ---------------------------------------------------------------------------
# Real Headless Chromium Integration Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio(loop_scope="module")
async def test_chromium_shadow_dom_discovered_and_clicked_and_filled_by_ref(shared_chromium: SharedChromium) -> None:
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
        async with _headless_chromium_page(shared_chromium) as (_, page):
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

            await page_act.execute_act(tab, {"kind": "click", "ref": btn_ref}, on_close=lambda: None)
            await page_act.execute_act(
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


@pytest.mark.asyncio(loop_scope="module")
async def test_chromium_contenteditable_filled_by_ref_in_main_dom_and_shadow_dom(
    shared_chromium: SharedChromium,
) -> None:
    """Real Chromium assigns refs to <div contenteditable='true'> itself (not StaticText) and fills it cleanly."""
    server = _LocalHtmlServer(
        {
            "/": """<!doctype html>
            <html><head><title>ContentEditable</title></head><body>
              <div id="main-editor" contenteditable="true" aria-label="Main Editor">Old main text</div>
              <div id="sh-host"></div>
              <script>
                const root = document.getElementById("sh-host").attachShadow({ mode: "open" });
                root.innerHTML = `<div id="sh-editor" contenteditable="true" aria-label="Shadow Editor">Old shadow text</div>`;
              </script>
            </body></html>""",
        },
    )
    try:
        async with _headless_chromium_page(shared_chromium) as (_, page):
            await page.goto(f"http://127.0.0.1:{server.port}/", wait_until="networkidle")
            tab = BrowserTabState(target_id="tab-ce", page=page)
            snap = await capture_snapshot(tab, snapshot_format="ai")
            text = str(snap["snapshot"])

            assert "textbox: Main Editor" in text
            assert "textbox: Shadow Editor" in text
            assert "StaticText" not in text

            main_ref = next(ref for ref in tab.ref_targets if f"[{ref}] textbox: Main Editor" in text)
            shadow_ref = next(
                ref
                for ref, target in tab.ref_targets.items()
                if target.in_shadow_dom and f"[{ref}] textbox: Shadow Editor" in text
            )

            await page_act.execute_act(
                tab,
                {"kind": "fill", "fields": [{"ref": main_ref, "value": "Updated main content"}]},
                on_close=lambda: None,
            )
            await page_act.execute_act(
                tab,
                {"kind": "fill", "fields": [{"ref": shadow_ref, "value": "Updated shadow content"}]},
                on_close=lambda: None,
            )

            assert (
                await page.evaluate("() => document.getElementById('main-editor').textContent")
                == "Updated main content"
            )
            assert (
                await page.evaluate(
                    "() => document.getElementById('sh-host').shadowRoot.getElementById('sh-editor').textContent",
                )
                == "Updated shadow content"
            )
    finally:
        server.close()


@pytest.mark.asyncio(loop_scope="module")
async def test_chromium_same_origin_cross_origin_and_nested_oopif_iframes(shared_chromium: SharedChromium) -> None:
    """Real Chromium discovers and clicks elements in same-origin, cross-origin, and nested OOPIF iframes."""
    server_b = _LocalHtmlServer(
        {
            "/cross": """<!doctype html>
            <html><body style="margin:10px">
              <button id="xbtn" onclick="window.__clicked=(window.__clicked||0)+1">Cross Origin Button</button>
              <input id="xin" type="text" aria-label="Cross Input" value="" />
            </body></html>""",
            "/deep": """<!doctype html>
            <html><body style="margin:10px">
              <button id="deep-btn" onclick="window.__deepClicked=(window.__deepClicked||0)+1">Deep Nested Button</button>
            </body></html>""",
        },
    )
    server_a = _LocalHtmlServer(
        {
            "/same": """<!doctype html>
            <html><body>
              <button id="sbtn" onclick="window.__sameClicked=(window.__sameClicked||0)+1">Same Origin Button</button>
            </body></html>""",
            "/outer": f"""<!doctype html>
            <html><body style="margin:40px">
              <iframe src="http://localhost:{server_b.port}/deep" width="240" height="80" style="border:0"></iframe>
            </body></html>""",
            "/": f"""<!doctype html>
            <html><head><title>Iframe Host</title></head><body style="margin:60px">
              <button id="main-btn">Main Frame Button</button>
              <iframe src="/same" width="300" height="80" style="border:0"></iframe>
              <iframe src="http://localhost:{server_b.port}/cross" width="300" height="80" style="border:0"></iframe>
              <iframe src="/outer" width="360" height="180" style="border:0"></iframe>
            </body></html>""",
        },
    )
    try:
        async with _headless_chromium_page(shared_chromium) as (_, page):
            await page.goto(f"http://127.0.0.1:{server_a.port}/", wait_until="networkidle")
            tab = BrowserTabState(target_id="tab-iframes", page=page)
            snap = await capture_snapshot(tab, snapshot_format="ai")
            text = str(snap["snapshot"])

            assert "Main Frame Button" in text
            assert "Same Origin Button" in text
            assert "Cross Origin Button" in text
            assert "Deep Nested Button" in text
            assert "warning" not in snap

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
            deep_btn_ref = next(
                ref
                for ref, target in tab.ref_targets.items()
                if target.is_oopif and f"[{ref}] button: Deep Nested Button" in text
            )

            await page_act.execute_act(tab, {"kind": "click", "ref": same_ref}, on_close=lambda: None)
            await page_act.execute_act(tab, {"kind": "click", "ref": oopif_btn_ref}, on_close=lambda: None)
            await page_act.execute_act(
                tab,
                {"kind": "type", "ref": oopif_in_ref, "text": "cross-site-ok"},
                on_close=lambda: None,
            )
            await page_act.execute_act(tab, {"kind": "click", "ref": deep_btn_ref}, on_close=lambda: None)

            same_frame = next(f for f in page.frames if "/same" in f.url)
            cross_frame = next(f for f in page.frames if "/cross" in f.url)
            deep_frame = next(f for f in page.frames if "/deep" in f.url)
            assert await same_frame.evaluate("() => window.__sameClicked") == 1
            assert await cross_frame.evaluate("() => window.__clicked") == 1
            assert await cross_frame.evaluate("() => document.getElementById('xin').value") == "cross-site-ok"
            assert await deep_frame.evaluate("() => window.__deepClicked") == 1
    finally:
        server_a.close()
        server_b.close()


@pytest.mark.asyncio(loop_scope="module")
@pytest.mark.parametrize("dom_fallback", [False, True])
@pytest.mark.parametrize(
    ("secret", "visible_chars"),
    [("sk-live-1234567890abcdef1234", 10), ("4532015112830366 12/29", 16)],
)
async def test_chromium_snapshot_redacts_names_at_clip_boundary(
    shared_chromium: SharedChromium,
    monkeypatch: pytest.MonkeyPatch,
    dom_fallback: bool,
    secret: str,
    visible_chars: int,
) -> None:
    """Check both a secret split by clipping and a card exposed only after clipping."""
    if dom_fallback:
        monkeypatch.setattr("mindroom.browser.page_snapshot.capture_cdp_ax_snapshot", AsyncMock(return_value="timeout"))
    prefix = "x" * (_MAX_SNAPSHOT_NAME_CHARS - visible_chars - 1) + " "
    label = prefix + secret
    async with _headless_chromium_page(shared_chromium) as (_, page):
        await page.set_content(f'<button aria-label="{label}">Go</button>')
        result = await capture_snapshot(BrowserTabState(target_id="tab-label", page=page), snapshot_format="aria")
    button = next(el for el in result["elements"] if el["role"] == "button")
    assert button["name"] == prefix + REDACTED_VALUE


@pytest.mark.asyncio(loop_scope="module")
async def test_chromium_password_otp_and_secret_redaction_in_snapshot(shared_chromium: SharedChromium) -> None:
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
        async with _headless_chromium_page(shared_chromium) as (_, page):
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


@pytest.mark.asyncio(loop_scope="module")
async def test_chromium_opt_in_incremental_diff_and_navigation_reset(shared_chromium: SharedChromium) -> None:
    """Real Chromium returns full snapshots by default, compact deltas with diff=True, and full snapshot on navigation."""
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
        async with _headless_chromium_page(shared_chromium) as (_, page):
            await page.goto(f"http://127.0.0.1:{server.port}/page1", wait_until="networkidle")
            tab = BrowserTabState(target_id="tab-diff", page=page)

            # 1. First snapshot -> full
            s1 = await capture_snapshot(tab)
            assert s1["diff"] is False
            assert s1["revision"] == 1
            assert s1["refCount"] == 11

            # 2. Default repeated call (diff=False) -> still full element list
            s2_full = await capture_snapshot(tab)
            assert s2_full["diff"] is False
            assert s2_full["revision"] == 2
            assert "Action Button 1" in str(s2_full["snapshot"])

            # 3. Opt-in diff=True on unchanged DOM -> compact delta with full-list hint
            s3 = await capture_snapshot(tab, diff=True)
            assert s3["diff"] is True
            assert s3["revision"] == 3
            assert s3["refCount"] == 11
            assert "no changes (11 unchanged)" in str(s3["snapshot"])
            assert "Pass diff=false for full element list." in str(s3["snapshot"])
            assert len(str(s3["snapshot"])) < len(str(s1["snapshot"]))

            # 4. Minor DOM change with diff=True -> compact delta referencing only the new button
            await page.evaluate(
                "() => { const b = document.createElement('button'); b.id = 'added'; b.textContent = 'Brand New'; document.getElementById('extra').appendChild(b); }",
            )
            s4 = await capture_snapshot(tab, diff=True)
            assert s4["diff"] is True
            assert s4["revision"] == 4
            assert s4["refCount"] == 12
            assert "+ [e12] button: Brand New" in str(s4["snapshot"])
            assert "11 unchanged" in str(s4["snapshot"])
            assert len(str(s4["snapshot"])) < len(str(s1["snapshot"]))

            # 5. navigate_tab resets snapshot_baseline even when navigating to the same URL -> full snapshot even with diff=True
            await pc.navigate_tab(tab, f"http://127.0.0.1:{server.port}/page1", settle_ms=0)
            assert tab.snapshot_baseline is None
            s5 = await capture_snapshot(tab, diff=True)
            assert s5["diff"] is False
            assert s5["revision"] == 1
            assert "Action Button 1" in str(s5["snapshot"])

            # 6. Navigate to /page2 with diff=True -> automatic full snapshot reset
            await page.goto(f"http://127.0.0.1:{server.port}/page2", wait_until="networkidle")
            s6 = await capture_snapshot(tab, diff=True)
            assert s6["diff"] is False
            assert s6["revision"] == 2
            assert s6["refCount"] == 1
            assert "Arrived On Page Two" in str(s6["snapshot"])
    finally:
        server.close()


@pytest.mark.asyncio(loop_scope="module")
async def test_chromium_shadow_select_evaluate_screenshot_selector_and_non_interactive(
    shared_chromium: SharedChromium,
) -> None:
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
        async with _headless_chromium_page(shared_chromium) as (_, page):
            await page.goto(f"http://127.0.0.1:{server.port}/", wait_until="networkidle")
            tab = BrowserTabState(target_id="tab-ext", page=page)

            full_content = await capture_snapshot(tab, interactive=False)
            assert "Welcome Heading" in str(full_content["snapshot"])

            scoped = await capture_snapshot(tab, selector="#scoped")
            assert "Scoped Button" in str(scoped["snapshot"])
            assert "Outside Button" not in str(scoped["snapshot"])

            snap = await capture_snapshot(tab)
            text = str(snap["snapshot"])
            select_ref = next(
                ref
                for ref, target in tab.ref_targets.items()
                if target.in_shadow_dom and "Shadow Plan" in text and f"[{ref}]" in text
            )
            await page_act.execute_act(
                tab,
                {"kind": "select", "ref": select_ref, "values": ["pro"]},
                on_close=lambda: None,
            )
            _, eval_extra = await page_act.execute_act(
                tab,
                {"kind": "evaluate", "ref": select_ref, "fn": "el => el.value"},
                on_close=lambda: None,
            )
            assert eval_extra["result"] == "pro"

            png_bytes, img_type, display = await ps.capture_screenshot(tab, ref=select_ref, image_type="png")
            assert img_type == "png"
            assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
            assert display == f"ref:{select_ref}"
    finally:
        server.close()


@pytest.mark.asyncio(loop_scope="module")
async def test_chromium_deep_top_form_preserved_before_250_shallow_footer_links_at_default_limit(
    shared_chromium: SharedChromium,
) -> None:
    """Real Chromium emits a 6-level-deep top form ahead of 250 shallow footer links under the default limit=200."""
    footer_links = "\n".join(f'<a href="#footer-{i}">Footer Link {i}</a>' for i in range(1, 251))
    server = _LocalHtmlServer(
        {
            "/": f"""<!doctype html>
            <html><head><title>Checkout Order</title></head><body>
              <nav aria-label="Primary"><a href="#home">Home</a></nav>
              <main>
                <div><div><div><div><div>
                  <form aria-label="Checkout">
                    <input id="f1" type="text" aria-label="Full Name" />
                    <input id="f2" type="email" aria-label="Email Address" />
                    <input id="f3" type="text" aria-label="Street Address" />
                    <input id="f4" type="text" aria-label="City" />
                    <input id="f5" type="text" aria-label="Postal Code" />
                    <button id="place-order" type="submit">Place order</button>
                  </form>
                </div></div></div></div></div>
              </main>
              <footer>{footer_links}</footer>
            </body></html>""",
        },
    )
    try:
        async with _headless_chromium_page(shared_chromium) as (_, page):
            await page.goto(f"http://127.0.0.1:{server.port}/", wait_until="networkidle")
            tab = BrowserTabState(target_id="tab-order", page=page)

            snap = await capture_snapshot(tab, snapshot_format="ai")
            text = str(snap["snapshot"])

            assert snap["refCount"] == 200
            expected_labels = [
                "Home",
                "Full Name",
                "Email Address",
                "Street Address",
                "City",
                "Postal Code",
                "Place order",
                "Footer Link 1",
            ]
            for label in expected_labels:
                assert label in text, f"Expected {label!r} in default limit=200 snapshot"

            positions = [text.index(label) for label in expected_labels]
            assert positions == sorted(positions)
    finally:
        server.close()


def test_dom_snapshot_is_oopif_flag_disables_main_doc_selectors_even_at_zero_offset() -> None:
    """Explicit is_oopif=True prevents main-document CSS selector generation even when base_offset is (0, 0)."""
    payload: dict[str, Any] = {
        "strings": ["oopif-1", "BUTTON", "id", "save-btn", "1", "visible", "block"],
        "documents": [
            {
                "frameId": 0,
                "nodes": {
                    "parentIndex": [-1],
                    "nodeType": [1],
                    "nodeName": [1],
                    "backendNodeId": [99],
                    "attributes": [[2, 3]],
                },
                "layout": {
                    "nodeIndex": [0],
                    "styles": [[4, 5, 6]],
                    "bounds": [[0, 0, 80, 30]],
                },
            },
        ],
    }
    main_frames, _ = index_dom_snapshot_documents(payload, base_offset=(0.0, 0.0), is_oopif=False)
    oopif_frames, _ = index_dom_snapshot_documents(payload, base_offset=(0.0, 0.0), is_oopif=True)

    assert main_frames["oopif-1"][99].selector == "#save-btn"
    assert oopif_frames["oopif-1"][99].selector is None


@pytest.mark.asyncio
async def test_large_dom_snapshot_exceeding_node_cap_skips_indexing_and_ax_tree(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When DOMSnapshot reports more than _MAX_CDP_AX_DOM_NODES nodes, skip indexing and getFullAXTree."""
    called_methods: list[str] = []
    index_called = False
    orig_index = index_dom_snapshot_documents

    def _spy_index(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        nonlocal index_called
        index_called = True
        return orig_index(*args, **kwargs)

    monkeypatch.setattr(bas, "index_dom_snapshot_documents", _spy_index)
    node_count = bas._MAX_CDP_AX_DOM_NODES + 1

    class _LargeDOMSnapshotCDP:
        async def send(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
            _ = params
            called_methods.append(method)
            if method == "Page.getFrameTree":
                return {"frameTree": {"frame": {"id": "main", "url": "https://huge.example/"}, "childFrames": []}}
            if method == "DOMSnapshot.captureSnapshot":
                return {
                    "strings": ["main", "DIV"],
                    "documents": [{"frameId": 0, "nodes": {"nodeName": [1] * node_count}}],
                }
            if method == "Accessibility.getFullAXTree":
                msg = "Accessibility.getFullAXTree must not be called for oversized DOMs"
                raise AssertionError(msg)
            return {}

        async def detach(self) -> None:
            pass

    ctx = SimpleNamespace(new_cdp_session=AsyncMock(return_value=_LargeDOMSnapshotCDP()))
    page: Any = SimpleNamespace(
        context=ctx,
        frames=[],
        main_frame=None,
        url="https://huge.example/",
        title=AsyncMock(return_value="Huge"),
    )

    result = await capture_cdp_ax_snapshot(page, limit=200, depth=12, interactive_only=True)
    assert result == "size limit"
    assert "DOMSnapshot.captureSnapshot" in called_methods
    assert "Accessibility.getFullAXTree" not in called_methods
    assert index_called is False


@pytest.mark.asyncio
async def test_ax_timeout_detaches_cdp_session_asynchronously_without_stalling_fallback() -> None:
    """If Accessibility.getFullAXTree times out, a stalled detach() does not block fallback for 2s."""

    class _StalledDetachOnTimeoutCDP:
        async def send(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
            _ = params
            if method == "Page.getFrameTree":
                return {"frameTree": {"frame": {"id": "main", "url": "https://slow.example/"}, "childFrames": []}}
            if method == "DOMSnapshot.captureSnapshot":
                return {"documents": [], "strings": []}
            if method == "Accessibility.getFullAXTree":
                await asyncio.sleep(5.0)
            return {}

        async def detach(self) -> None:
            await asyncio.sleep(5.0)

    ctx = SimpleNamespace(new_cdp_session=AsyncMock(return_value=_StalledDetachOnTimeoutCDP()))
    page: Any = SimpleNamespace(
        context=ctx,
        frames=[],
        main_frame=None,
        url="https://slow.example/",
        title=AsyncMock(return_value="Slow"),
    )

    start = time.perf_counter()
    result = await capture_cdp_ax_snapshot(
        page,
        limit=50,
        depth=12,
        interactive_only=True,
        main_frame_timeout_s=0.05,
        per_frame_timeout_s=0.05,
        total_timeout_s=0.1,
    )
    elapsed = time.perf_counter() - start

    assert result == "timeout"
    assert elapsed < 0.8


@pytest.mark.asyncio
async def test_untargetable_ref_skipped_when_interactive_and_rejected_cleanly_by_act_and_screenshot() -> None:
    """Interactive AX nodes without backendDOMNodeId are skipped, and untargetable refs raise clean errors."""
    ctx = FrameAXContext(
        frame_id="main",
        frame_url="https://app.example/",
        is_main_frame=True,
        is_oopif=False,
        dom_nodes=None,
        allowed_bids=None,
    )
    ax_nodes: list[dict[str, Any]] = [
        {"nodeId": "1", "role": {"value": "RootWebArea"}, "childIds": ["2", "3", "4"]},
        {"nodeId": "2", "parentId": "1", "role": {"value": "button"}, "name": {"value": "Ghost Button"}},
        {
            "nodeId": "3",
            "parentId": "1",
            "role": {"value": "button"},
            "name": {"value": "Real Button"},
            "backendDOMNodeId": 42,
        },
        {"nodeId": "4", "parentId": "1", "role": {"value": "StaticText"}, "name": {"value": "Read Only Copy"}},
    ]

    interactive = extract_ax_elements(ax_nodes, ctx, interactive_only=True, max_depth=12, remaining_limit=20)
    assert [el.name for el in interactive] == ["Real Button"]

    all_elements = extract_ax_elements(ax_nodes, ctx, interactive_only=False, max_depth=12, remaining_limit=20)
    assert [el.name for el in all_elements] == ["Real Button", "Read Only Copy"]

    tab = BrowserTabState(target_id="tab-untargetable", page=MagicMock())
    tab.ref_targets["e9"] = ResolvedRef(ref="e9", selector=None, backend_dom_node_id=None)

    for request in (
        {"kind": "click", "ref": "e9"},
        {"kind": "hover", "ref": "e9"},
        {"kind": "type", "ref": "e9", "text": "hi"},
        {"kind": "drag", "startRef": "e9", "endRef": "#dst"},
        {"kind": "select", "ref": "e9", "values": ["a"]},
        {"kind": "fill", "fields": [{"ref": "e9", "value": "v"}]},
        {"kind": "evaluate", "ref": "e9", "fn": "el => el.tagName"},
    ):
        with pytest.raises(ValueError, match="not targetable"):
            page_act_schema.validate_act_request(tab, request)

    with pytest.raises(ValueError, match="not targetable"):
        await ps.capture_screenshot(tab, ref="e9")

    host: Any = SimpleNamespace(
        require_bound_tab=AsyncMock(return_value=("tab-untargetable", tab)),
    )
    with pytest.raises(PlaywrightBrowserError, match="not targetable"):
        await ACTION_HANDLERS["act"](host, {"request": {"kind": "click", "ref": "e9"}})


@pytest.mark.asyncio
async def test_chromium_below_fold_bordered_padded_cross_origin_iframe_first_click() -> None:
    """Real Chromium (--site-per-process) hits a below-the-fold bordered+padded OOPIF button on the very first click."""
    server_b = _LocalHtmlServer(
        {
            "/cross": """<!doctype html>
            <html><body style="margin:0;padding:0;background:white">
              <button
                id="below-btn"
                style="width:24px;height:24px;padding:0;border:0;display:block;background:rgb(0,255,0)"
                aria-label="Below Fold Cross Button"
                onclick="window.__clicked=(window.__clicked||0)+1"
                onmouseenter="window.__hovered=(window.__hovered||0)+1"
              ></button>
            </body></html>""",
        },
    )
    server_a = _LocalHtmlServer(
        {
            "/": f"""<!doctype html>
            <html><head><title>Below Fold OOPIF</title></head><body style="margin:0;padding:0">
              <iframe
                id="cross-frame"
                src="http://localhost:{server_b.port}/cross"
                style="margin-top:1600px;margin-left:40px;border:12px solid #222;padding:10px;width:240px;height:100px;display:block;box-sizing:content-box"
              ></iframe>
            </body></html>""",
        },
    )
    try:
        async with (
            AsyncExitStack() as isolated,
            _headless_chromium_page(SharedChromium(isolated), extra_args=("--site-per-process",)) as (_, page),
        ):
            await page.goto(f"http://127.0.0.1:{server_a.port}/", wait_until="networkidle")
            tab = BrowserTabState(target_id="tab-below-oopif", page=page)
            snap = await capture_snapshot(tab, snapshot_format="ai")
            text = str(snap["snapshot"])

            assert "Below Fold Cross Button" in text
            below_ref = next(
                ref
                for ref, target in tab.ref_targets.items()
                if target.is_oopif and f"[{ref}] button: Below Fold Cross Button" in text
            )
            cross_frame = next(f for f in page.frames if "/cross" in f.url)

            # Confirm page is still at top before the very first act click.
            assert await page.evaluate("() => window.scrollY") == 0

            await page_act.execute_act(tab, {"kind": "click", "ref": below_ref}, on_close=lambda: None)
            assert await cross_frame.evaluate("() => window.__clicked") == 1

            # Reset scroll to top and verify hover + element screenshot also scroll and hit content-box origin.
            await page.evaluate("() => window.scrollTo(0, 0)")
            await page.mouse.move(0, 0)
            await page_act.execute_act(tab, {"kind": "hover", "ref": below_ref}, on_close=lambda: None)
            assert (await cross_frame.evaluate("() => window.__hovered || 0")) >= 1

            await page.evaluate("() => window.scrollTo(0, 0)")
            png_bytes, img_type, display = await ps.capture_screenshot(tab, ref=below_ref, image_type="png")
            assert img_type == "png"
            assert display == f"ref:{below_ref}"
            assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
            with Image.open(io.BytesIO(png_bytes)) as img:
                rgb = img.convert("RGB")
                assert rgb.size == (24, 24)
                assert rgb.getpixel((12, 12)) == (0, 255, 0)
    finally:
        server_a.close()
        server_b.close()


@pytest.mark.asyncio(loop_scope="module")
async def test_chromium_dom_fallback_redacts_card_after_long_bearer_token(
    shared_chromium: SharedChromium,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Removing a long token must not reveal a partial card introduced by a transfer cap."""
    monkeypatch.setattr("mindroom.browser.page_snapshot.capture_cdp_ax_snapshot", AsyncMock(return_value="timeout"))
    label = f"Bearer {'x' * 260} 4532015112830366"
    async with _headless_chromium_page(shared_chromium) as (_, page):
        await page.set_content(f"<button>{label}</button>")
        result = await capture_snapshot(BrowserTabState(target_id="tab-label", page=page), snapshot_format="aria")
    button = next(el for el in result["elements"] if el["role"] == "button")
    assert button["name"] == f"Bearer {REDACTED_VALUE} {REDACTED_VALUE}"


@pytest.mark.asyncio(loop_scope="module")
async def test_chromium_dom_fallback_selectors_and_depth(shared_chromium: SharedChromium) -> None:
    """The JS fallback preserves selectors and depth, including through non-HTML ancestors."""
    async with _headless_chromium_page(shared_chromium) as (_, page):
        await page.set_content(
            """<section id="panel:actions">
              <button>First</button><span></span><button>Second</button>
              <div><div><button>At depth 3</button><div><button>Too deep</button></div></div></div>
              <svg width="200" height="40">
                <foreignObject id="embedded" width="200" height="40"><button>Inside SVG</button></foreignObject>
              </svg>
            </section>""",
        )
        rows = await page.evaluate(
            bds.SNAPSHOT_JS,
            {"selector": r"#panel\:actions", "depth": 3, "interactiveOnly": True},
        )
        assert [(row["name"], row["selector"]) for row in rows] == [
            ("First", r"#panel\:actions > button:nth-of-type(1)"),
            ("Second", r"#panel\:actions > button:nth-of-type(2)"),
            ("At depth 3", r"#panel\:actions > div > div > button"),
            ("Inside SVG", "#embedded > button"),
        ]


@pytest.mark.asyncio(loop_scope="module")
async def test_chromium_large_5000_row_page_skips_get_full_ax_tree_and_completes_fast(
    shared_chromium: SharedChromium,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify the large-page CDP fast path and guard against catastrophic slowdowns."""
    rows_html = "\n".join(
        f'<tr><td>{i}</td><td><span>Item {i}</span></td><td><a href="#item-{i}">View {i}</a></td>'
        f"<td><button>Edit {i}</button></td><td><span>Active</span></td></tr>"
        for i in range(1, 5001)
    )
    server = _LocalHtmlServer(
        {
            "/": f"<!doctype html><html><head><title>Large Table</title></head>"
            f"<body><table><tbody>{rows_html}</tbody></table></body></html>",
        },
    )
    try:
        async with _headless_chromium_page(shared_chromium) as (context, page):
            await page.goto(f"http://127.0.0.1:{server.port}/", wait_until="load")
            tab = BrowserTabState(target_id="tab-5k", page=page)

            cdp_methods: list[str] = []
            orig_new_cdp = context.new_cdp_session

            def _make_spy_session_factory(
                factory: Any,  # noqa: ANN401
                recorded: list[str],
            ) -> Any:  # noqa: ANN401
                async def _spy_new_cdp_session(target_obj: Any) -> Any:  # noqa: ANN401
                    session = await factory(target_obj)
                    orig_send = session.send

                    async def _spy_send(method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
                        recorded.append(method)
                        return await (orig_send(method, params) if params is not None else orig_send(method))

                    monkeypatch.setattr(session, "send", _spy_send)
                    return session

                return _spy_new_cdp_session

            monkeypatch.setattr(context, "new_cdp_session", _make_spy_session_factory(orig_new_cdp, cdp_methods))

            start = time.perf_counter()
            snap = await capture_snapshot(tab, snapshot_format="ai")
            elapsed = time.perf_counter() - start

            # CDP calls prove the fast path; leave timing headroom for contended xdist runners
            # and fail only on catastrophic slowdowns.
            assert "Runtime.evaluate" in cdp_methods
            assert "Accessibility.enable" not in cdp_methods
            assert "DOMSnapshot.captureSnapshot" not in cdp_methods
            assert "Accessibility.getFullAXTree" not in cdp_methods
            assert elapsed < 10.0, f"5,000-row snapshot took {elapsed:.3f}s (expected < 10.0s)"
            assert snap["refCount"] == 200
            assert tab.refs["e1"] == "html > body > table > tbody > tr:nth-of-type(1) > td:nth-of-type(3) > a"
            assert tab.refs["e200"] == "html > body > table > tbody > tr:nth-of-type(100) > td:nth-of-type(4) > button"
            text = str(snap["snapshot"])
            assert "View 1" in text
            assert "Edit 1" in text
    finally:
        server.close()


def _make_fake_warm_cdp_factory(
    *,
    created_sessions: list[Any],
    sent_calls: list[tuple[int, str, dict[str, Any] | None]],
    detached_ids: list[int],
    fail_next_send: list[bool],
    dom_node_count: list[int],
) -> Any:  # noqa: ANN401
    static_responses: dict[str, dict[str, Any]] = {
        "Accessibility.enable": {},
        "Page.getFrameTree": {
            "frameTree": {"frame": {"id": "main", "url": "https://warm.example/"}, "childFrames": []},
        },
        "DOM.describeNode": {"node": {"backendNodeId": 1}},
        "Runtime.callFunctionOn": {"result": {"value": "eval-result"}},
        "DOMSnapshot.captureSnapshot": {
            "documents": [
                {
                    "documentURL": 0,
                    "frameId": 8,
                    "nodes": {
                        "parentIndex": [-1, 0],
                        "nodeName": [1, 2],
                        "backendNodeId": [1, 42],
                        "attributes": [[], [3, 4]],
                    },
                    "layout": {"nodeIndex": [1], "styles": [[5, 6, 7]], "bounds": [[10, 10, 80, 30]]},
                },
            ],
            "strings": ["https://warm.example/", "#document", "BUTTON", "id", "go", "1", "visible", "block", "main"],
        },
        "Accessibility.getFullAXTree": {
            "nodes": [
                {"nodeId": "1", "role": {"value": "RootWebArea"}, "name": {"value": "Warm"}, "childIds": ["2"]},
                {"nodeId": "2", "backendDOMNodeId": 42, "role": {"value": "button"}, "name": {"value": "Go"}},
            ],
        },
    }

    class _FakeWarmCDP:
        def __init__(self, idx: int) -> None:
            self.idx = idx
            self.listeners: dict[str, list[Any]] = {}

        def on(self, event: str, cb: Any) -> None:  # noqa: ANN401
            self.listeners.setdefault(event, []).append(cb)

        async def send(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
            sent_calls.append((self.idx, method, params))
            if fail_next_send[0]:
                fail_next_send[0] = False
                msg = "Session closed"
                raise RuntimeError(msg)
            if method == "Runtime.evaluate":
                expr = str((params or {}).get("expression", ""))
                return (
                    {"result": {"objectId": f"sel-obj-{self.idx}"}}
                    if "querySelector" in expr
                    else {"result": {"value": dom_node_count[0]}}
                )
            if method == "DOM.resolveNode":
                return {"object": {"objectId": f"node-obj-{self.idx}"}}
            return static_responses.get(method, {})

        async def detach(self) -> None:
            detached_ids.append(self.idx)

    async def _new_cdp_session(_page: Any) -> _FakeWarmCDP:  # noqa: ANN401
        session = _FakeWarmCDP(len(created_sessions) + 1)
        created_sessions.append(session)
        return session

    return _new_cdp_session


def _make_fake_warm_page(new_cdp: Any) -> Any:  # noqa: ANN401
    # Playwright Page handles are hashable by identity, unlike SimpleNamespace.
    return MagicMock(
        context=SimpleNamespace(new_cdp_session=new_cdp),
        evaluate=AsyncMock(return_value=[]),
        title=AsyncMock(return_value="Warm"),
        url="https://warm.example/",
        frames=[],
        is_closed=lambda: False,
        on=lambda *_args, **_kwargs: None,
    )


@pytest.mark.asyncio
async def test_warm_cdp_session_reuses_recovers_releases_objects_and_cleans_up() -> None:
    """WarmCDPSession reuses one session without Accessibility.enable, recovers on read detach, and cleans up."""
    from mindroom.browser.cdp_targeting import cdp_evaluate  # noqa: PLC0415

    created_sessions: list[Any] = []
    sent_calls: list[tuple[int, str, dict[str, Any] | None]] = []
    detached_ids: list[int] = []
    fail_next_send = [False]
    dom_node_count = [20_000]  # Within raised 40_000 threshold

    new_cdp = _make_fake_warm_cdp_factory(
        created_sessions=created_sessions,
        sent_calls=sent_calls,
        detached_ids=detached_ids,
        fail_next_send=fail_next_send,
        dom_node_count=dom_node_count,
    )
    page = _make_fake_warm_page(new_cdp)
    registry = pc.BrowserTabRegistry()
    tid = registry.register(page, attach_dialog_handler=False)
    tab = registry.tabs[tid]

    # 1. Two snapshots (including selector objectId) + cdp_evaluate reuse ONE CDP session and NEVER call Accessibility.enable.
    snap1 = await capture_snapshot(tab, selector="#root")
    snap2 = await capture_snapshot(tab, selector="#root", diff=True)
    eval_val = await cdp_evaluate(
        page,
        ResolvedRef(ref="e1", selector="#go", backend_dom_node_id=42),
        "el => el.id",
        warm_cdp=tab.cdp_session,
    )
    assert snap1["refCount"] == 1
    assert "warning" not in snap1
    assert snap2["diff"] is True
    assert eval_val == "eval-result"
    assert len(created_sessions) == 1

    methods = [method for _, method, _ in sent_calls]
    assert "Accessibility.enable" not in methods
    assert not any(m in methods for m in ("DOM.disable", "Page.disable", "Network.disable", "Runtime.disable"))
    dom_snap_params = [params for _, method, params in sent_calls if method == "DOMSnapshot.captureSnapshot"]
    assert dom_snap_params
    assert all("includeDOMRects" not in (p or {}) and "includePaintOrder" not in (p or {}) for p in dom_snap_params)
    released = [(params or {}).get("objectId") for _, method, params in sent_calls if method == "Runtime.releaseObject"]
    assert released.count("sel-obj-1") == 2
    assert "node-obj-1" in released

    # 2. Stale/detached session error on read-only snapshot invalidates and transparently retries with a fresh session.
    fail_next_send[0] = True
    snap3 = await capture_snapshot(tab)
    assert snap3["refCount"] == 1
    assert len(created_sessions) == 2
    assert 1 in detached_ids

    # 3. Oversized DOM (> 40_000 nodes) falls back cleanly and remove_tab permanently closes WarmCDPSession.
    await tab.cdp_session.invalidate(fast=True)
    dom_node_count[0] = 45_000
    snap_over = await capture_snapshot(tab)
    assert snap_over["refCount"] == 0
    assert "Accessibility.enable" not in [method for _, method, _ in sent_calls]
    registry.remove(tid)
    await asyncio.sleep(0.02)
    assert len(created_sessions) in detached_ids
    assert tab.cdp_session._session is None
    assert tab.cdp_session._closed is True
    with pytest.raises(RuntimeError, match="Warm CDP session is closed"):
        await tab.cdp_session.acquire(timeout_s=1.0)


@pytest.mark.asyncio
async def test_warm_cdp_skips_retry_for_side_effects_and_releases_thrown_exception_objects() -> None:
    """Side-effecting CDP calls never auto-retry on detach, navigation errors are not detach errors, and thrown error objects are released."""
    from mindroom.browser.cdp_session import is_session_detach_error  # noqa: PLC0415
    from mindroom.browser.cdp_targeting import cdp_evaluate, cdp_set_input_files, dispatch_click  # noqa: PLC0415

    assert is_session_detach_error(RuntimeError("Session closed")) is True
    assert is_session_detach_error(RuntimeError("Inspected target navigated or closed")) is False

    created_sessions: list[Any] = []
    sent_calls: list[tuple[int, str, dict[str, Any] | None]] = []
    detached_ids: list[int] = []
    fail_next_send = [False]
    new_cdp = _make_fake_warm_cdp_factory(
        created_sessions=created_sessions,
        sent_calls=sent_calls,
        detached_ids=detached_ids,
        fail_next_send=fail_next_send,
        dom_node_count=[100],
    )
    page = _make_fake_warm_page(new_cdp)
    tab = BrowserTabState(target_id="tab-side-effects", page=page)
    target = ResolvedRef(ref="e1", selector="#go", backend_dom_node_id=42)

    # 1. cdp_evaluate invalidates dead session without auto-retrying.
    await capture_snapshot(tab)
    fail_next_send[0] = True
    with pytest.raises(RuntimeError, match="Session closed"):
        await cdp_evaluate(page, target, "el => el.click()", warm_cdp=tab.cdp_session)
    assert len(created_sessions) == 1
    assert 1 in detached_ids

    # 2. cdp_set_input_files invalidates dead session without auto-retrying.
    await capture_snapshot(tab)
    fail_next_send[0] = True
    with pytest.raises(RuntimeError, match="Session closed"):
        await cdp_set_input_files(page, target, ["sample.txt"], warm_cdp=tab.cdp_session)
    assert len(created_sessions) == 2
    assert 2 in detached_ids

    # 3. Hidden-toggle js_click invalidates dead session without auto-retrying.
    await capture_snapshot(tab)
    s3_orig_send = created_sessions[-1].send
    js_click_calls = [0]

    async def _hidden_toggle_send(method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        if method == "Runtime.callFunctionOn" and params:
            if params.get("userGesture") is True:
                js_click_calls[0] += 1
                msg = "Session closed"
                raise RuntimeError(msg)
            return {
                "result": {"value": {"status": "hidden_toggle", "needsCdpHitTest": False, "localX": 5, "localY": 5}},
            }
        return await s3_orig_send(method, params)

    created_sessions[-1].send = _hidden_toggle_send
    with pytest.raises(RuntimeError, match="Session closed"):
        await dispatch_click(page, target, {"kind": "click", "ref": "e1"}, warm_cdp=tab.cdp_session)
    assert js_click_calls[0] == 1
    assert len(created_sessions) == 3
    assert 3 in detached_ids

    # 4. Thrown JS exception remote object (exceptionDetails.exception.objectId) is released via Runtime.releaseObject.
    await capture_snapshot(tab)
    s4_orig_send = created_sessions[-1].send

    async def _throwing_send(method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        if method == "Runtime.callFunctionOn":
            return {
                "exceptionDetails": {
                    "text": "Uncaught",
                    "exception": {"objectId": "thrown-err-4", "description": "Error: kaboom"},
                },
            }
        return await s4_orig_send(method, params)

    created_sessions[-1].send = _throwing_send
    with pytest.raises(RuntimeError, match="Error: kaboom"):
        await cdp_evaluate(page, target, "() => { throw new Error('kaboom'); }", warm_cdp=tab.cdp_session)
    released = [(params or {}).get("objectId") for _, method, params in sent_calls if method == "Runtime.releaseObject"]
    assert "thrown-err-4" in released


@pytest.mark.asyncio(loop_scope="module")
async def test_chromium_warm_cdp_reused_across_snapshot_and_click_and_closed_cleanly(
    monkeypatch: pytest.MonkeyPatch,
    shared_chromium: SharedChromium,
) -> None:
    """Real Chromium opens only one warm CDP session across snapshot -> click -> snapshot and detaches cleanly on close."""
    from mindroom.browser.cdp_targeting import dispatch_click  # noqa: PLC0415

    server = _LocalHtmlServer(
        {
            "/": """<!doctype html><html><head><title>Warm CDP</title></head><body>
              <button id="go" onclick="document.getElementById('out').textContent='done'">Go</button>
              <button id="b2">Keep Two</button>
              <button id="b3">Keep Three</button>
              <button id="b4">Keep Four</button>
              <div id="out"></div>
            </body></html>""",
        },
    )
    try:
        async with _headless_chromium_page(shared_chromium) as (context, page):
            await page.goto(f"http://127.0.0.1:{server.port}/", wait_until="load")
            tab = BrowserTabState(target_id="tab-warm", page=page)

            orig_new_cdp = context.new_cdp_session
            session_count = [0]

            async def _counting_new_cdp(target_obj: Any) -> Any:  # noqa: ANN401
                session_count[0] += 1
                return await orig_new_cdp(target_obj)

            monkeypatch.setattr(context, "new_cdp_session", _counting_new_cdp)

            snap1 = await capture_snapshot(tab)
            assert snap1["refCount"] == 4
            await dispatch_click(page, tab.ref_targets["e1"], {"kind": "click", "ref": "e1"}, warm_cdp=tab.cdp_session)
            assert await page.evaluate("() => document.getElementById('out').textContent") == "done"
            snap2 = await capture_snapshot(tab, diff=True)
            assert snap2["diff"] is True
            assert session_count[0] == 1
            assert tab.cdp_session._session is not None
            assert tab.cdp_session._closed is False

            await tab.cdp_session.close(fast=True)
            assert tab.cdp_session._session is None
            assert tab.cdp_session._closed is True
    finally:
        server.close()


@pytest.mark.asyncio
async def test_capture_snapshot_short_circuits_on_active_dialog_redacts_secrets_and_preserves_baseline(  # noqa: PLR0915
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """capture_snapshot short-circuits before CDP/DOM when active_dialog is set, redacts secrets, and keeps baseline."""
    from mindroom.browser.browser_state_diff import SnapshotBaseline  # noqa: PLC0415
    from mindroom.browser.page_snapshot import record_active_dialog  # noqa: PLC0415

    cdp_called = False

    async def _fail_cdp(*_args: Any, **_kwargs: Any) -> Any:  # noqa: ANN401
        nonlocal cdp_called
        cdp_called = True
        msg = "CDP must not be called while a JS dialog is open"
        raise AssertionError(msg)

    monkeypatch.setattr("mindroom.browser.page_snapshot.capture_cdp_ax_snapshot", _fail_cdp)
    fake_page = SimpleNamespace(
        url="https://shop.example/checkout",
        evaluate=AsyncMock(side_effect=AssertionError("DOM must not run")),
    )
    tab = BrowserTabState(target_id="tab-dlg", page=cast("Any", fake_page))
    baseline = SnapshotBaseline(
        "https://shop.example/checkout",
        "https://shop.example",
        "Checkout",
        (),
        3,
        5,
        ("ai", True, None, 200, 12),
    )
    tab.snapshot_baseline = baseline

    # 1. Alert with secrets in message -> redacted in both text and dialog payload; 1 ref (accept).
    alert_dlg: Any = SimpleNamespace(
        type="alert",
        message="Auth Bearer supersecrettoken123 AWS AKIAIOSFODNN7EXAMPLE key sk-proj-abcdefghijklmno",
        default_value="",
        accept=AsyncMock(),
        dismiss=AsyncMock(),
    )
    record_active_dialog(tab, alert_dlg)
    alert_snap = await capture_snapshot(tab)
    assert cdp_called is False
    assert tab.snapshot_baseline is baseline
    assert alert_snap["revision"] == 3
    assert alert_snap["diff"] is False
    assert alert_snap["refCount"] == 1
    assert "supersecrettoken123" not in alert_snap["snapshot"]
    assert "AKIAIOSFODNN7EXAMPLE" not in alert_snap["snapshot"]
    assert "sk-proj-abcdefghijklmno" not in alert_snap["snapshot"]
    assert "supersecrettoken123" not in alert_snap["dialog"]["message"]
    assert "Active JavaScript dialog (alert):" in alert_snap["snapshot"]
    assert "[e1] button: OK (accept alert)" in alert_snap["snapshot"]
    e1 = tab.ref_targets["e1"]
    assert e1.dialog_action == "accept"
    assert e1.is_targetable is True
    assert e1._has_cdp_target is False
    assert e1.needs_cdp_targeting is False

    # 2. Confirm and beforeunload -> 2 refs (accept, dismiss).
    for dlg_type in ("confirm", "beforeunload"):
        record_active_dialog(
            tab,
            cast(
                "Any",
                SimpleNamespace(
                    type=dlg_type,
                    message="Leave?",
                    default_value="",
                    accept=AsyncMock(),
                    dismiss=AsyncMock(),
                ),
            ),
        )
        snap = await capture_snapshot(tab)
        assert snap["refCount"] == 2
        assert f"[e1] button: OK (accept {dlg_type})" in snap["snapshot"]
        assert f"[e2] button: Cancel (dismiss {dlg_type})" in snap["snapshot"]
        assert tab.ref_targets["e1"].dialog_action == "accept"
        assert tab.ref_targets["e2"].dialog_action == "dismiss"

    # 3. Prompt with secret default_value -> redacted; staged prompt text reflected in AI & ARIA formats.
    prompt_dlg: Any = SimpleNamespace(
        type="prompt",
        message="API key?",
        default_value="sk-live-secret1234567890",
        accept=AsyncMock(),
        dismiss=AsyncMock(),
    )
    active_prompt = record_active_dialog(tab, prompt_dlg)
    prompt_snap = await capture_snapshot(tab)
    assert prompt_snap["refCount"] == 3
    assert "sk-live-secret1234567890" not in prompt_snap["snapshot"]
    assert "sk-live-secret1234567890" not in prompt_snap["dialog"]["defaultValue"]
    assert '[e1] textbox: Prompt input = "[REDACTED]"' in prompt_snap["snapshot"]
    assert "[e2] button: OK (accept prompt)" in prompt_snap["snapshot"]
    assert "[e3] button: Cancel (dismiss prompt)" in prompt_snap["snapshot"]
    assert tab.ref_targets["e1"].dialog_action == "prompt_input"

    active_prompt.staged_prompt_text = "alice"
    staged_aria = await capture_snapshot(tab, snapshot_format="aria")
    assert staged_aria["dialog"]["type"] == "prompt"
    assert staged_aria["elements"][0]["value"] == "alice"

    active_prompt.staged_prompt_text = "Bearer tok_staged_987654 sk-staged-secret123456"
    staged_secret_ai = await capture_snapshot(tab)
    staged_secret_aria = await capture_snapshot(tab, snapshot_format="aria")
    for secret in ("tok_staged_987654", "sk-staged-secret123456"):
        assert secret not in staged_secret_ai["snapshot"]
        assert secret not in staged_secret_aria["elements"][0]["value"]
    assert '[e1] textbox: Prompt input = "Bearer [REDACTED] [REDACTED]"' in staged_secret_ai["snapshot"]
    assert staged_secret_aria["elements"][0]["value"] == "Bearer [REDACTED] [REDACTED]"
    assert tab.snapshot_baseline is baseline


@pytest.mark.asyncio
async def test_prompt_type_checks_freshness_before_staging_without_dispatch() -> None:
    """Typing a draft checks freshness while the prior draft is still present."""
    active = ActiveDialog(dialog=object(), dialog_type="prompt", message="", default_value="", staged_prompt_text="old")
    tab = BrowserTabState(
        target_id="tab-prompt",
        page=cast("Page", object()),
        ref_targets={"e1": ResolvedRef(ref="e1", selector=None, dialog_action="prompt_input")},
        active_dialog=active,
    )
    checked_drafts: list[str | None] = []
    guard = BrowserInputGuard(
        check=lambda: checked_drafts.append(active.staged_prompt_text),
        stopping=lambda: False,
        park=lambda _task: None,
    )
    token = BROWSER_INPUT_GUARD.set(guard)
    try:
        result = await execute_act(
            tab,
            {"kind": "type", "ref": "e1", "text": "new"},
            on_close=lambda: None,
            observation="none",
            settle_ms=0,
        )
    finally:
        BROWSER_INPUT_GUARD.reset(token)

    assert result == ("type", {"text": "new"})
    assert checked_drafts == ["old"]
    assert active.staged_prompt_text == "new"
    assert guard.dispatches == 0


@pytest.mark.asyncio
async def test_guarded_coordinate_drag_refuses_before_center_lookup(monkeypatch: pytest.MonkeyPatch) -> None:
    """A pre-denied split drag must not look up or scroll either target."""
    center = AsyncMock(return_value=(5, 6))
    monkeypatch.setattr("mindroom.browser.cdp_targeting._target_center", center)

    def deny() -> None:
        msg = "Preparation denied."
        raise BrowserInputDeniedError(msg)

    guard = BrowserInputGuard(deny, lambda: False, lambda _task: None)
    token = BROWSER_INPUT_GUARD.set(guard)
    try:
        with pytest.raises(BrowserInputDeniedError, match="Preparation denied"):
            await dispatch_drag(
                cast("Page", object()),
                ResolvedRef(ref="e1", selector=None, backend_dom_node_id=1),
                ResolvedRef(ref=None, selector="#end"),
            )
    finally:
        BROWSER_INPUT_GUARD.reset(token)
    center.assert_not_called()
    assert guard.dispatches == 0


@pytest.mark.asyncio
async def test_atomic_gesture_preserves_escape_at_dispatch() -> None:
    """Esc in the dispatch guard is not an independent provider cancellation."""
    reason = "physical-Esc"

    def escape() -> None:
        raise asyncio.CancelledError(reason)

    gesture = AsyncMock()
    guard = BrowserInputGuard(escape, lambda: False, lambda _: None)
    token = BROWSER_INPUT_GUARD.set(guard)
    try:
        with pytest.raises(asyncio.CancelledError, match=reason):
            await dispatch_atomic_browser_gesture(gesture)
    finally:
        BROWSER_INPUT_GUARD.reset(token)
    gesture.assert_not_called()
    assert guard.dispatches == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("target_kind", ["locator", "cdp"])
async def test_click_preparation_preserves_input_denial(monkeypatch: pytest.MonkeyPatch, target_kind: str) -> None:
    """Click preparation returns the same typed denial from either driver path."""
    denied = BrowserInputDeniedError("Preparation denied")
    preparation = AsyncMock(side_effect=denied)
    page: object
    if target_kind == "cdp":

        async def run_main(
            _page: object,
            _warm: object,
            probe: Callable[[object], Awaitable[object]],
            **_kwargs: object,
        ) -> object:
            return await probe(object())

        monkeypatch.setattr("mindroom.browser.cdp_targeting._run_with_main_cdp", run_main)
        monkeypatch.setattr("mindroom.browser.cdp_targeting._cdp_send", preparation)
        page = object()
        target = ResolvedRef(ref="e1", selector=None, backend_dom_node_id=1)
    else:
        locator = SimpleNamespace(count=AsyncMock(return_value=1), evaluate=preparation, click=AsyncMock())
        page = SimpleNamespace(locator=lambda _selector: SimpleNamespace(first=locator))
        target = ResolvedRef(ref=None, selector="#target")

    with pytest.raises(BrowserInputDeniedError) as caught:
        await dispatch_click(cast("Page", page), target, {})
    assert caught.value is denied
    preparation.assert_awaited_once()


@pytest.mark.asyncio
async def test_mid_snapshot_dialog_returns_live_dialog_snapshot_instead_of_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A timer-driven dialog opening mid-snapshot falls back to the live dialog snapshot instead of snapshotError."""
    from mindroom.browser.page_act_schema import (  # noqa: PLC0415
        capture_observation_snapshot,
        capture_post_action_observation,
    )
    from mindroom.browser.page_snapshot import record_active_dialog  # noqa: PLC0415

    fake_page = SimpleNamespace(url="https://example.test/mid", is_closed=lambda: False)
    tab = BrowserTabState(target_id="tab-mid", page=cast("Any", fake_page))
    mid_dialog: Any = SimpleNamespace(
        type="alert",
        message="Opened mid-snapshot",
        default_value="",
        accept=AsyncMock(),
        dismiss=AsyncMock(),
    )

    async def _cdp_raises_after_dialog(*_args: Any, **_kwargs: Any) -> Any:  # noqa: ANN401
        record_active_dialog(tab, mid_dialog)
        msg = "renderer frozen by dialog"
        raise RuntimeError(msg)

    monkeypatch.setattr("mindroom.browser.page_snapshot.capture_cdp_ax_snapshot", _cdp_raises_after_dialog)
    snap = await capture_snapshot(tab)
    assert snap["dialog"]["message"] == "Opened mid-snapshot"
    assert "[e1] button: OK (accept alert)" in snap["snapshot"]

    # Timeout path in capture_observation_snapshot / capture_post_action_observation also yields dialog snapshot.
    tab.active_dialog = None
    tab.dialog_opened_event.clear()

    async def _cdp_hangs_after_dialog(*_args: Any, **_kwargs: Any) -> Any:  # noqa: ANN401
        record_active_dialog(tab, mid_dialog)
        await asyncio.sleep(10)

    monkeypatch.setattr("mindroom.browser.page_snapshot.capture_cdp_ax_snapshot", _cdp_hangs_after_dialog)
    obs = await capture_observation_snapshot(tab, timeout_seconds=0.05)
    assert obs is not None
    assert "snapshotError" not in obs
    assert obs["dialog"]["message"] == "Opened mid-snapshot"
    assert "[e1] button: OK (accept alert)" in obs["snapshot"]

    tab.active_dialog = None
    tab.dialog_opened_event.clear()
    monkeypatch.setattr("mindroom.browser.page_snapshot.capture_cdp_ax_snapshot", _cdp_raises_after_dialog)
    post_obs = await capture_post_action_observation(tab, observation="snapshot")
    assert "snapshotError" not in post_obs
    assert post_obs["interruptedByDialog"] is True
    assert post_obs["dialog"]["message"] == "Opened mid-snapshot"
    assert "[e1] button: OK (accept alert)" in post_obs["snapshot"]


@pytest.mark.asyncio
async def test_drain_interrupted_task_only_reattaches_to_dialog_active_at_start() -> None:
    """_drain_interrupted_task re-attaches only to a dialog already active at start, never a newer one."""
    from mindroom.browser.page_snapshot import _drain_interrupted_task, record_active_dialog  # noqa: PLC0415

    fake_page = SimpleNamespace(url="https://example.test/drain", is_closed=lambda: False)
    tab = BrowserTabState(target_id="tab-drain", page=cast("Any", fake_page))

    # 1. Dialog already active when drain starts -> re-attaches without cancelling.
    existing_dlg: Any = SimpleNamespace(type="alert", message="Chained", default_value="")
    existing_active = record_active_dialog(tab, existing_dlg)
    blocker_1 = asyncio.Event()
    task_1 = asyncio.create_task(blocker_1.wait())
    await _drain_interrupted_task(task_1, tab=tab, timeout_s=0.2)
    assert existing_active.interrupted_task is task_1
    assert not task_1.cancelled()
    blocker_1.set()
    await task_1

    # 2. Newer dialog opens during drain window -> task is cancelled, never hijacked onto the newer dialog.
    tab.active_dialog = None
    tab.dialog_opened_event.clear()
    blocker_2 = asyncio.Event()
    task_2 = asyncio.create_task(blocker_2.wait())
    newer_dlg: Any = SimpleNamespace(type="alert", message="Later unrelated", default_value="")

    async def _open_newer_soon() -> None:
        await asyncio.sleep(0.02)
        record_active_dialog(tab, newer_dlg)

    opener = asyncio.create_task(_open_newer_soon())
    await _drain_interrupted_task(task_2, tab=tab, timeout_s=0.5)
    await opener
    assert task_2.cancelled()
    assert tab.active_dialog is not None
    assert tab.active_dialog.dialog is newer_dlg
    assert tab.active_dialog.interrupted_task is None


# ---------------------------------------------------------------------------
# Regression tests: own opacity:0 form controls & iframes inside Shadow Roots
# ---------------------------------------------------------------------------


def test_dom_snapshot_own_opacity_zero_controls_vs_ancestor_and_non_controls() -> None:
    """Own opacity:0 accessible toggles/files stay visible; ancestor opacity:0 and non-controls stay hidden."""
    strings = [
        "frame-1",  # 0
        "DIV",  # 1
        "INPUT",  # 2
        "BUTTON",  # 3
        "SPAN",  # 4
        "0",  # 5
        "1",  # 6
        "visible",  # 7
        "hidden",  # 8
        "block",  # 9
        "none",  # 10
        "type",  # 11
        "checkbox",  # 12
        "radio",  # 13
        "file",  # 14
        "text",  # 15
        "role",  # 16
        "switch",  # 17
        "presentation",  # 18
        "aria-hidden",  # 19
        "true",  # 20
        "inert",  # 21
        "",  # 22
    ]
    # Node indices:
    # 0: <div style="opacity:0"> (hidden ancestor)
    # 1:   <input type="checkbox" style="opacity:1"> (inside hidden ancestor -> False)
    # 2:   <input type="checkbox" style="opacity:0"> (inside hidden ancestor -> False)
    # 3: <input type="checkbox" style="opacity:0"> 40x40 (-> True)
    # 4: <input type="radio" style="opacity:0"> 0x0 (-> True)
    # 5: <input type="file" style="opacity:0"> 80x30 (-> True)
    # 6: <div role="switch" style="opacity:0"> 40x24 (-> True)
    # 7:   <span> inside own-opacity:0 switch (ancestor opacity:0 -> False)
    # 8: <button style="opacity:0"> 80x30 (non-control -> False)
    # 9: <input type="text" style="opacity:0"> 80x24 (non-toggle -> False)
    # 10: <input type="checkbox" aria-hidden="true" style="opacity:0"> 40x40 (-> False)
    # 11: <input type="checkbox" inert style="opacity:0"> 40x40 (-> False)
    # 12: <input type="checkbox" role="presentation" style="opacity:0"> 40x40 (-> False)
    # 13: <div role="switch" style="opacity:0"> 0x0 (non-native zero size -> False)
    # 14: <button style="opacity:1"> 0x0 (zero-size non-toggle -> False)
    # 15: <input type="checkbox" style="opacity:0;visibility:hidden"> 40x40 (-> False)
    # 16: <input type="checkbox" style="opacity:0;display:none"> 40x40 (-> False)
    payload = {
        "strings": strings,
        "documents": [
            {
                "frameId": 0,
                "nodes": {
                    "parentIndex": [-1, 0, 0, -1, -1, -1, -1, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1],
                    "nodeType": [1] * 17,
                    "nodeName": [1, 2, 2, 2, 2, 2, 1, 4, 3, 2, 2, 2, 2, 1, 3, 2, 2],
                    "backendNodeId": list(range(100, 117)),
                    "attributes": [
                        [],
                        [11, 12],
                        [11, 12],
                        [11, 12],
                        [11, 13],
                        [11, 14],
                        [16, 17],
                        [],
                        [],
                        [11, 15],
                        [11, 12, 19, 20],
                        [11, 12, 21, 22],
                        [11, 12, 16, 18],
                        [16, 17],
                        [],
                        [11, 12],
                        [11, 12],
                    ],
                },
                "layout": {
                    "nodeIndex": list(range(17)),
                    "styles": [
                        [5, 7, 9],
                        [6, 7, 9],
                        [5, 7, 9],
                        [5, 7, 9],
                        [5, 7, 9],
                        [5, 7, 9],
                        [5, 7, 9],
                        [6, 7, 9],
                        [5, 7, 9],
                        [5, 7, 9],
                        [5, 7, 9],
                        [5, 7, 9],
                        [5, 7, 9],
                        [5, 7, 9],
                        [6, 7, 9],
                        [5, 8, 9],
                        [5, 7, 10],
                    ],
                    "bounds": [
                        [0, 0, 100, 50],
                        [0, 0, 20, 20],
                        [0, 0, 20, 20],
                        [0, 0, 40, 40],
                        [0, 0, 0, 0],
                        [0, 0, 80, 30],
                        [0, 0, 40, 24],
                        [0, 0, 30, 18],
                        [0, 0, 80, 30],
                        [0, 0, 80, 24],
                        [0, 0, 40, 40],
                        [0, 0, 40, 40],
                        [0, 0, 40, 40],
                        [0, 0, 0, 0],
                        [0, 0, 0, 0],
                        [0, 0, 40, 40],
                        [0, 0, 40, 40],
                    ],
                },
            },
        ],
    }
    by_frame, _ = index_dom_snapshot_documents(payload)
    nodes = by_frame["frame-1"]
    visible_bids = {bid for bid, info in nodes.items() if info.visible}
    assert visible_bids == {103, 104, 105, 106}


def test_extract_ax_elements_interleaves_child_frames_and_extracts_dom_frame_owners() -> None:
    """Child frames interleave at their owner backendDOMNodeId and honor ignored, visible, and selector filters."""
    owner_payload = {
        "strings": ["main-fid", "child-fid", "IFRAME", "DIV"],
        "documents": [
            {
                "frameId": 0,
                "nodes": {
                    "nodeName": [3, 2],
                    "backendNodeId": [10, 20],
                    "contentDocumentIndex": {"index": [1], "value": [1]},
                },
            },
            {"frameId": 1, "nodes": {"nodeName": [3], "backendNodeId": [30]}},
        ],
    }
    assert bds.extract_dom_frame_owners(owner_payload) == {"child-fid": ("main-fid", 20)}

    dom_nodes = {
        1: bds.DomNodeInfo("button", "", "", None, True, (0, 0, 60, 24), False),
        20: bds.DomNodeInfo("iframe", "", "", None, True, (0, 30, 200, 80), True),
        21: bds.DomNodeInfo("iframe", "", "", None, False, (0, 30, 200, 80), True),
        22: bds.DomNodeInfo("iframe", "", "", None, True, (0, 30, 200, 80), True),
        23: bds.DomNodeInfo("iframe", "", "", None, True, (0, 30, 200, 80), True),
        2: bds.DomNodeInfo("button", "", "", None, True, (0, 120, 60, 24), False),
    }
    ax_nodes = [
        {"nodeId": "r", "role": {"value": "RootWebArea"}, "childIds": ["b1", "f_ok", "f_hid", "f_ign", "f_out", "b2"]},
        {
            "nodeId": "b1",
            "parentId": "r",
            "role": {"value": "button"},
            "name": {"value": "Before"},
            "backendDOMNodeId": 1,
        },
        {"nodeId": "f_ok", "parentId": "r", "role": {"value": "IframePresentational"}, "backendDOMNodeId": 20},
        {"nodeId": "f_hid", "parentId": "r", "role": {"value": "Iframe"}, "backendDOMNodeId": 21},
        {"nodeId": "f_ign", "parentId": "r", "role": {"value": "Iframe"}, "backendDOMNodeId": 22, "ignored": True},
        {"nodeId": "f_out", "parentId": "r", "role": {"value": "Iframe"}, "backendDOMNodeId": 23},
        {
            "nodeId": "b2",
            "parentId": "r",
            "role": {"value": "button"},
            "name": {"value": "After"},
            "backendDOMNodeId": 2,
        },
    ]
    child_el = SnapshotElement(ref="", role="button", name="Inside Iframe", is_main_frame=False, backend_dom_node_id=99)
    resolvers = {
        20: lambda cap: [child_el][:cap],
        21: lambda cap: [SnapshotElement(ref="", role="button", name="Hidden Iframe")][:cap],
        22: lambda cap: [SnapshotElement(ref="", role="button", name="Ignored Iframe")][:cap],
        23: lambda cap: [SnapshotElement(ref="", role="button", name="OutOfSelector Iframe")][:cap],
    }
    ctx = FrameAXContext(
        frame_id="main-fid",
        frame_url="https://example.test/",
        is_main_frame=True,
        is_oopif=False,
        dom_nodes=dom_nodes,
        allowed_bids={1, 20, 21, 22, 2},
    )
    elements = extract_ax_elements(
        ax_nodes,
        ctx,
        interactive_only=True,
        max_depth=12,
        remaining_limit=2,
        child_frame_resolvers=resolvers,
    )
    # Limit=2 stops right after the interleaved iframe element (before "After"), never starving the iframe!
    assert [el.name for el in elements] == ["Before", "Inside Iframe"]

    # With full limit, hidden/ignored/out-of-selector frames are all skipped.
    elements_all = extract_ax_elements(
        ax_nodes,
        ctx,
        interactive_only=True,
        max_depth=12,
        remaining_limit=10,
        child_frame_resolvers=resolvers,
    )
    assert [el.name for el in elements_all] == ["Before", "Inside Iframe", "After"]


@pytest.mark.asyncio(loop_scope="module")
async def test_chromium_todomvc_opacity_zero_controls_snapshot_and_click(shared_chromium: SharedChromium) -> None:
    """Real Chromium surfaces own-opacity:0 TodoMVC checkboxes/radios/files/switches, clicks them, and keeps hidden ones out."""
    from mindroom.browser.cdp_targeting import dispatch_click  # noqa: PLC0415

    server = _LocalHtmlServer(
        {
            "/": """<!doctype html><html><head><title>TodoMVC Opacity</title><style>
              .todo-list li { position: relative; font-size: 24px; list-style: none; }
              .todo-list li .toggle {
                width: 40px; height: 40px; position: absolute; top: 0; bottom: 0; margin: auto 0;
                border: none; appearance: none; opacity: 0; display: block; visibility: visible; pointer-events: auto;
              }
              .todo-list li label { display: block; padding: 15px 15px 15px 60px; }
              .zero-radio { opacity: 0; width: 0; height: 0; position: absolute; }
              #modal { position: fixed; inset: 0; z-index: 9999; background: rgba(0,0,0,0.4); display: none; }
            </style></head><body>
              <ul class="todo-list">
                <li><div class="view"><input id="todo-1" class="toggle" type="checkbox" aria-label="Toggle Todo 1" /><label>Buy milk</label></div></li>
                <li><div class="view"><input id="todo-2" class="toggle" type="checkbox" aria-label="Toggle Todo 2" /><label>Walk dog</label></div></li>
              </ul>
              <label style="display:inline-block;padding:8px;"><input id="plan-pro" type="radio" name="plan" class="zero-radio" /> Pro Plan</label>
              <label style="position:relative;display:inline-block;padding:8px;">Upload Avatar
                <input id="avatar-file" type="file" aria-label="Upload Avatar" style="opacity:0;position:absolute;inset:0;" />
              </label>
              <div id="dark-switch" role="switch" aria-checked="false" aria-label="Dark Mode" tabindex="0"
                style="opacity:0;width:40px;height:24px;"
                onclick="this.setAttribute('aria-checked', this.getAttribute('aria-checked') === 'true' ? 'false' : 'true')">
                <span>Hidden Switch Child</span>
              </div>
              <div style="opacity:0"><input id="anc-cb" type="checkbox" aria-label="Ancestor Op0 Checkbox" /></div>
              <div style="opacity:0"><input id="anc-own-cb" type="checkbox" style="opacity:0;width:40px;height:40px;" aria-label="Ancestor+Own Op0 Checkbox" /></div>
              <input id="disp-cb" type="checkbox" style="display:none" aria-label="Disp None Checkbox" />
              <input id="vis-cb" type="checkbox" style="visibility:hidden" aria-label="Vis Hidden Checkbox" />
              <input id="aria-hid-cb" type="checkbox" aria-hidden="true" style="opacity:0;width:40px;height:40px;" aria-label="Aria Hidden Checkbox" />
              <div inert><input id="inert-cb" type="checkbox" style="opacity:0;width:40px;height:40px;" aria-label="Inert Checkbox" /></div>
              <button id="op0-btn" style="opacity:0;width:80px;height:30px;">Opacity Zero Button</button>
              <input id="op0-text" type="text" style="opacity:0;width:80px;height:24px;" aria-label="Opacity Zero Text" />
              <div id="modal">Blocking Modal</div>
            </body></html>""",
        },
    )
    try:
        async with _headless_chromium_page(shared_chromium) as (_, page):
            await page.goto(f"http://127.0.0.1:{server.port}/", wait_until="networkidle")
            tab = BrowserTabState(target_id="tab-todo", page=page)

            for interactive in (True, False):
                snap = await capture_snapshot(tab, snapshot_format="ai", interactive=interactive)
                text = str(snap["snapshot"])
                for expected in ("Toggle Todo 1", "Toggle Todo 2", "Pro Plan", "Upload Avatar", "Dark Mode"):
                    assert expected in text
                for hidden in (
                    "Ancestor Op0",
                    "Disp None",
                    "Vis Hidden",
                    "Aria Hidden",
                    "Inert Checkbox",
                    "Opacity Zero Button",
                    "Opacity Zero Text",
                    "Hidden Switch Child",
                ):
                    assert hidden not in text

            # Fallback JS walk matches the same visibility rules.
            rows = await page.evaluate(
                bds.SNAPSHOT_JS,
                {"selector": None, "limit": 100, "depth": 12, "interactiveOnly": True},
            )
            fb_selectors = {row["selector"] for row in rows}
            assert {"#todo-1", "#todo-2", "#plan-pro", "#avatar-file", "#dark-switch"} <= fb_selectors
            assert not (
                {"#anc-cb", "#anc-own-cb", "#disp-cb", "#vis-cb", "#aria-hid-cb", "#inert-cb", "#op0-btn", "#op0-text"}
                & fb_selectors
            )

            # Click via CDP AX ref (checkbox, zero-size radio, ARIA switch) and raw Playwright CSS selector.
            snap = await capture_snapshot(tab, snapshot_format="ai", interactive=True)
            snap_text = str(snap["snapshot"])
            t1_ref = next(ref for ref in tab.ref_targets if f"[{ref}] checkbox: Toggle Todo 1" in snap_text)
            pro_ref = next(ref for ref in tab.ref_targets if f"[{ref}] radio: Pro Plan" in snap_text)
            sw_ref = next(ref for ref in tab.ref_targets if f"[{ref}] switch: Dark Mode" in snap_text)

            await page_act.execute_act(tab, {"kind": "click", "ref": t1_ref}, observation="none", on_close=lambda: None)
            await page_act.execute_act(
                tab,
                {"kind": "click", "ref": pro_ref},
                observation="none",
                on_close=lambda: None,
            )
            await page_act.execute_act(tab, {"kind": "click", "ref": sw_ref}, observation="none", on_close=lambda: None)
            await dispatch_click(page, ResolvedRef(ref=None, selector="#todo-2"), {"kind": "click", "ref": "#todo-2"})

            assert await page.evaluate("() => document.getElementById('todo-1').checked") is True
            assert await page.evaluate("() => document.getElementById('todo-2').checked") is True
            assert await page.evaluate("() => document.getElementById('plan-pro').checked") is True
            assert (
                await page.evaluate("() => document.getElementById('dark-switch').getAttribute('aria-checked')")
                == "true"
            )

            # A modal overlay covering the opacity:0 TodoMVC checkbox must still block clicks cleanly.
            await page.evaluate("() => { document.getElementById('modal').style.display = 'block'; }")
            with pytest.raises(RuntimeError, match="intercepts pointer events"):
                await page_act.execute_act(
                    tab,
                    {"kind": "click", "ref": t1_ref},
                    observation="none",
                    on_close=lambda: None,
                )
            assert await page.evaluate("() => document.getElementById('todo-1').checked") is True
    finally:
        server.close()


@pytest.mark.asyncio(loop_scope="module")
async def test_chromium_shadow_root_same_origin_and_cross_origin_oopif_iframes(shared_chromium: SharedChromium) -> None:
    """Real Chromium pierces same-origin and cross-site OOPIF iframes inside Shadow Roots under limit & selector scoping."""
    server_b = _LocalHtmlServer(
        {
            "/runner": """<!doctype html><html><body style="margin:8px">
              <button id="fav" onclick="window.__favClicks=(window.__favClicks||0)+1">Add to favorites</button>
              <input id="run-in" type="text" aria-label="Runner Input" />
            </body></html>""",
            "/closed": """<!doctype html><html><body style="margin:8px">
              <button id="cbtn" onclick="window.__closedClicks=(window.__closedClicks||0)+1">Closed Shadow OOPIF</button>
            </body></html>""",
            "/nested": """<!doctype html><html><body style="margin:8px">
              <button id="nbtn" onclick="window.__nestedClicks=(window.__nestedClicks||0)+1">Nested Shadow OOPIF</button>
            </body></html>""",
            "/hidden": """<!doctype html><html><body><button>Hidden Host OOPIF</button></body></html>""",
        },
    )
    footer_links = "\n".join(f'<a href="/item/{idx}">Item {idx}</a>' for idx in range(240))
    server_a = _LocalHtmlServer(
        {
            "/same": """<!doctype html><html><body style="margin:8px">
              <button id="sbtn" onclick="window.__sameClicks=(window.__sameClicks||0)+1">Same Shadow Iframe</button>
            </body></html>""",
            "/hidden-same": """<!doctype html><html><body><button>Hidden Host Same</button></body></html>""",
            "/": f"""<!doctype html><html><head><title>Shadow Iframes</title></head><body>
              <header><a href="/home">Home</a></header>
              <main>
                <play-runner id="runner"></play-runner>
                <div id="same-host"></div>
                <div id="closed-host"></div>
                <div id="nested-host"></div>
                <div id="hidden-wrap" style="opacity:0"><div id="hidden-host"></div></div>
              </main>
              <aside>{footer_links}</aside>
              <script>
                class PlayRunner extends HTMLElement {{
                  connectedCallback() {{
                    const root = this.attachShadow({{ mode: "open" }});
                    root.innerHTML = `
                      <div style="position:relative;display:inline-block">
                        <button id="reset">Reset</button>
                        <iframe src="http://localhost:{server_b.port}/runner"
                          sandbox="allow-scripts allow-same-origin" width="320" height="80"
                          style="border:4px solid #333;padding:6px"></iframe>
                        <div id="sh-cover" style="position:absolute;inset:0;background:rgba(0,0,0,0.4);display:none">Cover</div>
                      </div>
                    `;
                    window.__toggleRunnerCover = (show) => {{
                      root.getElementById("sh-cover").style.display = show ? "block" : "none";
                    }};
                  }}
                }}
                customElements.define("play-runner", PlayRunner);

                document.getElementById("same-host").attachShadow({{ mode: "open" }}).innerHTML = `
                  <iframe src="/same" width="260" height="70" style="border:2px solid #333"></iframe>
                  <iframe src="/same" sandbox="allow-scripts" width="260" height="70" style="border:2px solid #333"></iframe>
                `;
                document.getElementById("closed-host").attachShadow({{ mode: "closed" }}).innerHTML =
                  `<iframe src="http://localhost:{server_b.port}/closed" width="260" height="70"></iframe>`;
                const outer = document.getElementById("nested-host").attachShadow({{ mode: "open" }});
                outer.innerHTML = `<div id="inner"></div>`;
                outer.getElementById("inner").attachShadow({{ mode: "open" }}).innerHTML =
                  `<iframe src="http://localhost:{server_b.port}/nested" width="260" height="70"></iframe>`;
                document.getElementById("hidden-host").attachShadow({{ mode: "open" }}).innerHTML = `
                  <iframe src="/hidden-same" width="260" height="70"></iframe>
                  <iframe src="http://localhost:{server_b.port}/hidden" width="260" height="70"></iframe>
                `;
              </script>
            </body></html>""",
        },
    )
    try:
        async with _headless_chromium_page(shared_chromium) as (_, page):
            await page.goto(f"http://127.0.0.1:{server_a.port}/", wait_until="networkidle")
            tab = BrowserTabState(target_id="tab-shadow-oopif", page=page)

            # 1. Default snapshot (limit=200 with 240 links after <main>) interleaves Shadow Root iframes in order.
            snap = await capture_snapshot(tab, snapshot_format="ai")
            text = str(snap["snapshot"])
            for expected in (
                "button: Reset [shadow]",
                "button: Add to favorites [iframe]",
                "textbox: Runner Input [iframe]",
                "button: Closed Shadow OOPIF [iframe]",
                "button: Nested Shadow OOPIF [iframe]",
            ):
                assert expected in text
            assert text.count("button: Same Shadow Iframe [iframe]") == 2
            assert "Hidden Host" not in text
            assert text.index("Add to favorites") < text.index("Item 0")

            # Click same-origin, closed-shadow OOPIF, and nested-shadow OOPIF refs from the default snapshot.
            same_ref = next(
                ref
                for ref, target in tab.ref_targets.items()
                if not target.is_main_frame and not target.is_oopif and f"[{ref}] button: Same Shadow Iframe" in text
            )
            closed_ref = next(
                ref
                for ref, target in tab.ref_targets.items()
                if target.is_oopif and f"[{ref}] button: Closed Shadow OOPIF" in text
            )
            nested_ref = next(
                ref
                for ref, target in tab.ref_targets.items()
                if target.is_oopif and f"[{ref}] button: Nested Shadow OOPIF" in text
            )
            for ref in (same_ref, closed_ref, nested_ref):
                await page_act.execute_act(
                    tab,
                    {"kind": "click", "ref": ref},
                    observation="none",
                    on_close=lambda: None,
                )

            # 2. Selector-scoped snapshot on the Shadow Host pierces ONLY its Shadow Root & cross-site OOPIF.
            scoped = await capture_snapshot(tab, snapshot_format="ai", selector="#runner")
            scoped_text = str(scoped["snapshot"])
            for expected in (
                "button: Reset [shadow]",
                "button: Add to favorites [iframe]",
                "textbox: Runner Input [iframe]",
            ):
                assert expected in scoped_text
            for excluded in ("Same Shadow Iframe", "Closed Shadow OOPIF", "Item 0"):
                assert excluded not in scoped_text

            fav_ref = next(
                ref
                for ref, target in tab.ref_targets.items()
                if target.is_oopif and f"[{ref}] button: Add to favorites" in scoped_text
            )
            in_ref = next(
                ref
                for ref, target in tab.ref_targets.items()
                if target.is_oopif and f"[{ref}] textbox: Runner Input" in scoped_text
            )
            await page_act.execute_act(
                tab,
                {"kind": "click", "ref": fav_ref},
                observation="none",
                on_close=lambda: None,
            )
            await page_act.execute_act(
                tab,
                {"kind": "type", "ref": in_ref, "text": "shadow-oopif-ok"},
                observation="none",
                on_close=lambda: None,
            )

            # 3. Shadow-internal overlay covering the OOPIF cleanly refuses clicks.
            await page.evaluate("() => window.__toggleRunnerCover(true)")
            with pytest.raises(RuntimeError, match=r"<div#sh-cover>.*intercepts pointer events"):
                await page_act.execute_act(
                    tab,
                    {"kind": "click", "ref": fav_ref},
                    observation="none",
                    on_close=lambda: None,
                )

            runner_frame = next(f for f in page.frames if "/runner" in f.url)
            closed_frame = next(f for f in page.frames if "/closed" in f.url)
            nested_frame = next(f for f in page.frames if "/nested" in f.url)
            same_frames = [f for f in page.frames if f.url.endswith("/same")]
            assert await runner_frame.evaluate("() => window.__favClicks") == 1
            assert await runner_frame.evaluate("() => document.getElementById('run-in').value") == "shadow-oopif-ok"
            assert await closed_frame.evaluate("() => window.__closedClicks") == 1
            assert await nested_frame.evaluate("() => window.__nestedClicks") == 1
            same_clicks = sum([await f.evaluate("() => window.__sameClicks || 0") for f in same_frames])
            assert same_clicks == 1
    finally:
        server_a.close()
        server_b.close()


@pytest.mark.asyncio(loop_scope="module")
async def test_chromium_transparent_checkbox_in_same_process_child_of_oopif_blocked_by_static_modal(
    shared_chromium: SharedChromium,
) -> None:
    """Transparent checkbox in a same-process child of an OOPIF keeps session/doc frames separate and honors static modals."""
    server_b = _LocalHtmlServer(
        {
            "/inner": """<!doctype html><html><body style="margin:0">
              <input id="inner-op0-cb" type="checkbox" aria-label="Child OOPIF Toggle"
                style="position:absolute;left:10px;top:10px;width:40px;height:40px;opacity:0;margin:0" />
            </body></html>""",
            "/outer": """<!doctype html><html><body style="margin:0">
              <iframe id="inner-frame" src="/inner"
                style="position:absolute;left:160px;top:160px;width:220px;height:140px;border:4px solid #333;padding:6px"></iframe>
              <div id="outer-cover"
                style="position:absolute;left:150px;top:150px;width:260px;height:180px;background:rgba(0,0,0,0.3);display:none"></div>
            </body></html>""",
        },
    )
    server_a = _LocalHtmlServer(
        {
            "/": f"""<!doctype html><html><head><title>Child In OOPIF Modal</title></head><body style="margin:0">
              <iframe id="outer-frame" src="http://localhost:{server_b.port}/outer"
                style="position:absolute;left:20px;top:20px;width:440px;height:360px;border:0"></iframe>
              <div id="static-modal"
                style="position:fixed;left:150px;top:150px;width:320px;height:240px;z-index:9999;background:rgba(0,0,0,0.4)">
                Static Modal Over Child Only
              </div>
            </body></html>""",
        },
    )
    try:
        async with _headless_chromium_page(shared_chromium) as (_, page):
            await page.goto(f"http://127.0.0.1:{server_a.port}/", wait_until="networkidle")
            tab = BrowserTabState(target_id="tab-child-in-oopif", page=page)
            snap = await capture_snapshot(tab, snapshot_format="ai")
            text = str(snap["snapshot"])

            cb_ref = next(ref for ref in tab.ref_targets if f"[{ref}] checkbox: Child OOPIF Toggle" in text)
            target = tab.ref_targets[cb_ref]
            outer_frame = next(f for f in page.frames if "/outer" in f.url)
            inner_frame = next(f for f in page.frames if "/inner" in f.url)
            assert target.is_oopif is True
            assert target.oopif_frame is not None
            assert target.oopif_frame() is outer_frame
            assert target.frame_id is not None
            assert target.frame_url is not None
            assert target.frame_url.endswith("/inner")

            # 1. Static modal covering only inner's offset (leaving outer's top-left uncovered) must block the click.
            with pytest.raises(RuntimeError, match=r"<div#static-modal>.*intercepts pointer events"):
                await page_act.execute_act(
                    tab,
                    {"kind": "click", "ref": cb_ref},
                    observation="none",
                    on_close=lambda: None,
                )
            assert await inner_frame.evaluate("() => document.getElementById('inner-op0-cb').checked") is False

            # 2. Removing the main modal and enabling an intra-OOPIF overlay over inner must also block the click.
            await page.evaluate("() => { document.getElementById('static-modal').style.display = 'none'; }")
            await outer_frame.evaluate("() => { document.getElementById('outer-cover').style.display = 'block'; }")
            with pytest.raises(RuntimeError, match=r"<div#outer-cover>.*intercepts pointer events"):
                await page_act.execute_act(
                    tab,
                    {"kind": "click", "ref": cb_ref},
                    observation="none",
                    on_close=lambda: None,
                )
            assert await inner_frame.evaluate("() => document.getElementById('inner-op0-cb').checked") is False

            # 3. Clearing both overlays lets the transparent checkbox in inner toggle cleanly.
            await outer_frame.evaluate("() => { document.getElementById('outer-cover').style.display = 'none'; }")
            await page_act.execute_act(tab, {"kind": "click", "ref": cb_ref}, observation="none", on_close=lambda: None)
            assert await inner_frame.evaluate("() => document.getElementById('inner-op0-cb').checked") is True
    finally:
        server_a.close()
        server_b.close()


@pytest.mark.asyncio(loop_scope="module")
async def test_chromium_hidden_nested_cross_site_iframe_excluded_in_full_and_scoped_snapshots(
    shared_chromium: SharedChromium,
) -> None:
    """Nested cross-site OOPIFs resolve ownership in their parent renderer so opacity:0/aria-hidden stay excluded and order holds."""
    routes_a: dict[str, str] = {}
    server_a = _LocalHtmlServer(routes_a)
    server_b = _LocalHtmlServer(
        {
            "/outer": f"""<!doctype html><html><body>
              <button id="ob">Outer Before</button>
              <div style="opacity:0">
                <iframe src="http://127.0.0.1:{server_a.port}/nested-hidden" width="200" height="60"></iframe>
              </div>
              <iframe aria-hidden="true" src="http://127.0.0.1:{server_a.port}/nested-aria-hidden" width="200" height="60"></iframe>
              <iframe src="http://127.0.0.1:{server_a.port}/nested-visible" width="200" height="60"></iframe>
              <button id="oa">Outer After</button>
            </body></html>""",
        },
    )
    routes_a["/nested-hidden"] = "<!doctype html><html><body><button>Hidden Nested OOPIF</button></body></html>"
    routes_a["/nested-aria-hidden"] = (
        "<!doctype html><html><body><button>Aria Hidden Nested OOPIF</button></body></html>"
    )
    routes_a["/nested-visible"] = (
        "<!doctype html><html><body>"
        '<button id="nv" onclick="window.__nvClicks=(window.__nvClicks||0)+1">Visible Nested OOPIF</button>'
        "</body></html>"
    )
    routes_a["/"] = f"""<!doctype html><html><head><title>Nested Cross-Site</title></head><body>
      <button id="out-btn">Outside Main</button>
      <div id="scope">
        <iframe src="http://localhost:{server_b.port}/outer" width="420" height="300"></iframe>
      </div>
    </body></html>"""
    try:
        async with _headless_chromium_page(shared_chromium) as (_, page):
            await page.goto(f"http://127.0.0.1:{server_a.port}/", wait_until="networkidle")
            tab = BrowserTabState(target_id="tab-nested-oopif", page=page)

            for selector in (None, "#scope"):
                snap = await capture_snapshot(tab, snapshot_format="ai", selector=selector)
                text = str(snap["snapshot"])
                assert "Hidden Nested OOPIF" not in text
                assert "Aria Hidden Nested OOPIF" not in text
                assert "Outer Before [iframe]" in text
                assert "Visible Nested OOPIF [iframe]" in text
                assert "Outer After [iframe]" in text
                assert text.index("Outer Before") < text.index("Visible Nested OOPIF") < text.index("Outer After")
                if selector is not None:
                    assert "Outside Main" not in text

            nv_ref = next(
                ref
                for ref, target in tab.ref_targets.items()
                if target.is_oopif and f"[{ref}] button: Visible Nested OOPIF" in text
            )
            await page_act.execute_act(tab, {"kind": "click", "ref": nv_ref}, observation="none", on_close=lambda: None)
            nv_frame = next(f for f in page.frames if "/nested-visible" in f.url)
            assert await nv_frame.evaluate("() => window.__nvClicks") == 1
    finally:
        server_a.close()
        server_b.close()


def test_scoped_assembly_never_appends_unresolved_child_frames() -> None:
    """When selector scoping is active, unresolved child frames (owner_bid=None) are never appended."""
    cfg = bas._CollectConfig(
        deadline=time.monotonic() + 5.0,
        main_frame_timeout_s=1.5,
        per_frame_timeout_s=0.5,
        interactive_only=True,
        max_depth=12,
        selector="#scope",
    )
    state = bas._CollectState(
        cfg=cfg,
        new_cdp_session=None,
        pw_children={},
        main_fid="main",
        allowed_main_bids={1},
        frames={
            "main": bas._FrameRecord(
                frame_id="main",
                frame_url="https://example.test/",
                is_main_frame=True,
                is_oopif=False,
                parent_frame_id=None,
                owner_bid=None,
                ax_nodes=[
                    {"nodeId": "r", "role": {"value": "RootWebArea"}, "childIds": ["b1"]},
                    {
                        "nodeId": "b1",
                        "parentId": "r",
                        "role": {"value": "button"},
                        "name": {"value": "Scoped Button"},
                        "backendDOMNodeId": 1,
                    },
                ],
                dom_nodes={1: bds.DomNodeInfo("button", "", "", None, True, (0, 0, 80, 30), False)},
            ),
            "unresolved": bas._FrameRecord(
                frame_id="unresolved",
                frame_url="https://nested.example/",
                is_main_frame=False,
                is_oopif=True,
                parent_frame_id="main",
                owner_bid=None,
                ax_nodes=[
                    {"nodeId": "r2", "role": {"value": "RootWebArea"}, "childIds": ["b2"]},
                    {
                        "nodeId": "b2",
                        "parentId": "r2",
                        "role": {"value": "button"},
                        "name": {"value": "Unresolved Leak"},
                        "backendDOMNodeId": 2,
                    },
                ],
                dom_nodes={2: bds.DomNodeInfo("button", "", "", None, True, (0, 0, 80, 30), False)},
            ),
        },
    )
    elements = bas._assemble_elements(state, limit=50)
    assert [el.name for el in elements] == ["Scoped Button"]


@pytest.mark.asyncio(loop_scope="module")
async def test_chromium_duplicate_url_same_process_children_of_oopif_survives_removing_hidden_sibling(
    shared_chromium: SharedChromium,
) -> None:
    """Removing a hidden duplicate-URL child iframe inside an OOPIF does not break clicking the visible sibling."""
    server_b = _LocalHtmlServer(
        {
            "/dup": """<!doctype html><html><body style="margin:0">
              <input id="dup-cb" type="checkbox" aria-label="Dup Toggle"
                style="position:absolute;left:10px;top:10px;width:40px;height:40px;opacity:0;margin:0" />
              <button id="dup-btn" onclick="window.__dupClicks=(window.__dupClicks||0)+1"
                style="position:absolute;left:60px;top:10px;width:100px;height:36px">Dup Action</button>
            </body></html>""",
            "/outer": """<!doctype html><html><body style="margin:0">
              <div id="hidden-wrap" style="opacity:0">
                <iframe id="hidden-dup" src="/dup" width="200" height="80"></iframe>
              </div>
              <iframe id="visible-dup" src="/dup"
                style="position:absolute;left:160px;top:120px;width:220px;height:90px;border:4px solid #333;padding:6px"></iframe>
            </body></html>""",
        },
    )
    server_a = _LocalHtmlServer(
        {
            "/": f"""<!doctype html><html><head><title>Dup Child OOPIF</title></head><body style="margin:0">
              <iframe id="outer-frame" src="http://localhost:{server_b.port}/outer"
                style="position:absolute;left:20px;top:20px;width:440px;height:320px;border:0"></iframe>
            </body></html>""",
        },
    )
    try:
        async with _headless_chromium_page(shared_chromium) as (_, page):
            await page.goto(f"http://127.0.0.1:{server_a.port}/", wait_until="networkidle")
            tab = BrowserTabState(target_id="tab-dup-child-oopif", page=page)
            snap = await capture_snapshot(tab, snapshot_format="ai")
            text = str(snap["snapshot"])

            # Only the visible sibling's controls appear (not the hidden duplicate-URL sibling).
            assert text.count("checkbox: Dup Toggle") == 1
            assert text.count("button: Dup Action") == 1
            cb_ref = next(ref for ref in tab.ref_targets if f"[{ref}] checkbox: Dup Toggle" in text)
            btn_ref = next(ref for ref in tab.ref_targets if f"[{ref}] button: Dup Action" in text)

            # Remove the hidden duplicate-URL iframe; the still-attached visible sibling must stay clickable.
            outer_frame = next(f for f in page.frames if "/outer" in f.url)
            await outer_frame.evaluate("() => { document.getElementById('hidden-dup').remove(); }")

            await page_act.execute_act(tab, {"kind": "click", "ref": cb_ref}, observation="none", on_close=lambda: None)
            await page_act.execute_act(
                tab,
                {"kind": "click", "ref": btn_ref},
                observation="none",
                on_close=lambda: None,
            )

            visible_frame = next(f for f in page.frames if f.url.endswith("/dup") and not f.is_detached())
            assert await visible_frame.evaluate("() => document.getElementById('dup-cb').checked") is True
            assert await visible_frame.evaluate("() => window.__dupClicks") == 1

            # Removing the actual visible sibling must cleanly reject subsequent clicks on its ref.
            await outer_frame.evaluate("() => { document.getElementById('visible-dup').remove(); }")
            with pytest.raises(RuntimeError):
                await page_act.execute_act(
                    tab,
                    {"kind": "click", "ref": btn_ref},
                    observation="none",
                    on_close=lambda: None,
                )
    finally:
        server_a.close()
        server_b.close()
