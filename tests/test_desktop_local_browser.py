"""Tests for stable-identity local Playwright desktop browser control."""

from __future__ import annotations

import asyncio
import socket
import stat
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from playwright.async_api import Error as PlaywrightError

from mindroom.desktop.filesystem import DesktopFilesystem
from mindroom.desktop.local_browser import LocalPlaywrightDesktopBrowser, build_desktop_browser_provider
from mindroom.desktop.native_config import NativeBrowserConfig
from mindroom.desktop.playwright_mcp import (
    STABLE_BROWSER_CONTROL_ACTIONS,
    PlaywrightActionOutcomeUnknownError,
    PlaywrightBrowserError,
    PlaywrightMCPBrowserProvider,
    browser_provider_capabilities,
)

PNG_BYTES = b"\x89PNG\r\n\x1a\nfake-png-bytes"
PDF_BYTES = b"%PDF-1.4\nfake-pdf\n%%EOF"


class _FakeLocator:
    def __init__(self, page: _FakePage, selector: str) -> None:
        self._page = page
        self._selector = selector
        self.first = self

    async def click(self, **kwargs: object) -> None:
        self._page.actions.append(("click", self._selector, kwargs))

    async def fill(self, value: str) -> None:
        self._page.actions.append(("fill", self._selector, value))

    async def type(self, text: str, **kwargs: object) -> None:
        self._page.actions.append(("type", self._selector, text, kwargs))

    async def press(self, key: str) -> None:
        self._page.actions.append(("locator_press", self._selector, key))

    async def hover(self) -> None:
        self._page.actions.append(("hover", self._selector))

    async def screenshot(self, *, type: str = "png") -> bytes:  # noqa: A002
        self._page.actions.append(("element_screenshot", self._selector, type))
        return PNG_BYTES

    async def set_input_files(self, paths: list[str], *, timeout: int | None = None) -> None:  # noqa: ASYNC109
        contents = {Path(path).name: Path(path).read_bytes() for path in paths}
        self._page.actions.append(("upload", self._selector, list(paths), contents, timeout))


class _FakeKeyboard:
    def __init__(self, page: _FakePage) -> None:
        self._page = page

    async def press(self, key: str) -> None:
        self._page.actions.append(("press", key))


class _FakePage:
    def __init__(self, *, url: str = "about:blank", title_text: str = "Untitled") -> None:
        self.url = url
        self._title = title_text
        self._closed = False
        self._listeners: dict[str, list[Any]] = {}
        self.actions: list[tuple[object, ...]] = []
        self.keyboard = _FakeKeyboard(self)
        self.snapshot_rows: list[dict[str, str]] = [
            {"selector": "#submit", "role": "button", "name": "Submit", "tag": "button", "type": "submit"},
            {"selector": "#email", "role": "input", "name": "Email", "tag": "input", "type": "email"},
        ]
        self.evaluate_result: object = "eval-ok"
        self.evaluate_error: Exception | None = None
        self.goto_error: Exception | None = None
        self.pdf_bytes = PDF_BYTES
        self.context: _FakeContext | None = None

    def on(self, event: str, handler: Any) -> None:  # noqa: ANN401
        self._listeners.setdefault(event, []).append(handler)

    def emit(self, event: str, payload: Any = None) -> None:  # noqa: ANN401
        for handler in list(self._listeners.get(event, ())):
            handler(payload)

    def is_closed(self) -> bool:
        return self._closed

    async def title(self) -> str:
        return self._title

    async def bring_to_front(self) -> None:
        self.actions.append(("bring_to_front",))

    async def goto(self, url: str, *, wait_until: str = "domcontentloaded", timeout: int = 30_000) -> None:  # noqa: ASYNC109
        self.actions.append(("goto", url, wait_until, timeout))
        if self.goto_error is not None:
            raise self.goto_error
        self.url = url
        self._title = f"Title for {url}"

    async def close(self) -> None:
        if not self._closed:
            self._closed = True
            if self.context is not None and self in self.context.pages:
                self.context.pages.remove(self)
            self.emit("close", self)

    def close_externally(self) -> None:
        """Simulate the user closing a tab directly inside the local browser."""
        self._closed = True
        if self.context is not None and self in self.context.pages:
            self.context.pages.remove(self)
        self.emit("close", self)

    def locator(self, selector: str) -> _FakeLocator:
        return _FakeLocator(self, selector)

    async def drag_and_drop(self, start: str, end: str) -> None:
        self.actions.append(("drag", start, end))

    async def select_option(self, selector: str, values: list[str]) -> None:
        self.actions.append(("select", selector, values))

    async def set_viewport_size(self, size: dict[str, int]) -> None:
        self.actions.append(("resize", size))

    async def wait_for_timeout(self, ms: int) -> None:
        self.actions.append(("wait_ms", ms))

    async def wait_for_selector(self, selector: str, *, state: str, timeout: int) -> None:  # noqa: ASYNC109
        self.actions.append(("wait_selector", selector, state, timeout))

    async def evaluate(self, script: str, arg: object = None) -> object:
        if arg is not None and isinstance(arg, dict) and "interactiveOnly" in arg:
            self.actions.append(("snapshot", arg))
            return list(self.snapshot_rows)
        self.actions.append(("evaluate", script))
        if self.evaluate_error is not None:
            raise self.evaluate_error
        return self.evaluate_result

    async def eval_on_selector(self, selector: str, script: str) -> object:
        self.actions.append(("eval_on_selector", selector, script))
        if self.evaluate_error is not None:
            raise self.evaluate_error
        return self.evaluate_result

    async def screenshot(self, *, type: str = "png", full_page: bool = False) -> bytes:  # noqa: A002
        self.actions.append(("screenshot", type, full_page))
        return PNG_BYTES

    async def pdf(self) -> bytes:
        self.actions.append(("pdf",))
        return self.pdf_bytes


class _FakeContext:
    def __init__(self, pages: list[_FakePage] | None = None) -> None:
        self.pages: list[_FakePage] = []
        self._listeners: dict[str, list[Any]] = {}
        self.routes: list[tuple[str, Any]] = []
        self.closed = False
        for page in pages or ():
            page.context = self
            self.pages.append(page)

    def on(self, event: str, handler: Any) -> None:  # noqa: ANN401
        self._listeners.setdefault(event, []).append(handler)

    async def route(self, pattern: str, handler: Any) -> None:  # noqa: ANN401
        self.routes.append((pattern, handler))

    async def new_page(self) -> _FakePage:
        page = _FakePage()
        page.context = self
        self.pages.append(page)
        for handler in list(self._listeners.get("page", ())):
            handler(page)
        return page

    def add_external_page(self, page: _FakePage) -> None:
        page.context = self
        self.pages.append(page)
        for handler in list(self._listeners.get("page", ())):
            handler(page)

    async def close(self) -> None:
        self.closed = True


class _FakeBrowser:
    def __init__(self, contexts: list[_FakeContext] | None = None) -> None:
        self.contexts: list[_FakeContext] = list(contexts or ())
        self.connected = True
        self.close_calls = 0

    def is_connected(self) -> bool:
        return self.connected

    async def new_context(self) -> _FakeContext:
        ctx = _FakeContext()
        self.contexts.append(ctx)
        return ctx

    async def close(self) -> None:
        self.close_calls += 1
        self.connected = False


class _FakePlaywrightManager:
    def __init__(
        self,
        *,
        profile_context: _FakeContext | None = None,
        cdp_browser: _FakeBrowser | None = None,
    ) -> None:
        self.profile_context = profile_context or _FakeContext()
        self.cdp_browser = cdp_browser or _FakeBrowser([_FakeContext()])
        self.launch_calls: list[dict[str, Any]] = []
        self.cdp_calls: list[tuple[str, int]] = []
        self.stopped = 0

    async def start(self) -> Any:  # noqa: ANN401
        manager = self

        class _Chromium:
            async def launch_persistent_context(self, **kwargs: object) -> _FakeContext:
                manager.launch_calls.append(kwargs)
                return manager.profile_context

            async def connect_over_cdp(self, endpoint: str, *, timeout: int = 90_000) -> _FakeBrowser:  # noqa: ASYNC109
                manager.cdp_calls.append((endpoint, timeout))
                return manager.cdp_browser

        class _PW:
            chromium = _Chromium()

            async def stop(self) -> None:
                manager.stopped += 1

        return _PW()


def _install_public_url_validator(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stub DNS lookups for example.com / example.org while keeping real IP/scheme safety checks."""
    original_getaddrinfo = socket.getaddrinfo

    def fake_getaddrinfo(host: str, port: object, *args: object, **kwargs: object) -> list[Any]:
        if host in {"example.com", "example.org", "app.example.com"}:
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", int(port or 80)))]
        return original_getaddrinfo(host, port, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)


@pytest.mark.asyncio
async def test_profile_mode_lazy_status_start_stop_restart_and_permanent_close(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Profile mode stays lazy until start/open, launches persistent context, restarts after stop, and forbids post-close."""
    managers = [_FakePlaywrightManager(), _FakePlaywrightManager()]
    launched_managers = list(managers)
    monkeypatch.setattr("mindroom.desktop.local_browser.async_playwright", lambda: launched_managers.pop(0))

    profile_dir = tmp_path / "managed-profile"
    provider = LocalPlaywrightDesktopBrowser(
        mode="profile",
        output_dir=tmp_path / "browser-out",
        profile_dir=profile_dir,
        headless=True,
    )

    # Lazy status & tabs never start Playwright.
    status = await provider.execute("status", {})
    assert status.payload["running"] is False
    assert status.payload["stable_targeting"] is True
    assert status.payload["mode"] == "profile"
    assert status.payload["supported_control_actions"] == list(STABLE_BROWSER_CONTROL_ACTIONS)
    assert status.payload["tabs"] == []
    assert provider.running is False
    assert managers[0].launch_calls == []

    tabs_before = await provider.execute("tabs", {})
    assert tabs_before.payload["running"] is False
    assert tabs_before.payload["tabs"] == []

    # Start launches persistent context with 0o700 profile dir and installs URL route guard.
    started = await provider.execute("start", {})
    assert started.payload["running"] is True
    assert started.payload["stable_targeting"] is True
    assert started.payload["tabCount"] == 1
    assert stat.S_IMODE(profile_dir.stat().st_mode) == 0o700
    assert managers[0].launch_calls[0]["user_data_dir"] == str(profile_dir.resolve())
    assert len(managers[0].profile_context.routes) == 1

    # Stop closes context and stops Playwright, remaining restartable.
    stopped = await provider.execute("stop", {})
    assert stopped.payload["running"] is False
    assert managers[0].profile_context.closed is True
    assert managers[0].stopped == 1

    restarted = await provider.execute("start", {})
    assert restarted.payload["running"] is True
    assert len(managers[1].launch_calls) == 1

    # Permanent close rejects all subsequent calls.
    await provider.close()
    assert provider.running is False
    assert managers[1].profile_context.closed is True
    with pytest.raises(PlaywrightBrowserError, match="closed"):
        await provider.execute("status", {})


@pytest.mark.asyncio
async def test_cdp_mode_attaches_existing_tabs_preserves_ids_and_disconnects_without_closing_contexts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """CDP mode connects to local loopback endpoint, assigns immutable IDs, and disconnects safely on stop."""
    page_a = _FakePage(url="https://example.com/a", title_text="Tab A")
    page_b = _FakePage(url="https://example.com/b", title_text="Tab B")
    context = _FakeContext([page_a, page_b])
    browser = _FakeBrowser([context])
    manager = _FakePlaywrightManager(cdp_browser=browser)
    monkeypatch.setattr("mindroom.desktop.local_browser.async_playwright", lambda: manager)

    provider = LocalPlaywrightDesktopBrowser(
        mode="cdp",
        output_dir=tmp_path / "browser-out",
        cdp_url="http://127.0.0.1:9222",
    )
    started = await provider.execute("start", {})
    assert started.payload["mode"] == "cdp"
    assert started.payload["provider"] == "local_playwright_cdp"
    assert started.payload["stable_targeting"] is True
    assert manager.cdp_calls == [("http://127.0.0.1:9222", 90_000)]

    tabs = started.payload["tabs"]
    assert isinstance(tabs, list)
    assert len(tabs) == 2
    id_a = tabs[0]["targetId"]
    id_b = tabs[1]["targetId"]
    assert id_a != id_b

    # Reorder pages inside the remote Chrome context and open a third tab externally.
    page_c = _FakePage(url="https://example.com/c", title_text="Tab C")
    context.pages[:] = [page_b, page_a]
    context.add_external_page(page_c)

    # Immutable IDs MUST still point to the exact original Page handles!
    focused = await provider.execute("focus", {"targetId": id_b})
    assert focused.payload["targetId"] == id_b
    assert focused.payload["url"] == "https://example.com/b"
    assert ("bring_to_front",) in page_b.actions
    assert ("bring_to_front",) not in page_a.actions

    # Stop disconnects CDP client (browser.close) WITHOUT closing the user's browser context.
    await provider.execute("stop", {})
    assert browser.close_calls == 1
    assert context.closed is False
    assert manager.stopped == 1


@pytest.mark.asyncio
async def test_closed_tab_fails_closed_without_touching_neighbor_tabs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Single Invariant: closing a tab fails closed for stale targetId and cleared active target without touching neighbors."""
    _install_public_url_validator(monkeypatch)
    page_a = _FakePage(url="https://example.com/a", title_text="A")
    page_b = _FakePage(url="https://example.com/b", title_text="B")
    context = _FakeContext([page_a, page_b])
    manager = _FakePlaywrightManager(profile_context=context)
    monkeypatch.setattr("mindroom.desktop.local_browser.async_playwright", lambda: manager)

    provider = LocalPlaywrightDesktopBrowser(mode="profile", output_dir=tmp_path, headless=True)
    started = await provider.execute("start", {})
    tabs = started.payload["tabs"]
    assert isinstance(tabs, list)
    id_a = tabs[0]["targetId"]
    id_b = tabs[1]["targetId"]

    await provider.execute("focus", {"targetId": id_a})
    await provider.execute("snapshot", {"targetId": id_a})
    page_b.actions.clear()

    # User closes Tab A externally.
    page_a.close_externally()

    # 1. Explicit stale targetId fails closed with PlaywrightBrowserError (pre-dispatch) and never touches Tab B.
    for action, params in (
        ("act", {"targetId": id_a, "request": {"kind": "click", "ref": "e1"}}),
        ("navigate", {"targetId": id_a, "targetUrl": "https://example.org"}),
        ("focus", {"targetId": id_a}),
        ("close", {"targetId": id_a}),
        ("dialog", {"targetId": id_a, "accept": True}),
        ("pdf", {"targetId": id_a}),
        ("snapshot", {"targetId": id_a}),
    ):
        with pytest.raises(PlaywrightBrowserError, match="not found or is already closed") as caught:
            await provider.execute(action, params)
        assert not isinstance(caught.value, PlaywrightActionOutcomeUnknownError)
    assert page_b.actions == []

    # 2. Omitting targetId after the active tab closed ALSO fails closed rather than silently jumping to Tab B.
    with pytest.raises(PlaywrightBrowserError, match="No live desktop browser tab is currently active"):
        await provider.execute("act", {"request": {"kind": "click", "ref": "#submit"}})
    assert page_b.actions == []

    # 3. Explicitly targeting surviving Tab B still works seamlessly!
    act_b = await provider.execute("act", {"targetId": id_b, "request": {"kind": "click", "ref": "#submit"}})
    assert act_b.payload["targetId"] == id_b
    assert ("click", "#submit", {}) in page_b.actions


@pytest.mark.asyncio
async def test_full_action_parity_act_dialog_console_snapshot_screenshot_pdf_navigate(  # noqa: PLR0915
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """LocalPlaywrightDesktopBrowser supports full host-parity actions with stable targetId binding."""
    _install_public_url_validator(monkeypatch)
    context = _FakeContext()
    manager = _FakePlaywrightManager(profile_context=context)
    monkeypatch.setattr("mindroom.desktop.local_browser.async_playwright", lambda: manager)

    provider = LocalPlaywrightDesktopBrowser(mode="profile", output_dir=tmp_path, headless=True)

    opened = await provider.execute("open", {"targetUrl": "https://example.com"})
    target_id = str(opened.payload["targetId"])
    page = context.pages[-1]
    assert opened.payload["url"] == "https://example.com"

    # Snapshot populates refs (e1 -> #submit, e2 -> #email).
    snap = await provider.execute("snapshot", {"targetId": target_id})
    assert snap.payload["targetId"] == target_id
    assert snap.payload["mode"] == "profile"
    assert "[e1] button: Submit" in str(snap.payload["snapshot"])

    aria_snap = await provider.execute("snapshot", {"targetId": target_id, "snapshotFormat": "aria"})
    assert aria_snap.payload["format"] == "aria"
    assert aria_snap.payload["count"] == 2

    # Screenshot returns validated BrowserImage without leaking files.
    shot = await provider.execute("screenshot", {"targetId": target_id, "ref": "e1", "type": "png"})
    assert shot.image is not None
    assert shot.image.content == PNG_BYTES
    assert shot.payload["selector"] == "#submit"

    # All act kinds dispatch to the bound page using resolved snapshot refs.
    await provider.execute(
        "act",
        {"targetId": target_id, "request": {"kind": "click", "ref": "e1", "doubleClick": True}},
    )
    await provider.execute(
        "act",
        {"targetId": target_id, "request": {"kind": "type", "ref": "e2", "text": "a@b.com", "submit": True}},
    )
    await provider.execute("act", {"targetId": target_id, "request": {"kind": "press", "key": "Escape"}})
    await provider.execute("act", {"targetId": target_id, "request": {"kind": "hover", "ref": "e1"}})
    await provider.execute(
        "act",
        {"targetId": target_id, "request": {"kind": "drag", "startRef": "e1", "endRef": "e2"}},
    )
    await provider.execute(
        "act",
        {"targetId": target_id, "request": {"kind": "select", "ref": "#country", "values": ["NL"]}},
    )
    await provider.execute(
        "act",
        {"targetId": target_id, "request": {"kind": "fill", "fields": [{"ref": "e2", "value": "x@y.com"}]}},
    )
    await provider.execute("act", {"targetId": target_id, "request": {"kind": "resize", "width": 1024, "height": 768}})
    await provider.execute("act", {"targetId": target_id, "request": {"kind": "wait", "timeMs": 10}})
    eval_res = await provider.execute(
        "act",
        {"targetId": target_id, "request": {"kind": "evaluate", "fn": "document.title"}},
    )
    assert eval_res.payload["result"] == "eval-ok"

    assert ("click", "#submit", {"click_count": 2}) in page.actions
    assert ("fill", "#email", "a@b.com") in page.actions
    assert ("locator_press", "#email", "Enter") in page.actions
    assert ("press", "Escape") in page.actions
    assert ("hover", "#submit") in page.actions
    assert ("drag", "#submit", "#email") in page.actions
    assert ("select", "#country", ["NL"]) in page.actions
    assert ("resize", {"width": 1024, "height": 768}) in page.actions
    assert ("wait_ms", 10) in page.actions

    # Conflicting targetIds fail closed before dispatch.
    with pytest.raises(PlaywrightBrowserError, match="Conflicting targetId"):
        await provider.execute(
            "act",
            {"targetId": target_id, "request": {"kind": "press", "key": "a", "targetId": "other"}},
        )

    # Dialog arming answers the next dialog on that bound tab.
    dialog_res = await provider.execute("dialog", {"targetId": target_id, "accept": True, "promptText": "yes"})
    assert dialog_res.payload["armed"] is True
    fake_dialog = SimpleNamespace(accept=AsyncMock(), dismiss=AsyncMock())
    page.emit("dialog", fake_dialog)
    await asyncio.sleep(0)
    fake_dialog.accept.assert_awaited_once_with("yes")

    # Console captures both console messages and uncaught page errors.
    page.emit("console", SimpleNamespace(type="warning", location={}, text="heads up"))
    page.emit("pageerror", PlaywrightError("boom"))
    console_res = await provider.execute("console", {"targetId": target_id, "level": "error"})
    entries = console_res.payload["entries"]
    assert isinstance(entries, list)
    assert len(entries) == 1
    assert "boom" in entries[0]["text"]

    # Navigate updates bound tab URL.
    nav = await provider.execute("navigate", {"targetId": target_id, "targetUrl": "https://example.org/next"})
    assert nav.payload["url"] == "https://example.org/next"
    assert nav.payload["targetId"] == target_id

    # PDF writes a 0o600 artifact inside output_dir/pdfs.
    pdf_res = await provider.execute("pdf", {"targetId": target_id})
    pdf_path = Path(str(pdf_res.payload["path"]))
    assert pdf_path.is_file()
    assert pdf_path.read_bytes() == PDF_BYTES
    assert stat.S_IMODE(pdf_path.stat().st_mode) == 0o600

    # Close closes the tab and removes it from tracking.
    closed = await provider.execute("close", {"targetId": target_id})
    assert closed.payload["targetId"] == target_id
    assert page.is_closed() is True


@pytest.mark.asyncio
async def test_url_and_private_network_security_policy(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """URL/scheme/private-network rules block unsafe destinations pre-dispatch and abort unsafe subresource fetches."""
    _install_public_url_validator(monkeypatch)
    context = _FakeContext([_FakePage(url="https://example.com")])
    manager = _FakePlaywrightManager(profile_context=context)
    monkeypatch.setattr("mindroom.desktop.local_browser.async_playwright", lambda: manager)

    strict = LocalPlaywrightDesktopBrowser(mode="profile", output_dir=tmp_path / "strict", headless=True)
    await strict.execute("start", {})

    for blocked in (
        "file:///etc/passwd",
        "javascript:alert(1)",
        "http://127.0.0.1:8080/admin",
        "http://169.254.169.254/latest/meta-data",
    ):
        with pytest.raises(PlaywrightBrowserError) as caught:
            await strict.execute("open", {"targetUrl": blocked})
        assert not isinstance(caught.value, PlaywrightActionOutcomeUnknownError)
        with pytest.raises(PlaywrightBrowserError) as nav_caught:
            await strict.execute("navigate", {"targetUrl": blocked})
        assert not isinstance(nav_caught.value, PlaywrightActionOutcomeUnknownError)

    # Route handler aborts blocked subresources and continues public ones.
    _, route_handler = context.routes[0]
    blocked_route = SimpleNamespace(
        request=SimpleNamespace(url="http://127.0.0.1:8080/secret"),
        abort=AsyncMock(),
        continue_=AsyncMock(),
    )
    await route_handler(blocked_route)
    blocked_route.abort.assert_awaited_once_with("blockedbyclient")
    blocked_route.continue_.assert_not_awaited()

    public_route = SimpleNamespace(
        request=SimpleNamespace(url="https://example.com/app.js"),
        abort=AsyncMock(),
        continue_=AsyncMock(),
    )
    await route_handler(public_route)
    public_route.continue_.assert_awaited_once()

    # With allow_private_networks=True, loopback is permitted while file:// and metadata stay blocked.
    private_ctx = _FakeContext([_FakePage(url="about:blank")])
    monkeypatch.setattr(
        "mindroom.desktop.local_browser.async_playwright",
        lambda: _FakePlaywrightManager(profile_context=private_ctx),
    )
    permissive = LocalPlaywrightDesktopBrowser(
        mode="profile",
        output_dir=tmp_path / "private",
        allow_private_networks=True,
        headless=True,
    )
    opened_local = await permissive.execute("open", {"targetUrl": "http://127.0.0.1:3000/dashboard"})
    assert opened_local.payload["url"] == "http://127.0.0.1:3000/dashboard"
    with pytest.raises(PlaywrightBrowserError):
        await permissive.execute("navigate", {"targetUrl": "file:///etc/passwd"})
    with pytest.raises(PlaywrightBrowserError):
        await permissive.execute("navigate", {"targetUrl": "http://169.254.169.254/latest/meta-data"})


@pytest.mark.asyncio
async def test_scoped_upload_enforces_desktop_filesystem_boundary_and_cleans_staging(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Scoped upload allows only regular files inside pinned desktop roots, blocks symlinks/escapes, and cleans staging."""
    allowed_dir = tmp_path / "allowed"
    allowed_dir.mkdir()
    secret_dir = tmp_path / "secret"
    secret_dir.mkdir()
    invoice = allowed_dir / "invoice.pdf"
    invoice.write_bytes(b"invoice-bytes")
    secret = secret_dir / "key.pem"
    secret.write_bytes(b"top-secret")
    symlink_escape = allowed_dir / "escape.pem"
    symlink_escape.symlink_to(secret)

    page = _FakePage(url="https://example.com/upload")
    context = _FakeContext([page])
    monkeypatch.setattr(
        "mindroom.desktop.local_browser.async_playwright",
        lambda: _FakePlaywrightManager(profile_context=context),
    )

    # Without DesktopFilesystem configured, upload fails closed.
    no_fs = LocalPlaywrightDesktopBrowser(mode="profile", output_dir=tmp_path / "no-fs", headless=True)
    started_no_fs = await no_fs.execute("start", {})
    with pytest.raises(PlaywrightBrowserError, match="desktop file access"):
        await no_fs.execute(
            "upload",
            {
                "targetId": started_no_fs.payload["tabs"][0]["targetId"],
                "paths": [str(invoice)],
                "ref": "input[type=file]",
            },
        )
    await no_fs.close()

    # With DesktopFilesystem, allowed file uploads and stages safely; outside paths and symlinks fail closed.
    filesystem = DesktopFilesystem((allowed_dir,))
    try:
        page2 = _FakePage(url="https://example.com/upload")
        monkeypatch.setattr(
            "mindroom.desktop.local_browser.async_playwright",
            lambda: _FakePlaywrightManager(profile_context=_FakeContext([page2])),
        )
        provider = LocalPlaywrightDesktopBrowser(
            mode="profile",
            output_dir=tmp_path / "with-fs",
            filesystem=filesystem,
            headless=True,
        )
        started = await provider.execute("start", {})
        target_id = str(started.payload["tabs"][0]["targetId"])

        for bad_path in (
            str(secret),
            str(symlink_escape),
            "invoice.pdf",
            str(allowed_dir / ".." / "secret" / "key.pem"),
        ):
            with pytest.raises(PlaywrightBrowserError) as caught:
                await provider.execute(
                    "upload",
                    {"targetId": target_id, "paths": [bad_path], "ref": "input[type=file]"},
                )
            assert not isinstance(caught.value, PlaywrightActionOutcomeUnknownError)

        uploaded = await provider.execute(
            "upload",
            {"targetId": target_id, "paths": [str(invoice.resolve())], "ref": "input[type=file]"},
        )
        assert uploaded.payload["paths"] == [str(invoice.resolve())]
        upload_records = [entry for entry in page2.actions if entry[0] == "upload"]
        assert len(upload_records) == 1
        staged_paths = upload_records[0][2]
        assert isinstance(staged_paths, list)
        staged_file = Path(staged_paths[0])
        assert staged_file.is_file()
        assert upload_records[0][3] == {"invoice.pdf": b"invoice-bytes"}

        # Closing the tab cleans up the staged temporary upload copy.
        await provider.execute("close", {"targetId": target_id})
        assert not staged_file.exists()
        await provider.close()
    finally:
        filesystem.close()


@pytest.mark.asyncio
async def test_post_dispatch_control_failure_reports_unknown_outcome(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Playwright errors during dispatched control actions surface PlaywrightActionOutcomeUnknownError."""
    _install_public_url_validator(monkeypatch)
    page = _FakePage(url="https://example.com")
    page.goto_error = PlaywrightError("net::ERR_CONNECTION_RESET")
    monkeypatch.setattr(
        "mindroom.desktop.local_browser.async_playwright",
        lambda: _FakePlaywrightManager(profile_context=_FakeContext([page])),
    )
    provider = LocalPlaywrightDesktopBrowser(mode="profile", output_dir=tmp_path, headless=True)
    started = await provider.execute("start", {})
    target_id = str(started.payload["tabs"][0]["targetId"])

    with pytest.raises(PlaywrightActionOutcomeUnknownError, match="ERR_CONNECTION_RESET"):
        await provider.execute("navigate", {"targetId": target_id, "targetUrl": "https://example.org"})

    # Bare return statement in evaluate is a clean validation error, not unknown outcome.
    page.evaluate_error = PlaywrightError("SyntaxError: Illegal return statement")
    with pytest.raises(PlaywrightBrowserError, match="not a bare return statement") as caught:
        await provider.execute("act", {"targetId": target_id, "request": {"kind": "evaluate", "fn": "return 1"}})
    assert not isinstance(caught.value, PlaywrightActionOutcomeUnknownError)


def test_cdp_validation_and_provider_factory(tmp_path: Path) -> None:
    """LocalPlaywrightDesktopBrowser rejects non-local CDP URLs, and factory selects the right provider per mode."""
    with pytest.raises(ValueError, match="localhost"):
        LocalPlaywrightDesktopBrowser(mode="cdp", output_dir=tmp_path, cdp_url="http://192.168.1.50:9222")
    with pytest.raises(ValueError, match="cdp_url"):
        LocalPlaywrightDesktopBrowser(mode="cdp", output_dir=tmp_path)

    ext = build_desktop_browser_provider(NativeBrowserConfig(enabled=True), output_dir=tmp_path)
    assert isinstance(ext, PlaywrightMCPBrowserProvider)
    assert browser_provider_capabilities(ext)["stable_targeting"] is False
    assert browser_provider_capabilities(ext)["mode"] == "extension"

    prof = build_desktop_browser_provider(NativeBrowserConfig(enabled=True, mode="profile"), output_dir=tmp_path)
    assert isinstance(prof, LocalPlaywrightDesktopBrowser)
    assert browser_provider_capabilities(prof)["stable_targeting"] is True
    assert browser_provider_capabilities(prof)["mode"] == "profile"

    cdp = build_desktop_browser_provider(
        NativeBrowserConfig(enabled=True, mode="cdp", cdp_url="http://127.0.0.1:9222"),
        output_dir=tmp_path,
    )
    assert isinstance(cdp, LocalPlaywrightDesktopBrowser)
    assert browser_provider_capabilities(cdp)["stable_targeting"] is True
    assert browser_provider_capabilities(cdp)["mode"] == "cdp"
