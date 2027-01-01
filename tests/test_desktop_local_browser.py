"""Tests for stable-identity local Playwright desktop browser control."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import re
import shutil
import socket
import stat
import sys
import time
from contextlib import AsyncExitStack, asynccontextmanager, nullcontext, suppress
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock, Mock, call

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable
    from contextlib import AbstractContextManager

    from playwright.async_api import CDPSession, Frame

    type _TargetOperation = Callable[[CDPSession, Frame | None], Awaitable[object]]

import httpx
import pytest
from playwright._impl.connection import Connection
from playwright._impl.transport import PipeTransport
from playwright.async_api import Browser, async_playwright
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import TimeoutError as PlaywrightTimeoutError

from mindroom.browser import page_act, page_act_schema, page_forms, page_snapshot
from mindroom.browser import page_controller as pc
from mindroom.browser.cdp_targeting import ResolvedRef
from mindroom.browser.destination_proxy import PROXIED_WEBRTC_ONLY_ARG, RELAY_ONLY_PROXY_BYPASS
from mindroom.browser.fetch_guard import (
    continue_or_abort_browser_fetch,
    continue_or_abort_browser_websocket,
    validate_browser_websocket_url,
)
from mindroom.browser.input_authority import BROWSER_INPUT_GUARD, BrowserInputDeniedError, BrowserInputGuard
from mindroom.browser.page_snapshot import friendly_playwright_browser_error_message, give_chromium_a_short_tmpdir
from mindroom.desktop.browser_contract import (
    MAX_RESULT_CHARS,
    MAX_RESULT_JSON_BYTES,
    STABLE_BROWSER_CONTROL_ACTIONS,
    PlaywrightActionOutcomeUnknownError,
    PlaywrightBrowserError,
    browser_provider_capabilities,
    truncate_result_text,
)
from mindroom.desktop.browser_extension_hub import BrowserExtensionHub, ExtensionPeer
from mindroom.desktop.extension_cdp_relay import ExtensionCDPRelay
from mindroom.desktop.filesystem import DesktopFilesystem
from mindroom.desktop.local_browser import _LocalPlaywrightDesktopBrowser, build_desktop_browser_provider
from mindroom.desktop.local_browser_runtime import (
    CDPTabProvenance,
    local_browser_runtime_available,
    resolve_local_cdp_ws_url,
    start_local_playwright,
)
from mindroom.desktop.native_config import NativeBrowserConfig
from mindroom.outbound_http.server_fetch import ServerFetchUrlError
from scripts.testing.pytest_probe import ignore_harness_spawns
from tests.support.playwright_browser import (
    SharedChromium,
    playwright_driver_only,  # noqa: F401 - pytest fixture
)

pytestmark = pytest.mark.usefixtures("playwright_driver_only")

PNG_BYTES = b"\x89PNG\r\n\x1a\nfake-png-bytes"
PDF_BYTES = b"%PDF-1.4\nfake-pdf\n%%EOF"


@pytest.mark.parametrize(("limit", "expected"), [(0, ""), (1, "…"), (2, "\n…"), (4, "ab\n…")])
def test_truncate_result_text_counts_suffix(limit: int, expected: str) -> None:
    """A transport truncation marker never overruns even a tiny character budget."""
    assert truncate_result_text("abcdef", max_chars=limit) == expected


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
    def __init__(
        self,
        *,
        url: str = "about:blank",
        title_text: str = "Untitled",
        opener_page: _FakePage | None = None,
    ) -> None:
        self.url = url
        self._opener_page = opener_page
        self._title = title_text
        self._closed = False
        self._listeners: dict[str, list[Any]] = {}
        self._once_listeners: dict[str, list[Any]] = {}
        self.routes: list[tuple[str, Any]] = []
        self.ws_routes: list[tuple[Any, Any]] = []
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
        self.main_frame = self
        self.frames = [self]
        self.init_scripts: list[str] = []

    def on(self, event: str, handler: Any) -> None:  # noqa: ANN401
        self._listeners.setdefault(event, []).append(handler)

    def once(self, event: str, handler: Any) -> None:  # noqa: ANN401
        self._once_listeners.setdefault(event, []).append(handler)

    def remove_listener(self, event: str, handler: Any) -> None:  # noqa: ANN401
        for store in (self._listeners, self._once_listeners):
            handlers = store.get(event)
            if handlers and handler in handlers:
                handlers.remove(handler)

    def emit(self, event: str, payload: Any = None) -> None:  # noqa: ANN401
        for handler in list(self._listeners.get(event, ())):
            handler(payload)
        once_handlers = list(self._once_listeners.pop(event, ()))
        for handler in once_handlers:
            handler(payload)

    async def route(self, pattern: str, handler: Any) -> None:  # noqa: ANN401
        self.routes.append((pattern, handler))

    async def route_web_socket(self, pattern: Any, handler: Any) -> None:  # noqa: ANN401
        self.ws_routes.append((pattern, handler))

    async def add_init_script(self, script: str) -> None:
        self.init_scripts.append(script)

    async def opener(self) -> _FakePage | None:
        return self._opener_page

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
        self.browser: _FakeBrowser | None = None
        for page in pages or ():
            page.context = self
            self.pages.append(page)

    def on(self, event: str, handler: Any) -> None:  # noqa: ANN401
        self._listeners.setdefault(event, []).append(handler)

    def emit(self, event: str, payload: Any = None) -> None:  # noqa: ANN401
        for handler in list(self._listeners.get(event, ())):
            handler(payload)

    async def route(self, pattern: str, handler: Any) -> None:  # noqa: ANN401
        self.routes.append((pattern, handler))

    async def new_cdp_session(self, _page: _FakePage) -> Any:  # noqa: ANN401
        return SimpleNamespace(
            send=AsyncMock(return_value={"targetInfo": {"targetId": str(id(_page))}, "result": {"value": True}}),
            detach=AsyncMock(),
            on=Mock(),
        )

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
        self._listeners: dict[str, list[Any]] = {}

    def on(self, event: str, handler: Any) -> None:  # noqa: ANN401
        self._listeners.setdefault(event, []).append(handler)

    def emit(self, event: str, payload: Any = None) -> None:  # noqa: ANN401
        for handler in list(self._listeners.get(event, ())):
            handler(payload)

    def is_connected(self) -> bool:
        return self.connected

    async def new_browser_cdp_session(self) -> SimpleNamespace:
        return SimpleNamespace(send=AsyncMock(), detach=AsyncMock(), on=Mock())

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
        chromium_executable_path: str | None = None,
    ) -> None:
        self.profile_context = profile_context or _FakeContext()
        self.cdp_browser = cdp_browser or _FakeBrowser([_FakeContext()])
        self.chromium_executable_path = chromium_executable_path
        self.launch_calls: list[dict[str, Any]] = []
        self.cdp_calls: list[tuple[str, int, bool | None]] = []
        self.stopped = 0

    async def start(self) -> Any:  # noqa: ANN401
        manager = self

        class _Chromium:
            executable_path = manager.chromium_executable_path

            async def launch_persistent_context(self, **kwargs: object) -> _FakeContext:
                manager.launch_calls.append(kwargs)
                return manager.profile_context

            async def connect_over_cdp(
                self,
                endpoint: str,
                *,
                timeout: int = 90_000,  # noqa: ASYNC109
                no_defaults: bool | None = None,
            ) -> _FakeBrowser:
                manager.cdp_calls.append((endpoint, timeout, no_defaults))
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


def _patch_cdp_version_response(monkeypatch: pytest.MonkeyPatch, response: httpx.Response) -> None:
    """Stub httpx.AsyncClient.get used by resolve_local_cdp_ws_url."""

    class _FakeAsyncClient:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs

        async def __aenter__(self) -> _FakeAsyncClient:
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

        async def get(self, _url: str) -> httpx.Response:
            assert self.kwargs.get("follow_redirects") is False
            assert self.kwargs.get("trust_env") is False
            return response

    monkeypatch.setattr("mindroom.desktop.local_browser_runtime.httpx.AsyncClient", _FakeAsyncClient)


@pytest.mark.asyncio
async def test_profile_mode_lazy_status_start_stop_restart_and_permanent_close(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Profile mode stays lazy until start/open, launches through BrowserDestinationProxy, restarts after stop, and forbids post-close."""
    managers = [_FakePlaywrightManager(), _FakePlaywrightManager()]
    launched_managers = list(managers)
    monkeypatch.setattr("mindroom.desktop.local_browser._async_playwright", lambda: launched_managers.pop(0))

    profile_dir = tmp_path / "managed-profile"
    provider = _LocalPlaywrightDesktopBrowser(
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

    # Start launches persistent context through BrowserDestinationProxy with WebRTC UDP disabled and <-loopback>.
    started = await provider.execute("start", {})
    assert started.payload["running"] is True
    assert started.payload["stable_targeting"] is True
    assert started.payload["tabCount"] == 1
    assert stat.S_IMODE(profile_dir.stat().st_mode) == 0o700
    launch_kwargs = managers[0].launch_calls[0]
    assert launch_kwargs["user_data_dir"] == str(profile_dir.resolve())
    assert launch_kwargs["args"] == [PROXIED_WEBRTC_ONLY_ARG]
    assert launch_kwargs["chromium_sandbox"] is True
    assert launch_kwargs["proxy"]["bypass"] == RELAY_ONLY_PROXY_BYPASS
    assert str(launch_kwargs["proxy"]["server"]).startswith("socks5://127.0.0.1:")
    assert provider._destination_proxy is not None
    assert len(managers[0].profile_context.routes) == 1

    # Stop closes context, proxy, and Playwright, remaining restartable.
    stopped = await provider.execute("stop", {})
    assert stopped.payload["running"] is False
    assert managers[0].profile_context.closed is True
    assert managers[0].stopped == 1
    assert provider._destination_proxy is None

    restarted = await provider.execute("start", {})
    assert restarted.payload["running"] is True
    assert len(managers[1].launch_calls) == 1

    # Permanent close rejects all subsequent calls.
    await provider.close()
    assert provider.running is False
    assert managers[1].profile_context.closed is True
    assert provider._destination_proxy is None
    with pytest.raises(PlaywrightBrowserError, match="closed"):
        await provider.execute("status", {})


@pytest.mark.asyncio
async def test_profile_mode_external_chromium_quit_resets_dead_context_and_relaunches(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """When the user quits the dedicated profile Chromium window externally, provider detects it and relaunches cleanly."""
    ctx_1 = _FakeContext()
    ctx_2 = _FakeContext()
    ctx_2.browser = _FakeBrowser([ctx_2])
    ctx_3 = _FakeContext()
    managers = [
        _FakePlaywrightManager(profile_context=ctx_1),
        _FakePlaywrightManager(profile_context=ctx_2),
        _FakePlaywrightManager(profile_context=ctx_3),
    ]
    queue = list(managers)
    monkeypatch.setattr("mindroom.desktop.local_browser._async_playwright", lambda: queue.pop(0))

    provider = _LocalPlaywrightDesktopBrowser(mode="profile", output_dir=tmp_path, headless=True)
    await provider.execute("start", {})
    assert provider.running is True

    # 1. Context emits "close" on external quit -> immediately marks not running and cleans up dead handles.
    ctx_1.emit("close", ctx_1)
    await asyncio.sleep(0)
    assert provider.running is False
    assert managers[0].stopped == 1
    status = await provider.execute("status", {})
    assert status.payload["running"] is False
    assert status.payload["tabs"] == []

    # Next start relaunches a fresh context cleanly instead of failing with unknown outcome.
    restarted = await provider.execute("start", {})
    assert restarted.payload["running"] is True
    assert len(managers[1].launch_calls) == 1

    # 2. Even without a "close" event, browser.is_connected() == False marks the context dead and relaunches cleanly.
    assert ctx_2.browser is not None
    ctx_2.browser.connected = False
    assert provider.running is False
    relaunched = await provider.execute("start", {})
    assert relaunched.payload["running"] is True
    assert len(managers[2].launch_calls) == 1
    await provider.close()


@pytest.mark.asyncio
async def test_cdp_mode_attaches_existing_tabs_preserves_ids_and_does_not_disrupt_user_tabs(  # noqa: PLR0915
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """CDP mode resolves loopback /json/version, never globally routes or auto-dismisses user tabs, and disconnects safely."""
    _install_public_url_validator(monkeypatch)
    _patch_cdp_version_response(
        monkeypatch,
        httpx.Response(
            200,
            json={"webSocketDebuggerUrl": "ws://127.0.0.1:9222/devtools/browser/abc"},
        ),
    )
    page_a = _FakePage(url="http://localhost:3000/user-app", title_text="User Local App")
    page_b = _FakePage(url="https://example.com/b", title_text="Tab B")
    context = _FakeContext([page_a, page_b])
    browser = _FakeBrowser([context])
    manager = _FakePlaywrightManager(cdp_browser=browser)
    monkeypatch.setattr("mindroom.desktop.local_browser._async_playwright", lambda: manager)

    provider = _LocalPlaywrightDesktopBrowser(
        mode="cdp",
        output_dir=tmp_path / "browser-out",
        cdp_url="http://127.0.0.1:9222",
    )
    started = await provider.execute("start", {})
    assert started.payload["mode"] == "cdp"
    assert started.payload["provider"] == "local_playwright_cdp"
    assert started.payload["stable_targeting"] is True
    assert started.payload["cdp_policy"] == "explicit_navigations_and_bridge_owned_tabs"
    # Must pass the validated ws:// URL from /json/version, NOT raw http://!
    assert manager.cdp_calls == [("ws://127.0.0.1:9222/devtools/browser/abc", 90_000, True)]
    # CDP attach leaves active_target_id unset so untargeted mutations cannot hit a random user tab.
    assert started.payload["activeTargetId"] is None
    with pytest.raises(PlaywrightBrowserError, match="No live desktop browser tab is currently active"):
        await provider.execute("act", {"request": {"kind": "press", "key": "Escape"}})
    # Passive context-level dialog listener prevents Playwright auto-dismiss/beforeunload auto-accept.
    assert len(context._listeners.get("dialog", ())) == 1

    # Pre-existing user context MUST NOT have any catch-all HTTP or WebSocket route installed!
    assert context.routes == []
    assert page_a.routes == []
    assert page_b.routes == []
    assert page_a.ws_routes == []
    assert page_b.ws_routes == []

    # Pre-existing user tab MUST NOT auto-dismiss the user's own dialogs; passive observer records and clears on close.
    user_dialog = SimpleNamespace(
        type="alert",
        message="User alert",
        default_value="",
        accept=AsyncMock(),
        dismiss=AsyncMock(),
    )
    page_a.emit("dialog", user_dialog)
    await asyncio.sleep(0)
    user_dialog.dismiss.assert_not_awaited()
    user_dialog.accept.assert_not_awaited()
    page_a.emit("dialogclosed", user_dialog)

    tabs = started.payload["tabs"]
    assert isinstance(tabs, list)
    assert len(tabs) == 2
    id_a = tabs[0]["targetId"]
    id_b = tabs[1]["targetId"]
    assert id_a != id_b

    # Explicitly arming dialog on a user tab handles ONLY that one dialog (one-shot), leaving later user dialogs untouched.
    await provider.execute("dialog", {"targetId": id_a, "accept": True, "promptText": "confirm"})
    armed_dialog = SimpleNamespace(
        type="prompt",
        message="Armed",
        default_value="",
        accept=AsyncMock(),
        dismiss=AsyncMock(),
    )
    page_a.emit("dialog", armed_dialog)
    await asyncio.sleep(0)
    armed_dialog.accept.assert_awaited_once_with("confirm")

    later_user_dialog = SimpleNamespace(
        type="confirm",
        message="Later",
        default_value="",
        accept=AsyncMock(),
        dismiss=AsyncMock(),
    )
    page_a.emit("dialog", later_user_dialog)
    await asyncio.sleep(0)
    later_user_dialog.dismiss.assert_not_awaited()
    later_user_dialog.accept.assert_not_awaited()
    page_a.emit("dialogclosed", later_user_dialog)

    # Invoking the passive context-level dialog listener directly takes no action on the user's dialog.
    context.emit("dialog", user_dialog)
    await asyncio.sleep(0)
    user_dialog.dismiss.assert_not_awaited()
    user_dialog.accept.assert_not_awaited()

    # Opening a bridge-owned tab installs page-scoped HTTP + WebSocket routes and dialog handler on ONLY that new tab.
    opened = await provider.execute("open", {"targetUrl": "https://example.com/agent"})
    owned_page = context.pages[-1]
    assert context.routes == []
    assert len(owned_page.routes) == 1
    assert len(owned_page.ws_routes) == 1
    owned_ws_route = SimpleNamespace(
        url="ws://127.0.0.1:8080/internal",
        close=AsyncMock(),
        connect_to_server=Mock(),
    )
    await owned_page.ws_routes[0][1](owned_ws_route)
    owned_ws_route.close.assert_awaited_once_with(code=1008, reason="Destination blocked")
    owned_ws_route.connect_to_server.assert_not_called()

    owned_dialog = SimpleNamespace(
        type="alert",
        message="Owned alert",
        default_value="",
        accept=AsyncMock(),
        dismiss=AsyncMock(),
    )
    owned_page.emit("dialog", owned_dialog)
    await asyncio.sleep(0)
    owned_dialog.dismiss.assert_not_awaited()
    owned_dialog.accept.assert_not_awaited()
    owned_tab = provider.registry.tabs[str(opened.payload["targetId"])]
    assert owned_tab.active_dialog is not None
    assert owned_tab.active_dialog.dialog is owned_dialog
    owned_page.emit("dialogclosed", owned_dialog)
    assert owned_tab.active_dialog is None
    assert opened.payload["url"] == "https://example.com/agent"

    # Reorder pages inside the remote Chrome context and open another tab externally.
    page_c = _FakePage(url="https://example.com/c", title_text="Tab C")
    context.pages[:] = [page_b, page_a, owned_page]
    context.add_external_page(page_c)

    # Immutable IDs MUST still point to the exact original Page handles!
    focused = await provider.execute("focus", {"targetId": id_b})
    assert focused.payload["targetId"] == id_b
    assert focused.payload["url"] == "https://example.com/b"
    assert ("bring_to_front",) in page_b.actions
    assert ("bring_to_front",) not in page_a.actions

    # Sequential explicit navigate and act select the tab for the next implicit call.
    await provider.execute(
        "navigate",
        {"targetId": id_a, "targetUrl": "https://example.com/new", "observation": "none"},
    )
    assert (await provider.execute("tabs", {})).payload["activeTargetId"] == id_a
    await provider.execute("act", {"request": {"targetId": id_b, "kind": "wait", "timeMs": 1}, "observation": "none"})
    implicit = await provider.execute("act", {"request": {"kind": "press", "key": "Enter"}, "observation": "none"})
    assert implicit.payload["targetId"] == id_b
    assert ("press", "Enter") not in page_a.actions

    # Stop disconnects CDP client (browser.close) WITHOUT closing the user's browser context.
    await provider.execute("stop", {})
    assert browser.close_calls == 1
    assert context.closed is False
    assert manager.stopped == 1


@pytest.mark.asyncio
async def test_cdp_json_version_rejects_redirects_and_non_loopback_websocket_urls(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """CDP /json/version discovery fails closed on HTTP redirects and non-loopback or non-ws webSocketDebuggerUrl."""
    # 1. Redirect is refused before connect_over_cdp.
    _patch_cdp_version_response(
        monkeypatch,
        httpx.Response(302, headers={"Location": "http://169.254.169.254/latest/meta-data"}),
    )
    with pytest.raises(PlaywrightBrowserError, match="redirect"):
        await resolve_local_cdp_ws_url("http://127.0.0.1:9222")

    # 2. Non-loopback webSocketDebuggerUrl is refused.
    for forged in (
        "ws://attacker.example:9222/devtools/browser/1",
        "ws://192.168.1.50:9222/devtools/browser/1",
        "ws://169.254.169.254:9222/devtools/browser/1",
        "http://127.0.0.1:9222/not-a-websocket",
    ):
        _patch_cdp_version_response(monkeypatch, httpx.Response(200, json={"webSocketDebuggerUrl": forged}))
        with pytest.raises(PlaywrightBrowserError, match="webSocketDebuggerUrl"):
            await resolve_local_cdp_ws_url("http://127.0.0.1:9222")

    # 3. Direct ws:// loopback URL is accepted without hitting HTTP.
    assert await resolve_local_cdp_ws_url("ws://127.0.0.1:9222/devtools/browser/1") == (
        "ws://127.0.0.1:9222/devtools/browser/1"
    )

    # 4. In LocalPlaywrightDesktopBrowser, redirect fails closed before Playwright even starts!
    _patch_cdp_version_response(monkeypatch, httpx.Response(302, headers={"Location": "http://evil.example"}))
    manager = _FakePlaywrightManager()
    monkeypatch.setattr("mindroom.desktop.local_browser._async_playwright", lambda: manager)
    provider = _LocalPlaywrightDesktopBrowser(mode="cdp", output_dir=tmp_path, cdp_url="http://127.0.0.1:9222")
    with pytest.raises(PlaywrightBrowserError, match="redirect") as caught:
        await provider.execute("start", {})
    assert not isinstance(caught.value, PlaywrightActionOutcomeUnknownError)
    assert manager.cdp_calls == []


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
    monkeypatch.setattr("mindroom.desktop.local_browser._async_playwright", lambda: manager)

    provider = _LocalPlaywrightDesktopBrowser(mode="profile", output_dir=tmp_path, headless=True)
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
    await provider.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("capture", ["ai", "aria", "observation"])
async def test_snapshot_json_byte_clipping_invalidates_diff_baseline(tmp_path: Path, capture: str) -> None:
    """JSON-escaped rows can exceed the transport budget well before the character limit."""
    page = _FakePage()
    page.snapshot_rows = [{"selector": f"#button-{i}", "role": "button", "name": "界" * 100} for i in range(50)]
    provider = _LocalPlaywrightDesktopBrowser(mode="profile", output_dir=tmp_path)
    provider._context = _FakeContext([page])
    await provider.sync_contexts()
    [target_id] = provider.registry.tabs
    fmt = "aria" if capture == "aria" else "ai"
    field = "elements" if fmt == "aria" else "snapshot"
    full = await page_snapshot.capture_snapshot(
        page_snapshot.BrowserTabState(target_id, page),
        snapshot_format=fmt,
        max_chars=MAX_RESULT_CHARS,
    )
    assert full["count"] == 50
    assert len(json.dumps(full[field], ensure_ascii=False)) < MAX_RESULT_CHARS
    assert len(json.dumps(full[field])) > MAX_RESULT_JSON_BYTES

    snapshot_params = {"targetId": target_id, "snapshotFormat": fmt, "diff": True}
    try:
        if capture == "observation":
            reply = await provider.execute(
                "act",
                {"targetId": target_id, "request": {"kind": "wait", "timeMs": 1}, "observation": "snapshot"},
            )
            assert reply.payload["snapshotWarning"] == full["warning"]
        else:
            reply = await provider.execute("snapshot", snapshot_params)
            assert reply.payload["warning"] == full["warning"]
        assert reply.payload[field] != full[field]
        assert len(json.dumps(reply.payload[field], separators=(",", ":"))) <= MAX_RESULT_JSON_BYTES
        following = await provider.execute("snapshot", snapshot_params)
        assert following.payload["diff"] is False
    finally:
        await provider.close()


@pytest.mark.asyncio
async def test_scoped_snapshot_retries_a_stale_session_on_the_same_target(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A CDP handle can close without closing the requested tab or changing the selected tab."""
    page = _FakePage(url="https://example.com/fixture")
    other = _FakePage(url="https://example.com/other")
    context = _FakeContext([page, other])
    monkeypatch.setattr(
        "mindroom.desktop.local_browser._async_playwright",
        lambda: _FakePlaywrightManager(profile_context=context),
    )
    provider = _LocalPlaywrightDesktopBrowser(mode="profile", output_dir=tmp_path, headless=True)
    started = await provider.execute("start", {})
    fixture_id, other_id = (tab["targetId"] for tab in started.payload["tabs"])
    provider.registry.active_target_id = other_id
    stale = PlaywrightError("Target page, context or browser has been closed")
    evaluate = AsyncMock(side_effect=[stale, page.snapshot_rows])
    monkeypatch.setattr(page, "evaluate", evaluate)
    try:
        result = await provider.execute("snapshot", {"targetId": fixture_id, "selector": "main"})
        assert result.payload["targetId"] == fixture_id
        assert "Submit" in str(result.payload["snapshot"])
        assert evaluate.await_count == 2
        assert all(call.args[1]["selector"] == "main" for call in evaluate.await_args_list)
        assert not any(action[0] == "snapshot" for action in other.actions)
    finally:
        await provider.close()


@pytest.mark.asyncio
async def test_full_action_parity_act_dialog_console_snapshot_screenshot_pdf_navigate(  # noqa: PLR0915
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """LocalPlaywrightDesktopBrowser supports full host-parity actions with stable targetId binding."""
    _install_public_url_validator(monkeypatch)
    context = _FakeContext()
    manager = _FakePlaywrightManager(profile_context=context)
    monkeypatch.setattr("mindroom.desktop.local_browser._async_playwright", lambda: manager)

    provider = _LocalPlaywrightDesktopBrowser(mode="profile", output_dir=tmp_path, headless=True)

    opened = await provider.execute("open", {"targetUrl": "https://example.com"})
    target_id = str(opened.payload["targetId"])
    page = context.pages[-1]
    assert opened.payload["url"] == "https://example.com"
    assert ("bring_to_front",) not in page.actions
    assert "[e1] button: Submit" in str(opened.payload["snapshot"])
    assert opened.payload["diff"] is False

    # Explicit snapshot defaults to full element list (diff=False); diff=True opts into compact delta.
    snap = await provider.execute("snapshot", {"targetId": target_id})
    assert snap.payload["targetId"] == target_id
    assert snap.payload["mode"] == "profile"
    assert snap.payload["diff"] is False
    assert "[e1] button: Submit" in str(snap.payload["snapshot"])
    diff_snap = await provider.execute("snapshot", {"targetId": target_id, "diff": True})
    assert diff_snap.payload["diff"] is True
    assert "no changes" in str(diff_snap.payload["snapshot"])
    assert "Pass diff=false for full element list." in str(diff_snap.payload["snapshot"])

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
    assert "snapshot" not in eval_res.payload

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
    fake_dialog = SimpleNamespace(
        type="prompt",
        message="ok?",
        default_value="",
        accept=AsyncMock(),
        dismiss=AsyncMock(),
    )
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

    # Navigate updates bound tab URL and returns a full snapshot by default (resetting diff baseline).
    nav = await provider.execute("navigate", {"targetId": target_id, "targetUrl": "https://example.org/next"})
    assert nav.payload["url"] == "https://example.org/next"
    assert nav.payload["targetId"] == target_id
    assert nav.payload["diff"] is False
    assert "[e1] button: Submit" in str(nav.payload["snapshot"])

    # Explicit focus=True on open activates the tab, and observation="none" omits snapshot; closing closes warm CDP.
    fg_opened = await provider.execute(
        "open",
        {"targetUrl": "https://example.org/fg", "focus": True, "observation": "none"},
    )
    fg_id = str(fg_opened.payload["targetId"])
    fg_tab = provider.registry.tabs[fg_id]
    assert ("bring_to_front",) in fg_tab.page.actions
    assert "snapshot" not in fg_opened.payload
    fg_tab.cdp_session._session = SimpleNamespace(detach=AsyncMock())  # type: ignore[assignment]
    await provider.execute("close", {"targetId": fg_id})
    assert fg_tab.cdp_session._session is None
    assert fg_tab.cdp_session._closed is True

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
    await provider.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"selector": "#missing"}, "unsupported request keys: selector"),
        ({"timeMs": True}, "timeMs must be a non-negative integer"),
        ({"timeMs": -1}, "timeMs must be a non-negative integer"),
        ({"timeMs": 1.5}, "timeMs must be a non-negative integer"),
        ({"timeMs": 2**31}, "no greater than 2147483647"),
        ({"text": " "}, "text must be a non-empty string"),
        ({"textGone": 1}, "textGone must be a non-empty string"),
        ({"timeMs": 0, "text": "Ready"}, "accepts only one"),
        ({"text": "Ready", "textGone": "Loading"}, "accepts only one"),
    ],
)
async def test_wait_validation_rejects_bad_steps_before_batch_dispatch(
    tmp_path: Path,
    fields: dict[str, object],
    message: str,
) -> None:
    """Invalid waits must not silently succeed or let earlier batch input go through."""
    page = _FakePage()
    provider = _LocalPlaywrightDesktopBrowser(mode="profile", output_dir=tmp_path)
    provider._context = _FakeContext([page])
    await provider.sync_contexts()
    target_id = next(iter(provider.registry.tabs))
    wait = {"kind": "wait", **fields}
    try:
        with pytest.raises(PlaywrightBrowserError, match=message):
            await provider.execute("act", {"targetId": target_id, "request": wait})
        with pytest.raises(PlaywrightBrowserError, match=rf"batch step 1 \(wait\): .*{message}"):
            await provider.execute(
                "act",
                {"targetId": target_id, "request": {"kind": "batch", "steps": [{"kind": "press", "key": "a"}, wait]}},
            )
        assert not page.actions
    finally:
        await provider.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("condition", "expected"),
    [
        ({}, ("wait_ms", 500)),
        ({"timeMs": None, "text": None, "textGone": None}, ("wait_ms", 500)),
        ({"timeMs": 45_000}, ("wait_ms", 45_000)),
        (
            {"timeMs": None, "text": "Ready", "textGone": None},
            ("wait_selector", "text=Ready", "visible", page_snapshot.DEFAULT_TIMEOUT_MS),
        ),
    ],
    ids=["bare", "all-null", "delay-exceeds-selector-timeout", "null-fields-do-not-shadow-text"],
)
async def test_wait_dispatches_selected_condition(
    tmp_path: Path,
    condition: dict[str, object],
    expected: tuple[object, ...],
) -> None:
    """Bare and all-null waits use the default; explicit conditions use their own wait."""
    page = _FakePage()
    provider = _LocalPlaywrightDesktopBrowser(mode="profile", output_dir=tmp_path)
    provider._context = _FakeContext([page])
    await provider.sync_contexts()
    try:
        result = await provider.execute(
            "act",
            {
                "targetId": next(iter(provider.registry.tabs)),
                "request": {"kind": "wait", "observation": "none", **condition},
            },
        )
        assert result.payload["status"] == "ok"
        assert expected in page.actions
    finally:
        await provider.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "message"),
    [("Protocol error (Page.printToPDF): Printing is not available", "unsupported"), ("Tab closed", "Tab closed")],
)
async def test_pdf_errors_are_definite(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error: str,
    message: str,
) -> None:
    """A printing failure isn't ambiguous, even after a browser call was issued."""
    page = _FakePage()
    monkeypatch.setattr(page, "pdf", AsyncMock(side_effect=PlaywrightError(error)))
    provider = _LocalPlaywrightDesktopBrowser(mode="profile", output_dir=tmp_path)
    provider._context = _FakeContext([page])
    await provider.sync_contexts()
    try:
        with pytest.raises(PlaywrightBrowserError, match=message) as raised:
            await provider.execute("pdf", {"targetId": next(iter(provider.registry.tabs))})
        assert type(raised.value) is PlaywrightBrowserError
        assert not list(tmp_path.rglob("*.pdf"))
    finally:
        await provider.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["partial-batch", "stale-batch", "stale-click"])
async def test_failed_act_requires_next_full_snapshot_on_its_tab(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    failure: str,
) -> None:
    """A failed action may refresh internal refs, not the caller's baseline or another tab's."""
    page, other = _FakePage(), _FakePage()
    provider = _LocalPlaywrightDesktopBrowser(mode="profile", output_dir=tmp_path)
    provider._context = _FakeContext([page, other])
    await provider.sync_contexts()
    target_id, other_id = provider.registry.tabs

    async def snapshot(target: str) -> dict[str, Any]:
        return (await provider.execute("snapshot", {"targetId": target, "diff": True})).payload

    async def click(_self: _FakeLocator, **_kwargs: object) -> None:
        page.snapshot_rows[0].update(selector="#replacement", name="Replacement")

    monkeypatch.setattr(_FakeLocator, "click", click)
    monkeypatch.setattr(page, "wait_for_selector", AsyncMock(side_effect=TimeoutError("fixture wait")))
    try:
        await snapshot(target_id)
        await snapshot(other_id)
        stale = failure != "partial-batch"
        click_step = {"kind": "click", "ref": "e999" if stale else "e1"}
        request = (
            click_step
            if failure == "stale-click"
            else {"kind": "batch", "steps": [click_step, {"kind": "wait", "text": "Ready"}]}
        )
        params = {"targetId": target_id, "request": request}
        if stale:
            page.snapshot_rows[0].update(selector="#replacement", name="Replacement")
            guard = BrowserInputGuard(lambda: None, lambda: False, lambda _: None)
            token = BROWSER_INPUT_GUARD.set(guard)
            try:
                with pytest.raises(PlaywrightBrowserError, match="stale or unknown") as caught:
                    await provider.execute("act", params)
                assert isinstance(caught.value.__cause__, page_act_schema.BrowserRefError)
                assert guard.dispatches == 0
            finally:
                BROWSER_INPUT_GUARD.reset(token)
        else:
            failed = (await provider.execute("act", params)).payload
            assert (failed["action_outcome"], failed["completedSteps"], failed["totalSteps"]) == ("partial", 1, 2)
            assert "Replacement" in failed["snapshot"]
        assert (await snapshot(other_id))["diff"] is True
        full = await snapshot(target_id)
        assert full["diff"] is False
        assert "[e1] button: Replacement" in full["snapshot"]
        assert provider.registry.tabs[target_id].refs["e1"] == "#replacement"
        if not stale:
            assert full["revision"] == failed["revision"] + 1
        assert (await snapshot(target_id))["diff"] is True
    finally:
        await provider.close()


@pytest.mark.asyncio
async def test_url_and_private_network_security_policy(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """URL/scheme/private-network rules block unsafe destinations pre-dispatch and via BrowserDestinationProxy + route."""
    _install_public_url_validator(monkeypatch)
    context = _FakeContext([_FakePage(url="https://example.com")])
    manager = _FakePlaywrightManager(profile_context=context)
    monkeypatch.setattr("mindroom.desktop.local_browser._async_playwright", lambda: manager)

    strict = _LocalPlaywrightDesktopBrowser(mode="profile", output_dir=tmp_path / "strict", headless=True)
    await strict.execute("start", {})
    assert strict._destination_proxy is not None
    assert strict._destination_proxy._allow_private_networks is False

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
    await strict.close()

    # Explicit private and loopback opt-ins still block file:// and metadata.
    private_ctx = _FakeContext([_FakePage(url="about:blank")])
    monkeypatch.setattr(
        "mindroom.desktop.local_browser._async_playwright",
        lambda: _FakePlaywrightManager(profile_context=private_ctx),
    )
    permissive = _LocalPlaywrightDesktopBrowser(
        mode="profile",
        output_dir=tmp_path / "private",
        allow_private_networks=True,
        allow_loopback=True,
        headless=True,
    )
    opened_local = await permissive.execute("open", {"targetUrl": "http://127.0.0.1:3000/dashboard"})
    assert opened_local.payload["url"] == "http://127.0.0.1:3000/dashboard"
    assert permissive._destination_proxy is not None
    assert permissive._destination_proxy._allow_private_networks is True
    with pytest.raises(PlaywrightBrowserError):
        await permissive.execute("navigate", {"targetUrl": "file:///etc/passwd"})
    with pytest.raises(PlaywrightBrowserError):
        await permissive.execute("navigate", {"targetUrl": "http://169.254.169.254/latest/meta-data"})
    await permissive.close()


@pytest.mark.asyncio
async def test_desktop_dialog_arm_expires_before_page_event(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """An expired desktop dialog arm leaves a later page dialog open for an explicit decision."""
    page = _FakePage()
    manager = _FakePlaywrightManager(profile_context=_FakeContext([page]))
    monkeypatch.setattr("mindroom.desktop.local_browser._async_playwright", lambda: manager)
    clock = Mock(return_value=20.0)
    monkeypatch.setattr(pc, "time", SimpleNamespace(monotonic=clock), raising=False)
    provider = _LocalPlaywrightDesktopBrowser(mode="profile", output_dir=tmp_path, headless=True)
    started = await provider.execute("start", {})
    target_id = started.payload["tabs"][0]["targetId"]
    armed = await provider.execute("dialog", {"targetId": target_id, "accept": True, "timeoutMs": 500})
    assert armed.payload["armed"]
    clock.return_value = 20.5
    dialog = SimpleNamespace(
        type="confirm",
        message="Continue?",
        default_value="",
        accept=AsyncMock(),
        dismiss=AsyncMock(),
    )
    page.emit("dialog", dialog)
    active = provider.registry.tabs[target_id].active_dialog
    assert active is not None
    assert active.dialog is dialog
    dialog.accept.assert_not_awaited()
    await provider.close()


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
        "mindroom.desktop.local_browser._async_playwright",
        lambda: _FakePlaywrightManager(profile_context=context),
    )

    # Without DesktopFilesystem configured, upload fails closed.
    no_fs = _LocalPlaywrightDesktopBrowser(mode="profile", output_dir=tmp_path / "no-fs", headless=True)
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
            "mindroom.desktop.local_browser._async_playwright",
            lambda: _FakePlaywrightManager(profile_context=_FakeContext([page2])),
        )
        provider = _LocalPlaywrightDesktopBrowser(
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


def _guarded_profile(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    page: _FakePage | None = None,
    filesystem: DesktopFilesystem | None = None,
) -> _LocalPlaywrightDesktopBrowser:
    manager = _FakePlaywrightManager(profile_context=_FakeContext([page] if page is not None else None))
    monkeypatch.setattr("mindroom.desktop.local_browser._async_playwright", lambda: manager)
    return _LocalPlaywrightDesktopBrowser(mode="profile", output_dir=tmp_path, filesystem=filesystem)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["denied", "permitted", "cancelled", "failed-press"])
@pytest.mark.parametrize("path", ["hidden-drag", "ref-drag", "modifier-click", "oopif-click"])
async def test_guarded_gesture_limits(  # noqa: C901, PLR0915 - exercise the production dispatch paths
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    mode: str,
) -> None:
    """Guard before the gesture, and release the input even after cancellation or a failed press."""
    page = _FakePage()
    tab = page_snapshot.BrowserTabState("tab", page)
    tab.ref_targets["e1"] = ResolvedRef("e1", None, backend_dom_node_id=1, is_oopif=True)
    request, expected, preparation = {
        "hidden-drag": ({"kind": "drag", "startRef": "#target", "endRef": "#end"}, "move down move up", 1),
        "ref-drag": ({"kind": "drag", "startRef": "e1", "endRef": "#end"}, "move down move up", 0),
        "modifier-click": ({"kind": "click", "ref": "#target", "modifiers": ["Shift"]}, "down click up", 1),
        "oopif-click": ({"kind": "click", "ref": "e1"}, "mouseMoved mousePressed mouseReleased", 0),
    }[path]
    events = expected.split()
    press = "mousePressed" if path == "oopif-click" else "down"
    seen: list[str] = []
    pressed, finish = asyncio.Event(), asyncio.Event()
    denied = mode == "denied"

    async def send(name: str, *_args: object, **_kwargs: object) -> None:
        assert BROWSER_INPUT_GUARD.get() is None  # The split gesture is one shielded handoff.
        seen.append(name)
        if name == press:
            pressed.set()
            await finish.wait()
            if mode == "failed-press":
                msg = "Press acknowledgement failed."
                raise RuntimeError(msg)

    def check() -> None:
        if denied:
            msg = "Gesture permission revoked."
            raise BrowserInputDeniedError(msg)

    probe = AsyncMock(return_value={"documentHidden": True, "status": "ok", "cx": 5, "cy": 6})
    locator = Mock(count=AsyncMock(return_value=1), evaluate=probe)
    locator.first = locator
    monkeypatch.setattr(page, "locator", lambda _: locator)
    for attr, names in (("mouse", "move down up click"), ("keyboard", "down up")):
        monkeypatch.setattr(
            page,
            attr,
            SimpleNamespace(**{name: partial(send, name) for name in names.split()}),
            raising=False,
        )

    async def cdp_send(method: str, params: dict[str, Any]) -> dict[str, Any]:
        assert method == "Input.dispatchMouseEvent"
        await send(params["type"])
        return {}

    async def target_session(_p: object, _r: object, _w: object, run: _TargetOperation, **_: object) -> object:
        return await run(Mock(send=cdp_send), None)

    center = AsyncMock(return_value=(5, 6))
    monkeypatch.setattr("mindroom.browser.cdp_targeting._target_center", center)
    if not denied:  # Denied OOPIF clicks must reach the real pre-scroll dispatch guard.
        monkeypatch.setattr("mindroom.browser.cdp_targeting._probe_click_target", center)
    monkeypatch.setattr("mindroom.browser.cdp_targeting._run_with_target_cdp", target_session)
    guard = BrowserInputGuard(check, lambda: False, lambda _: None)
    token = BROWSER_INPUT_GUARD.set(guard)
    try:
        async with asyncio.timeout(3):
            task = asyncio.create_task(page_act.execute_act(tab, request, observation="none", settle_ms=0))
            if mode == "denied":
                with pytest.raises(BrowserInputDeniedError, match="permission revoked"):
                    await task
                assert seen == []
                assert guard.dispatches == 0
                probe.assert_not_awaited()
                center.assert_not_awaited()
                return
            await pressed.wait()
            if mode == "cancelled":
                denied = True
                task.cancel()
            finish.set()
            if mode == "permitted":
                await task
            else:
                error, match = (
                    (asyncio.CancelledError, None)
                    if mode == "cancelled"
                    else (RuntimeError, "Press acknowledgement failed")
                )
                with pytest.raises(error, match=match):
                    await task
            assert seen == (events[: events.index(press) + 1] + events[-1:] if mode == "failed-press" else events)
            assert guard.dispatches == 1 + preparation  # Hidden selector preparation can scroll.
    finally:
        finish.set()
        BROWSER_INPUT_GUARD.reset(token)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "already_dispatched", "expected_prefix", "expected_type"),
    [
        (page_forms.BrowserActionNotSentError("gesture not sent"), False, True, PlaywrightBrowserError),
        (page_forms.BrowserActionNotSentError("gesture not sent"), True, True, PlaywrightBrowserError),
        (page_forms.BrowserActionNotSentError("No click was sent. missing target"), True, True, PlaywrightBrowserError),
        (RuntimeError("driver failure"), False, False, PlaywrightBrowserError),
        (RuntimeError("driver failure"), True, False, PlaywrightActionOutcomeUnknownError),
    ],
)
async def test_dry_click_wording_requires_proof_of_no_input(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    error: Exception,
    expected_type: type[PlaywrightBrowserError],
    *,
    already_dispatched: bool,
    expected_prefix: bool,
) -> None:
    """Dry clicks get one explicit prefix, not a claim of safety for ordinary driver errors."""
    monkeypatch.setattr(page_act, "execute_act", AsyncMock(side_effect=error))
    provider = _guarded_profile(monkeypatch, tmp_path)
    try:
        target_id = (await provider.execute("start", {})).payload["tabs"][0]["targetId"]
        token = BROWSER_INPUT_GUARD.set(
            BrowserInputGuard(lambda: None, lambda: False, lambda _: None, dispatches=int(already_dispatched)),
        )
        try:
            with pytest.raises(expected_type) as caught:
                await provider.execute("act", {"targetId": target_id, "request": {"kind": "click", "ref": "#target"}})
        finally:
            BROWSER_INPUT_GUARD.reset(token)
        assert type(caught.value) is expected_type
        detail = str(caught.value)
        assert detail.startswith("No click was sent. ") is expected_prefix
        assert detail.count("No click was sent. ") == int(expected_prefix)
    finally:
        await provider.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("handoff", ["cancel", "locator-denied", "cdp-denied", "locator-uncertain", "cdp-uncertain"])
async def test_guarded_upload_quota_tracks_file_handoff(  # noqa: PLR0915 - exercise all handoff outcomes together
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    handoff: str,
) -> None:
    """Only a file handed off to the driver stays staged and charged to the tab's quota."""
    source = tmp_path / "fixture.txt"
    source.write_bytes(b"abc")
    monkeypatch.setattr(page_snapshot, "MAX_STAGED_UPLOAD_BYTES", 3)
    copy = page_snapshot.stage_upload_files
    staged: list[Path] = []

    def copy_paths(*args: Any) -> tuple[list[str], int]:  # noqa: ANN401
        paths, size = copy(*args)
        staged.extend(map(Path, paths))
        return paths, size

    monkeypatch.setattr(page_snapshot, "stage_upload_files", copy_paths)
    page = _FakePage()
    set_files = AsyncMock(side_effect=TimeoutError("fake driver timeout"))
    locator = Mock(set_input_files=set_files)
    locator.first = locator
    allowed = True

    def check() -> None:
        if not allowed:
            msg = "fake denial"
            raise BrowserInputDeniedError(msg)

    def get_locator(_selector: str) -> Mock:
        nonlocal allowed
        allowed = handoff != "locator-denied"
        return locator

    async def cdp_setup(_page: object, _ref: object, _warm: object, operation: Any, **_: object) -> object:  # noqa: ANN401
        nonlocal allowed
        allowed = handoff != "cdp-denied"
        return await operation(SimpleNamespace(send=set_files), None)

    filesystem = DesktopFilesystem((tmp_path,))
    provider = _guarded_profile(monkeypatch, tmp_path, page, filesystem)
    target_id = (await provider.execute("start", {})).payload["tabs"][0]["targetId"]
    tab = provider.registry.tabs[target_id]
    tab.ref_targets["e1"] = ResolvedRef("e1", None, backend_dom_node_id=1)
    guard = BrowserInputGuard(check, lambda: False, lambda _: None, dispatches=2)
    token = BROWSER_INPUT_GUARD.set(guard)
    run_dispatched = provider.run_dispatched

    async def cancel_before_handoff(action: str, call: Any) -> object:  # noqa: ANN401
        if not staged:
            return await run_dispatched(action, call)
        call.close()
        raise asyncio.CancelledError

    uncertain = handoff.endswith("uncertain")
    ref = "e1" if handoff.startswith("cdp") else "input"
    args = {"targetId": target_id, "paths": [str(source)], "ref": ref}
    try:
        with monkeypatch.context() as patch:
            patch.setattr("mindroom.browser.cdp_targeting._run_with_target_cdp", cdp_setup)
            patch.setattr(page, "locator", get_locator)
            if handoff == "cancel":
                patch.setattr(provider, "run_dispatched", cancel_before_handoff)
            error = (
                asyncio.CancelledError
                if handoff == "cancel"
                else (PlaywrightActionOutcomeUnknownError if uncertain else BrowserInputDeniedError)
            )
            with pytest.raises(error):
                await provider.execute("upload", args)
        [first] = staged
        assert set_files.await_count == int(uncertain)
        assert guard.dispatches == 2 + int(uncertain)
        assert first.exists() is uncertain
        assert tab.upload_staged_bytes == (3 if uncertain else 0)
        allowed = True
        if uncertain:
            with pytest.raises(PlaywrightBrowserError, match="files until their tabs close"):
                await provider.execute("upload", {**args, "ref": "input"})
        else:
            assert (await provider.execute("upload", {**args, "ref": "input"})).payload["status"] == "ok"
    finally:
        BROWSER_INPUT_GUARD.reset(token)
        await provider.close()
        filesystem.close()
    assert not any(path.exists() for path in staged)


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
        "mindroom.desktop.local_browser._async_playwright",
        lambda: _FakePlaywrightManager(profile_context=_FakeContext([page])),
    )
    provider = _LocalPlaywrightDesktopBrowser(mode="profile", output_dir=tmp_path, headless=True)
    started = await provider.execute("start", {})
    target_id = str(started.payload["tabs"][0]["targetId"])

    with pytest.raises(PlaywrightActionOutcomeUnknownError, match="ERR_CONNECTION_RESET"):
        await provider.execute("navigate", {"targetId": target_id, "targetUrl": "https://example.org"})

    monkeypatch.setattr(page, "wait_for_selector", AsyncMock(side_effect=PlaywrightTimeoutError("Missing text")))
    with pytest.raises(PlaywrightBrowserError, match="Missing text") as caught:
        await provider.execute("act", {"targetId": target_id, "request": {"kind": "wait", "text": "Missing"}})
    assert type(caught.value) is PlaywrightBrowserError

    for fn in ("return 1", "// Read title\nreturn 1", "/* Read title */return 1"):
        with pytest.raises(PlaywrightBrowserError, match="not a bare return statement") as caught:
            await provider.execute("act", {"targetId": target_id, "request": {"kind": "evaluate", "fn": fn}})
        assert type(caught.value) is PlaywrightBrowserError

    for fn, error in (
        ("run()", "TypeError: not a function"),
        ("() => eval('return 1')", "SyntaxError: Illegal return statement"),
    ):
        page.evaluate_error = PlaywrightError(error)
        with pytest.raises(PlaywrightActionOutcomeUnknownError, match=error):
            await provider.execute("act", {"targetId": target_id, "request": {"kind": "evaluate", "fn": fn}})

    # Even when stale-ref recovery attaches a snapshot, it cannot prove a locator click sent no input.
    error = PlaywrightTimeoutError("Locator.click: element is not attached to the DOM")
    monkeypatch.setattr(_FakeLocator, "click", AsyncMock(side_effect=error))
    with pytest.raises(PlaywrightActionOutcomeUnknownError, match="Fresh page snapshot"):
        await provider.execute("act", {"targetId": target_id, "request": {"kind": "click", "ref": "#submit"}})

    # A known refusal on the second field does not make a multi-field fill safe to replay.
    provider.registry.tabs[target_id].ref_targets["e99"] = ResolvedRef(
        ref="e99",
        selector="#other",
        backend_dom_node_id=99,
        is_main_frame=False,
        is_oopif=True,
    )
    fields = [{"selector": "#email", "value": "changed"}, {"ref": "e99", "value": "never filled"}]
    with pytest.raises(PlaywrightActionOutcomeUnknownError, match=r"Target iframe.*no longer attached"):
        await provider.execute("act", {"targetId": target_id, "request": {"kind": "fill", "fields": fields}})
    assert ("fill", "#email", "changed") in page.actions
    await provider.close()


@pytest.mark.asyncio
async def test_missing_playwright_fails_cleanly_at_start_and_reports_runtime_missing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """When playwright is not installed, local_browser still constructs and reports missing runtime cleanly."""
    monkeypatch.setattr("mindroom.desktop.local_browser._async_playwright", None)
    monkeypatch.setitem(sys.modules, "playwright", None)
    monkeypatch.setitem(sys.modules, "playwright.async_api", None)

    assert local_browser_runtime_available(NativeBrowserConfig(enabled=True, mode="profile")) is False
    assert (
        local_browser_runtime_available(NativeBrowserConfig(enabled=True, mode="cdp", cdp_url="http://127.0.0.1:9222"))
        is False
    )

    provider = _LocalPlaywrightDesktopBrowser(mode="profile", output_dir=tmp_path, headless=True)
    status = await provider.execute("status", {})
    assert status.payload["running"] is False
    with pytest.raises(PlaywrightBrowserError, match="Playwright is not installed") as exc_info:
        await provider.execute("start", {})
    assert "uv pip install 'mindroom[browser]'" in str(exc_info.value)


def test_target_id_generation_is_collision_safe_and_never_reuses_retired_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Closed target IDs are retired so a new tab can never inherit a stale closed target ID."""
    ids = iter(["aaaaaaaaaaaa", "aaaaaaaaaaaa", "bbbbbbbbbbbb"])
    monkeypatch.setattr(pc, "uuid4", lambda: SimpleNamespace(hex=next(ids)))

    registry = pc.BrowserTabRegistry(fallback_active_on_close=False, fallback_to_any_tab=False)
    p1 = _FakePage()
    p2 = _FakePage()
    t1 = registry.register(p1)  # type: ignore[arg-type]
    assert t1 == "aaaaaaaaaaaa"
    registry.remove(t1)
    assert t1 in registry.retired_target_ids

    t2 = registry.register(p2)  # type: ignore[arg-type]
    assert t2 == "bbbbbbbbbbbb"
    assert t2 != t1


@pytest.mark.asyncio
async def test_tab_listing_cannot_prune_a_successor_bound_during_title_lookup(monkeypatch: pytest.MonkeyPatch) -> None:
    """An old inventory pass may prune its own closed Page, not a rebound extension target ID."""
    registry = pc.BrowserTabRegistry(retire_on_page_close=False)
    stale, listing, successor = _FakePage(), _FakePage(), _FakePage()
    target_id = registry.register(stale)
    registry.register(listing)
    stale._closed = True

    async def replace_session() -> str:
        registry.clear(retire=False)
        registry.register(successor, target_id=target_id)
        return "Listing page"

    monkeypatch.setattr(listing, "title", replace_session)
    await registry.list_tabs()
    assert registry.tabs[target_id].page is successor


def test_cdp_validation_and_provider_factory(tmp_path: Path) -> None:
    """LocalPlaywrightDesktopBrowser rejects non-local CDP URLs, and factory selects the right provider per mode."""
    with pytest.raises(ValueError, match="localhost"):
        _LocalPlaywrightDesktopBrowser(mode="cdp", output_dir=tmp_path, cdp_url="http://192.168.1.50:9222")
    with pytest.raises(ValueError, match="cdp_url"):
        _LocalPlaywrightDesktopBrowser(mode="cdp", output_dir=tmp_path)

    with pytest.raises(ValueError, match="extension_hub"):
        build_desktop_browser_provider(NativeBrowserConfig(enabled=True), output_dir=tmp_path)
    ext = build_desktop_browser_provider(
        NativeBrowserConfig(enabled=True),
        output_dir=tmp_path,
        extension_hub=BrowserExtensionHub(),
    )
    assert isinstance(ext, _LocalPlaywrightDesktopBrowser)
    assert browser_provider_capabilities(ext)["stable_targeting"] is True
    assert browser_provider_capabilities(ext)["mode"] == "extension"

    prof = build_desktop_browser_provider(NativeBrowserConfig(enabled=True, mode="profile"), output_dir=tmp_path)
    assert isinstance(prof, _LocalPlaywrightDesktopBrowser)
    assert browser_provider_capabilities(prof)["stable_targeting"] is True
    assert browser_provider_capabilities(prof)["mode"] == "profile"

    cdp = build_desktop_browser_provider(
        NativeBrowserConfig(enabled=True, mode="cdp", cdp_url="http://127.0.0.1:9222"),
        output_dir=tmp_path,
    )
    assert isinstance(cdp, _LocalPlaywrightDesktopBrowser)
    assert browser_provider_capabilities(cdp)["stable_targeting"] is True
    assert browser_provider_capabilities(cdp)["mode"] == "cdp"


def test_friendly_sandbox_error_message_guides_user() -> None:
    """Chromium sandbox startup errors produce actionable remediation guidance."""
    msg = friendly_playwright_browser_error_message(
        PlaywrightError("BrowserType.launch_persistent_context: No usable sandbox!"),
        include_desktop_sandbox_hint=True,
    )
    assert msg is not None
    assert "renderer sandbox" in msg
    assert "cdp" in msg


def _patch_fake_dns(
    monkeypatch: pytest.MonkeyPatch,
    mapping: dict[str, str],
) -> list[str]:
    original_getaddrinfo = socket.getaddrinfo
    dns_queries: list[str] = []

    def fake_getaddrinfo(host: str, port: object, *args: object, **kwargs: object) -> list[Any]:
        dns_queries.append(host)
        if host in mapping:
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (mapping[host], int(port or 80)))]
        return original_getaddrinfo(host, port, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)
    return dns_queries


@pytest.mark.asyncio
async def test_fetch_guard_dns_and_websocket_private_network_enforcement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DNS-resolved private HTTP fetches and private WebSocket routes are blocked while public ones proceed."""
    dns_queries = _patch_fake_dns(
        monkeypatch,
        {
            "public.example.test": "93.184.216.34",
            "private-loopback.example.test": "127.0.0.1",
            "private-lan.example.test": "10.0.0.5",
        },
    )

    # HTTP route guard with resolve_hostnames=True blocks hostnames resolving to loopback or private IPs.
    for blocked_url in (
        "http://private-loopback.example.test/admin",
        "https://private-lan.example.test/api",
    ):
        route = SimpleNamespace(request=SimpleNamespace(url=blocked_url), abort=AsyncMock(), continue_=AsyncMock())
        await continue_or_abort_browser_fetch(route, allow_private_networks=False, resolve_hostnames=True)  # type: ignore[arg-type]
        route.abort.assert_awaited_once_with("blockedbyclient")
        route.continue_.assert_not_awaited()

    public_route = SimpleNamespace(
        request=SimpleNamespace(url="https://public.example.test/app.js"),
        abort=AsyncMock(),
        continue_=AsyncMock(),
    )
    await continue_or_abort_browser_fetch(public_route, allow_private_networks=False, resolve_hostnames=True)  # type: ignore[arg-type]
    public_route.continue_.assert_awaited_once()
    public_route.abort.assert_not_awaited()

    internal_route = SimpleNamespace(
        request=SimpleNamespace(url="about:blank"),
        abort=AsyncMock(),
        continue_=AsyncMock(),
    )
    await continue_or_abort_browser_fetch(internal_route, allow_private_networks=False, resolve_hostnames=True)  # type: ignore[arg-type]
    internal_route.continue_.assert_awaited_once()

    # Fast synchronous mode (resolve_hostnames=False) does not perform DNS lookups.
    dns_queries.clear()
    deferred_route = SimpleNamespace(
        request=SimpleNamespace(url="http://private-loopback.example.test/relay-checked"),
        abort=AsyncMock(),
        continue_=AsyncMock(),
    )
    await continue_or_abort_browser_fetch(deferred_route, allow_private_networks=False, resolve_hostnames=False)  # type: ignore[arg-type]
    deferred_route.continue_.assert_awaited_once()
    assert dns_queries == []

    # validate_browser_websocket_url validates schemes, syntax, metadata, and DNS.
    assert validate_browser_websocket_url("WSS://public.example.test:8443/ws?a=1") == (
        "WSS://public.example.test:8443/ws?a=1"
    )
    for bad_ws in (
        "http://public.example.test/ws",
        "https://public.example.test/ws",
        "file:///etc/passwd",
        "javascript:alert(1)",
        "ws://[::1",
        "ws:///no-host",
        "ws://127.0.0.1:8080/ws",
        "ws://private-loopback.example.test/ws",
        "ws://169.254.169.254/latest",
    ):
        with pytest.raises(ServerFetchUrlError):
            validate_browser_websocket_url(bad_ws)
    with pytest.raises(ServerFetchUrlError):
        validate_browser_websocket_url("ws://169.254.169.254/latest", allow_private_networks=True)

    # continue_or_abort_browser_websocket closes blocked WS routes with 1008 and connects allowed ones synchronously.
    for blocked_ws in (
        "ws://127.0.0.1:9000/secret",
        "ws://[::1]:9000/secret",
        "ws://private-loopback.example.test/secret",
        "wss://private-lan.example.test/secret",
    ):
        ws_route = SimpleNamespace(url=blocked_ws, close=AsyncMock(), connect_to_server=Mock())
        await continue_or_abort_browser_websocket(ws_route, allow_private_networks=False, resolve_hostnames=True)  # type: ignore[arg-type]
        ws_route.close.assert_awaited_once_with(code=1008, reason="Destination blocked")
        ws_route.connect_to_server.assert_not_called()

    allowed_public_ws = SimpleNamespace(
        url="wss://public.example.test/stream",
        close=AsyncMock(),
        connect_to_server=Mock(),
    )
    await continue_or_abort_browser_websocket(allowed_public_ws, allow_private_networks=False, resolve_hostnames=True)  # type: ignore[arg-type]
    allowed_public_ws.connect_to_server.assert_called_once_with()
    allowed_public_ws.close.assert_not_awaited()


@pytest.mark.asyncio
async def test_fetch_guard_permissive_mode_blocks_metadata_and_link_local(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Permissive CDP mode allows ordinary private/loopback traffic while still blocking metadata and link-local."""
    _patch_fake_dns(
        monkeypatch,
        {
            "private-loopback.example.test": "127.0.0.1",
            "private-lan.example.test": "10.0.0.5",
            "metadata-alias.example.test": "169.254.169.254",
            "link-local.example.test": "169.254.10.20",
        },
    )
    for allowed_url in (
        "http://127.0.0.1:3000/local",
        "http://private-loopback.example.test/api",
        "https://private-lan.example.test/api",
    ):
        route = SimpleNamespace(request=SimpleNamespace(url=allowed_url), abort=AsyncMock(), continue_=AsyncMock())
        await continue_or_abort_browser_fetch(route, allow_private_networks=True, resolve_hostnames=True)  # type: ignore[arg-type]
        route.continue_.assert_awaited_once()
        route.abort.assert_not_awaited()

    for blocked_metadata_url in (
        "http://169.254.169.254/latest/meta-data",
        "http://metadata-alias.example.test/latest",
        "http://link-local.example.test/probe",
    ):
        route = SimpleNamespace(
            request=SimpleNamespace(url=blocked_metadata_url),
            abort=AsyncMock(),
            continue_=AsyncMock(),
        )
        await continue_or_abort_browser_fetch(route, allow_private_networks=True, resolve_hostnames=True)  # type: ignore[arg-type]
        route.abort.assert_awaited_once_with("blockedbyclient")
        route.continue_.assert_not_awaited()

    for allowed_ws in (
        "ws://127.0.0.1:9000/dev",
        "ws://private-lan.example.test/dev",
    ):
        ws_route = SimpleNamespace(url=allowed_ws, close=AsyncMock(), connect_to_server=Mock())
        await continue_or_abort_browser_websocket(ws_route, allow_private_networks=True, resolve_hostnames=True)  # type: ignore[arg-type]
        ws_route.connect_to_server.assert_called_once_with()
        ws_route.close.assert_not_awaited()

    for blocked_metadata_ws in (
        "ws://169.254.169.254/latest",
        "ws://metadata-alias.example.test/latest",
        "ws://link-local.example.test/ws",
    ):
        ws_route = SimpleNamespace(url=blocked_metadata_ws, close=AsyncMock(), connect_to_server=Mock())
        await continue_or_abort_browser_websocket(ws_route, allow_private_networks=True, resolve_hostnames=True)  # type: ignore[arg-type]
        ws_route.close.assert_awaited_once_with(code=1008, reason="Destination blocked")
        ws_route.connect_to_server.assert_not_called()

    # CDP mode with allow_private_networks=True still installs both HTTP and WebSocket guards on bridge-owned pages.
    _patch_cdp_version_response(
        monkeypatch,
        httpx.Response(200, json={"webSocketDebuggerUrl": "ws://127.0.0.1:9222/devtools/browser/permissive"}),
    )
    cdp_context = _FakeContext()
    monkeypatch.setattr(
        "mindroom.desktop.local_browser._async_playwright",
        lambda: _FakePlaywrightManager(cdp_browser=_FakeBrowser([cdp_context])),
    )
    permissive_cdp = _LocalPlaywrightDesktopBrowser(
        mode="cdp",
        output_dir=tmp_path / "cdp-permissive",
        cdp_url="http://127.0.0.1:9222",
        allow_private_networks=True,
    )
    await permissive_cdp.execute("open", {"targetUrl": "http://private-lan.example.test/api"})
    permissive_page = cdp_context.pages[-1]
    assert len(permissive_page.routes) == 1
    assert len(permissive_page.ws_routes) == 1

    permissive_http_ok = SimpleNamespace(
        request=SimpleNamespace(url="http://private-lan.example.test/api"),
        abort=AsyncMock(),
        continue_=AsyncMock(),
    )
    await permissive_page.routes[0][1](permissive_http_ok)
    permissive_http_ok.continue_.assert_awaited_once()
    permissive_http_ok.abort.assert_not_awaited()

    for blocked_http_url in (
        "http://[::1]:3000/local",
        "http://private-loopback.example.test/local",
        "http://metadata-alias.example.test/latest",
    ):
        blocked_http = SimpleNamespace(
            request=SimpleNamespace(url=blocked_http_url),
            abort=AsyncMock(),
            continue_=AsyncMock(),
        )
        await permissive_page.routes[0][1](blocked_http)
        blocked_http.abort.assert_awaited_once_with("blockedbyclient")
        blocked_http.continue_.assert_not_awaited()

    permissive_ws_ok = SimpleNamespace(
        url="ws://private-lan.example.test/dev",
        close=AsyncMock(),
        connect_to_server=Mock(),
    )
    await permissive_page.ws_routes[0][1](permissive_ws_ok)
    permissive_ws_ok.connect_to_server.assert_called_once_with()
    permissive_ws_ok.close.assert_not_awaited()

    for blocked_ws_url in (
        "ws://localhost:9000/dev",
        "ws://private-loopback.example.test/dev",
        "ws://169.254.169.254/latest",
        "ws://metadata-alias.example.test/latest",
    ):
        permissive_ws_metadata = SimpleNamespace(url=blocked_ws_url, close=AsyncMock(), connect_to_server=Mock())
        await permissive_page.ws_routes[0][1](permissive_ws_metadata)
        permissive_ws_metadata.close.assert_awaited_once_with(code=1008, reason="Destination blocked")
        permissive_ws_metadata.connect_to_server.assert_not_called()

    await permissive_cdp.close()


def _chromium_keychain_args() -> tuple[str, ...]:
    # The test HOME has no login keychain. Playwright adds this flag on its own launches.
    return ("--use-mock-keychain",) if sys.platform == "darwin" else ()


async def _wait_for_cdp_port(
    proc: asyncio.subprocess.Process,
    profile_dir: Path,
    stderr_path: Path,
    *,
    timeout_seconds: float = 30.0,
) -> int:
    started = time.monotonic()
    deadline = started + timeout_seconds
    active_port_path = profile_dir / "DevToolsActivePort"
    while (remaining := deadline - time.monotonic()) > 0:
        stderr = stderr_path.read_text(encoding="utf-8", errors="replace")
        if proc.returncode is not None:
            pytest.fail(f"Chromium exited with code {proc.returncode} before CDP became ready\n{stderr[-2000:]}")

        port = 0
        with suppress(FileNotFoundError, ValueError):
            lines = active_port_path.read_text(encoding="utf-8").splitlines()
            if len(lines) >= 2 and lines[1].startswith("/devtools/"):
                port = int(lines[0])
        if not 1 <= port <= 65535:
            match = re.search(r"DevTools listening on ws://127\.0\.0\.1:(\d+)/", stderr)
            port = int(match[1]) if match else 0
        if 1 <= port <= 65535:
            with suppress(OSError, TimeoutError):
                _reader, writer = await asyncio.wait_for(
                    asyncio.open_connection("127.0.0.1", port),
                    timeout=min(1.0, remaining),
                )
                writer.close()
                await writer.wait_closed()
                return port
        await asyncio.sleep(min(0.1, max(0.0, deadline - time.monotonic())))

    stderr = stderr_path.read_text(encoding="utf-8", errors="replace")
    elapsed = time.monotonic() - started
    pytest.fail(
        f"Chromium CDP endpoint did not become ready after {elapsed:.1f}s (timeout: {timeout_seconds:.1f}s)\n{stderr[-2000:]}",
    )


async def _stop_cdp_chromium(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is not None:
        return
    with suppress(ProcessLookupError):
        proc.terminate()
    try:
        await asyncio.wait_for(proc.wait(), timeout=5)
    except TimeoutError:
        if proc.returncode is None:
            with suppress(ProcessLookupError):
                proc.kill()
        await proc.wait()


async def _probe_page_websocket(page: Any, ws_url: str) -> object:  # noqa: ANN401
    return await page.evaluate(
        """(url) => new Promise((resolve) => {
            const ws = new WebSocket(url);
            let settled = false;
            const finish = (result) => {
                if (!settled) {
                    settled = true;
                    resolve(result);
                }
            };
            ws.onopen = () => {
                ws.close();
                finish({event: "open"});
            };
            ws.onclose = (ev) => finish({event: "close", code: ev.code, reason: ev.reason});
            ws.onerror = () => {};
            setTimeout(() => finish({event: "timeout"}), 5000);
        })""",
        ws_url,
    )


def _make_loopback_http_ws_handler(
    server_hits: list[bytes],
) -> Any:  # noqa: ANN401
    async def _handle_loopback_request(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            raw_request = await reader.readuntil(b"\r\n\r\n")
        except (asyncio.IncompleteReadError, OSError):
            writer.close()
            await writer.wait_closed()
            return
        server_hits.append(raw_request)
        headers: dict[str, str] = {}
        for line in raw_request.decode("latin1").split("\r\n")[1:]:
            if ":" in line:
                name, value = line.split(":", 1)
                headers[name.strip().lower()] = value.strip()
        ws_key = headers.get("sec-websocket-key")
        if ws_key is not None:
            accept = base64.b64encode(
                hashlib.sha1(
                    f"{ws_key}258EAFA5-E914-47DA-95CA-C5AB0DC85B11".encode("ascii"),
                    usedforsecurity=False,
                ).digest(),
            ).decode("ascii")
            writer.write(
                (
                    "HTTP/1.1 101 Switching Protocols\r\n"
                    "Upgrade: websocket\r\n"
                    "Connection: Upgrade\r\n"
                    f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
                ).encode("ascii"),
            )
            await writer.drain()
            with suppress(OSError, TimeoutError):
                await asyncio.wait_for(reader.read(64), timeout=1.0)
        else:
            writer.write(
                b"HTTP/1.1 200 OK\r\n"
                b"Access-Control-Allow-Origin: *\r\n"
                b"Content-Type: text/plain\r\n"
                b"Content-Length: 2\r\n"
                b"Connection: close\r\n\r\n"
                b"ok",
            )
            await writer.drain()
        writer.close()
        await writer.wait_closed()

    return _handle_loopback_request


async def _open_guarded_cdp_page(provider: _LocalPlaywrightDesktopBrowser, html: str) -> Any:  # noqa: ANN401
    page = (await provider.open_tab(focus=True)).page
    await page.set_content(html)
    return page


async def _probe_page_fetch(page: Any, url: str) -> str:  # noqa: ANN401
    result = await page.evaluate(
        """async (targetUrl) => {
            try {
                const resp = await fetch(targetUrl);
                return "ok:" + resp.status + ":" + await resp.text();
            } catch (err) {
                return "blocked:" + String(err);
            }
        }""",
        url,
    )
    assert isinstance(result, str)
    return result


def _ignore_external_chromium_spawn(chromium: str) -> AbstractContextManager[None]:
    # An explicit executable override may resolve to a checkout-owned wrapper that TIA cannot trace.
    executable = shutil.which(chromium)
    if executable is None or Path(executable).resolve().is_relative_to(Path(__file__).resolve().parents[1]):
        return nullcontext()
    return ignore_harness_spawns()


@pytest.mark.asyncio
async def test_cdp_bridge_owned_tab_blocks_loopback_websocket_and_private_dns_in_real_chromium(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Real CDP-attached Chromium enforces strict private-network blocks and permissive metadata/link-local blocks."""
    chromium = (
        os.environ.get("MINDROOM_TEST_BROWSER_EXECUTABLE")
        or shutil.which("chromium")
        or shutil.which("chromium-browser")
        or shutil.which("google-chrome")
        or shutil.which("google-chrome-stable")
    )
    if chromium is None:
        pytest.skip("System Chromium binary required for real CDP WebSocket integration test")

    cdp_profile = tmp_path / "real-cdp-profile"
    cdp_profile.mkdir()
    cdp_stderr_path = tmp_path / "chromium-stderr.log"
    launch_kwargs: dict[str, Any] = {}
    give_chromium_a_short_tmpdir(launch_kwargs)

    server_hits: list[bytes] = []
    dns_queries = _patch_fake_dns(
        monkeypatch,
        {
            "private-cdp.example.test": "127.0.0.1",
            "metadata-cdp.example.test": "169.254.169.254",
        },
    )

    proc = None
    strict_provider = permissive_provider = None
    expected_close = {
        "event": "close",
        "code": 1008,
        "reason": "Destination blocked",
    }
    tcp_server = await asyncio.start_server(_make_loopback_http_ws_handler(server_hits), "127.0.0.1", 0)
    try:
        local_port = tcp_server.sockets[0].getsockname()[1]
        with cdp_stderr_path.open("wb") as stderr_file, _ignore_external_chromium_spawn(chromium):
            proc = await asyncio.create_subprocess_exec(
                chromium,
                "--remote-debugging-port=0",
                "--headless=new",
                "--no-sandbox",
                "--disable-gpu",
                "--no-first-run",
                "--no-default-browser-check",
                "--disable-background-networking",
                "--disable-extensions",
                "--disable-sync",
                "--disable-dev-shm-usage",
                *_chromium_keychain_args(),
                f"--user-data-dir={cdp_profile}",
                "about:blank",
                stdout=asyncio.subprocess.DEVNULL,
                stderr=stderr_file,
                env=launch_kwargs.get("env"),
            )
        cdp_port = await _wait_for_cdp_port(proc, cdp_profile, cdp_stderr_path)
        strict_provider = _LocalPlaywrightDesktopBrowser(
            mode="cdp",
            output_dir=tmp_path / "cdp-real-out",
            cdp_url=f"http://127.0.0.1:{cdp_port}",
            allow_private_networks=False,
        )
        permissive_provider = _LocalPlaywrightDesktopBrowser(
            mode="cdp",
            output_dir=tmp_path / "cdp-real-permissive-out",
            cdp_url=f"http://127.0.0.1:{cdp_port}",
            allow_private_networks=True,
            allow_loopback=True,
        )

        # 1. Strict mode blocks loopback WS, private-DNS WS, and private-DNS HTTP with zero loopback hits.
        strict_page = await _open_guarded_cdp_page(strict_provider, "<html><body>guarded-cdp-tab</body></html>")
        assert await _probe_page_websocket(strict_page, f"ws://127.0.0.1:{local_port}/secret") == expected_close
        assert await _probe_page_websocket(strict_page, f"ws://private-cdp.example.test:{local_port}/secret") == (
            expected_close
        )
        assert (
            await _probe_page_fetch(strict_page, f"http://private-cdp.example.test:{local_port}/secret")
        ).startswith(
            "blocked:",
        )
        assert server_hits == []
        await strict_provider.close()

        # 2. Permissive mode allows ordinary loopback HTTP & WS while still blocking metadata literal & DNS HTTP/WS.
        dns_queries.clear()
        permissive_page = await _open_guarded_cdp_page(
            permissive_provider,
            "<html><body>permissive-cdp-tab</body></html>",
        )
        assert await _probe_page_fetch(permissive_page, f"http://127.0.0.1:{local_port}/ok") == "ok:200:ok"
        assert await _probe_page_websocket(permissive_page, f"ws://127.0.0.1:{local_port}/ws") == {"event": "open"}
        assert len(server_hits) == 2

        assert await _probe_page_websocket(permissive_page, "ws://169.254.169.254/latest") == expected_close
        assert await _probe_page_websocket(permissive_page, "ws://metadata-cdp.example.test/latest") == expected_close
        assert (await _probe_page_fetch(permissive_page, "http://metadata-cdp.example.test/latest")).startswith(
            "blocked:",
        )
        assert dns_queries.count("metadata-cdp.example.test") == 2
    finally:
        try:
            for provider in (strict_provider, permissive_provider):
                if provider is not None:
                    await provider.close()
        finally:
            tcp_server.close()
            if proc is not None:
                await _stop_cdp_chromium(proc)
            await tcp_server.wait_closed()


@pytest.mark.asyncio
async def test_profile_mode_stale_playwright_cache_falls_back_to_cached_or_system_chromium(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """When Playwright's pinned binary is absent, profile mode falls back to a cached/system binary even with stale cache."""
    cache_root = tmp_path / "ms-playwright"
    stale_binary = cache_root / "chromium-1243" / "chrome-linux64" / "chrome"
    stale_binary.parent.mkdir(parents=True)
    stale_binary.write_text("#!/bin/sh\n", encoding="utf-8")
    pinned_binary = cache_root / "chromium-1255" / "chrome-linux64" / "chrome"
    monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(cache_root))

    # 1. Stale cache exists, pinned revision does not -> must explicitly pass fallback executable_path.
    stale_manager = _FakePlaywrightManager(chromium_executable_path=str(pinned_binary))
    monkeypatch.setattr("mindroom.desktop.local_browser._async_playwright", lambda: stale_manager)
    stale_provider = _LocalPlaywrightDesktopBrowser(mode="profile", output_dir=tmp_path / "stale", headless=True)
    await stale_provider.execute("start", {})
    assert stale_manager.launch_calls[0]["executable_path"] == str(stale_binary)
    await stale_provider.close()

    # 2. Pinned Playwright binary exists -> omit executable_path so Playwright uses its own pinned binary.
    pinned_binary.parent.mkdir(parents=True)
    pinned_binary.write_text("#!/bin/sh\n", encoding="utf-8")
    pinned_manager = _FakePlaywrightManager(chromium_executable_path=str(pinned_binary))
    monkeypatch.setattr("mindroom.desktop.local_browser._async_playwright", lambda: pinned_manager)
    pinned_provider = _LocalPlaywrightDesktopBrowser(mode="profile", output_dir=tmp_path / "pinned", headless=True)
    await pinned_provider.execute("start", {})
    assert "executable_path" not in pinned_manager.launch_calls[0]
    await pinned_provider.close()

    # 3. Explicit executable_path always takes precedence even when pinned Playwright binary exists.
    explicit_binary = tmp_path / "custom-chrome"
    explicit_binary.write_text("#!/bin/sh\n", encoding="utf-8")
    explicit_manager = _FakePlaywrightManager(chromium_executable_path=str(pinned_binary))
    monkeypatch.setattr("mindroom.desktop.local_browser._async_playwright", lambda: explicit_manager)
    explicit_provider = _LocalPlaywrightDesktopBrowser(
        mode="profile",
        output_dir=tmp_path / "explicit",
        executable_path=explicit_binary,
        headless=True,
    )
    await explicit_provider.execute("start", {})
    assert explicit_manager.launch_calls[0]["executable_path"] == str(explicit_binary.resolve())
    await explicit_provider.close()


@pytest.mark.asyncio
async def test_open_background_page_uses_cdp_background_create_target_and_ignores_benign_focus_errors(  # noqa: PLR0915 - one shared target fixture
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Background Open checks the exact created target without stealing focus or replaying creation."""
    existing, background, unrelated = _FakePage(url="https://example.com/"), _FakePage(), _FakePage()
    emitted = background
    target_id = "created-target"
    browser_cdp = SimpleNamespace(send=AsyncMock(return_value={"targetId": target_id}), detach=AsyncMock(), on=Mock())
    browser_context = {"browserContextId": "ctx-123"}
    existing_cdp = SimpleNamespace(
        send=AsyncMock(return_value={"targetInfo": {"targetId": "existing-target", **browser_context}}),
        detach=AsyncMock(),
        on=Mock(),
    )
    emitted_cdp = SimpleNamespace(send=AsyncMock(), detach=AsyncMock(), on=Mock())
    emitted_cdp.send.return_value = {"targetInfo": {"targetId": target_id}}

    @asynccontextmanager
    async def expect_page(event: str, **_kwargs: object) -> AsyncIterator[SimpleNamespace]:
        assert event == "page"
        context.add_external_page(emitted)
        ready = asyncio.get_running_loop().create_future()
        ready.set_result(emitted)
        yield SimpleNamespace(value=ready)

    context = _FakeContext([existing])
    context.browser = _FakeBrowser([context])
    new_page = AsyncMock(wraps=context.new_page)
    monkeypatch.setattr(context, "new_page", new_page)
    monkeypatch.setattr(context, "expect_event", expect_page, raising=False)
    monkeypatch.setattr(context.browser, "new_browser_cdp_session", AsyncMock(return_value=browser_cdp))
    monkeypatch.setattr(
        context,
        "new_cdp_session",
        AsyncMock(side_effect=lambda page: existing_cdp if page is existing else emitted_cdp),
    )
    manager = _FakePlaywrightManager(profile_context=context)
    monkeypatch.setattr("mindroom.desktop.local_browser._async_playwright", lambda: manager)
    _install_public_url_validator(monkeypatch)
    provider = _LocalPlaywrightDesktopBrowser(mode="profile", output_dir=tmp_path, headless=True)
    create = call("Target.createTarget", {"url": "about:blank", "background": True, **browser_context})

    try:
        opened = await provider.execute("open", {"targetUrl": "https://example.org/two", "observation": "none"})
        assert opened.payload["url"] == "https://example.org/two"
        existing_cdp.send.assert_awaited_once_with("Target.getTargetInfo")
        assert browser_cdp.send.await_args_list == [create]
        for session in (browser_cdp, existing_cdp):
            session.detach.assert_awaited_once()
        assert ("bring_to_front",) not in background.actions
        new_page.assert_not_awaited()

        # An unrelated Page event must not be mistaken for the target Chrome said it created.
        browser_cdp.send.reset_mock()
        browser_cdp.send.return_value = {"targetId": "other-created-target"}
        emitted = unrelated
        emitted_cdp.send.return_value = {"targetInfo": {"targetId": "unrelated-target"}}
        cdp = _LocalPlaywrightDesktopBrowser(mode="cdp", output_dir=tmp_path, cdp_url="http://localhost:9222")
        with pytest.raises(PlaywrightActionOutcomeUnknownError, match="not the Chromium target"):
            await cdp._open_background_page(context, Mock())
        assert browser_cdp.send.await_args_list == [
            create,
            call("Target.closeTarget", {"targetId": "other-created-target"}),
        ]
        new_page.assert_not_awaited()
        assert context.pages == [existing, background, unrelated]
        assert unrelated.actions == []

        # Foreground Open still succeeds when activation fails because the window is minimized.
        activate = AsyncMock(side_effect=RuntimeError("window minimized"))
        monkeypatch.setattr(provider, "activate_tab", activate)
        fg = await provider.execute(
            "open",
            {"targetUrl": "https://example.org/three", "focus": True, "observation": "none"},
        )
        assert fg.payload["url"] == "https://example.org/three"
        assert fg.payload["status"] == "ok"
        activate.assert_awaited_once()
    finally:
        await provider.close()


def _make_html_handler(routes: dict[str, str] | None = None) -> Any:  # noqa: ANN401 - asyncio server callback
    async def _serve(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        with suppress(asyncio.IncompleteReadError, OSError):
            raw = await reader.readuntil(b"\r\n\r\n")
            path = raw.decode("latin1").split(" ")[1] if b" " in raw else "/"
            html = (
                routes.get(path, "<!doctype html><html><body>404</body></html>")
                if routes is not None
                else f"<!doctype html><html><head><title>Page {path}</title></head><body><h1>{path}</h1></body></html>"
            )
            body = html.encode()
            writer.write(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/html\r\n"
                + f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode("ascii")
                + body,
            )
            await writer.drain()
        writer.close()
        await writer.wait_closed()

    return _serve


async def _wait_for_visibility(page: Any, expected: str, *, timeout_s: float = 2.0) -> str:  # noqa: ANN401 - Playwright Page
    deadline = time.monotonic() + timeout_s
    state = str(await page.evaluate("() => document.visibilityState"))
    while state != expected and time.monotonic() < deadline:
        await asyncio.sleep(0.02)
        state = str(await page.evaluate("() => document.visibilityState"))
    return state


@asynccontextmanager
async def _launch_cdp_chromium(
    tmp_path: Path,
    initial_url: str,
    *,
    name: str,
    extra_args: tuple[str, ...] = (),
) -> AsyncIterator[str]:
    chromium = (
        os.environ.get("MINDROOM_TEST_BROWSER_EXECUTABLE")
        or shutil.which("chromium")
        or shutil.which("chromium-browser")
        or shutil.which("google-chrome")
        or shutil.which("google-chrome-stable")
    )
    if chromium is None:
        pytest.skip("System Chromium binary required for real CDP integration test")

    cdp_profile = tmp_path / f"{name}-cdp-profile"
    cdp_profile.mkdir()
    cdp_stderr_path = tmp_path / f"chromium-{name}-stderr.log"
    launch_kwargs: dict[str, Any] = {}
    give_chromium_a_short_tmpdir(launch_kwargs)
    proc = None
    try:
        with cdp_stderr_path.open("wb") as stderr_file, _ignore_external_chromium_spawn(chromium):
            proc = await asyncio.create_subprocess_exec(
                chromium,
                "--remote-debugging-port=0",
                "--headless=new",
                "--no-sandbox",
                "--disable-gpu",
                "--no-first-run",
                "--no-default-browser-check",
                "--disable-background-networking",
                "--disable-extensions",
                "--disable-sync",
                "--disable-dev-shm-usage",
                *_chromium_keychain_args(),
                *extra_args,
                f"--user-data-dir={cdp_profile}",
                initial_url,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=stderr_file,
                **launch_kwargs,
            )
        cdp_port = await _wait_for_cdp_port(proc, cdp_profile, cdp_stderr_path)
        yield f"http://127.0.0.1:{cdp_port}"
    finally:
        if proc is not None:
            await _stop_cdp_chromium(proc)


@pytest.mark.asyncio
@pytest.mark.parametrize(("platform", "expect_mock_keychain"), [("darwin", True), ("linux", False)])
async def test_external_chromium_uses_mock_keychain_only_on_macos(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    platform: str,
    expect_mock_keychain: bool,
) -> None:
    """Chromium launched outside Playwright must not need the login keychain under pytest's fake HOME."""
    monkeypatch.setenv("MINDROOM_TEST_BROWSER_EXECUTABLE", "chromium")
    monkeypatch.setattr(sys, "platform", platform)
    spawn = AsyncMock(return_value=SimpleNamespace(returncode=0))
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(sys.modules[__name__], "_wait_for_cdp_port", AsyncMock(return_value=9222))

    async with _launch_cdp_chromium(tmp_path, "about:blank", name="keychain"):
        assert ("--use-mock-keychain" in spawn.call_args.args) == expect_mock_keychain


@asynccontextmanager
async def _real_cdp_chromium(
    tmp_path: Path,
    initial_url: str,
    *,
    name: str,
) -> AsyncIterator[_LocalPlaywrightDesktopBrowser]:
    async with _launch_cdp_chromium(tmp_path, initial_url, name=name) as cdp_url:
        provider = _LocalPlaywrightDesktopBrowser(
            mode="cdp",
            output_dir=tmp_path / f"{name}-cdp-out",
            cdp_url=cdp_url,
            allow_loopback=True,
        )
        try:
            await provider.execute("start", {})
            yield provider
        finally:
            await provider.close()


def _ref_for_snapshot_name(snapshot_text: str, name_fragment: str) -> str:
    for line in snapshot_text.splitlines():
        if name_fragment in line and line.startswith("[e"):
            return line.split("]", 1)[0].removeprefix("[")
    msg = f"Ref containing {name_fragment!r} not found in snapshot:\n{snapshot_text}"
    raise AssertionError(msg)


@pytest.mark.asyncio
async def test_real_chromium_cdp_open_background_preserves_tab1_active_and_focus_true_activates_tab2(
    tmp_path: Path,
) -> None:
    """Real Chromium (--headless=new CDP mode): default open(focus=False) keeps Tab 1 active; focus=True activates Tab 2."""
    tcp_server = await asyncio.start_server(_make_html_handler(), "127.0.0.1", 0)
    try:
        http_port = tcp_server.sockets[0].getsockname()[1]
        async with _real_cdp_chromium(tmp_path, f"http://127.0.0.1:{http_port}/tab1", name="bg-focus") as provider:
            tabs = provider.registry.tabs
            assert len(tabs) >= 1
            tab1 = next(iter(tabs.values()))
            assert await _wait_for_visibility(tab1.page, "visible") == "visible"

            # 1. Default open (focus=False) opens Tab 2 in the background — Tab 1 stays visible!
            bg_open = await provider.execute("open", {"targetUrl": f"http://127.0.0.1:{http_port}/tab2"})
            tab2 = provider.registry.tabs[str(bg_open.payload["targetId"])]
            assert await _wait_for_visibility(tab2.page, "hidden") == "hidden"
            assert await _wait_for_visibility(tab1.page, "visible") == "visible"

            # 2. Explicit focus=True opens Tab 3 in the foreground — Tab 3 becomes visible and Tab 1 becomes hidden!
            fg_open = await provider.execute("open", {"targetUrl": f"http://127.0.0.1:{http_port}/tab3", "focus": True})
            tab3 = provider.registry.tabs[str(fg_open.payload["targetId"])]
            assert await _wait_for_visibility(tab3.page, "visible") == "visible"
            assert await _wait_for_visibility(tab1.page, "hidden") == "hidden"
    finally:
        tcp_server.close()
        await tcp_server.wait_closed()


@asynccontextmanager
async def _bg_oopif_fixture_servers() -> AsyncIterator[int]:
    """Serve a cross-site (localhost inside 127.0.0.1) below-the-fold OOPIF fixture and yield the parent HTTP port."""
    child_html = """<!doctype html><html><head><title>OOPIF Child</title><style>
      body { margin: 0; padding: 0; }
      #inner-btn { position: absolute; left: 20px; top: 20px; width: 140px; height: 40px; }
      #inner-input { position: absolute; left: 20px; top: 75px; width: 140px; height: 30px; }
      #inner-hover { position: absolute; left: 20px; top: 120px; width: 140px; height: 36px; }
    </style></head><body>
      <button id="inner-btn" type="button">Inner Action</button>
      <input id="inner-input" type="text" aria-label="Inner Input" />
      <button id="inner-hover" type="button">Inner Hover</button>
      <script>
        window.__innerClicks = 0;
        window.__innerHovers = 0;
        window.__hoverSpurious = [];
        window.__events = [];
        const btn = document.getElementById("inner-btn");
        btn.addEventListener("click", (e) => {
          if (e.isTrusted) window.__innerClicks += 1;
        });
        btn.addEventListener("pointerdown", (e) => {
          window.__events.push({
            type: "pointerdown", trusted: e.isTrusted,
            alt: e.altKey, ctrl: e.ctrlKey, meta: e.metaKey, shift: e.shiftKey,
          });
        });
        btn.addEventListener("dblclick", (e) => {
          window.__events.push({ type: "dblclick", trusted: e.isTrusted, detail: e.detail });
        });
        btn.addEventListener("contextmenu", (e) => {
          e.preventDefault();
          window.__events.push({ type: "contextmenu", trusted: e.isTrusted, button: e.button });
        });
        const hoverBtn = document.getElementById("inner-hover");
        hoverBtn.addEventListener("mouseover", (e) => {
          if (e.isTrusted) window.__innerHovers += 1;
        });
        for (const ev of ["mousedown", "mouseup", "pointerdown", "pointerup", "click"]) {
          hoverBtn.addEventListener(ev, () => { window.__hoverSpurious.push(ev); });
        }
      </script>
    </body></html>"""

    child_server = await asyncio.start_server(_make_html_handler({"/": child_html}), "127.0.0.1", 0)
    child_port = child_server.sockets[0].getsockname()[1]
    parent_html = f"""<!doctype html><html><head><title>OOPIF Parent</title><style>
      body {{ margin: 0; padding: 0; height: 2200px; }}
      #decoy {{ position: absolute; left: 100px; top: 20px; width: 200px; height: 60px; }}
      #oopif-frame {{
        position: absolute; left: 100px; top: 900px; width: 260px; height: 180px;
        border: 8px solid #333; padding: 12px;
      }}
      #parent-modal {{
        position: fixed; inset: 0; z-index: 9999; background: rgba(0, 0, 0, 0.45); display: none;
      }}
    </style></head><body>
      <button id="decoy" type="button">Parent Decoy</button>
      <iframe id="oopif-frame" src="http://localhost:{child_port}/"></iframe>
      <div id="parent-modal">Parent Modal</div>
      <script>
        window.__decoyClicks = 0;
        window.__modalClicks = 0;
        document.getElementById("decoy").addEventListener("click", () => {{ window.__decoyClicks += 1; }});
        document.getElementById("parent-modal").addEventListener("click", () => {{ window.__modalClicks += 1; }});
      </script>
    </body></html>"""
    parent_server = await asyncio.start_server(
        _make_html_handler({"/": parent_html, "/tab1": "<!doctype html><html><body><h1>Tab 1</h1></body></html>"}),
        "127.0.0.1",
        0,
    )
    try:
        yield parent_server.sockets[0].getsockname()[1]
    finally:
        parent_server.close()
        child_server.close()
        await parent_server.wait_closed()
        await child_server.wait_closed()


@pytest.mark.asyncio
async def test_real_chromium_cdp_background_tab_scrolled_oopif_first_click_and_modal_block(  # noqa: PLR0915 - one live tab lifecycle
    tmp_path: Path,
) -> None:
    """Real Chromium (--headless=new CDP mode): background tab scrolled to cross-site OOPIF delivers click and hover directly and honors parent modal obstruction."""
    async with (
        _bg_oopif_fixture_servers() as parent_port,
        _real_cdp_chromium(tmp_path, f"http://127.0.0.1:{parent_port}/tab1", name="bg-oopif") as provider,
    ):
        tab1 = next(iter(provider.registry.tabs.values()))
        assert await _wait_for_visibility(tab1.page, "visible") == "visible"

        bg_open = await provider.execute("open", {"targetUrl": f"http://127.0.0.1:{parent_port}/"})
        target_id = str(bg_open.payload["targetId"])
        snap_text = str(bg_open.payload["snapshot"])
        tab2 = provider.registry.tabs[target_id]
        assert await _wait_for_visibility(tab2.page, "hidden") == "hidden"

        btn_ref = _ref_for_snapshot_name(snap_text, "Inner Action")
        input_ref = _ref_for_snapshot_name(snap_text, "Inner Input")
        hover_ref = _ref_for_snapshot_name(snap_text, "Inner Hover")
        assert tab2.ref_targets[btn_ref].is_oopif is True
        assert tab2.ref_targets[hover_ref].is_oopif is True
        oopif_frame = next(frame for frame in tab2.page.frames if "localhost" in frame.url)

        async def _act(request: dict[str, Any]) -> None:
            guard = BrowserInputGuard(lambda: None, lambda: False, lambda _: None)
            token = BROWSER_INPUT_GUARD.set(guard)
            try:
                await provider.execute("act", {"targetId": target_id, "observation": "none", "request": request})
            finally:
                BROWSER_INPUT_GUARD.reset(token)
            assert guard.dispatches > 0

        # 1. Very first click into below-the-fold OOPIF succeeds without dropping or hitting parent decoy.
        await _act({"kind": "click", "ref": btn_ref})
        assert await oopif_frame.evaluate("() => window.__innerClicks") == 1
        assert await tab2.page.evaluate("() => window.__decoyClicks") == 0
        assert await tab1.page.evaluate("() => document.visibilityState") == "visible"
        assert await tab2.page.evaluate("() => document.visibilityState") == "hidden"

        # 2. Double-click, right-click, modifier-click, and text input focus work directly on OOPIF CDP.
        for req in (
            {"kind": "click", "ref": btn_ref, "doubleClick": True},
            {"kind": "click", "ref": btn_ref, "button": "right"},
            {"kind": "click", "ref": btn_ref, "modifiers": ["Alt", "Control", "Meta", "Shift"]},
        ):
            await _act(req)
        events = await oopif_frame.evaluate("() => window.__events")
        assert any(ev.get("type") == "dblclick" and ev.get("trusted") is True for ev in events)
        assert any(ev.get("type") == "contextmenu" and ev.get("trusted") and ev.get("button") == 2 for ev in events)
        # macOS may turn Control-click into a context menu; inspect modifiers at pointer-down.
        assert any(
            ev.get("type") == "pointerdown"
            and ev.get("trusted")
            and ev.get("alt")
            and ev.get("ctrl")
            and ev.get("meta")
            and ev.get("shift")
            for ev in events
        )

        await _act({"kind": "click", "ref": input_ref})
        assert await oopif_frame.evaluate("() => document.activeElement?.id") == "inner-input"
        await tab2.page.keyboard.type("bg-oopif-ok")
        assert await oopif_frame.evaluate("() => document.getElementById('inner-input').value") == "bg-oopif-ok"

        # 3. Hover into the below-the-fold background OOPIF delivers trusted mouseover directly and fast.
        await tab2.page.evaluate("() => window.scrollTo(0, 0)")
        assert await oopif_frame.evaluate("() => window.__innerHovers") == 0
        hover_started = time.monotonic()
        await _act({"kind": "hover", "ref": hover_ref})
        assert time.monotonic() - hover_started < 2.0
        assert await oopif_frame.evaluate("() => window.__innerHovers") == 1
        assert await oopif_frame.evaluate("() => document.getElementById('inner-hover').matches(':hover')") is True
        assert await oopif_frame.evaluate("() => window.__hoverSpurious") == []
        assert await tab1.page.evaluate("() => document.visibilityState") == "visible"
        assert await tab2.page.evaluate("() => document.visibilityState") == "hidden"

        # 4. Parent position:fixed modal covering the OOPIF refuses both click and hover with "obscured by".
        clicks_before = await oopif_frame.evaluate("() => window.__innerClicks")
        hovers_before = await oopif_frame.evaluate("() => window.__innerHovers")
        await tab2.page.evaluate("() => { document.getElementById('parent-modal').style.display = 'block'; }")
        for blocked_req in ({"kind": "click", "ref": btn_ref}, {"kind": "hover", "ref": hover_ref}):
            with pytest.raises(PlaywrightBrowserError, match=r"obscured by <div#parent-modal>"):
                await _act(blocked_req)
        assert await oopif_frame.evaluate("() => window.__innerClicks") == clicks_before
        assert await oopif_frame.evaluate("() => window.__innerHovers") == hovers_before
        assert await tab2.page.evaluate("() => window.__modalClicks") == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("allow_private_networks", [False, True])
async def test_local_browser_loopback_blocked_guidance_and_profile_opt_in(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    allow_private_networks: bool,
) -> None:
    """The bridge blocks loopback independently of the LAN opt-in; loopback-only mode leaves LAN blocked."""
    _patch_fake_dns(
        monkeypatch,
        {"localhost": "127.0.0.1", "app.localhost": "127.0.0.1", "rebind.example.test": "127.0.0.1"},
    )

    strict_ctx = _FakeContext([_FakePage(url="about:blank")])
    monkeypatch.setattr(
        "mindroom.desktop.local_browser._async_playwright",
        lambda: _FakePlaywrightManager(profile_context=strict_ctx),
    )
    strict = _LocalPlaywrightDesktopBrowser(
        mode="profile",
        output_dir=tmp_path / "strict-loopback",
        headless=True,
        allow_private_networks=allow_private_networks,
    )
    assert browser_provider_capabilities(strict)["allow_loopback"] is False
    for loopback_url in (
        "http://localhost:3000/app",
        "http://app.localhost:5173/",
        "http://127.0.0.1:8080/admin",
        "http://[::1]:3000/",
        "http://[::ffff:127.0.0.1]:3000/",
    ):
        with pytest.raises(PlaywrightBrowserError) as loopback_err:
            await strict.execute("open", {"targetUrl": loopback_url})
        assert "Allow localhost & loopback" in str(loopback_err.value)
        assert "Settings -> This Mac -> Browser Control" in str(loopback_err.value)
        assert "browser.allow_loopback: true" in str(loopback_err.value)
        assert "restart the desktop bridge" in str(loopback_err.value)
    for non_loopback_blocked in (
        "file:///etc/passwd",
        "http://169.254.169.254/latest/meta-data",
        "http://rebind.example.test/steal",
    ):
        with pytest.raises(PlaywrightBrowserError) as non_loopback_err:
            await strict.execute("open", {"targetUrl": non_loopback_blocked})
        assert "browser.allow_loopback" not in str(non_loopback_err.value)
    await strict.execute("start", {})
    assert strict._destination_proxy is not None
    if allow_private_networks:
        assert await strict.validate_url("http://10.0.0.1/lan") == "http://10.0.0.1/lan"
    else:
        with pytest.raises(PlaywrightBrowserError):
            await strict.validate_url("http://10.0.0.1/lan")
    for host in ("127.0.0.1", "::1", "localhost", "rebind.example.test"):
        with pytest.raises(ServerFetchUrlError):
            await strict._destination_proxy._resolve(host, 3000)
    await strict.close()

    loopback_ctx = _FakeContext([_FakePage(url="about:blank")])
    monkeypatch.setattr(
        "mindroom.desktop.local_browser._async_playwright",
        lambda: _FakePlaywrightManager(profile_context=loopback_ctx),
    )
    loopback_profile = build_desktop_browser_provider(
        NativeBrowserConfig(enabled=True, mode="profile", allow_loopback=True),
        output_dir=tmp_path / "loopback-profile",
    )
    assert isinstance(loopback_profile, _LocalPlaywrightDesktopBrowser)
    assert browser_provider_capabilities(loopback_profile)["allow_loopback"] is True
    assert (await loopback_profile.execute("open", {"targetUrl": "http://127.0.0.1:3000/dev"})).payload[
        "url"
    ] == "http://127.0.0.1:3000/dev"
    assert (await loopback_profile.execute("open", {"targetUrl": "http://app.localhost:5173/"})).payload[
        "url"
    ] == "http://app.localhost:5173/"
    assert loopback_profile._destination_proxy is not None
    assert (
        loopback_profile._destination_proxy._allow_loopback,
        loopback_profile._destination_proxy._allow_private_networks,
    ) == (True, False)
    for still_blocked in (
        "http://10.0.0.1/lan",
        "http://169.254.169.254/latest/meta-data",
        "http://rebind.example.test/steal",
        "file:///etc/passwd",
    ):
        with pytest.raises(PlaywrightBrowserError):
            await loopback_profile.execute("navigate", {"targetUrl": still_blocked})

    route_handler = loopback_ctx.routes[0][1]
    allowed_route = SimpleNamespace(
        request=SimpleNamespace(url="http://localhost:5173/bundle.js"),
        abort=AsyncMock(),
        continue_=AsyncMock(),
    )
    await route_handler(allowed_route)
    allowed_route.continue_.assert_awaited_once()
    blocked_route = SimpleNamespace(
        request=SimpleNamespace(url="http://10.0.0.1/secret.js"),
        abort=AsyncMock(),
        continue_=AsyncMock(),
    )
    await route_handler(blocked_route)
    blocked_route.abort.assert_awaited_once_with("blockedbyclient")
    await loopback_profile.close()


@pytest.mark.asyncio
async def test_local_browser_cdp_allow_loopback_guards_http_and_websocket(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """CDP mode with allow_loopback=True permits loopback HTTP/WS while blocking DNS rebinding, LAN, and metadata."""
    _patch_fake_dns(
        monkeypatch,
        {"localhost": "127.0.0.1", "rebind.example.test": "127.0.0.1", "lan.example.test": "10.0.0.5"},
    )
    _patch_cdp_version_response(
        monkeypatch,
        httpx.Response(200, json={"webSocketDebuggerUrl": "ws://127.0.0.1:9222/devtools/browser/loopback"}),
    )
    cdp_context = _FakeContext()
    monkeypatch.setattr(
        "mindroom.desktop.local_browser._async_playwright",
        lambda: _FakePlaywrightManager(cdp_browser=_FakeBrowser([cdp_context])),
    )
    cdp_loopback = build_desktop_browser_provider(
        NativeBrowserConfig(enabled=True, mode="cdp", cdp_url="http://127.0.0.1:9222", allow_loopback=True),
        output_dir=tmp_path / "loopback-cdp",
    )
    assert isinstance(cdp_loopback, _LocalPlaywrightDesktopBrowser)
    await cdp_loopback.execute("open", {"targetUrl": "http://localhost:3000/app"})
    http_guard, ws_guard = cdp_context.pages[-1].routes[0][1], cdp_context.pages[-1].ws_routes[0][1]

    for url, expect_allowed in (
        ("http://127.0.0.1:3000/api", True),
        ("http://rebind.example.test/steal", False),
        ("http://lan.example.test/api", False),
        ("http://169.254.169.254/latest/meta-data", False),
    ):
        route = SimpleNamespace(request=SimpleNamespace(url=url), abort=AsyncMock(), continue_=AsyncMock())
        await http_guard(route)
        (
            route.continue_.assert_awaited_once()
            if expect_allowed
            else route.abort.assert_awaited_once_with("blockedbyclient")
        )

    for ws_url, expect_allowed in (
        ("ws://127.0.0.1:3000/hmr", True),
        ("ws://rebind.example.test/steal", False),
        ("ws://lan.example.test/stream", False),
        ("ws://169.254.169.254/latest", False),
    ):
        ws_route = SimpleNamespace(url=ws_url, close=AsyncMock(), connect_to_server=Mock())
        await ws_guard(ws_route)
        (
            ws_route.connect_to_server.assert_called_once_with()
            if expect_allowed
            else ws_route.close.assert_awaited_once_with(code=1008, reason="Destination blocked")
        )
    await cdp_loopback.close()


def _install_fake_extension_page_identity(
    monkeypatch: pytest.MonkeyPatch,
    context: _FakeContext,
    relay: SimpleNamespace,
    *,
    owned: bool = True,
) -> Callable[[_FakePage], Awaitable[SimpleNamespace]]:
    async def new_cdp_session(page: _FakePage) -> SimpleNamespace:
        return SimpleNamespace(
            send=AsyncMock(
                return_value={
                    "targetInfo": {"targetId": str(context.pages.index(page) + 1)},
                    "mindroomAttachmentId": f"fixture-session-{id(page)}",
                    "result": {"value": True},
                },
            ),
            detach=AsyncMock(),
            on=Mock(),
        )

    monkeypatch.setattr(context, "new_cdp_session", new_cdp_session)
    relay.peer.instance_id = "fixture-instance"
    relay.tab_for_page_identity = lambda target, _: int(target)
    relay.tab_ownership = lambda _tab: owned
    relay.tab_has_opener = lambda _tab: False
    relay.tab_created_here = lambda _tab: True
    relay.has_announced_page = lambda _tab: False
    if not hasattr(relay, "list_tabs"):
        relay.list_tabs = AsyncMock(return_value=[])
    return new_cdp_session


def _install_fake_extension_start(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    context: _FakeContext,
    *,
    timeout: float = 90,
) -> tuple[_LocalPlaywrightDesktopBrowser, SimpleNamespace]:
    hub = Mock(spec=BrowserExtensionHub, active_peer=None)
    provider = _LocalPlaywrightDesktopBrowser(
        mode="extension",
        output_dir=tmp_path,
        call_timeout_seconds=timeout,
        extension_hub=hub,
    )
    extension = provider._extension
    assert extension is not None
    relay = SimpleNamespace(peer=SimpleNamespace(connected=True), stop=AsyncMock(return_value=frozenset()))
    _install_fake_extension_page_identity(monkeypatch, context, relay)

    async def start_relay(**_kwargs: object) -> str:
        hub.active_peer = relay.peer
        extension.relay = relay
        return "ws://fixture.invalid"

    monkeypatch.setattr(extension, "start_relay", start_relay)
    return provider, relay


@pytest.mark.asyncio
async def test_owned_popup_is_hidden_while_unclassified_and_after_failed_close(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Catalogue and direct readers cannot expose a pending or refused popup."""
    context = _FakeContext()
    provider = _LocalPlaywrightDesktopBrowser(mode="cdp", output_dir=tmp_path, cdp_url="http://localhost:9222")
    provider._browser = _FakeBrowser([context])
    popup = _FakePage(url="https://example.com/refused-popup", title_text="Refused popup")
    opener_pending, classify = asyncio.Event(), asyncio.Event()
    readers_at_gate = asyncio.Queue[page_snapshot.BrowserTabState]()
    ensure_admitted = provider.ensure_tab_admitted

    async def lookup_opener() -> _FakePage:
        opener_pending.set()
        await classify.wait()
        return owned.page

    async def record_reader(tab: page_snapshot.BrowserTabState) -> None:
        readers_at_gate.put_nowait(tab)
        await ensure_admitted(tab)

    async def denied(action: str) -> None:
        with pytest.raises(PlaywrightBrowserError, match="admission policy"):
            await provider.execute(action, {"targetId": popup_tab.target_id})

    close = AsyncMock(side_effect=RuntimeError("Browser would not close the popup"))
    opener = AsyncMock(side_effect=lookup_opener)
    monkeypatch.setattr(popup, "opener", opener)
    monkeypatch.setattr(popup, "close", close)
    try:
        owned = await provider.open_tab(focus=True)
        monkeypatch.setattr(provider, "ensure_tab_admitted", record_reader)
        context.add_external_page(popup)
        async with asyncio.timeout(3), asyncio.TaskGroup() as group:
            await opener_pending.wait()
            popup_tab = next(tab for tab in provider.registry.tabs.values() if tab.page is popup)
            popup.emit("console", SimpleNamespace(type="log", location={}, text="Do not disclose"))
            readers = [group.create_task(denied(action)) for action in ("snapshot", "screenshot")]
            for _ in readers:
                assert await readers_at_gate.get() is popup_tab
            assert all(not reader.done() for reader in readers)
            tabs = (await provider.execute("tabs", {})).payload["tabs"]
            assert [tab["targetId"] for tab in tabs] == [owned.target_id]
            assert (await provider.execute("console", {})).payload["entries"] == []
            classify.set()

        assert popup in context.pages
        assert not popup.is_closed()
        await provider.sync_contexts()
        await denied("snapshot")
        tabs = (await provider.execute("tabs", {})).payload["tabs"]
        assert [tab["targetId"] for tab in tabs] == [owned.target_id]
        close.assert_awaited_once()
        opener.assert_awaited_once()
        assert popup.actions == []
    finally:
        classify.set()
        await provider.close()


@pytest.mark.asyncio
async def test_failed_opener_lookup_never_admits_a_user_tab(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed classification stays unavailable rather than being treated as an absent opener."""
    page = _FakePage(url="https://example.com/unclassified")
    monkeypatch.setattr(page, "opener", AsyncMock(side_effect=RuntimeError("opener lookup failed")))
    context = _FakeContext([page])
    provider = _LocalPlaywrightDesktopBrowser(mode="cdp", output_dir=tmp_path, cdp_url="http://localhost:9222")
    provider._browser = _FakeBrowser([context])
    try:
        assert (await provider.execute("start", {})).payload["tabs"] == []
        [target_id] = provider.registry.tabs
        with pytest.raises(PlaywrightBrowserError, match="admission policy"):
            await provider.execute("snapshot", {"targetId": target_id})
        page.opener.assert_awaited_once()
        assert not page.is_closed()
    finally:
        await provider.close()


@pytest.mark.asyncio
async def test_stalled_cdp_identification_does_not_hide_another_tab(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Each tab gets its own identity proof budget at startup."""
    stalled, healthy = _FakePage(url="https://example.org/stalled"), _FakePage(url="https://example.org/healthy")
    identify = CDPTabProvenance.identify

    async def identify_one(tracker: CDPTabProvenance, page: _FakePage) -> str:
        if page is stalled:
            await asyncio.Future()
        return await identify(tracker, page)

    monkeypatch.setattr(CDPTabProvenance, "identify", identify_one)
    monkeypatch.setattr("mindroom.desktop.local_browser._PAGE_ADMISSION_TIMEOUT_SECONDS", 0.1)
    provider = _LocalPlaywrightDesktopBrowser(mode="cdp", output_dir=tmp_path, cdp_url="ws://127.0.0.1:9222")
    provider._browser = _FakeBrowser([_FakeContext([stalled, healthy])])
    try:
        for _ in range(2):
            [entry] = (await provider.execute("tabs", {})).payload["tabs"]
            assert entry["url"] == healthy.url
    finally:
        await provider.close()


@pytest.mark.asyncio
async def test_cdp_navigation_rejects_redirect_during_settle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An explicit navigation checks where the page settles, not only where goto returns."""
    page = _FakePage(url="https://example.org/user")
    requested = "https://93.184.216.34/next"
    provider = _LocalPlaywrightDesktopBrowser(mode="cdp", output_dir=tmp_path, cdp_url="ws://127.0.0.1:9222")
    provider._browser = _FakeBrowser([_FakeContext([page])])

    @asynccontextmanager
    async def settle_with_redirect(_page: _FakePage, **_kwargs: object) -> AsyncIterator[None]:
        yield
        assert page.url == requested
        page.url = "http://127.0.0.1/private-landing"

    monkeypatch.setattr(pc, "browser_settle_scope", settle_with_redirect)
    try:
        [entry] = (await provider.execute("tabs", {})).payload["tabs"]
        with pytest.raises(PlaywrightBrowserError, match="redirected to a destination blocked"):
            await provider.execute("navigate", {"targetId": entry["targetId"], "targetUrl": requested})
        assert page.url == "about:blank"
    finally:
        await provider.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("timed_out", [False, True], ids=["aborted", "driver-timeout"])
async def test_cdp_pre_commit_navigation_failure_distinguishes_abort_from_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    timed_out: bool,
) -> None:
    """A driver deadline, unlike a confirmed abort, leaves an already-dispatched load unresolved."""
    page = _FakePage(url="http://127.0.0.1/private")
    provider = _LocalPlaywrightDesktopBrowser(mode="cdp", output_dir=tmp_path, cdp_url="ws://127.0.0.1:9222")
    provider._browser = _FakeBrowser([_FakeContext([page])])
    failure = PlaywrightTimeoutError("Timeout 30000ms exceeded.") if timed_out else PlaywrightError("net::ERR_ABORTED")
    goto = AsyncMock(side_effect=failure)
    monkeypatch.setattr(page, "goto", goto)
    try:
        [entry] = (await provider.execute("tabs", {})).payload["tabs"]
        requested = "https://93.184.216.34/next"
        with pytest.raises(PlaywrightActionOutcomeUnknownError):
            await provider.execute("navigate", {"targetId": entry["targetId"], "targetUrl": requested, "settleMs": 0})
        goto.assert_awaited_once_with(requested, wait_until="domcontentloaded", timeout=30_000)
        if timed_out:
            # Chrome can commit after Playwright gives up waiting for it.
            page.url = "http://127.0.0.1/late-commit"
            with pytest.raises(PlaywrightBrowserError, match="admission policy"):
                await provider.execute("snapshot", {"targetId": entry["targetId"]})
            tabs = await provider.execute("tabs", {})
            assert tabs.payload["tabs"] == []
            assert not tabs.authoritative_empty_tabs
            assert not page.is_closed()
        else:
            assert (await provider.execute("tabs", {})).payload["tabs"] == [entry]
    finally:
        await provider.close()


@pytest.mark.asyncio
async def test_extension_failed_redirect_blanking_stays_hidden_after_rebind(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Failed blanking quarantines the Chrome tab, not just its former Page attachment."""
    _install_public_url_validator(monkeypatch)
    page = _FakePage(url="https://example.com/")
    context = _FakeContext([page])
    manager = _FakePlaywrightManager(cdp_browser=_FakeBrowser([context]))
    monkeypatch.setattr("mindroom.desktop.local_browser._async_playwright", lambda: manager)
    provider, relay = _install_fake_extension_start(monkeypatch, tmp_path, context)
    relay.tab_ownership = lambda _tab: False
    relay.tab_created_here = lambda _tab: False
    relay.list_tabs.return_value = [{"tabId": 1, "attachable": True, "agentCreated": False}]
    extension = provider._extension
    assert extension is not None
    requested_url = "https://example.com/redirect"
    blocked_url = "http://127.0.0.1/private-landing"

    async def redirect(url: str, **_kwargs: object) -> None:
        if url == "about:blank":
            msg = "Could not blank the private document"
            raise RuntimeError(msg)
        page.url = blocked_url

    goto = AsyncMock(side_effect=redirect)
    monkeypatch.setattr(page, "goto", goto)
    try:
        await provider.execute("start", {})
        [target_id] = provider.registry.tabs
        with pytest.raises(PlaywrightBrowserError, match=r"^Navigation was redirected to a destination blocked"):
            await provider.execute("navigate", {"targetId": target_id, "targetUrl": requested_url, "settleMs": 0})
        assert [args.args[0] for args in goto.await_args_list] == [requested_url, "about:blank"]
        assert not page.is_closed()

        extension._drop_tab(relay, 1, retire=False)
        replacement = _FakePage(url=blocked_url)
        replacement.context = context
        context.pages[:] = [replacement]
        assert await extension.bind_new_page(replacement, relay) == target_id
        assert provider.registry.tabs[target_id].page is replacement
        with pytest.raises(PlaywrightBrowserError, match="admission policy"):
            await provider.execute("snapshot", {"targetId": target_id})
        tabs = await provider.execute("tabs", {})
        assert tabs.payload["tabs"] == []
        assert not tabs.authoritative_empty_tabs
        assert not replacement.is_closed()
    finally:
        await provider.close()


@pytest.mark.asyncio
async def test_warm_open_waiting_for_page_proof_does_not_block_disconnect_or_touch_successor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Disconnect completes before old Page proof, and the late Open cannot publish or retire the new session."""
    existing = _FakePage()
    old_context, new_context = _FakeContext([existing]), _FakeContext()
    provider, new_relay = _install_fake_extension_start(monkeypatch, tmp_path, new_context)
    extension = provider._extension
    assert extension is not None
    old_relay = SimpleNamespace(peer=SimpleNamespace(connected=True), stop=AsyncMock(return_value=frozenset()))
    provider._browser = old_browser = _FakeBrowser([old_context])
    extension.relay = old_relay
    monkeypatch.setattr(extension._hub, "active_peer", old_relay.peer)
    prove = _install_fake_extension_page_identity(monkeypatch, old_context, old_relay)

    target = await extension.bind_new_page(existing, old_relay)
    assert target is not None
    denied = Mock(side_effect=BrowserInputDeniedError("Control lease expired."))
    token = BROWSER_INPUT_GUARD.set(BrowserInputGuard(denied, lambda: False, lambda _: None))
    try:
        with pytest.raises(BrowserInputDeniedError, match="Control lease expired"):
            await provider.open_tab(focus=True)
    finally:
        BROWSER_INPUT_GUARD.reset(token)
    assert extension.relay is old_relay
    assert old_context.pages == [existing]
    assert provider.registry.tabs[target].page is existing

    proving, finish_proof = asyncio.Event(), asyncio.Event()

    async def paused_proof(page: _FakePage) -> SimpleNamespace:
        proving.set()
        await finish_proof.wait()
        return await prove(page)

    manager = _FakePlaywrightManager(cdp_browser=_FakeBrowser([new_context]))
    monkeypatch.setattr(old_context, "new_cdp_session", paused_proof)
    monkeypatch.setattr("mindroom.desktop.local_browser._async_playwright", lambda: manager)

    async def old_open() -> None:
        with pytest.raises(PlaywrightActionOutcomeUnknownError):
            await provider.run_dispatched("open", provider.open_tab(focus=False))

    try:
        async with asyncio.timeout(3), asyncio.TaskGroup() as group:
            group.create_task(old_open())
            await proving.wait()
            await provider.execute("stop", {})
            assert old_browser.close_calls == 1
            successor = await provider.open_tab(focus=False)
            finish_proof.set()
        assert extension.relay is new_relay
        assert provider.registry.tabs == {successor.target_id: successor}
        assert provider.registry.active_target_id == successor.target_id
        new_relay.stop.assert_not_awaited()
    finally:
        finish_proof.set()
        await provider.close()


async def _reap_stalled_driver(transport: PipeTransport) -> None:
    # If the test failed before the startup path reaped the driver, do it here.
    if transport._proc.returncode is None:
        with suppress(ProcessLookupError):
            transport._proc.kill()
    await asyncio.wait_for(transport.wait_until_stopped(), 3)
    transport.on_error_future.cancel()
    await asyncio.gather(transport.on_error_future, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("shutdown", ["cancel", "timeout", "shared-cancel"])
async def test_cold_playwright_handshake_shutdown_reaps_driver(monkeypatch: pytest.MonkeyPatch, shutdown: str) -> None:
    """Cancel or time out a real driver while its reader and initialization are live."""
    manager = async_playwright()
    initializing = asyncio.get_running_loop().create_future()
    reading = asyncio.get_running_loop().create_future()
    run_transport = PipeTransport.run

    async def read(transport: PipeTransport) -> None:
        reading.set_result(transport)
        await run_transport(transport)

    async def initialize(_connection: Connection) -> None:
        initializing.set_result(asyncio.current_task())
        await asyncio.Future()

    async def start() -> None:
        if shutdown == "shared-cancel":
            async with AsyncExitStack() as lifetime, SharedChromium(lifetime).context("unused"):
                pytest.fail("The shared browser was published before initialization finished.")
        else:
            async with asyncio.timeout(1 if shutdown == "timeout" else None):
                await start_local_playwright(manager)

    monkeypatch.setattr(PipeTransport, "run", read)
    monkeypatch.setattr(Connection, "initialize_playwright", initialize)
    monkeypatch.setattr("tests.support.playwright_browser.async_playwright", lambda: manager)
    task = asyncio.create_task(start())
    try:
        init = await asyncio.wait_for(asyncio.shield(initializing), 3)
        transport = reading.result()
        process = transport._proc
        assert process.returncode is None
        assert not transport._stopped_future.done()
        assert not init.done()
        if shutdown != "timeout":
            task.cancel()
        (result,) = await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 3)
        assert isinstance(result, TimeoutError if shutdown == "timeout" else asyncio.CancelledError)
        assert process.returncode is not None
        assert transport._stopped_future.done()
        assert manager._client._playwright.done()
        assert init.done()
    finally:
        task.cancel()
        if reading.done():
            await _reap_stalled_driver(reading.result())
        if initializing.done():
            init = initializing.result()
            init.cancel()
            await asyncio.gather(init, return_exceptions=True)
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_shared_chromium_closes_startup_cancelled_after_enter(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cancellation before the caller resumes closes a fully entered browser without waiting for teardown."""
    closed = asyncio.Event()
    async with AsyncExitStack() as lifetime:

        async def use_browser() -> None:
            async with SharedChromium(lifetime).context("unused"):
                pytest.fail("The cancelled caller entered the browser context.")

        @asynccontextmanager
        async def launch(*_args: object) -> AsyncIterator[Browser]:
            # Deliver cancellation after the startup task enters, but before the caller resumes.
            asyncio.get_running_loop().call_soon(caller.cancel)
            try:
                yield Mock(spec=Browser)
            finally:
                closed.set()

        monkeypatch.setattr("tests.support.playwright_browser._launch_chromium", launch)
        caller = asyncio.create_task(use_browser())
        with pytest.raises(asyncio.CancelledError):
            await caller
        assert closed.is_set()


@pytest.mark.asyncio
async def test_explicit_target_lazy_start_times_out_and_retires_partial_setup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stalled driver start times out as preparation, and cleanup has its own bound."""
    provider, relay = _install_fake_extension_start(monkeypatch, tmp_path, _FakeContext(), timeout=1)
    extension = provider._extension
    assert extension is not None
    monkeypatch.setattr(extension, "should_auto_connect", lambda: True)
    never = asyncio.Event()

    async def stop(*, close_agent_tabs: bool) -> None:
        assert not close_agent_tabs
        await never.wait()

    relay.stop.side_effect = stop
    start = AsyncMock(side_effect=never.wait)
    monkeypatch.setattr("mindroom.desktop.local_browser._async_playwright", lambda: SimpleNamespace(start=start))
    async with asyncio.timeout(5):
        with pytest.raises(PlaywrightBrowserError, match="did not finish within 1 second") as caught:
            await provider.execute("snapshot", {"targetId": "known-target"})
        assert type(caught.value) is PlaywrightBrowserError
        assert extension.relay is None
        await provider.close()
    start.assert_awaited_once()
    relay.stop.assert_awaited_once_with(close_agent_tabs=False)


@pytest.mark.asyncio
@pytest.mark.parametrize("same_peer", [True, False], ids=["same-peer", "distinct-peer"])
async def test_extension_replacement_waits_only_for_same_peer_detach(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    same_peer: bool,
) -> None:
    """A disconnected Playwright's peer-wide cleanup must not tear down its replacement."""
    original, replacement = (
        ExtensionPeer(name, Mock(is_closing=lambda: False), extension_version="1.3.1") for name in ("old", "new")
    )
    peer = original
    hub = BrowserExtensionHub()
    monkeypatch.setattr(BrowserExtensionHub, "running", property(lambda _: True))
    monkeypatch.setattr(BrowserExtensionHub, "active_peer", property(lambda _: peer))
    starts: list[str] = []
    detach_entered, finish_detach, driver_stopping, finish_driver = (asyncio.Event() for _ in range(4))

    async def start(relay: ExtensionCDPRelay) -> str:
        starts.append(relay.peer.peer_id)
        return "ws://127.0.0.1:9222"

    async def detach(method: str, _parameters: object, **_kwargs: object) -> None:
        assert method == "tabs.detachAll"
        detach_entered.set()
        await finish_detach.wait()

    async def stop_driver() -> None:
        driver_stopping.set()
        await finish_driver.wait()

    monkeypatch.setattr(ExtensionCDPRelay, "start", start)
    monkeypatch.setattr(original, "request", detach)
    monkeypatch.setattr(replacement, "request", AsyncMock())
    first = _FakePlaywrightManager()
    managers = iter((first, _FakePlaywrightManager()))
    monkeypatch.setattr("mindroom.desktop.local_browser._async_playwright", lambda: next(managers))
    provider = _LocalPlaywrightDesktopBrowser(mode="extension", output_dir=tmp_path, extension_hub=hub)
    try:
        async with asyncio.timeout(3):
            await provider._ensure_started()
            monkeypatch.setattr(provider._playwright, "stop", stop_driver)
            first.cdp_browser.emit("disconnected")
            assert not provider.running
            peer = original if same_peer else replacement
            async with asyncio.TaskGroup() as group:
                reconnect = group.create_task(provider._ensure_started())
                await detach_entered.wait()
                if same_peer:
                    await asyncio.sleep(0)
                    assert starts == ["old"]
                else:
                    await reconnect
                    assert starts == ["old", "new"]
                finish_detach.set()
                await driver_stopping.wait()
                await reconnect  # The predecessor's Playwright teardown is still parked.
                assert starts == ["old", peer.peer_id]
                assert provider.running
    finally:
        finish_detach.set()
        finish_driver.set()
        await provider.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("disconnect", [False, True], ids=["stop", "external-disconnect"])
async def test_extension_detach_does_not_answer_kept_tab_dialog(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    disconnect: bool,
) -> None:
    """Both detach paths cancel parked input before retiring the relay without answering the dialog."""
    context = _FakeContext()
    browser = _FakeBrowser([context])
    manager = _FakePlaywrightManager(cdp_browser=browser)
    monkeypatch.setattr("mindroom.desktop.local_browser._async_playwright", lambda: manager)
    provider, relay = _install_fake_extension_start(monkeypatch, tmp_path, context)
    try:
        opener = await provider.open_tab(focus=False)
        popup = _FakePage()
        relay.tab_ownership = lambda tab_id: tab_id == 1  # A kept user tab, not an owned popup.
        dialog = Mock(
            type="prompt",
            message="Fixture prompt",
            default_value="",
            accept=AsyncMock(),
            dismiss=AsyncMock(),
        )
        context.add_external_page(popup)
        popup.emit("dialog", dialog)  # No yield to the asynchronous Page proof.
        assert list(provider.registry.tabs) == [opener.target_id]
        await asyncio.gather(*provider._background_tasks)
        tab = next(tab for tab in provider.registry.tabs.values() if tab.page is popup)
        assert tab.active_dialog is not None
        assert tab.active_dialog.dialog is dialog
        parked = asyncio.create_task(asyncio.Event().wait())
        tab.active_dialog.interrupted_task = parked
        pc.arm_dialog(tab, accept=True, prompt_text="discard this")

        async def detach(**_kwargs: object) -> frozenset[int]:
            assert parked.cancelling()
            assert tab.pending_dialog is None
            return frozenset()

        relay.stop.side_effect = detach
        if disconnect:
            browser.emit("disconnected")
        await provider.close()
        with pytest.raises(asyncio.CancelledError):
            await parked
        relay.stop.assert_awaited_once_with(close_agent_tabs=not disconnect)
        assert not tab.page.is_closed()
        assert tab.target_id not in provider.registry.retired_target_ids
        dialog.accept.assert_not_awaited()
        dialog.dismiss.assert_not_awaited()
    finally:
        await provider.close()


@pytest.mark.asyncio
async def test_live_dialog_list_tabs_human_dismissal_and_safe_teardown(  # noqa: PLR0915
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Open dialogs report cleanly in tabs(), clear on dialogclosed, and tear down safely by tab ownership."""
    import time  # noqa: PLC0415

    from mindroom.browser.browser_state_diff import SnapshotBaseline  # noqa: PLC0415

    user_page = _FakePage(url="https://user.example/mail", title_text="User Mail")
    context = _FakeContext([user_page])
    browser = _FakeBrowser([context])
    _patch_cdp_version_response(
        monkeypatch,
        httpx.Response(200, json={"webSocketDebuggerUrl": "ws://127.0.0.1:9222/devtools/browser/dlg"}),
    )
    _patch_fake_dns(monkeypatch, {"owned.example": "93.184.216.34"})
    monkeypatch.setattr(
        "mindroom.desktop.local_browser._async_playwright",
        lambda: _FakePlaywrightManager(cdp_browser=browser),
    )

    provider = _LocalPlaywrightDesktopBrowser(mode="cdp", output_dir=tmp_path / "dlg", cdp_url="http://127.0.0.1:9222")
    started = await provider.execute("start", {})
    user_tid = started.payload["tabs"][0]["targetId"]
    opened = await provider.execute("open", {"targetUrl": "https://owned.example/app", "observation": "none"})
    owned_tid = str(opened.payload["targetId"])
    user_tab = provider.registry.tabs[user_tid]
    owned_tab = provider.registry.tabs[owned_tid]
    owned_page = context.pages[-1]

    # Seed cached titles on both tabs and hang page.title() on owned_page to prove list_tabs skips it.
    owned_tab.snapshot_baseline = SnapshotBaseline(
        "https://owned.example/app",
        "https://owned.example",
        "Owned App",
        (),
        1,
        1,
        ("ai", True, None, 200, 12),
    )

    async def _hanging_title() -> str:
        await asyncio.sleep(30)
        return "never"

    owned_page.title = _hanging_title  # type: ignore[method-assign]
    owned_dialog_1 = SimpleNamespace(
        type="confirm",
        message="Proceed?",
        default_value="",
        accept=AsyncMock(),
        dismiss=AsyncMock(),
    )
    owned_page.emit("dialog", owned_dialog_1)

    t0 = time.monotonic()
    tabs_res = await provider.execute("tabs", {})
    assert (time.monotonic() - t0) < 0.5
    owned_entry = next(entry for entry in tabs_res.payload["tabs"] if entry["targetId"] == owned_tid)
    assert owned_entry["title"] == "Owned App"
    assert owned_entry["dialog"] == {"type": "confirm", "message": "Proceed?", "defaultValue": ""}
    assert "unresponsive" not in owned_entry

    # Human dismissal via dialogclosed clears active_dialog and drains a parked interrupted_task cleanly.
    unblock = asyncio.Event()

    async def _parked_click() -> None:
        await unblock.wait()

    parked = asyncio.create_task(_parked_click())
    assert owned_tab.active_dialog is not None
    owned_tab.active_dialog.interrupted_task = parked
    unblock.set()
    owned_page.emit("dialogclosed", owned_dialog_1)
    await asyncio.sleep(0.02)
    assert owned_tab.active_dialog is None
    assert not owned_tab.dialog_opened_event.is_set()
    assert parked.done()

    # Safe teardown: bridge-owned tab dismisses its dangling dialog BEFORE cdp.detach(); user tab NEVER auto-dismisses.
    events: list[str] = []
    owned_dismissed = asyncio.Event()

    async def _owned_dismiss() -> None:
        events.append("owned_dialog.dismiss")
        owned_dismissed.set()

    async def _owned_cdp_detach() -> None:
        await asyncio.wait_for(owned_dismissed.wait(), timeout=1.0)
        events.append("owned_cdp.detach")

    async def _user_cdp_detach() -> None:
        await asyncio.sleep(5.0)

    owned_tab.cdp_session._session = cast("Any", SimpleNamespace(detach=AsyncMock(side_effect=_owned_cdp_detach)))
    user_tab.cdp_session._session = cast("Any", SimpleNamespace(detach=AsyncMock(side_effect=_user_cdp_detach)))
    owned_dangling = SimpleNamespace(
        type="alert",
        message="Dangling",
        default_value="",
        accept=AsyncMock(),
        dismiss=AsyncMock(side_effect=_owned_dismiss),
    )
    user_dangling = SimpleNamespace(
        type="alert",
        message="Keep user open",
        default_value="",
        accept=AsyncMock(),
        dismiss=AsyncMock(),
    )
    owned_page.emit("dialog", owned_dangling)
    user_page.emit("dialog", user_dangling)

    t1 = time.monotonic()
    await provider.close()
    assert (time.monotonic() - t1) < 1.0
    assert events == ["owned_dialog.dismiss", "owned_cdp.detach"]
    user_dangling.dismiss.assert_not_awaited()
    user_dangling.accept.assert_not_awaited()
