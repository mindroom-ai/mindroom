"""Extension-mode relay lifecycle, on-demand tab discovery, and lazy debugger attachment."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from mindroom.browser.cdp_session import detach_cdp_session
from mindroom.browser.input_authority import check_browser_input, mark_browser_dispatch
from mindroom.desktop.browser_contract import PlaywrightBrowserError
from mindroom.desktop.browser_extension_hub import BrowserExtensionHub, ExtensionRPCError
from mindroom.desktop.extension_cdp_relay import ExtensionCDPRelay

if TYPE_CHECKING:
    from collections.abc import Callable

    from playwright.async_api import Page

    from mindroom.browser import page_controller as pc

_EXTENSION_ATTACH_PAGE_TIMEOUT_SECONDS = 15.0


class ExtensionBrowserController:
    """Manage ``ExtensionCDPRelay`` and lazy ``targetId <-> chromeTabId`` binding for extension mode."""

    def __init__(
        self,
        registry: pc.BrowserTabRegistry,
        *,
        extension_hub: BrowserExtensionHub | None = None,
        call_timeout_seconds: float = 90.0,
    ) -> None:
        self._registry = registry
        self._hub = extension_hub
        self._owns_hub = False
        self._call_timeout_seconds = call_timeout_seconds
        self.relay: ExtensionCDPRelay | None = None
        self.user_disconnected = False

        self.unattached_tab_ids: dict[str, int] = {}
        self._chrome_tab_to_target_id: dict[int, str] = {}
        self._target_id_to_chrome_tab: dict[str, int] = {}
        self._page_bindings: dict[Page, tuple[str, str]] = {}
        self._page_ready: dict[int, asyncio.Event] = {}

    @property
    def hub(self) -> BrowserExtensionHub | None:
        """Return the active browser extension hub, if configured or started."""
        return self._hub

    def has_connected_peer(self) -> bool:
        """Return whether an extension peer is currently connected to the hub."""
        return self._hub is not None and self._hub.active_peer is not None

    def is_relay_for_active_peer(self) -> bool:
        """Return whether the running relay is still bound to the hub's active extension peer."""
        return (
            self.relay is not None
            and self.relay.peer.connected
            and (self._hub is None or self._hub.active_peer is self.relay.peer)
        )

    def should_auto_connect(self) -> bool:
        """Return whether ``tabs`` / ``status`` should auto-connect the zero-attach relay."""
        return not self.user_disconnected and self.has_connected_peer()

    async def start_relay(self, *, on_relay_invalidated: Callable[[ExtensionCDPRelay], None]) -> str:
        """Start an authenticated loopback ``ExtensionCDPRelay`` bound to the active extension peer."""
        if self._hub is None:
            self._hub = BrowserExtensionHub()
            self._owns_hub = True
        if not self._hub.running:
            try:
                await self._hub.start()
            except (OSError, RuntimeError) as exc:
                msg = f"Failed to start browser extension relay hub: {exc}"
                raise PlaywrightBrowserError(msg) from exc
        peer = self._hub.active_peer
        if peer is None or not peer.connected:
            msg = (
                "MindRoom Browser Control extension is not connected. "
                "Run `mindroom desktop install-browser-extension`, load the unpacked extension in your browser, "
                "and verify it shows Connected in the toolbar popup."
            )
            raise PlaywrightBrowserError(msg)
        if peer.paused:
            msg = (
                "MindRoom Browser Control extension is paused. "
                "Resume it from the MindRoom Browser toolbar popup and retry."
            )
            raise PlaywrightBrowserError(msg)

        async with peer.relay_retirement:
            # Retire only the previous relay on this connection, then recheck the pinned request.
            if self._hub.active_peer is not peer or not peer.connected or peer.paused:
                msg = "Browser extension is no longer available for setup."
                raise PlaywrightBrowserError(msg)
            check_browser_input()

        relay = ExtensionCDPRelay(
            self._hub,
            peer,
            rpc_timeout_seconds=self._call_timeout_seconds,
            on_tab_detached=lambda tab, _: self._drop_tab(relay, tab),
            on_tab_removed=lambda tab: self._drop_tab(relay, tab),
            on_peer_disconnect=lambda: on_relay_invalidated(relay),
        )
        try:
            ws_url = await relay.start()
        except (OSError, RuntimeError) as exc:
            msg = f"Failed to start browser extension CDP relay: {exc}"
            raise PlaywrightBrowserError(msg) from exc
        self.relay = relay
        return ws_url

    def _allocate_unattached_target_id(self) -> str:
        target_id = uuid4().hex[:12]
        while (
            target_id in self._registry.tabs
            or target_id in self.unattached_tab_ids
            or target_id in self._registry.retired_target_ids
        ):
            target_id = uuid4().hex[:12]
        return target_id

    def is_bound(self, target_id: str, page: Page) -> bool:
        """Check cached proof against the live relay without another browser round trip."""
        relay = self.relay
        binding = self._page_bindings.get(page)
        return (
            relay is not None
            and self.is_relay_for_active_peer()
            and not page.is_closed()
            and binding is not None
            and binding[0] == target_id
            and (chrome_tab_id := self._target_id_to_chrome_tab.get(target_id)) is not None
            and relay.tab_for_page_identity(binding[1]) == chrome_tab_id
        )

    async def bind_new_page(self, page: Page, relay: ExtensionCDPRelay) -> str | None:
        """Register a Page only after its page-scoped CDP session proves the current attachment."""
        if self.relay is not relay or not self.is_relay_for_active_peer() or page.is_closed():
            return None
        if (binding := self._page_bindings.get(page)) is not None:
            return binding[0] if self.is_bound(binding[0], page) else None
        try:
            async with asyncio.timeout(min(self._call_timeout_seconds, _EXTENSION_ATTACH_PAGE_TIMEOUT_SECONDS)):
                cdp = await page.context.new_cdp_session(page)
                try:
                    info = await cdp.send("Target.getTargetInfo")
                finally:
                    await detach_cdp_session(cdp, fast=True)
        except Exception:
            return None  # Closed, detached or otherwise not a verified extension page.
        raw_target = info.get("targetInfo")
        cdp_target = raw_target.get("targetId") if isinstance(raw_target, dict) else None
        if (
            self.relay is not relay
            or not self.is_relay_for_active_peer()
            or page.is_closed()
            or not isinstance(cdp_target, str)
            or (chrome_tab_id := relay.tab_for_page_identity(cdp_target)) is None
        ):
            return None
        target_id = self._chrome_tab_to_target_id.get(chrome_tab_id)
        if target_id is not None and (tab := self._registry.tabs.get(target_id)) is not None:
            return target_id if tab.page is page and self.is_bound(target_id, page) else None
        target_id = target_id or self._allocate_unattached_target_id()
        self._registry.register(page, attach_dialog_handler=False, target_id=target_id)
        self.unattached_tab_ids.pop(target_id, None)
        self._chrome_tab_to_target_id[chrome_tab_id] = target_id
        self._target_id_to_chrome_tab[target_id] = chrome_tab_id
        self._page_bindings[page] = (target_id, cdp_target)
        page.on("close", lambda _=None: self._on_bound_page_closed(relay, chrome_tab_id, target_id, page))
        if (ready := self._page_ready.get(chrome_tab_id)) is not None:
            ready.set()
        return target_id

    async def ensure_target_attached(self, target_id: str) -> None:
        """Attach once per Chrome tab and wait for that tab's verified Page, not just the next callback."""
        chrome_tab_id = self.unattached_tab_ids.get(target_id)
        if chrome_tab_id is None:
            return
        relay = self.relay
        if relay is None:
            msg = "Browser extension relay is not connected."
            raise PlaywrightBrowserError(msg)
        ready = self._page_ready.get(chrome_tab_id)
        try:
            async with asyncio.timeout(min(self._call_timeout_seconds, _EXTENSION_ATTACH_PAGE_TIMEOUT_SECONDS)):
                if ready is not None:
                    await ready.wait()
                else:
                    ready = self._page_ready[chrome_tab_id] = asyncio.Event()
                    try:
                        await relay.attach_tab(chrome_tab_id, before_send=check_browser_input)
                        await ready.wait()
                    finally:
                        if self._page_ready.get(chrome_tab_id) is ready:
                            self._page_ready.pop(chrome_tab_id)
                        ready.set()
        except ExtensionRPCError as exc:
            raise PlaywrightBrowserError(str(exc)) from exc
        except TimeoutError as exc:
            msg = f"Timed out waiting for browser extension tab {target_id!r} to attach."
            raise PlaywrightBrowserError(msg) from exc
        tab = self._registry.tabs.get(target_id)
        if self.relay is not relay or tab is None or not self.is_bound(target_id, tab.page):
            msg = f"Browser extension tab {target_id!r} closed or detached before page initialization."
            raise PlaywrightBrowserError(msg)

    async def activate_tab(self, target_id: str, page: Page) -> None:
        """Activate the verified Chrome tab and its window."""
        relay = self.relay
        chrome_tab_id = self._target_id_to_chrome_tab.get(target_id)
        if relay is None or chrome_tab_id is None:
            msg = f"Browser extension tab {target_id!r} is no longer attached."
            raise PlaywrightBrowserError(msg)

        def before_send() -> None:
            if self.relay is not relay or not self.is_bound(target_id, page):
                msg = f"Browser extension tab {target_id!r} is no longer attached."
                raise PlaywrightBrowserError(msg)
            mark_browser_dispatch()

        await relay.activate_tab(chrome_tab_id, before_send=before_send)

    async def close_unattached_tab(self, target_id: str) -> bool:
        """Close an unattached tab directly without attaching the Chrome debugger."""
        relay = self.relay
        chrome_tab_id = self.unattached_tab_ids.get(target_id)
        if relay is None or chrome_tab_id is None:
            return False

        def require_unattached() -> None:
            if self.relay is not relay or self.unattached_tab_ids.get(target_id) != chrome_tab_id:
                msg = f"Browser extension tab {target_id!r} is no longer unattached. Refresh tabs before closing it."
                raise PlaywrightBrowserError(msg)
            mark_browser_dispatch()

        await relay.remove_tab(chrome_tab_id, before_send=require_unattached)
        self._drop_tab(relay, chrome_tab_id)
        return True

    async def list_tabs(self) -> list[dict[str, Any]]:  # noqa: C901 - reconcile the two tab inventories
        """List attached Playwright tabs alongside attachable unattached extension tabs."""
        bound_tabs = await self._registry.list_tabs()
        bound_by_id = {str(entry["targetId"]): entry for entry in bound_tabs}
        if self.relay is None:
            return [{**entry, "attached": True, "owned": False} for entry in bound_tabs]

        try:
            raw_tabs = await self.relay.list_tabs()
        except ExtensionRPCError as exc:
            raise PlaywrightBrowserError(str(exc)) from exc

        seen_chrome_ids: set[int] = set()
        emitted_bound_ids: set[str] = set()
        combined: list[dict[str, Any]] = []
        for raw in raw_tabs:
            tab_id = raw.get("tabId")
            if isinstance(tab_id, bool) or not isinstance(tab_id, int):
                continue
            seen_chrome_ids.add(tab_id)
            owned = bool(raw.get("agentCreated", False))
            existing_tid = self._chrome_tab_to_target_id.get(tab_id)
            if existing_tid is not None and existing_tid in self._registry.tabs:
                if existing_tid in bound_by_id:
                    emitted_bound_ids.add(existing_tid)
                    combined.append({**bound_by_id[existing_tid], "attached": True, "owned": owned})
                continue
            if not raw.get("attachable", False):
                continue
            if existing_tid is not None and existing_tid in self.unattached_tab_ids:
                tid = existing_tid
            else:
                tid = self._allocate_unattached_target_id()
                self.unattached_tab_ids[tid] = tab_id
                self._chrome_tab_to_target_id[tab_id] = tid
                self._target_id_to_chrome_tab[tid] = tab_id
            combined.append(
                {
                    "active": bool(raw.get("active", False)),
                    "attached": False,
                    "owned": owned,
                    "targetId": tid,
                    "title": str(raw.get("title") or ""),
                    "url": str(raw.get("url") or ""),
                },
            )

        for stale_tid, stale_chrome_id in list(self.unattached_tab_ids.items()):
            if stale_chrome_id not in seen_chrome_ids:
                self.unattached_tab_ids.pop(stale_tid, None)
                self._chrome_tab_to_target_id.pop(stale_chrome_id, None)
                self._target_id_to_chrome_tab.pop(stale_tid, None)
                self._registry.retired_target_ids.add(stale_tid)

        combined.extend(
            {**entry, "attached": True, "owned": False}
            for entry in bound_tabs
            if str(entry["targetId"]) not in emitted_bound_ids and str(entry["targetId"]) in self._registry.tabs
        )
        return combined

    def _on_bound_page_closed(self, relay: ExtensionCDPRelay, tab: int, target: str, page: Page) -> None:
        self._page_bindings.pop(page, None)
        if self._chrome_tab_to_target_id.get(tab) == target:
            self._drop_tab(relay, tab)

    def _drop_tab(self, relay: ExtensionCDPRelay, chrome_tab_id: int) -> None:
        if self.relay is not relay:
            return
        if (ready := self._page_ready.pop(chrome_tab_id, None)) is not None:
            ready.set()
        if (target_id := self._chrome_tab_to_target_id.pop(chrome_tab_id, None)) is not None:
            self._target_id_to_chrome_tab.pop(target_id, None)
            self.unattached_tab_ids.pop(target_id, None)
            self._registry.remove(target_id)
            self._registry.retired_target_ids.add(target_id)

    def reset_session_state(self) -> ExtensionCDPRelay | None:
        """Clear session tab mappings and detach the relay reference for async cleanup."""
        for ready in self._page_ready.values():
            ready.set()
        self._page_ready.clear()
        self._page_bindings.clear()
        self.unattached_tab_ids.clear()
        self._chrome_tab_to_target_id.clear()
        self._target_id_to_chrome_tab.clear()
        relay, self.relay = self.relay, None
        return relay

    async def stop_owned_hub(self) -> None:
        """Stop the fallback ``BrowserExtensionHub`` if this controller created it."""
        if self._owns_hub and self._hub is not None:
            hub, self._hub, self._owns_hub = self._hub, None, False
            with suppress(Exception):
                await hub.stop()


__all__ = ["ExtensionBrowserController"]
