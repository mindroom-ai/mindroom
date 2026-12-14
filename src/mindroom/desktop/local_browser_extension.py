"""Extension-mode relay lifecycle, on-demand tab discovery, and lazy debugger attachment."""

from __future__ import annotations

import asyncio
import hashlib
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4
from weakref import WeakKeyDictionary

from mindroom.browser.cdp_session import detach_cdp_session
from mindroom.browser.input_authority import check_browser_input, mark_browser_dispatch
from mindroom.desktop.browser_contract import PlaywrightBrowserError
from mindroom.desktop.browser_extension_hub import ExtensionRPCError
from mindroom.desktop.extension_cdp_relay import ExtensionCDPRelay
from mindroom.desktop.native_messaging_framing import MINDROOM_CHROME_WEB_STORE_URL

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from playwright.async_api import Page

    from mindroom.browser import page_controller as pc
    from mindroom.browser.page_snapshot import BrowserTabState
    from mindroom.desktop.browser_extension_hub import BrowserExtensionHub

_EXTENSION_ATTACH_PAGE_TIMEOUT_SECONDS = 15.0


class ExtensionBrowserController:
    """Manage ``ExtensionCDPRelay`` and lazy ``targetId <-> chromeTabId`` binding for extension mode."""

    def __init__(
        self,
        registry: pc.BrowserTabRegistry,
        *,
        extension_hub: BrowserExtensionHub,
        is_admitted: Callable[[BrowserTabState], bool],
        call_timeout_seconds: float = 90.0,
        scoped_cleanup: bool = False,
        is_closing: Callable[[], bool] = lambda: False,
        on_page_bound: Callable[[BrowserTabState], object] = lambda _: None,
        allow_private_networks: bool = False,
        allow_loopback: bool = False,
    ) -> None:
        self._registry = registry
        self._allow_private_networks, self._allow_loopback = allow_private_networks, allow_loopback
        self._hub = extension_hub
        self._call_timeout_seconds = call_timeout_seconds
        self._scoped_cleanup = scoped_cleanup
        self._known_tab_ids: set[int] = set()
        self._known_tab_browser: str | None = None
        self._is_closing = is_closing
        self._on_page_bound, self._is_admitted = on_page_bound, is_admitted
        # None is terminal; a redirect holds a unique token until its exact cleanup finishes.
        self._blocked_tab_ids: dict[int, object | None] = {}
        self.relay: ExtensionCDPRelay | None = None
        self.user_disconnected = False

        self.unattached_tab_ids: dict[str, int] = {}
        self._chrome_tab_to_target_id: dict[int, str] = {}
        self._target_id_to_chrome_tab: dict[str, int] = {}
        # Keep a detached Page's old proof until it dies, so it cannot bind to a successor.
        self._page_bindings: WeakKeyDictionary[Page, tuple[str, str, str]] = WeakKeyDictionary()
        self._page_ready: dict[int, asyncio.Event] = {}
        self._target_ownership: dict[str, bool | None] = {}

    def is_relay_for_active_peer(self) -> bool:
        """Return whether the running relay is still bound to the hub's active extension peer."""
        return not self._is_closing() and (
            self.relay is not None and self.relay.peer.connected and self._hub.active_peer is self.relay.peer
        )

    def should_auto_connect(self) -> bool:
        """Return whether an action should auto-connect the zero-attach relay."""
        return not self.user_disconnected and self._hub.active_peer is not None

    async def start_relay(self, *, on_relay_invalidated: Callable[[ExtensionCDPRelay], None]) -> str:
        """Start an authenticated loopback ``ExtensionCDPRelay`` bound to the active extension peer."""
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
                "Run `mindroom desktop install-browser-extension` to register the local host. "
                f"Install MindRoom Browser Control from the Chrome Web Store ({MINDROOM_CHROME_WEB_STORE_URL}) "
                "or load the unpacked extension, then verify it shows Connected in the toolbar popup."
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

        # Tab IDs survive a transport reconnect, but are only unique within a browser instance.
        browser = peer.instance_id or peer.peer_id
        if browser != self._known_tab_browser:
            self._known_tab_ids = set()
            self._known_tab_browser = browser
        self._blocked_tab_ids = self._hub.tab_quarantine(peer)
        relay = ExtensionCDPRelay(
            self._hub,
            peer,
            rpc_timeout_seconds=self._call_timeout_seconds,
            scoped_cleanup=self._scoped_cleanup,
            known_tab_ids=self._known_tab_ids if self._scoped_cleanup else None,
            on_tab_detached=lambda tab, _: self._drop_tab(relay, tab, retire=False),
            on_tab_removed=lambda tab: self._drop_tab(relay, tab),
            on_clear_console=lambda tab: self._clear_tab_console(relay, tab),
            on_bfcache_restore=lambda tab: self._refuse_rebound_restore(relay, tab),
            on_peer_disconnect=lambda: on_relay_invalidated(relay),
            allow_private_networks=self._allow_private_networks,
            allow_loopback=self._allow_loopback,
        )
        try:
            ws_url = await relay.start()
        except (OSError, RuntimeError) as exc:
            msg = f"Failed to start browser extension CDP relay: {exc}"
            raise PlaywrightBrowserError(msg) from exc
        self.relay = relay
        return ws_url

    def _target_id_for_chrome_tab(self, chrome_tab_id: int) -> str:
        peer = self.relay.peer if self.relay is not None else self._hub.active_peer
        if peer is not None:
            scope = peer.instance_id or peer.peer_id
            candidate = hashlib.sha256(f"{scope}:{chrome_tab_id}".encode()).hexdigest()[:12]
            if (
                candidate not in self._registry.retired_target_ids
                and candidate not in self._registry.tabs
                and self._target_id_to_chrome_tab.get(candidate, chrome_tab_id) == chrome_tab_id
            ):
                return candidate
        while True:
            candidate = uuid4().hex[:12]
            if (
                candidate not in self._registry.tabs
                and candidate not in self._target_id_to_chrome_tab
                and candidate not in self._registry.retired_target_ids
            ):
                return candidate

    async def classify_bound_tab(  # noqa: PLR0911 - distinct proven classifications and fail-closed exits
        self,
        target_id: str,
        page: Page,
    ) -> Literal["user", "fresh-guarded", "rebound-guarded", "popup"] | None:
        """Classify the exact attachment; lack of ownership proof is not evidence of a user tab."""
        relay = self.relay
        if relay is None or not self.is_bound(target_id, page) or self.is_target_blocked(target_id):
            return None
        tab_id = self._target_id_to_chrome_tab[target_id]
        owned = self._target_ownership.get(target_id)
        try:
            if owned is None:
                # LEGACY_COMPAT: Browser extension attaches without ownership metadata.
                # Legacy format: Attach messages omit agentCreated, leaving ownership unknown.
                # Last legacy release: Browser extension v1.1.0; v1.2.0 sends agentCreated on attach.
                # Handling: Use only the exact tabs.list row; missing evidence never admits a user tab.
                # Coverage: tests/test_desktop_extension_cdp_relay.py::test_extension_e2e_unproved_reattach_is_not_reloaded
                inventory = await relay.list_tabs()
                if self.relay is not relay or not self.is_bound(target_id, page) or self.is_target_blocked(target_id):
                    return None
                row = next((raw for raw in inventory if type(raw.get("tabId")) is int and raw["tabId"] == tab_id), {})
                if not isinstance(owned := row.get("agentCreated"), bool):
                    return None
                self._target_ownership[target_id] = self._registry.tabs[target_id].owns_tab = owned
            if owned and relay.tab_has_opener(tab_id):
                return "popup"
            if owned and relay.tab_created_here(tab_id):
                return "fresh-guarded"
            opener = await page.opener()
        except Exception:
            return None
        if self.relay is not relay or not self.is_bound(target_id, page) or self.is_target_blocked(target_id):
            return None
        if any(tab.page is opener and tab.owns_tab for tab in self._registry.tabs.values()):
            return "popup"
        owned = self._target_ownership[target_id]
        return None if owned is None else ("rebound-guarded" if owned else "user")

    def is_target_blocked(self, target_id: str) -> bool:
        """Check the Chrome tab identity, not the transient Page or debugger attachment."""
        return self._target_id_to_chrome_tab.get(target_id) in self._blocked_tab_ids

    def bind_redirect_quarantine(self, target_id: str, page: Page) -> Callable[[], Callable[[], None] | None] | None:
        """Capture the exact Chrome tab before URL validation can race with a rebind."""
        relay = self.relay
        if relay is None or not self.is_bound(target_id, page):
            return None
        tab_id = self._target_id_to_chrome_tab[target_id]
        blocked = self._blocked_tab_ids

        def quarantine() -> Callable[[], None] | None:
            if tab_id in blocked and blocked[tab_id] is None:
                return None
            token = blocked[tab_id] = object()

            def current() -> bool:
                return self.relay is relay and self.is_bound(target_id, page)

            def complete() -> None:
                if blocked.get(tab_id) is token and current():
                    self._hub.clear_tab_console(relay.peer, tab_id)
                    blocked.pop(tab_id)

            return complete if current() else None

        return quarantine

    def _clear_tab_console(self, relay: ExtensionCDPRelay, tab_id: int) -> None:
        if (
            self.relay is relay
            and (target_id := self._chrome_tab_to_target_id.get(tab_id)) is not None
            and (tab := self._registry.tabs.get(target_id)) is not None
        ):
            tab.console.clear()

    async def refuse_popup(self, target_id: str, page: Page) -> None:
        """Quarantine a bound popup before asking Chrome to close it if still owned."""
        if (relay := self.relay) is not None and self.is_bound(target_id, page):
            tab_id = self._target_id_to_chrome_tab[target_id]
            self._blocked_tab_ids[tab_id] = None
            await relay.close_owned_popup(tab_id)

    def _refuse_rebound_restore(self, relay: ExtensionCDPRelay, tab_id: int) -> None:
        target_id = self._chrome_tab_to_target_id.get(tab_id)
        if (
            self.relay is relay
            and target_id is not None
            and (tab := self._registry.tabs.get(target_id)) is not None
            and tab.owns_tab
            and not relay.tab_created_here(tab_id)
            and self.is_bound(tab.target_id, tab.page)
        ):
            self._blocked_tab_ids[tab_id] = None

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
            and (tab := self._registry.tabs.get(target_id)) is not None
            and tab.page is page
            and (chrome_tab_id := self._target_id_to_chrome_tab.get(target_id)) is not None
            and relay.tab_for_page_identity(binding[1], binding[2]) == chrome_tab_id
        )

    async def bind_new_page(
        self,
        page: Page,
        relay: ExtensionCDPRelay,
        *,
        expected_target_id: str | None = None,
    ) -> str | None:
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
        attachment_id = info.get("mindroomAttachmentId")
        if (
            self.relay is not relay
            or not self.is_relay_for_active_peer()
            or page.is_closed()
            or not isinstance(cdp_target, str)
            or not isinstance(attachment_id, str)
            or (chrome_tab_id := relay.tab_for_page_identity(cdp_target, attachment_id)) is None
            or (expected_target_id is not None and self.unattached_tab_ids.get(expected_target_id) != chrome_tab_id)
        ):
            return None
        existing_id = self._chrome_tab_to_target_id.get(chrome_tab_id)
        if page in self._page_bindings or existing_id in self._registry.tabs:
            return existing_id if existing_id is not None and self.is_bound(existing_id, page) else None
        target_id = self._remember_unattached_tab(chrome_tab_id)
        owned = self._target_ownership[target_id] = relay.tab_ownership(chrome_tab_id)
        self._registry.register(page, attach_dialog_handler=owned is True, target_id=target_id)
        self.unattached_tab_ids.pop(target_id, None)
        self._page_bindings[page] = (target_id, cdp_target, attachment_id)

        def on_close(_page: Page) -> None:
            self._on_bound_page_closed(relay, chrome_tab_id, target_id, page)

        page.on("close", on_close)
        self._on_page_bound(self._registry.tabs[target_id])
        if (ready := self._page_ready.get(chrome_tab_id)) is not None:
            ready.set()
        return target_id

    async def ensure_target_attached(  # noqa: C901 - one scoped attach and Page-proof waiter
        self,
        target_id: str,
        *,
        live_pages: Callable[[], Iterable[Page]],
    ) -> None:
        """Attach once per Chrome tab and wait for that tab's verified Page, not just the next callback."""
        if target_id in self._registry.tabs or target_id in self._registry.retired_target_ids:
            return
        if target_id not in self.unattached_tab_ids:
            await self.list_tabs()  # Recover a stable ID from the current Chrome catalogue.
        chrome_tab_id = self.unattached_tab_ids.get(target_id)
        if chrome_tab_id is None or chrome_tab_id in self._blocked_tab_ids:
            return
        relay = self.relay
        if relay is None:
            msg = "Browser extension relay is not connected."
            raise PlaywrightBrowserError(msg)

        def before_send() -> None:
            if (
                self.relay is not relay
                or self.unattached_tab_ids.get(target_id) != chrome_tab_id
                or target_id in self._registry.retired_target_ids
                or chrome_tab_id in self._blocked_tab_ids
            ):
                msg = f"Browser extension tab {target_id!r} is no longer available to attach."
                raise PlaywrightBrowserError(msg)
            check_browser_input()

        ready = self._page_ready.get(chrome_tab_id)
        try:
            if ready is not None:
                await ready.wait()
            else:
                ready = self._page_ready[chrome_tab_id] = asyncio.Event()
                try:
                    announced = relay.has_announced_page(chrome_tab_id)
                    if not announced:
                        await relay.attach_tab(chrome_tab_id, before_send=before_send)
                    async with asyncio.timeout(min(self._call_timeout_seconds, _EXTENSION_ATTACH_PAGE_TIMEOUT_SECONDS)):
                        if announced:
                            await self._recover_page(relay, target_id, live_pages())
                        await ready.wait()
                finally:
                    if self._page_ready.get(chrome_tab_id) is ready:
                        self._page_ready.pop(chrome_tab_id)
                    ready.set()
        except (ExtensionRPCError, TimeoutError) as exc:
            msg = (
                f"Timed out waiting for browser extension tab {target_id!r} to attach."
                if isinstance(exc, TimeoutError)
                else str(exc)
            )
            raise PlaywrightBrowserError(msg) from exc
        tab = self._registry.tabs.get(target_id)
        if self.relay is not relay or tab is None or not self.is_bound(target_id, tab.page):
            msg = f"Browser extension tab {target_id!r} closed or detached before page initialization."
            raise PlaywrightBrowserError(msg)

    async def _recover_page(self, relay: ExtensionCDPRelay, target_id: str, pages: Iterable[Page]) -> None:
        # A fresh request can recover a missed proof, without reattaching or replaying input.
        for page in pages:
            if await self.bind_new_page(page, relay, expected_target_id=target_id) == target_id:
                return

    async def activate_tab(self, target_id: str, page: Page) -> None:
        """Activate the verified Chrome tab and its window."""
        relay = self.relay
        chrome_tab_id = self._target_id_to_chrome_tab.get(target_id)
        if relay is None or chrome_tab_id is None:
            msg = f"Browser extension tab {target_id!r} is no longer attached."
            raise PlaywrightBrowserError(msg)

        def before_send() -> None:
            tab = self._registry.tabs.get(target_id)
            if self.relay is not relay or tab is None or tab.page is not page or not self._is_admitted(tab):
                msg = f"Browser extension tab {target_id!r} is no longer attached."
                raise PlaywrightBrowserError(msg)
            mark_browser_dispatch()

        await relay.activate_tab(chrome_tab_id, before_send=before_send)

    async def close_tab(self, target_id: str) -> bool:
        """Close an attached or unattached tab via Chrome, refreshing the catalog after reconnect."""
        if target_id in self._registry.retired_target_ids or self.is_target_blocked(target_id):
            return False
        relay = self.relay
        chrome_tab_id = self._target_id_to_chrome_tab.get(target_id)
        if relay is None or chrome_tab_id is None:
            return False
        bound = self._registry.tabs.get(target_id)

        def can_close() -> bool:
            return (
                self.relay is relay
                and self.is_relay_for_active_peer()
                and (
                    self._is_admitted(bound)
                    if bound is not None
                    else self._is_unbound_user_tab(relay, target_id, chrome_tab_id)
                )
            )

        def before_send() -> None:
            if not can_close():
                msg = f"Browser extension tab {target_id!r} is no longer available to close."
                raise PlaywrightBrowserError(msg)
            mark_browser_dispatch()

        if not can_close():
            return False
        # The extension's onRemoved event can clear the registry before the RPC returns.
        await relay.remove_tab(chrome_tab_id, before_send=before_send)
        if relay is self.relay:
            self._drop_tab(relay, chrome_tab_id)
        else:
            # Retire the confirmed close, even if an external disconnect cleared the old mapping first.
            self._registry.remove(target_id)
        return True

    async def close_requires_admission(self, target_id: str) -> bool:
        """Require native proof for owned tabs; unbound user tabs can close without a debugger."""
        if target_id in self._registry.tabs:
            return True
        if target_id in self._registry.retired_target_ids or self.is_target_blocked(target_id):
            return False
        if self._target_ownership.get(target_id) is None:
            await self.list_tabs()
        return self._target_ownership.get(target_id) is True and not self.is_target_blocked(target_id)

    def _remember_unattached_tab(self, chrome_tab_id: int) -> str:
        target_id = self._chrome_tab_to_target_id.get(chrome_tab_id)
        if target_id is not None and target_id in self._registry.retired_target_ids:
            self.unattached_tab_ids.pop(target_id, None)
            self._target_id_to_chrome_tab.pop(target_id, None)
            self._target_ownership.pop(target_id, None)
            target_id = None
        if target_id is None:
            target_id = self._target_id_for_chrome_tab(chrome_tab_id)
            self._chrome_tab_to_target_id[chrome_tab_id] = target_id
            self._target_id_to_chrome_tab[target_id] = chrome_tab_id
        self.unattached_tab_ids[target_id] = chrome_tab_id
        return target_id

    def _is_unbound_user_tab(self, relay: ExtensionCDPRelay, target_id: str, tab_id: int) -> bool:
        return (
            self.unattached_tab_ids.get(target_id) == tab_id
            and self._target_ownership.get(target_id) is False
            and tab_id not in self._blocked_tab_ids
            and tab_id not in self._page_ready
            and target_id not in self._registry.tabs
            and target_id not in self._registry.retired_target_ids
            and not relay.has_announced_page(tab_id)
        )

    async def list_tabs(self) -> tuple[list[dict[str, Any]], bool]:  # noqa: C901 - merge verified Pages with the Chrome catalogue
        """Return visible tabs and whether Chrome reported an empty, unfiltered inventory."""
        relay = self.relay
        if relay is None:
            return [], False

        known_tabs = self._chrome_tab_to_target_id.copy()
        try:
            raw_tabs = await relay.list_tabs()
        except ExtensionRPCError as exc:
            raise PlaywrightBrowserError(str(exc)) from exc
        if relay is not self.relay:
            msg = "Browser extension relay changed while listing tabs."
            raise PlaywrightBrowserError(msg)

        inventory = {raw["tabId"]: raw for raw in raw_tabs if type(raw.get("tabId")) is int}
        for tab_id in known_tabs.keys() - inventory.keys():
            if self._chrome_tab_to_target_id.get(tab_id) == known_tabs[tab_id]:
                self._drop_tab(relay, tab_id)
        unbound: dict[str, int] = {}
        for tab_id, raw in inventory.items():
            target_id = self._chrome_tab_to_target_id.get(tab_id)
            ownership = raw.get("agentCreated")
            if target_id is not None and (tab := self._registry.tabs.get(target_id)) is not None:
                if isinstance(ownership, bool):
                    self._target_ownership[tab.target_id] = tab.owns_tab = ownership
                continue
            if raw.get("attachable") is True:
                # Remember owned targets for explicit reattachment, without publishing their raw metadata.
                target_id = self._remember_unattached_tab(tab_id)
                self._target_ownership[target_id] = ownership if isinstance(ownership, bool) else None
                if ownership is False:
                    unbound[target_id] = tab_id
            elif target_id is not None:
                self.unattached_tab_ids.pop(target_id, None)

        bound_tabs = await self._registry.list_tabs(include=self._is_admitted)
        if relay is not self.relay or not self.is_relay_for_active_peer():
            return [], False
        # Per-tab active means browser foreground, not the agent's activeTargetId.
        visible = [
            {
                **entry,
                "active": bool(inventory.get(self._target_id_to_chrome_tab[entry["targetId"]], {}).get("active")),
                "attached": True,
                "owned": self._registry.tabs[entry["targetId"]].owns_tab,
            }
            for entry in bound_tabs
        ]
        visible.extend(
            {
                "active": bool(inventory[tab_id].get("active")),
                "attached": False,
                "owned": False,
                "targetId": target_id,
                "title": str(inventory[tab_id].get("title") or ""),
                "url": str(inventory[tab_id].get("url") or ""),
            }
            for target_id, tab_id in unbound.items()
            if self._is_unbound_user_tab(relay, target_id, tab_id)
        )
        return visible, not raw_tabs

    def _on_bound_page_closed(self, relay: ExtensionCDPRelay, tab: int, target: str, page: Page) -> None:
        if (
            self.relay is relay
            and page in self._page_bindings
            and self._chrome_tab_to_target_id.get(tab) == target
            and target not in self._registry.tabs
        ):
            self.unattached_tab_ids[target] = tab

    def _drop_tab(self, relay: ExtensionCDPRelay, chrome_tab_id: int, *, retire: bool = True) -> None:
        if relay is not self.relay:
            return
        if (ready := self._page_ready.pop(chrome_tab_id, None)) is not None:
            ready.set()
        if (target_id := self._chrome_tab_to_target_id.get(chrome_tab_id)) is None:
            return
        if (tab := self._registry.tabs.get(target_id)) is not None:
            tab.owns_tab = False  # Chrome, not Page teardown, owns dismissal/closure on detach.
        self._registry.remove(target_id, retire=retire)
        self._target_ownership.pop(target_id, None)
        if not retire:
            self.unattached_tab_ids[target_id] = chrome_tab_id
            return
        self._chrome_tab_to_target_id.pop(chrome_tab_id)
        self._target_id_to_chrome_tab.pop(target_id, None)
        self.unattached_tab_ids.pop(target_id, None)

    def reset_session_state(self) -> tuple[ExtensionCDPRelay | None, dict[int, str]]:
        """Clear session state, handing the relay and its target map to async cleanup."""
        targets = self._chrome_tab_to_target_id.copy()
        for ready in self._page_ready.values():
            ready.set()
        self._page_ready.clear()
        self._page_bindings.clear()
        self.unattached_tab_ids.clear()
        self._chrome_tab_to_target_id.clear()
        self._target_id_to_chrome_tab.clear()
        self._target_ownership.clear()
        relay, self.relay = self.relay, None
        return relay, targets


__all__ = ["ExtensionBrowserController"]
