"""Extension-mode relay lifecycle, on-demand tab discovery, and lazy debugger attachment."""

from __future__ import annotations

import asyncio
import hashlib
from collections import deque
from contextlib import suppress
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from mindroom.desktop.browser_contract import PlaywrightBrowserError
from mindroom.desktop.browser_extension_hub import BrowserExtensionHub, ExtensionRPCError
from mindroom.desktop.extension_cdp_relay import ExtensionCDPRelay

if TYPE_CHECKING:
    from collections.abc import Callable

    from playwright.async_api import Page

    from mindroom.browser import page_controller as pc

_EXTENSION_ATTACH_PAGE_TIMEOUT_SECONDS = 15.0
_STOP_TAB_LIST_TIMEOUT_SECONDS = 2.0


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
        self._owned_target_ids: set[str] = set()
        self._known_ownership_target_ids: set[str] = set()
        self._pending_attached_chrome_tabs: deque[tuple[int, bool | None]] = deque()
        self._attach_lock = asyncio.Lock()
        self._pending_bind_chrome_tab_id: int | None = None
        self._pending_page_future: asyncio.Future[Page] | None = None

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
        """Return whether an action should auto-connect the zero-attach relay."""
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
        if peer is None:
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

        relay = ExtensionCDPRelay(
            self._hub,
            peer,
            rpc_timeout_seconds=self._call_timeout_seconds,
            on_before_attach_event=self._on_before_attach_event,
            on_tab_detached=self._on_tab_detached,
            on_tab_removed=self._on_tab_removed,
            on_peer_disconnect=lambda: on_relay_invalidated(relay),
        )
        try:
            ws_url = await relay.start()
        except (OSError, RuntimeError) as exc:
            msg = f"Failed to start browser extension CDP relay: {exc}"
            raise PlaywrightBrowserError(msg) from exc
        self.relay = relay
        return ws_url

    def _on_before_attach_event(self, chrome_tab_id: int, owned: bool | None) -> None:
        self._pending_attached_chrome_tabs.append((chrome_tab_id, owned))

    def _target_id_for_chrome_tab(self, chrome_tab_id: int) -> str:
        peer = self.relay.peer if self.relay is not None else self._hub.active_peer if self._hub is not None else None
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

    def is_target_owned(self, target_id: str) -> bool:
        """Return the last ownership reported by Chrome for a known target."""
        return target_id in self._owned_target_ids

    def has_known_ownership(self, target_id: str) -> bool:
        """Return whether Chrome has confirmed ownership for this target."""
        return target_id in self._known_ownership_target_ids

    def _record_ownership(self, target_id: str, *, owned: bool) -> None:
        self._known_ownership_target_ids.add(target_id)
        if owned:
            self._owned_target_ids.add(target_id)
        else:
            self._owned_target_ids.discard(target_id)

    def _forget_ownership(self, target_id: str) -> None:
        self._known_ownership_target_ids.discard(target_id)
        self._owned_target_ids.discard(target_id)

    def bind_new_page(self, page: Page, *, attach_dialog_handler: bool) -> str:
        """Register one newly attached Playwright ``Page`` while preserving any pre-assigned ``targetId``."""
        if any(tab.page is page for tab in self._registry.tabs.values()):
            return self._registry.register(page, attach_dialog_handler=attach_dialog_handler)
        chrome_tab_id, owned = (
            self._pending_attached_chrome_tabs.popleft() if self._pending_attached_chrome_tabs else (None, None)
        )
        target_id = None
        if chrome_tab_id is not None:
            existing_tid = self._chrome_tab_to_target_id.get(chrome_tab_id)
            if owned is None and existing_tid is not None and self.has_known_ownership(existing_tid):
                owned = self.is_target_owned(existing_tid)
            if (
                existing_tid is not None
                and existing_tid in self.unattached_tab_ids
                and existing_tid not in self._registry.retired_target_ids
            ):
                target_id = existing_tid
            else:
                target_id = self._target_id_for_chrome_tab(chrome_tab_id)
            if existing_tid is not None:
                self.unattached_tab_ids.pop(existing_tid, None)
                if existing_tid != target_id:
                    self._target_id_to_chrome_tab.pop(existing_tid, None)
                    self._forget_ownership(existing_tid)
                    self._registry.remove(existing_tid)
            self._chrome_tab_to_target_id[chrome_tab_id] = target_id
            self._target_id_to_chrome_tab[target_id] = chrome_tab_id
            if owned is not None:
                self._record_ownership(target_id, owned=owned)
        effective_owned = attach_dialog_handler or owned is True
        target_id = self._registry.register(page, attach_dialog_handler=effective_owned, target_id=target_id)
        if (
            self._pending_page_future is not None
            and not self._pending_page_future.done()
            and (self._pending_bind_chrome_tab_id is None or chrome_tab_id == self._pending_bind_chrome_tab_id)
        ):
            self._pending_page_future.set_result(page)
        return target_id

    async def ensure_target_attached(self, target_id: str) -> None:
        """Lazily attach the Chrome debugger if ``target_id`` refers to a known unattached tab."""
        if target_id in self._registry.tabs or target_id in self._registry.retired_target_ids:
            return
        if target_id not in self.unattached_tab_ids:
            # Recover the mapping on the first targeted action after a relay restart.
            await self.list_tabs()
        async with self._attach_lock:
            if target_id in self._registry.tabs:
                self.unattached_tab_ids.pop(target_id, None)
                return
            chrome_tab_id = self.unattached_tab_ids.get(target_id)
            if chrome_tab_id is None or target_id in self._registry.retired_target_ids:
                return
            if self.relay is None:
                msg = "Browser extension relay is not connected."
                raise PlaywrightBrowserError(msg)

            loop = asyncio.get_running_loop()
            page_future: asyncio.Future[Page] = loop.create_future()
            self._pending_bind_chrome_tab_id = chrome_tab_id
            self._pending_page_future = page_future
            try:
                try:
                    await self.relay.attach_tab(chrome_tab_id)
                except ExtensionRPCError as exc:
                    raise PlaywrightBrowserError(str(exc)) from exc
                if target_id not in self._registry.tabs:
                    await asyncio.wait_for(
                        page_future,
                        timeout=min(self._call_timeout_seconds, _EXTENSION_ATTACH_PAGE_TIMEOUT_SECONDS),
                    )
            except TimeoutError as exc:
                msg = f"Timed out waiting for browser extension tab {target_id!r} to attach."
                raise PlaywrightBrowserError(msg) from exc
            finally:
                self._pending_bind_chrome_tab_id = None
                self._pending_page_future = None

    async def activate_tab(self, target_id: str) -> None:
        """Activate the underlying Chrome tab and window for ``target_id`` when attached."""
        chrome_tab_id = self._target_id_to_chrome_tab.get(target_id)
        if chrome_tab_id is None or self.relay is None:
            return
        try:
            await self.relay.activate_tab(chrome_tab_id)
        except ExtensionRPCError as exc:
            raise PlaywrightBrowserError(str(exc)) from exc

    async def close_unattached_tab(self, target_id: str) -> bool:
        """Close an unattached tab directly without attaching the Chrome debugger."""
        relay = self.relay
        chrome_tab_id = self.unattached_tab_ids.get(target_id)
        if chrome_tab_id is None or target_id in self._registry.retired_target_ids or relay is None:
            return False
        try:
            await relay.remove_tab(chrome_tab_id)
        except ExtensionRPCError as exc:
            raise PlaywrightBrowserError(str(exc)) from exc
        if relay is self.relay:
            self._on_tab_removed(chrome_tab_id)
        else:
            self._forget_ownership(target_id)
            self._registry.remove(target_id)
        return True

    def _remember_unattached_tab(self, chrome_tab_id: int) -> str:
        target_id = self._chrome_tab_to_target_id.get(chrome_tab_id)
        if target_id is not None and target_id in self._registry.retired_target_ids:
            self.unattached_tab_ids.pop(target_id, None)
            self._target_id_to_chrome_tab.pop(target_id, None)
            self._forget_ownership(target_id)
            target_id = None
        if target_id is None:
            target_id = self._target_id_for_chrome_tab(chrome_tab_id)
            self._chrome_tab_to_target_id[chrome_tab_id] = target_id
            self._target_id_to_chrome_tab[target_id] = chrome_tab_id
        self.unattached_tab_ids[target_id] = chrome_tab_id
        return target_id

    def _prune_missing_tabs(self, known_tabs: dict[int, str], seen_chrome_ids: set[int]) -> None:
        for chrome_tab_id, target_id in known_tabs.items():
            if chrome_tab_id not in seen_chrome_ids and self._chrome_tab_to_target_id.get(chrome_tab_id) == target_id:
                self._on_tab_removed(chrome_tab_id)

    def _catalogue_target(self, tab_id: int, *, attachable: bool, owned: bool) -> str | None:
        target_id = self._chrome_tab_to_target_id.get(tab_id)
        if attachable and target_id not in self._registry.tabs:
            target_id = self._remember_unattached_tab(tab_id)
        if target_id is not None:
            self._record_ownership(target_id, owned=owned)
        return target_id

    async def list_tabs(self) -> list[dict[str, Any]]:
        """List attached Playwright tabs alongside attachable unattached extension tabs."""
        bound_tabs = await self._registry.list_tabs()
        bound_by_id = {str(entry["targetId"]): entry for entry in bound_tabs}
        relay = self.relay
        if relay is None:
            return [{**entry, "active": False, "attached": True, "owned": False} for entry in bound_tabs]

        known_tabs = self._chrome_tab_to_target_id.copy()
        try:
            raw_tabs = await relay.list_tabs()
        except ExtensionRPCError as exc:
            raise PlaywrightBrowserError(str(exc)) from exc
        if relay is not self.relay:
            msg = "Browser extension relay changed while listing tabs."
            raise PlaywrightBrowserError(msg)

        seen_chrome_ids: set[int] = set()
        emitted_bound_ids: set[str] = set()
        combined: list[dict[str, Any]] = []
        for raw in raw_tabs:
            tab_id = raw.get("tabId")
            if isinstance(tab_id, bool) or not isinstance(tab_id, int):
                continue
            seen_chrome_ids.add(tab_id)
            owned = bool(raw.get("agentCreated", False))
            # Per-tab active means browser foreground, not the agent's activeTargetId.
            active = bool(raw.get("active", False))
            attachable = bool(raw.get("attachable", False))
            target_id = self._catalogue_target(tab_id, attachable=attachable, owned=owned)
            if target_id is None:
                continue
            if target_id in self._registry.tabs:
                if target_id in bound_by_id:
                    emitted_bound_ids.add(target_id)
                    combined.append({**bound_by_id[target_id], "active": active, "attached": True, "owned": owned})
            elif attachable:
                combined.append(
                    {
                        "active": active,
                        "attached": False,
                        "owned": owned,
                        "targetId": target_id,
                        "title": str(raw.get("title") or ""),
                        "url": str(raw.get("url") or ""),
                    },
                )

        self._prune_missing_tabs(known_tabs, seen_chrome_ids)

        combined.extend(
            {**entry, "active": False, "attached": True, "owned": False}
            for entry in bound_tabs
            if str(entry["targetId"]) not in emitted_bound_ids and str(entry["targetId"]) in self._registry.tabs
        )
        return combined

    def _drop_pending_attach(self, chrome_tab_id: int) -> None:
        self._pending_attached_chrome_tabs = deque(
            entry for entry in self._pending_attached_chrome_tabs if entry[0] != chrome_tab_id
        )
        if (
            self._pending_bind_chrome_tab_id == chrome_tab_id
            and self._pending_page_future is not None
            and not self._pending_page_future.done()
        ):
            self._pending_page_future.set_exception(
                PlaywrightBrowserError("Browser extension tab closed or detached before page initialization."),
            )

    def _on_tab_detached(self, chrome_tab_id: int, _reason: str) -> None:
        self._drop_pending_attach(chrome_tab_id)
        # The underlying tab still exists. Keep its mapping for reattach or a subsequent onRemoved.
        tid = self._chrome_tab_to_target_id.get(chrome_tab_id)
        if tid is not None:
            self._registry.remove(tid, retire=False)
            self.unattached_tab_ids[tid] = chrome_tab_id

    def _on_tab_removed(self, chrome_tab_id: int) -> None:
        self._drop_pending_attach(chrome_tab_id)
        tid = self._chrome_tab_to_target_id.pop(chrome_tab_id, None)
        if tid is not None:
            self._target_id_to_chrome_tab.pop(tid, None)
            self.unattached_tab_ids.pop(tid, None)
            self._forget_ownership(tid)
            self._registry.remove(tid)

    async def retire_owned_tabs(self) -> None:
        """Retire only targets Chrome still marks for closure on an explicit disconnect."""
        relay = self.relay
        if relay is None or not self._chrome_tab_to_target_id:
            return
        # A tab in owned_pages can have been kept in Chrome since the last listing.
        # Query only Chrome metadata so unresponsive Playwright pages do not delay stop.
        with suppress(ExtensionRPCError, TimeoutError):
            raw_tabs = await asyncio.wait_for(relay.list_tabs(), timeout=_STOP_TAB_LIST_TIMEOUT_SECONDS)
            if relay is self.relay:
                self._registry.retired_target_ids.update(
                    target_id
                    for raw in raw_tabs
                    if raw.get("agentCreated", False)
                    and isinstance(tab_id := raw.get("tabId"), int)
                    and not isinstance(tab_id, bool)
                    and (target_id := self._chrome_tab_to_target_id.get(tab_id)) is not None
                )

    def reset_session_state(self) -> ExtensionCDPRelay | None:
        """Clear session tab mappings and detach the relay reference for async cleanup."""
        if self._pending_page_future is not None and not self._pending_page_future.done():
            self._pending_page_future.set_exception(
                PlaywrightBrowserError("Browser extension session disconnected while attaching tab."),
            )
        self._pending_page_future = None
        self._pending_bind_chrome_tab_id = None
        self._pending_attached_chrome_tabs.clear()
        self.unattached_tab_ids.clear()
        self._chrome_tab_to_target_id.clear()
        self._target_id_to_chrome_tab.clear()
        self._owned_target_ids.clear()
        self._known_ownership_target_ids.clear()
        relay, self.relay = self.relay, None
        return relay

    async def stop(
        self,
        *,
        close_agent_tabs: bool = False,
        relay: ExtensionCDPRelay | None = None,
    ) -> None:
        """Stop the active or detached extension relay, optionally closing unmarked agent tabs."""
        if relay is None:
            if close_agent_tabs:
                await self.retire_owned_tabs()
            relay = self.reset_session_state()
        if relay is not None:
            with suppress(Exception):
                await relay.stop(close_agent_tabs=close_agent_tabs)

    async def stop_owned_hub(self) -> None:
        """Stop the fallback ``BrowserExtensionHub`` if this controller created it."""
        if self._owns_hub and self._hub is not None:
            hub, self._hub, self._owns_hub = self._hub, None, False
            with suppress(Exception):
                await hub.stop()


__all__ = ["ExtensionBrowserController"]
