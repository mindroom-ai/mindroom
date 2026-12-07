"""Loopback authenticated CDP WebSocket relay translating Playwright CDP to extension RPCs."""

from __future__ import annotations

import asyncio
import hmac
import json
import re
import secrets
from collections import deque
from contextlib import suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeGuard
from uuid import uuid4

from aiohttp import WSMsgType, web

from mindroom.browser.fetch_guard import browser_paused_request_blocked
from mindroom.desktop.browser_extension_hub import BrowserExtensionHub, ExtensionPeer, ExtensionRPCError
from mindroom.desktop.browser_extension_install import is_extension_version_outdated

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine

_CHROME_VERSION_RE = re.compile(r"Chrome/(\d+\.\d+\.\d+\.\d+)")
_DEFAULT_CHROME_PRODUCT = "Chrome/135.0.0.0"
_MAX_WS_MSG_BYTES = 64 * 1024 * 1024
_DETACH_ALL_STOP_TIMEOUT_SECONDS = 2.0
_MIN_CONFIRMED_TAB_REMOVAL_VERSION = "1.2.1"
_BROWSER_TARGET_INFO: dict[str, Any] = {
    "targetId": "mindroom-browser",
    "type": "browser",
    "title": "",
    "url": "",
    "attached": True,
    "canAccessOpener": False,
}


def _is_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass
class _TabSession:
    chrome_tab_id: int
    session_id: str
    target_id: str
    target_info: dict[str, Any]
    agent_created: bool | None = None
    announced: bool = False
    created_here: bool = False


@dataclass(frozen=True, slots=True)
class _ChildSession:
    chrome_tab_id: int
    session_id: str
    target_id: str
    target_info: dict[str, Any]


@dataclass(frozen=True, slots=True)
class _VirtualSession:
    chrome_tab_id: int
    target_id: str
    parent_session_id: str
    child_session_id: str | None = None


def _bound_port(runner: web.AppRunner) -> int:
    if not runner.addresses:
        msg = "Extension CDP relay failed to bind a loopback port."
        raise RuntimeError(msg)
    return int(runner.addresses[0][1])


class ExtensionCDPRelay:
    """Single-client loopback CDP WebSocket bridge bound to one ``ExtensionPeer``."""

    def __init__(
        self,
        hub: BrowserExtensionHub,
        peer: ExtensionPeer,
        *,
        rpc_timeout_seconds: float = 30.0,
        scoped_cleanup: bool = False,
        known_tab_ids: set[int] | None = None,
        on_tab_detached: Callable[[int, str], None] | None = None,
        on_tab_removed: Callable[[int], None] | None = None,
        on_clear_console: Callable[[int], None] | None = None,
        blocked_tab_ids: dict[int, object | None] | None = None,
        on_bfcache_restore: Callable[[int], None] | None = None,
        on_peer_disconnect: Callable[[], None] | None = None,
        allow_private_networks: bool = False,
        allow_loopback: bool = False,
    ) -> None:
        self._hub, self._peer = hub, peer
        self._allow_private_networks, self._allow_loopback = allow_private_networks, allow_loopback
        self._rpc_timeout_seconds = rpc_timeout_seconds
        self._scoped_cleanup = scoped_cleanup
        self._on_tab_detached, self._on_tab_removed = on_tab_detached, on_tab_removed
        self._on_clear_console = on_clear_console
        self._on_peer_disconnect = on_peer_disconnect
        self._blocked_tab_ids = blocked_tab_ids if blocked_tab_ids is not None else {}
        self._refuse_owned_popups = blocked_tab_ids is not None
        self._on_bfcache_restore = on_bfcache_restore
        self._token = secrets.token_urlsafe(32)
        self._runner: web.AppRunner | None = None
        self._port: int | None = None
        self._ws: web.WebSocketResponse | None = None
        self._attach_gate, self._auto_attach, self._stopped = asyncio.Lock(), False, False
        self._submitted_attachment: asyncio.Task[_TabSession] | None = None
        self._invalidated = False
        self._tab_sessions: dict[int, _TabSession] = {}
        self._attached_tab_ids: set[int] = set()
        self._known_tab_ids = known_tab_ids if known_tab_ids is not None else set()
        self._retire_registration: Callable[[], tuple[set[int], ...]] | None = None
        self._session_to_tab: dict[str, int] = {}
        self._target_to_tab: dict[str, int] = {}
        self._child_sessions: dict[str, _ChildSession] = {}
        self._browser_sessions: set[str] = set()
        self._virtual_sessions: dict[str, _VirtualSession] = {}
        self._pending_events: deque[dict[str, Any]] = deque()
        self._event_drain_task: asyncio.Task[None] | None = None
        self._background_tasks: set[asyncio.Task[Any]] = set()
        self._unsubs: list[Callable[[], None]] = []

    @property
    def peer(self) -> ExtensionPeer:
        """Return the extension peer bound to this relay."""
        return self._peer

    @property
    def ws_url(self) -> str:
        """Return the authenticated loopback WebSocket debugger URL."""
        if self._port is None:
            msg = "Extension CDP relay has not been started."
            raise RuntimeError(msg)
        return f"ws://127.0.0.1:{self._port}/devtools/browser/{self._token}"

    def _clear_unsubs(self) -> None:
        while self._unsubs:
            with suppress(Exception):
                self._unsubs.pop()()

    async def start(self) -> str:
        """Start the loopback aiohttp WebSocket server and subscribe to extension events."""
        if self._runner is not None:
            return self.ws_url
        app = web.Application()
        app.router.add_get("/devtools/browser/{token}", self._handle_ws)
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        try:
            await web.TCPSite(runner, "127.0.0.1", 0).start()
            async with self._peer.relay_retirement:
                self._require_current()
                self._port, self._runner = _bound_port(runner), runner
                self._retire_registration = self._hub.register_relay(
                    self._peer,
                    self._attached_tab_ids,
                    clear_console=self._on_clear_console,
                )
        except BaseException:
            await runner.cleanup()
            raise
        pid = self._peer.peer_id
        self._unsubs = [
            self._hub.add_event_listener(self._on_peer_event),
            self._hub.add_disconnect_listener(
                lambda peer: self._invalidate(close_ws=True) if peer.peer_id == pid else None,
            ),
            self._hub.add_active_peer_listener(
                lambda peer: self._invalidate(close_ws=False) if peer is None or peer.peer_id != pid else None,
            ),
        ]
        return self.ws_url

    async def stop(self, *, close_agent_tabs: bool = False) -> frozenset[int]:
        """Detach tabs, close WS and HTTP, and return agent tab IDs Chrome confirmed closing."""
        if self._stopped:
            return frozenset()
        self._stopped = True
        self._clear_unsubs()
        try:
            # Release the listener before peer retirement or transport drain can suspend teardown.
            if self._runner is not None:
                for site in self._runner.sites:
                    with suppress(Exception):
                        await site.stop()
            async with self._peer.relay_retirement:
                others = self._unregister()
                if not self._peer.connected:
                    return frozenset()
                if self._scoped_cleanup or others:
                    return await self._detach_own_tabs(others, close_agent_tabs=close_agent_tabs)
                return await self._detach_all(close_agent_tabs=close_agent_tabs)
        finally:
            self._unregister()
            await self._close_transport()

    def _unregister(self) -> tuple[set[int], ...]:
        retire, self._retire_registration = self._retire_registration, None
        return retire() if retire is not None else ()

    async def _detach_own_tabs(self, others: tuple[set[int], ...], *, close_agent_tabs: bool) -> frozenset[int]:
        candidates = self._attached_tab_ids | (self._known_tab_ids if close_agent_tabs else set())
        exclusive = candidates.difference(*others)
        removed: set[int] = set()
        with suppress(TimeoutError):
            async with asyncio.timeout(_DETACH_ALL_STOP_TIMEOUT_SECONDS):
                for tab_id in sorted(exclusive):
                    with suppress(ExtensionRPCError, OSError):
                        # Ask Chrome to check *current* ownership so keeping the tab beats cached ownership.
                        params = {"tabId": tab_id, **({"closeAgentTab": True} if close_agent_tabs else {})}
                        result = await self._peer.request("tabs.detach", params)
                        if isinstance(result, dict) and result.get("removedTabIds") == [tab_id]:
                            if close_agent_tabs:
                                self._known_tab_ids.discard(tab_id)
                            removed.add(tab_id)
        return frozenset(removed)

    async def _detach_all(self, *, close_agent_tabs: bool) -> frozenset[int]:
        # Older workers drop ownership before Chrome confirms removal. Detach only on those peers.
        close_agent_tabs = close_agent_tabs and not is_extension_version_outdated(
            self._peer.extension_version,
            _MIN_CONFIRMED_TAB_REMOVAL_VERSION,
        )
        with suppress(Exception):
            async with asyncio.timeout(_DETACH_ALL_STOP_TIMEOUT_SECONDS):
                result = await self._peer.request(
                    "tabs.detachAll",
                    {"closeAgentTabs": close_agent_tabs},
                    timeout_seconds=_DETACH_ALL_STOP_TIMEOUT_SECONDS,
                )
            removed_tab_ids = result.get("removedTabIds") if close_agent_tabs and isinstance(result, dict) else None
            if isinstance(removed_tab_ids, list):
                return frozenset(tab_id for tab_id in removed_tab_ids if type(tab_id) is int)
        return frozenset()

    async def _close_transport(self) -> None:
        self._pending_events.clear()
        tasks = [*self._background_tasks, *([self._event_drain_task] if self._event_drain_task else ())]
        self._event_drain_task = None
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        ws, runner, self._ws, self._runner, self._port = self._ws, self._runner, None, None, None
        for resource, method in ((ws, "close"), (runner, "cleanup")):
            if resource is not None and not getattr(resource, "closed", False):
                with suppress(Exception):
                    await getattr(resource, method)()
        for mapping in (
            self._tab_sessions,
            self._session_to_tab,
            self._target_to_tab,
            self._child_sessions,
            self._virtual_sessions,
        ):
            mapping.clear()
        self._browser_sessions.clear()
        self._attached_tab_ids.clear()

    def _require_current(self) -> None:
        if self._stopped or self._invalidated or not self._peer.connected:
            msg = "Browser extension relay is no longer current."
            raise ExtensionRPCError(msg)

    async def _rpc(
        self,
        method: str,
        params: dict[str, Any],
        *,
        before_send: Callable[[], None] | None = None,
        on_response: Callable[[Any, ExtensionRPCError | None], None] | None = None,
    ) -> Any:  # noqa: ANN401
        def require_route() -> None:
            self._require_current()
            if before_send is not None:
                before_send()

        return await self._peer.request(
            method,
            params,
            timeout_seconds=self._rpc_timeout_seconds,
            before_send=require_route,
            on_response=on_response,
        )

    async def list_tabs(self) -> list[dict[str, Any]]:
        """Query the bound browser extension for all open tabs without attaching debuggers."""
        raw = await self._rpc("tabs.list", {})
        if not isinstance(raw, list) or not all(isinstance(entry, dict) for entry in raw):
            msg = "Browser extension returned an invalid tab inventory."
            raise ExtensionRPCError(msg)
        return raw

    def tab_ownership(self, chrome_tab_id: int) -> bool | None:
        """Read the attachment's reported ownership, independently of Page identity proof."""
        session = self._tab_sessions.get(chrome_tab_id)
        return session.agent_created if session is not None else None

    def tab_has_opener(self, chrome_tab_id: int) -> bool:
        """Return whether the debugger or the popup event identified an opener."""
        session = self._tab_sessions.get(chrome_tab_id)
        return session is not None and bool(session.target_info.get("openerId"))

    def tab_created_here(self, chrome_tab_id: int) -> bool:
        """Distinguish a new blank from a pre-existing tab attached to this relay."""
        session = self._tab_sessions.get(chrome_tab_id)
        return session is not None and session.created_here

    async def _attach_via_rpc(
        self,
        method: str,
        params: dict[str, Any],
        *,
        before_send: Callable[[], None] | None = None,
    ) -> _TabSession:
        self._require_current()
        attached: _TabSession | None = None

        def register(result: object, error: ExtensionRPCError | None) -> None:
            nonlocal attached
            if error is None and isinstance(result, dict):
                attached = self._register_rpc_attachment(method, params.get("tabId"), result)

        def admit() -> None:
            if before_send is not None:
                before_send()
            self._submitted_attachment = asyncio.current_task()  # Under the peer's write lock.

        async def setup() -> _TabSession:
            # Serialize physical attachment with retirement so no sibling can attach a tab as it is detached.
            async with self._attach_gate, self._peer.relay_retirement:
                self._require_current()
                if method == "tabs.attach":
                    tab_id = params["tabId"]
                    self._require_unblocked_tab(tab_id)
                    if (existing := self._tab_sessions.get(tab_id)) is not None:
                        if self._auto_attach:
                            self._emit_attached(existing)
                        return existing
                # Register in wire order; include transport drain in the existing setup budget.
                async with asyncio.timeout(self._rpc_timeout_seconds):
                    await self._rpc(method, params, before_send=admit, on_response=register)
                self._require_current()
                if attached is None or self._tab_sessions.get(attached.chrome_tab_id) is not attached:
                    msg = "Browser extension tab attachment has no current CDP target."
                    raise ExtensionRPCError(msg)
                return attached

        return await self._await_attachment(setup())

    def _register_rpc_attachment(
        self,
        method: str,
        requested_tab: object,
        result: dict[str, Any],
    ) -> _TabSession | None:
        tab_id = result.get("tabId")
        if not _is_int(tab_id) or (method == "tabs.attach" and tab_id != requested_tab):
            return None
        # A sent attach can still complete during stop; own it for scoped cleanup without publishing a Page.
        self._attached_tab_ids.add(tab_id)
        self._known_tab_ids.add(tab_id)
        if self._stopped or self._invalidated:
            return None
        if method == "tabs.create":
            session = self._attach_from_payload({**result, "agentCreated": True}, announce=True)
            if session is not None:
                session.created_here = True
            return session
        return self._attach_from_payload(result)

    async def _await_attachment(self, setup: Coroutine[Any, Any, _TabSession]) -> _TabSession:
        def settled(done: asyncio.Task[_TabSession]) -> None:
            if self._submitted_attachment is done:
                self._submitted_attachment = None
            if not done.cancelled():
                done.exception()  # The waiter may have cancelled after submission.

        task = asyncio.create_task(setup, name="extension_attachment")
        task.add_done_callback(settled)
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            if self._submitted_attachment is not task:
                task.cancel()
            raise

    async def attach_tab(self, chrome_tab_id: int, *, before_send: Callable[[], None]) -> None:
        """Serialize debugger attachment for ``chrome_tab_id`` and announce it to Playwright."""
        await self._attach_via_rpc("tabs.attach", {"tabId": chrome_tab_id}, before_send=before_send)

    async def activate_tab(self, chrome_tab_id: int, *, before_send: Callable[[], None]) -> None:
        """Bring ``chrome_tab_id`` and its browser window to the foreground."""
        await self._rpc("tabs.activate", {"tabId": chrome_tab_id}, before_send=before_send)

    async def remove_tab(self, chrome_tab_id: int, *, before_send: Callable[[], None]) -> None:
        """Close ``chrome_tab_id`` directly via Chrome Tabs API without attaching the debugger."""
        session = self._tab_sessions.get(chrome_tab_id)
        try:
            await self._rpc("tabs.remove", {"tabId": chrome_tab_id}, before_send=before_send)
        except ExtensionRPCError as exc:
            # Chrome may report the tab missing if the user just closed it on an older extension.
            if exc.rpc_message != f"No tab with id: {chrome_tab_id}.":
                raise
        if self._tab_sessions.get(chrome_tab_id) is session:
            self._cleanup_and_detach_tab(chrome_tab_id)

    async def close_owned_popup(self, chrome_tab_id: int) -> None:
        """Let Chrome close a refused popup only if the user has not kept it."""
        with suppress(ExtensionRPCError, OSError):
            await self._rpc("tabs.detach", {"tabId": chrome_tab_id, "closeAgentTab": True})

    def _spawn(self, coro: Coroutine[Any, Any, Any]) -> None:
        task = asyncio.create_task(coro, name="extension_cdp_relay_task")
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

    def _enqueue_ws_event(self, payload: dict[str, Any]) -> None:
        self._pending_events.append(payload)
        if self._event_drain_task is None or self._event_drain_task.done():
            self._event_drain_task = asyncio.create_task(self._drain_ws_events(), name="extension_cdp_events")

    async def _drain_ws_events(self) -> None:
        while self._pending_events and not self._stopped:
            payload = self._pending_events.popleft()
            if (ws := self._ws) is not None and not ws.closed:
                with suppress(ConnectionResetError, RuntimeError):
                    await ws.send_str(json.dumps(payload, separators=(",", ":")))

    async def _handle_ws(self, request: web.Request) -> web.StreamResponse:
        if request.headers.get("Origin"):
            return web.Response(status=403, text="Cross-origin WebSocket connections are forbidden.")
        if not hmac.compare_digest(request.match_info.get("token", "").encode("utf-8"), self._token.encode("utf-8")):
            return web.Response(status=404, text="Not Found")
        if self._ws is not None and not self._ws.closed:
            return web.Response(status=409, text="Another CDP client is already connected.")
        ws = web.WebSocketResponse(max_msg_size=_MAX_WS_MSG_BYTES)
        await ws.prepare(request)
        self._ws, self._auto_attach = ws, False
        self._browser_sessions.clear()
        self._virtual_sessions.clear()
        for session in self._tab_sessions.values():
            session.announced = False
        try:
            async for msg in ws:
                if msg.type == WSMsgType.TEXT:
                    with suppress(json.JSONDecodeError):
                        if isinstance(payload := json.loads(msg.data), dict):
                            self._spawn(self._dispatch_cdp_message(payload))
        finally:
            if self._ws is ws:
                self._ws, self._auto_attach = None, False
                self._browser_sessions.clear()
                self._virtual_sessions.clear()
                self._invalidate(close_ws=False)
        return ws

    def _emit_attached(self, session: _TabSession) -> None:
        if session.announced or session.chrome_tab_id in self._blocked_tab_ids:
            return
        session.announced = True
        params = {"sessionId": session.session_id, "targetInfo": session.target_info, "waitingForDebugger": False}
        self._enqueue_ws_event({"method": "Target.attachedToTarget", "params": params})

    def _register_tab_session(
        self,
        chrome_tab_id: int,
        payload: dict[str, Any],
        *,
        opener_target_id: str | None = None,
    ) -> _TabSession:
        if (existing := self._tab_sessions.get(chrome_tab_id)) is not None:
            return existing
        raw_info = payload["targetInfo"]
        owned = value if isinstance(value := payload.get("agentCreated"), bool) else None
        target_id = raw_info.get("targetId")
        if not isinstance(target_id, str) or not target_id:
            msg = "Browser extension did not report a CDP target ID."
            raise ExtensionRPCError(msg)
        if target_id in self._target_to_tab:
            msg = "Browser extension reported a CDP target ID already attached to another tab."
            raise ExtensionRPCError(msg)
        raw_ctx = raw_info.get("browserContextId")
        normalized: dict[str, Any] = {
            **raw_info,
            "targetId": target_id,
            "type": str(raw_info.get("type") or "page"),
            "title": str(raw_info.get("title") or ""),
            "url": str(raw_info.get("url") or ""),
            "attached": True,
            "canAccessOpener": bool(raw_info.get("canAccessOpener", False)),
            "browserContextId": raw_ctx if isinstance(raw_ctx, str) and raw_ctx else "default",
            **({"openerId": opener_target_id} if opener_target_id else {}),
        }
        session = _TabSession(chrome_tab_id, f"mr-tab-{uuid4().hex[:16]}", target_id, normalized, agent_created=owned)
        self._attached_tab_ids.add(chrome_tab_id)
        self._known_tab_ids.add(chrome_tab_id)
        self._tab_sessions[chrome_tab_id] = session
        self._session_to_tab[session.session_id] = chrome_tab_id
        self._target_to_tab[target_id] = chrome_tab_id
        return session

    def _emit_detached(
        self,
        session_id: str,
        *,
        target_id: str | None = None,
        parent_session_id: str | None = None,
    ) -> None:
        params: dict[str, Any] = {"sessionId": session_id, **({"targetId": target_id} if target_id else {})}
        event: dict[str, Any] = {"method": "Target.detachedFromTarget", "params": params}
        if parent_session_id is not None:
            event["sessionId"] = parent_session_id
        self._enqueue_ws_event(event)

    def _attach_virtual_session(
        self,
        chrome_tab_id: int,
        target_id: str,
        target_info: dict[str, Any],
        *,
        parent_session_id: str,
        child_session_id: str | None = None,
    ) -> str:
        virtual_sid = f"ext-vsession-{uuid4().hex[:12]}"
        self._virtual_sessions[virtual_sid] = _VirtualSession(
            chrome_tab_id,
            target_id,
            parent_session_id,
            child_session_id,
        )
        self._enqueue_ws_event(
            {
                "method": "Target.attachedToTarget",
                "sessionId": parent_session_id,
                "params": {
                    "sessionId": virtual_sid,
                    "targetInfo": {**target_info, "attached": True},
                    "waitingForDebugger": False,
                },
            },
        )
        return virtual_sid

    def _detach_virtual_sessions(self, predicate: Callable[[_VirtualSession], bool]) -> None:
        for vsid in [sid for sid, virtual in self._virtual_sessions.items() if predicate(virtual)]:
            virtual = self._virtual_sessions.pop(vsid)
            self._emit_detached(vsid, target_id=virtual.target_id, parent_session_id=virtual.parent_session_id)

    def _cleanup_child_session(self, child_sid: str) -> None:
        self._child_sessions.pop(child_sid, None)
        self._detach_virtual_sessions(lambda virtual: virtual.child_session_id == child_sid)

    def _child_for_target(self, target_id: object) -> _ChildSession | None:
        if not isinstance(target_id, str) or not target_id:
            return None
        # A renderer swap can announce the replacement before it detaches the old session for the same target.
        return next((child for child in reversed(self._child_sessions.values()) if child.target_id == target_id), None)

    def _cleanup_and_detach_tab(self, chrome_tab_id: int) -> None:
        self._attached_tab_ids.discard(chrome_tab_id)
        if (session := self._tab_sessions.pop(chrome_tab_id, None)) is None:
            return
        self._session_to_tab.pop(session.session_id, None)
        self._target_to_tab.pop(session.target_id, None)
        for child_sid in [sid for sid, child in self._child_sessions.items() if child.chrome_tab_id == chrome_tab_id]:
            self._child_sessions.pop(child_sid, None)
        self._detach_virtual_sessions(lambda virtual: virtual.chrome_tab_id == chrome_tab_id)
        if session.announced:
            session.announced = False
            self._emit_detached(session.session_id, target_id=session.target_id)

    async def _dispatch_cdp_message(self, message: dict[str, Any]) -> None:
        if not isinstance(method := message.get("method"), str):
            return
        msg_id = message.get("id")
        cmd_params = message["params"] if isinstance(message.get("params"), dict) else {}
        cmd_sid = raw_sid if isinstance(raw_sid := message.get("sessionId"), str) and raw_sid else None
        emitted = False

        def _reply(result: object = None, error: tuple[int, str] | None = None) -> None:
            nonlocal emitted
            if msg_id is None or emitted:
                return
            emitted = True
            frame: dict[str, Any] = (
                {"id": msg_id, "error": {"code": error[0], "message": error[1]}}
                if error is not None
                else {"id": msg_id, "result": result if isinstance(result, dict) else {}}
            )
            if cmd_sid is not None:
                frame["sessionId"] = cmd_sid
            self._enqueue_ws_event(frame)

        hook = (
            (lambda res, exc: _reply(res, (exc.code, exc.rpc_message) if exc else None)) if msg_id is not None else None
        )
        try:
            result = (
                await self._handle_root_command(method, cmd_params)
                if cmd_sid is None
                else await self._handle_session_command(cmd_sid, method, cmd_params, on_response=hook)
            )
        except ExtensionRPCError as exc:
            _reply(error=(exc.code, exc.rpc_message))
        except Exception as exc:
            _reply(error=(-32000, str(exc)))
        else:
            _reply(result=result)

    def _tab_id_for_target(self, target_id: object) -> int | None:
        return self._target_to_tab.get(target_id) if isinstance(target_id, str) else None

    def _require_unblocked_tab(self, tab_id: int) -> None:
        if tab_id in self._blocked_tab_ids:
            msg = "Browser extension tab is unavailable under the browser admission policy."
            raise ExtensionRPCError(msg)

    def tab_for_page_identity(self, target_id: object, attachment_id: object) -> int | None:
        """Match the relay's attachment token as well as Chrome's stable target ID."""
        tab_id = self._tab_id_for_target(target_id)
        if (
            tab_id is not None
            and self.has_announced_page(tab_id)
            and self._tab_sessions[tab_id].session_id == attachment_id
        ):
            return tab_id
        return None

    def has_announced_page(self, tab_id: int) -> bool:
        """Report whether the relay already announced this tab; this is not Page proof."""
        return (
            not self._stopped
            and not self._invalidated
            and self._peer.connected
            and (session := self._tab_sessions.get(tab_id)) is not None
            and session.announced
            and session.target_info["type"] == "page"
        )

    async def _handle_root_command(
        self,
        method: str,
        params: dict[str, Any],
        *,
        parent_session_id: str | None = None,
    ) -> dict[str, Any]:
        if method == "Browser.getVersion":
            raw_ua = self._peer.user_agent or ""
            match = _CHROME_VERSION_RE.search(raw_ua)
            product = f"Chrome/{match.group(1)}" if match else _DEFAULT_CHROME_PRODUCT
            ua = (
                raw_ua.replace("HeadlessChrome/", "Chrome/").replace("Headless", "").strip() or f"Mozilla/5.0 {product}"
            )
            return {"protocolVersion": "1.3", "product": product, "revision": "0", "userAgent": ua, "jsVersion": ""}
        if method == "Target.setAutoAttach":
            if parent_session_id is None:
                async with self._attach_gate:
                    self._auto_attach = True
                    for attached in list(self._tab_sessions.values()):
                        self._emit_attached(attached)
            return {}
        if method in {"Target.setDiscoverTargets", "Browser.setDownloadBehavior"}:
            return {}
        if method == "Target.getBrowserContexts":
            return {"browserContextIds": []}
        if method == "Target.getTargetInfo":
            raw_tid = params.get("targetId")
            tid = self._tab_id_for_target(raw_tid)
            session = self._tab_sessions.get(tid) if tid is not None else None
            child = self._child_for_target(raw_tid) if session is None else None
            info = (
                session.target_info if session is not None else (child.target_info if child else _BROWSER_TARGET_INFO)
            )
            return {"targetInfo": info}
        if method in {"Target.createBrowserContext", "Target.disposeBrowserContext"}:
            msg = "Browser contexts cannot be created or disposed in extension mode."
            raise ExtensionRPCError(msg, code=-32000)
        return await self._handle_root_target_command(method, params, parent_session_id=parent_session_id)

    async def _cdp_create_target(self, params: dict[str, Any]) -> dict[str, Any]:
        rpc_params = {"url": params.get("url") or "about:blank", "active": params.get("background") is False}
        session = await self._attach_via_rpc("tabs.create", rpc_params)
        return {"targetId": session.target_id}

    async def _cdp_detach_target(
        self,
        params: dict[str, Any],
        *,
        parent_session_id: str | None = None,
    ) -> dict[str, Any]:
        sid, tid = params.get("sessionId"), params.get("targetId")
        if parent_session_id is not None:
            if (
                isinstance(sid, str)
                and (virtual := self._virtual_sessions.get(sid)) is not None
                and virtual.parent_session_id == parent_session_id
            ):
                self._virtual_sessions.pop(sid, None)
                self._emit_detached(sid, target_id=virtual.target_id, parent_session_id=virtual.parent_session_id)
            return {}
        if isinstance(sid, str) and sid in self._browser_sessions:
            self._browser_sessions.discard(sid)
            self._detach_virtual_sessions(lambda virtual: virtual.parent_session_id == sid)
            self._emit_detached(sid)
            return {}
        tab_id = self._session_to_tab.get(sid) if isinstance(sid, str) else self._tab_id_for_target(tid)
        if tab_id is not None and (session := self._tab_sessions.get(tab_id)) is not None:

            def require_attachment() -> None:
                if self._tab_sessions.get(tab_id) is not session:
                    msg = "Session with given id not found"
                    raise ExtensionRPCError(msg, code=-32001)

            with suppress(ExtensionRPCError):
                await self._rpc("tabs.detach", {"tabId": tab_id}, before_send=require_attachment)
            if self._tab_sessions.get(tab_id) is session:
                self._cleanup_and_detach_tab(tab_id)
        return {}

    async def _cdp_attach_or_window(
        self,
        method: str,
        tab_id: int | None,
        target_id: object,
        *,
        parent_session_id: str | None = None,
    ) -> dict[str, Any]:
        if method == "Browser.getWindowForTarget":
            if tab_id is None:
                msg = f"No attached tab found for targetId {target_id!r}."
                raise ExtensionRPCError(msg, code=-32000)
            res = await self._rpc("tabs.getWindow", {"tabId": tab_id})
            return res if isinstance(res, dict) else {}
        if tab_id is not None:
            self._require_current()
            self._require_unblocked_tab(tab_id)
            if (session := self._tab_sessions.get(tab_id)) is not None and session.target_id == target_id:
                if parent_session_id is None:
                    self._emit_attached(session)
                    return {"sessionId": session.session_id}
                vsid = self._attach_virtual_session(
                    tab_id,
                    session.target_id,
                    session.target_info,
                    parent_session_id=parent_session_id,
                )
                return {"sessionId": vsid}
        if parent_session_id is not None and (child := self._child_for_target(target_id)) is not None:
            vsid = self._attach_virtual_session(
                child.chrome_tab_id,
                child.target_id,
                child.target_info,
                parent_session_id=parent_session_id,
                child_session_id=child.session_id,
            )
            return {"sessionId": vsid}
        msg = f"Target not found: {target_id!r}"
        raise ExtensionRPCError(msg, code=-32000)

    async def _handle_root_target_command(
        self,
        method: str,
        params: dict[str, Any],
        *,
        parent_session_id: str | None = None,
    ) -> dict[str, Any]:
        if method == "Target.attachToBrowserTarget":
            browser_sid = f"ext-bsession-{uuid4().hex[:12]}"
            self._browser_sessions.add(browser_sid)
            return {"sessionId": browser_sid}
        if method == "Target.createTarget":
            return await self._cdp_create_target(params)
        if method == "Target.detachFromTarget":
            return await self._cdp_detach_target(params, parent_session_id=parent_session_id)
        target_id = params.get("targetId")
        tab_id = self._tab_id_for_target(target_id)
        session = self._tab_sessions.get(tab_id) if tab_id is not None else None

        def require_target() -> None:
            if tab_id is None or self._tab_sessions.get(tab_id) is not session:
                msg = f"Target not found: {target_id!r}"
                raise ExtensionRPCError(msg, code=-32000)
            self._require_unblocked_tab(tab_id)

        if method in {"Target.closeTarget", "Target.activateTarget"}:
            remove = method == "Target.closeTarget"
            if tab_id is not None:
                command = self.remove_tab if remove else self.activate_tab
                await command(tab_id, before_send=require_target)
            return {"success": tab_id is not None} if remove else {}
        if method in {"Target.attachToTarget", "Browser.getWindowForTarget"}:
            return await self._cdp_attach_or_window(
                method,
                tab_id,
                params.get("targetId"),
                parent_session_id=parent_session_id,
            )
        msg = f"Unsupported root CDP method in extension relay: {method}"
        raise ExtensionRPCError(msg, code=-32601)

    def _resolve_session_route(self, session_id: str) -> tuple[int, str | None]:
        if (virtual := self._virtual_sessions.get(session_id)) is not None:
            return virtual.chrome_tab_id, virtual.child_session_id
        if (chrome_tab_id := self._session_to_tab.get(session_id)) is not None:
            return chrome_tab_id, None
        if (child := self._child_sessions.get(session_id)) is not None:
            return child.chrome_tab_id, session_id
        msg = "Session with given id not found"
        raise ExtensionRPCError(msg, code=-32001)

    async def _handle_session_command(
        self,
        session_id: str,
        method: str,
        params: dict[str, Any],
        *,
        on_response: Callable[[Any, ExtensionRPCError | None], None] | None = None,
    ) -> dict[str, Any]:
        if session_id in self._browser_sessions:
            return await self._handle_root_command(method, params, parent_session_id=session_id)
        chrome_tab_id, forward_child_sid = self._resolve_session_route(session_id)
        if (
            forward_child_sid is None
            and method == "Target.getTargetInfo"
            and not params.get("targetId")
            and (session := self._tab_sessions.get(chrome_tab_id)) is not None
        ):
            # Playwright needs Chrome's real targetId to match Page.getFrameTree. A page-scoped
            # proof also carries the relay's primary session ID to distinguish debugger lifetimes.
            return {"targetInfo": session.target_info, "mindroomAttachmentId": session.session_id}
        if method == "Target.detachFromTarget" and isinstance(child_sid := params.get("sessionId"), str):
            self._cleanup_child_session(child_sid)
        rpc_params: dict[str, Any] = {"tabId": chrome_tab_id, "method": method, "params": params}
        if forward_child_sid is not None:
            rpc_params["sessionId"] = forward_child_sid

        def require_session() -> None:
            self._require_current()
            self._resolve_session_route(session_id)

        result = await self._peer.request(
            "debugger.sendCommand",
            rpc_params,
            timeout_seconds=self._rpc_timeout_seconds,
            on_response=on_response,
            before_send=require_session,
        )
        return result if isinstance(result, dict) else {}

    def _on_peer_event(self, peer: ExtensionPeer, method: str, params: list[Any]) -> None:
        if peer.peer_id != self._peer.peer_id or self._stopped or self._invalidated:
            return
        first = params[0] if params else None
        if method == "chrome.debugger.onEvent" and len(params) >= 2:
            ev_params = params[2] if len(params) >= 3 and isinstance(params[2], dict) else {}
            self._handle_debugger_event(
                first if isinstance(first, dict) else {},
                params[1] if isinstance(params[1], str) else "",
                ev_params,
            )
        elif method == "chrome.debugger.onDetach" and isinstance(first, dict) and _is_int(tab_id := first.get("tabId")):
            self._cleanup_and_detach_tab(tab_id)
            if self._on_tab_detached is not None:
                with suppress(Exception):
                    self._on_tab_detached(tab_id, str(params[1]) if len(params) >= 2 else "detached")
        elif method == "chrome.tabs.onRemoved" and _is_int(first):
            self._known_tab_ids.discard(first)
            self._cleanup_and_detach_tab(first)
            if self._on_tab_removed is not None:
                with suppress(Exception):
                    self._on_tab_removed(first)
        elif method == "chrome.tabs.onPopupAttached" and isinstance(first, dict):
            self._attach_popup(first)
        elif method == "extension.userAttachTab" and isinstance(first, dict):
            self._attach_from_payload(first)

    def _attach_popup(self, payload: dict[str, Any]) -> None:
        # Chrome can finish attaching the popup after the opener and its session are gone.
        opener_id = payload.get("openerTabId")
        opener = self._tab_sessions.get(opener_id) if _is_int(opener_id) else None
        if (
            self._refuse_owned_popups
            and payload.get("agentCreated", opener.agent_created if opener is not None else None) is True
            and _is_int(tab_id := payload.get("tabId"))
        ):
            self._blocked_tab_ids[tab_id] = None
            self._spawn(self.close_owned_popup(tab_id))
            return  # A refused agent popup need never be published to Playwright.
        if opener is not None and (session := self._attach_from_payload(payload)) is not None:
            session.target_info.setdefault("openerId", opener.target_id)

    def _handle_debugger_event(self, source: dict[str, Any], cdp_method: str, cdp_params: dict[str, Any]) -> None:
        tab_id = source.get("tabId")
        session = self._tab_sessions.get(tab_id) if _is_int(tab_id) else None
        if session is None or not session.announced or not cdp_method:
            return
        source_sid = source.get("sessionId")
        outbound_sid = source_sid if isinstance(source_sid, str) and source_sid else session.session_id
        if (
            self._on_bfcache_restore is not None
            and outbound_sid == session.session_id
            and cdp_method == "Page.frameNavigated"
            and cdp_params.get("type") == "BackForwardCacheRestore"
            and isinstance(frame := cdp_params.get("frame"), dict)
            and not frame.get("parentId")
        ):
            self._on_bfcache_restore(session.chrome_tab_id)
        child_sid = cdp_params.get("sessionId")
        if cdp_method == "Target.attachedToTarget" and isinstance(child_sid, str) and child_sid:
            raw_info = cdp_params.get("targetInfo")
            target_info = dict(raw_info) if isinstance(raw_info, dict) else {}
            raw_tid = target_info.get("targetId")
            child_tid = raw_tid if isinstance(raw_tid, str) else ""
            self._child_sessions[child_sid] = _ChildSession(session.chrome_tab_id, child_sid, child_tid, target_info)
        elif cdp_method == "Target.detachedFromTarget" and isinstance(child_sid, str):
            self._cleanup_child_session(child_sid)
        elif cdp_method == "Fetch.requestPaused":
            # Playwright continues redirect hops and restarted CORS redirects without its route guard, so
            # check every paused request here. Fetch is only enabled on tabs Playwright routes, which keeps
            # user-attached tabs untouched.
            self._spawn(self._check_paused_request(session, source_sid, cdp_params, outbound_sid))
            return
        self._enqueue_ws_event({"method": cdp_method, "params": cdp_params, "sessionId": outbound_sid})

    async def _check_paused_request(
        self,
        session: _TabSession,
        source_sid: object,
        paused: dict[str, Any],
        outbound_sid: str,
    ) -> None:
        blocked = await browser_paused_request_blocked(
            paused,
            allow_private_networks=self._allow_private_networks,
            allow_loopback=self._allow_loopback,
        )
        if self._stopped or self._invalidated or self._tab_sessions.get(session.chrome_tab_id) is not session:
            return
        if not blocked:
            self._enqueue_ws_event({"method": "Fetch.requestPaused", "params": paused, "sessionId": outbound_sid})
            return
        rpc_params: dict[str, Any] = {
            "tabId": session.chrome_tab_id,
            "method": "Fetch.failRequest",
            "params": {"requestId": paused.get("requestId"), "errorReason": "BlockedByClient"},
        }
        if isinstance(source_sid, str) and source_sid:
            rpc_params["sessionId"] = source_sid
        # A detached tab or closed page drops its paused request, so a failed reply needs no handling.
        with suppress(Exception):
            await self._peer.request("debugger.sendCommand", rpc_params, timeout_seconds=self._rpc_timeout_seconds)

    def _attach_from_payload(self, payload: dict[str, Any], *, announce: bool = False) -> _TabSession | None:
        tab_id, raw_info = payload.get("tabId"), payload.get("targetInfo")
        if not _is_int(tab_id) or tab_id in self._blocked_tab_ids or not isinstance(raw_info, dict):
            return None
        self._require_current()
        opener_id = payload.get("openerTabId")
        opener = self._tab_sessions.get(opener_id) if _is_int(opener_id) else None
        session = self._register_tab_session(tab_id, payload, opener_target_id=opener.target_id if opener else None)
        if announce or self._auto_attach:
            self._emit_attached(session)
        return session

    def _invalidate(self, *, close_ws: bool) -> None:
        if self._stopped or self._invalidated:
            return
        self._invalidated = True
        self._clear_unsubs()
        if close_ws and self._ws is not None and not self._ws.closed:
            self._spawn(self._ws.close())
        if self._on_peer_disconnect is not None:
            with suppress(Exception):
                self._on_peer_disconnect()


__all__ = ["ExtensionCDPRelay"]
