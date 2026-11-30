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
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from aiohttp import WSMsgType, web

from mindroom.desktop.browser_extension_hub import (
    BrowserExtensionHub,
    ExtensionPeer,
    ExtensionRPCError,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine

_CHROME_VERSION_RE = re.compile(r"Chrome/(\d+\.\d+\.\d+\.\d+)")
_DEFAULT_CHROME_PRODUCT = "Chrome/135.0.0.0"
_MAX_WS_MSG_BYTES = 64 * 1024 * 1024
_DETACH_ALL_STOP_TIMEOUT_SECONDS = 2.0


@dataclass
class _TabSession:
    chrome_tab_id: int
    session_id: str
    target_id: str
    target_info: dict[str, Any]
    announced: bool = False


def _bound_port(runner: web.AppRunner) -> int:
    addresses = runner.addresses
    if not addresses:
        msg = "Extension CDP relay failed to bind a loopback port."
        raise RuntimeError(msg)
    return int(addresses[0][1])


class ExtensionCDPRelay:
    """Single-client loopback CDP WebSocket bridge bound to one ``ExtensionPeer``."""

    def __init__(
        self,
        hub: BrowserExtensionHub,
        peer: ExtensionPeer,
        *,
        rpc_timeout_seconds: float = 30.0,
        on_before_attach_event: Callable[[int], None] | None = None,
        on_tab_detached: Callable[[int, str], None] | None = None,
        on_tab_removed: Callable[[int], None] | None = None,
        on_peer_disconnect: Callable[[], None] | None = None,
    ) -> None:
        self._hub = hub
        self._peer = peer
        self._rpc_timeout_seconds = rpc_timeout_seconds
        self._on_before_attach_event = on_before_attach_event
        self._on_tab_detached = on_tab_detached
        self._on_tab_removed = on_tab_removed
        self._on_peer_disconnect = on_peer_disconnect

        self._token = secrets.token_urlsafe(32)
        self._runner: web.AppRunner | None = None
        self._port: int | None = None
        self._ws: web.WebSocketResponse | None = None
        self._ws_send_lock = asyncio.Lock()
        self._attach_gate = asyncio.Lock()
        self._auto_attach = False
        self._stopped = False

        self._tab_sessions: dict[int, _TabSession] = {}
        self._session_to_tab: dict[str, int] = {}
        self._target_to_tab: dict[str, int] = {}
        self._child_session_to_tab: dict[str, int] = {}
        self._detached_session_ids: set[str] = set()
        self._pending_events: deque[dict[str, Any]] = deque()
        self._event_drain_task: asyncio.Task[None] | None = None
        self._background_tasks: set[asyncio.Task[Any]] = set()
        self._unsub_event: Callable[[], None] | None = None
        self._unsub_disconnect: Callable[[], None] | None = None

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
            self._port, self._runner = _bound_port(runner), runner
        except BaseException:
            await runner.cleanup()
            raise
        self._unsub_event = self._hub.add_event_listener(self._on_peer_event)
        self._unsub_disconnect = self._hub.add_disconnect_listener(self._on_hub_peer_disconnect)
        return self.ws_url

    async def _cancel_tasks(self) -> None:
        self._pending_events.clear()
        tasks = list(self._background_tasks)
        if self._event_drain_task is not None:
            tasks.append(self._event_drain_task)
            self._event_drain_task = None
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def stop(self) -> None:
        """Detach attached tabs best-effort, close any WebSocket, and stop the HTTP server."""
        if self._stopped:
            return
        self._stopped = True
        for unsub in (self._unsub_event, self._unsub_disconnect):
            if unsub is not None:
                unsub()
        self._unsub_event = self._unsub_disconnect = None
        if self._peer.connected:
            with suppress(Exception):
                await self._peer.request("tabs.detachAll", {}, timeout_seconds=_DETACH_ALL_STOP_TIMEOUT_SECONDS)
        await self._cancel_tasks()
        ws, self._ws = self._ws, None
        if ws is not None and not ws.closed:
            with suppress(Exception):
                await ws.close()
        runner, self._runner, self._port = self._runner, None, None
        if runner is not None:
            with suppress(Exception):
                await runner.cleanup()
        for mapping in (self._tab_sessions, self._session_to_tab, self._target_to_tab, self._child_session_to_tab):
            mapping.clear()

    async def list_tabs(self) -> list[dict[str, Any]]:
        """Query the bound browser extension for all open tabs without attaching debuggers."""
        raw = await self._peer.request("tabs.list", {}, timeout_seconds=self._rpc_timeout_seconds)
        return [entry for entry in raw if isinstance(entry, dict)] if isinstance(raw, list) else []

    async def attach_tab(self, chrome_tab_id: int) -> dict[str, Any]:
        """Serialize debugger attachment for ``chrome_tab_id`` and announce it to Playwright."""
        async with self._attach_gate:
            existing = self._tab_sessions.get(chrome_tab_id)
            if existing is not None:
                if self._auto_attach and not existing.announced:
                    await self._emit_attached(existing)
                return dict(existing.target_info)
            response = await self._peer_rpc("tabs.attach", {"tabId": chrome_tab_id})
            raw_info = response.get("targetInfo") if isinstance(response, dict) else {}
            session = self._register_tab_session(chrome_tab_id, raw_info if isinstance(raw_info, dict) else {})
            if self._auto_attach:
                await self._emit_attached(session)
            return dict(session.target_info)

    async def remove_tab(self, chrome_tab_id: int) -> None:
        """Close ``chrome_tab_id`` directly via Chrome Tabs API without attaching the debugger."""
        with suppress(ExtensionRPCError):
            await self._peer_rpc("tabs.remove", {"tabId": chrome_tab_id})
        await self._cleanup_and_detach_tab(chrome_tab_id)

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
            await self._ws_send(self._pending_events.popleft())

    async def _handle_ws(self, request: web.Request) -> web.StreamResponse:
        if request.headers.get("Origin"):
            return web.Response(status=403, text="Cross-origin WebSocket connections are forbidden.")
        if not hmac.compare_digest(request.match_info.get("token", ""), self._token):
            return web.Response(status=404, text="Not Found")
        if self._ws is not None and not self._ws.closed:
            return web.Response(status=409, text="Another CDP client is already connected.")

        ws = web.WebSocketResponse(max_msg_size=_MAX_WS_MSG_BYTES)
        await ws.prepare(request)
        self._ws = ws
        self._auto_attach = False
        for session in self._tab_sessions.values():
            session.announced = False
        try:
            async for msg in ws:
                if msg.type != WSMsgType.TEXT:
                    continue
                try:
                    payload = json.loads(msg.data)
                except json.JSONDecodeError:
                    continue
                if isinstance(payload, dict):
                    self._spawn(self._dispatch_cdp_message(payload))
        finally:
            if self._ws is ws:
                self._ws = None
                self._auto_attach = False
        return ws

    async def _ws_send(self, payload: dict[str, Any]) -> None:
        ws = self._ws
        if ws is None or ws.closed:
            return
        encoded = json.dumps(payload, separators=(",", ":"))
        async with self._ws_send_lock:
            if self._ws is ws and not ws.closed:
                with suppress(ConnectionResetError, RuntimeError):
                    await ws.send_str(encoded)

    async def _emit_attached(self, session: _TabSession) -> None:
        if session.announced:
            return
        session.announced = True
        if self._on_before_attach_event is not None:
            with suppress(Exception):
                self._on_before_attach_event(session.chrome_tab_id)
        params = {"sessionId": session.session_id, "targetInfo": session.target_info, "waitingForDebugger": False}
        self._enqueue_ws_event({"method": "Target.attachedToTarget", "params": params})

    async def _emit_detached(self, session: _TabSession) -> None:
        if not session.announced or session.session_id in self._detached_session_ids:
            return
        self._detached_session_ids.add(session.session_id)
        params = {"sessionId": session.session_id, "targetId": session.target_id}
        self._enqueue_ws_event({"method": "Target.detachedFromTarget", "params": params})

    def _register_tab_session(
        self,
        chrome_tab_id: int,
        raw_target_info: dict[str, Any],
        *,
        opener_target_id: str | None = None,
    ) -> _TabSession:
        existing = self._tab_sessions.get(chrome_tab_id)
        if existing is not None:
            return existing
        raw_target_id = raw_target_info.get("targetId")
        target_id = raw_target_id if isinstance(raw_target_id, str) and raw_target_id else f"tab-{uuid4().hex[:12]}"
        if target_id in self._target_to_tab:
            target_id = f"{target_id}-{uuid4().hex[:6]}"
        raw_context_id = raw_target_info.get("browserContextId")
        browser_context_id = raw_context_id if isinstance(raw_context_id, str) and raw_context_id else "default"
        normalized: dict[str, Any] = {
            **raw_target_info,
            "targetId": target_id,
            "type": str(raw_target_info.get("type") or "page"),
            "title": str(raw_target_info.get("title") or ""),
            "url": str(raw_target_info.get("url") or ""),
            "attached": True,
            "canAccessOpener": bool(raw_target_info.get("canAccessOpener", False)),
            "browserContextId": browser_context_id,
        }
        if opener_target_id:
            normalized["openerId"] = opener_target_id
        session = _TabSession(
            chrome_tab_id=chrome_tab_id,
            session_id=f"mr-tab-{uuid4().hex[:16]}",
            target_id=target_id,
            target_info=normalized,
        )
        self._tab_sessions[chrome_tab_id] = session
        self._session_to_tab[session.session_id] = chrome_tab_id
        self._target_to_tab[target_id] = chrome_tab_id
        return session

    async def _cleanup_and_detach_tab(self, chrome_tab_id: int) -> _TabSession | None:
        session = self._tab_sessions.pop(chrome_tab_id, None)
        if session is None:
            return None
        self._session_to_tab.pop(session.session_id, None)
        self._target_to_tab.pop(session.target_id, None)
        for child_sid in [sid for sid, tid in self._child_session_to_tab.items() if tid == chrome_tab_id]:
            self._child_session_to_tab.pop(child_sid, None)
        await self._emit_detached(session)
        return session

    @staticmethod
    def _cdp_reply_frame(
        msg_id: object,
        session_id: str | None,
        *,
        result: object = None,
        error: tuple[int, str] | None = None,
    ) -> dict[str, Any]:
        frame: dict[str, Any] = (
            {"id": msg_id, "error": {"code": error[0], "message": error[1]}}
            if error is not None
            else {"id": msg_id, "result": result if isinstance(result, dict) else {}}
        )
        if session_id is not None:
            frame["sessionId"] = session_id
        return frame

    async def _dispatch_cdp_message(self, message: dict[str, Any]) -> None:
        method = message.get("method")
        if not isinstance(method, str):
            return
        msg_id = message.get("id")
        cmd_params = message["params"] if isinstance(message.get("params"), dict) else {}
        raw_sid = message.get("sessionId")
        cmd_session_id = raw_sid if isinstance(raw_sid, str) and raw_sid else None
        emitted = False

        def _send_reply(result: object = None, error: tuple[int, str] | None = None) -> None:
            nonlocal emitted
            if msg_id is not None and not emitted:
                emitted = True
                self._enqueue_ws_event(self._cdp_reply_frame(msg_id, cmd_session_id, result=result, error=error))

        def _sync_rpc_hook(result: object, exc: ExtensionRPCError | None) -> None:
            _send_reply(result=result, error=(exc.code, exc.rpc_message) if exc is not None else None)

        try:
            result = (
                await self._handle_root_command(method, cmd_params)
                if cmd_session_id is None
                else await self._handle_session_command(
                    cmd_session_id,
                    method,
                    cmd_params,
                    on_response=_sync_rpc_hook if msg_id is not None else None,
                )
            )
        except ExtensionRPCError as exc:
            _send_reply(error=(exc.code, exc.rpc_message))
        except Exception as exc:
            _send_reply(error=(-32000, str(exc)))
        else:
            _send_reply(result=result)

    def _browser_version_payload(self) -> dict[str, str]:
        raw_ua = self._peer.user_agent or ""
        match = _CHROME_VERSION_RE.search(raw_ua)
        product = f"Chrome/{match.group(1)}" if match else _DEFAULT_CHROME_PRODUCT
        clean_ua = raw_ua.replace("HeadlessChrome/", "Chrome/").replace("Headless", "").strip()
        return {
            "protocolVersion": "1.3",
            "product": product,
            "revision": "0",
            "userAgent": clean_ua or f"Mozilla/5.0 {product}",
            "jsVersion": "",
        }

    async def _handle_root_command(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        if method == "Browser.getVersion":
            return self._browser_version_payload()
        if method == "Target.setAutoAttach":
            async with self._attach_gate:
                self._auto_attach = True
                for session in list(self._tab_sessions.values()):
                    await self._emit_attached(session)
            return {}
        if method in {"Target.setDiscoverTargets", "Browser.setDownloadBehavior"}:
            return {}
        if method == "Target.getBrowserContexts":
            return {"browserContextIds": []}
        if method == "Target.getTargetInfo":
            return self._root_target_info(params.get("targetId"))
        if method in {"Target.createBrowserContext", "Target.disposeBrowserContext"}:
            msg = "Browser contexts cannot be created or disposed in extension mode."
            raise ExtensionRPCError(msg, code=-32000)
        return await self._handle_root_target_command(method, params)

    def _root_target_info(self, target_id: object) -> dict[str, Any]:
        if (
            isinstance(target_id, str)
            and (chrome_tab_id := self._target_to_tab.get(target_id)) is not None
            and (session := self._tab_sessions.get(chrome_tab_id)) is not None
        ):
            return {"targetInfo": session.target_info}
        return {
            "targetInfo": {
                "targetId": "mindroom-browser",
                "type": "browser",
                "title": "",
                "url": "",
                "attached": True,
                "canAccessOpener": False,
            },
        }

    async def _handle_root_target_command(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        handlers: dict[str, Callable[[dict[str, Any]], Coroutine[Any, Any, dict[str, Any]]]] = {
            "Target.createTarget": self._cdp_create_target,
            "Target.closeTarget": self._cdp_close_target,
            "Target.activateTarget": self._cdp_activate_target,
            "Target.attachToTarget": self._cdp_attach_to_target,
            "Target.detachFromTarget": self._cdp_root_detach,
            "Browser.getWindowForTarget": self._cdp_get_window_for_target,
        }
        handler = handlers.get(method)
        if handler is None:
            msg = f"Unsupported root CDP method in extension relay: {method}"
            raise ExtensionRPCError(msg, code=-32601)
        return await handler(params)

    async def _cdp_create_target(self, params: dict[str, Any]) -> dict[str, Any]:
        async with self._attach_gate:
            created = await self._peer_rpc(
                "tabs.create",
                {"url": params.get("url") or "about:blank", "active": not bool(params.get("background", False))},
            )
            tab_id = int(created["tabId"])
            raw_info = created.get("targetInfo") if isinstance(created, dict) else {}
            session = self._register_tab_session(tab_id, raw_info if isinstance(raw_info, dict) else {})
            await self._emit_attached(session)
            return {"targetId": session.target_id}

    async def _peer_rpc(self, method: str, params: dict[str, Any]) -> Any:  # noqa: ANN401
        return await self._peer.request(method, params, timeout_seconds=self._rpc_timeout_seconds)

    def _tab_id_for_target(self, target_id: object) -> int | None:
        return self._target_to_tab.get(target_id) if isinstance(target_id, str) else None

    async def _cdp_close_target(self, params: dict[str, Any]) -> dict[str, Any]:
        if (chrome_tab_id := self._tab_id_for_target(params.get("targetId"))) is None:
            return {"success": False}
        await self.remove_tab(chrome_tab_id)
        return {"success": True}

    async def _cdp_activate_target(self, params: dict[str, Any]) -> dict[str, Any]:
        if (chrome_tab_id := self._tab_id_for_target(params.get("targetId"))) is not None:
            await self._peer_rpc("tabs.activate", {"tabId": chrome_tab_id})
        return {}

    async def _cdp_attach_to_target(self, params: dict[str, Any]) -> dict[str, Any]:
        chrome_tab_id = self._tab_id_for_target(params.get("targetId"))
        if chrome_tab_id is None or (session := self._tab_sessions.get(chrome_tab_id)) is None:
            msg = f"Target not found: {params.get('targetId')!r}"
            raise ExtensionRPCError(msg, code=-32000)
        async with self._attach_gate:
            await self._emit_attached(session)
        return {"sessionId": session.session_id}

    async def _cdp_root_detach(self, params: dict[str, Any]) -> dict[str, Any]:
        sid = params.get("sessionId")
        chrome_tab_id = self._session_to_tab.get(sid) if isinstance(sid, str) else None
        if chrome_tab_id is None:
            chrome_tab_id = self._tab_id_for_target(params.get("targetId"))
        if chrome_tab_id is not None:
            with suppress(ExtensionRPCError):
                await self._peer_rpc("tabs.detach", {"tabId": chrome_tab_id})
            await self._cleanup_and_detach_tab(chrome_tab_id)
        return {}

    async def _cdp_get_window_for_target(self, params: dict[str, Any]) -> dict[str, Any]:
        if (chrome_tab_id := self._tab_id_for_target(params.get("targetId"))) is None:
            msg = f"No attached tab found for targetId {params.get('targetId')!r}."
            raise ExtensionRPCError(msg, code=-32000)
        result = await self._peer_rpc("tabs.getWindow", {"tabId": chrome_tab_id})
        return result if isinstance(result, dict) else {}

    async def _handle_session_command(
        self,
        session_id: str,
        method: str,
        params: dict[str, Any],
        *,
        on_response: Callable[[Any, ExtensionRPCError | None], None] | None = None,
    ) -> dict[str, Any]:
        is_child = False
        chrome_tab_id = self._session_to_tab.get(session_id)
        if chrome_tab_id is None:
            chrome_tab_id = self._child_session_to_tab.get(session_id)
            is_child = chrome_tab_id is not None
        if chrome_tab_id is None:
            msg = "Session with given id not found"
            raise ExtensionRPCError(msg, code=-32001)
        if (
            not is_child
            and method == "Target.getTargetInfo"
            and not params.get("targetId")
            and (session := self._tab_sessions.get(chrome_tab_id)) is not None
        ):
            return {"targetInfo": session.target_info}
        if method == "Target.detachFromTarget" and isinstance(child_sid := params.get("sessionId"), str):
            self._child_session_to_tab.pop(child_sid, None)
        rpc_params: dict[str, Any] = {"tabId": chrome_tab_id, "method": method, "params": params}
        if is_child:
            rpc_params["sessionId"] = session_id
        result = await self._peer.request(
            "debugger.sendCommand",
            rpc_params,
            timeout_seconds=self._rpc_timeout_seconds,
            on_response=on_response,
        )
        return result if isinstance(result, dict) else {}

    def _on_peer_event(self, peer: ExtensionPeer, method: str, params: list[Any]) -> None:
        if peer.peer_id != self._peer.peer_id or self._stopped:
            return
        first = params[0] if params else None
        if method == "chrome.debugger.onEvent" and len(params) >= 2:
            self._handle_debugger_event(
                first if isinstance(first, dict) else {},
                params[1] if isinstance(params[1], str) else "",
                params[2] if len(params) >= 3 and isinstance(params[2], dict) else {},
            )
        elif (
            method == "chrome.debugger.onDetach"
            and isinstance(first, dict)
            and isinstance(tab_id := first.get("tabId"), int)
        ):
            self._spawn(self._handle_external_close(tab_id, reason=str(params[1]) if len(params) >= 2 else "detached"))
        elif method == "chrome.tabs.onRemoved" and isinstance(first, int):
            self._spawn(self._handle_external_close(first, reason=None))
        elif method in {"chrome.tabs.onPopupAttached", "extension.userAttachTab"} and isinstance(first, dict):
            self._spawn(self._attach_from_event(first))

    def _handle_debugger_event(self, source: dict[str, Any], cdp_method: str, cdp_params: dict[str, Any]) -> None:
        tab_id = source.get("tabId")
        if not isinstance(tab_id, int) or not cdp_method:
            return
        session = self._tab_sessions.get(tab_id)
        if session is None or not session.announced:
            return
        source_sid = source.get("sessionId")
        outbound_sid = source_sid if isinstance(source_sid, str) and source_sid else session.session_id
        if cdp_method == "Target.attachedToTarget":
            child_sid = cdp_params.get("sessionId")
            if isinstance(child_sid, str) and child_sid:
                self._child_session_to_tab[child_sid] = tab_id
        elif cdp_method == "Target.detachedFromTarget":
            child_sid = cdp_params.get("sessionId")
            if isinstance(child_sid, str):
                self._child_session_to_tab.pop(child_sid, None)
        self._enqueue_ws_event({"method": cdp_method, "params": cdp_params, "sessionId": outbound_sid})

    async def _attach_from_event(self, payload: dict[str, Any]) -> None:
        tab_id = payload.get("tabId")
        if not isinstance(tab_id, int):
            return
        raw_info = payload["targetInfo"] if isinstance(payload.get("targetInfo"), dict) else {}
        opener_id = payload.get("openerTabId")
        async with self._attach_gate:
            opener_session = self._tab_sessions.get(opener_id) if isinstance(opener_id, int) else None
            session = self._register_tab_session(
                tab_id,
                raw_info,
                opener_target_id=opener_session.target_id if opener_session is not None else None,
            )
            if self._auto_attach:
                await self._emit_attached(session)

    async def _handle_external_close(self, chrome_tab_id: int, *, reason: str | None) -> None:
        await self._cleanup_and_detach_tab(chrome_tab_id)
        with suppress(Exception):
            if reason is not None and self._on_tab_detached is not None:
                self._on_tab_detached(chrome_tab_id, reason)
            elif reason is None and self._on_tab_removed is not None:
                self._on_tab_removed(chrome_tab_id)

    def _on_hub_peer_disconnect(self, peer: ExtensionPeer) -> None:
        if peer.peer_id != self._peer.peer_id or self._stopped:
            return
        ws = self._ws
        if ws is not None and not ws.closed:
            self._spawn(ws.close())
        if self._on_peer_disconnect is not None:
            with suppress(Exception):
                self._on_peer_disconnect()


__all__ = ["ExtensionCDPRelay"]
