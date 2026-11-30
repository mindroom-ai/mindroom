"""Async Unix domain socket hub managing connected MindRoom browser extension peers."""

from __future__ import annotations

import asyncio
import errno
import json
import os
import socket
import stat
import struct
from contextlib import suppress
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from mindroom.desktop.native_messaging_shim import (
    MAX_FRAME_BYTES,
    ChunkReassembler,
    encode_chunked_frames,
    ensure_secure_socket_dir,
    resolve_browser_relay_socket_path,
    verify_peer_uid,
)
from mindroom.logging_config import get_logger

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

logger = get_logger(__name__)

_DEFAULT_RPC_TIMEOUT_SECONDS = 30.0
_MAX_PENDING_REQUESTS_PER_PEER = 256


class ExtensionRPCError(RuntimeError):
    """Error returned by the browser extension RPC layer, preserving numeric CDP codes."""

    def __init__(self, message: str, *, code: int = -32000) -> None:
        super().__init__(message)
        self.code = code
        self.rpc_message = message


class ExtensionPeerDisconnectedError(ExtensionRPCError):
    """The connected browser extension peer disconnected before answering."""

    def __init__(self, message: str = "Browser extension peer disconnected.") -> None:
        super().__init__(message, code=-32000)


@dataclass
class ExtensionPeer:
    """One connected Chromium browser instance communicating through the Native Messaging shim."""

    peer_id: str
    writer: asyncio.StreamWriter
    browser_name: str = "Chromium"
    user_agent: str = ""
    extension_version: str = "0.0.0"
    instance_id: str = ""
    paused: bool = False
    attached_tab_ids: set[int] = field(default_factory=set)
    _write_lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)
    _pending: dict[str, asyncio.Future[Any]] = field(default_factory=dict, repr=False)
    _pending_hooks: dict[str, Callable[[Any, ExtensionRPCError | None], None]] = field(
        default_factory=dict,
        repr=False,
    )
    _disconnected: bool = field(default=False, repr=False)
    _on_state_change: Callable[[], None] | None = field(default=None, repr=False)

    @property
    def connected(self) -> bool:
        """Whether this peer transport is still open."""
        return not self._disconnected and not self.writer.is_closing()

    async def send_message(self, payload: dict[str, Any]) -> None:
        """Encode and send one JSON message over the Unix socket with transparent chunking."""
        if not self.connected:
            raise ExtensionPeerDisconnectedError
        raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        if len(raw) > MAX_FRAME_BYTES:
            msg = f"Outbound extension payload exceeds {MAX_FRAME_BYTES} bytes."
            raise ValueError(msg)
        frames = encode_chunked_frames(raw)
        async with self._write_lock:
            if not self.connected:
                raise ExtensionPeerDisconnectedError
            for frame in frames:
                self.writer.write(struct.pack("<I", len(frame)) + frame)
            await self.writer.drain()

    async def request(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        timeout_seconds: float = _DEFAULT_RPC_TIMEOUT_SECONDS,
        on_response: Callable[[Any, ExtensionRPCError | None], None] | None = None,
    ) -> Any:  # noqa: ANN401 - JSON RPC result varies by method
        """Send one correlated RPC request and await the extension response."""
        if not self.connected:
            raise ExtensionPeerDisconnectedError
        if len(self._pending) >= _MAX_PENDING_REQUESTS_PER_PEER:
            msg = "Too many in-flight requests to browser extension."
            raise ExtensionRPCError(msg)
        request_id = uuid4().hex
        loop = asyncio.get_running_loop()
        future: asyncio.Future[Any] = loop.create_future()
        self._pending[request_id] = future
        if on_response is not None:
            self._pending_hooks[request_id] = on_response
        try:
            await self.send_message({"t": "req", "id": request_id, "method": method, "params": params or {}})
            result = await asyncio.wait_for(future, timeout=timeout_seconds)
        except TimeoutError as exc:
            msg = f"Browser extension RPC {method!r} timed out after {timeout_seconds:g}s."
            raise ExtensionRPCError(msg) from exc
        finally:
            self._pending.pop(request_id, None)
            self._pending_hooks.pop(request_id, None)
        self._apply_rpc_side_effect(method, params or {}, result)
        return result

    def _apply_rpc_side_effect(self, method: str, params: dict[str, Any], result: Any) -> None:  # noqa: ANN401
        changed = False
        if method in {"tabs.create", "tabs.attach"} and isinstance(result, dict):
            tab_id = result.get("tabId")
            if isinstance(tab_id, int) and tab_id not in self.attached_tab_ids:
                self.attached_tab_ids.add(tab_id)
                changed = True
        elif method in {"tabs.detach", "tabs.remove"}:
            tab_id = params.get("tabId")
            if isinstance(tab_id, int) and tab_id in self.attached_tab_ids:
                self.attached_tab_ids.discard(tab_id)
                changed = True
        elif method == "tabs.detachAll" and self.attached_tab_ids:
            self.attached_tab_ids.clear()
            changed = True
        if changed and self._on_state_change is not None:
            self._on_state_change()

    def resolve_response(self, request_id: str, message: dict[str, Any]) -> None:
        """Complete a pending RPC future from an incoming ``res`` frame."""
        future = self._pending.get(request_id)
        hook = self._pending_hooks.pop(request_id, None)
        if future is None or future.done():
            return
        error = message.get("error")
        if error is not None:
            if isinstance(error, dict):
                raw_code = error.get("code", -32000)
                code = raw_code if isinstance(raw_code, int) and not isinstance(raw_code, bool) else -32000
                err_msg = str(error.get("message") or "Browser extension RPC failed.")
            else:
                code = -32000
                err_msg = str(error)
            exc = ExtensionRPCError(err_msg, code=code)
            if hook is not None:
                with suppress(Exception):
                    hook(None, exc)
            future.set_exception(exc)
            return
        result = message.get("result", {})
        if hook is not None:
            with suppress(Exception):
                hook(result, None)
        future.set_result(result)

    def mark_disconnected(self) -> None:
        """Fail all in-flight RPC futures and mark the peer closed."""
        self._disconnected = True
        self._pending_hooks.clear()
        for future in list(self._pending.values()):
            if not future.done():
                future.set_exception(ExtensionPeerDisconnectedError())
        self._pending.clear()


def _unlink_stale_unix_socket(socket_path: Path) -> None:
    try:
        st = os.lstat(socket_path)
    except FileNotFoundError:
        return
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISSOCK(st.st_mode):
        msg = f"Refusing to overwrite non-socket path for browser relay: {socket_path}"
        raise RuntimeError(msg)
    probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        probe.settimeout(0.5)
        probe.connect(str(socket_path))
    except FileNotFoundError:
        return
    except ConnectionRefusedError:
        socket_path.unlink(missing_ok=True)
        return
    except OSError as exc:
        if exc.errno in {errno.ECONNREFUSED, errno.ENOENT}:
            socket_path.unlink(missing_ok=True)
            return
        raise
    else:
        msg = f"Another browser extension relay is already listening on {socket_path}"
        raise RuntimeError(msg)
    finally:
        probe.close()


async def _read_async_frame(reader: asyncio.StreamReader) -> bytes | None:
    try:
        header = await reader.readexactly(4)
    except asyncio.IncompleteReadError as exc:
        if not exc.partial:
            return None
        msg = "Unexpected EOF in Unix socket frame header."
        raise EOFError(msg) from exc
    (length,) = struct.unpack("<I", header)
    if length == 0 or length > MAX_FRAME_BYTES:
        msg = f"Extension frame length {length} exceeds allowed bounds (1..{MAX_FRAME_BYTES})."
        raise ValueError(msg)
    try:
        return await reader.readexactly(length)
    except asyncio.IncompleteReadError as exc:
        msg = "Unexpected EOF in Unix socket frame payload."
        raise EOFError(msg) from exc


class BrowserExtensionHub:
    """Unix-domain socket server tracking one or more connected MindRoom browser extensions."""

    def __init__(
        self,
        *,
        socket_path: Path | None = None,
        on_status_change: Callable[[], None] | None = None,
        on_peer_event: Callable[[ExtensionPeer, str, list[Any]], None] | None = None,
        on_peer_disconnect: Callable[[ExtensionPeer], None] | None = None,
    ) -> None:
        self._configured_socket_path = socket_path
        self._bound_socket_path: Path | None = None
        self._server: asyncio.AbstractServer | None = None
        self._peers: dict[str, ExtensionPeer] = {}
        self._active_peer_id: str | None = None
        self._client_tasks: set[asyncio.Task[None]] = set()
        self._status_listeners: list[Callable[[], None]] = []
        self._event_listeners: list[Callable[[ExtensionPeer, str, list[Any]], None]] = []
        self._disconnect_listeners: list[Callable[[ExtensionPeer], None]] = []
        if on_status_change is not None:
            self._status_listeners.append(on_status_change)
        if on_peer_event is not None:
            self._event_listeners.append(on_peer_event)
        if on_peer_disconnect is not None:
            self._disconnect_listeners.append(on_peer_disconnect)

    @property
    def socket_path(self) -> Path:
        """Return the resolved Unix domain socket path for this hub."""
        if self._bound_socket_path is not None:
            return self._bound_socket_path
        if self._configured_socket_path is not None:
            return self._configured_socket_path
        return resolve_browser_relay_socket_path()

    @property
    def running(self) -> bool:
        """Whether the hub Unix socket server is currently listening."""
        return self._server is not None and self._server.is_serving()

    @property
    def active_peer(self) -> ExtensionPeer | None:
        """Return the currently active extension peer, if any."""
        if self._active_peer_id is None:
            return None
        return self._peers.get(self._active_peer_id)

    @property
    def peers(self) -> dict[str, ExtensionPeer]:
        """Return a shallow snapshot of connected extension peers keyed by ``peer_id``."""
        return dict(self._peers)

    def add_status_listener(self, callback: Callable[[], None]) -> Callable[[], None]:
        """Register a callback invoked when connected browsers, pause state, or attached counts change."""
        self._status_listeners.append(callback)
        return lambda: self._remove_listener(self._status_listeners, callback)

    def add_event_listener(self, callback: Callable[[ExtensionPeer, str, list[Any]], None]) -> Callable[[], None]:
        """Register a callback invoked for inbound extension events."""
        self._event_listeners.append(callback)
        return lambda: self._remove_listener(self._event_listeners, callback)

    def add_disconnect_listener(self, callback: Callable[[ExtensionPeer], None]) -> Callable[[], None]:
        """Register a callback invoked when a registered peer disconnects."""
        self._disconnect_listeners.append(callback)
        return lambda: self._remove_listener(self._disconnect_listeners, callback)

    @staticmethod
    def _remove_listener(listeners: list[Any], callback: Any) -> None:  # noqa: ANN401
        with suppress(ValueError):
            listeners.remove(callback)

    def set_active_peer(self, peer_id: str) -> bool:
        """Select ``peer_id`` as the active browser peer if connected."""
        if peer_id not in self._peers:
            return False
        if self._active_peer_id != peer_id:
            self._active_peer_id = peer_id
            self._notify_status()
        return True

    def status_summary(self) -> dict[str, Any]:
        """Return the redacted live extension status summary for Desktop status frames."""
        active = self.active_peer
        return {
            "state": "connected" if active is not None else "waiting",
            "browser_name": active.browser_name if active is not None else None,
            "extension_version": active.extension_version if active is not None else None,
            "paused": active.paused if active is not None else False,
            "attached_tab_count": len(active.attached_tab_ids) if active is not None else 0,
            "connected_browsers": [
                {
                    "peer_id": peer.peer_id,
                    "browser_name": peer.browser_name,
                    "extension_version": peer.extension_version,
                    "paused": peer.paused,
                    "attached_tab_count": len(peer.attached_tab_ids),
                    "active": peer.peer_id == self._active_peer_id,
                }
                for peer in self._peers.values()
            ],
        }

    async def start(self) -> Path:
        """Bind and start the per-user Unix socket server."""
        if self._server is not None:
            return self.socket_path
        target_path = self.socket_path
        ensure_secure_socket_dir(target_path.parent)
        _unlink_stale_unix_socket(target_path)
        self._server = await asyncio.start_unix_server(self._on_client_connected, path=str(target_path))
        target_path.chmod(0o600)
        self._bound_socket_path = target_path
        return target_path

    async def stop(self) -> None:
        """Close the Unix socket server, disconnect all peers, and unlink our socket file."""
        server, self._server = self._server, None
        bound_path, self._bound_socket_path = self._bound_socket_path, None
        if server is not None:
            server.close()
        for peer in list(self._peers.values()):
            peer.mark_disconnected()
            peer.writer.close()
        for task in list(self._client_tasks):
            task.cancel()
        if self._client_tasks:
            await asyncio.gather(*tuple(self._client_tasks), return_exceptions=True)
        if server is not None:
            with suppress(Exception):
                await server.wait_closed()
        if bound_path is not None:
            with suppress(OSError):
                bound_path.unlink(missing_ok=True)
        if self._peers or self._active_peer_id is not None:
            self._peers.clear()
            self._active_peer_id = None
            self._notify_status()

    def _on_client_connected(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.create_task(self._serve_client(reader, writer), name="browser_extension_peer")
        self._client_tasks.add(task)
        task.add_done_callback(self._client_tasks.discard)

    async def _serve_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        sock = writer.get_extra_info("socket")
        if sock is None or not verify_peer_uid(sock):
            writer.close()
            with suppress(Exception):
                await writer.wait_closed()
            return

        reassembler = ChunkReassembler()
        peer: ExtensionPeer | None = None
        try:
            while True:
                raw = await _read_async_frame(reader)
                if raw is None:
                    break
                parsed = json.loads(raw.decode("utf-8"))
                if not isinstance(parsed, dict):
                    continue
                message = reassembler.feed(parsed)
                if message is None:
                    continue
                peer = await self._handle_peer_message(peer, writer, message)
        except (asyncio.CancelledError, EOFError, OSError, UnicodeDecodeError, ValueError, json.JSONDecodeError):
            pass
        finally:
            reassembler.clear()
            writer.close()
            with suppress(Exception):
                await writer.wait_closed()
            if peer is not None:
                self._unregister_peer(peer)

    async def _handle_peer_message(
        self,
        peer: ExtensionPeer | None,
        writer: asyncio.StreamWriter,
        message: dict[str, Any],
    ) -> ExtensionPeer | None:
        msg_type = message.get("t")
        if msg_type == "ping":
            pong = json.dumps({"t": "pong", "ts": message.get("ts")}, separators=(",", ":")).encode("utf-8")
            writer.write(struct.pack("<I", len(pong)) + pong)
            await writer.drain()
            return peer
        if msg_type == "hello":
            return self._register_or_update_peer(peer, writer, message)
        if peer is None:
            return None
        if msg_type == "res":
            request_id = message.get("id")
            if isinstance(request_id, str):
                peer.resolve_response(request_id, message)
            return peer
        if msg_type == "event":
            method = message.get("method")
            raw_params = message.get("params")
            params = raw_params if isinstance(raw_params, list) else []
            if isinstance(method, str):
                self._handle_peer_event(peer, method, params)
            return peer
        return peer

    def _register_or_update_peer(
        self,
        existing: ExtensionPeer | None,
        writer: asyncio.StreamWriter,
        hello: dict[str, Any],
    ) -> ExtensionPeer:
        browser_name = str(hello.get("browserName") or "Chromium")
        user_agent = str(hello.get("userAgent") or "")
        extension_version = str(hello.get("extensionVersion") or "0.0.0")
        instance_id = str(hello.get("instanceId") or "")
        paused = bool(hello.get("paused", False))

        if existing is not None:
            existing.browser_name = browser_name
            existing.user_agent = user_agent
            existing.extension_version = extension_version
            existing.instance_id = instance_id
            existing.paused = paused
            self._notify_status()
            return existing

        if instance_id:
            for stale in [p for p in self._peers.values() if p.instance_id == instance_id]:
                stale.writer.close()
                self._unregister_peer(stale)

        peer = ExtensionPeer(
            peer_id=uuid4().hex[:12],
            writer=writer,
            browser_name=browser_name,
            user_agent=user_agent,
            extension_version=extension_version,
            instance_id=instance_id,
            paused=paused,
            _on_state_change=self._notify_status,
        )
        self._peers[peer.peer_id] = peer
        if self._active_peer_id is None:
            self._active_peer_id = peer.peer_id
        self._notify_status()
        return peer

    def _unregister_peer(self, peer: ExtensionPeer) -> None:
        removed = self._peers.pop(peer.peer_id, None)
        peer.mark_disconnected()
        if removed is None:
            return
        if self._active_peer_id == peer.peer_id:
            self._active_peer_id = next(iter(self._peers), None)
        for callback in tuple(self._disconnect_listeners):
            with suppress(Exception):
                callback(peer)
        self._notify_status()

    def _handle_peer_event(self, peer: ExtensionPeer, method: str, params: list[Any]) -> None:
        status_changed = self._apply_event_state_update(peer, method, params)
        if status_changed:
            self._notify_status()
        for callback in tuple(self._event_listeners):
            with suppress(Exception):
                callback(peer, method, params)

    def _apply_event_state_update(self, peer: ExtensionPeer, method: str, params: list[Any]) -> bool:
        first = params[0] if params else None
        if method == "extension.activatePeer":
            self.set_active_peer(peer.peer_id)
            return False
        if method == "extension.stateChanged" and isinstance(first, dict):
            if isinstance(first.get("paused"), bool):
                peer.paused = first["paused"]
            if isinstance(raw_tabs := first.get("attachedTabIds"), list):
                peer.attached_tab_ids = {t for t in raw_tabs if isinstance(t, int) and not isinstance(t, bool)}
            return True
        if method == "chrome.debugger.onDetach" and isinstance(first, dict):
            tab_id = first.get("tabId")
            if isinstance(tab_id, int) and tab_id in peer.attached_tab_ids:
                peer.attached_tab_ids.discard(tab_id)
                return True
        if method == "chrome.tabs.onRemoved" and isinstance(first, int) and first in peer.attached_tab_ids:
            peer.attached_tab_ids.discard(first)
            return True
        if method in {"chrome.tabs.onPopupAttached", "extension.userAttachTab"} and isinstance(first, dict):
            tab_id = first.get("tabId")
            if isinstance(tab_id, int) and tab_id not in peer.attached_tab_ids:
                peer.attached_tab_ids.add(tab_id)
                return True
        return False

    def _notify_status(self) -> None:
        for callback in tuple(self._status_listeners):
            try:
                callback()
            except Exception:
                logger.exception("browser_extension_hub_status_callback_failed")


__all__ = [
    "BrowserExtensionHub",
    "ExtensionPeer",
    "ExtensionPeerDisconnectedError",
    "ExtensionRPCError",
]
