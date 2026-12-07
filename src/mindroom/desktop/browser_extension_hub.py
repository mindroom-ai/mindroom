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

from mindroom.desktop.browser_extension_install import bundled_browser_extension_version, is_extension_version_outdated
from mindroom.desktop.native_messaging_framing import (
    MAX_FRAME_BYTES,
    ChunkReassembler,
    encode_chunked_frames,
    ensure_secure_socket_dir,
    resolve_browser_relay_socket_path,
    verify_peer_uid,
)
from mindroom.logging_config import get_logger

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine
    from pathlib import Path

logger = get_logger(__name__)

_DEFAULT_RPC_TIMEOUT_SECONDS = 30.0
_MAX_PENDING_REQUESTS_PER_PEER = 256
# Keep in sync with PAUSED_RPC_METHODS in browser_extension/background.js.
_PAUSED_RPC_METHODS = frozenset(
    {"tabs.create", "tabs.attach", "tabs.keep", "tabs.remove", "tabs.activate", "debugger.sendCommand"},
)
_DETACH_CLOSE_FLAGS = {"tabs.detach": "closeAgentTab", "tabs.detachAll": "closeAgentTabs"}


class ExtensionRPCError(RuntimeError):
    """Error returned by the browser extension RPC layer, preserving numeric CDP codes."""

    def __init__(self, message: str, *, code: int = -32000) -> None:
        super().__init__(message)
        self.code = code
        self.rpc_message = message


class _ExtensionPeerDisconnectedError(ExtensionRPCError):
    """The connected browser extension peer disconnected before answering."""

    def __init__(self, message: str = "Browser extension peer disconnected.") -> None:
        super().__init__(message, code=-32000)


def _parse_tab_id_set(raw: object) -> set[int]:
    return {i for i in raw if isinstance(i, int) and not isinstance(i, bool)} if isinstance(raw, list) else set()


def _hello_string(raw: object, limit: int) -> str:
    return raw.strip()[:limit].rstrip() if isinstance(raw, str) else ""


@dataclass
class ExtensionPeer:
    """One connected Chromium browser instance communicating through the Native Messaging shim."""

    peer_id: str
    writer: asyncio.StreamWriter
    browser_name: str = "Chromium"
    user_agent: str = ""
    extension_version: str = ""
    instance_id: str = ""
    paused: bool = False
    attached_tab_ids: set[int] = field(default_factory=set)
    relay_retirement: asyncio.Lock = field(default_factory=asyncio.Lock, init=False, repr=False, compare=False)
    _write_lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)
    _pending: dict[str, asyncio.Future[Any]] = field(default_factory=dict, repr=False)
    _pending_hooks: dict[str, Callable[[Any, ExtensionRPCError | None], None]] = field(default_factory=dict, repr=False)
    _disconnected: bool = field(default=False, repr=False)

    @property
    def connected(self) -> bool:
        """Whether this peer transport is still open."""
        return not self._disconnected and not self.writer.is_closing()

    def _apply_pause(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not self.paused or payload.get("t") != "req":
            return payload
        method = payload["method"]
        if method in _PAUSED_RPC_METHODS:
            msg = "MindRoom Browser Control is paused. Resume it from the extension toolbar popup and retry."
            raise ExtensionRPCError(msg)
        if (close_flag := _DETACH_CLOSE_FLAGS.get(method)) is not None and payload["params"].get(close_flag) is True:
            # Older workers may still close tabs during teardown. Only send detach while paused.
            return {**payload, "params": {**payload["params"], close_flag: False}}
        return payload

    async def send_message(
        self,
        payload: dict[str, Any],
        *,
        before_send: Callable[[], None] | None = None,
    ) -> None:
        """Encode and send one JSON message over the Unix socket with transparent chunking."""
        if not self.connected:
            raise _ExtensionPeerDisconnectedError
        async with self._write_lock:
            if not self.connected:
                raise _ExtensionPeerDisconnectedError
            raw = json.dumps(self._apply_pause(payload), separators=(",", ":")).encode("utf-8")
            if len(raw) > MAX_FRAME_BYTES:
                msg = f"Outbound extension payload exceeds {MAX_FRAME_BYTES} bytes."
                raise ValueError(msg)
            frames = encode_chunked_frames(raw)
            if before_send is not None:
                before_send()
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
        before_send: Callable[[], None] | None = None,
    ) -> Any:  # noqa: ANN401 - JSON RPC result varies by method
        """Send one correlated RPC request and await the extension response."""
        if not self.connected:
            raise _ExtensionPeerDisconnectedError
        if len(self._pending) >= _MAX_PENDING_REQUESTS_PER_PEER:
            msg = "Too many in-flight requests to browser extension."
            raise ExtensionRPCError(msg)

        request_id = uuid4().hex
        future: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        self._pending[request_id] = future
        if on_response is not None:
            self._pending_hooks[request_id] = on_response
        try:
            await self.send_message(
                {"t": "req", "id": request_id, "method": method, "params": params or {}},
                before_send=before_send,
            )
            return await asyncio.wait_for(future, timeout=timeout_seconds)
        except TimeoutError as exc:
            msg = f"Browser extension RPC {method!r} timed out after {timeout_seconds:g}s."
            raise ExtensionRPCError(msg) from exc
        finally:
            self._pending.pop(request_id, None)
            self._pending_hooks.pop(request_id, None)

    def _resolve_response(self, request_id: str, message: dict[str, Any]) -> None:
        """Complete a pending RPC future from an incoming ``res`` frame."""
        future = self._pending.get(request_id)
        hook = self._pending_hooks.pop(request_id, None)
        if future is None or future.done():
            return
        error = message.get("error")
        if error is not None:
            is_dict = isinstance(error, dict)
            raw_code = error.get("code", -32000) if is_dict else -32000
            code = raw_code if isinstance(raw_code, int) and not isinstance(raw_code, bool) else -32000
            exc = ExtensionRPCError(
                str(error.get("message") or "Browser extension RPC failed.") if is_dict else str(error),
                code=code,
            )
            result = None
        else:
            exc, result = None, message.get("result", {})
        if hook is not None:
            with suppress(Exception):
                hook(result, exc)
        future.set_exception(exc) if exc is not None else future.set_result(result)

    def _mark_disconnected(self) -> None:
        """Fail all in-flight RPC futures and mark the peer closed."""
        self._disconnected = True
        self._pending_hooks.clear()
        for future in list(self._pending.values()):
            if not future.done():
                future.set_exception(_ExtensionPeerDisconnectedError())
        self._pending.clear()


def _unlink_stale_unix_socket(socket_path: Path) -> None:
    try:
        st = os.lstat(socket_path)
    except FileNotFoundError:
        return
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISSOCK(st.st_mode):
        msg = f"Refusing to overwrite non-socket path for browser relay: {socket_path}"
        raise RuntimeError(msg)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
        probe.settimeout(0.5)
        try:
            probe.connect(str(socket_path))
        except OSError as exc:
            if exc.errno in {errno.ECONNREFUSED, errno.ENOENT}:
                socket_path.unlink(missing_ok=True)
                return
            raise
        msg = f"Another browser extension relay is already listening on {socket_path}"
        raise RuntimeError(msg)


async def _read_async_frame(reader: asyncio.StreamReader) -> bytes:
    (length,) = struct.unpack("<I", await reader.readexactly(4))
    if not 1 <= length <= MAX_FRAME_BYTES:
        msg = f"Extension frame length {length} exceeds allowed bounds (1..{MAX_FRAME_BYTES})."
        raise ValueError(msg)
    return await reader.readexactly(length)


class BrowserExtensionHub:
    """Unix-domain socket server tracking one or more connected MindRoom browser extensions."""

    def __init__(self, *, socket_path: Path | None = None, bundled_extension_version: str | None = None) -> None:
        self._bundled_extension_version = (
            bundled_browser_extension_version() if bundled_extension_version is None else bundled_extension_version
        )
        self._configured_socket_path = socket_path
        self._bound_socket_path: Path | None = None
        self._bound_socket_inode: tuple[int, int] | None = None
        self._server: asyncio.AbstractServer | None = None
        self._peers: dict[str, ExtensionPeer] = {}
        self._relay_tabs: dict[str, dict[object, tuple[set[int], Callable[[int], None] | None]]] = {}
        self._blocked_tabs: dict[str, dict[int, object | None]] = {}
        self._active_peer_id: str | None = None
        self._preferred_instance_id: str | None = None
        self._client_tasks: set[asyncio.Task[None]] = set()
        self._status_listeners: list[Callable[[], None]] = []
        self._event_listeners: list[Callable[[ExtensionPeer, str, list[Any]], None]] = []
        self._disconnect_listeners: list[Callable[[ExtensionPeer], None]] = []
        self._active_peer_listeners: list[Callable[[ExtensionPeer | None], None]] = []

    @property
    def socket_path(self) -> Path:
        """Return the resolved Unix domain socket path for this hub."""
        return self._bound_socket_path or self._configured_socket_path or resolve_browser_relay_socket_path()

    @property
    def running(self) -> bool:
        """Whether the hub Unix socket server is currently listening."""
        return self._server is not None and self._server.is_serving()

    @property
    def active_peer(self) -> ExtensionPeer | None:
        """Return the currently active extension peer, if any."""
        return self._peers.get(self._active_peer_id) if self._active_peer_id is not None else None

    @property
    def peers(self) -> dict[str, ExtensionPeer]:
        """Return a shallow snapshot of connected extension peers keyed by ``peer_id``."""
        return dict(self._peers)

    @staticmethod
    def _subscribe[T](listeners: list[T], callback: T) -> Callable[[], None]:
        listeners.append(callback)
        return lambda: listeners.remove(callback) if callback in listeners else None

    def add_status_listener(self, callback: Callable[[], None]) -> Callable[[], None]:
        """Register a callback invoked when connected browsers, pause state, or attached counts change."""
        return self._subscribe(self._status_listeners, callback)

    def add_event_listener(self, callback: Callable[[ExtensionPeer, str, list[Any]], None]) -> Callable[[], None]:
        """Register a callback invoked for inbound extension events."""
        return self._subscribe(self._event_listeners, callback)

    def add_disconnect_listener(self, callback: Callable[[ExtensionPeer], None]) -> Callable[[], None]:
        """Register a callback invoked when a registered peer disconnects."""
        return self._subscribe(self._disconnect_listeners, callback)

    def add_active_peer_listener(self, callback: Callable[[ExtensionPeer | None], None]) -> Callable[[], None]:
        """Register a callback invoked whenever ``active_peer`` switches or fails over."""
        return self._subscribe(self._active_peer_listeners, callback)

    def register_relay(
        self,
        peer: ExtensionPeer,
        tab_ids: set[int],
        *,
        clear_console: Callable[[int], None] | None = None,
    ) -> Callable[[], tuple[set[int], ...]]:
        """Track the relay's live attachments and return its retirement callback."""
        token = object()
        relays = self._relay_tabs.setdefault(peer.peer_id, {})
        relays[token] = (tab_ids, clear_console)

        def retire() -> tuple[set[int], ...]:
            relays.pop(token, None)
            if not relays:
                self._relay_tabs.pop(peer.peer_id, None)
            return tuple(ids for ids, _ in relays.values())

        return retire

    def clear_tab_console(self, peer: ExtensionPeer, tab_id: int) -> None:
        """Discard a refused tab's buffered output on every relay before releasing quarantine."""
        for tab_ids, clear_console in self._relay_tabs.get(peer.peer_id, {}).values():
            if tab_id in tab_ids and clear_console is not None:
                clear_console(tab_id)

    def tab_quarantine(self, peer: ExtensionPeer) -> dict[int, object | None]:
        """Share refusals across account relays and transport reconnects for this browser instance."""
        return self._blocked_tabs.setdefault(peer.instance_id or peer.peer_id, {})

    def _set_active_peer(self, peer_id: str) -> bool:
        """Select ``peer_id`` as the active browser peer if connected."""
        if (peer := self._peers.get(peer_id)) is None:
            return False
        self._preferred_instance_id = peer.instance_id or None
        if self._active_peer_id != peer_id:
            self._active_peer_id = peer_id
            self._notify_active_peer()
            self._notify_peer_topology()
        return True

    def status_summary(self) -> dict[str, Any]:
        """Return the redacted live extension status summary for Desktop status frames."""
        active = self.active_peer
        browsers = [
            {
                "peer_id": peer.peer_id,
                "browser_name": peer.browser_name,
                "extension_version": peer.extension_version,
                "outdated": is_extension_version_outdated(peer.extension_version, self._bundled_extension_version),
                "paused": peer.paused,
                "attached_tab_count": len(peer.attached_tab_ids),
                "active": peer.peer_id == self._active_peer_id,
            }
            for peer in self._peers.values()
        ]
        return {
            "state": "connected" if active is not None else "waiting",
            "browser_name": active.browser_name if active is not None else None,
            "extension_version": active.extension_version if active is not None else None,
            "bundled_extension_version": self._bundled_extension_version,
            "outdated": active is not None
            and is_extension_version_outdated(active.extension_version, self._bundled_extension_version),
            "paused": active.paused if active is not None else False,
            "attached_tab_count": len(active.attached_tab_ids) if active is not None else 0,
            "connected_browsers": browsers,
        }

    async def start(self) -> Path:
        """Bind and start the per-user Unix socket server."""
        if self._server is not None:
            return self.socket_path
        target_path = self.socket_path
        ensure_secure_socket_dir(target_path.parent)
        _unlink_stale_unix_socket(target_path)
        self._server = await asyncio.start_unix_server(self._on_client_connected, path=str(target_path))
        st = os.lstat(target_path)
        self._bound_socket_inode = (st.st_dev, st.st_ino)
        target_path.chmod(0o600)
        self._bound_socket_path = target_path
        return target_path

    async def stop(self) -> None:
        """Close the Unix socket server, disconnect all peers, and unlink our socket file."""
        server, self._server = self._server, None
        bound_path, self._bound_socket_path = self._bound_socket_path, None
        bound_inode, self._bound_socket_inode = self._bound_socket_inode, None
        if server is not None:
            server.close()
            # Also close accepted transports whose client callback/task has not started yet.
            server.abort_clients()
        # asyncio normally unlinks on close. Any fallback must finish before yielding and only remove our socket.
        if bound_path is not None and bound_inode is not None:
            with suppress(OSError):
                st = os.lstat(bound_path)
                if (st.st_dev, st.st_ino) == bound_inode:
                    bound_path.unlink()
        for peer in self._peers.values():
            peer._mark_disconnected()
        tasks = tuple(self._client_tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._client_tasks.difference_update(tasks)
        if server is not None:
            await server.wait_closed()
        self._preferred_instance_id = None
        if self._peers or self._active_peer_id is not None:
            had_active, self._active_peer_id = self._active_peer_id is not None, None
            self._peers.clear()
            if had_active:
                self._notify_active_peer()
            self._notify_status()

    def _on_client_connected(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        if self._server is None:
            writer.close()
            return
        self._spawn_client_task(self._serve_client(reader, writer), name="browser_extension_peer")

    def _spawn_client_task(self, coro: Coroutine[Any, Any, None], *, name: str) -> None:
        task = asyncio.create_task(coro, name=name)
        self._client_tasks.add(task)
        task.add_done_callback(self._client_tasks.discard)

    async def _serve_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        sock = writer.get_extra_info("socket")
        reassembler = ChunkReassembler()
        peer: ExtensionPeer | None = None
        try:
            if sock is None or not verify_peer_uid(sock):
                return
            while True:
                parsed = json.loads((await _read_async_frame(reader)).decode("utf-8"))
                if isinstance(parsed, dict) and (message := reassembler.feed(parsed)) is not None:
                    peer = await self._handle_peer_message(peer, writer, message)
        except (asyncio.CancelledError, EOFError, ConnectionError, _ExtensionPeerDisconnectedError):
            pass
        except (OSError, TypeError, ValueError) as exc:
            logger.warning("browser_extension_peer_read_error", error=str(exc))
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
            pong = {"t": "pong", "ts": message.get("ts")}
            if peer is not None:
                await peer.send_message(pong)
            else:
                raw = json.dumps(pong, separators=(",", ":")).encode("utf-8")
                writer.write(struct.pack("<I", len(raw)) + raw)
                await writer.drain()
            return peer
        if msg_type == "hello":
            return self._register_or_update_peer(peer, writer, message)
        if peer is not None:
            if msg_type == "res" and isinstance(request_id := message.get("id"), str):
                peer._resolve_response(request_id, message)
            elif msg_type == "event" and isinstance(method := message.get("method"), str):
                raw_params = message.get("params")
                self._handle_peer_event(peer, method, raw_params if isinstance(raw_params, list) else [])
        return peer

    def _register_or_update_peer(
        self,
        existing: ExtensionPeer | None,
        writer: asyncio.StreamWriter,
        hello: dict[str, Any],
    ) -> ExtensionPeer:
        instance_id = _hello_string(hello.get("instanceId"), 128)
        stale_peers = []
        if existing is None and instance_id:
            stale_peers = [peer for peer in self._peers.values() if peer.instance_id == instance_id]
        was_active = any(stale.peer_id == self._active_peer_id for stale in stale_peers)
        peer = existing if existing is not None else ExtensionPeer(peer_id=uuid4().hex[:12], writer=writer)
        self._peers[peer.peer_id] = peer
        peer.browser_name = _hello_string(hello.get("browserName"), 128) or "Chromium"
        peer.user_agent = _hello_string(hello.get("userAgent"), 512)
        peer.extension_version = _hello_string(hello.get("extensionVersion"), 64)
        peer.instance_id = instance_id
        peer.paused = hello.get("paused") is True
        if "attachedTabIds" in hello:
            peer.attached_tab_ids = _parse_tab_id_set(hello.get("attachedTabIds"))
        if is_extension_version_outdated(peer.extension_version, self._bundled_extension_version):
            logger.warning(
                "browser_extension_outdated",
                browser=peer.browser_name,
                running_version=peer.extension_version,
                bundled_version=self._bundled_extension_version,
            )
        if self._active_peer_id is None and self._preferred_instance_id is None:
            self._preferred_instance_id = instance_id or None
        active_changed = (
            was_active
            or self._active_peer_id is None
            or (instance_id == self._preferred_instance_id and self._active_peer_id != peer.peer_id)
        )
        if active_changed:
            # Transfer selection before disconnect callbacks can observe a failover.
            self._active_peer_id = peer.peer_id
        for stale in stale_peers:
            stale.writer.close()
            self._unregister_peer(stale, replaced=True)
        if active_changed:
            self._notify_active_peer()
        self._notify_peer_topology()
        return peer

    def _unregister_peer(self, peer: ExtensionPeer, *, replaced: bool = False) -> None:
        peer._mark_disconnected()
        if self._peers.pop(peer.peer_id, None) is None:
            return
        active_changed = self._active_peer_id == peer.peer_id
        if active_changed:
            self._active_peer_id = next(iter(self._peers), None)
        for callback in tuple(self._disconnect_listeners):
            with suppress(Exception):
                callback(peer)
        if active_changed:
            self._notify_active_peer()
        if not replaced:
            self._notify_peer_topology()

    def _notify_peer_topology(self) -> None:
        self._notify_status()
        if self._server is not None:  # Do not spawn more tasks while stopping.
            for peer in self._peers.values():
                self._spawn_client_task(self._send_hub_info(peer), name="browser_extension_hub_info")

    async def _send_hub_info(self, peer: ExtensionPeer) -> None:
        with suppress(_ExtensionPeerDisconnectedError, OSError):
            await peer.send_message(
                {
                    "t": "hub_info",
                    "bundledExtensionVersion": self._bundled_extension_version,
                    "activePeer": peer.peer_id == self._active_peer_id,
                    "outdated": False,  # Legacy popups cannot verify what their browser would reload.
                },
            )

    def _handle_peer_event(self, peer: ExtensionPeer, method: str, params: list[Any]) -> None:
        first = params[0] if params else None
        if method == "extension.activatePeer":
            self._set_active_peer(peer.peer_id)
        elif method == "extension.stateChanged" and isinstance(first, dict):
            if isinstance(first.get("paused"), bool):
                peer.paused = first["paused"]
            if "attachedTabIds" in first:
                peer.attached_tab_ids = _parse_tab_id_set(first.get("attachedTabIds"))
            self._notify_status()
        elif (
            method == "chrome.tabs.onCreated"
            and isinstance(first, dict)
            and first.get("agentPopup") is True
            and type(tab_id := first.get("tabId")) is int
        ):
            self.tab_quarantine(peer)[tab_id] = None
        elif (
            method == "chrome.tabs.onRemoved"
            and type(first) is int
            and (blocked := self._blocked_tabs.get(peer.instance_id or peer.peer_id)) is not None
        ):
            blocked.pop(first, None)
        for callback in tuple(self._event_listeners):
            with suppress(Exception):
                callback(peer, method, params)

    def _notify_active_peer(self) -> None:
        for callback in tuple(self._active_peer_listeners):
            with suppress(Exception):
                callback(self.active_peer)

    def _notify_status(self) -> None:
        for callback in tuple(self._status_listeners):
            try:
                callback()
            except Exception:
                logger.exception("browser_extension_hub_status_callback_failed")


__all__ = ["BrowserExtensionHub", "ExtensionPeer", "ExtensionRPCError"]
