"""Real-Chromium simulated Chrome MV3 extension adapter and E2E test harness."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import struct
import tempfile
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any

import aiohttp
import pytest

from mindroom.browser.page_snapshot import give_chromium_a_short_tmpdir
from mindroom.desktop.browser_extension_hub import BrowserExtensionHub
from mindroom.desktop.local_browser import _LocalPlaywrightDesktopBrowser
from mindroom.desktop.local_browser_runtime import _resolve_local_chromium_executable
from mindroom.desktop.native_messaging_framing import (
    _CHUNK_THRESHOLD_BYTES,
    ChunkReassembler,
    encode_chunked_frames,
)
from tests.test_desktop_local_browser import _chromium_keychain_args, _stop_cdp_chromium, _wait_for_cdp_port

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable

    from mindroom.desktop.filesystem import DesktopFilesystem


def find_chromium_binary() -> str | None:
    """Find the Chromium binary used by the extension relay harness."""
    if (explicit := os.environ.get("MINDROOM_TEST_BROWSER_EXECUTABLE")) and Path(explicit).is_file():
        return explicit
    for name in ("chromium", "chromium-browser", "google-chrome", "google-chrome-stable"):
        if found := shutil.which(name):
            return found
    resolved = _resolve_local_chromium_executable(None)
    return str(resolved) if resolved is not None else None


async def wait_for_condition(predicate: Callable[[], bool], *, max_seconds: float = 5.0) -> None:
    """Poll ``predicate`` until True or fail after ``max_seconds``."""
    deadline = asyncio.get_running_loop().time() + max_seconds
    while not predicate():
        if asyncio.get_running_loop().time() >= deadline:
            msg = "Condition did not become true before timeout."
            raise AssertionError(msg)
        await asyncio.sleep(0.02)


async def launch_headless_chromium(
    tmp_path: Path,
    *,
    initial_url: str = "about:blank",
    extra_args: tuple[str, ...] = (),
) -> tuple[asyncio.subprocess.Process, int]:
    """Launch a real headless Chromium process with CDP enabled on an ephemeral loopback port."""
    chromium = find_chromium_binary()
    if chromium is None:
        pytest.skip("Chromium binary required for real extension CDP relay E2E tests")
    profile = tmp_path / "chromium-profile"
    profile.mkdir(parents=True, exist_ok=True)
    stderr_path = tmp_path / "chromium-stderr.log"
    launch_kwargs: dict[str, Any] = {}
    give_chromium_a_short_tmpdir(launch_kwargs)
    with stderr_path.open("wb") as stderr_file:
        proc = await asyncio.create_subprocess_exec(
            chromium,
            "--remote-debugging-port=0",
            "--headless=new",
            "--no-sandbox",
            "--disable-gpu",
            "--site-per-process",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-background-networking",
            "--disable-extensions",
            "--disable-sync",
            "--disable-dev-shm-usage",
            *_chromium_keychain_args(),
            *extra_args,
            f"--user-data-dir={profile}",
            initial_url,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=stderr_file,
            env=launch_kwargs.get("env"),
        )
    return proc, await _wait_for_cdp_port(proc, profile, stderr_path)


class SimulatedChromeExtension:
    """Chrome MV3 extension adapter: real Chromium CDP on one side, real Native Messaging UDS on the other."""

    def __init__(
        self,
        cdp_port: int,
        socket_path: Path,
        *,
        browser_name: str = "Chrome",
        instance_id: str = "sim-ext-1",
        extension_version: str = "1.3.1",
    ) -> None:
        self._cdp_port, self._socket_path = cdp_port, socket_path
        self._browser_name, self._instance_id = browser_name, instance_id
        self._extension_version = extension_version
        self._http: aiohttp.ClientSession | None = None
        self._cdp_ws: aiohttp.ClientWebSocketResponse | None = None
        self._uds_reader: asyncio.StreamReader | None = None
        self._uds_writer: asyncio.StreamWriter | None = None
        self._uds_write_lock, self._cdp_id = asyncio.Lock(), 0
        self._cdp_pending: dict[int, asyncio.Future[dict[str, Any]]] = {}
        self._cdp_req_hooks: dict[int, Callable[[dict[str, Any] | None, dict[str, Any] | None], None]] = {}
        self._uds_outbox: list[dict[str, Any]] = []
        self._uds_drain_task: asyncio.Task[None] | None = None
        self._tasks: list[asyncio.Task[None]] = []

        self._next_tab_id, self._user_agent = 1, "Mozilla/5.0 Chrome/135.0.0.0"
        self._target_to_tab: dict[str, int] = {}
        self._tab_to_target: dict[int, str] = {}
        self._target_infos: dict[str, dict[str, Any]] = {}
        self._tab_to_cdp_sid: dict[int, str] = {}
        self._cdp_sid_to_tab: dict[str, int] = {}
        self._child_sid_to_tab: dict[str, int] = {}
        self._agent_created_tabs: set[int] = set()
        self._user_kept_tabs: set[int] = set()
        self._window_group_ids: dict[int, int] = {}
        self._tab_groups: dict[int, dict[str, Any]] = {}
        self._tab_group_of: dict[int, int] = {}
        self._next_group_id = 100

        self.attach_calls = self.detach_all_calls = self.chunked_frames_sent = self.child_commands_routed = 0
        self.list_tabs_calls = 0
        self.detach_all_close_flags: list[bool] = []
        self.child_sessions_seen: set[str] = set()

    @property
    def attached_tab_ids(self) -> set[int]:
        """Return currently debugger-attached tab IDs."""
        return set(self._tab_to_cdp_sid)

    @property
    def user_kept_tab_ids(self) -> set[int]:
        """Return tab IDs promoted to user-kept ownership."""
        return set(self._user_kept_tabs)

    @property
    def tab_groups(self) -> dict[int, dict[str, Any]]:
        """Return simulated Chrome tab groups keyed by groupId."""
        return {gid: dict(info) for gid, info in self._tab_groups.items()}

    def tab_group_id(self, tab_id: int) -> int:
        """Return the simulated groupId for ``tab_id`` or ``-1`` if ungrouped."""
        return self._tab_group_of.get(tab_id, -1)

    def _chrome_tab_groups_query(self, *, window_id: int, title: str) -> list[dict[str, Any]]:
        return [dict(g) for g in self._tab_groups.values() if g["windowId"] == window_id and g["title"] == title]

    def _chrome_tab_groups_update(self, group_id: int, *, title: str, color: str) -> None:
        self._tab_groups[group_id].update({"title": title, "color": color})

    def _chrome_tabs_group(self, tab_ids: list[int], *, group_id: int | None = None, window_id: int = 1) -> int:
        if group_id is None:
            group_id = self._next_group_id
            self._next_group_id += 1
            self._tab_groups[group_id] = {"id": group_id, "windowId": window_id, "title": "", "color": "grey"}
        elif group_id not in self._tab_groups:
            msg = f"No group with id: {group_id}"
            raise RuntimeError(msg)
        for tab_id in tab_ids:
            self._tab_group_of[tab_id] = group_id
        return group_id

    def _chrome_tabs_ungroup(self, tab_id: int) -> None:
        old_group = self._tab_group_of.pop(tab_id, None)
        if old_group is not None and old_group not in self._tab_group_of.values():
            self._on_tab_group_removed(old_group)

    def _on_tab_group_removed(self, group_id: int) -> None:
        self._tab_groups.pop(group_id, None)
        for tid, gid in list(self._tab_group_of.items()):
            if gid == group_id:
                self._tab_group_of.pop(tid, None)
        for win_id, gid in list(self._window_group_ids.items()):
            if gid == group_id:
                self._window_group_ids.pop(win_id, None)

    def simulate_tab_updated(self, tab_id: int, *, group_id: int, window_id: int = 1) -> None:
        """Simulate ``chrome.tabs.onUpdated`` with ``changeInfo.groupId`` (e.g. dragging a tab out of a group)."""
        known_group = self._window_group_ids.get(window_id)
        if group_id == -1:
            self._chrome_tabs_ungroup(tab_id)
        else:
            self._tab_group_of[tab_id] = group_id
        if tab_id in self._agent_created_tabs and known_group not in {None, -1, group_id}:
            self._agent_created_tabs.discard(tab_id)
            self._user_kept_tabs.add(tab_id)

    def _keep_tab(self, tab_id: int) -> None:
        was_agent = tab_id in self._agent_created_tabs
        self._agent_created_tabs.discard(tab_id)
        self._user_kept_tabs.add(tab_id)
        if was_agent:
            self._chrome_tabs_ungroup(tab_id)

    async def start(self) -> None:
        """Connect to real Chromium CDP and our Native Messaging UDS hub."""
        self._http = aiohttp.ClientSession()
        async with self._http.get(f"http://127.0.0.1:{self._cdp_port}/json/version") as resp:
            version = await resp.json()
        self._user_agent = str(version.get("User-Agent") or self._user_agent)
        self._cdp_ws = await self._http.ws_connect(version["webSocketDebuggerUrl"], max_msg_size=64 * 1024 * 1024)
        self._tasks.append(asyncio.create_task(self._cdp_read_loop(), name="sim_ext_cdp_read"))
        await self._cdp_send("Target.setDiscoverTargets", {"discover": True})
        for info in (await self._cdp_send("Target.getTargets", {})).get("targetInfos", []):
            self._record_target(info)
        await self.connect_uds()

    async def create_unattached_tab(self, url: str) -> int:
        """Open a pre-existing tab in Chromium without attaching any debugger."""
        created = await self._cdp_send("Target.createTarget", {"url": url})
        tab_id = self._record_target({"targetId": str(created["targetId"]), "type": "page", "url": url})
        assert tab_id is not None
        return tab_id

    async def connect_uds(self) -> None:
        """Connect to the BrowserExtensionHub Unix socket and send hello."""
        self._uds_reader, self._uds_writer = await asyncio.open_unix_connection(str(self._socket_path))
        self._tasks.append(asyncio.create_task(self._uds_read_loop(), name="sim_ext_uds_read"))
        await self._uds_send(
            {
                "t": "hello",
                "browserName": self._browser_name,
                "userAgent": self._user_agent,
                "extensionVersion": self._extension_version,
                "instanceId": self._instance_id,
                "paused": False,
            },
        )

    async def activate_peer(self) -> None:
        """Emit ``extension.activatePeer`` (simulating clicking 'Use This Browser' in the popup)."""
        await self._uds_send({"t": "event", "method": "extension.activatePeer", "params": []})

    async def disconnect_uds(self) -> None:
        """Disconnect only the Unix socket side (simulating extension/shim disconnect)."""
        writer, self._uds_writer, self._uds_reader = self._uds_writer, None, None
        if writer is not None:
            writer.close()
            with suppress(Exception):
                await writer.wait_closed()

    async def stop(self) -> None:
        """Close all UDS and Chromium CDP handles cleanly."""
        await self.disconnect_uds()
        if self._uds_drain_task is not None:
            self._tasks.append(self._uds_drain_task)
            self._uds_drain_task = None
        for task in self._tasks:
            task.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()
        if self._cdp_ws is not None and not self._cdp_ws.closed:
            await self._cdp_ws.close()
        if self._http is not None:
            await self._http.close()

    def _record_target(self, info: dict[str, Any]) -> int | None:
        if info.get("type") != "page":
            return None
        target_id = str(info["targetId"])
        self._target_infos[target_id] = dict(info)
        if target_id not in self._target_to_tab:
            tab_id = self._next_tab_id
            self._next_tab_id += 1
            self._target_to_tab[target_id] = tab_id
            self._tab_to_target[tab_id] = target_id
        return self._target_to_tab[target_id]

    async def _cdp_send(
        self,
        method: str,
        params: dict[str, Any],
        *,
        session_id: str | None = None,
        on_done: Callable[[dict[str, Any] | None, dict[str, Any] | None], None] | None = None,
    ) -> dict[str, Any]:
        assert self._cdp_ws is not None
        self._cdp_id += 1
        msg_id = self._cdp_id
        fut: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        self._cdp_pending[msg_id] = fut
        if on_done is not None:
            self._cdp_req_hooks[msg_id] = on_done
        req: dict[str, Any] = {"id": msg_id, "method": method, "params": params}
        if session_id is not None:
            req["sessionId"] = session_id
        await self._cdp_ws.send_str(json.dumps(req, separators=(",", ":")))
        return await asyncio.wait_for(fut, timeout=20.0)

    async def _cdp_read_loop(self) -> None:
        assert self._cdp_ws is not None
        async for msg in self._cdp_ws:
            if msg.type != aiohttp.WSMsgType.TEXT:
                continue
            data = json.loads(msg.data)
            if "id" in data:
                hook = self._cdp_req_hooks.pop(data["id"], None)
                fut = self._cdp_pending.pop(data["id"], None)
                if "error" in data:
                    if hook is not None:
                        hook(None, data["error"])
                    if fut is not None and not fut.done():
                        fut.set_exception(RuntimeError(json.dumps(data["error"])))
                else:
                    res = data.get("result", {})
                    if hook is not None:
                        hook(res, None)
                    if fut is not None and not fut.done():
                        fut.set_result(res)
                continue
            await self._handle_cdp_event(data)

    async def _handle_root_cdp_event(self, method: str, params: dict[str, Any]) -> None:
        if method in {"Target.targetCreated", "Target.targetInfoChanged"} and isinstance(
            info := params.get("targetInfo"),
            dict,
        ):
            self._record_target(info)
        elif method == "Target.targetDestroyed" and isinstance(tid := params.get("targetId"), str):
            tab_id = self._target_to_tab.pop(tid, None)
            self._target_infos.pop(tid, None)
            if tab_id is not None:
                self._tab_to_target.pop(tab_id, None)
                self._agent_created_tabs.discard(tab_id)
                self._user_kept_tabs.discard(tab_id)
                self._chrome_tabs_ungroup(tab_id)
                if (cdp_sid := self._tab_to_cdp_sid.pop(tab_id, None)) is not None:
                    self._cdp_sid_to_tab.pop(cdp_sid, None)
                self._enqueue_uds({"t": "event", "method": "chrome.tabs.onRemoved", "params": [tab_id]})

    async def _handle_cdp_event(self, event: dict[str, Any]) -> None:
        method, params, session_id = str(event.get("method", "")), event.get("params") or {}, event.get("sessionId")
        if session_id is None:
            await self._handle_root_cdp_event(method, params)
            return
        tab_id = self._cdp_sid_to_tab.get(session_id)
        is_child = False
        if tab_id is None:
            tab_id = self._child_sid_to_tab.get(session_id)
            is_child = tab_id is not None
        if tab_id is None:
            return
        if method == "Target.attachedToTarget" and isinstance(child_sid := params.get("sessionId"), str):
            self._child_sid_to_tab[child_sid] = tab_id
            self.child_sessions_seen.add(child_sid)
        elif method == "Target.detachedFromTarget" and isinstance(child_sid := params.get("sessionId"), str):
            self._child_sid_to_tab.pop(child_sid, None)
        source: dict[str, Any] = {"tabId": tab_id, "sessionId": session_id} if is_child else {"tabId": tab_id}
        self._enqueue_uds({"t": "event", "method": "chrome.debugger.onEvent", "params": [source, method, params]})

    def _enqueue_uds(self, payload: dict[str, Any]) -> None:
        self._uds_outbox.append(payload)
        if self._uds_drain_task is None or self._uds_drain_task.done():
            self._uds_drain_task = asyncio.create_task(self._drain_uds_outbox(), name="sim_ext_uds_drain")

    async def _drain_uds_outbox(self) -> None:
        while self._uds_outbox:
            payload = self._uds_outbox.pop(0)
            writer = self._uds_writer
            if writer is None or writer.is_closing():
                continue
            frames = encode_chunked_frames(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
            if len(frames) > 1:
                self.chunked_frames_sent += len(frames)
            async with self._uds_write_lock:
                if self._uds_writer is writer and not writer.is_closing():
                    for frame in frames:
                        assert len(frame) <= _CHUNK_THRESHOLD_BYTES
                        writer.write(struct.pack("<I", len(frame)) + frame)
                    await writer.drain()

    async def _uds_send(self, payload: dict[str, Any]) -> None:
        self._enqueue_uds(payload)
        if self._uds_drain_task is not None:
            await self._uds_drain_task

    async def _uds_read_loop(self) -> None:
        reader = self._uds_reader
        if reader is None:
            return
        reassembler = ChunkReassembler()
        try:
            while True:
                (length,) = struct.unpack("<I", await reader.readexactly(4))
                msg = reassembler.feed(json.loads((await reader.readexactly(length)).decode("utf-8")))
                if msg is not None and msg.get("t") == "req":
                    asyncio.create_task(self._handle_rpc(msg))  # noqa: RUF006
        except (asyncio.IncompleteReadError, asyncio.CancelledError, OSError):
            pass

    async def _attach_tab_cdp(self, tab_id: int) -> dict[str, Any]:
        target_id = self._tab_to_target[tab_id]
        if tab_id not in self._tab_to_cdp_sid:
            self.attach_calls += 1
            res = await self._cdp_send("Target.attachToTarget", {"targetId": target_id, "flatten": True})
            cdp_sid = str(res["sessionId"])
            self._tab_to_cdp_sid[tab_id] = cdp_sid
            self._cdp_sid_to_tab[cdp_sid] = tab_id
        info = await self._cdp_send("Target.getTargetInfo", {"targetId": target_id})
        return dict(info.get("targetInfo") or self._target_infos.get(target_id, {}))

    async def trigger_user_attach_tab(self, tab_id: int, *, include_ownership: bool = False) -> None:
        """Simulate the user clicking 'Attach Active Tab' in the extension popup."""
        payload = {"tabId": tab_id, "targetInfo": await self._attach_tab_cdp(tab_id)}
        if include_ownership:
            payload["agentCreated"] = tab_id in self._agent_created_tabs
        await self._uds_send({"t": "event", "method": "extension.userAttachTab", "params": [payload]})

    async def trigger_user_detach_tab(self, tab_id: int) -> None:
        """Release a debugger attachment without closing the tab or the relay."""
        await self._rpc_detach_tab(tab_id)
        await self._uds_send(
            {"t": "event", "method": "chrome.debugger.onDetach", "params": [{"tabId": tab_id}, "canceled_by_user"]},
        )

    async def pause(self) -> None:
        """Simulate Pause, which detaches debuggers without giving up ownership."""
        for tab_id in self.attached_tab_ids:
            await self.trigger_user_detach_tab(tab_id)
        await self._uds_send(
            {"t": "event", "method": "extension.stateChanged", "params": [{"paused": True, "attachedTabIds": []}]},
        )

    async def attach_agent_popup(
        self,
        opener_tab_id: int,
        url: str,
        *,
        before_announce: Callable[[], Awaitable[None]] | None = None,
    ) -> int:
        """Report a real popup using the extension's v1.2 ownership metadata."""
        assert opener_tab_id in self._agent_created_tabs
        opener_id = self._tab_to_target[opener_tab_id]

        def popup_tabs() -> list[int]:
            return [
                self._target_to_tab[target_id]
                for target_id, info in self._target_infos.items()
                if info.get("openerId") == opener_id and info.get("url") == url
            ]

        await wait_for_condition(lambda: bool(popup_tabs()))
        [tab_id] = popup_tabs()
        self._agent_created_tabs.add(tab_id)
        payload = {
            "tabId": tab_id,
            "openerTabId": opener_tab_id,
            "targetInfo": await self._attach_tab_cdp(tab_id),
            "agentCreated": True,
        }
        if before_announce is not None:
            await before_announce()
        await self._uds_send({"t": "event", "method": "chrome.tabs.onPopupAttached", "params": [payload]})
        return tab_id

    async def navigate_as_user(self, tab_id: int, url: str) -> None:
        """Navigate directly in Chromium without announcing the tab to the relay."""
        await self._attach_tab_cdp(tab_id)
        result = await self._cdp_send("Page.navigate", {"url": url}, session_id=self._tab_to_cdp_sid[tab_id])
        assert "errorText" not in result, result

    async def _handle_rpc(self, msg: dict[str, Any]) -> None:
        req_id, method, params = msg["id"], msg["method"], msg.get("params") or {}
        if method == "debugger.sendCommand":
            await self._handle_send_command_rpc(req_id, params)
            return
        try:
            result = await self._dispatch_rpc(method, params)
            self._enqueue_uds({"t": "res", "id": req_id, "result": result})
        except Exception as exc:
            err_obj: dict[str, Any] = {"code": -32000, "message": str(exc)}
            with suppress(json.JSONDecodeError):
                parsed = json.loads(str(exc))
                if isinstance(parsed, dict) and isinstance(parsed.get("code"), int):
                    err_obj = parsed
            self._enqueue_uds({"t": "res", "id": req_id, "error": err_obj})

    async def _handle_send_command_rpc(self, req_id: str, params: dict[str, Any]) -> None:
        child_sid = params.get("sessionId")
        target_sid: str | None
        if isinstance(child_sid, str) and child_sid:
            self.child_commands_routed += 1
            target_sid = child_sid
        else:
            target_sid = self._tab_to_cdp_sid.get(int(params["tabId"]))
            if target_sid is None:
                self._enqueue_uds(
                    {"t": "res", "id": req_id, "error": {"code": -32001, "message": "Session with given id not found"}},
                )
                return

        def _on_done(res: dict[str, Any] | None, err: dict[str, Any] | None) -> None:
            if err is not None:
                self._enqueue_uds({"t": "res", "id": req_id, "error": err})
            else:
                self._enqueue_uds({"t": "res", "id": req_id, "result": res or {}})

        with suppress(Exception):
            await self._cdp_send(params["method"], params.get("params") or {}, session_id=target_sid, on_done=_on_done)

    async def _rpc_tabs_list(self, _params: dict[str, Any]) -> list[dict[str, Any]]:
        self.list_tabs_calls += 1
        targets = (await self._cdp_send("Target.getTargets", {})).get("targetInfos", [])
        out: list[dict[str, Any]] = []
        for info in targets:
            if (tab_id := self._record_target(info)) is None:
                continue
            url = str(info.get("url") or "")
            out.append(
                {
                    "tabId": tab_id,
                    "windowId": 1,
                    "active": len(out) == 0,
                    "url": url,
                    "title": str(info.get("title") or ""),
                    "attachable": url == "about:blank" or url.startswith(("http://", "https://", "file://")),
                    "attached": tab_id in self._tab_to_cdp_sid,
                    "agentCreated": tab_id in self._agent_created_tabs,
                },
            )
        return out

    def _group_agent_tab(self, tab_id: int, window_id: int = 1) -> None:
        group_id = self._window_group_ids.get(window_id)
        if group_id is None and (matches := self._chrome_tab_groups_query(window_id=window_id, title="MindRoom")):
            group_id = int(matches[0]["id"])
            self._window_group_ids[window_id] = group_id
        if group_id is not None:
            try:
                self._chrome_tabs_group([tab_id], group_id=group_id, window_id=window_id)
            except RuntimeError:
                self._window_group_ids.pop(window_id, None)
            else:
                return
        created_gid = self._chrome_tabs_group([tab_id], window_id=window_id)
        self._window_group_ids[window_id] = created_gid
        self._chrome_tab_groups_update(created_gid, title="MindRoom", color="blue")

    async def _rpc_tabs_create(self, params: dict[str, Any]) -> dict[str, Any]:
        url = params.get("url") or "about:blank"
        created = await self._cdp_send("Target.createTarget", {"url": url})
        tab_id = self._record_target({"targetId": str(created["targetId"]), "type": "page", "url": url})
        assert tab_id is not None
        self._agent_created_tabs.add(tab_id)
        self._user_kept_tabs.discard(tab_id)
        self._group_agent_tab(tab_id, window_id=1)
        return {
            "tabId": tab_id,
            "windowId": 1,
            "targetInfo": await self._attach_tab_cdp(tab_id),
            "agentCreated": tab_id in self._agent_created_tabs,
        }

    async def _rpc_detach_tab(self, tab_id: int) -> None:
        if (cdp_sid := self._tab_to_cdp_sid.pop(tab_id, None)) is not None:
            self._cdp_sid_to_tab.pop(cdp_sid, None)
            with suppress(Exception):
                await self._cdp_send("Target.detachFromTarget", {"sessionId": cdp_sid})

    async def _rpc_detach_all(self, params: dict[str, Any]) -> dict[str, Any]:
        close_agent_tabs = params.get("closeAgentTabs") is True
        self.detach_all_calls += 1
        self.detach_all_close_flags.append(close_agent_tabs)
        for tab_id in list(self._tab_to_cdp_sid):
            await self._rpc_detach_tab(tab_id)
        removed_tab_ids = []
        if close_agent_tabs:
            for tab_id in self._agent_created_tabs.copy() - self._user_kept_tabs:
                try:
                    await self._dispatch_tab_rpc("tabs.remove", tab_id)
                except RuntimeError as exc:
                    if str(exc) != f"No tab with id: {tab_id}.":
                        continue
                self._agent_created_tabs.discard(tab_id)
                self._chrome_tabs_ungroup(tab_id)
                removed_tab_ids.append(tab_id)
        return {"removedTabIds": removed_tab_ids}

    async def _dispatch_rpc(self, method: str, params: dict[str, Any]) -> Any:  # noqa: ANN401
        if method == "tabs.list":
            return await self._rpc_tabs_list(params)
        if method == "tabs.create":
            return await self._rpc_tabs_create(params)
        if method == "tabs.detachAll":
            return await self._rpc_detach_all(params)
        tab_id = int(params["tabId"])
        result = await self._dispatch_tab_rpc(method, tab_id)
        if method == "tabs.detach" and params.get("closeAgentTab") is True and tab_id in self._agent_created_tabs:
            await self._dispatch_tab_rpc("tabs.remove", tab_id)
            self._agent_created_tabs.discard(tab_id)
            self._chrome_tabs_ungroup(tab_id)
            return {"removedTabIds": [tab_id]}
        return result

    async def _dispatch_tab_rpc(self, method: str, tab_id: int) -> dict[str, Any]:
        if method == "tabs.attach":
            return {
                "tabId": tab_id,
                "targetInfo": await self._attach_tab_cdp(tab_id),
                "agentCreated": tab_id in self._agent_created_tabs,
            }
        if method == "tabs.detach":
            await self._rpc_detach_tab(tab_id)
            return {}
        if method == "tabs.keep":
            self._keep_tab(tab_id)
            return {}
        target_id = self._tab_to_target.get(tab_id)
        if method == "tabs.remove":
            if target_id is None:
                msg = f"No tab with id: {tab_id}."
                raise RuntimeError(msg)
            result = await self._cdp_send("Target.closeTarget", {"targetId": target_id})
            if result.get("success") is not True:
                msg = "Chromium refused to close the tab."
                raise RuntimeError(msg)
            return {}
        if method == "tabs.activate" and target_id is not None:
            await self._cdp_send("Target.activateTarget", {"targetId": target_id})
            return {}
        if method == "tabs.getWindow" and target_id is not None:
            return await self._cdp_send("Browser.getWindowForTarget", {"targetId": target_id})
        msg = f"Unsupported RPC {method}"
        raise RuntimeError(msg)


async def start_fixture_http_server(pages: dict[str, str]) -> tuple[aiohttp.web.AppRunner, int]:
    """Start a lightweight loopback aiohttp fixture server."""
    app = aiohttp.web.Application()

    async def _serve(req: aiohttp.web.Request) -> aiohttp.web.Response:
        body = pages.get(req.path, "<h1>Not Found</h1>")
        return aiohttp.web.Response(text=body, status=200 if req.path in pages else 404, content_type="text/html")

    app.router.add_get("/{tail:.*}", _serve)
    runner = aiohttp.web.AppRunner(app, access_log=None)
    await runner.setup()
    await aiohttp.web.TCPSite(runner, "127.0.0.1", 0).start()
    return runner, int(runner.addresses[0][1])


@asynccontextmanager
async def extension_e2e_harness(
    tmp_path: Path,
    *,
    initial_url: str = "about:blank",
    allow_private_networks: bool = True,
    filesystem: DesktopFilesystem | None = None,
    scoped_cleanup: bool = False,
    extra_chromium_args: tuple[str, ...] = (),
    extension_version: str = "1.3.1",
) -> AsyncIterator[tuple[BrowserExtensionHub, SimulatedChromeExtension, _LocalPlaywrightDesktopBrowser]]:
    """Run real headless Chromium + SimulatedChromeExtension + BrowserExtensionHub + LocalPlaywrightDesktopBrowser."""
    proc, cdp_port = await launch_headless_chromium(tmp_path, initial_url=initial_url, extra_args=extra_chromium_args)
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="mr-ext-") as sock_dir:
        sock_path = Path(sock_dir) / "relay.sock"
        hub = BrowserExtensionHub(socket_path=sock_path)
        sim = SimulatedChromeExtension(cdp_port, sock_path, extension_version=extension_version)
        provider = _LocalPlaywrightDesktopBrowser(
            mode="extension",
            output_dir=tmp_path / "out",
            allow_private_networks=allow_private_networks,
            allow_loopback=allow_private_networks,
            filesystem=filesystem,
            extension_hub=hub,
            scoped_extension_cleanup=scoped_cleanup,
        )
        try:
            await hub.start()
            await sim.start()
            await wait_for_condition(lambda: hub.active_peer is not None)
            yield hub, sim, provider
        finally:
            await provider.close()
            await sim.stop()
            await hub.stop()
            await _stop_cdp_chromium(proc)
