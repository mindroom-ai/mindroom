"""Tests for MV3 extension manifest, Native Messaging framing/shim, extension hub, and installer."""

from __future__ import annotations

import asyncio
import io
import json
import os
import socket
import stat
import struct
import subprocess
import sys
from contextlib import suppress
from pathlib import Path
from typing import Any

import pytest
from PIL import Image
from typer.testing import CliRunner

from mindroom.cli.desktop import desktop_app
from mindroom.desktop.browser_extension_hub import (
    BrowserExtensionHub,
    ExtensionPeerDisconnectedError,
    ExtensionRPCError,
)
from mindroom.desktop.browser_extension_install import (
    bundled_browser_extension_dir,
    install_browser_extension,
)
from mindroom.desktop.native_host import NativeDesktopHost, NativeHostDependencies, serve_native_stream
from mindroom.desktop.native_messaging_shim import (
    CHUNK_THRESHOLD_BYTES,
    MAX_CONCURRENT_CHUNK_STREAMS,
    MAX_FRAME_BYTES,
    MINDROOM_BROWSER_EXTENSION_ID,
    NATIVE_MESSAGING_HOST_NAME,
    ChunkReassembler,
    compute_extension_id,
    encode_chunked_frames,
    ensure_secure_socket_dir,
    read_frame,
    verify_peer_uid,
    write_frame,
)
from tests.desktop_helpers import runtime_paths


def _frame_json(payload: dict[str, Any]) -> bytes:
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    return struct.pack("<I", len(raw)) + raw


async def _connect_raw_peer(
    socket_path: Path,
    *,
    browser_name: str = "Chrome",
    instance_id: str = "inst-1",
    paused: bool = False,
) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
    reader, writer = await asyncio.open_unix_connection(str(socket_path))
    writer.write(
        _frame_json(
            {
                "t": "hello",
                "browserName": browser_name,
                "userAgent": f"Mozilla/5.0 {browser_name}/135.0.0.0",
                "extensionVersion": "1.0.0",
                "instanceId": instance_id,
                "paused": paused,
            },
        ),
    )
    await writer.drain()
    return reader, writer


async def _wait_until(predicate: Any, *, max_seconds: float = 5.0) -> None:  # noqa: ANN401
    deadline = asyncio.get_running_loop().time() + max_seconds
    while not predicate():
        if asyncio.get_running_loop().time() >= deadline:
            msg = "Condition did not become true before timeout."
            raise AssertionError(msg)
        await asyncio.sleep(0.01)


def test_extension_manifest_key_permissions_and_icons() -> None:
    """Bundled MV3 manifest has least-privilege permissions, deterministic key ID, and valid PNG icons."""
    ext_dir = bundled_browser_extension_dir()
    manifest = json.loads((ext_dir / "manifest.json").read_text(encoding="utf-8"))

    assert manifest["manifest_version"] == 3
    assert manifest["name"] == "MindRoom Browser Control"
    assert manifest["permissions"] == ["debugger", "tabs", "nativeMessaging", "alarms"]
    assert "host_permissions" not in manifest
    assert "content_scripts" not in manifest
    assert "<all_urls>" not in json.dumps(manifest)
    assert manifest["background"] == {"service_worker": "background.js", "type": "module"}

    key = manifest["key"]
    assert isinstance(key, str)
    assert len(MINDROOM_BROWSER_EXTENSION_ID) == 32
    assert compute_extension_id(key) == MINDROOM_BROWSER_EXTENSION_ID

    for size in (16, 32, 48, 128):
        rel_path = manifest["icons"][str(size)]
        assert manifest["action"]["default_icon"][str(size)] == rel_path
        icon_file = ext_dir / rel_path
        assert icon_file.is_file()
        with Image.open(icon_file) as img:
            assert img.format == "PNG"
            assert img.size == (size, size)


def test_framing_chunking_reassembly_bounds_and_stale_eviction() -> None:
    """4-byte LE framing and chunking round-trip >1.5 MiB payloads while enforcing caps and stale eviction."""
    buf = io.BytesIO()
    small = json.dumps({"t": "hello", "ok": True}).encode("utf-8")
    write_frame(buf, small)
    buf.seek(0)
    assert read_frame(buf) == small
    assert read_frame(buf) is None

    oversized = io.BytesIO(struct.pack("<I", MAX_FRAME_BYTES + 1))
    with pytest.raises(ValueError, match="exceeds allowed bounds"):
        read_frame(oversized)

    reassembler = ChunkReassembler(stale_seconds=5.0)
    for size in (600 * 1024, 1_600 * 1024):
        large_msg = {"t": "res", "id": f"r-{size}", "result": {"data": "A" * size}}
        encoded = json.dumps(large_msg, separators=(",", ":")).encode("utf-8")
        chunks = encode_chunked_frames(encoded)
        assert len(chunks) >= 2
        assert all(len(frame) <= CHUNK_THRESHOLD_BYTES for frame in chunks)

        reassembled = None
        for idx, frame in enumerate(chunks):
            result = reassembler.feed(json.loads(frame.decode("utf-8")), now=100.0)
            if idx < len(chunks) - 1:
                assert result is None
            else:
                reassembled = result
        assert reassembled == large_msg

    for stream_idx in range(MAX_CONCURRENT_CHUNK_STREAMS):
        partial = {"t": "chunk", "id": f"s-{stream_idx}", "i": 0, "n": 2, "d": "e30="}
        assert reassembler.feed(partial, now=200.0) is None
    with pytest.raises(ValueError, match="Too many concurrent chunk streams"):
        reassembler.feed({"t": "chunk", "id": "s-overflow", "i": 0, "n": 2, "d": "e30="}, now=200.0)
    assert reassembler.evict_stale(now=210.0) == MAX_CONCURRENT_CHUNK_STREAMS
    assert reassembler.feed({"t": "chunk", "id": "s-fresh", "i": 0, "n": 2, "d": "e30="}, now=210.0) is None


@pytest.mark.asyncio
async def test_uds_security_permissions_symlink_and_active_listener_protection(tmp_path: Path) -> None:
    """Hub enforces 0o700 dir, 0o600 socket, symlink/non-socket refusal, peer UID check, and active-listener safety."""
    sock_a, sock_b = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        assert verify_peer_uid(sock_a) is True
        assert verify_peer_uid(sock_b) is True
    finally:
        sock_a.close()
        sock_b.close()

    real_dir = tmp_path / "real-dir"
    real_dir.mkdir(mode=0o700)
    symlink_dir = tmp_path / "symlink-dir"
    symlink_dir.symlink_to(real_dir)
    with pytest.raises(PermissionError, match="not a symlink"):
        ensure_secure_socket_dir(symlink_dir)

    regular_file = tmp_path / "run" / "not-a-socket.sock"
    regular_file.parent.mkdir(mode=0o700)
    regular_file.write_text("occupied", encoding="utf-8")
    bad_hub = BrowserExtensionHub(socket_path=regular_file)
    with pytest.raises(RuntimeError, match="non-socket"):
        await bad_hub.start()

    sock_path = tmp_path / "secure" / "browser-relay.sock"
    hub1 = BrowserExtensionHub(socket_path=sock_path)
    await hub1.start()
    try:
        assert stat.S_IMODE(os.lstat(sock_path.parent).st_mode) == 0o700
        assert stat.S_IMODE(os.lstat(sock_path).st_mode) == 0o600

        hub2 = BrowserExtensionHub(socket_path=sock_path)
        with pytest.raises(RuntimeError, match="already listening"):
            await hub2.start()
    finally:
        await hub1.stop()
    assert not sock_path.exists()


def test_native_entry_cli_validates_chrome_extension_origin(tmp_path: Path) -> None:
    """native_entry accepts the pinned MindRoom extension origin and rejects unknown origins."""
    src_env = {**os.environ, "PYTHONPATH": str(Path("src").resolve())}

    valid = subprocess.run(
        [sys.executable, "-m", "mindroom.desktop.native_entry", f"chrome-extension://{MINDROOM_BROWSER_EXTENSION_ID}/"],
        input=b"",
        capture_output=True,
        env={**src_env, "MINDROOM_BROWSER_RELAY_SOCKET": str(tmp_path / "absent.sock")},
        timeout=15,
        check=False,
    )
    assert valid.returncode == 0, valid.stderr

    invalid = subprocess.run(
        [sys.executable, "-m", "mindroom.desktop.native_entry", "chrome-extension://aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/"],
        input=b"",
        capture_output=True,
        env=src_env,
        timeout=15,
        check=False,
    )
    assert invalid.returncode != 0


@pytest.mark.asyncio
async def test_native_messaging_shim_chunks_large_payloads_and_reconnects_across_hub_restart(tmp_path: Path) -> None:
    """Shim bridges stdio <-> UDS, chunks >1.5 MiB Host->Ext payloads, reconnects on hub restart, and exits 0 on EOF."""
    src_env = {**os.environ, "PYTHONPATH": str(Path("src").resolve())}
    sock_path = tmp_path / "shim" / "relay.sock"
    hub = BrowserExtensionHub(socket_path=sock_path)
    await hub.start()
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "mindroom.desktop.native_entry",
        "--native-messaging-host",
        "--socket-path",
        str(sock_path),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=src_env,
    )
    assert proc.stdin is not None
    assert proc.stdout is not None
    reassembler = ChunkReassembler()

    async def read_shim_message() -> dict[str, Any]:
        while True:
            header = await asyncio.wait_for(proc.stdout.readexactly(4), timeout=5.0)
            (length,) = struct.unpack("<I", header)
            assert length <= CHUNK_THRESHOLD_BYTES
            raw = await asyncio.wait_for(proc.stdout.readexactly(length), timeout=5.0)
            assembled = reassembler.feed(json.loads(raw.decode("utf-8")))
            if assembled is not None:
                return assembled

    try:
        assert await read_shim_message() == {"t": "relay_status", "connected": True}

        proc.stdin.write(_frame_json({"t": "ping", "ts": 42}))
        await proc.stdin.drain()
        assert await read_shim_message() == {"t": "pong", "ts": 42}

        hello = {
            "t": "hello",
            "browserName": "Brave",
            "userAgent": "Mozilla/5.0 Chrome/135.0.0.0",
            "extensionVersion": "1.0.0",
            "instanceId": "shim-e2e",
            "paused": False,
        }
        proc.stdin.write(_frame_json(hello))
        await proc.stdin.drain()
        await _wait_until(lambda: hub.active_peer is not None)
        peer = hub.active_peer
        assert peer is not None
        assert peer.browser_name == "Brave"

        huge_payload = {"t": "req", "id": "big-1", "method": "echo", "params": {"blob": "X" * (1_600 * 1024)}}
        read_task = asyncio.create_task(read_shim_message())
        await peer.send_message(huge_payload)
        assert await read_task == huge_payload

        await hub.stop()
        assert await read_shim_message() == {"t": "relay_status", "connected": False}

        hub = BrowserExtensionHub(socket_path=sock_path)
        await hub.start()
        assert await read_shim_message() == {"t": "relay_status", "connected": True}

        proc.stdin.close()
        assert await asyncio.wait_for(proc.wait(), timeout=5.0) == 0
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()
        await hub.stop()


@pytest.mark.asyncio
async def test_hub_multi_browser_active_peer_switching_and_failover(tmp_path: Path) -> None:
    """Hub supports multi-browser activatePeer switching, RPC error codes, and automatic disconnect failover."""
    sock_path = tmp_path / "live" / "relay.sock"
    hub = BrowserExtensionHub(socket_path=sock_path)
    status_changes = 0
    hub.add_status_listener(lambda: None)

    def _bump() -> None:
        nonlocal status_changes
        status_changes += 1

    hub.add_status_listener(_bump)
    await hub.start()
    try:
        _r1, w1 = await _connect_raw_peer(sock_path, browser_name="Chrome", instance_id="chrome-1")
        await _wait_until(lambda: hub.active_peer is not None)
        chrome_peer = hub.active_peer
        assert chrome_peer is not None

        r2, w2 = await _connect_raw_peer(sock_path, browser_name="Brave", instance_id="brave-1")
        await _wait_until(lambda: len(hub.peers) == 2)
        assert hub.active_peer is chrome_peer
        assert len(hub.status_summary()["connected_browsers"]) == 2

        w2.write(_frame_json({"t": "event", "method": "extension.activatePeer", "params": []}))
        await w2.drain()
        await _wait_until(lambda: hub.active_peer is not None and hub.active_peer.browser_name == "Brave")
        brave_peer = hub.active_peer
        assert brave_peer is not None

        async def _answer_err() -> None:
            header = await r2.readexactly(4)
            (length,) = struct.unpack("<I", header)
            req = json.loads((await r2.readexactly(length)).decode("utf-8"))
            w2.write(_frame_json({"t": "res", "id": req["id"], "error": {"code": -32001, "message": "No session"}}))
            await w2.drain()

        responder = asyncio.create_task(_answer_err())
        with pytest.raises(ExtensionRPCError) as rpc_err:
            await brave_peer.request("debugger.sendCommand", {"tabId": 1, "method": "Page.enable"})
        await responder
        assert rpc_err.value.code == -32001

        pending_req = asyncio.create_task(brave_peer.request("tabs.list", {}))
        await asyncio.sleep(0.02)
        w2.close()
        await w2.wait_closed()
        with pytest.raises(ExtensionPeerDisconnectedError):
            await pending_req
        await _wait_until(lambda: hub.active_peer is chrome_peer)
        assert status_changes >= 3

        w1.close()
        await w1.wait_closed()
        await _wait_until(lambda: hub.active_peer is None)
        assert hub.status_summary()["state"] == "waiting"
    finally:
        await hub.stop()


@pytest.mark.asyncio
async def test_native_host_pushes_live_status_frames_on_extension_state_changes(tmp_path: Path) -> None:
    """serve_native_stream starts the extension hub and pushes live status frames on connect, pause, and disconnect."""
    live_sock = tmp_path / "host-live" / "relay.sock"
    host = NativeDesktopHost(
        runtime_paths(tmp_path),
        helper_version="1.0.0",
        dependencies=NativeHostDependencies(extension_hub=BrowserExtensionHub(socket_path=live_sock)),
    )
    read_fd, write_fd = os.pipe()
    stdin_stream = os.fdopen(read_fd, "rb", buffering=0)
    pushed_statuses: list[dict[str, Any]] = []
    connected_event = asyncio.Event()
    paused_event = asyncio.Event()
    disconnected_event = asyncio.Event()

    class _StatusSink(io.BytesIO):
        def write(self, data: Any, /) -> int:  # noqa: ANN401
            for line in bytes(data).splitlines():
                record = json.loads(line)
                if record.get("type") == "status":
                    browser = record["status"]["browser"]
                    pushed_statuses.append(browser)
                    if browser["extension"] == "connected" and not browser["extension_peer"]["paused"]:
                        connected_event.set()
                    if browser["extension_peer"]["paused"]:
                        paused_event.set()
                    if connected_event.is_set() and browser["extension"] == "waiting":
                        disconnected_event.set()
            return super().write(data)

    stream_task = asyncio.create_task(
        serve_native_stream(host, input_stream=stdin_stream, output_stream=_StatusSink()),
    )
    try:
        await _wait_until(lambda: host.extension_hub.running and len(pushed_statuses) >= 1)
        assert pushed_statuses[0]["extension"] == "waiting"
        assert pushed_statuses[0]["stable_targeting"] is True

        _peer_r, peer_w = await _connect_raw_peer(live_sock, browser_name="Brave", instance_id="live-1")
        await asyncio.wait_for(connected_event.wait(), timeout=2.0)

        pause_event = {
            "t": "event",
            "method": "extension.stateChanged",
            "params": [{"paused": True, "attachedTabIds": []}],
        }
        peer_w.write(_frame_json(pause_event))
        await peer_w.drain()
        await asyncio.wait_for(paused_event.wait(), timeout=2.0)

        peer_w.close()
        await peer_w.wait_closed()
        await asyncio.wait_for(disconnected_event.wait(), timeout=2.0)
    finally:
        os.close(write_fd)
        with suppress(Exception):
            await asyncio.wait_for(stream_task, timeout=5.0)
        stdin_stream.close()
        await host.extension_hub.stop()


def test_installer_atomic_sync_manifests_and_cli_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Installer atomically syncs extension files, registers pinned manifests per OS browser, and updates paths."""
    mac_home = tmp_path / "mac-home"
    for rel in (
        ("Library", "Application Support", "BraveSoftware", "Brave-Browser"),
        ("Library", "Application Support", "Google", "Chrome"),
        ("Library", "Application Support", "Arc", "User Data"),
    ):
        mac_home.joinpath(*rel).mkdir(parents=True)

    first_host = tmp_path / "MindRoom Desktop Helper v1"
    first_host.write_text("#!/bin/sh\n", encoding="utf-8")
    res1 = install_browser_extension(home=mac_home, platform="darwin", host_executable=first_host)
    assert res1.extension_id == MINDROOM_BROWSER_EXTENSION_ID
    assert (res1.extension_dir / "manifest.json").is_file()
    assert (res1.extension_dir / "background.js").is_file()
    assert {m.browser_name for m in res1.manifests} == {"Arc", "Brave", "Chrome"}

    for item in res1.manifests:
        data = json.loads(item.manifest_path.read_text(encoding="utf-8"))
        assert data["name"] == NATIVE_MESSAGING_HOST_NAME
        assert data["path"] == str(first_host.resolve())
        assert data["type"] == "stdio"
        assert data["allowed_origins"] == [f"chrome-extension://{MINDROOM_BROWSER_EXTENSION_ID}/"]

    (res1.extension_dir / "stale-file.txt").write_text("stale", encoding="utf-8")
    second_host = tmp_path / "MindRoom Desktop Helper v2"
    second_host.write_text("#!/bin/sh\n", encoding="utf-8")
    res2 = install_browser_extension(home=mac_home, platform="darwin", host_executable=second_host)
    assert not (res2.extension_dir / "stale-file.txt").exists()
    assert (res2.extension_dir / "manifest.json").is_file()
    for item in res2.manifests:
        assert json.loads(item.manifest_path.read_text(encoding="utf-8"))["path"] == str(second_host.resolve())

    linux_home = tmp_path / "linux-home"
    (linux_home / ".config" / "chromium").mkdir(parents=True)
    (linux_home / ".config" / "vivaldi").mkdir(parents=True)
    monkeypatch.setattr(Path, "home", lambda: linux_home)
    monkeypatch.setattr(sys, "platform", "linux")

    runner = CliRunner()
    cli_result = runner.invoke(desktop_app, ["install-browser-extension"])
    assert cli_result.exit_code == 0, cli_result.output
    assert MINDROOM_BROWSER_EXTENSION_ID in cli_result.output
    assert "Chromium" in cli_result.output
    assert "Vivaldi" in cli_result.output
    wrapper = linux_home / ".local" / "share" / "mindroom" / "mindroom-browser-host"
    assert wrapper.is_file()
    assert os.access(wrapper, os.X_OK)
    manifest = json.loads(
        (linux_home / ".config" / "chromium" / "NativeMessagingHosts" / f"{NATIVE_MESSAGING_HOST_NAME}.json").read_text(
            encoding="utf-8",
        ),
    )
    assert manifest["path"] == str(wrapper)
    assert manifest["allowed_origins"] == [f"chrome-extension://{MINDROOM_BROWSER_EXTENSION_ID}/"]
