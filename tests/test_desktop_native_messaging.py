"""Tests for MV3 extension manifest, Native Messaging framing/shim, extension hub, and installer."""

from __future__ import annotations

import asyncio
import io
import json
import os
import shutil
import socket
import stat
import struct
import subprocess
import sys
import tempfile
import threading
from contextlib import AsyncExitStack, suppress
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4
from zipfile import ZipFile

import pytest
from PIL import Image
from typer.testing import CliRunner

from mindroom.cli.desktop import desktop_app
from mindroom.desktop import browser_extension_install, native_entry, native_messaging_framing, native_messaging_shim
from mindroom.desktop.bridge_session import start_desktop_bridge_session
from mindroom.desktop.browser_extension_hub import (
    BrowserExtensionHub,
    ExtensionRPCError,
    _ExtensionPeerDisconnectedError,
)
from mindroom.desktop.browser_extension_install import (
    _build_chrome_web_store_zip,
    _build_native_messaging_manifest,
    _bundled_browser_extension_dir,
    _default_user_extension_dir,
    _sync_browser_extension_dir,
    bundled_browser_extension_version,
    install_browser_extension,
    is_extension_version_outdated,
)
from mindroom.desktop.native_config import NativeBrowserConfig, NativeCaptureConfig, NativeDesktopConfig
from mindroom.desktop.native_host import _NativeDesktopHost, _NativeHostDependencies, _serve_native_stream
from mindroom.desktop.native_messaging_framing import (
    _CHUNK_THRESHOLD_BYTES,
    _MAX_CONCURRENT_CHUNK_STREAMS,
    MAX_FRAME_BYTES,
    MINDROOM_BROWSER_EXTENSION_ID,
    MINDROOM_CHROME_WEB_STORE_URL,
    NATIVE_MESSAGING_HOST_NAME,
    ChunkReassembler,
    _allowed_browser_extension_ids,
    allowed_browser_extension_origins,
    compute_extension_id,
    encode_chunked_frames,
    ensure_secure_socket_dir,
    read_frame,
    verify_peer_uid,
    write_frame,
)
from mindroom.matrix.device_identity import PinnedMatrixDevice
from tests.desktop_helpers import SAVED_SESSION, FakeMatrixOwner, offline_session_deps, runtime_paths

if TYPE_CHECKING:
    from collections.abc import Iterator

    from mindroom.desktop.browser_extension_hub import ExtensionPeer


@pytest.fixture
def short_sock_dir() -> Iterator[Path]:
    """Yield a short /tmp directory so AF_UNIX socket paths stay well under the 104-byte OS limit."""
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="mr-nm-") as directory:
        yield Path(directory)


def _frame_json(payload: dict[str, Any]) -> bytes:
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    return struct.pack("<I", len(raw)) + raw


async def _connect_raw_peer(
    socket_path: Path,
    *,
    browser_name: str = "Chrome",
    instance_id: str = "inst-1",
    paused: bool = False,
    extension_version: str = "1.0.0",
) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
    reader, writer = await asyncio.open_unix_connection(str(socket_path))
    hello = {
        "t": "hello",
        "browserName": browser_name,
        "userAgent": f"Mozilla/5.0 {browser_name}/135.0.0.0",
        "extensionVersion": extension_version,
        "instanceId": instance_id,
        "paused": paused,
    }
    writer.write(_frame_json(hello))
    await writer.drain()
    return reader, writer


async def _read_shim_message(
    stdout: asyncio.StreamReader,
    reassembler: ChunkReassembler | None = None,
) -> dict[str, Any]:
    reassembler = reassembler or ChunkReassembler()
    while True:
        header = await asyncio.wait_for(stdout.readexactly(4), timeout=5.0)
        (length,) = struct.unpack("<I", header)
        assert length <= _CHUNK_THRESHOLD_BYTES
        raw = await asyncio.wait_for(stdout.readexactly(length), timeout=5.0)
        if (assembled := reassembler.feed(json.loads(raw.decode("utf-8")))) is not None:
            return assembled


async def _answer_rpc_error(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    while (req := await _read_shim_message(reader))["t"] == "hub_info":
        pass
    assert req["t"] == "req"
    writer.write(_frame_json({"t": "res", "id": req["id"], "error": {"code": -32001, "message": "No session"}}))
    await writer.drain()


async def _wait_until(predicate: Any, *, max_seconds: float = 5.0) -> None:  # noqa: ANN401
    deadline = asyncio.get_running_loop().time() + max_seconds
    while not predicate():
        if asyncio.get_running_loop().time() >= deadline:
            msg = "Condition did not become true before timeout."
            raise AssertionError(msg)
        await asyncio.sleep(0.01)


def test_extension_manifest_key_permissions_and_icons() -> None:
    """Bundled MV3 manifest has least-privilege permissions, deterministic key ID, and valid PNG icons."""
    ext_dir = _bundled_browser_extension_dir()
    manifest = json.loads((ext_dir / "manifest.json").read_text(encoding="utf-8"))

    assert manifest["manifest_version"] == 3
    assert manifest["name"] == "MindRoom Browser Control"
    assert manifest["version"] == bundled_browser_extension_version() == "1.3.3"
    assert manifest["minimum_chrome_version"] == "125"
    assert manifest["homepage_url"] == "https://mindroom.chat"
    assert manifest["permissions"] == ["debugger", "tabs", "tabGroups", "nativeMessaging", "alarms", "storage"]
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


@pytest.mark.parametrize(
    ("running", "bundled", "outdated"),
    [
        (None, None, False),
        (None, "not.a.version", False),
        (None, "0", True),
        ("", "1.2.0", True),
        ("1.-2", "1.2.0", True),
        ("1.2.", "1.2.0", True),
        ("1.2", "1.2.0", False),
        ("1.2", "1.2.0.1", True),
        ("1.10", "1.2.0", False),
        (" 1.02.3 ", "1.10", True),
    ],
)
def test_extension_versions(running: str | None, bundled: str | None, outdated: bool) -> None:
    """Use numeric components, pad zeros, and only flag stale when the bundle version is known."""
    assert is_extension_version_outdated(running, bundled) is outdated


def test_bundled_manifest_version_unavailable_or_invalid(tmp_path: Path) -> None:
    """Reading a missing, malformed or wrongly typed manifest never breaks the handshake."""
    assert bundled_browser_extension_version(tmp_path) is None
    for raw, expected in [
        ("{", None),
        ("[]", None),
        ('{"version":0}', None),
        ('{"version":" "}', None),
        ('{"version":" 1.2 "}', "1.2"),
    ]:
        (tmp_path / "manifest.json").write_text(raw, encoding="utf-8")
        assert bundled_browser_extension_version(tmp_path) == expected


def test_chrome_web_store_archive_is_keyless_and_deterministic(tmp_path: Path) -> None:
    """Preserve bundled assets, exclude hidden entries, and don't overwrite the zip on validation failure."""
    source = shutil.copytree(_bundled_browser_extension_dir(), tmp_path / "source")
    (source / ".DS_Store").touch()
    (source / ".hidden").mkdir()
    (source / ".hidden" / "file.js").touch()
    (source / "mindroom-install-stamp.txt").touch()
    output = source / "store.zip"
    assert _build_chrome_web_store_zip(output, source_dir=source) == output
    archive_bytes = output.read_bytes()
    assert _build_chrome_web_store_zip(output, source_dir=source).read_bytes() == archive_bytes
    manifest_file = source / "manifest.json"
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    with ZipFile(output) as archive:
        assert archive.namelist() == sorted(archive.namelist())
        assert {".DS_Store", ".hidden/file.js", "mindroom-install-stamp.txt"}.isdisjoint(archive.namelist())
        assert {info.date_time for info in archive.infolist()} == {(1980, 1, 1, 0, 0, 0)}
        assert json.loads(archive.read("manifest.json")) == {k: v for k, v in manifest.items() if k != "key"}
        assert archive.read("background.js") == (source / "background.js").read_bytes()
        assert all(icon in archive.namelist() for icon in manifest["icons"].values())
    invalid_manifests: tuple[dict[str, object], ...] = (
        {"manifest_version": 2},
        {"version": ""},
        {"icons": {**manifest["icons"], "128": "missing.png"}},
        {"action": {"default_icon": "missing.png"}},
        {"host_permissions": []},
        {"content_scripts": []},
    )
    for invalid in invalid_manifests:
        manifest_file.write_text(json.dumps({**manifest, **invalid}), encoding="utf-8")
        with pytest.raises(ValueError, match="Chrome Web Store packaging"):
            _build_chrome_web_store_zip(output, source_dir=source)
        assert output.read_bytes() == archive_bytes


def test_store_and_unpacked_origins(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """The installer and shim agree on both IDs, and the shim still accepts exactly one origin."""
    store_id = native_messaging_framing._MINDROOM_CHROME_WEB_STORE_EXTENSION_ID
    assert store_id == "fhemaejefdfpeohidegklmbpbnbbinij"
    store_url = f"https://chromewebstore.google.com/detail/mindroom-browser-control/{store_id}"
    assert store_url == MINDROOM_CHROME_WEB_STORE_URL
    monkeypatch.setattr(native_entry, "run_native_messaging_shim", lambda: 0)
    assert _allowed_browser_extension_ids() == (store_id, MINDROOM_BROWSER_EXTENSION_ID)
    unpacked_origin = f"chrome-extension://{MINDROOM_BROWSER_EXTENSION_ID}/"
    origins = (f"chrome-extension://{store_id}/", unpacked_origin)
    assert allowed_browser_extension_origins() == origins
    assert _build_native_messaging_manifest(Path("/helper"))["allowed_origins"] == list(origins)
    for origin in origins:
        assert native_entry._dispatch_native_messaging_argv([origin]) == 0
    assert native_entry._dispatch_native_messaging_argv(origins) == 1
    error = capsys.readouterr().err
    assert all(origin in error for origin in origins)

    custom_id = "a" * 32
    monkeypatch.setattr(native_messaging_framing, "_MINDROOM_CHROME_WEB_STORE_EXTENSION_ID", custom_id)
    assert _allowed_browser_extension_ids() == (custom_id, MINDROOM_BROWSER_EXTENSION_ID)
    assert allowed_browser_extension_origins() == (f"chrome-extension://{custom_id}/", unpacked_origin)

    monkeypatch.setattr(native_messaging_framing, "_MINDROOM_CHROME_WEB_STORE_EXTENSION_ID", None)
    assert _allowed_browser_extension_ids() == (MINDROOM_BROWSER_EXTENSION_ID,)
    assert allowed_browser_extension_origins() == (unpacked_origin,)

    for invalid in ("a" * 31, "q" * 32, store_id.upper()):
        monkeypatch.setattr(native_messaging_framing, "_MINDROOM_CHROME_WEB_STORE_EXTENSION_ID", invalid)
        with pytest.raises(ValueError, match="Invalid Chromium extension ID"):
            allowed_browser_extension_origins()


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
        chunks = encode_chunked_frames(json.dumps(large_msg, separators=(",", ":")).encode("utf-8"))
        assert len(chunks) >= 2
        assert all(len(frame) <= _CHUNK_THRESHOLD_BYTES for frame in chunks)
        results = [reassembler.feed(json.loads(frame.decode("utf-8")), now=100.0) for frame in chunks]
        assert results[:-1] == [None] * (len(chunks) - 1)
        assert results[-1] == large_msg

    for stream_idx in range(_MAX_CONCURRENT_CHUNK_STREAMS):
        partial = {"t": "chunk", "id": f"s-{stream_idx}", "i": 0, "n": 2, "d": "e30="}
        assert reassembler.feed(partial, now=200.0) is None
    with pytest.raises(ValueError, match="Too many concurrent chunk streams"):
        reassembler.feed({"t": "chunk", "id": "s-overflow", "i": 0, "n": 2, "d": "e30="}, now=200.0)
    assert reassembler._evict_stale(now=210.0) == _MAX_CONCURRENT_CHUNK_STREAMS
    assert reassembler.feed({"t": "chunk", "id": "s-fresh", "i": 0, "n": 2, "d": "e30="}, now=210.0) is None


@pytest.mark.asyncio
async def test_uds_security_permissions_symlink_and_active_listener_protection(
    short_sock_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hub enforces 0o700 private dir, refuses ~/ and symlinks, enforces 0o600 socket, peer UID, and active-listener safety."""
    sock_a, sock_b = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        assert verify_peer_uid(sock_a) is True
        assert verify_peer_uid(sock_b) is True
    finally:
        sock_a.close()
        sock_b.close()

    fake_home = short_sock_dir / "home"
    fake_home.mkdir(mode=0o755)
    monkeypatch.setattr(Path, "home", lambda: fake_home)
    with pytest.raises(PermissionError, match="dedicated private subdirectory"):
        ensure_secure_socket_dir(fake_home)
    assert stat.S_IMODE(os.lstat(fake_home).st_mode) == 0o755

    real_dir = short_sock_dir / "real"
    real_dir.mkdir(mode=0o700)
    symlink_dir = short_sock_dir / "sym"
    symlink_dir.symlink_to(real_dir)
    with pytest.raises(PermissionError, match="not a symlink"):
        ensure_secure_socket_dir(symlink_dir)

    regular_file = short_sock_dir / "run" / "bad.sock"
    regular_file.parent.mkdir(mode=0o700)
    regular_file.write_text("occupied", encoding="utf-8")
    with pytest.raises(RuntimeError, match="non-socket"):
        await BrowserExtensionHub(socket_path=regular_file).start()

    sock_path = short_sock_dir / "sec" / "relay.sock"
    hub1 = BrowserExtensionHub(socket_path=sock_path)
    await hub1.start()
    try:
        assert stat.S_IMODE(os.lstat(sock_path.parent).st_mode) == 0o700
        assert stat.S_IMODE(os.lstat(sock_path).st_mode) == 0o600
        with pytest.raises(RuntimeError, match="already listening"):
            await BrowserExtensionHub(socket_path=sock_path).start()
    finally:
        await hub1.stop()
    assert not sock_path.exists()


def test_native_entry_cli_validates_chrome_extension_origin(short_sock_dir: Path) -> None:
    """native_entry accepts both pinned MindRoom extension origins and rejects unknown origins."""
    src_env = {
        **os.environ,
        "PYTHONPATH": str(Path("src").resolve()),
        "MINDROOM_BROWSER_RELAY_SOCKET": str(short_sock_dir / "absent.sock"),
    }

    for origin in allowed_browser_extension_origins():
        argv = [sys.executable, "-m", "mindroom.desktop.native_entry", origin]
        valid = subprocess.run(argv, input=b"", capture_output=True, env=src_env, timeout=15, check=False)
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


def test_shim_reads_frame_with_high_fd() -> None:
    """The shim reads from high-numbered sockets and stops without reading another frame."""
    fcntl = pytest.importorskip("fcntl")
    resource = pytest.importorskip("resource")
    if 0 <= resource.getrlimit(resource.RLIMIT_NOFILE)[0] <= 1024:
        pytest.skip("requires a file descriptor at or above 1024")

    writer, reader = socket.socketpair()
    with writer, reader:
        high_fd = fcntl.fcntl(reader.fileno(), fcntl.F_DUPFD_CLOEXEC, 1024)
        with socket.socket(family=reader.family, type=reader.type, proto=reader.proto, fileno=high_fd) as sock:
            assert sock.fileno() >= 1024
            stop_event = threading.Event()
            write_frame(writer, b"frame")
            assert native_messaging_shim._read_socket_frame_interruptible(sock, stop_event) == b"frame"
            stop_event.set()
            write_frame(writer, b"unread")
            assert native_messaging_shim._read_socket_frame_interruptible(sock, stop_event) is None


async def _verify_shim_backpressure(hub: BrowserExtensionHub, stdin: asyncio.StreamWriter) -> None:
    # Exercise a full socket buffer and more frames than the shim's queue can hold.
    assert hub.active_peer is not None
    received: list[Any] = []
    hub.add_event_listener(lambda _peer, _method, params: received.append(params[0]))
    payloads = ["X" * (1600 * 1024), *range(2100)]
    burst = b"".join(_frame_json({"t": "event", "method": "burst", "params": [p]}) for p in payloads)
    transport = hub.active_peer.writer.transport
    transport.pause_reading()
    try:
        stdin.write(burst)
        await asyncio.sleep(0.25)  # Longer than the shim's idle poll interval.
    finally:
        transport.resume_reading()
    await stdin.drain()
    await _wait_until(lambda: bool(received) and received[-1] == payloads[-1])
    assert received == payloads


@pytest.mark.asyncio
async def test_native_messaging_shim_chunks_large_payloads_and_reconnects_across_hub_restart(
    short_sock_dir: Path,
) -> None:
    """Shim bridges stdio <-> UDS, chunks >1.5 MiB Host->Ext payloads, drops stale queued frames on reconnect, and exits 0."""
    src_env = {**os.environ, "PYTHONPATH": str(Path("src").resolve())}
    sock_path = short_sock_dir / "shim" / "relay.sock"
    hub = BrowserExtensionHub(socket_path=sock_path)
    await hub.start()
    cmd = (
        sys.executable,
        "-m",
        "mindroom.desktop.native_entry",
        "--native-messaging-host",
        "--socket-path",
        str(sock_path),
    )
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=src_env,
    )
    assert proc.stdin is not None
    assert proc.stdout is not None
    reassembler = ChunkReassembler()
    try:
        assert await _read_shim_message(proc.stdout, reassembler) == {"t": "relay_status", "connected": True}
        proc.stdin.write(_frame_json({"t": "ping", "ts": 42}))
        await proc.stdin.drain()
        assert await _read_shim_message(proc.stdout, reassembler) == {"t": "pong", "ts": 42}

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
        assert hub.active_peer is not None
        assert hub.active_peer.browser_name == "Brave"
        assert (await _read_shim_message(proc.stdout, reassembler))["t"] == "hub_info"

        huge_payload = {"t": "req", "id": "big-1", "method": "echo", "params": {"blob": "X" * (1_600 * 1024)}}
        read_task = asyncio.create_task(_read_shim_message(proc.stdout, reassembler))
        await hub.active_peer.send_message(huge_payload)
        assert await read_task == huge_payload

        await _verify_shim_backpressure(hub, proc.stdin)
        await hub.stop()
        assert await _read_shim_message(proc.stdout, reassembler) == {"t": "relay_status", "connected": False}

        # Queue a stale frame while disconnected; reconnect must drain it rather than replaying it to the new hub.
        proc.stdin.write(_frame_json({**hello, "browserName": "StaleBrowser"}))
        await proc.stdin.drain()
        await asyncio.sleep(0.05)

        hub = BrowserExtensionHub(socket_path=sock_path)
        await hub.start()
        assert await _read_shim_message(proc.stdout, reassembler) == {"t": "relay_status", "connected": True}
        await asyncio.sleep(0.08)
        assert hub.active_peer is None

        proc.stdin.write(_frame_json({**hello, "browserName": "FreshBrave"}))
        await proc.stdin.drain()
        await _wait_until(lambda: hub.active_peer is not None)
        assert hub.active_peer is not None
        assert hub.active_peer.browser_name == "FreshBrave"

        proc.stdin.close()
        assert await asyncio.wait_for(proc.wait(), timeout=5.0) == 0
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()
        await hub.stop()


@pytest.mark.asyncio
async def test_hub_multi_browser_active_peer_switching_and_failover(short_sock_dir: Path) -> None:
    """Hub supports multi-browser activatePeer switching, RPC error codes, and automatic disconnect failover."""
    sock_path = short_sock_dir / "live" / "relay.sock"
    hub = BrowserExtensionHub(socket_path=sock_path)
    await hub.start()

    version = bundled_browser_extension_version()

    def hub_info(*, active: bool) -> dict[str, object]:
        return {"t": "hub_info", "bundledExtensionVersion": version, "activePeer": active, "outdated": False}

    try:
        r1, w1 = await _connect_raw_peer(
            sock_path,
            browser_name="Chrome",
            instance_id="chrome-1",
            extension_version="1.2.0",
        )
        assert await _read_shim_message(r1) == hub_info(active=True)
        chrome_peer = hub.active_peer
        assert chrome_peer is not None

        r2, w2 = await _connect_raw_peer(
            sock_path,
            browser_name=" Brave ",
            instance_id="brave-1",
            extension_version=f" {version} ",
        )
        assert await _read_shim_message(r1) == hub_info(active=True)
        assert await _read_shim_message(r2) == hub_info(active=False)
        assert hub.active_peer is chrome_peer
        status = hub.status_summary()
        assert status["bundled_extension_version"] == version
        assert status["outdated"] is True
        assert [peer["outdated"] for peer in status["connected_browsers"]] == [True, False]

        w2.write(_frame_json({"t": "event", "method": "extension.activatePeer", "params": []}))
        await w2.drain()
        assert await _read_shim_message(r1) == hub_info(active=False)
        assert await _read_shim_message(r2) == hub_info(active=True)
        brave_peer = hub.active_peer
        assert brave_peer is not None
        assert hub.status_summary()["outdated"] is False

        responder = asyncio.create_task(_answer_rpc_error(r2, w2))
        with pytest.raises(ExtensionRPCError) as rpc_err:
            await brave_peer.request("debugger.sendCommand", {"tabId": 1, "method": "Page.enable"})
        await responder
        assert rpc_err.value.code == -32001

        w2.close()
        await w2.wait_closed()
        assert await _read_shim_message(r1) == hub_info(active=True)
        assert hub.active_peer is chrome_peer
        w1.close()
        await w1.wait_closed()
        await _wait_until(lambda: hub.active_peer is None)
        assert hub.status_summary()["state"] == "waiting"
        assert hub.status_summary()["outdated"] is False
    finally:
        await hub.stop()


@pytest.mark.asyncio
async def test_hub_reconnect_replaces_active_peer_without_transient_failover(short_sock_dir: Path) -> None:
    """Replace the active peer object, fail its pending RPCs, and serialize pongs on the new peer."""
    hub = BrowserExtensionHub(socket_path=short_sock_dir / "live" / "relay.sock", bundled_extension_version="1.2.1")
    await hub.start()
    try:
        r1, w1 = await _connect_raw_peer(hub.socket_path, browser_name="Brave", instance_id="brave-1")
        assert (await _read_shim_message(r1))["activePeer"] is True
        old_peer = hub.active_peer
        assert old_peer is not None
        r2, w2 = await _connect_raw_peer(hub.socket_path)
        assert (await _read_shim_message(r2))["activePeer"] is False
        active_switches: list[ExtensionPeer | None] = []
        hub.add_active_peer_listener(active_switches.append)

        pending_req = asyncio.create_task(old_peer.request("tabs.list", {}))
        assert await _read_shim_message(r1) == {
            "t": "hub_info",
            "bundledExtensionVersion": "1.2.1",
            "activePeer": True,
            "outdated": False,
        }
        assert (await _read_shim_message(r1))["method"] == "tabs.list"
        r3, w3 = await _connect_raw_peer(hub.socket_path, browser_name="Brave", instance_id=" brave-1 ")
        assert await _read_shim_message(r3) == {
            "t": "hub_info",
            "bundledExtensionVersion": "1.2.1",
            "activePeer": True,
            "outdated": False,
        }
        replacement = hub.active_peer
        assert replacement is not None
        assert replacement is not old_peer
        assert active_switches == [replacement]
        assert replacement.browser_name == "Brave"
        with pytest.raises(_ExtensionPeerDisconnectedError):
            await pending_req

        async with replacement._write_lock:
            w3.write(_frame_json({"t": "ping", "ts": 99}))
            await w3.drain()
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(r3.readexactly(4), timeout=0.05)
        assert await _read_shim_message(r3) == {"t": "pong", "ts": 99}

        w3.write(
            _frame_json(
                {
                    "t": "hello",
                    "browserName": ["x"],
                    "instanceId": {},
                    "userAgent": "a" * 600,
                    "extensionVersion": ["1.2.0"],
                },
            ),
        )
        await w3.drain()
        assert (await _read_shim_message(r3))["t"] == "hub_info"
        assert replacement.browser_name == "Chromium"
        assert replacement.instance_id == replacement.extension_version == ""
        assert len(replacement.user_agent) == 512
        for writer in (w1, w2, w3):
            writer.close()
            await writer.wait_closed()
    finally:
        await hub.stop()


@pytest.mark.asyncio
async def test_hub_restores_preferred_browser_after_eof_first(short_sock_dir: Path) -> None:
    """A failover must not overwrite the selection even when EOF precedes the replacement hello."""
    hub = BrowserExtensionHub(socket_path=short_sock_dir / "live" / "relay.sock")
    await hub.start()
    try:
        r1, w1 = await _connect_raw_peer(hub.socket_path, instance_id="chrome-1")
        r2, w2 = await _connect_raw_peer(hub.socket_path, browser_name="Brave", instance_id="brave-1")
        assert (await _read_shim_message(r1))["activePeer"] is True
        assert (await _read_shim_message(r2))["activePeer"] is False
        seen: list[str | None] = []
        hub.add_active_peer_listener(lambda peer: seen.append(peer.browser_name if peer else None))

        w1.close()
        await w1.wait_closed()
        assert (await _read_shim_message(r2))["activePeer"] is True
        r3, w3 = await _connect_raw_peer(hub.socket_path, instance_id="chrome-1")
        assert (await _read_shim_message(r3))["activePeer"] is True
        assert (await _read_shim_message(r2))["activePeer"] is False
        assert seen == ["Brave", "Chrome"]
        for writer in (w2, w3):
            writer.close()
            await writer.wait_closed()
    finally:
        await hub.stop()


@pytest.mark.asyncio
async def test_hub_refuses_paused_tab_controls_before_writing(short_sock_dir: Path) -> None:
    """The hub stops tab mutations even on a worker whose handlers predate the Pause fix."""
    hub = BrowserExtensionHub(socket_path=short_sock_dir / "relay.sock")
    await hub.start()
    reader, writer = await _connect_raw_peer(hub.socket_path, paused=True, extension_version="1.3.1")
    sent = asyncio.Event()
    try:
        assert (await _read_shim_message(reader))["activePeer"] is True
        peer = hub.active_peer
        assert peer is not None
        for method in ("tabs.remove", "tabs.activate"):
            with pytest.raises(ExtensionRPCError, match="paused"):
                await peer.request(method, {"tabId": 1}, before_send=sent.set, timeout_seconds=0.2)
        assert not sent.is_set()
        writer.write(_frame_json({"t": "event", "method": "extension.stateChanged", "params": [{"paused": False}]}))
        await writer.drain()
        await _wait_until(lambda: not peer.paused)
        responder = asyncio.create_task(_answer_rpc_error(reader, writer))
        with pytest.raises(ExtensionRPCError, match="No session"):
            await peer.request("tabs.activate", {"tabId": 1})
        await responder
    finally:
        writer.close()
        await writer.wait_closed()
        await hub.stop()


@pytest.mark.asyncio
async def test_hub_stop_with_client_connecting(short_sock_dir: Path) -> None:
    """A socket queued for accept immediately before shutdown must not hold wait_closed open."""
    path = short_sock_dir / "live" / "relay.sock"
    hub = BrowserExtensionHub(socket_path=path)
    await hub.start()
    reader, writer = await _connect_raw_peer(path)
    try:
        assert (await _read_shim_message(reader))["activePeer"] is True
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as late_client:
            late_client.connect(str(path))
            async with asyncio.timeout(1):
                await hub.stop()
        assert await reader.read() == b""
        assert not path.exists()
        assert not hub.peers
        assert not hub._client_tasks
    finally:
        writer.close()
        await writer.wait_closed()
        await hub.stop()


@pytest.mark.asyncio
async def test_hub_stop_preserves_replacement_socket(short_sock_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A new hub can take over the socket while the old one is still draining a client."""
    path = short_sock_dir / "live" / "relay.sock"
    first = BrowserExtensionHub(socket_path=path)
    replacement = BrowserExtensionHub(socket_path=path)
    await first.start()
    reader, writer = await _connect_raw_peer(path)
    draining, release = asyncio.Event(), asyncio.Event()
    try:
        assert (await _read_shim_message(reader))["activePeer"] is True
        peer = first.active_peer
        assert peer is not None
        wait_closed = peer.writer.wait_closed

        async def pause_client_close() -> None:
            draining.set()
            await release.wait()
            await wait_closed()

        monkeypatch.setattr(peer.writer, "wait_closed", pause_client_close)
        stop_task = asyncio.create_task(first.stop())
        try:
            await asyncio.wait_for(draining.wait(), timeout=5)
            assert not first.running
            await replacement.start()
        finally:
            release.set()
            await stop_task

        assert path.is_socket()
        new_reader, new_writer = await _connect_raw_peer(path)
        try:
            assert (await _read_shim_message(new_reader))["activePeer"] is True
        finally:
            new_writer.close()
            await new_writer.wait_closed()
    finally:
        writer.close()
        await writer.wait_closed()
        await replacement.stop()
        await first.stop()


@pytest.mark.asyncio
async def test_native_host_pushes_live_status_frames_on_extension_state_changes(
    tmp_path: Path,
    short_sock_dir: Path,
) -> None:
    """serve_native_stream starts the extension hub and pushes live extension_peer status frames without any accounts."""
    live_sock = short_sock_dir / "host" / "relay.sock"
    host = _NativeDesktopHost(
        runtime_paths(tmp_path),
        helper_version="1.0.0",
        dependencies=_NativeHostDependencies(extension_hub=BrowserExtensionHub(socket_path=live_sock)),
    )
    read_fd, write_fd = os.pipe()
    stdin_stream = os.fdopen(read_fd, "rb", buffering=0)
    pushed_statuses: list[dict[str, Any]] = []
    connected_event, paused_event, disconnected_event = asyncio.Event(), asyncio.Event(), asyncio.Event()

    class _StatusSink(io.BytesIO):
        def write(self, data: Any, /) -> int:  # noqa: ANN401
            for line in bytes(data).splitlines():
                record = json.loads(line)
                if record.get("type") == "status":
                    peer = record["status"]["device"]["extension_peer"]
                    pushed_statuses.append(peer)
                    if peer["state"] == "connected" and not peer["paused"]:
                        connected_event.set()
                    if peer["paused"]:
                        paused_event.set()
                    if connected_event.is_set() and peer["state"] == "waiting":
                        disconnected_event.set()
            return super().write(data)

    stream_task = asyncio.create_task(
        _serve_native_stream(host, input_stream=stdin_stream, output_stream=_StatusSink()),
    )
    try:
        await _wait_until(lambda: host._extension_hub.running and len(pushed_statuses) >= 1)
        assert pushed_statuses[0]["state"] == "waiting"

        _peer_r, peer_w = await _connect_raw_peer(live_sock, browser_name="Brave", instance_id="live-1")
        await asyncio.wait_for(connected_event.wait(), timeout=2.0)

        peer_w.write(
            _frame_json(
                {"t": "event", "method": "extension.stateChanged", "params": [{"paused": True, "attachedTabIds": []}]},
            ),
        )
        await peer_w.drain()
        await asyncio.wait_for(paused_event.wait(), timeout=2.0)

        peer_w.close()
        await peer_w.wait_closed()
        await asyncio.wait_for(disconnected_event.wait(), timeout=2.0)
        assert host.status()["accounts"] == {}
    finally:
        os.close(write_fd)
        with suppress(Exception):
            await asyncio.wait_for(stream_task, timeout=5.0)
        stdin_stream.close()
        await host._extension_hub.stop()


def test_extension_sync_replaces_destination_symlink_without_leaking_backup(tmp_path: Path) -> None:
    """Do not follow an existing extension symlink or leave it behind as a backup."""
    referent = tmp_path / "previous"
    referent.mkdir()
    dest = tmp_path / "extension"
    dest.symlink_to(referent, target_is_directory=True)
    assert _sync_browser_extension_dir(dest) == dest
    assert not dest.is_symlink()
    assert (dest / "manifest.json").is_file()
    assert list(referent.iterdir()) == []
    assert not list(tmp_path.glob(".extension.backup-*"))


def test_extension_sync_discards_backup_when_target_reappears(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the competing install and remove the losing sync's staging and backup directories."""
    dest = tmp_path / "extension"
    dest.mkdir()
    rename = Path.rename

    def rename_with_competing_install(path: Path, target: Path) -> Path:
        if target == dest:
            dest.mkdir()
            (dest / "winner").touch()
        return rename(path, target)

    monkeypatch.setattr(Path, "rename", rename_with_competing_install)
    with pytest.raises(OSError, match=r" -> .*extension"):
        _sync_browser_extension_dir(dest)

    assert list(dest.iterdir()) == [dest / "winner"]
    assert list(tmp_path.iterdir()) == [dest]


@pytest.mark.asyncio
async def test_cold_native_stdio_inspection_does_not_refresh_extension(
    tmp_path: Path,
    short_sock_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Inspecting an unpacked extension through a new helper must not replace its files."""
    dest = _default_user_extension_dir()
    assert dest.is_relative_to(tmp_path)
    dest.mkdir(parents=True)
    manifest = json.loads((_bundled_browser_extension_dir() / "manifest.json").read_text(encoding="utf-8"))
    installed = {"manifest.json": json.dumps({**manifest, "version": "0.0.1"}).encode(), "local.js": b"original"}
    for name, content in installed.items():
        (dest / name).write_bytes(content)
    monkeypatch.setenv("MINDROOM_BROWSER_RELAY_SOCKET", str(short_sock_dir / "host" / "relay.sock"))
    helper = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "mindroom.desktop.native_entry",
        "--config",
        str(tmp_path / "config.yaml"),
        "--storage-path",
        str(tmp_path / "storage"),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    assert helper.stdin is not None
    assert helper.stdout is not None
    try:
        async with asyncio.timeout(15):
            # Keep stdin open: normal EOF can cancel a request in the regular lane.
            request = {"v": 2, "request_id": str(uuid4()), "action": "inspect_browser_extension", "parameters": {}}
            helper.stdin.write(json.dumps(request).encode() + b"\n")
            await helper.stdin.drain()
            while line := await helper.stdout.readline():
                response = json.loads(line)
                if response["type"] == "response":
                    break
            else:
                pytest.fail("Native helper exited without replying to inspection")
            helper.stdin.close()
            _, stderr = await helper.communicate()
        assert helper.returncode == 0, stderr
        assert response["request_id"] == request["request_id"]
        assert response["ok"], response
        assert response["result"]["installation"]["installed_version"] == "0.0.1"
        assert {path.name: path.read_bytes() for path in dest.iterdir()} == installed
    finally:
        if helper.returncode is None:
            helper.kill()
            await helper.communicate()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("version", "layout", "updated"),
    [
        ("1.3.0", "copy", True),
        ("1.3.0", "disabled", False),
        (None, "absent", False),
        ("1.3.1.0", "copy", False),
        ("1.4.0", "copy", False),
        ("unknown", "copy", False),
        ("1.3.0", "foreign", False),
        ("1.3.0", "symlink", False),
        ("1.3.0", "copy-failure", False),
    ],
)
async def test_browser_session_start_autosyncs_only_outdated_installed_extension(
    tmp_path: Path,
    short_sock_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    version: str | None,
    layout: str,
    *,
    updated: bool,
) -> None:
    """Refresh unpacked files and tell existing peers to reload only once the update is staged."""
    monkeypatch.setattr("mindroom.desktop.browser_extension_hub._INSTALLED_VERSION_CHECK_SECONDS", 0.05)
    source = shutil.copytree(_bundled_browser_extension_dir(), tmp_path / "bundle")
    manifest_file = source / "manifest.json"
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    manifest["version"] = "1.3.1"
    manifest_file.write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(browser_extension_install, "_bundled_browser_extension_dir", lambda: source)
    dest = _default_user_extension_dir()
    assert dest.is_relative_to(tmp_path)
    if version is not None:
        installed = tmp_path / "checkout" if layout == "symlink" else dest
        installed.mkdir(parents=True)
        if layout == "symlink":
            dest.parent.mkdir(parents=True)
            dest.symlink_to(installed, target_is_directory=True)
        if layout == "foreign":
            manifest["key"] = "YWJj"
        (installed / "manifest.json").write_text(json.dumps({**manifest, "version": version}), encoding="utf-8")
        (installed / "background.js").write_text("old", encoding="utf-8")

    if layout == "copy-failure":
        # copytree creates staging before it encounters the dangling source symlink.
        (source / "broken.js").symlink_to("missing.js")

    hub = BrowserExtensionHub(socket_path=short_sock_dir / "run" / "relay.sock")
    config = NativeDesktopConfig(
        revision=0,
        enabled=True,
        allowed_app_ids=(),
        capture=NativeCaptureConfig(),
        browser=NativeBrowserConfig(enabled=layout != "disabled"),
        controller=PinnedMatrixDevice("@controller:example.org", "DEVICE", "key"),
        allowed_requester_ids=("@requester:example.org",),
        allowed_agent_names=("assistant",),
    )
    async with AsyncExitStack() as resources:
        await hub.start()
        resources.push_async_callback(hub.stop)
        reader = None
        if updated:
            assert version is not None
            reader, writer = await _connect_raw_peer(hub.socket_path, extension_version=version)
            resources.callback(writer.close)
            assert (await _read_shim_message(reader))["outdated"] is False
        session = await start_desktop_bridge_session(
            config,
            SAVED_SESSION,
            runtime_paths=runtime_paths(tmp_path),
            http_headers=None,
            extension_hub=hub,
            deps=offline_session_deps(FakeMatrixOwner()),
        )
        resources.push_async_callback(session.close)
        if reader is not None:
            candidate = await _read_shim_message(reader)
            assert candidate["outdated"] is False
            stamp = (dest / "mindroom-install-stamp.txt").read_text(encoding="ascii")
            assert stamp == f"1.3.1:{candidate['stagedUpdate']['stamp']}"
        if version is None:
            assert not dest.parent.exists()
        else:
            assert bundled_browser_extension_version(dest) == (manifest["version"] if updated else version)
            expected = (source / "background.js").read_bytes() if updated else b"old"
            assert (dest / "background.js").read_bytes() == expected
            assert dest.is_symlink() is (layout == "symlink")
        if layout == "copy-failure":
            assert "Failed to sync installed browser extension" in caplog.text
            assert not list(dest.parent.glob(f".{dest.name}.staging-*"))


@pytest.mark.asyncio
async def test_hub_notifies_connected_peer_when_install_stages_newer_files(
    short_sock_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An installer outside the hub can stage an update without restarting the connected browser."""
    monkeypatch.setattr("mindroom.desktop.browser_extension_hub._INSTALLED_VERSION_CHECK_SECONDS", 0.05)
    hub = BrowserExtensionHub(socket_path=short_sock_dir / "run" / "relay.sock", bundled_extension_version="1.99.0")
    await hub.start()
    try:
        reader, writer = await _connect_raw_peer(hub.socket_path, extension_version="1.2.0")
        try:
            assert (await _read_shim_message(reader))["outdated"] is False
            assert hub.status_summary()["outdated"] is True  # Older than the bundle, but not reloadable yet.

            installed = await asyncio.to_thread(install_browser_extension)
            candidate = await _read_shim_message(reader)
            assert candidate["bundledExtensionVersion"] == "1.99.0"
            assert candidate["outdated"] is False
            assert candidate["stagedUpdate"]["version"] == installed.inspection["installed_version"]
            await asyncio.to_thread(shutil.rmtree, installed.extension_dir)
            assert "stagedUpdate" not in await _read_shim_message(reader)
        finally:
            writer.close()
            await writer.wait_closed()
    finally:
        await hub.stop()


def test_installer_atomic_sync_manifests_and_cli_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Installer atomically syncs extension files, registers pinned manifests per OS browser, and updates paths."""
    mac_home = tmp_path / "mac-home"
    for rel in (
        ("Library", "Application Support", "BraveSoftware", "Brave-Browser"),
        ("Library", "Application Support", "Google", "Chrome"),
        ("Library", "Application Support", "Arc", "User Data"),
    ):
        profile = mac_home.joinpath(*rel)
        profile.mkdir(parents=True)
        (profile / "Local State").touch()

    first_host = tmp_path / "MindRoom Desktop Helper v1"
    first_host.write_text("#!/bin/sh\n", encoding="utf-8")
    res1 = install_browser_extension(
        home=mac_home,
        platform="darwin",
        host_executable=first_host,
        applications_dir=tmp_path / "isolated-Applications",
    )
    assert res1.extension_id == MINDROOM_BROWSER_EXTENSION_ID
    assert (res1.extension_dir / "manifest.json").is_file()
    assert (res1.extension_dir / "background.js").is_file()
    assert {m.browser_name for m in res1.manifests} == {"Arc", "Brave", "Chrome"}

    for item in res1.manifests:
        data = json.loads(item.manifest_path.read_text(encoding="utf-8"))
        assert (data["name"], data["path"], data["type"]) == (
            NATIVE_MESSAGING_HOST_NAME,
            str(first_host.resolve()),
            "stdio",
        )
        assert data["allowed_origins"] == list(allowed_browser_extension_origins())

    (res1.extension_dir / "stale-file.txt").write_text("stale", encoding="utf-8")
    second_host = tmp_path / "MindRoom Desktop Helper v2"
    second_host.write_text("#!/bin/sh\n", encoding="utf-8")
    res2 = install_browser_extension(
        home=mac_home,
        platform="darwin",
        host_executable=second_host,
        applications_dir=tmp_path / "isolated-Applications",
    )
    assert not (res2.extension_dir / "stale-file.txt").exists()
    assert (res2.extension_dir / "manifest.json").is_file()
    for item in res2.manifests:
        data = json.loads(item.manifest_path.read_text(encoding="utf-8"))
        assert data["path"] == str(second_host.resolve())
        assert data["allowed_origins"] == list(allowed_browser_extension_origins())

    linux_home = tmp_path / "linux-home"
    for browser in ("chromium", "vivaldi", "google-chrome-unstable", "google-chrome-canary"):
        profile = linux_home / ".config" / browser
        profile.mkdir(parents=True)
        (profile / "Local State").touch()
    monkeypatch.setattr(Path, "home", lambda: linux_home)
    monkeypatch.setattr(sys, "platform", "linux")

    cli_result = CliRunner().invoke(desktop_app, ["install-browser-extension"])
    assert cli_result.exit_code == 0, cli_result.output
    assert MINDROOM_BROWSER_EXTENSION_ID in cli_result.output
    assert f"Chrome Web Store: {MINDROOM_CHROME_WEB_STORE_URL}" in cli_result.output.splitlines()
    assert "Chromium" in cli_result.output
    assert "Vivaldi" in cli_result.output
    assert "Chrome Dev" in cli_result.output
    assert "Chrome Canary" in cli_result.output
    wrapper = linux_home / ".local" / "share" / "mindroom" / "mindroom-browser-host"
    assert wrapper.is_file()
    assert os.access(wrapper, os.X_OK)
    chrome_manifest = (
        linux_home / ".config" / "chromium" / "NativeMessagingHosts" / f"{NATIVE_MESSAGING_HOST_NAME}.json"
    )
    manifest = json.loads(chrome_manifest.read_text(encoding="utf-8"))
    assert manifest["path"] == str(wrapper)
    assert manifest["allowed_origins"] == list(allowed_browser_extension_origins())


def test_installer_launcher_preserves_venv_symlink_and_executes_cleanly(
    tmp_path: Path,
    short_sock_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Generated mindroom-browser-host keeps venv sys.executable symlinks intact and exits 0 on valid origin + EOF."""
    venv_py = tmp_path / "fake-venv" / "bin" / "python"
    venv_py.parent.mkdir(parents=True)
    venv_py.symlink_to(Path(sys.executable).resolve())
    symlink_home = tmp_path / "symlink-home"
    (symlink_home / ".config" / "chromium").mkdir(parents=True)
    (symlink_home / ".config" / "chromium" / "Local State").touch()
    with monkeypatch.context() as mp:
        mp.setattr(sys, "executable", str(venv_py))
        symlink_res = install_browser_extension(home=symlink_home, platform="linux")
    launcher_text = symlink_res.host_executable.read_text(encoding="utf-8")
    assert str(venv_py) in launcher_text
    assert str(venv_py.resolve()) not in launcher_text

    run_home = tmp_path / "exec-home"
    (run_home / ".config" / "chromium").mkdir(parents=True)
    (run_home / ".config" / "chromium" / "Local State").touch()
    installed = install_browser_extension(home=run_home, platform="linux")
    assert str(Path(sys.executable).absolute()) in installed.host_executable.read_text(encoding="utf-8")
    run_env = {
        **os.environ,
        "PYTHONPATH": str(Path("src").resolve()),
        "MINDROOM_BROWSER_RELAY_SOCKET": str(short_sock_dir / "absent.sock"),
    }
    for origin in allowed_browser_extension_origins():
        argv = [str(installed.host_executable), origin]
        valid = subprocess.run(argv, input=b"", capture_output=True, env=run_env, timeout=15, check=False)
        assert valid.returncode == 0, valid.stderr
    invalid = subprocess.run(
        [str(installed.host_executable), "chrome-extension://aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/"],
        input=b"",
        capture_output=True,
        env=run_env,
        timeout=15,
        check=False,
    )
    assert invalid.returncode != 0


def test_macos_brave_only_registration_survives_first_launch(tmp_path: Path) -> None:
    """A shared Chrome host manifest is not evidence of a Chrome installation."""
    from mindroom.desktop.browser_extension_install import inspect_browser_extension  # noqa: PLC0415

    brave_home = tmp_path / "brave-only-home"
    profiles = brave_home / "Library" / "Application Support"
    brave_profile = profiles / "BraveSoftware" / "Brave-Browser"
    chrome_manifest = profiles / "Google" / "Chrome" / "NativeMessagingHosts" / f"{NATIVE_MESSAGING_HOST_NAME}.json"
    applications = tmp_path / "Applications"
    (applications / "Brave Browser.app").mkdir(parents=True)
    result = install_browser_extension(home=brave_home, platform="darwin", applications_dir=applications)

    assert [(m.browser_name, m.manifest_path) for m in result.manifests] == [("Brave", chrome_manifest)]
    assert not brave_profile.exists()
    data = json.loads(chrome_manifest.read_text(encoding="utf-8"))
    assert data["name"] == NATIVE_MESSAGING_HOST_NAME
    assert data["path"] == str(result.host_executable)
    assert data["allowed_origins"] == list(allowed_browser_extension_origins())
    expected = [{"browser_name": "Brave", "manifest_path": str(chrome_manifest), "state": "ready", "error": None}]
    assert result.inspection["browsers"] == expected
    inspect = partial(inspect_browser_extension, home=brave_home, platform="darwin", applications_dir=applications)
    assert inspect()["browsers"] == expected

    brave_profile.mkdir(parents=True)
    (brave_profile / "Local State").touch()

    assert inspect()["browsers"] == expected


def test_macos_brave_install_reports_failed_chrome_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A working Brave registration must not hide a failed compatibility write."""
    from mindroom.desktop.browser_extension_install import inspect_browser_extension  # noqa: PLC0415

    profiles = tmp_path / "Library" / "Application Support"
    brave_profile = profiles / "BraveSoftware" / "Brave-Browser"
    brave_profile.mkdir(parents=True)
    (brave_profile / "Local State").touch()
    chrome_hosts = profiles / "Google" / "Chrome" / "NativeMessagingHosts"
    chrome_hosts.parent.mkdir(parents=True)
    chrome_hosts.touch()  # A file blocks just the shared registration directory.
    install = partial(install_browser_extension, home=tmp_path, platform="darwin", applications_dir=tmp_path / "Apps")

    result = install()

    assert [manifest.browser_name for manifest in result.manifests] == ["Brave"]
    brave, compatibility = result.inspection["browsers"]
    assert brave["state"] == "ready"
    assert compatibility["state"] == "write_failed"
    assert compatibility["manifest_path"] == str(chrome_hosts / f"{NATIVE_MESSAGING_HOST_NAME}.json")
    assert compatibility["error"] is not None
    assert compatibility["error"]["code"] == "manifest_write_failed"
    assert inspect_browser_extension(home=tmp_path, platform="darwin", applications_dir=tmp_path / "Apps")[
        "browsers"
    ] == [
        brave,
    ]

    monkeypatch.setattr("mindroom.desktop.browser_extension_install.install_browser_extension", install)
    cli = CliRunner().invoke(desktop_app, ["install-browser-extension"])
    assert cli.exit_code == 1, cli.output
    assert "Brave (Chrome compatibility)" in cli.stderr
