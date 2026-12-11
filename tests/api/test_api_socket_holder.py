"""Exercise the pod's real listening socket across primary API lifetimes."""

import asyncio
import errno
import os
import socket
import sys
from collections.abc import AsyncIterator, Iterator
from contextlib import ExitStack, asynccontextmanager, suppress
from pathlib import Path
from stat import S_IMODE
from tempfile import TemporaryDirectory

import httpx
import pytest
import pytest_asyncio
import uvicorn
from fastapi import FastAPI, Request

from mindroom.api import main as api_main
from mindroom.api import socket_holder_cli
from mindroom.api.api_socket_holder import borrow_listening_sockets
from mindroom.api.socket_holder_cli import probe_control_socket
from mindroom.api.startup_probes import serve_startup_probes
from mindroom.config.main import Config
from mindroom.constants import resolve_primary_runtime_paths
from mindroom.orchestrator import _MultiAgentOrchestrator, _run_api_server, _SignalAwareUvicornServer
from mindroom.runtime_state import clear_api_server_address, get_api_server_address
from mindroom.startup_errors import PermanentStartupError

_HOST = "127.0.0.1"
_COMMAND = (sys.executable, "-I", "-S", str(Path(socket_holder_cli.__file__)))
_LEGACY_COMMAND = (sys.executable, "-P", "-s", "-m", "mindroom.api.api_socket_holder")
pytestmark = pytest.mark.asyncio


@pytest.fixture
def control_socket() -> Iterator[Path]:
    """Leave room for the holder's temporary socket under the Unix path limit."""
    with TemporaryDirectory(dir="/tmp", prefix="mr-api-") as directory:
        yield Path(directory) / "holder.sock"


async def _start_holder(
    control_socket: Path,
    port: int,
    host: str = _HOST,
    *,
    command: tuple[str, ...] = _COMMAND,
) -> asyncio.subprocess.Process:
    return await asyncio.create_subprocess_exec(
        *command,
        "--listen-host",
        host,
        "--listen-port",
        str(port),
        "--control-socket",
        str(control_socket),
        stderr=asyncio.subprocess.PIPE,
    )


async def _wait_for_control_socket(process: asyncio.subprocess.Process, control_socket: Path) -> None:
    async with asyncio.timeout(10):
        while True:
            if process.returncode is not None:
                _, stderr = await process.communicate()
                pytest.fail(stderr.decode())
            try:
                probe_control_socket(control_socket)
            except (FileNotFoundError, ConnectionRefusedError):
                await asyncio.sleep(0.01)
            else:
                return


async def _terminate(process: asyncio.subprocess.Process) -> None:
    if process.returncode is None:
        process.terminate()
        try:
            assert await asyncio.wait_for(process.wait(), timeout=3) == 0
        finally:
            if process.returncode is None:
                process.kill()
                await process.wait()


@pytest_asyncio.fixture
async def holder(control_socket: Path, unused_tcp_port: int) -> AsyncIterator[tuple[asyncio.subprocess.Process, int]]:
    """Launch the real sidecar command on loopback, where pod-IP TCP probes would not work."""
    process = await _start_holder(control_socket, unused_tcp_port)
    try:
        await _wait_for_control_socket(process, control_socket)
        yield process, unused_tcp_port
    finally:
        await _terminate(process)


async def test_holder_and_probe_start_without_heavy_imports(control_socket: Path, unused_tcp_port: int) -> None:
    """Measure actual CLI imports, including the interpreter and daemon setup."""
    command = (_COMMAND[0], "-X", "importtime", *_COMMAND[1:])
    process = await _start_holder(control_socket, unused_tcp_port, command=command)
    try:
        await _wait_for_control_socket(process, control_socket)
        probe = await asyncio.create_subprocess_exec(
            *command,
            "--probe",
            str(control_socket),
            stderr=asyncio.subprocess.PIPE,
        )
        _, probe_imports = await asyncio.wait_for(probe.communicate(), timeout=5)
        assert probe.returncode == 0, probe_imports.decode()
    finally:
        await _terminate(process)
    _, holder_imports = await process.communicate()
    heavy = {
        "site",
        "mindroom",
        "asyncio",
        "argparse",
        "dataclasses",
        "pathlib",
        "tempfile",
        "typing",
        "ssl",
        "inspect",
    }
    for mode, trace in (("holder", holder_imports), ("probe", probe_imports)):
        modules = {line.rpartition("|")[2].strip().partition(".")[0] for line in trace.decode().splitlines()}
        assert "socket" in modules, trace.decode()  # Make sure import tracing was active.
        assert not (heavy & modules), f"{mode} unexpectedly imported {sorted(heavy & modules)}"


@pytest.mark.parametrize(
    ("args", "error"),
    [
        ((), b"are required without --probe"),
        (("--probe",), b"--probe: expected one argument"),
        (("--probe", "sock", "--listen-host", _HOST), b"--probe cannot be combined with listener options"),
        (("--listen-host", _HOST, "--listen-port=no", "--control-socket", "sock"), b"invalid int value"),
        (("--unknown",), b"unrecognized argument"),
    ],
)
async def test_holder_rejects_invalid_cli(args: tuple[str, ...], error: bytes) -> None:
    """Reject invalid mode/argument combinations with a usage error instead of starting the holder."""
    process = await asyncio.create_subprocess_exec(*_COMMAND, *args, stderr=asyncio.subprocess.PIPE)
    _, stderr = await asyncio.wait_for(process.communicate(), timeout=5)
    assert process.returncode == 2
    assert b"usage:" in stderr
    assert error in stderr


async def test_publish_control_socket_preserves_error_when_scratch_cleanup_fails(
    control_socket: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An rmdir failure must not replace the error explaining why publication failed."""
    control_socket.touch()

    def fail_rmdir(_path: str) -> None:
        raise PermissionError(errno.EACCES, "Could not remove scratch directory")

    with (
        monkeypatch.context() as patch,
        socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener,
    ):
        patch.setattr(socket_holder_cli.os, "rmdir", fail_rmdir)
        with pytest.raises(OSError, match="Control path must not be a symlink or other non-socket file"):
            socket_holder_cli._publish_control_socket(listener, str(control_socket))


def _assert_reserved(port: int) -> None:
    with socket.socket() as contender:
        contender.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        contender.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
        with pytest.raises(OSError, check=lambda error: error.errno == errno.EADDRINUSE):
            contender.bind((_HOST, port))


@asynccontextmanager
async def _serve_primary(control_socket: Path, port: int) -> AsyncIterator[None]:
    app = FastAPI()

    @app.get("/peer")
    async def peer(request: Request) -> dict[str, str]:
        assert request.client is not None
        return {"host": request.client.host, "scheme": request.url.scheme}

    shutdown = asyncio.Event()
    published = asyncio.get_running_loop().create_future()

    async def on_started(host: str, port: int) -> None:
        published.set_result((host, port))

    server = _SignalAwareUvicornServer(
        uvicorn.Config(app, log_level="error", ws="websockets-sansio", forwarded_allow_ips=_HOST),
        shutdown,
        on_started=on_started,
    )
    with borrow_listening_sockets(control_socket) as borrowed:
        task = asyncio.create_task(server.serve(sockets=borrowed.sockets))
        try:
            assert await asyncio.wait_for(published, timeout=5) == (_HOST, port)
            address = get_api_server_address()
            assert address is not None
            assert (address.host, address.port) == (_HOST, port)
            yield
        finally:
            shutdown.set()
            try:
                await asyncio.wait_for(task, timeout=5)
            finally:
                clear_api_server_address()


async def test_holder_preserves_port_and_peer_across_primary_restarts(
    holder: tuple[asyncio.subprocess.Process, int],
    control_socket: Path,
) -> None:
    """Real TCP peers survive listener handoff between Uvicorn and threaded startup probes."""
    process, port = holder
    assert S_IMODE(control_socket.stat().st_mode) == 0o600
    _assert_reserved(port)
    async with httpx.AsyncClient(base_url=f"http://{_HOST}:{port}", trust_env=False) as client:
        async with _serve_primary(control_socket, port):
            assert (await client.get("/peer")).json() == {"host": _HOST, "scheme": "http"}
            forwarded = await client.get(
                "/peer",
                headers={"X-Forwarded-For": "192.0.2.1", "X-Forwarded-Proto": "https"},
            )
            assert forwarded.json() == {"host": "192.0.2.1", "scheme": "https"}
        _assert_reserved(port)

        with borrow_listening_sockets(control_socket) as witness:
            assert not os.get_blocking(witness.sockets[0].fileno())
        with serve_startup_probes(_HOST, port, detail="Waiting for pairing", socket_holder=control_socket):
            assert (await client.get("/api/health")).status_code == 200
            ready = await client.get("/api/ready")
            assert ready.status_code == 503
            assert ready.json()["detail"] == "Waiting for pairing"
        with borrow_listening_sockets(control_socket) as witness:
            assert os.get_blocking(witness.sockets[0].fileno())
        _assert_reserved(port)

        async with _serve_primary(control_socket, port):
            assert (await client.get("/peer")).json() == {"host": _HOST, "scheme": "http"}
        _assert_reserved(port)

    # Leave a TCP connection queued with no primary accepting. The holder must not drain it on signal.
    _, writer = await asyncio.open_connection(_HOST, port)
    try:
        await _terminate(process)
        assert not control_socket.exists()
    finally:
        writer.close()
        with suppress(ConnectionResetError):  # Some kernels reset connections that were never accepted.
            await writer.wait_closed()


@pytest.mark.parametrize("existing", ["live", "symlink", "file"])
async def test_holder_keeps_an_existing_live_socket_or_nonsocket(
    control_socket: Path,
    unused_tcp_port: int,
    existing: str,
) -> None:
    """Refuse to replace anything at the control path except a stale socket."""
    with ExitStack() as stack:
        if existing == "live":
            live = stack.enter_context(socket.socket(socket.AF_UNIX, socket.SOCK_STREAM))
            live.bind(str(control_socket))
            live.listen()
        elif existing == "symlink":
            control_socket.symlink_to("absent")
        else:
            control_socket.write_text("keep", encoding="utf-8")
        identity = control_socket.lstat().st_ino
        process = await _start_holder(control_socket, unused_tcp_port)
        try:
            _, stderr = await asyncio.wait_for(process.communicate(), timeout=5)
            assert process.returncode == 1
            assert (b"already has a listener" if existing == "live" else b"must not be a symlink") in stderr
            assert control_socket.lstat().st_ino == identity
        finally:
            await _terminate(process)


async def test_holder_replaces_stale_control_socket(control_socket: Path, unused_tcp_port: int) -> None:
    """Recover a dead holder's socket without waiting for external cleanup."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as stale:
        stale.bind(str(control_socket))
    stale_inode = control_socket.lstat().st_ino
    process = await _start_holder(control_socket, unused_tcp_port, host="localhost")
    try:
        await _wait_for_control_socket(process, control_socket)
        assert control_socket.lstat().st_ino != stale_inode
        with borrow_listening_sockets(control_socket) as borrowed:
            addresses = {sock.getsockname()[:2] for sock in borrowed.sockets}
            assert (_HOST, unused_tcp_port) in addresses
            if socket.has_ipv6 and any(info[0] == socket.AF_INET6 for info in socket.getaddrinfo("localhost", 0)):
                assert ("::1", unused_tcp_port) in addresses
    finally:
        await _terminate(process)
    assert not control_socket.exists()


@pytest.mark.parametrize("probe_command", [_COMMAND, _LEGACY_COMMAND], ids=["standalone", "legacy-module"])
async def test_holder_leases_to_one_borrower_without_blocking_probes(
    holder: tuple[asyncio.subprocess.Process, int],
    control_socket: Path,
    probe_command: tuple[str, ...],
) -> None:
    """A probe cannot steal an active lease, and the next borrower need not retry after it closes."""
    _, port = holder
    with borrow_listening_sockets(control_socket):
        probe = await asyncio.create_subprocess_exec(*probe_command, "--probe", str(control_socket))
        assert await asyncio.wait_for(probe.wait(), timeout=5) == 0
        with pytest.raises(OSError, check=lambda exc: exc.errno == errno.EBUSY):
            borrow_listening_sockets(control_socket)
    with borrow_listening_sockets(control_socket) as borrowed:
        assert borrowed.sockets[0].getsockname() == (_HOST, port)


async def test_probe_cannot_succeed_on_a_dead_holder(
    holder: tuple[asyncio.subprocess.Process, int],
    control_socket: Path,
) -> None:
    """Even an existing socket file cannot satisfy the kubelet startup probe once the holder dies."""
    process, _ = holder
    process.kill()
    await process.wait()
    assert control_socket.is_socket()
    with pytest.raises(ConnectionRefusedError):
        probe_control_socket(control_socket)
    probe = await asyncio.create_subprocess_exec(
        *_COMMAND,
        "--probe",
        str(control_socket),
        stderr=asyncio.subprocess.DEVNULL,
    )
    assert await asyncio.wait_for(probe.wait(), timeout=5) == 1


async def test_embedded_api_releases_listener_when_holder_dies(
    holder: tuple[asyncio.subprocess.Process, int],
    control_socket: Path,
    tmp_path: Path,
) -> None:
    """The real embedded API exits unexpectedly so a replacement holder can bind the same port."""
    process, port = holder
    paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        process_env={"MINDROOM_EGRESS_BROKER_PORT": "off"},
    )
    api_main.initialize_api_app(api_main.app, paths)
    runtime = _MultiAgentOrchestrator(runtime_paths=paths, config=Config())
    shutdown = asyncio.Event()
    serve = _run_api_server(_HOST, port, "ERROR", runtime, shutdown, api_socket_holder=control_socket)
    api = asyncio.create_task(serve)
    try:
        async with httpx.AsyncClient(trust_env=False) as client:
            assert (await client.get(f"http://{_HOST}:{port}/api/health")).status_code == 200
            process.kill()
            await process.wait()
            with pytest.raises(RuntimeError, match="returned while application shutdown was not requested"):
                await asyncio.wait_for(api, timeout=5)
        replacement = await _start_holder(control_socket, port)
        try:
            await _wait_for_control_socket(replacement, control_socket)
            with borrow_listening_sockets(control_socket) as borrowed:
                assert borrowed.sockets[0].getsockname() == (_HOST, port)
        finally:
            await _terminate(replacement)
    finally:
        if not api.done():
            shutdown.set()
            await asyncio.wait_for(api, timeout=5)


async def test_loopback_startup_rejects_a_wildcard_holder(
    control_socket: Path,
    unused_tcp_port: int,
    tmp_path: Path,
) -> None:
    """Neither the health probes nor the dashboard may borrow an external listener for a loopback bind."""
    host = "0.0.0.0"  # noqa: S104
    process = await _start_holder(control_socket, unused_tcp_port, host)
    try:
        await _wait_for_control_socket(process, control_socket)
        mismatch = r"--api-host 127\.0\.0\.1 is loopback, but the API socket holder"
        with (
            pytest.raises(PermanentStartupError, match=mismatch),
            serve_startup_probes(_HOST, unused_tcp_port, detail="Waiting for pairing", socket_holder=control_socket),
        ):
            pytest.fail("Started probes on the wildcard listener")

        paths = resolve_primary_runtime_paths(config_path=tmp_path / "config.yaml", process_env={})
        api_main.initialize_api_app(api_main.app, paths)
        runtime = _MultiAgentOrchestrator(runtime_paths=paths, config=Config())
        with pytest.raises(PermanentStartupError, match=mismatch):
            await _run_api_server(
                _HOST,
                unused_tcp_port,
                "ERROR",
                runtime,
                asyncio.Event(),
                api_socket_holder=control_socket,
            )
        with borrow_listening_sockets(control_socket, api_host=host) as borrowed:
            assert borrowed.sockets[0].getsockname() == (host, unused_tcp_port)
    finally:
        await _terminate(process)
