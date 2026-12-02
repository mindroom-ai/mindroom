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

from mindroom.api.api_socket_holder import borrow_listening_sockets
from mindroom.api.startup_probes import serve_startup_probes
from mindroom.orchestrator import _SignalAwareUvicornServer
from mindroom.runtime_state import clear_api_server_address, get_api_server_address

_HOST = "127.0.0.1"
pytestmark = pytest.mark.asyncio


@pytest.fixture
def control_socket() -> Iterator[Path]:
    """Leave room for the holder's temporary socket under the Unix path limit."""
    with TemporaryDirectory(dir="/tmp", prefix="mr-api-") as directory:
        yield Path(directory) / "holder.sock"


async def _start_holder(control_socket: Path, port: int, host: str = _HOST) -> asyncio.subprocess.Process:
    return await asyncio.create_subprocess_exec(
        sys.executable,
        "-P",
        "-s",
        "-m",
        "mindroom.api.api_socket_holder",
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
        while not control_socket.is_socket():
            if process.returncode is not None:
                _, stderr = await process.communicate()
                pytest.fail(stderr.decode())
            await asyncio.sleep(0.01)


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
    with ExitStack() as stack:
        sockets = [stack.enter_context(sock) for sock in borrow_listening_sockets(control_socket)]
        task = asyncio.create_task(server.serve(sockets=sockets))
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

        [witness] = borrow_listening_sockets(control_socket)
        with witness:
            assert not os.get_blocking(witness.fileno())
            with serve_startup_probes(_HOST, port, detail="Waiting for pairing", socket_holder=control_socket):
                assert os.get_blocking(witness.fileno())
                assert (await client.get("/api/health")).status_code == 200
                ready = await client.get("/api/ready")
                assert ready.status_code == 503
                assert ready.json()["detail"] == "Waiting for pairing"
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
        async with asyncio.timeout(10):
            while control_socket.lstat().st_ino == stale_inode:
                assert process.returncode is None
                await asyncio.sleep(0.01)
        with ExitStack() as sockets:
            addresses = {
                sockets.enter_context(sock).getsockname()[:2] for sock in borrow_listening_sockets(control_socket)
            }
            assert (_HOST, unused_tcp_port) in addresses
            if socket.has_ipv6 and any(info[0] == socket.AF_INET6 for info in socket.getaddrinfo("localhost", 0)):
                assert ("::1", unused_tcp_port) in addresses
    finally:
        await _terminate(process)
    assert not control_socket.exists()
