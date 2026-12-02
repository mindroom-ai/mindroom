"""Exercise the static-runner port holder across real API socket lifetimes."""

import asyncio
import errno
import socket
import sys
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from stat import S_IMODE
from tempfile import TemporaryDirectory

import httpx
import pytest
import pytest_asyncio
import uvicorn
from fastapi import FastAPI

from mindroom.api.startup_probes import serve_startup_probes
from mindroom.orchestrator import _SignalAwareUvicornServer
from mindroom.runtime_state import clear_api_server_address, get_api_server_address

_HOST = "127.0.0.1"
pytestmark = pytest.mark.asyncio


@pytest.fixture
def uds() -> Iterator[Path]:
    """Keep the socket path short enough for both macOS and Linux."""
    with TemporaryDirectory(dir="/tmp", prefix="mr-api-") as directory:
        yield Path(directory) / "socket" / "api.sock"


@pytest_asyncio.fixture
async def proxy(uds: Path, unused_tcp_port: int) -> AsyncIterator[int]:
    """Start the actual sidecar command with no upstream."""
    port = unused_tcp_port
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-P",
        "-s",
        "-m",
        "mindroom.api.tcp_uds_proxy",
        "--listen-host",
        _HOST,
        "--listen-port",
        str(port),
        "--uds",
        str(uds),
    )
    try:
        async with asyncio.timeout(10):
            while True:
                assert process.returncode is None
                try:
                    _, writer = await asyncio.open_connection(_HOST, port)
                except ConnectionRefusedError:
                    await asyncio.sleep(0.01)
                else:
                    writer.close()
                    await writer.wait_closed()
                    break
        yield port
    finally:
        if process.returncode is None:
            process.terminate()
            try:
                assert await asyncio.wait_for(process.wait(), timeout=5) == 0
            finally:
                if process.returncode is None:
                    process.kill()
                    await process.wait()


def _assert_reserved(port: int) -> None:
    with socket.socket() as contender:
        contender.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        contender.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
        with pytest.raises(OSError, check=lambda error: error.errno == errno.EADDRINUSE):
            contender.bind((_HOST, port))


async def test_tcp_port_stays_reserved_across_api_restarts(proxy: int, uds: Path) -> None:
    """Probes and two real Uvicorn lifetimes use the same listener, which never yields the TCP port."""
    app = FastAPI()

    @app.get("/api/ready")
    async def ready() -> dict[str, bool]:
        return {"ready": True}

    published = asyncio.Queue[tuple[str, int]]()

    async def on_started(host: str, port: int) -> None:
        published.put_nowait((host, port))

    async with httpx.AsyncClient(base_url=f"http://{_HOST}:{proxy}", trust_env=False) as client:
        _assert_reserved(proxy)
        with pytest.raises((httpx.RemoteProtocolError, httpx.ReadError)):
            await client.get("/api/health")

        uds.parent.mkdir()
        with socket.socket(socket.AF_UNIX) as stale:
            stale.bind(str(uds))
        with pytest.raises((httpx.RemoteProtocolError, httpx.ReadError)):
            await client.get("/api/health")
        with serve_startup_probes(_HOST, proxy, detail="Waiting for pairing", uds=uds):
            assert S_IMODE(uds.stat().st_mode) == 0o600
            assert (await client.get("/api/health")).status_code == 200
            readiness = await client.get("/api/ready")
            assert readiness.status_code == 503
            assert readiness.json()["detail"] == "Waiting for pairing"
        assert not uds.exists()

        for _ in range(2):
            shutdown = asyncio.Event()
            server = _SignalAwareUvicornServer(
                uvicorn.Config(app, host=_HOST, port=proxy, uds=str(uds), log_level="error", ws="websockets-sansio"),
                shutdown,
                on_started=on_started,
            )
            task = asyncio.create_task(server.serve())
            try:
                assert await asyncio.wait_for(published.get(), timeout=5) == (_HOST, proxy)
                address = get_api_server_address()
                assert address is not None
                assert (address.host, address.port) == (_HOST, proxy)
                assert S_IMODE(uds.stat().st_mode) == 0o600
                assert (await client.get("/api/ready")).json() == {"ready": True}
            finally:
                shutdown.set()
                try:
                    await asyncio.wait_for(task, timeout=5)
                finally:
                    clear_api_server_address()
            assert not uds.exists()
            _assert_reserved(proxy)
            with pytest.raises((httpx.RemoteProtocolError, httpx.ReadError)):
                await client.get("/api/health")


async def test_proxy_preserves_half_close(proxy: int, uds: Path) -> None:
    """An upstream that waits for client EOF can still send a response before closing."""

    async def reverse_at_eof(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        async with asyncio.timeout(5):
            try:
                writer.write((await reader.read())[::-1])
                await writer.drain()
            finally:
                writer.close()
                await writer.wait_closed()

    uds.parent.mkdir()
    async with await asyncio.start_unix_server(reverse_at_eof, uds):
        reader, writer = await asyncio.open_connection(_HOST, proxy)
        try:
            writer.write(b"request")
            writer.write_eof()
            assert await asyncio.wait_for(reader.read(), timeout=5) == b"tseuqer"
        finally:
            writer.close()
            await writer.wait_closed()
