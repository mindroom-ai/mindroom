"""The embedded FalkorDB server starts, keeps data across restarts, stops, and never outlives a crashed runtime."""

from __future__ import annotations

import asyncio
import shutil
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, Mock, patch

import psutil
import pytest
import redislite
from falkordb.asyncio import FalkorDB
from redis.asyncio import Redis
from redis.exceptions import BusyLoadingError

from mindroom.knowledge_graph import embedded_server
from mindroom.knowledge_graph.embedded_server import EmbeddedServer, start_embedded_server


async def _query(socket_path: str, query: str) -> list[list[object]]:
    db = FalkorDB(unix_socket_path=socket_path)
    try:
        return (await db.select_graph("probe").query(query)).result_set
    finally:
        await db.connection.aclose()


def _stopped(pid: int) -> bool:
    return not psutil.pid_exists(pid) or psutil.Process(pid).status() == psutil.STATUS_ZOMBIE


@pytest.mark.asyncio
async def test_server_answers_and_stops_cleanly(tmp_path: Path) -> None:
    """A started server answers graph queries; stopping it ends the process and removes its socket."""
    server = await start_embedded_server(tmp_path)
    pid = server.process.pid
    try:
        assert await _query(server.socket_path, "RETURN 1") == [[1]]
        assert Path(server.socket_path).parent.stat().st_mode & 0o777 == 0o700
    finally:
        await server.stop()

    assert _stopped(pid)
    assert not Path(server.socket_path).exists()


@pytest.mark.asyncio
async def test_graph_data_survives_a_restart(tmp_path: Path) -> None:
    """Data written before a stop is there after the next start."""
    server = await start_embedded_server(tmp_path)
    await _query(server.socket_path, "CREATE (:Fact {text: 'Alice leads Atlas'})")
    await server.stop()

    restarted = await start_embedded_server(tmp_path)
    try:
        assert await _query(restarted.socket_path, "MATCH (f:Fact) RETURN f.text") == [["Alice leads Atlas"]]
    finally:
        await restarted.stop()


@pytest.mark.asyncio
async def test_server_left_by_a_crash_is_stopped_before_the_next_start(tmp_path: Path) -> None:
    """Two servers must never write one database file, even when an upgrade moved the binary the old one runs from."""
    old_install = tmp_path / "old-install"
    old_install.mkdir()
    old_binary = old_install / "redis-server"
    shutil.copy2(redislite.__redis_executable__, old_binary)
    db_dir = tmp_path / "db"
    with patch.object(redislite, "__redis_executable__", str(old_binary)):
        orphan = await start_embedded_server(db_dir)
    try:
        successor = await start_embedded_server(db_dir)
        try:
            assert _stopped(orphan.process.pid)
            assert await _query(successor.socket_path, "RETURN 1") == [[1]]
        finally:
            await successor.stop()
    finally:
        await orphan.stop()


@pytest.mark.asyncio
async def test_a_server_still_loading_its_data_is_waited_for(tmp_path: Path) -> None:
    """A large database takes a while to load after a restart; the start waits instead of killing it."""
    loading = BusyLoadingError("Redis is loading the dataset in memory")
    with patch.object(Redis, "ping", AsyncMock(side_effect=[loading, loading, True])):
        server = await start_embedded_server(tmp_path)
    try:
        assert server.process.returncode is None
    finally:
        await server.stop()


@pytest.mark.asyncio
async def test_loading_replies_extend_startup_past_the_silent_socket_cap(tmp_path: Path) -> None:
    """Real Redis probes surface each LOADING reply and wait past the cap, even if the log grows too."""
    log_path = tmp_path / "server.log"
    ready_at = 310.0
    ticks = count(step=5)
    now = 0.0
    loading_replies: list[float] = []

    def tick() -> float:
        nonlocal now
        now = float(next(ticks))
        return now

    async def respond(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            while header := await reader.readline():
                # Consume the full RESP request, including the client's handshake commands.
                args = []
                for _ in range(int(header[1:])):
                    length = int((await reader.readline())[1:])
                    args.append((await reader.readexactly(length + 2))[:-2])
                match args[0]:
                    case b"HELLO":
                        reply = b"%1\r\n+proto\r\n:3\r\n"
                    case b"CLIENT":
                        reply = b"+OK\r\n"
                    case b"PING" if now < ready_at:
                        loading_replies.append(now)
                        with log_path.open("a", encoding="utf-8") as log:
                            log.write("* Loading append-only file\n")
                        reply = b"-LOADING FalkorDB is loading the dataset in memory\r\n"
                    case b"PING":
                        reply = b"+PONG\r\n"
                    case _:
                        pytest.fail(f"Unexpected Redis command: {args!r}")
                writer.write(reply)
        finally:
            writer.close()

    with TemporaryDirectory(prefix="kg-loading-") as socket_dir:
        socket = str(Path(socket_dir) / "redis.sock")
        server = EmbeddedServer(Mock(spec=asyncio.subprocess.Process, returncode=None), socket)
        async with await asyncio.start_unix_server(respond, socket):
            with (
                patch.object(embedded_server, "monotonic", side_effect=tick),
                patch.object(embedded_server, "_POLL_SECONDS", 0),
                patch.object(embedded_server, "_PING_TIMEOUT_SECONDS", 0.5),
            ):
                await embedded_server._wait_until_ready(server, log_path, has_persisted_data=True, log_offset=0)

    assert loading_replies[-1] > 300
    assert len(loading_replies) == len(set(loading_replies)), "redis-py retried within a single readiness probe"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("persisted", "growing_log", "ready_at", "expected_seconds"),
    [
        (True, False, 21, None),
        (False, True, 21, None),
        (False, False, None, 15),
        (True, False, None, 120),
        (False, True, None, 300),
    ],
)
async def test_startup_waits_for_the_socket_but_is_bounded(
    tmp_path: Path,
    persisted: bool,
    growing_log: bool,
    ready_at: int | None,
    expected_seconds: int | None,
) -> None:
    """Persisted data or active logs buy time before the socket exists; neither allows an endless wait."""
    socket = tmp_path / "falkordb.sock"
    log_path = tmp_path / "server.log"
    process = Mock(spec=asyncio.subprocess.Process, returncode=None)
    server = EmbeddedServer(process=process, socket_path=str(socket))
    ticks = count()

    def tick() -> float:
        now = next(ticks)
        if growing_log and now % 10 == 0:
            with log_path.open("a", encoding="utf-8") as log:
                log.write("* Loading append-only file\n")
        if now == ready_at:
            socket.touch()
        return float(now)

    with (
        patch.object(embedded_server, "monotonic", side_effect=tick),
        patch.object(embedded_server, "_POLL_SECONDS", 0),
        patch.object(Redis, "ping", AsyncMock(return_value=True)) as ping,
    ):
        if expected_seconds is None:
            await embedded_server._wait_until_ready(server, log_path, has_persisted_data=persisted, log_offset=0)
            ping.assert_awaited_once()
        else:
            with pytest.raises(RuntimeError, match=f"did not start within {expected_seconds} seconds"):
                await embedded_server._wait_until_ready(server, log_path, has_persisted_data=persisted, log_offset=0)
            ping.assert_not_awaited()
            assert next(ticks) == expected_seconds + 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("persisted", "ready_at", "expected_seconds"),
    [(True, 125, None), (True, None, 300), (False, None, 15)],
)
async def test_a_silent_socket_only_extends_the_timeout_for_persisted_data(
    tmp_path: Path,
    persisted: bool,
    ready_at: float | None,
    expected_seconds: int | None,
) -> None:
    """A probe really times out on a silent Unix socket; advance the startup clock without waiting minutes."""
    now = 0.0
    connections: list[asyncio.StreamWriter] = []

    def respond(_reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        connections.append(writer)
        if ready_at is not None and now >= ready_at:
            writer.write(b"+PONG\r\n")

    with TemporaryDirectory(prefix="kg-probe-") as socket_dir:
        socket = str(Path(socket_dir) / "redis.sock")

        async def ping() -> bool:
            nonlocal now
            reader, writer = await asyncio.open_unix_connection(socket)
            try:
                return await reader.readline() == b"+PONG\r\n"
            finally:
                writer.close()
                now += 5

        server = EmbeddedServer(Mock(spec=asyncio.subprocess.Process, returncode=None), socket)
        log_path = tmp_path / "server.log"
        async with await asyncio.start_unix_server(respond, socket):
            try:
                with (
                    patch.object(embedded_server, "monotonic", side_effect=lambda: now),
                    patch.object(embedded_server, "_PING_TIMEOUT_SECONDS", 0.02),
                    patch.object(embedded_server, "_POLL_SECONDS", 0),
                    patch.object(Redis, "ping", side_effect=ping),
                ):
                    startup = embedded_server._wait_until_ready(
                        server,
                        log_path,
                        has_persisted_data=persisted,
                        log_offset=0,
                    )
                    if expected_seconds is None:
                        await startup
                    else:
                        with pytest.raises(RuntimeError, match=f"did not start within {expected_seconds} seconds"):
                            await startup
                        assert now == expected_seconds
            finally:
                for writer in connections:
                    writer.close()


@pytest.mark.parametrize(
    ("files", "persisted"),
    [
        ([], False),
        ([("appendonlydir/appendonly.aof.manifest", b"base file"), ("dump.rdb", b"")], False),
        ([("appendonlydir/empty.aof", b"")], False),
        ([("appendonlydir/appendonly.aof.1.base.rdb", b"data")], True),
        ([("appendonlydir/appendonly.aof.1.incr.aof", b"data")], True),
        ([("dump.rdb", b"data")], True),
    ],
)
def test_only_nonempty_persistence_files_extend_startup(
    tmp_path: Path,
    files: list[tuple[str, bytes]],
    persisted: bool,
) -> None:
    """An empty append-only directory or manifest does not turn a cold start into a warm start."""
    (tmp_path / "appendonlydir").mkdir()
    for path, data in files:
        (tmp_path / path).write_bytes(data)
    assert embedded_server._has_persisted_data(tmp_path) is persisted


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("new_log", "detail"),
    [
        (b"redis # Bad AOF: \xff\nredis * Exiting\n", ": redis # Bad AOF: \ufffd"),
        (b"redis # Outside tail\n" + b" " * 4096 + b"\nredis * Exiting\n\n", ": redis * Exiting"),
        (b"redis * Exiting\n\n", ": redis * Exiting"),
        (b"", ""),
    ],
)
async def test_early_exit_includes_only_this_launchs_log_reason(tmp_path: Path, new_log: bytes, detail: str) -> None:
    """Only current-launch log bytes count; warn even if Redis logged invalid UTF-8."""
    log_path = tmp_path / "server.log"
    log_path.write_bytes(b"redis # Previous run\n")

    async def spawn(*_args: object, **_kwargs: object) -> asyncio.subprocess.Process:
        with log_path.open("ab") as log:
            log.write(new_log)
        return Mock(spec=asyncio.subprocess.Process, returncode=1)

    with (
        patch.object(asyncio, "create_subprocess_exec", side_effect=spawn),
        pytest.raises(RuntimeError, match="exited at startup") as failure,
    ):
        await start_embedded_server(tmp_path)
    assert str(failure.value) == f"The embedded knowledge graph database exited at startup{detail}; see {log_path}"
