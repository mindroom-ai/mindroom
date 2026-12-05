"""The embedded FalkorDB server behind the knowledge graph.

MindRoom runs falkordblite's bundled ``redis-server`` with the FalkorDB module as its own child process, because
falkordblite's clients leave the server running when they close, so it outlived the process and a restart started a
second server on the same database file.
The server opens no TCP port and listens on a Unix socket in a private ``0700`` temporary directory.
"""

from __future__ import annotations

import asyncio
import contextlib
import shutil
import tempfile
from dataclasses import dataclass
from os import SEEK_END
from pathlib import Path
from stat import S_ISREG
from time import monotonic

from mindroom.logging_config import get_logger

__all__ = ["EmbeddedServer", "start_embedded_server"]

logger = get_logger(__name__)

_PIDFILE = "server.pid"
_READY_TIMEOUT_SECONDS = 15.0
_PERSISTED_READY_TIMEOUT_SECONDS = 120.0
_MAX_READY_TIMEOUT_SECONDS = 300.0
_STOP_TIMEOUT_SECONDS = 10.0
_POLL_SECONDS = 0.05
_PING_TIMEOUT_SECONDS = 5.0
_LOG_TAIL_BYTES = 4096


@dataclass
class EmbeddedServer:
    """A running embedded server and the socket it listens on."""

    process: asyncio.subprocess.Process
    socket_path: str

    async def stop(self) -> None:
        """Stop the server, waiting for its final write, and remove its socket directory."""
        cancellation: asyncio.CancelledError | None = None
        if self.process.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                self.process.terminate()
        deadline: float | None = asyncio.get_running_loop().time() + _STOP_TIMEOUT_SECONDS
        # Finish in this task: the graph loop's shutdown also cancels shielded child tasks.
        while self.process.returncode is None:
            try:
                async with asyncio.timeout_at(deadline):
                    await self.process.wait()
            except asyncio.CancelledError as exc:
                cancellation = exc
            except TimeoutError:
                # Redis refuses to exit when its final save fails; the append-only file already holds every write.
                logger.warning("Embedded knowledge graph database did not stop; killing it", pid=self.process.pid)
                with contextlib.suppress(ProcessLookupError):
                    self.process.kill()
                deadline = None
        shutil.rmtree(Path(self.socket_path).parent, ignore_errors=True)
        if cancellation is not None:
            raise cancellation


def _has_persisted_data(db_dir: Path) -> bool:
    appendonly_dir = db_dir / "appendonlydir"
    for path in (db_dir / "dump.rdb", *appendonly_dir.glob("*.rdb"), *appendonly_dir.glob("*.aof")):
        with contextlib.suppress(FileNotFoundError):
            stat = path.stat()
            if S_ISREG(stat.st_mode) and stat.st_size > 0:
                return True
    return False


async def start_embedded_server(db_dir: Path) -> EmbeddedServer:
    """Start the server for the database in ``db_dir`` once a server a crashed runtime left there has stopped."""
    # why-lazy: falkordblite ships with the optional knowledge_graph extra.
    from redislite import __falkordb_module__, __redis_executable__  # noqa: PLC0415

    db_dir.mkdir(parents=True, exist_ok=True)
    await asyncio.to_thread(_stop_orphaned_server, db_dir, __redis_executable__)
    # Check before spawning: a fresh server can create appendonlydir during startup.
    has_persisted_data = _has_persisted_data(db_dir)
    log_path = db_dir / "server.log"
    previous_log = _log_progress(log_path)
    log_offset = previous_log[0] if previous_log is not None else 0
    socket_dir = Path(tempfile.mkdtemp(prefix="mindroom-kg-"))
    socket_path = socket_dir / "falkordb.sock"
    server = None
    try:
        process = await asyncio.create_subprocess_exec(
            __redis_executable__,
            *("--port", "0"),
            *("--unixsocket", str(socket_path)),
            *("--unixsocketperm", "700"),
            *("--dir", str(db_dir)),
            *("--save", ""),
            *("--appendonly", "yes"),
            *("--appendfsync", "everysec"),
            *("--pidfile", str(db_dir / _PIDFILE)),
            *("--logfile", str(log_path)),
            *("--loadmodule", __falkordb_module__),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        server = EmbeddedServer(process=process, socket_path=str(socket_path))
        await _wait_until_ready(server, log_path, has_persisted_data=has_persisted_data, log_offset=log_offset)
    except BaseException:
        if server is None:
            shutil.rmtree(socket_dir, ignore_errors=True)
        else:
            await server.stop()
        raise
    return server


def _log_progress(log_path: Path) -> tuple[int, int] | None:
    try:
        stat = log_path.stat()
    except OSError:
        return None
    return stat.st_size, stat.st_mtime_ns


def _last_log_warning(log_path: Path, offset: int) -> str:
    """Find the last Redis warning (marked #) or nonempty line from this launch."""
    try:
        with log_path.open("rb") as log:
            log.seek(max(offset, log.seek(0, SEEK_END) - _LOG_TAIL_BYTES))
            lines = [line.strip() for line in log.read(_LOG_TAIL_BYTES).splitlines() if line.strip()]
    except OSError:
        return ""
    warning = next((line for line in reversed(lines) if b" # " in line), lines[-1] if lines else b"")
    return warning.decode("utf-8", errors="replace")[:200]


async def _wait_until_ready(
    server: EmbeddedServer,
    log_path: Path,
    *,
    has_persisted_data: bool,
    log_offset: int,
) -> None:
    from redis.asyncio import Redis  # noqa: PLC0415
    from redis.asyncio.retry import Retry  # noqa: PLC0415
    from redis.backoff import NoBackoff  # noqa: PLC0415
    from redis.exceptions import BusyLoadingError, RedisError  # noqa: PLC0415
    from redis.exceptions import TimeoutError as RedisTimeoutError  # noqa: PLC0415

    started = monotonic()
    # Redis can replay a large persisted database without logging progress or answering on its socket.
    deadline = started + (_PERSISTED_READY_TIMEOUT_SECONDS if has_persisted_data else _READY_TIMEOUT_SECONDS)
    cap = started + _MAX_READY_TIMEOUT_SECONDS
    last_log = _log_progress(log_path)
    while True:
        if server.process.returncode is not None:
            warning = _last_log_warning(log_path, log_offset)
            detail = f": {warning}" if warning else ""
            msg = f"The embedded knowledge graph database exited at startup{detail}; see {log_path}"
            raise RuntimeError(msg)
        now = monotonic()
        log = _log_progress(log_path)
        if log is not None and log != last_log:
            deadline = max(deadline, min(cap, now + _READY_TIMEOUT_SECONDS))
        last_log = log
        if now >= deadline:
            msg = f"The embedded knowledge graph database did not start within {deadline - started:.0f} seconds"
            raise RuntimeError(msg)
        if Path(server.socket_path).exists():
            # Let the readiness loop see LOADING directly instead of having redis-py retry it.
            client = Redis(
                unix_socket_path=server.socket_path,
                socket_timeout=_PING_TIMEOUT_SECONDS,
                retry=Retry(NoBackoff(), 0),
            )
            try:
                async with asyncio.timeout(min(_PING_TIMEOUT_SECONDS, deadline - now)):
                    if await client.ping():
                        return
            except (BusyLoadingError, RedisTimeoutError, TimeoutError) as exc:
                # Only explicit LOADING can extend startup past the cap; silence may be a hung cold start.
                loading = isinstance(exc, BusyLoadingError)
                if loading or has_persisted_data:
                    extension = monotonic() + _READY_TIMEOUT_SECONDS
                    deadline = max(deadline, extension if loading else min(cap, extension))
            except (OSError, RedisError):
                pass
            finally:
                await client.aclose()
        await asyncio.sleep(_POLL_SECONDS)


def _stop_orphaned_server(db_dir: Path, executable: str) -> None:
    """Stop a server that a crashed runtime left running on this database, so two never write one file."""
    from psutil import Error as PsutilError  # noqa: PLC0415
    from psutil import Process, TimeoutExpired  # noqa: PLC0415

    try:
        pid = int((db_dir / _PIDFILE).read_text(encoding="utf-8").strip())
        process = Process(pid)
        # A recycled PID belongs to another program or another database; only this database's server is stopped.
        # The binary path is not compared, because an upgrade moves it while the old server keeps running.
        is_this_server = process.name() == Path(executable).name and Path(process.cwd()).resolve() == db_dir.resolve()
    except (FileNotFoundError, ValueError, PsutilError):
        return
    if not is_this_server:
        return
    logger.warning("Stopping an embedded knowledge graph database left by a previous run", pid=pid)
    process.terminate()
    try:
        process.wait(_STOP_TIMEOUT_SECONDS)
    except TimeoutExpired:
        process.kill()
        process.wait(_STOP_TIMEOUT_SECONDS)
