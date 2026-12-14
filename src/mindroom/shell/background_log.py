"""Bounded live log files, rotation/sweeping, and status trailers for auto-backgrounded shell runs."""

from __future__ import annotations

import asyncio
import contextlib
import os
import re
import signal
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO, Literal

from mindroom.background_tasks import wait_for_future_until_complete
from mindroom.path_confinement import open_directory_within_root, open_regular_file_at, sweep_generated_output

if TYPE_CHECKING:
    from collections.abc import Iterator
    from concurrent.futures import Future
    from typing import Self

    from mindroom.shell.output import ShellOutputBuffer

__all__ = [
    "BackgroundLogPolicy",
    "BackgroundLogWriter",
    "StopReason",
    "format_log_trailer",
]

_LOG_MAX_BYTES = 4 * 1024 * 1024
_BACKGROUND_LOG_NAME_RE = re.compile(r"^\d+-(?:[0-9a-f]{8}|[0-9a-f]{32})\.log$")
# A synchronous stop can join these jobs without needing the event loop to advance.
_LOG_IO = ThreadPoolExecutor(thread_name_prefix="shell-log")

StopReason = Literal["timeout", "scope_ended", "stopped"]


@dataclass(frozen=True)
class BackgroundLogPolicy:
    """Where and how much output an auto-backgrounded shell command writes to its live log."""

    log_dir: str
    display_root: str | None = None
    max_bytes: int = _LOG_MAX_BYTES

    @classmethod
    def from_payload(cls, payload: object) -> BackgroundLogPolicy | None:
        """Validate the optional serialized log policy sent to the supervisor."""
        if payload is None:
            return None
        if not isinstance(payload, dict):
            msg = "Invalid background shell log policy."
            raise TypeError(msg)
        log_dir = payload.get("log_dir")
        display_root = payload.get("display_root")
        max_bytes = payload.get("max_bytes", _LOG_MAX_BYTES)
        if (
            not isinstance(log_dir, str)
            or not log_dir
            or (display_root is not None and not isinstance(display_root, str))
            or not isinstance(max_bytes, int)
            or isinstance(max_bytes, bool)
            or max_bytes <= 0
        ):
            msg = "Invalid background shell log policy."
            raise ValueError(msg)
        return cls(log_dir=log_dir, display_root=display_root, max_bytes=max_bytes)


class _LogFile:
    """Worker-side file sink, used only by ordered I/O jobs."""

    def __init__(self, file: BinaryIO) -> None:
        self._file = file
        self.failed = False

    def write(self, data: bytearray) -> Self:
        if data and not self.failed:
            try:
                self._file.write(data)
                self._file.flush()
            except OSError:
                self.failed = True
            except BaseException:
                self.finish()
                raise
        return self

    def finish(self, trailer: str | None = None) -> None:
        """Write an optional status trailer and close the log file once."""
        try:
            if trailer is not None:
                self._file.write(trailer.encode("utf-8"))
                self._file.flush()
        except OSError:
            pass
        finally:
            with contextlib.suppress(OSError):
                self._file.close()


@contextlib.contextmanager
def _open_log_dir(log_dir: Path) -> Iterator[int]:
    root, relative_dir = (
        (log_dir.parent.parent, Path(".mindroom", log_dir.name))
        if log_dir.parent.name == ".mindroom"
        else (log_dir.parent, Path(log_dir.name))
    )
    root.mkdir(parents=True, exist_ok=True)
    root_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        with open_directory_within_root(root_fd, relative_dir, create=True, mode=0o700) as dir_fd:
            if os.fstat(dir_fd).st_uid != os.geteuid():
                msg = f"Shell log directory is not owned by the current user: {log_dir}"
                raise PermissionError(msg)
            yield dir_fd
    finally:
        os.close(root_fd)


def _open_seeded_log(log_path: Path, active_paths: set[str], seed: bytearray) -> _LogFile:
    """Create and seed a private log, sweeping expired generated logs using the pinned directory."""
    log_dir, filename = log_path.parent, log_path.name
    with _open_log_dir(log_dir) as dir_fd:
        file_fd = open_regular_file_at(dir_fd, filename, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        try:
            active_names = {Path(path).name for path in active_paths if Path(path).parent == log_dir} | {filename}
            sweep_generated_output(dir_fd, name_pattern=_BACKGROUND_LOG_NAME_RE, active_names=active_names)
            stream = os.fdopen(file_fd, "wb")
        except BaseException:
            os.close(file_fd)
            raise
    return _LogFile(stream).write(seed)


def _log_seed(stdout_buf: ShellOutputBuffer, stderr_buf: ShellOutputBuffer) -> Iterator[str]:
    """Snapshot buffered foreground stdout and stderr in log order, on the event loop."""
    prev_ended_newline = True
    for buf, stream in ((stdout_buf, ""), (stderr_buf, "stderr")):
        raw = buf.text()
        if not raw:
            continue
        if not prev_ended_newline:
            yield "\n"
        notice, _ = buf.render_parts(tail=None, stream=stream)
        yield f"{notice}\n{raw}" if notice else raw
        prev_ended_newline = raw.endswith("\n")


def _finish_queued_log(
    previous: Future[_LogFile],
    pending: bytearray,
    trailer: str | None,
) -> None:
    # The preceding job was submitted first. Neither job needs the loop, even during synchronous stop.
    try:
        log = previous.result()
    except Exception:
        return  # No descriptor survived the failed job; adoption still sees open failures.
    log.write(pending).finish(trailer)


class BackgroundLogWriter:
    """One ordered writer per log, with pending body bytes bounded by the log's lifetime cap."""

    def __init__(
        self,
        policy: BackgroundLogPolicy,
        *,
        pid: int,
        handle: str,
        active_paths: set[str],
        stdout_buf: ShellOutputBuffer,
        stderr_buf: ShellOutputBuffer,
    ) -> None:
        self.path = Path(policy.log_dir) / f"{pid}-{handle.removeprefix('shell:')}.log"
        self._max_bytes = self._remaining = policy.max_bytes
        seed = bytearray()
        for text in _log_seed(stdout_buf, stderr_buf):
            seed.extend(self._encode(text))
        self._pending = bytearray()
        self._work = _LOG_IO.submit(_open_seeded_log, self.path, active_paths, seed)
        self._flushing = self._ready = asyncio.wrap_future(self._work)
        self._closing: Future[None] | None = None
        self._ready.add_done_callback(self._flushed)

    @property
    def closed(self) -> bool:
        """Return whether the final batch and close have completed."""
        return self._closing is not None and self._closing.done()

    async def wait_ready(self) -> None:
        """Wait for the directory, file and seed; adoption cleanup owns a cancelled open."""
        await asyncio.shield(self._ready)

    def write(self, text: str) -> None:
        """Accept decoded body text without blocking either pipe reader."""
        if self._closing is None and (data := self._encode(text)):
            self._pending.extend(data)
            self._flush_pending()

    def _encode(self, text: str) -> bytes:
        if self._remaining < 0 or not text:
            return b""
        data = text.encode("utf-8", errors="replace")
        if len(data) <= self._remaining:
            self._remaining -= len(data)
            return data
        clipped = data[: self._remaining].decode("utf-8", errors="ignore").encode("utf-8")
        self._remaining = -1
        limit = (
            f"{self._max_bytes // (1024 * 1024)} MiB"
            if self._max_bytes % (1024 * 1024) == 0
            else f"{self._max_bytes} bytes"
        )
        notice = f"\n[Log truncated at {limit} limit; command output continues without being logged.]\n"
        return clipped + notice.encode()

    def _flushed(self, done: asyncio.Future[_LogFile]) -> None:
        if done.exception() is None:
            self._flush_pending()

    def _flush_pending(self) -> None:
        if self._closing is not None or not self._pending or not self._flushing.done():
            return
        if self._flushing.exception() is not None:
            return
        log = self._flushing.result()
        data, self._pending = self._pending, bytearray()
        if log.failed:
            self._remaining = -1
        else:
            self._work = _LOG_IO.submit(log.write, data)
            self._flushing = asyncio.wrap_future(self._work)
            self._flushing.add_done_callback(self._flushed)

    def seal(self, trailer: str | None) -> Future[None]:
        """Stop accepting output and queue one final flush, trailer and close."""
        if self._closing is None:
            pending, self._pending = self._pending, bytearray()
            self._closing = _LOG_IO.submit(_finish_queued_log, self._work, pending, trailer)
        return self._closing

    async def wait_closed(self) -> None:
        """Wait for all accepted log I/O even when the caller is cancelled."""
        if self._closing is not None:
            await wait_for_future_until_complete(asyncio.wrap_future(self._closing))

    def finish(self, trailer: str | None = None) -> None:
        """Flush and close synchronously when stopping a process without an async cleanup."""
        self.seal(trailer).result()


def format_log_trailer(
    return_code: int | None,
    *,
    stop_reason: StopReason | None,
    max_runtime_seconds: float | None,
) -> str:
    """Return the final status line appended when a backgrounded process stops or exits."""
    if stop_reason == "scope_ended":
        return "\n[MindRoom: stopped when turn ended]\n"
    if stop_reason == "stopped":
        return "\n[MindRoom: stopped]\n"
    rc = -signal.SIGKILL if return_code is None else return_code
    if stop_reason == "timeout" and max_runtime_seconds is not None:
        return f"\n[MindRoom: stopped after {max_runtime_seconds:g}s timeout (exit code {rc})]\n"
    if rc < 0:
        return f"\n[MindRoom: killed by signal {-rc} (exit code {rc})]\n"
    return f"\n[MindRoom: exited with code {rc}]\n"
