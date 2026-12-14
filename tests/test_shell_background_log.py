"""Lifecycle and event-loop regressions for background shell logs."""

from __future__ import annotations

import asyncio
import contextlib
import os
import socket
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
import pytest_asyncio

from mindroom.path_confinement import open_regular_file_at, sweep_generated_output
from mindroom.shell import background_log
from mindroom.shell.background_log import BackgroundLogPolicy
from mindroom.shell.background_scope import shell_background_scope
from mindroom.shell.registry import ProcessRegistry
from mindroom.shell.runner import ActiveCommand, run_foreground
from tests.test_shell_async import _parse_background_receipt, _wait_for_log_marker, _workspace_shell_entrypoint

if TYPE_CHECKING:
    import re
    from collections.abc import AsyncIterator, Iterator
    from typing import BinaryIO


_MINIMAL_ENV = {"PATH": os.environ.get("PATH", os.defpath)}


@pytest_asyncio.fixture
async def registry() -> AsyncIterator[ProcessRegistry]:
    """Clean up registered processes on the event loop even if an assertion fails."""
    records = ProcessRegistry()
    try:
        yield records
    finally:
        await records.close()


@pytest.fixture
def cat_input() -> Iterator[tuple[int, BinaryIO]]:
    """Feed a real subprocess at exact lifecycle boundaries, without sleeping for its startup."""
    reader, writer = os.pipe()
    try:
        with os.fdopen(writer, "wb", buffering=0) as input_pipe:
            yield reader, input_pipe
    finally:
        os.close(reader)


class _PausedLogIO:
    def __init__(self) -> None:
        self.entered = asyncio.Event()
        self.release = threading.Event()
        self.blocked = False
        self._loop = asyncio.get_running_loop()
        self._loop_thread = threading.get_ident()

    def pause(self) -> None:
        # On the broken path report the failure instead of deadlocking the test driver.
        self.blocked = threading.get_ident() != self._loop_thread
        self._loop.call_soon_threadsafe(self.entered.set)
        if self.blocked and not self.release.wait(timeout=10):
            msg = "test did not release shell log I/O"
            raise AssertionError(msg)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("action", "expected"),
    [
        ("continue", "seed\nduring-open\n\n[MindRoom: exited with code 0]\n"),
        ("cancel", "seed\n"),
        ("close_namespace", "seed\n\n[MindRoom: stopped when turn ended]\n"),
    ],
)
async def test_background_log_adoption_can_be_managed_during_sweep(
    tmp_path: Path,
    registry: ProcessRegistry,
    cat_input: tuple[int, BinaryIO],
    monkeypatch: pytest.MonkeyPatch,
    action: str,
    expected: str,
) -> None:
    """A slow sweep leaves readers and shutdown responsive without a gap between seed and live output."""
    reader, writer = cat_input
    pause = _PausedLogIO()

    def paused_sweep(dir_fd: int, *, name_pattern: re.Pattern[str], active_names: set[str]) -> None:
        pause.pause()
        sweep_generated_output(dir_fd, name_pattern=name_pattern, active_names=active_names)

    async def timeout_after_seed(active: ActiveCommand, **_: object) -> bool:
        if not active.stdout_buf:
            seen = asyncio.Event()
            active.add_output_sink(lambda _: seen.set())
            await seen.wait()
        return True

    monkeypatch.setattr(background_log, "sweep_generated_output", paused_sweep)
    monkeypatch.setattr(ActiveCommand, "wait_or_timeout", timeout_after_seed)
    writer.write(b"seed\n")
    handle = "shell:" + "a" * 32
    launch = asyncio.create_task(
        registry.run_or_background(
            namespace="test",
            handle=handle,
            argv=["cat"],
            env=_MINIMAL_ENV,
            cwd=None,
            stdin=reader,
            timeout=1,
            background_log=BackgroundLogPolicy(log_dir=str(tmp_path / "logs")),
        ),
    )
    closing = None
    try:
        async with asyncio.timeout(8):
            await pause.entered.wait()
            assert pause.blocked, "shell log sweep ran on the event loop"
            record = registry.get_process("test", handle)
            assert record is not None
            if action == "continue":
                writer.write(b"during-open\n")
                writer.close()
            elif action == "cancel":
                launch.cancel()
            else:
                closing = asyncio.create_task(registry.close_namespace("test"))
            await record.process.wait()
            assert not launch.done()
            pause.release.set()
            if action == "cancel":
                with pytest.raises(asyncio.CancelledError):
                    await launch
            else:
                assert (await launch).handle == (handle if closing is None else None)
            if closing is not None:
                assert await closing == 1
            assert registry.get_process("test", handle) is (record if action == "continue" else None)
            assert record.monitor_task is not None
            await asyncio.gather(record.monitor_task, return_exceptions=True)
            assert next((tmp_path / "logs").glob("*.log")).read_text(encoding="utf-8") == expected
    finally:
        pause.release.set()
        await asyncio.gather(launch, *([closing] if closing is not None else []), return_exceptions=True)


@pytest.mark.asyncio
async def test_background_log_does_not_block_readers_on_live_write(
    tmp_path: Path,
    registry: ProcessRegistry,
    cat_input: tuple[int, BinaryIO],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Readers finish during a blocked write, and finished status includes the ordered trailer."""
    reader, writer = cat_input
    pause = _PausedLogIO()
    pause_close = _PausedLogIO()
    fdopen = os.fdopen

    def open_with_paused_write(fd: int, mode: str) -> SimpleNamespace:
        stream = fdopen(fd, mode)

        def write(data: bytes) -> int:
            if data == b"live\n":
                pause.pause()
            return stream.write(data)

        def close() -> None:
            pause_close.pause()
            stream.close()

        return SimpleNamespace(write=write, flush=stream.flush, close=close)

    monkeypatch.setattr(os, "fdopen", open_with_paused_write)
    try:
        async with asyncio.timeout(8):
            result = await registry.spawn_background(
                namespace="test",
                argv=["cat"],
                env=_MINIMAL_ENV,
                cwd=None,
                stdin=reader,
                background_log=BackgroundLogPolicy(log_dir=str(tmp_path / "logs"), max_bytes=11),
            )
            assert result.handle is not None
            record = registry.get_process("test", result.handle)
            assert record is not None
            assert record.monitor_task is not None
            writer.write(b"live\n")
            await pause.entered.wait()
            assert pause.blocked, "shell log write ran on the event loop"
            writer.write("tail-é!\n".encode())
            writer.close()
            await record.process.wait()
            pause.release.set()
            await pause_close.entered.wait()
            assert pause_close.blocked, "shell log close ran on the event loop"
            assert registry.status("test", result.handle).state == "running"
            pause_close.release.set()
            await record.monitor_task
            assert registry.status("test", result.handle).state == "exited"
            log = next((tmp_path / "logs").glob("*.log")).read_text(encoding="utf-8")
            assert log == (
                "live\ntail-\n[Log truncated at 11 bytes limit; command output continues without being logged.]\n"
                "\n[MindRoom: exited with code 0]\n"
            )
    finally:
        pause.release.set()
        pause_close.release.set()
        await registry.close()


@pytest.mark.asyncio
async def test_kill_all_signals_unlogged_sibling_before_flushing_log(
    tmp_path: Path,
    registry: ProcessRegistry,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stalled first log cannot keep a later process alive during synchronous shutdown."""
    policy = BackgroundLogPolicy(log_dir=str(tmp_path / "logs"))
    first = await registry.spawn_background(
        namespace="test",
        argv=["sleep", "30"],
        env=_MINIMAL_ENV,
        cwd=None,
        background_log=policy,
    )
    assert first.handle is not None
    probe, stderr = socket.socketpair()
    with probe, stderr:
        second = await registry.spawn_background(
            namespace="test",
            argv=["sleep", "30"],
            env=_MINIMAL_ENV,
            cwd=None,
            stderr=stderr.fileno(),
        )
        assert second.handle is not None
        stderr.close()
        probe.settimeout(2)
        sibling_exited = False
        finish = background_log._LogFile.finish

        def finish_after_sibling_exits(log: background_log._LogFile, trailer: str | None = None) -> None:
            nonlocal sibling_exited
            with contextlib.suppress(TimeoutError):
                sibling_exited = probe.recv(1) == b""
            finish(log, trailer)

        monkeypatch.setattr(background_log._LogFile, "finish", finish_after_sibling_exits)
        registry.kill_all()
        assert sibling_exited, "the log was joined before the later process was signalled"
    assert next((tmp_path / "logs").glob("*.log")).read_text(encoding="utf-8") == "\n[MindRoom: stopped]\n"


@pytest.mark.asyncio
async def test_kill_all_finishes_other_records_when_log_open_raises_value_error(
    tmp_path: Path,
    registry: ProcessRegistry,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Shutdown finishes a later record while adoption still reports the first log's open error."""
    pause = _PausedLogIO()
    handle = "shell:" + "a" * 32

    def open_with_failure(directory_fd: int, name: str, flags: int, mode: int) -> int:
        if name.endswith(f"-{handle.removeprefix('shell:')}.log"):
            pause.pause()
            msg = "invalid background log"
            raise ValueError(msg)
        return open_regular_file_at(directory_fd, name, flags, mode)

    monkeypatch.setattr(background_log, "open_regular_file_at", open_with_failure)
    policy = BackgroundLogPolicy(log_dir=str(tmp_path / "logs"))
    launch = asyncio.create_task(
        registry.spawn_background(
            namespace="test",
            handle=handle,
            argv=["sleep", "30"],
            env=_MINIMAL_ENV,
            cwd=None,
            background_log=policy,
        ),
    )
    try:
        async with asyncio.timeout(8):
            await pause.entered.wait()
            assert registry.get_process("test", handle) is not None
            sibling = await registry.spawn_background(
                namespace="test",
                argv=["sleep", "30"],
                env=_MINIMAL_ENV,
                cwd=None,
                background_log=policy,
            )
            assert sibling.handle is not None
            record = registry.get_process("test", sibling.handle)
            assert record is not None

            pause.release.set()
            registry.kill_all()  # No loop turn for adoption to consume the open failure first.
            assert record.finished
            assert not registry._records
            assert next((tmp_path / "logs").glob("*.log")).read_text(encoding="utf-8") == "\n[MindRoom: stopped]\n"
            with pytest.raises(ValueError, match="invalid background log"):
                await launch
    finally:
        pause.release.set()
        await asyncio.gather(launch, return_exceptions=True)


def _pause_detached_adoption(monkeypatch: pytest.MonkeyPatch, adoption: str) -> tuple[_PausedLogIO, asyncio.Event]:
    pause = _PausedLogIO()
    if adoption == "success":
        finish = background_log._LogFile.finish

        def paused_finish(log: background_log._LogFile, trailer: str | None = None) -> None:
            pause.pause()
            finish(log, trailer)

        monkeypatch.setattr(background_log._LogFile, "finish", paused_finish)
        return pause, pause.entered

    drained = asyncio.Event()
    wait_closed = background_log.BackgroundLogWriter.wait_closed

    async def observe_close(log: background_log.BackgroundLogWriter) -> None:
        drained.set()
        await wait_closed(log)

    def paused_open(directory_fd: int, name: str, flags: int, mode: int) -> int:
        pause.pause()
        if adoption == "failed_open":
            msg = "test log open failed"
            raise OSError(msg)
        return open_regular_file_at(directory_fd, name, flags, mode)

    monkeypatch.setattr(background_log, "open_regular_file_at", paused_open)
    monkeypatch.setattr(background_log.BackgroundLogWriter, "wait_closed", observe_close)
    return pause, drained


@pytest.mark.asyncio
@pytest.mark.parametrize("adoption", ["success", "failed_open", "cancel", "close_namespace", "kill_pending"])
async def test_detached_child_survives_only_successful_adoption(
    tmp_path: Path,
    registry: ProcessRegistry,
    cat_input: tuple[int, BinaryIO],
    monkeypatch: pytest.MonkeyPatch,
    adoption: str,
) -> None:
    """After natural exit, preserve a nohup child only if the adoption is delivered."""
    pause, closing = _pause_detached_adoption(monkeypatch, adoption)
    reader, writer = cat_input
    handle = "shell:" + "a" * 32
    probe, stderr = socket.socketpair()
    with probe, stderr:
        # The child keeps its own socket endpoint, and exits on EOF if the test fails.
        launch = asyncio.create_task(
            registry.spawn_background(
                namespace="test",
                handle=None if adoption == "kill_pending" else handle,
                argv=["bash", "-c", "read -r; nohup bash -c 'read -r -u 2 && echo alive >&2' </dev/null >/dev/null &"],
                env=_MINIMAL_ENV,
                cwd=None,
                stdin=reader,
                stderr=stderr.fileno(),
                kill_group_after_exit=False,
                background_log=BackgroundLogPolicy(log_dir=str(tmp_path / "logs")),
            ),
        )
        try:
            async with asyncio.timeout(8):
                if adoption == "success":
                    assert (await launch).handle == handle
                else:
                    await pause.entered.wait()
                    assert pause.blocked
                stderr.close()
                writer.write(b"exit\n")
                await closing.wait()
                if adoption == "success":
                    assert registry.status("test", handle).state == "running"
                else:
                    assert not launch.done()
                if adoption == "cancel":
                    launch.cancel()
                closing_namespace = adoption == "close_namespace" and asyncio.create_task(
                    registry.close_namespace("test"),
                )
                if closing_namespace:
                    await asyncio.sleep(0)
                    assert registry.get_process("test", handle) is None
                pause.release.set()
                if adoption in {"success", "kill_pending"}:
                    # No loop turn between releasing the log and synchronous shutdown.
                    registry.kill_all()
                if adoption == "cancel":
                    with pytest.raises(asyncio.CancelledError):
                        await launch
                elif adoption != "success":
                    assert (await launch).background_rejected
                    assert not closing_namespace or await closing_namespace == 1
                loop = asyncio.get_running_loop()
                probe.setblocking(False)
                reply = b""
                with contextlib.suppress(BrokenPipeError, ConnectionResetError):
                    await loop.sock_sendall(probe, b"ping\n")
                    reply = await loop.sock_recv(probe, 128)
                assert reply == (b"alive\n" if adoption == "success" else b"")
        finally:
            pause.release.set()
            await asyncio.gather(launch, return_exceptions=True)


@pytest.mark.asyncio
async def test_receipt_wait_tails_final_output_even_after_process_exits_first(
    tmp_path: Path,
    registry: ProcessRegistry,
    cat_input: tuple[int, BinaryIO],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Run the actual receipt while both the final body and the trailer are still queued."""
    reader, writer = cat_input
    pause = _PausedLogIO()
    log_write = background_log._LogFile.write

    def paused_write(log: background_log._LogFile, data: bytearray) -> background_log._LogFile:
        if data == b"final\n":
            pause.pause()
        return log_write(log, data)

    monkeypatch.setattr(background_log._LogFile, "write", paused_write)
    result = await registry.spawn_background(
        namespace="test",
        argv=["cat"],
        env=_MINIMAL_ENV,
        cwd=None,
        stdin=reader,
        background_log=BackgroundLogPolicy(log_dir=str(tmp_path / "logs")),
    )
    assert result.handle is not None
    record = registry.get_process("test", result.handle)
    assert record is not None
    assert record.monitor_task is not None
    wait = next(line.removeprefix("Wait: ") for line in result.message.splitlines() if line.startswith("Wait: "))
    follow_up = None
    try:
        async with asyncio.timeout(8):
            writer.write(b"final\n")
            writer.close()
            await pause.entered.wait()
            await record.process.wait()
            follow_up = await asyncio.create_subprocess_exec(
                "bash",
                "-c",
                "sleep() { echo waiting; read -r; }; " + wait,
                env=_MINIMAL_ENV,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
            )
            assert follow_up.stdout is not None
            assert await follow_up.stdout.readline() == b"waiting\n"
            pause.release.set()
            await record.monitor_task
            stdout, _ = await follow_up.communicate(b"continue\n")
            assert follow_up.returncode == 0
            assert stdout == b"final\n\n[MindRoom: exited with code 0]\n"
    finally:
        pause.release.set()
        if follow_up is not None and follow_up.returncode is None:
            follow_up.kill()
            await follow_up.wait()


@pytest.mark.asyncio
@pytest.mark.parametrize("log_error", [None, "missing", "unreadable"])
async def test_receipt_wait_tails_partial_at_deadline_or_reports_log_error(
    tmp_path: Path,
    registry: ProcessRegistry,
    cat_input: tuple[int, BinaryIO],
    log_error: str | None,
) -> None:
    """A running process can reach the deadline; a real tail error after exit must not wait."""
    reader, writer = cat_input
    result = await registry.spawn_background(
        namespace="test",
        argv=["cat"],
        env=_MINIMAL_ENV,
        cwd=None,
        stdin=reader,
        background_log=BackgroundLogPolicy(log_dir=str(tmp_path)),
    )
    assert result.handle is not None
    record = registry.get_process("test", result.handle)
    assert record is not None
    writer.write(b"older line\n" + b"retained\n" * 199 + b"latest line\n")
    log_path = next(tmp_path.glob("*.log"))
    assert "latest line\n" in await _wait_for_log_marker(log_path, "latest line\n")
    if log_error is not None:
        writer.close()
        assert record.monitor_task is not None
        await asyncio.wait_for(record.monitor_task, timeout=5)
        log_path.unlink()
        if log_error == "unreadable":
            log_path.symlink_to(log_path.name)  # A real read error even when running as root.

    wait = next(line.removeprefix("Wait: ") for line in result.message.splitlines() if line.startswith("Wait: "))
    follow_up = await run_foreground(
        argv=["bash", "-c", "sleep() { SECONDS=$((SECONDS+110)); }; " + wait],
        env=_MINIMAL_ENV,
        cwd=None,
        timeout=5.0,
    )
    if log_error is not None:
        assert "Wait deadline reached" not in follow_up.message, follow_up.message
        assert "Stderr:\ntail:" in follow_up.message
        assert str(log_path) in follow_up.message
        assert follow_up.return_code == 1
        return
    assert record.process.returncode is None
    notice, *tail = follow_up.message.splitlines()
    assert tail == ["retained"] * 199 + ["latest line"]
    assert "partial" in notice.lower()
    assert follow_up.return_code == 0


@pytest.mark.asyncio
async def test_scoped_shell_probes_read_only_log_mount_off_loop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Even before launching the command, a stalled log directory probe leaves the event loop free."""
    workspace, fn = _workspace_shell_entrypoint(tmp_path)
    mounted_log_dir = workspace.resolve() / ".mindroom" / "shell"
    mounted_log_dir.mkdir(parents=True)
    pause = _PausedLogIO()
    statvfs = os.statvfs

    def paused_statvfs(path: Path) -> os.statvfs_result | SimpleNamespace:
        if path == mounted_log_dir:
            pause.pause()
            return SimpleNamespace(f_flag=os.ST_RDONLY)
        return statvfs(path)

    monkeypatch.setattr(os, "statvfs", paused_statvfs)
    monkeypatch.setattr("mindroom.tools.shell.tempfile.gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr("mindroom.shell.policy._DEFAULT_RUN_TIMEOUT_SECONDS", 0.1)
    async with shell_background_scope():
        launch = asyncio.create_task(fn.entrypoint(["sleep", "30"]))
        try:
            async with asyncio.timeout(8):
                await pause.entered.wait()
                assert pause.blocked, "the log-directory probe ran on the event loop"
                assert not launch.done()
                pause.release.set()
                receipt = await launch
                assert isinstance(receipt, str)
                _, log_path = _parse_background_receipt(receipt)
                assert Path(log_path).parent == tmp_path / f"mindroom-shell-logs-{os.getuid()}"
                assert not list(mounted_log_dir.iterdir())
        finally:
            pause.release.set()
            await asyncio.gather(launch, return_exceptions=True)
