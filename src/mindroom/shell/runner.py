"""Registry-free foreground shell execution and shared live-command lifecycle helper."""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING

from mindroom.background_tasks import run_blocking_or_compensate
from mindroom.shell.local_sandbox import LocalSandboxError, prepare_local_sandbox
from mindroom.shell.output import (
    ShellOutputBuffer,
    ShellOutputProgress,
    SpoolCapture,
    drain_text_stream,
    format_shell_completion,
    format_shell_success,
    format_shell_timeout,
)
from mindroom.shell.output_capture import ShellOutputCapture, ShellOutputSpill, publish_launch_failure
from mindroom.shell.process import ManagedProcess, classify_launch_failure

if TYPE_CHECKING:
    from collections.abc import Callable

    from mindroom.shell.local_sandbox import LocalSandboxPolicy, PreparedLocalSandbox
    from mindroom.shell.output_capture import ShellOutputDestination, ShellSpillPolicy

__all__ = [
    "POST_EXIT_READER_GRACE_SECONDS",
    "SUPERVISOR_MAX_LINE_BYTES",
    "ActiveCommand",
    "ShellRunResult",
    "cancel_pending_tasks",
    "run_foreground",
]

POST_EXIT_READER_GRACE_SECONDS = 0.5
SUPERVISOR_MAX_LINE_BYTES = 4 * 1024 * 1024
# Two buffers can appear in one JSON frame, with up to six encoded bytes per raw byte.
_MAX_BUFFER_BYTES = SUPERVISOR_MAX_LINE_BYTES // 16


@dataclass(frozen=True)
class ShellRunResult:
    """Outcome of one foreground or backgroundable shell command call.

    ``handle`` is set only when the command was adopted into a ``ProcessRegistry``,
    so callers that could not deliver the message can roll it back with ``registry.discard``.
    ``output_file_handled`` means execution owns publication or its error receipt.
    """

    message: str
    handle: str | None = None
    output_file_handled: bool = False
    execution_error: bool = False
    return_code: int | None = None
    """The exit status of a command that ended within the call; None when it did not start or still runs."""
    timed_out: bool = False
    background_rejected: bool = False
    not_started: bool = False
    saved_output: dict[str, object] | None = None

    @property
    def failed(self) -> bool:
        """Return whether the command exited non-zero, timed out, or failed to start/background."""
        return (
            self.execution_error
            or self.background_rejected
            or self.timed_out
            or (self.return_code is not None and self.return_code != 0)
        )


async def cancel_pending_tasks(*tasks: asyncio.Task[None]) -> None:
    """Cancel any pending tasks and wait for them to finish."""
    pending = [task for task in tasks if not task.done()]
    for task in pending:
        task.cancel()
    for task in pending:
        with contextlib.suppress(asyncio.CancelledError):
            await task


async def _launch_failure(
    argv: list[str],
    env: dict[str, str],
    cwd: str | None,
    exc: Exception,
    capture: ShellOutputCapture | None,
    spill_policy: ShellSpillPolicy | None = None,
) -> ShellRunResult | None:
    """Return a spawn error of a program that is missing or cannot be executed as Bash reports it, else None."""
    if (failure := classify_launch_failure(argv, env, cwd, exc)) is None:
        return None
    return_code, said = failure
    if capture is None:
        message = format_shell_completion("", said, return_code=return_code)
        saved = await publish_launch_failure(spill_policy, message, return_code) if spill_policy else None
        return _result_with_output(message, return_code, saved)
    capture.stderr.append(f"{said}\n")
    capture.stdout.reached_eof = capture.stderr.reached_eof = True
    return _redirected_result(capture, return_code)


def _redirected_result(
    capture: ShellOutputCapture,
    return_code: int | None,
    *,
    timed_out: bool = False,
) -> ShellRunResult:
    receipt = capture.publish(return_code)
    inner = receipt["mindroom_tool_output"]
    assert isinstance(inner, dict)
    saved = inner.get("status") == "saved_to_file"
    return ShellRunResult(
        "" if saved else json.dumps(receipt),
        output_file_handled=True,
        return_code=return_code,
        timed_out=timed_out,
        saved_output=receipt if saved else None,
    )


@dataclass(slots=True)
class ActiveCommand:
    """Owns one live ``ManagedProcess``, its output buffers, reader tasks, and optional output capture/spool."""

    managed: ManagedProcess
    stdout_buf: ShellOutputBuffer
    stderr_buf: ShellOutputBuffer
    stdout_reader: asyncio.Task[None]
    stderr_reader: asyncio.Task[None]
    output_capture: ShellOutputCapture | None
    spool: SpoolCapture | None
    started_at: float
    tail: int | None
    kill_group_after_exit: bool
    _extra_sinks: tuple[list[Callable[[str], None]], list[Callable[[str], None]]]
    sandbox_cleanup: Callable[[], None] | None
    spill: ShellOutputSpill | None

    @classmethod
    async def start(  # noqa: C901, PLR0912 - owns preparation, process spawn, and stream setup.
        cls,
        *,
        argv: list[str],
        env: dict[str, str],
        cwd: str | None,
        tail: int | None = None,
        output_destination: ShellOutputDestination | None = None,
        spill_policy: ShellSpillPolicy | None = None,
        spool: SpoolCapture | None = None,
        stdin: int | None = None,
        stderr: int = asyncio.subprocess.PIPE,
        kill_group_after_exit: bool = False,
        launch_failure_exits: bool = False,
        sandbox: LocalSandboxPolicy | None = None,
    ) -> ActiveCommand | ShellRunResult:
        """Allocate optional output capture, spawn the subprocess, and start stream reader tasks."""
        if output_destination is not None and spool is not None:
            msg = "Pass either output_destination or spool, not both."
            raise ValueError(msg)
        prepared: PreparedLocalSandbox | None = None
        if sandbox is not None:
            try:
                prepared = await run_blocking_or_compensate(
                    partial(prepare_local_sandbox, sandbox, argv, env, cwd),
                    lambda plan: plan.cleanup(),
                )
            except LocalSandboxError as exc:
                return ShellRunResult(
                    f"Error: {exc}",
                    output_file_handled=output_destination is not None,
                    execution_error=True,
                    not_started=True,
                )
            argv, env, cwd = prepared.argv, prepared.env, prepared.cwd
            kill_group_after_exit = True
        fds = prepared.pass_fds if prepared else ()
        capture: ShellOutputCapture | None = None
        try:
            if output_destination is not None:
                capture = ShellOutputCapture(output_destination)
            started_at = time.monotonic()
        except Exception as exc:
            if prepared is not None:
                prepared.cleanup()
            if capture is not None:
                capture.spool.close()
            return ShellRunResult(f"Error: {exc}", execution_error=True, not_started=prepared is not None)

        try:
            managed = await ManagedProcess.spawn(argv, env, cwd, stdin=stdin, stderr=stderr, pass_fds=fds)
        except BaseException as exc:
            try:
                if isinstance(exc, Exception):
                    exited = (
                        await _launch_failure(argv, env, cwd, exc, capture, spill_policy)
                        if launch_failure_exits and prepared is None
                        else None
                    )
                    prefix = "Local shell sandbox launcher: " if prepared else ""
                    return exited or ShellRunResult(
                        f"Error: {prefix}{exc}",
                        output_file_handled=prepared is not None and capture is not None,
                        execution_error=True,
                        not_started=prepared is not None,
                    )
                raise
            finally:
                if prepared is not None:
                    prepared.cleanup()
                if capture is not None:
                    capture.spool.close()

        active_spool = capture.spool if capture is not None else spool
        buffer_bytes = ShellOutputBuffer.max_bytes
        if spill_policy is not None:
            # Progress redaction needs the context above its visible tail, independent of the save threshold.
            buffer_bytes = max(buffer_bytes, min(spill_policy.auto_save_threshold_bytes, _MAX_BUFFER_BYTES))
        stdout_buf, stderr_buf = (ShellOutputBuffer(max_bytes=buffer_bytes) for _ in range(2))
        stdout_sinks: list[Callable[[str], None]] = []
        stderr_sinks: list[Callable[[str], None]] = []
        spill = None
        if spill_policy is not None and active_spool is None:
            # A dynamic sink observes pre-trim text without bypassing capped-read pacing.
            spill = ShellOutputSpill(spill_policy, stdout_buf, stderr_buf, tail)
            stdout_sinks.append(spill.append)
            stderr_sinks.append(partial(spill.append, is_stderr=True))
        stdout_reader = asyncio.create_task(
            drain_text_stream(
                managed.stdout,
                stdout_buf,
                active_spool.stdout if active_spool else None,
                extra_sinks=stdout_sinks,
            ),
        )
        stderr_reader = asyncio.create_task(
            drain_text_stream(
                managed.stderr,
                stderr_buf,
                active_spool.stderr if active_spool else None,
                extra_sinks=stderr_sinks,
            ),
        )
        return cls(
            managed,
            stdout_buf,
            stderr_buf,
            stdout_reader,
            stderr_reader,
            capture,
            spool,
            started_at,
            tail,
            kill_group_after_exit,
            (stdout_sinks, stderr_sinks),
            prepared.cleanup if prepared else None,
            spill,
        )

    def add_output_sink(self, sink: Callable[[str], None]) -> None:
        """Forward all subsequent decoded stdout/stderr chunks to *sink*."""
        for sinks in self._extra_sinks:
            sinks.append(sink)

    def close_spill(self) -> None:
        """Release any spill spools, preventing background readers from starting another spill."""
        if self.spill is not None:
            self.spill.close()
            self.spill = None

    async def _drain_readers(self) -> None:
        done, pending = await asyncio.wait(
            (self.stdout_reader, self.stderr_reader),
            timeout=POST_EXIT_READER_GRACE_SECONDS,
        )
        try:
            for task in done:
                await task
        finally:
            await cancel_pending_tasks(*pending)

    async def wait_or_timeout(
        self,
        *,
        timeout: float | None,  # noqa: ASYNC109
        on_progress: Callable[[str], None] | None = None,
    ) -> bool:
        """Wait up to *timeout*; return True on timeout, else drain readers and return False."""
        on_poll = ShellOutputProgress(on_progress, self.stdout_buf, self.stderr_buf).poll if on_progress else None
        try:
            try:
                await self.managed.wait_exit(timeout_seconds=timeout, on_poll=on_poll)
            except TimeoutError:
                return True
            if self.kill_group_after_exit or (self.managed.returncode is not None and self.managed.returncode < 0):
                try:
                    if self.output_capture is not None and not self.output_capture.spool.closed:
                        # Group cleanup can create EOF by killing a writer; decide completeness first.
                        _, pending = await asyncio.wait(
                            [self.stdout_reader, self.stderr_reader],
                            timeout=POST_EXIT_READER_GRACE_SECONDS,
                        )
                        self.output_capture.spool.incomplete |= bool(pending)
                finally:
                    self.managed.kill_tree()
            await self._drain_readers()
        except asyncio.CancelledError:
            await self.cancel_and_cleanup()
            raise
        return False

    def _render_partial(self) -> tuple[str, str | None]:
        return (
            self.stdout_buf.render(tail=self.tail),
            self.stderr_buf.render() if self.stderr_buf else None,
        )

    async def _stop_timed_out(self, *, timeout: float) -> ShellRunResult:  # noqa: ASYNC109
        """Stop a timed-out command and report its output so far, saving a partial spill if active."""
        await self.managed.terminate_tree()
        await self._drain_readers()
        if self.spool is not None:
            self.spool.incomplete = True
        message = format_shell_timeout(
            *self._render_partial(),
            timeout=timeout,
            no_output_file=self.output_capture is not None,
        )
        if self.output_capture is None:
            return await _inline_result(message, self.spill, self.managed.returncode, timed_out=True)
        self.output_capture.spool.incomplete = True
        self.output_capture.interruption = message
        try:
            return _redirected_result(self.output_capture, self.managed.returncode, timed_out=True)
        finally:
            self.output_capture.spool.close()

    async def cancel_and_cleanup(self) -> None:
        """Stop an unfinished command on cancellation and clean up reader tasks and engine-owned captures."""
        try:
            if self.managed.returncode is None:
                await self.managed.terminate_tree()
            if self.kill_group_after_exit:
                self.managed.kill_tree()
        finally:
            if self.spool is not None:
                self.spool.incomplete = True
            try:
                await cancel_pending_tasks(self.stdout_reader, self.stderr_reader)
            finally:
                self.close_captures()

    async def discard_unregistered(self) -> None:
        """Force-kill and clean up a command that was rejected before background registration."""
        self.managed.kill_tree()
        try:
            await cancel_pending_tasks(self.stdout_reader, self.stderr_reader)
        finally:
            self.close_captures()

    def close_captures(self) -> None:
        """Release command-owned resources; an adopted command transferred its cleanup to the registry."""
        if self.sandbox_cleanup is not None:
            self.sandbox_cleanup()
            self.sandbox_cleanup = None
        if self.output_capture is not None:
            self.output_capture.spool.close()

    async def finish_result(self) -> ShellRunResult:
        """Format or publish the result of a command that finished in the foreground."""
        return_code = self.managed.returncode
        assert return_code is not None
        if (
            self.sandbox_cleanup is not None
            and return_code
            and self.stderr_buf.render().startswith(
                ("bwrap: ", "sandbox-exec: "),
            )
        ):
            return ShellRunResult(
                f"Error: Local shell sandbox launcher: {self.stderr_buf.render().strip()}",
                output_file_handled=self.output_capture is not None,
                execution_error=True,
            )
        readers_cancelled = self.stdout_reader.cancelled() or self.stderr_reader.cancelled()
        if self.spool is not None:
            self.spool.incomplete |= readers_cancelled
        if self.output_capture is not None:
            self.output_capture.spool.incomplete |= readers_cancelled
            try:
                return _redirected_result(self.output_capture, return_code)
            finally:
                self.output_capture.spool.close()
        message = (
            format_shell_completion(*self._render_partial(), return_code=return_code)
            if return_code
            else format_shell_success(self.stdout_buf, self.stderr_buf, self.tail)
        )
        return await _inline_result(message, self.spill if not readers_cancelled else None, return_code)


async def _inline_result(
    message: str,
    spill: ShellOutputSpill | None,
    code: int | None,
    *,
    timed_out: bool = False,
) -> ShellRunResult:
    saved = await spill.publish(message, return_code=code, timed_out=timed_out) if spill else None
    return _result_with_output(message, code, saved, timed_out=timed_out)


def _result_with_output(
    message: str,
    code: int | None,
    saved: dict[str, object] | None,
    *,
    timed_out: bool = False,
) -> ShellRunResult:
    return ShellRunResult(
        "" if saved else message,
        return_code=code,
        timed_out=timed_out,
        output_file_handled=saved is not None,
        saved_output=saved,
    )


async def run_foreground(
    *,
    argv: list[str],
    env: dict[str, str],
    cwd: str | None,
    tail: int | None = None,
    timeout: float | None,  # noqa: ASYNC109
    on_progress: Callable[[str], None] | None = None,
    output_destination: ShellOutputDestination | None = None,
    spill_policy: ShellSpillPolicy | None = None,
    spool: SpoolCapture | None = None,
    stdin: int | None = None,
    stderr: int = asyncio.subprocess.PIPE,
    kill_group_after_exit: bool = False,
    launch_failure_exits: bool = False,
    sandbox: LocalSandboxPolicy | None = None,
) -> ShellRunResult:
    """Run one shell command in the foreground with zero background registry state.

    When the command exceeds ``timeout`` seconds, the process tree is terminated and partial output is returned.
    With ``kill_group_after_exit=False``, intentionally detached ``nohup`` children survive natural exit.
    """
    started = await ActiveCommand.start(
        argv=argv,
        env=env,
        cwd=cwd,
        tail=tail,
        output_destination=output_destination,
        spill_policy=spill_policy,
        spool=spool,
        stdin=stdin,
        stderr=stderr,
        kill_group_after_exit=kill_group_after_exit,
        launch_failure_exits=launch_failure_exits,
        sandbox=sandbox,
    )
    if isinstance(started, ShellRunResult):
        return started
    try:
        if await started.wait_or_timeout(timeout=timeout, on_progress=on_progress):
            assert timeout is not None
            try:
                return await started._stop_timed_out(timeout=timeout)
            except asyncio.CancelledError:
                await started.cancel_and_cleanup()
                raise
        return await started.finish_result()
    finally:
        started.close_spill()
        started.close_captures()
