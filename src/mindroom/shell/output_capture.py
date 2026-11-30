"""Workspace output-file destination policy and atomic publication composing ``SpoolCapture``."""

from __future__ import annotations

import asyncio
import shutil
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, cast

from mindroom.agent_cli.shell_contract import SHELL_FUNCTION
from mindroom.path_confinement import MAX_READ_BYTES
from mindroom.shell.output import ShellOutputBuffer, SpoolCapture, format_shell_completion

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import BinaryIO

    from mindroom.shell.output import SpoolStream

_SPILL_STDERR_HEADER = b"Stderr:\n"


@dataclass(frozen=True)
class ShellOutputDestination:
    """Non-executable destination policy that can cross the supervisor boundary."""

    workspace_root: str
    path: str
    max_bytes: int
    # Whether the agent's tools work in a workdir, so the receipt names the saved file by absolute path.
    tools_use_workdir: bool = False

    @classmethod
    def from_payload(cls, payload: object) -> ShellOutputDestination | None:
        """Validate the optional serialized destination sent to the supervisor."""
        if payload is None:
            return None
        if not isinstance(payload, dict):
            msg = "Invalid shell output destination policy."
            raise TypeError(msg)
        data = cast("dict[str, object]", payload)
        workspace_root, path, max_bytes = data.get("workspace_root"), data.get("path"), data.get("max_bytes")
        tools_use_workdir = data.get("tools_use_workdir")
        if (
            not isinstance(workspace_root, str)
            or not isinstance(path, str)
            or not isinstance(max_bytes, int)
            or isinstance(max_bytes, bool)
            or max_bytes <= 0
            or not isinstance(tools_use_workdir, bool)
        ):
            msg = "Invalid shell output destination policy."
            raise ValueError(msg)
        return cls(workspace_root=workspace_root, path=path, max_bytes=max_bytes, tools_use_workdir=tools_use_workdir)


class ShellOutputCapture:
    """Compose ``SpoolCapture`` with workspace destination validation and atomic publication."""

    def __init__(self, destination: ShellOutputDestination) -> None:
        self.destination = destination
        self.spool = SpoolCapture(max_bytes=destination.max_bytes, directory=destination.workspace_root)
        self.stdout = self.spool.stdout
        self.stderr = self.spool.stderr
        # Why incomplete output went unsaved, when its owner knows better than "interrupted".
        self.interruption: str | None = None

    @property
    def incomplete(self) -> bool:
        """Return whether stream capture ended before full command output was collected."""
        return self.spool.incomplete

    @incomplete.setter
    def incomplete(self, value: bool) -> None:
        self.spool.incomplete = value

    @property
    def closed(self) -> bool:
        """Return whether the underlying spool files have been closed."""
        return self.spool.closed

    def publish(self, return_code: int | None) -> dict[str, object]:
        """Revalidate and atomically publish the spool or return an error receipt."""
        # Keep the supervisor's ordinary startup independent of tool-output imports.
        from mindroom.tool_system.output_files import (  # noqa: PLC0415
            ToolOutputFilePolicy,
            output_error_receipt,
            publish_output_stream,
        )

        metadata: dict[str, object] = {}
        if return_code and self.interruption is None:
            metadata["exit_code"] = return_code
        if return_code == 0 and self.stderr.byte_count:
            metadata["stderr_bytes"] = self.stderr.byte_count
        error = self.stdout.error or (self.stderr.error if return_code else None)
        if return_code and self.stdout.byte_count + self.stderr.byte_count > self.destination.max_bytes:
            error = f"Redirected shell output exceeds the {self.destination.max_bytes} byte limit."
        if (
            self.incomplete
            or not self.stdout.reached_eof
            or not self.stderr.reached_eof
            or return_code is None
            or return_code < 0
        ):
            error = (
                self.interruption
                or "Shell command or output capture was interrupted; no complete output file was saved."
            )
        if error is not None:
            return output_error_receipt(error, metadata)
        return publish_output_stream(
            ToolOutputFilePolicy(
                workspace_root=Path(self.destination.workspace_root),
                max_bytes=self.destination.max_bytes,
                tools_use_workdir=self.destination.tools_use_workdir,
            ),
            SHELL_FUNCTION,
            partial(_write_redirect, self.spool, return_code=return_code),
            output_path=self.destination.path,
            metadata=metadata,
        )

    def close(self) -> None:
        """Release unlinked capture files on completion, cancellation, or eviction."""
        self.spool.close()


@dataclass(frozen=True)
class ShellSpillPolicy:
    """Workspace policy for best-effort spill, serializable across the supervisor boundary."""

    workspace_root: str
    max_bytes: int
    auto_save_threshold_bytes: int
    tools_use_workdir: bool = False

    @classmethod
    def from_payload(cls, payload: object) -> ShellSpillPolicy | None:
        """Validate the optional serialized spill policy sent to the supervisor."""
        if payload is None:
            return None
        if isinstance(payload, dict):
            root = payload.get("workspace_root")
            cap = payload.get("max_bytes")
            threshold = payload.get("auto_save_threshold_bytes")
            use_workdir = payload.get("tools_use_workdir")
            if (
                isinstance(root, str)
                and root
                and type(cap) is int
                and cap > 0
                and type(threshold) is int
                and threshold > 0
                and isinstance(use_workdir, bool)
            ):
                return cls(root, cap, threshold, use_workdir)
        msg = "Invalid shell spill policy."
        raise ValueError(msg)


class ShellOutputSpill:
    """Retain full foreground output once its inline limits are crossed, when the workspace allows it."""

    def __init__(
        self,
        policy: ShellSpillPolicy,
        stdout_buf: ShellOutputBuffer,
        stderr_buf: ShellOutputBuffer,
        tail: int | None = None,
    ) -> None:
        self._policy = policy
        self._cap = min(policy.max_bytes, MAX_READ_BYTES)
        self._tail = tail
        self._stdout_buf = stdout_buf
        self._stderr_buf = stderr_buf
        self._spool: SpoolCapture | None = None
        self._closed = False

    def append(self, text: str, *, is_stderr: bool = False) -> None:
        """Receive a decoded chunk before it is appended to its rolling buffer."""
        if self._closed or self._tail == 0 or not text:
            return
        if (spool := self._spool) is None:
            buf = self._stderr_buf if is_stderr else self._stdout_buf
            lines = buf.retained_newlines + text.count("\n") + (not text.endswith("\n"))
            if lines <= buf.max_lines and buf.byte_count + len(text.encode()) <= buf.max_bytes:
                return
            try:
                spool = self._spool = SpoolCapture(
                    max_bytes=self._cap,
                    directory=self._policy.workspace_root,
                    truncate_on_cap=True,
                )
            except OSError:
                self.close()
                return
            # Both snapshots still contain their entire output; the triggering chunk is not in either yet.
            self._append_spooled(spool, self._stdout_buf.text(), is_stderr=False)
            self._append_spooled(spool, self._stderr_buf.text(), is_stderr=True)
        self._append_spooled(spool, text, is_stderr=is_stderr)

    def _append_spooled(self, spool: SpoolCapture, text: str, *, is_stderr: bool) -> None:
        if not text or spool.stdout.truncated or spool.stderr.truncated:
            return
        stream, other = (spool.stderr, spool.stdout) if is_stderr else (spool.stdout, spool.stderr)
        framing = len(_SPILL_STDERR_HEADER) if is_stderr or other.byte_count else 0
        if is_stderr:
            framing += self._stdout_buf.open_line
        elif framing and (
            not text.endswith("\n") or stream.byte_count + other.byte_count + framing + len(text.encode()) > self._cap
        ):
            # A clipped stdout chunk may lose its final newline.
            framing += 1
        stream.append(text, other_bytes=other.byte_count + framing)

    def close(self) -> None:
        """Discard capture and disable it even if the pipe readers continue to run."""
        self._closed = True
        if self._spool is not None:
            self._spool.close()
            self._spool = None

    async def publish(
        self,
        message: str,
        *,
        return_code: int | None = None,
        timed_out: bool = False,
    ) -> dict[str, object] | None:
        """Publish over-limit output, transferring spool ownership to the thread even on cancellation."""
        if self._closed or self._tail == 0:
            return None
        out, err = self._stdout_buf, self._stderr_buf
        status = message.partition("\n")[0] if timed_out or return_code else ""
        spool = self._spool
        if self._tail is None:
            stdout, stderr = out.text(), err.text()
            data = b"" if spool else _framed_output(stdout, stderr)
            if spool is None and (
                max(len(data), len(message.encode())) <= self._policy.auto_save_threshold_bytes
                and len(out) + len(err) + bool(stderr) <= ShellOutputBuffer.max_lines
            ):
                return None
        else:
            stderr_tail = None if status else self._tail
            stdout, stderr = out.render_parts(tail=self._tail)[1], err.render_parts(tail=stderr_tail)[1]
            # Ignore omitted-line notices; on failure stderr is not tailed.
            selected = format_shell_completion(stdout, stderr if err else None, return_code=0)
            size = len(selected.encode()) + (len(status) + 1 + (len("Output:\n") if stdout else 0) if status else 0)
            stderr_fits = err.contains_tail(stderr_tail) if stderr_tail is not None else not err._capped
            if out.contains_tail(self._tail) and stderr_fits and size <= self._policy.auto_save_threshold_bytes:
                return None
            data = b"" if spool else _framed_output(out.text(), err.text())
        self._closed, self._spool = True, None
        preview = _tail_preview(
            self._policy.auto_save_threshold_bytes,
            status,
            stdout.rstrip("\n"),
            stderr.rstrip("\n"),
        )
        return await asyncio.shield(
            asyncio.to_thread(
                _publish_capture,
                self._policy,
                spool,
                data,
                preview,
                return_code,
                timed_out,
            ),
        )


def publish_launch_failure(policy: ShellSpillPolicy, message: str, return_code: int) -> dict[str, object] | None:
    """Publish a launch diagnostic over budget without creating a spool or rolling buffers."""
    status, _, stderr = message.partition("\nStderr:\n")
    data = _framed_output("", stderr + "\n")
    if len(message.encode()) <= policy.auto_save_threshold_bytes:
        return None
    preview = _tail_preview(policy.auto_save_threshold_bytes, status, "", stderr)
    return _publish_capture(policy, None, data, preview, return_code, False)


def _tail_preview(threshold: int, status: str, stdout: str, stderr: str) -> str:
    limit = min(8192, threshold)
    if len(status) > limit:
        status = ""  # The receipt still carries the status in metadata.
    room = limit - len(status) - bool(status)
    label = _SPILL_STDERR_HEADER.decode() if stderr and room > len(_SPILL_STDERR_HEADER) else ""
    suffix = label + _utf8_tail(stderr, room - len(label))
    output = _utf8_tail(stdout, room - len(suffix.encode()) - bool(suffix))
    return "\n".join(filter(None, (status, output, suffix)))


def _framed_output(stdout: str, stderr: str) -> bytes:
    return stdout.encode() + _stderr_separator(stdout[-1:].encode(), bool(stderr)) + stderr.encode()


def _publish_capture(
    spill: ShellSpillPolicy,
    spool: SpoolCapture | None,
    data: bytes,
    preview: str,
    return_code: int | None,
    timed_out: bool,
) -> dict[str, object] | None:
    from mindroom.tool_system.output_files import (  # noqa: PLC0415
        ToolOutputFilePolicy,
        publish_output_stream,
        saved_output_envelope,
    )

    metadata: dict[str, object] = {"preview_position": "tail"}
    if return_code:
        metadata["exit_code"] = return_code
    if timed_out:
        metadata["timed_out"] = True
    cap = min(spill.max_bytes, MAX_READ_BYTES)
    try:
        if spool is not None:
            if spool.stdout.error or spool.stderr.error:
                return None
            source: bytes | Callable[[BinaryIO], object] = partial(_write_spill, spool)
            clipped = spool.stdout.truncated or spool.stderr.truncated
        else:
            clipped = len(data) > cap
            source = data[:cap].decode("utf-8", errors="ignore").encode() if clipped else data
        if clipped:
            metadata["truncated_at_bytes"] = cap
        policy = ToolOutputFilePolicy(
            Path(spill.workspace_root),
            cap,
            spill.auto_save_threshold_bytes,
            spill.tools_use_workdir,
        )
        return saved_output_envelope(
            publish_output_stream(policy, SHELL_FUNCTION, source, preview=preview, metadata=metadata),
        )
    finally:
        if spool is not None:
            spool.close()


def _utf8_tail(text: str, limit: int) -> str:
    return text.encode()[-limit:].decode("utf-8", errors="ignore") if limit > 0 else ""


def _copy_stream(stream: SpoolStream, target: BinaryIO) -> None:
    stream.file.seek(0)
    shutil.copyfileobj(stream.file, target, length=65536)


def _stderr_separator(stdout_ending: bytes, has_stderr: bool) -> bytes:
    if not has_stderr:
        return b""
    return b"\n" + _SPILL_STDERR_HEADER if stdout_ending and stdout_ending != b"\n" else _SPILL_STDERR_HEADER


def _write_redirect(spool: SpoolCapture, target: BinaryIO, *, return_code: int | None) -> None:
    if return_code:
        target.write(f"Exit code {return_code}".encode())
        if spool.stdout.byte_count:
            target.write(b"\nOutput:\n")
    _copy_stream(spool.stdout, target)
    if return_code and spool.stderr.byte_count:
        target.write(b"\n" + _SPILL_STDERR_HEADER)
        _copy_stream(spool.stderr, target)


def _write_spill(spool: SpoolCapture, target: BinaryIO) -> None:
    _copy_stream(spool.stdout, target)
    if spool.stderr.size:
        target.write(_stderr_separator(spool.stdout.tail(1), True))
        _copy_stream(spool.stderr, target)
