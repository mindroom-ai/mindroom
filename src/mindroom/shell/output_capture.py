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
from mindroom.shell.output import ShellOutputBuffer, SpoolCapture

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
            prepare_tool_output_file,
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
        if error is None:
            try:
                request = prepare_tool_output_file(
                    ToolOutputFilePolicy(
                        workspace_root=Path(self.destination.workspace_root),
                        max_bytes=self.destination.max_bytes,
                        tools_use_workdir=self.destination.tools_use_workdir,
                    ),
                    tool_name=SHELL_FUNCTION,
                    output_path=self.destination.path,
                )
            except OSError:
                error = "Failed to publish complete shell output."
            else:
                if not isinstance(request, dict):
                    receipt = publish_output_stream(request, partial(self._write, return_code))
                else:
                    receipt = request
                inner = receipt["mindroom_tool_output"]
                assert isinstance(inner, dict)
                inner.update(metadata)
                return receipt
        return {"mindroom_tool_output": {"status": "error", "error": error, **metadata}}

    def _write(self, return_code: int | None, target: BinaryIO) -> None:
        if return_code:
            target.write(f"Exit code {return_code}".encode())
            if self.stdout.byte_count:
                target.write(b"\nOutput:\n")
        _copy_stream(self.stdout, target)
        if return_code and self.stderr.byte_count:
            target.write(b"\n" + _SPILL_STDERR_HEADER)
            _copy_stream(self.stderr, target)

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
        if self._closed:
            return
        if (spool := self._spool) is None:
            buf = self._stderr_buf if is_stderr else self._stdout_buf
            if not buf.would_cap(text) and (self._tail is not None or not self._combined_over_limit(text, is_stderr)):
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

    def _combined_over_limit(self, text: str, is_stderr: bool) -> bool:
        stdout, stderr = self._stdout_buf, self._stderr_buf
        sizes = stdout.byte_count + stderr.byte_count + len(text.encode("utf-8"))
        # Two streams count separately, plus the stderr label. A newline separating stdout from stderr
        # costs a byte, but doesn't add another line when stdout already had an open line.
        if is_stderr or stderr.byte_count:
            stdout_open = stdout.open_line if is_stderr else not text.endswith("\n")
            sizes += len(_SPILL_STDERR_HEADER) + stdout_open
        lines = stdout.retained_newlines + stderr.retained_newlines + text.count("\n") + (not text.endswith("\n"))
        lines += (stdout.open_line + 1) if is_stderr else (stderr.open_line + bool(stderr.byte_count))
        return sizes > self._policy.auto_save_threshold_bytes or lines > ShellOutputBuffer.max_lines

    @staticmethod
    def _append_spooled(spool: SpoolCapture, text: str, *, is_stderr: bool) -> None:
        if not text or spool.stdout.truncated or spool.stderr.truncated:
            return
        stream, other = (spool.stderr, spool.stdout) if is_stderr else (spool.stdout, spool.stderr)
        # A combined file needs a stderr label and potentially a newline before it. Reserve those bytes up front,
        # even if stdout is still growing and we do not know whether it will end with its own newline.
        framing = len(_SPILL_STDERR_HEADER) + 1 if other.byte_count else 0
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
        if self._closed:
            return None
        over_budget = len(message.encode("utf-8")) > self._policy.auto_save_threshold_bytes
        if not over_budget and (
            self._spool is None
            or (
                self._tail is not None
                and all(buf.contains_tail(self._tail) for buf in (self._stdout_buf, self._stderr_buf))
            )
        ):
            return None
        self._closed = True
        spool, self._spool = self._spool, None
        status = message.partition("\n")[0] if timed_out or return_code else ""
        preview = self._preview(status)
        return await asyncio.shield(asyncio.to_thread(self._publish, spool, preview, return_code, timed_out))

    def _preview(self, status: str) -> str:
        limit = min(8192, self._policy.auto_save_threshold_bytes)
        stdout, stderr = (buf.render_parts(tail=self._tail)[1] for buf in (self._stdout_buf, self._stderr_buf))
        # Preserve status and the stderr label even if a long diagnostic consumes the rest of the budget.
        prefix = status.encode()[:limit].decode("utf-8", errors="ignore")
        room = limit - len(prefix.encode()) - bool(prefix)
        if stderr and room > len(_SPILL_STDERR_HEADER):
            suffix = _SPILL_STDERR_HEADER.decode() + _utf8_tail(stderr, room - len(_SPILL_STDERR_HEADER))
        else:
            suffix = ""
        remaining = room - len(suffix.encode()) - bool(suffix)
        return "\n".join(part for part in (prefix, _utf8_tail(stdout, remaining), suffix) if part)

    def _publish(
        self,
        spool: SpoolCapture | None,
        preview: str,
        return_code: int | None,
        timed_out: bool,
    ) -> dict[str, object] | None:
        from mindroom.tool_system.output_files import (  # noqa: PLC0415
            ToolOutputFilePolicy,
            ToolOutputFileRequest,
            publish_output_stream,
            saved_output_envelope,
        )

        metadata: dict[str, object] = {"preview_position": "tail"}
        if return_code:
            metadata["exit_code"] = return_code
        if timed_out:
            metadata["timed_out"] = True
        try:
            if spool is not None:
                if spool.stdout.error or spool.stderr.error:
                    return None
                write: Callable[[BinaryIO], object] = partial(_write_spill, spool)
                clipped = spool.stdout.truncated or spool.stderr.truncated
            else:
                stdout, stderr = self._stdout_buf.text(), self._stderr_buf.text()
                data = stdout.encode() + _stderr_separator(stdout[-1:].encode(), bool(stderr)) + stderr.encode()
                clipped = len(data) > self._cap
                payload = data[: self._cap].decode("utf-8", errors="ignore").encode() if clipped else data

                def write(target: BinaryIO) -> int:
                    return target.write(payload)

            if clipped:
                metadata["truncated_at_bytes"] = self._cap
            policy = ToolOutputFilePolicy(
                Path(self._policy.workspace_root),
                self._cap,
                self._policy.auto_save_threshold_bytes,
                self._policy.tools_use_workdir,
            )
            return saved_output_envelope(
                publish_output_stream(
                    ToolOutputFileRequest(policy, SHELL_FUNCTION, None),
                    write,
                    preview=preview,
                    metadata=metadata,
                ),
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
    if not stdout_ending or not has_stderr:
        return b""
    return _SPILL_STDERR_HEADER if stdout_ending.endswith(b"\n") else b"\n" + _SPILL_STDERR_HEADER


def _write_spill(spool: SpoolCapture, target: BinaryIO) -> None:
    _copy_stream(spool.stdout, target)
    target.write(_stderr_separator(spool.stdout.tail(1), bool(spool.stderr.size)))
    _copy_stream(spool.stderr, target)
