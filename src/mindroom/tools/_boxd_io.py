"""Bounded command output for the boxd toolkit."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

from mindroom.path_confinement import MAX_READ_BYTES

if TYPE_CHECKING:
    from boxd import AsyncExecStream

__all__ = ["CommandResult", "read_stream_chunks"]


class CommandResult(NamedTuple):
    stdout: str
    stderr: str
    exit_code: int

    def display(self) -> str:
        if not self.stderr and self.exit_code == 0:
            return self.stdout
        err = f"STDERR:\n{self.stderr}" if self.stderr else ""
        return "\n".join(filter(None, (self.stdout, err, f"Exit code: {self.exit_code}")))


async def read_stream_chunks(stream: AsyncExecStream, *, collect: bool) -> tuple[str, str]:
    """Enforce the combined output cap, even when discarding the readiness probe's output."""
    stdout, stderr = bytearray(), bytearray()
    total = 0
    async for chunk in stream.iter_chunks():
        total += len(chunk.data)
        if total > MAX_READ_BYTES:
            kind = "command" if collect else "readiness probe"
            msg = f"{kind} output exceeds {MAX_READ_BYTES >> 20} MiB"
            raise ValueError(msg)
        if collect:
            (stderr if chunk.is_stderr else stdout).extend(chunk.data)
    return stdout.decode("utf-8", errors="replace"), stderr.decode("utf-8", errors="replace")
