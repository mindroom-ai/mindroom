"""Process liveness assertions shared by shell and worker cancellation tests."""

from __future__ import annotations

import asyncio
from pathlib import Path


def linux_pid_is_running(pid: int) -> bool:
    """Return whether a Linux PID is present and not a zombie or dead."""
    try:
        stat_text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
    except (FileNotFoundError, ProcessLookupError):
        return False
    # The comm field can contain spaces and parentheses.
    _, separator, rest = stat_text.rpartition(")")
    fields = rest.split()
    if not separator or not fields:
        return False
    return fields[0] not in {"Z", "X"}


async def assert_linux_pid_not_running(pid: int) -> None:
    """Wait until a Linux process exits, allowing an unreaped zombie."""
    for _ in range(40):
        if not linux_pid_is_running(pid):
            return
        await asyncio.sleep(0.05)
    message = f"Process {pid} is still running"
    raise AssertionError(message)
