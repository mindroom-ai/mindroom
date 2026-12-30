"""Run a test script in a fresh process and stop it at a deterministic barrier."""

from __future__ import annotations

import asyncio
import signal
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path


async def hold_for_kill() -> None:
    """Signal that the script is at the crash boundary, then wait for the parent to kill it."""
    print("ready to kill", flush=True)
    await asyncio.Event().wait()


async def launch_script(module: str, root: Path, *args: str) -> asyncio.subprocess.Process:
    """Run the named script with merged stdout and stderr."""
    return await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        module,
        str(root),
        *args,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )


async def await_barrier(process: asyncio.subprocess.Process) -> None:
    """Read the crash marker, retaining diagnostics if the subprocess fails before it."""
    assert process.stdout is not None
    logs = []
    while (line := await process.stdout.readline()) != b"ready to kill\n":
        assert line, b"".join(logs).decode()
        logs.append(line)


async def stop_at_barrier(process: asyncio.subprocess.Process, sig: signal.Signals = signal.SIGKILL) -> int:
    """Signal the script at the barrier and reap it."""
    try:
        await await_barrier(process)
    finally:
        if process.returncode is None:
            process.send_signal(sig)
        status = await process.wait()
    return status


async def finish_script(process: asyncio.subprocess.Process) -> None:
    """Check a script exited normally and clean it up on timeout."""
    try:
        log, _ = await process.communicate()
        assert process.returncode == 0, log.decode()
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
