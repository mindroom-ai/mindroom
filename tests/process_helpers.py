"""Shared test helpers for subprocesses and descriptor limits."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from types import ModuleType


def with_sigterm_wait(script: str) -> str:
    """Embed POSIX signal helpers without needing to import tests in the child."""
    setup = """\
import signal

def block_sigterm():
    # Arm before reporting readiness (before fork if either process reports it).
    # Reset inherited SIG_IGN so an early TERM stays pending until sigwait.
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM})

def wait_for_sigterm():
    signal.sigwait({signal.SIGTERM})

def arm_sigterm_timeout(seconds):
    # A default-action alarm need not interrupt sigwait (notably on Darwin).
    # Block it before arming the timer, and consume it in the same wait as TERM.
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGALRM})
    signal.alarm(seconds)

    def wait():
        if signal.sigwait({signal.SIGTERM, signal.SIGALRM}) != signal.SIGTERM:
            raise SystemExit('timed out waiting for SIGTERM')
        signal.alarm(0)

    return wait

"""
    return setup + script


def fork_child_holding_stdio_script(*, parent_stderr: str = "", parent_exit_code: int = 0) -> str:
    """Make a script whose parent reports the PID of a child that keeps stdio open."""
    return with_sigterm_wait(f"""\
import os
import sys
from pathlib import Path

sys.stderr.write({parent_stderr!r})
sys.stderr.flush()
block_sigterm()
if pid := os.fork():
    signal.pthread_sigmask(signal.SIG_UNBLOCK, {{signal.SIGTERM}})
    Path(sys.argv[1]).write_text(str(pid), encoding='utf-8')
    sys.exit({parent_exit_code})

arm_sigterm_timeout(30)()
Path(sys.argv[2]).write_text('stopped', encoding='utf-8')
os._exit(0)
""")


def ensure_high_fd_headroom(request: pytest.FixtureRequest, resource: ModuleType, min_fd: int) -> None:
    """Make room for a high FD and the other descriptors needed during the test."""
    soft, hard = limits = resource.getrlimit(resource.RLIMIT_NOFILE)
    desired_soft = max(soft, min_fd) + 16
    if hard != resource.RLIM_INFINITY:
        desired_soft = min(desired_soft, hard)
    if desired_soft <= min_fd:
        pytest.skip("Cannot raise RLIMIT_NOFILE above FD_SETSIZE")
    if soft != resource.RLIM_INFINITY and soft < desired_soft:
        try:
            resource.setrlimit(resource.RLIMIT_NOFILE, (desired_soft, hard))
        except (OSError, ValueError):
            if soft <= min_fd:
                pytest.skip("Cannot raise RLIMIT_NOFILE above FD_SETSIZE")
        else:
            request.addfinalizer(lambda: resource.setrlimit(resource.RLIMIT_NOFILE, limits))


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
