"""Shared test helpers for process liveness and descriptor limits."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from types import ModuleType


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
