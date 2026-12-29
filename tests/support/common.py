"""Shared test helpers that do not load the MindRoom runtime."""

import asyncio
import gc
import re
import sys
import threading
from collections.abc import (
    Callable,
    Iterator,
)
from contextlib import contextmanager, suppress

import pytest

# Test credentials constants - not real credentials, safe for testing
TEST_PASSWORD = "mock_test_password"  # noqa: S105


# Deadline for a test wait that should finish. A passing wait returns as soon as its work is done,
# so the deadline only bounds a hang; it is generous because parallel runs stall background work.
SETTLE_TIMEOUT_SECONDS = 30.0


_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
_SOFT_WRAP_RE = re.compile(r"(?<=\S)\n(?=\S)")


TestFunction = Callable[..., object]


@contextmanager
def gc_paused() -> Iterator[None]:
    """Pause automatic garbage collection, so only refcounting frees what the body drops; restore it afterwards."""
    collecting = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if collecting:
            gc.enable()


def requires_linux(
    *,
    reason: str = "requires Linux",
    timeout: float | None = None,
) -> Callable[[TestFunction], TestFunction]:
    """Return a decorator for tests that only run on Linux."""

    def decorator(test_func: TestFunction) -> TestFunction:
        marked = pytest.mark.skipif(sys.platform != "linux", reason=reason)(test_func)
        if timeout is not None:
            marked = pytest.mark.timeout(timeout)(marked)
        return marked

    return decorator


def normalize_console_output(text: str) -> str:
    """Collapse wrapped console output for stable substring assertions."""
    return " ".join(_SOFT_WRAP_RE.sub("", _ANSI_RE.sub("", text)).split())


def loop_runs_while_blocked(loop: asyncio.AbstractEventLoop) -> bool:
    """From inside a blocking call, return whether ``loop`` runs a callback meanwhile, as it can only when the call runs off the loop.

    A call on the loop's own thread gets False at once, so a test whose calls moved onto the loop fails without waiting.
    """
    with suppress(RuntimeError):
        if asyncio.get_running_loop() is loop:
            return False
    loop_ran = threading.Event()
    loop.call_soon_threadsafe(loop_ran.set)
    return loop_ran.wait(timeout=SETTLE_TIMEOUT_SECONDS)
