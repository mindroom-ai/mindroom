"""Locate Monty and run disposable workers for the sandbox toolkits."""

from __future__ import annotations

import asyncio
import os
import site
import sys
import sysconfig
from contextlib import asynccontextmanager
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import TYPE_CHECKING
from weakref import ReferenceType, WeakKeyDictionary, ref

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Iterator

    import pydantic_monty as monty


def _monty_binary_candidates(name: str) -> Iterator[Path]:
    # The selected runtime distribution can live outside the worker's virtualenv.
    try:
        runtime = importlib_metadata.distribution("pydantic-monty-runtime")
    except importlib_metadata.PackageNotFoundError:
        pass
    else:
        for entry in runtime.files or ():
            if entry.name == name:
                yield Path(str(runtime.locate_file(entry))).absolute()

    directories: list[Path] = []
    if executable := sys.executable:
        directories.append(Path(executable).absolute().parent)
    if scripts := sysconfig.get_path("scripts"):
        directories.append(Path(scripts).absolute())
    if sys.prefix == sys.base_prefix and site.ENABLE_USER_SITE:
        user_scheme = sysconfig.get_preferred_scheme("user")
        directories.append(Path(sysconfig.get_path("scripts", scheme=user_scheme)).absolute())
    # A symlinked base interpreter is only a fallback; prefer the active install's worker.
    if executable:
        directories.append(Path(executable).resolve().parent)
    yield from (directory / name for directory in dict.fromkeys(directories))


def resolve_monty_binary() -> Path:
    """Find the installed worker without trusting ambient MONTY_BIN or PATH."""
    name = "monty.exe" if sys.platform == "win32" else "monty"
    for candidate in _monty_binary_candidates(name):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    msg = "Could not find the Monty executable; reinstall the python-sandbox extra."
    raise FileNotFoundError(msg)


_MAX_PARALLEL_RUNS = min(4, os.cpu_count() or 2)
_LOOP_SLOTS: WeakKeyDictionary[asyncio.AbstractEventLoop, ReferenceType[asyncio.Semaphore]] = WeakKeyDictionary()


def _sandbox_slots() -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    cached = _LOOP_SLOTS.get(loop)
    if cached is not None and (slots := cached()) is not None:
        return slots
    # Once contended, a semaphore holds its loop; weak values avoid retaining that loop.
    slots = asyncio.Semaphore(_MAX_PARALLEL_RUNS)
    _LOOP_SLOTS[loop] = ref(slots)
    return slots


class MontyExecutionError(Exception):
    """A model-safe display message and whether the worker itself failed."""

    def __init__(self, message: str, *, worker_failed: bool = False) -> None:
        super().__init__(message)
        self.worker_failed = worker_failed


@asynccontextmanager
async def monty_checkout(
    label: str,
    seconds: float,
    memory_bytes: int,
    *,
    timeout_grace: float = 0.0,
    os_policy: monty.OSPolicy | None = None,
    show_traceback: bool = False,
) -> AsyncIterator[monty.AsyncMontySession]:
    """Check out one disposable sandbox, translating worker errors but not a missing installation."""
    import pydantic_monty as monty  # noqa: PLC0415 - optional extra

    timeout = f"TimeoutError: {label} reached its time limit."
    worker_error = f"{label} could not run its Monty worker."
    try:
        binary_path = resolve_monty_binary()
    except FileNotFoundError:
        raise
    except OSError:
        raise MontyExecutionError(worker_error, worker_failed=True) from None
    try:
        async with (
            asyncio.timeout(seconds + timeout_grace),
            _sandbox_slots(),
            monty.AsyncMonty(
                binary_path=binary_path,
                min_processes=0,
                pre_warm=0,
                max_processes=1,
                max_checkouts_per_worker=1,
                execution_clock="cpu" if sys.platform == "linux" else "wall",
                request_timeout=seconds + max(1.0, timeout_grace - 1.0),
                feed_duration_limit_grace=1.0,
                turn_duration_limit_grace=1.0,
            ) as pool,
            pool.checkout(
                limits={
                    "max_memory": memory_bytes,
                    "max_feed_duration_secs": seconds,
                    "max_turn_duration_secs": seconds,
                    "max_recursion_depth": 200,
                    "max_suspensions": 200,
                    "max_total_sleep_secs": 0.0,
                },
                os_policy=os_policy,
            ) as session,
        ):
            yield session
    except (monty.MontySyntaxError, monty.MontyRuntimeError) as exc:
        if show_traceback:
            # Monty labels the single script feed as REPL input regardless of the checkout's script name.
            message = exc.display(format="traceback").replace(
                '\n  File "<python-input-0>", line ',
                '\n  File "main.py", line ',
            )
        else:
            detail = exc.exception()
            message = timeout if isinstance(detail, TimeoutError) else f"{type(detail).__name__}: {detail}"
        raise MontyExecutionError(message) from None
    except monty.MontyCrashedError as exc:
        raise MontyExecutionError(timeout if exc.timed_out else worker_error, worker_failed=not exc.timed_out) from None
    except TimeoutError:
        raise MontyExecutionError(timeout) from None
    except (monty.MontyError, OSError, RuntimeError, ValueError):
        # Pool startup and protocol errors may contain host executable or /proc paths.
        raise MontyExecutionError(worker_error, worker_failed=True) from None


async def drive_monty(
    snapshot: monty.AsyncSnapshot,
    async_reply: Callable[[monty.AsyncFunctionSnapshot], Awaitable[monty.ExternalResult]],
    *,
    unsupported: Exception,
) -> object:
    """Resume a feed without supplying host values or serving OS requests."""
    import pydantic_monty as monty  # noqa: PLC0415 - optional extra

    while not isinstance(snapshot, monty.MontyComplete):
        if isinstance(snapshot, monty.AsyncNameLookupSnapshot):
            snapshot = await snapshot.resume()
        elif not isinstance(snapshot, monty.AsyncFunctionSnapshot):
            raise unsupported
        elif snapshot.is_os_function:
            snapshot = await snapshot.resume_not_handled()
        else:
            snapshot = await snapshot.resume(await async_reply(snapshot))
    return snapshot.output
