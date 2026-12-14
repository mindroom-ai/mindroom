"""Run disposable Monty workers and bound sandbox toolkits' guest input and output."""

from __future__ import annotations

import asyncio
import math
import os
import re
import site
import sys
import sysconfig
from contextlib import AsyncExitStack, asynccontextmanager
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import TYPE_CHECKING
from weakref import ReferenceType, WeakKeyDictionary, ref

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Iterator

    import pydantic_monty as monty

__all__ = [
    "MontyExecutionError",
    "bounded_sandbox_text",
    "drive_monty",
    "format_sandbox_output",
    "monty_checkout",
    "resolve_monty_binary",
    "sandbox_input_error",
]

_MAX_SOURCE_BYTES = 65_536
_MAX_REPR_BYTES = 65_536
_MAX_REPR_DEPTH = 12
_MAX_INT_BITS = int(sys.int_info.default_max_str_digits * math.log2(10))
_CONTAINER_DELIMITERS: dict[type[object], tuple[str, str]] = {
    list: ("[", "]"),
    tuple: ("(", ")"),
    set: ("{", "}"),
    frozenset: ("frozenset({", "})"),
}
_TRUNCATED = "... (truncated)"


def bounded_sandbox_text(parts: Iterable[str], limit: int, *, truncated: bool = False) -> str:
    """Join text up to a UTF-8 byte budget, marking any truncation."""
    limit = max(0, limit)
    body = bytearray()
    for part in parts:
        remaining = limit - len(body)
        encoded = part[: remaining + 1].encode("utf-8", errors="replace")
        body.extend(encoded[:remaining])
        if len(encoded) > remaining:
            truncated = True
            break
    if truncated:
        marker = _TRUNCATED[:limit]
        return body[: limit - len(marker)].decode("utf-8", errors="ignore") + marker
    return body.decode("utf-8")


def format_sandbox_output(
    stdout: str,
    value: object,
    limit: int,
    *,
    stdout_truncated: bool = False,
    label_result: bool = False,
) -> str:
    """Split a UTF-8 budget between printed output and the result, rolling over unused space."""
    if value is None:
        return bounded_sandbox_text((stdout,), limit, truncated=stdout_truncated)

    has_stdout = bool(stdout) or stdout_truncated
    separator = "Result: " if has_stdout or label_result else ""
    available = limit - len(separator)
    if available < 0:
        return bounded_sandbox_text((separator,), limit)
    result = (
        bounded_sandbox_text((value,), available)
        if type(value) is str
        else bounded_sandbox_text(_sandbox_repr_parts(value), min(available, _MAX_REPR_BYTES))
    )
    if not has_stdout:
        return separator + result

    # Guarantee stdout half the space, or more if the result doesn't need its full share.
    result_bytes = len(result.encode("utf-8"))
    stdout_limit = max(available // 2, available - result_bytes)
    # An existing newline separates the result only if it will survive truncation.
    if (
        stdout_truncated
        or not stdout.endswith("\n")
        or len(stdout[: stdout_limit + 1].encode("utf-8", errors="replace")) > stdout_limit
    ):
        separator = "\n" + separator
        available -= 1
        if available < 0:
            return bounded_sandbox_text((separator,), limit)
        stdout_limit = max(available // 2, available - result_bytes)
    stdout = bounded_sandbox_text((stdout,), stdout_limit, truncated=stdout_truncated)
    result = bounded_sandbox_text((result,), available - len(stdout.encode("utf-8")))
    return stdout + separator + result


def _int_repr(value: int) -> str:
    bits = value.bit_length()
    if bits <= _MAX_INT_BITS:
        try:
            return str(value)
        except ValueError:
            pass  # The host may set a lower integer-to-string limit.
    digits = int((bits - 1) * math.log10(2)) + 1
    return f"<integer with about {digits} digits>"


def _atom_repr(value: object) -> str | None:
    if type(value) is int:
        return _int_repr(value)
    if type(value) is Decimal:
        if value.is_nan():
            return "NaN"  # The NaN payload may be arbitrarily long.
        shown = format(value, ".64g")
        return shown if value.same_quantum(Decimal(shown)) else f"{shown} (rounded)"
    if type(value) is date:
        return value.isoformat()
    if (type(value) is datetime or type(value) is time) and (value.tzinfo is None or type(value.tzinfo) is timezone):
        return value.isoformat()
    if type(value) is str or type(value) is bytes:
        value = value[: _MAX_REPR_BYTES + 1]
    atoms = (str, bytes, bool, float, complex, timedelta, type(None))
    return repr(value) if any(type(value) is atom for atom in atoms) else None


def _leaf_repr_parts(value: object, depth: int) -> Iterator[str]:
    if (atom := _atom_repr(value)) is not None:
        yield atom
        return

    from pydantic_monty import MontyClassProxy, MontyNamedTuple  # noqa: PLC0415 - optional extra

    fields: Iterable[tuple[str, object]]
    if type(value) is MontyNamedTuple:
        yield value._type_name
        fields = zip(value._fields, value, strict=True)
    elif type(value) is MontyClassProxy and value.is_dataclass:
        yield value.name
        fields = value.attributes.items()  # Monty's public accessor returns a shallow copy.
    else:
        yield "<unsupported sandbox value>"
        return

    yield "("
    for index, (name, item) in enumerate(fields):
        if index:
            yield ", "
        yield name
        yield "="
        yield from _sandbox_repr_parts(item, depth + 1)
    yield ")"


def _sandbox_repr_parts(value: object, depth: int = 0) -> Iterator[str]:
    """Yield the safe display representation of a Monty guest value in bounded pieces."""
    # Do not invoke repr on containers or Monty proxies. A byte budget bounds traversal of wide containers
    # and repeated references; the depth limit handles cycles.
    if depth >= _MAX_REPR_DEPTH:
        yield "<nested value>"
    elif type(value) is dict:
        yield "{"
        for index, (key, item) in enumerate(value.items()):
            if index:
                yield ", "
            yield from _sandbox_repr_parts(key, depth + 1)
            yield ": "
            yield from _sandbox_repr_parts(item, depth + 1)
        yield "}"
    elif type(value) is list or type(value) is tuple or type(value) is set or type(value) is frozenset:
        if not value and (type(value) is set or type(value) is frozenset):
            yield "set()" if type(value) is set else "frozenset()"
            return
        opening, closing = _CONTAINER_DELIMITERS[type(value)]
        yield opening
        for index, item in enumerate(value):
            if index:
                yield ", "
            yield from _sandbox_repr_parts(item, depth + 1)
        if type(value) is tuple and len(value) == 1:
            yield ","
        yield closing
    else:
        yield from _leaf_repr_parts(value, depth)


def sandbox_input_error(code: str, timeout: float | None, *, label: str) -> str | None:
    """Validate guest source and an optional timeout before starting a Monty worker."""
    try:
        if len(code) > _MAX_SOURCE_BYTES or len(code.encode("utf-8")) > _MAX_SOURCE_BYTES:
            return f"{label} code must be at most {_MAX_SOURCE_BYTES} UTF-8 bytes."
    except UnicodeEncodeError:
        return f"{label} code must be valid UTF-8."
    if not code.strip():
        return f"{label} code must not be empty."
    if "\x00" in code:
        return f"{label} code must not contain NUL characters."
    if timeout is not None and (isinstance(timeout, bool) or not 0 < timeout < math.inf):
        return f"{label} timeout must be a positive, finite number of seconds."
    return None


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

    def __init__(self, message: str, *, summary: str | None = None, worker_failed: bool = False) -> None:
        super().__init__(message)
        self._summary = summary
        self.worker_failed = worker_failed

    def bounded_message(self, limit: int) -> str:
        """Keep the exception summary alongside the first frames when a traceback is cut."""
        message = str(self)
        bounded = bounded_sandbox_text((message,), limit)
        if self._summary is None or message in (self._summary, bounded):
            return bounded
        trace = message.removesuffix(self._summary).removesuffix("\n")
        summary = bounded_sandbox_text((self._summary,), limit // 2)
        head = bounded_sandbox_text((trace,), limit - len(summary.encode("utf-8")) - 1)
        return "\n".join(part for part in (head, summary) if part)


@asynccontextmanager
async def _checkout_deadline(seconds: float | None, message: str, *, worker_failed: bool) -> AsyncIterator[None]:
    if seconds is None:
        yield
        return

    import pydantic_monty as monty  # noqa: PLC0415 - optional extra

    try:
        async with asyncio.timeout(seconds):
            yield
    except (TimeoutError, monty.MontyCrashedError):
        raise MontyExecutionError(message, worker_failed=worker_failed) from None


@asynccontextmanager
async def monty_checkout(
    label: str,
    seconds: float,
    memory_bytes: int,
    *,
    wall_timeout: float | None,
    os_policy: monty.OSPolicy | None = None,
) -> AsyncIterator[monty.AsyncMontySession]:
    """Check out one disposable sandbox, optionally bounding the entire run's wall time.

    With no wall deadline, bound admission and startup but let host calls wait on their own timeouts.
    """
    import pydantic_monty as monty  # noqa: PLC0415 - optional extra

    timeout = f"TimeoutError: {label} reached its time limit."
    worker_error = f"{label} could not run its Monty worker."
    try:
        binary_path = resolve_monty_binary()
    except FileNotFoundError:
        raise
    except OSError:
        raise MontyExecutionError(worker_error, worker_failed=True) from None
    startup_timeout = seconds if wall_timeout is None else None
    busy_error = f"{label} is busy; try again shortly."
    try:
        async with AsyncExitStack() as stack:
            if wall_timeout is not None:
                await stack.enter_async_context(asyncio.timeout(wall_timeout))
            async with _checkout_deadline(startup_timeout, busy_error, worker_failed=False):
                await stack.enter_async_context(_sandbox_slots())
            async with _checkout_deadline(startup_timeout, worker_error, worker_failed=True):
                pool = await stack.enter_async_context(
                    monty.AsyncMonty(
                        binary_path=binary_path,
                        min_processes=0,
                        pre_warm=0,
                        max_processes=1,
                        max_checkouts_per_worker=1,
                        execution_clock="cpu" if sys.platform == "linux" else "wall",
                        # Per IPC turn, with headroom for worker scheduling and limit reporting.
                        request_timeout=seconds + 5.0,
                        feed_duration_limit_grace=1.0,
                        turn_duration_limit_grace=1.0,
                    ),
                )
                session = await stack.enter_async_context(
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
                    ),
                )
            yield session
    except (monty.MontySyntaxError, monty.MontyRuntimeError) as exc:
        detail = exc.exception()
        if isinstance(detail, TimeoutError) and not exc.traceback():
            raise MontyExecutionError(timeout) from None
        # Monty 1.7 attaches frames to heap-limit failures too and exposes no separate resource flag.
        if isinstance(detail, MemoryError) and re.fullmatch(
            r"memory limit exceeded: [0-9]+ bytes > [0-9]+ bytes",
            str(detail),
        ):
            message = f"{type(detail).__name__}: {detail}"
            raise MontyExecutionError(message) from None
        # Monty numbers REPL inputs, including functions defined in earlier cells.
        message = re.sub(
            r'\n  File "<python-input-\d+>", line ',
            '\n  File "main.py", line ',
            exc.display(format="traceback"),
        )
        raise MontyExecutionError(message, summary=exc.display(format="type-msg")) from None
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
