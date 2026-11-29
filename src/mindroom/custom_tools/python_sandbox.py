"""Run snippets in disposable Monty workers without granting host capabilities."""

from __future__ import annotations

import asyncio
import math
import os
import site
import sys
import sysconfig
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal
from importlib import metadata as importlib_metadata
from itertools import chain
from pathlib import Path
from typing import TYPE_CHECKING
from weakref import ReferenceType, WeakKeyDictionary, ref

from pydantic import StrictFloat  # noqa: TC002 - tool validation uses this annotation at runtime.

from mindroom.tool_system.authoring import Toolkit, tool
from mindroom.tool_system.tool_function import ToolOutcome

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

_MAX_SOURCE_BYTES = 65_536
_MAX_REPR_BYTES = 65_536
_MAX_REPR_DEPTH = 12
_MAX_INT_BITS = int(sys.int_info.default_max_str_digits * math.log2(10))
_MAX_PARALLEL_RUNS = min(4, os.cpu_count() or 2)
_LOOP_SLOTS: WeakKeyDictionary[asyncio.AbstractEventLoop, ReferenceType[asyncio.Semaphore]] = WeakKeyDictionary()
_CONTAINER_DELIMITERS: dict[type[object], tuple[str, str]] = {
    list: ("[", "]"),
    tuple: ("(", ")"),
    set: ("{", "}"),
    frozenset: ("frozenset({", "})"),
}
_TRUNCATED = "... (truncated)"
_TIMEOUT_ERROR = "TimeoutError: Python Sandbox reached its time limit."
_MISSING_BINARY_ERROR = "Python Sandbox could not find the Monty executable; reinstall the python_sandbox extra."
_WORKER_ERROR = "Python Sandbox could not run its Monty worker."


def _sandbox_slots() -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    cached = _LOOP_SLOTS.get(loop)
    if cached is not None and (slots := cached()) is not None:
        return slots
    # Once contended, a semaphore holds its loop; weak values avoid retaining that loop.
    slots = asyncio.Semaphore(_MAX_PARALLEL_RUNS)
    _LOOP_SLOTS[loop] = ref(slots)
    return slots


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


def _resolve_monty_binary() -> Path:
    name = "monty.exe" if sys.platform == "win32" else "monty"
    for candidate in _monty_binary_candidates(name):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    raise FileNotFoundError(_MISSING_BINARY_ERROR)


def _bounded_text(parts: Iterable[str], limit: int) -> str:
    body = bytearray()
    for part in parts:
        remaining = limit - len(body)
        encoded = part[: remaining + 1].encode("utf-8", errors="replace")
        body.extend(encoded[:remaining])
        if len(encoded) > remaining:
            return body[: limit - len(_TRUNCATED)].decode("utf-8", errors="ignore") + _TRUNCATED
    return body.decode("utf-8")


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
        yield from _repr_parts(item, depth + 1)
    yield ")"


def _repr_parts(value: object, depth: int = 0) -> Iterator[str]:
    # Do not invoke repr on containers or Monty proxies. A byte budget bounds traversal of wide containers
    # and repeated references; the depth limit handles cycles.
    if depth >= _MAX_REPR_DEPTH:
        yield "<nested value>"
    elif type(value) is dict:
        yield "{"
        for index, (key, item) in enumerate(value.items()):
            if index:
                yield ", "
            yield from _repr_parts(key, depth + 1)
            yield ": "
            yield from _repr_parts(item, depth + 1)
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
            yield from _repr_parts(item, depth + 1)
        if type(value) is tuple and len(value) == 1:
            yield ","
        yield closing
    else:
        yield from _leaf_repr_parts(value, depth)


def _input_error(code: str, timeout: float | None) -> str | None:
    try:
        if len(code) > _MAX_SOURCE_BYTES or len(code.encode("utf-8")) > _MAX_SOURCE_BYTES:
            return f"Python Sandbox code must be at most {_MAX_SOURCE_BYTES} UTF-8 bytes."
    except UnicodeEncodeError:
        return "Python Sandbox code must be valid UTF-8."
    if not code.strip():
        return "Python Sandbox code must not be empty."
    if "\x00" in code:
        return "Python Sandbox code must not contain NUL characters."
    if timeout is not None and (isinstance(timeout, bool) or not 0 < timeout < math.inf):
        return "Python Sandbox timeout must be a positive, finite number of seconds."
    return None


class PythonSandboxTools(Toolkit):
    """An isolated Python interpreter for bounded, in-memory computations."""

    name = "python_sandbox"
    read_only = True
    offer_background_after = False
    offer_output_path = False
    allow_output_files = False

    def __init__(
        self,
        max_memory_mb: float = 64,
        timeout_seconds: float = 10,
        max_output_bytes: int = 51_200,
    ) -> None:
        for name, value, low, high in (
            ("max_memory_mb", max_memory_mb, 8, 512),
            ("timeout_seconds", timeout_seconds, 0.5, 60),
            ("max_output_bytes", max_output_bytes, 1024, 1_048_576),
        ):
            if isinstance(value, bool) or not isinstance(value, int | float) or not low <= value <= high:
                msg = f"{name} must be a finite number between {low} and {high}."
                raise ValueError(msg)
        if max_output_bytes != int(max_output_bytes):
            msg = "max_output_bytes must be a whole number."
            raise ValueError(msg)
        self.max_memory_bytes = int(max_memory_mb * 1024**2)
        self.timeout_seconds = timeout_seconds
        self.max_output_bytes = int(max_output_bytes)
        super().__init__(name=self.name, tools=(self.python_sandbox,))

    @tool
    async def python_sandbox(self, code: str, timeout: StrictFloat | None = None) -> str | ToolOutcome:  # noqa: ASYNC109
        """Run a Python 3.14 subset in an isolated Monty sandbox.

        Returns printed output and the value of the final expression.

        No filesystem, environment variables, network, subprocesses, or third-party modules such as numpy, pandas,
        or requests. Use supported standard library modules including math, decimal, statistics, json, csv, tomllib,
        re, datetime, time, collections, itertools, functools, bisect, base64, hashlib, unicodedata,
        random, dataclasses, and asyncio. The optional timeout is in seconds and cannot exceed the configured limit.
        """
        if (error := _input_error(code, timeout)) is not None:
            return self._error(error)
        effective_timeout = self.timeout_seconds if timeout is None else min(timeout, self.timeout_seconds)
        try:
            import pydantic_monty as monty  # noqa: PLC0415 - optional extra
        except ImportError:
            return self._error(
                "Python Sandbox requires the python_sandbox optional extra.",
                counts_as_tool_failure=True,
            )

        collector = monty.CollectString(max_bytes=self.max_output_bytes)
        counts_as_tool_failure = False
        try:
            try:
                binary_path = _resolve_monty_binary()
            except FileNotFoundError:
                return self._error(_MISSING_BINARY_ERROR, counts_as_tool_failure=True)
            async with (
                asyncio.timeout(effective_timeout + 6.0),
                _sandbox_slots(),
                monty.AsyncMonty(
                    binary_path=binary_path,
                    min_processes=0,
                    pre_warm=0,
                    max_processes=1,
                    max_checkouts_per_worker=1,
                    execution_clock="cpu" if sys.platform == "linux" else "wall",
                    request_timeout=effective_timeout + 5.0,
                    feed_duration_limit_grace=1.0,
                    turn_duration_limit_grace=1.0,
                ) as pool,
                pool.checkout(
                    limits={
                        "max_memory": self.max_memory_bytes,
                        "max_feed_duration_secs": effective_timeout,
                        "max_turn_duration_secs": effective_timeout,
                        "max_recursion_depth": 200,
                        "max_suspensions": 200,
                        "max_total_sleep_secs": 0.0,
                    },
                    os_policy={
                        "datetime": "system",
                        "timezone": "utc",
                        "sleep": "zero",
                        "process_time": "zero",
                        "random_start": "system",
                    },
                ) as session,
            ):
                value = await session.feed_run(code, print_callback=collector)
        except (monty.MontySyntaxError, monty.MontyRuntimeError) as exc:
            # A single feed is the script, but Monty labels it as REPL input regardless of checkout's script_name.
            error = exc.display(format="traceback").replace(
                '\n  File "<python-input-0>", line ',
                '\n  File "main.py", line ',
            )
        except monty.MontyCrashedError as exc:
            error = _TIMEOUT_ERROR if exc.timed_out else _WORKER_ERROR
            counts_as_tool_failure = not exc.timed_out
        except TimeoutError:
            error = _TIMEOUT_ERROR
        except (monty.MontyError, OSError, RuntimeError, ValueError):
            # Pool startup and protocol errors may contain host executable or /proc paths.
            error = _WORKER_ERROR
            counts_as_tool_failure = True
        else:
            return self._output(collector.output, value)
        return self._error(error, collector.output, counts_as_tool_failure=counts_as_tool_failure)

    def _output(self, stdout: str, value: object) -> str:
        if value is None:
            return _bounded_text((stdout or "(no output)",), self.max_output_bytes)
        prefix = stdout + ("" if stdout.endswith("\n") else "\n") + "Result: " if stdout else ""
        if type(value) is str:
            return _bounded_text((prefix, value), self.max_output_bytes)
        limit = min(self.max_output_bytes, len(prefix.encode("utf-8")) + _MAX_REPR_BYTES)
        return _bounded_text(chain((prefix,), _repr_parts(value)), limit)

    def _error(self, message: str, stdout: str = "", *, counts_as_tool_failure: bool = False) -> ToolOutcome:
        parts = (message,)
        if stdout:
            message = _bounded_text(parts, self.max_output_bytes // 2)
            parts = (message, "\n\nPartial output:\n", stdout)
        return ToolOutcome(
            content=_bounded_text(parts, self.max_output_bytes),
            is_error=True,
            counts_as_tool_failure=counts_as_tool_failure,
        )
