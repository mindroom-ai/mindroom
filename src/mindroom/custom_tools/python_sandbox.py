"""Run snippets in disposable Monty workers without granting host capabilities."""

from __future__ import annotations

from itertools import chain

from pydantic import StrictFloat  # noqa: TC002 - tool validation uses this annotation at runtime.

from mindroom import monty_runtime
from mindroom.tool_system.authoring import Toolkit, tool
from mindroom.tool_system.tool_function import ToolOutcome

_MISSING_BINARY_ERROR = "Python Sandbox could not find the Monty executable; reinstall the python_sandbox extra."


class PythonSandboxTools(Toolkit):
    """An isolated Python interpreter for bounded, in-memory computations."""

    name = "python_sandbox"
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
        super().__init__(tools=(self.python_sandbox,))

    @tool(read_only=True)
    async def python_sandbox(self, code: str, timeout: StrictFloat | None = None) -> str | ToolOutcome:  # noqa: ASYNC109
        """Run a Python 3.14 subset in an isolated Monty sandbox.

        Returns printed output and the value of the final expression.

        No filesystem, environment variables, network, subprocesses, or third-party modules such as numpy, pandas,
        or requests. Use supported standard library modules including math, decimal, statistics, json, csv, tomllib,
        re, datetime, time, collections, itertools, functools, bisect, base64, hashlib, unicodedata,
        random, dataclasses, and asyncio. The optional timeout is in seconds and cannot exceed the configured limit.
        """
        if (error := monty_runtime.sandbox_input_error(code, timeout, label="Python Sandbox")) is not None:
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
        try:
            async with monty_runtime.monty_checkout(
                "Python Sandbox",
                effective_timeout,
                self.max_memory_bytes,
                timeout_grace=6.0,
                show_traceback=True,
                os_policy={
                    "datetime": "system",
                    "timezone": "utc",
                    "sleep": "zero",
                    "process_time": "zero",
                    "random_start": "system",
                },
            ) as session:
                value = await session.feed_run(code, print_callback=collector)
        except FileNotFoundError:
            return self._error(_MISSING_BINARY_ERROR, counts_as_tool_failure=True)
        except monty_runtime.MontyExecutionError as exc:
            return self._error(str(exc), collector.output, counts_as_tool_failure=exc.worker_failed)
        return self._output(collector.output, value)

    def _output(self, stdout: str, value: object) -> str:
        if value is None:
            return monty_runtime.bounded_sandbox_text((stdout or "(no output)",), self.max_output_bytes)
        prefix = stdout + ("" if stdout.endswith("\n") else "\n") + "Result: " if stdout else ""
        if type(value) is str:
            return monty_runtime.bounded_sandbox_text((prefix, value), self.max_output_bytes)
        limit = min(self.max_output_bytes, len(prefix.encode("utf-8")) + monty_runtime.MAX_SANDBOX_REPR_BYTES)
        return monty_runtime.bounded_sandbox_text(chain((prefix,), monty_runtime.sandbox_repr_parts(value)), limit)

    def _error(self, message: str, stdout: str = "", *, counts_as_tool_failure: bool = False) -> ToolOutcome:
        parts = (message,)
        if stdout:
            message = monty_runtime.bounded_sandbox_text(parts, self.max_output_bytes // 2)
            parts = (message, "\n\nPartial output:\n", stdout)
        return ToolOutcome(
            content=monty_runtime.bounded_sandbox_text(parts, self.max_output_bytes),
            is_error=True,
            counts_as_tool_failure=counts_as_tool_failure,
        )
