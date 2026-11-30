"""Execute foreground Python with inline MindRoom helpers."""

from __future__ import annotations

import ast
import json
import linecache
import os
import signal
import sys
import threading
import traceback
import types
from contextlib import contextmanager, suppress
from io import TextIOWrapper
from itertools import islice
from pathlib import Path
from stat import S_ISREG
from tempfile import mkstemp
from typing import TYPE_CHECKING, Self, cast

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator
    from typing import BinaryIO, TextIO

_COMMAND_FILENAME = "<string>"
_STDIN_FILENAME = "<stdin>"
_DEFAULT_MAX_OUTPUT = 16 * 1024
_CHUNK_SIZE = 8192
_HELP = f"""usage: mindroom-agent python [--max-output BYTES] [-c CODE | - | FILE] [ARG ...]

Pre-imported helpers: tool, shell, foreach, parallel, list_tools, search_tools, describe_tool, shape.
Example: mindroom-agent python -c 'foreach([2,3,4], lambda n: tool("calculator.calculate", action="multiply", a=n, b=n))'
With no source argument, read stdin. In -c and stdin modes, print a non-None final expression as JSON or repr.
shape(value, max_depth=3) previews keys, types and sample structure without printing the full value.
--max-output BYTES caps Python text stdout (including the final expression); default {_DEFAULT_MAX_OUTPUT}, 0 unlimited.
When stdout is redirected to a regular file, the default is unlimited; an explicit cap still applies.
Subprocess, direct descriptor and atexit writes are outside the cap.
With a cap, only the initial prefix streams live. Flush cannot release the withheld preview before script exit.
On overflow, full output is saved under .mindroom/ptc if writable. Outer shell limits still apply. For a tool parameter named cached, use tool("kit", "fn", {{"cached": False}}).
"""
_HELPERS = (
    "tool",
    "shell",
    "foreach",
    "parallel",
    "ShellResult",
    "ToolError",
    "PartialFailure",
    "WorkflowError",
    "list_tools",
    "search_tools",
    "describe_tool",
)


class _Stdout:
    """Stream a prefix, retain a bounded preview, and save complete Python text on overflow."""

    def __init__(self, stream: TextIO, limit: int) -> None:
        self.stream, self.limit = stream, limit
        self.needs_newline = False
        self._lock = threading.RLock()
        self._directory = Path(os.environ.get("MINDROOM_AGENT_WORKSPACE") or ".").absolute() / ".mindroom" / "ptc"
        self._buffer = bytearray()
        self._emitted = 0
        self._overflow = False
        self._spill: tuple[Path, BinaryIO] | None = None

    def write(self, text: str) -> int:
        with self._lock:
            if not self.limit:
                self.stream.write(text)
            else:
                for start in range(0, len(text), _CHUNK_SIZE):
                    self._write_bytes(text[start : start + _CHUNK_SIZE].encode(errors="backslashreplace"))
            if text:
                self.needs_newline = not text.endswith("\n")
        return len(text)

    def _write_bytes(self, data: bytes) -> None:
        self._buffer.extend(data)
        if not self._overflow:
            head = self._buffer[self._emitted : self.limit // 2].decode(errors="ignore")
            if head:
                self._emitted += len(head.encode())
                self.stream.write(head)
            if len(self._buffer) <= self.limit:
                return
            self._overflow = True
            with suppress(OSError):
                self._directory.mkdir(parents=True, exist_ok=True)
                fd, name = mkstemp(dir=self._directory, prefix="stdout-", suffix=".txt")
                self._spill = (Path(name), os.fdopen(fd, "wb", buffering=0))
            self._save(self._buffer)
        else:
            self._save(data)
        # Once we've spilled, only the tail and the already streamed head are useful for display.
        del self._buffer[: max(0, len(self._buffer) - (self.limit - self._emitted))]

    def _save(self, data: bytes | bytearray) -> None:
        if self._spill is not None:
            path, file = self._spill
            with suppress(OSError):
                if file.write(data) == len(data):
                    return
            self._spill = None
            with suppress(OSError):
                file.close()
            with suppress(OSError):
                path.unlink()

    def writelines(self, lines: Iterable[str]) -> None:
        for line in lines:
            self.write(line)

    def close(self) -> None:
        self.finish()
        self.stream.close()

    def __enter__(self) -> Self:
        self.stream.__enter__()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __getattr__(self, name: str) -> object:
        return getattr(self.stream, name)

    def pretty_limit(self) -> int:
        if self._overflow:
            return 0
        return 1024 if not self.limit else max(0, min(1024, self.limit - len(self._buffer) - 1))

    def finish(self) -> None:
        with self._lock:
            if not self.limit:
                return
            # Code may have cached our write method (e.g. in atexit); future writes go straight downstream.
            limit, self.limit = self.limit, 0
            buffer, self._buffer = self._buffer, bytearray()
            if not self._overflow and len(buffer) <= limit:
                if self._emitted < len(buffer):
                    self.stream.write(buffer[self._emitted :].decode())
                return
            notice = "\n… [stdout truncated; full output could not be saved]\n"
            if self._spill is not None:
                path, file = self._spill
                self._spill = None
                with suppress(OSError):
                    file.close()
                    notice = f"\n… [stdout truncated; full output: {path}]\n"
            available = limit - self._emitted
            notice_bytes = len(notice.encode(errors="replace"))
            if notice_bytes > available // 2:
                print(notice.strip(), file=sys.stderr)
            else:
                self.stream.write(notice)
                available -= notice_bytes
            if available:
                self.stream.write(buffer[-available:].decode(errors="ignore"))


@contextmanager
def _capture_stdout(limit: int) -> Iterator[_Stdout]:
    previous = sys.stdout
    line_buffering = None
    if isinstance(previous, TextIOWrapper):
        with suppress(OSError, ValueError):
            line_buffering = previous.line_buffering
            previous.reconfigure(line_buffering=True)
    output = _Stdout(previous, limit)
    sys.stdout = output  # type: ignore[invalid-assignment]
    try:
        yield output
    finally:
        sys.stdout = previous
        try:
            output.finish()
        finally:
            for stream in (previous, sys.stderr):
                with suppress(AttributeError, OSError, ValueError):
                    stream.flush()
            if line_buffering is not None and isinstance(previous, TextIOWrapper):
                with suppress(OSError, ValueError):
                    previous.reconfigure(line_buffering=line_buffering)


def _shape(value: object, max_depth: int = 3) -> object:
    """Preview dict keys and types, list lengths and a sample, including JSON objects or arrays in strings."""
    if isinstance(value, str) and value.lstrip().startswith(("{", "[")):
        with suppress(ValueError, RecursionError):
            value = json.loads(value)
    if isinstance(value, list | tuple):
        result = {"length": len(value)}
        return result | ({"sample": _shape(value[0], max_depth - 1)} if value and max_depth > 0 else {})
    if isinstance(value, dict) and max_depth > 0:
        return {str(key)[:64]: _shape(item, max_depth - 1) for key, item in islice(value.items(), 8)}
    return type(value).__name__


def _display(value: object, pretty_limit: int) -> None:
    try:
        text = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        if len(text) <= pretty_limit:
            pretty = json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2)
            if len(pretty.encode(errors="backslashreplace")) <= pretty_limit:
                text = pretty
    except (TypeError, ValueError, RecursionError):
        text = repr(value)
    print(text)


def _execute_inline(source: str, filename: str, namespace: dict[str, object], output: _Stdout) -> None:
    tree = cast("ast.Module", compile(source, filename, "exec", ast.PyCF_ONLY_AST, dont_inherit=True))
    last = tree.body[-1] if tree.body else None
    if not isinstance(last, ast.Expr):
        exec(compile(tree, filename, "exec", dont_inherit=True), namespace)  # noqa: S102
        return
    tree.body.pop()
    prefix = compile(tree, filename, "exec", dont_inherit=True)
    expression = compile(ast.Expression(last.value), filename, "eval", dont_inherit=True)
    exec(prefix, namespace)  # noqa: S102
    value = eval(expression, namespace)  # noqa: S307
    if value is not None:
        if sys.stdout is output and output.needs_newline:
            print()
        _display(value, output.pretty_limit())


def _execute(source: str | bytes, filename: str, file: Path | None, output: _Stdout) -> None:
    from mindroom import workflow  # noqa: PLC0415 - Keep the SDK out of CLI startup and help.

    entry = types.ModuleType("__main__")
    if filename != _COMMAND_FILENAME:
        entry.__file__ = filename
    entry.__dict__.update({name: getattr(workflow, name) for name in _HELPERS})
    entry.__dict__["shape"] = _shape
    sys.modules["__main__"] = entry
    directory = str(file.resolve().parent if file is not None else Path.cwd())
    if directory not in sys.path:
        sys.path.append(directory)

    if isinstance(source, str):
        linecache.cache[filename] = (len(source), None, source.splitlines(keepends=True), filename)
        _execute_inline(source, filename, entry.__dict__, output)
    else:
        exec(compile(source, filename, "exec", dont_inherit=True), entry.__dict__)  # noqa: S102


class _PythonSignal(BaseException):
    def __init__(self, signum: int) -> None:
        self.signum = signum


@contextmanager
def _signal_handlers(stop: Callable[[], None]) -> Iterator[None]:
    """One signal fences and cancels calls before unwind; a second takes the default action."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    first: int | None = None
    restoring = False

    def handle(signum: int, _frame: object) -> None:
        nonlocal first
        if first is not None:
            signal.signal(signum, signal.SIG_DFL)
            signal.raise_signal(signum)
        first = signum
        stop()
        if not restoring:
            raise _PythonSignal(signum)

    previous = []
    try:
        for sig in (signal.SIGINT, signal.SIGTERM):
            previous.append((sig, signal.getsignal(sig)))
            signal.signal(sig, handle)
        yield
    finally:
        restoring = True
        for sig, handler in previous:
            signal.signal(sig, handler)
    if first is not None:
        raise _PythonSignal(first)


def _run(source: str | bytes, filename: str, argv: list[str], limit: int, *, file: Path | None = None) -> int:
    from mindroom import workflow  # noqa: PLC0415 - Keep help lightweight.

    with workflow.record_inline_calls() as recorder:
        status = 1
        try:
            with _capture_stdout(limit) as output, _signal_handlers(recorder.stop):
                status = _run_script(source, filename, argv, file, output)
        except _PythonSignal as exc:
            print(
                f"mindroom-agent python: interrupted by {signal.Signals(exc.signum).name}",
                file=sys.stderr,
                flush=True,
            )
            status = 128 + exc.signum
        finally:
            if status:
                recorder.report_failure()
        return status


def _run_script(source: str | bytes, filename: str, argv: list[str], file: Path | None, output: _Stdout) -> int:
    original_argv, original_path = sys.argv, sys.path
    original_main = sys.modules.get("__main__")
    try:
        sys.argv, sys.path = argv.copy(), original_path.copy()
        _execute(source, filename, file, output)
    except SystemExit as exc:
        if exc.code is None:
            return 0
        if isinstance(exc.code, int):
            return int(exc.code)
        print(exc.code, file=sys.stderr)
        return 1
    except Exception as exc:
        tb = exc.__traceback__
        while tb is not None and tb.tb_frame.f_globals is globals():
            tb = tb.tb_next
        traceback.print_exception(type(exc), exc, tb)
        return 1
    finally:
        if isinstance(source, str):
            linecache.cache.pop(filename, None)
        sys.argv, sys.path = original_argv, original_path
        if original_main is None:
            sys.modules.pop("__main__", None)
        else:
            sys.modules["__main__"] = original_main
    return 0


def _input_error(message: str) -> int:
    print(f"mindroom-agent python: {message}", file=sys.stderr)
    return 2


def _run_stdin(argv: list[str], limit: int) -> int:
    try:
        source = sys.stdin.read()
    except (OSError, ValueError) as exc:
        return _input_error(f"cannot read stdin: {exc}")
    return _run(source, _STDIN_FILENAME, argv or ["-"], limit)


def _run_file(argv: list[str], limit: int) -> int:
    file = Path(argv[0])
    try:
        contents = file.read_bytes()
    except (OSError, ValueError) as exc:
        return _input_error(f"cannot read file {argv[0]!r}: {exc}")
    return _run(contents, str(file), argv, limit, file=file)


def _default_output_limit() -> int:
    with suppress(AttributeError, OSError, ValueError):
        if S_ISREG(os.fstat(sys.stdout.fileno()).st_mode):
            return 0
    return _DEFAULT_MAX_OUTPUT


def run_python(argv: list[str]) -> int:
    """Read runner options before the Python source; preserve every argument after it."""
    limit = _default_output_limit()
    if argv and (argv[0] == "--max-output" or argv[0].startswith("--max-output=")):
        flag, *argv = argv
        if "=" in flag:
            value = flag.partition("=")[2]
        elif argv:
            value, *argv = argv
        else:
            return _input_error("--max-output requires BYTES")
        try:
            limit = int(value)
        except ValueError:
            limit = -1
        if limit < 0:
            return _input_error("--max-output must be a non-negative integer")
    return _run_argv(argv, limit)


def _run_argv(argv: list[str], limit: int) -> int:
    if not argv or argv[0] == "-":
        return _run_stdin(argv, limit)

    mode, *args = argv
    if mode in {"-h", "--help"}:
        print(_HELP, end="")
        return 0
    if mode == "-c":
        if not args:
            return _input_error("-c requires a CODE argument")
        code, *rest = args
        return _run(code, _COMMAND_FILENAME, ["-c", *rest], limit)
    if mode.startswith("-"):
        return _input_error(f"unknown option {mode!r}; see --help")
    return _run_file(argv, limit)
