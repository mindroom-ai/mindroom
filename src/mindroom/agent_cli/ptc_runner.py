"""Execute foreground Python with inline MindRoom helpers."""

from __future__ import annotations

import ast
import json
import linecache
import os
import sys
import threading
import traceback
import types
from contextlib import contextmanager, suppress
from io import TextIOWrapper
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, Self, cast

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator
    from typing import TextIO

__all__ = ["run_python"]

_COMMAND_FILENAME = "<string>"
_STDIN_FILENAME = "<stdin>"
_MAX_SPILL_BYTES = 8 * 1024 * 1024
_CHUNK_SIZE = 8192
_PRETTY_BYTES = 1024
_HELP = """usage: mindroom-agent python [--max-output BYTES] [-c CODE | - | FILE] [ARG ...]

Pre-imported helpers: tool, shell, foreach, parallel, list_tools, search_tools, describe_tool, shape.
Concurrency: foreach(items, fn, *, max_concurrent=None) and parallel([fn1, fn2], *, max_concurrent=None)
(parallel takes zero-arg callables, e.g. parallel([lambda: tool("a.x"), lambda: tool("b.y")]), not tuples).
Example: mindroom-agent python -c 'foreach([2,3,4], lambda n: tool("calculator.calculate", action="multiply", a=n, b=n))'
With no source argument, read stdin. In -c and stdin modes, print a non-None final expression as JSON
(pretty when small, compact otherwise) or repr.
shape(value, max_depth=3) previews keys, types and sample structure without printing the full value.
--max-output BYTES caps Python text stdout measured as UTF-8, including the final expression (default 0, unlimited).
On overflow, stderr names the workspace spill file (.mindroom/ptc), which saves at most 8 MiB.
Only text written during script execution is capped. Subprocess and direct descriptor writes are not captured.
Outer shell limits still apply.
For a tool parameter named cached, use tool("kit", "fn", {"cached": False}).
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


def _write_stderr(text: str) -> None:
    stream = sys.stderr
    if text and stream is not None:
        with suppress(OSError, ValueError):
            stream.write(text)
            stream.flush()


class _Stdout:
    """Track newlines; if capped, stream a prefix and save overflow for later inspection."""

    def __init__(self, stream: TextIO, limit: int) -> None:
        self.stream = stream
        self.needs_newline = False
        self._limit = limit
        self._remaining = limit or None
        self._lock = threading.RLock()
        self._prefix = bytearray()
        self._spill = None
        self._partial = ""
        if limit:
            self._directory = Path(os.environ.get("MINDROOM_AGENT_WORKSPACE") or ".").absolute() / ".mindroom" / "ptc"

    def write(self, text: str) -> int:
        if not isinstance(text, str):
            msg = f"write() argument must be str, not {type(text).__name__}"
            raise TypeError(msg)
        with self._lock:
            if self._remaining is None:
                count = self.stream.write(text)
            else:
                for start in range(0, len(text), _CHUNK_SIZE):
                    self._write_bytes(text[start : start + _CHUNK_SIZE].encode(errors="backslashreplace"))
                count = len(text)
                if count > _CHUNK_SIZE and self._remaining >= 0:
                    # Flush the buffered tail so later stderr cannot overtake this write.
                    self.stream.flush()
            if count > 0:
                self.needs_newline = not text.endswith("\n", 0, count)
        return count

    def _write_bytes(self, data: bytes) -> None:
        assert self._remaining is not None
        remaining = self._remaining
        self._remaining -= len(data)
        if remaining > 0:
            self.stream.write(data[:remaining].decode(errors="ignore"))
        if self._remaining >= 0:
            # Keep one extra byte so the spill writer detects a clipped prefix even with a large stdout cap.
            self._prefix.extend(data[: _MAX_SPILL_BYTES + 1 - len(self._prefix)])
            return
        if remaining >= 0:
            self.stream.flush()  # The capped prefix may have lost its line-buffering newline.
            with suppress(OSError):
                self._directory.mkdir(parents=True, exist_ok=True)
                self._spill = NamedTemporaryFile(  # noqa: SIM115 - finish() closes the spill after the last write.
                    mode="wb",
                    buffering=0,
                    delete=False,
                    dir=self._directory,
                    prefix="stdout-",
                    suffix=".txt",
                )
            self._save(self._prefix)
            self._prefix.clear()
        self._save(data)

    def _save(self, data: bytes | bytearray) -> None:
        if (file := self._spill) is None or self._partial:
            return
        try:
            room = _MAX_SPILL_BYTES - file.tell()
            clipped = len(data) > room
            chunk = data[:room].decode(errors="ignore").encode() if clipped else data
            if file.write(chunk) != len(chunk):
                self._partial = "write failed"
            elif clipped:
                self._partial = "8 MiB limit"
        except OSError:
            self._partial = "write failed"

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
        return _PRETTY_BYTES if self._remaining is None else max(0, min(_PRETTY_BYTES, self._remaining - 1))

    def finish(self) -> None:
        with self._lock:
            remaining, self._remaining = self._remaining, None
            self._prefix.clear()
            if remaining is None or remaining >= 0:
                return
            notice = "output could not be saved"
            if self._spill is not None:
                try:
                    self._spill.close()
                except OSError:
                    self._partial = "write failed"
                saved = f"partial output ({self._partial})" if self._partial else "full output"
                notice = f"{saved}: {self._spill.name!a}"
        _write_stderr(f"mindroom-agent python: stdout truncated at {self._limit} bytes; {notice}\n")


@contextmanager
def _capture_stdout(limit: int) -> Iterator[_Stdout | None]:
    previous = sys.stdout
    line_buffering = None
    if isinstance(previous, TextIOWrapper):
        with suppress(OSError, ValueError):
            line_buffering = previous.line_buffering
            previous.reconfigure(line_buffering=True)
    output = _Stdout(previous, limit) if previous is not None else None
    if output is not None:
        sys.stdout = output  # type: ignore[invalid-assignment]
    try:
        yield output
    finally:
        if output is not None and sys.stdout is output:
            sys.stdout = previous
        for stream in (stream for stream in (previous, sys.stdout, sys.stderr) if stream is not None):
            with suppress(AttributeError, OSError, ValueError):
                cast("TextIO", stream).flush()
        if line_buffering is not None and isinstance(previous, TextIOWrapper):
            with suppress(OSError, ValueError):
                previous.reconfigure(line_buffering=line_buffering)
        if output is not None:
            output.finish()


def _shape(value: object, max_depth: int = 3) -> object:
    """Preview dict keys and types, list lengths and a sample, including JSON objects or arrays in strings."""
    if isinstance(value, str) and value.lstrip().startswith(("{", "[")):
        with suppress(ValueError, RecursionError):
            value = json.loads(value)
    if isinstance(value, list | tuple):
        result = {"length": len(value)}
        return result | ({"sample": _shape(value[0], max_depth - 1)} if value and max_depth > 0 else {})
    if isinstance(value, dict) and max_depth > 0:
        keys = {str(key)[:64]: _shape(item, max_depth - 1) for key, item in islice(value.items(), 8)}
        return keys | ({"(omitted keys)": len(value) - 8} if len(value) > 8 else {})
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


def _execute_inline(source: str, filename: str, namespace: dict[str, object], output: _Stdout | None) -> None:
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
    if value is not None and sys.stdout is not None:
        pretty_limit = _PRETTY_BYTES
        if output is not None and sys.stdout is output:
            if output.needs_newline:
                print()
            pretty_limit = output.pretty_limit()
        _display(value, pretty_limit)


def _execute(source: str | bytes, filename: str, file: Path | None, output: _Stdout | None) -> None:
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


def _run(source: str | bytes, filename: str, argv: list[str], limit: int, *, file: Path | None = None) -> int:
    from mindroom import workflow  # noqa: PLC0415 - Keep help lightweight.

    original_argv, original_path = sys.argv, sys.path
    original_main = sys.modules.get("__main__")
    with workflow.record_inline_calls() as recorder:
        try:
            with _capture_stdout(limit) as output:
                sys.argv, sys.path = argv.copy(), original_path.copy()
                _execute(source, filename, file, output)
        except SystemExit as exc:
            if exc.code is None or isinstance(exc.code, int):
                status = int(exc.code or 0)
            else:
                _write_stderr(f"{exc.code}\n")
                status = 1
        except KeyboardInterrupt:
            _write_stderr(recorder.failure_summary())
            raise
        except Exception as exc:
            tb = exc.__traceback__
            while tb is not None and tb.tb_frame.f_globals is globals():
                tb = tb.tb_next
            _write_stderr("".join(traceback.format_exception(type(exc), exc, tb)))
            status = 1
        else:
            return 0
        finally:
            if isinstance(source, str):
                linecache.cache.pop(filename, None)
            sys.argv, sys.path = original_argv, original_path
            if original_main is None:
                sys.modules.pop("__main__", None)
            else:
                sys.modules["__main__"] = original_main
        if status:
            _write_stderr(recorder.failure_summary())
        return status


def _input_error(message: str) -> int:
    _write_stderr(f"mindroom-agent python: {message}\n")
    return 2


def run_python(argv: list[str]) -> int:
    """Read runner options before the Python source; preserve every argument after it."""
    limit = 0
    if argv and (argv[0] == "--max-output" or argv[0].startswith("--max-output=")):
        flag, *argv = argv
        _, equals, value = flag.partition("=")
        if not equals:
            value = argv[0] if argv else None
            argv = argv[1:]
        try:
            limit = int(value) if value is not None else -1
        except ValueError:
            limit = -1
        if limit < 0:
            message = "--max-output requires BYTES" if value is None else "--max-output must be a non-negative integer"
            return _input_error(message)

    argv = argv or ["-"]
    mode = argv[0]
    if mode in {"-h", "--help"}:
        print(_HELP, end="")
        return 0
    file = None
    if mode == "-c":
        if len(argv) < 2:
            return _input_error("-c requires a CODE argument")
        _, source, *rest = argv
        argv, filename = [mode, *rest], _COMMAND_FILENAME
    elif mode != "-" and mode.startswith("-"):
        return _input_error(f"unknown option {mode!r}; see --help")
    else:
        file = None if mode == "-" else Path(mode)
        filename = str(file) if file is not None else _STDIN_FILENAME
        try:
            source = sys.stdin.read() if file is None else file.read_bytes()
        except (OSError, ValueError) as exc:
            target = "stdin" if file is None else f"file {mode!r}"
            return _input_error(f"cannot read {target}: {exc}")
    return _run(source, filename, argv, limit, file=file)
