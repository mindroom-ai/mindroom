"""Execute foreground Python with inline MindRoom helpers."""

from __future__ import annotations

import ast
import json
import linecache
import sys
import traceback
import types
from contextlib import contextmanager, suppress
from io import TextIOWrapper
from pathlib import Path
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator
    from typing import TextIO

_COMMAND_FILENAME = "<string>"
_STDIN_FILENAME = "<stdin>"
_HELP = """usage: mindroom-agent python [-c CODE | - | FILE] [ARG ...]

Pre-imported helpers (no import needed): tool, shell, foreach, parallel, list_tools, search_tools, describe_tool.
Example: mindroom-agent python -c 'tool("calculator", "calculate", action="multiply", a=6, b=7)'
With no source argument, read stdin.
In -c and stdin modes, print a non-None final expression as JSON or repr.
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
    def __init__(self, stream: TextIO) -> None:
        self.stream = stream
        self.needs_newline = False

    def write(self, text: str) -> int:
        count = self.stream.write(text)
        if count:
            self.needs_newline = not text.endswith("\n")
        return count

    def writelines(self, lines: Iterable[str]) -> None:
        for line in lines:
            self.write(line)

    def __getattr__(self, name: str) -> object:
        return getattr(self.stream, name)


def _execute_inline(source: str, filename: str, namespace: dict[str, object]) -> None:
    tree = cast("ast.Module", compile(source, filename, "exec", ast.PyCF_ONLY_AST, dont_inherit=True))
    last = tree.body[-1] if tree.body else None
    if not isinstance(last, ast.Expr):
        exec(compile(tree, filename, "exec", dont_inherit=True), namespace)  # noqa: S102
        return
    tree.body.pop()
    prefix = compile(tree, filename, "exec", dont_inherit=True)
    expression = compile(ast.Expression(last.value), filename, "eval", dont_inherit=True)
    stdout = sys.stdout
    tracked = _Stdout(stdout)
    sys.stdout = tracked  # type: ignore[invalid-assignment]
    try:
        exec(prefix, namespace)  # noqa: S102
        value = eval(expression, namespace)  # noqa: S307
        if value is not None:
            try:
                text = json.dumps(value, ensure_ascii=False, allow_nan=False)
            except (TypeError, ValueError, RecursionError):
                text = repr(value)
            if sys.stdout is tracked and tracked.needs_newline:
                print()
            print(text)
    finally:
        if sys.stdout is tracked:
            sys.stdout = stdout


def _execute(source: str | bytes, filename: str, file: Path | None) -> None:
    from mindroom import workflow  # noqa: PLC0415 - Keep the SDK out of CLI startup and help.

    entry = types.ModuleType("__main__")
    if filename != _COMMAND_FILENAME:
        entry.__file__ = filename
    entry.__dict__.update({name: getattr(workflow, name) for name in _HELPERS})
    sys.modules["__main__"] = entry
    directory = str(file.resolve().parent if file is not None else Path.cwd())
    if directory not in sys.path:
        sys.path.append(directory)

    if isinstance(source, str):
        linecache.cache[filename] = (len(source), None, source.splitlines(keepends=True), filename)
        _execute_inline(source, filename, entry.__dict__)
    else:
        exec(compile(source, filename, "exec", dont_inherit=True), entry.__dict__)  # noqa: S102


@contextmanager
def _line_buffered_output() -> Iterator[None]:
    stdout = sys.stdout
    original = None
    if isinstance(stdout, TextIOWrapper):
        with suppress(OSError, ValueError):
            original = stdout.line_buffering
            stdout.reconfigure(line_buffering=True)
    try:
        yield
    finally:
        for stream in (sys.stdout, sys.stderr):
            with suppress(AttributeError, OSError, ValueError):
                stream.flush()
        if original is not None and isinstance(stdout, TextIOWrapper):
            with suppress(OSError, ValueError):
                stdout.reconfigure(line_buffering=original)


def _run(source: str | bytes, filename: str, argv: list[str], *, file: Path | None = None) -> int:
    original_argv, original_path = sys.argv, sys.path
    original_main = sys.modules.get("__main__")
    with _line_buffered_output():
        try:
            sys.argv, sys.path = argv.copy(), original_path.copy()
            _execute(source, filename, file)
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


def _run_stdin(argv: list[str]) -> int:
    try:
        source = sys.stdin.read()
    except (OSError, ValueError) as exc:
        return _input_error(f"cannot read stdin: {exc}")
    return _run(source, _STDIN_FILENAME, argv or ["-"])


def _run_file(argv: list[str]) -> int:
    file = Path(argv[0])
    try:
        contents = file.read_bytes()
    except (OSError, ValueError) as exc:
        return _input_error(f"cannot read file {argv[0]!r}: {exc}")
    return _run(contents, str(file), argv, file=file)


def run_python(argv: list[str]) -> int:
    """Select the Python source without parsing or rewriting any of its arguments."""
    if not argv or argv[0] == "-":
        return _run_stdin(argv)

    mode, *args = argv
    if mode in {"-h", "--help"}:
        print(_HELP, end="")
        return 0
    if mode == "-c":
        if not args:
            return _input_error("-c requires a CODE argument")
        code, *rest = args
        return _run(code, _COMMAND_FILENAME, ["-c", *rest])
    if mode.startswith("-"):
        return _input_error(f"unknown option {mode!r}; see --help")
    return _run_file(argv)
