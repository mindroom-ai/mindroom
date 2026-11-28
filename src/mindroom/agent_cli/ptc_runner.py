"""Stdlib-only entry point for foreground Python snippets."""

from __future__ import annotations

import ast
import json
import linecache
import os
import sys
import traceback
from typing import TYPE_CHECKING

from mindroom import workflow

if TYPE_CHECKING:
    from typing import TextIO

_FILENAME = "<run_code>"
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

    def __getattr__(self, name: str) -> object:
        return getattr(self.stream, name)


def _execute(code: str) -> None:
    namespace = {name: getattr(workflow, name) for name in _HELPERS} | {"__name__": "__main__"}
    tree = ast.parse(code, filename=_FILENAME, mode="exec")
    last = tree.body[-1] if tree.body else None
    if not isinstance(last, ast.Expr):
        exec(compile(tree, _FILENAME, "exec"), namespace)  # noqa: S102
        return
    tree.body.pop()
    stdout = sys.stdout
    tracked = _Stdout(stdout)
    sys.stdout = tracked  # type: ignore[invalid-assignment]
    try:
        exec(compile(tree, _FILENAME, "exec"), namespace)  # noqa: S102
        value = eval(compile(ast.Expression(last.value), _FILENAME, "eval"), namespace)  # noqa: S307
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


def main() -> int:
    """Execute the literal --code argument (including strings starting with a dash)."""
    if len(sys.argv) != 3 or sys.argv[1] != "--code":
        sys.stderr.write("Usage: python -P -m mindroom.agent_cli.ptc_runner --code CODE\n")
        return 2
    # Workspace imports come after the installed package and its SDK (Python is launched with -P).
    sys.path.append(os.getcwd())  # noqa: PTH109 - sys.path needs a string.
    code = sys.argv[2]
    linecache.cache[_FILENAME] = (len(code), None, code.splitlines(keepends=True), _FILENAME)
    try:
        _execute(code)
    except Exception as exc:
        frames = [frame for frame in traceback.extract_tb(exc.__traceback__) if frame.filename == _FILENAME]
        if frames:
            sys.stderr.write("Traceback (most recent call last):\n")
            sys.stderr.writelines(traceback.format_list(frames))
        sys.stderr.writelines(traceback.format_exception_only(exc))
        sys.stderr.flush()
        return 1
    finally:
        linecache.cache.pop(_FILENAME, None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
