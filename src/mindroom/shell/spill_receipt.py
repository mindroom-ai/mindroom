"""Recognize a generated shell spill receipt at the start of a result, without reading its file."""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "SHELL_RESULT_HEADER",
    "SPILL_DIRECTORY",
    "SPILL_HINT_PATH",
    "SPILL_INSPECT",
    "SPILL_NAME",
    "ShellSpillReceipt",
    "extract_shell_spill_receipt",
]

SPILL_DIRECTORY = "mindroom_tool_outputs"
SPILL_NAME = re.compile(r"shell-spill-[0-9a-f]{32}\.txt")
SPILL_INSPECT = " (inspect in parts with read_file offset/limit or grep/sed)."
SHELL_RESULT_HEADER = r"(?:\[worker: [^\n]*\]\n)?(?:(?:Exit code -?[0-9]+|Stopped after [0-9.e+-]+s\.)\n)?"
SPILL_HINT_PATH = re.compile(
    rf"(?P<header>{SHELL_RESULT_HEADER})"
    r"\[(?:Inline preview clipped\. )?(?P<saved_clause>(?:Full output|First (?P<limit>[0-9]+ (?:MiB|bytes))) saved to "
    rf"(?P<path>(?:[^\n]*/)?{SPILL_DIRECTORY}/(?P<name>{SPILL_NAME.pattern})))"
    rf"(?:{re.escape(SPILL_INSPECT)})?\](?=\n|\Z)",
)


@dataclass(frozen=True, slots=True)
class ShellSpillReceipt:
    """The exact shell status, saved-output description, and path carried by the receipt."""

    header: str
    saved_clause: str
    path: str


def extract_shell_spill_receipt(text: str) -> ShellSpillReceipt | None:
    """Return a receipt only in the shell header, never one quoted in the output preview."""
    match = SPILL_HINT_PATH.match(text)
    return ShellSpillReceipt(match["header"], match["saved_clause"], match["path"]) if match is not None else None
