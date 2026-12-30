"""Tests for the filesystem tools."""

from __future__ import annotations

import contextlib
import fcntl
import json
import multiprocessing
import os
import pwd
import re
import shutil
import subprocess
import threading
import time
import tracemalloc
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

import mindroom.api.sandbox_runner as sandbox_runner_module
import mindroom.path_safety as path_safety_module
from mindroom.constants import resolve_primary_runtime_paths
from mindroom.custom_tools import filesystem as filesystem_module
from mindroom.custom_tools.filesystem import (
    FilesystemTools,
    _find_all_matches,
    _normalize_for_fuzzy,
    _run_ripgrep,
    _truncate_head,
    _truncate_line,
)
from mindroom.path_confinement import read_regular_file_within_root
from mindroom.path_safety import (
    _blocked_base_dir_message,
    format_path_for_output,
    read_resolved_file,
    resolve_base_dir_path,
    split_search_pattern,
    write_resolved_file,
)
from mindroom.tool_system.metadata import get_tool_by_name
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.tool_access import validate_tool_arguments
from mindroom.tool_system.tool_schema import tool_parameters, validated_entrypoint
from mindroom.tool_system.toolkits import adapt_toolkit

if TYPE_CHECKING:
    from contextlib import AbstractContextManager
    from pathlib import Path

    from mindroom.config.models import FileAccess


@pytest.fixture
def tmp_base(tmp_path: Path) -> Path:
    """Create a temporary base directory with some test files."""
    (tmp_path / "hello.py").write_text("print('hello')\nprint('world')\n")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "nested.txt").write_text("nested content\nline two\n")
    return tmp_path


@pytest.fixture
def tools(tmp_base: Path) -> FilesystemTools:
    """Create FilesystemTools with the tmp base."""
    return FilesystemTools(base_dir=str(tmp_base))


class TestTruncateHead:
    """Tests for _truncate_head."""

    def test_no_truncation_needed(self) -> None:
        """Small content is returned as-is."""
        result = _truncate_head("line1\nline2\nline3\n")
        assert not result.was_truncated
        assert result.total_lines == 3
        assert result.content == "line1\nline2\nline3\n"

    def test_truncation_by_lines(self) -> None:
        """Content exceeding max_lines is truncated."""
        content = "\n".join(f"line{i}" for i in range(1000))
        result = _truncate_head(content, max_lines=10, max_bytes=1_000_000)
        assert result.was_truncated
        assert len(result.content.splitlines()) == 10
        assert result.total_lines == 1000

    def test_truncation_by_bytes(self) -> None:
        """Content exceeding max_bytes is truncated."""
        content = "x" * 200 + "\n" + "y" * 200 + "\n"
        result = _truncate_head(content, max_lines=1000, max_bytes=250)
        assert result.was_truncated
        assert len(result.content.splitlines()) == 1


class TestFuzzyMatching:
    """Tests for fuzzy text matching helpers."""

    def test_normalize_strips_trailing_whitespace(self) -> None:
        """Trailing whitespace is stripped per line."""
        assert _normalize_for_fuzzy("hello   \nworld  ") == "hello\nworld"

    def test_normalize_smart_quotes(self) -> None:
        """Smart quotes are normalized to ASCII."""
        result = _normalize_for_fuzzy("\u201chello\u201d")
        assert result == '"hello"'

    def test_normalize_dashes(self) -> None:
        """Unicode dashes (U+2010-2015, U+2212) are normalized to hyphens."""
        result = _normalize_for_fuzzy("a\u2013b\u2014c\u2010d\u2212e")
        assert result == "a-b-c-d-e"

    def test_normalize_extended_spaces(self) -> None:
        """Extended Unicode spaces are normalized to regular spaces."""
        result = _normalize_for_fuzzy("a\u202fb\u205fc\u3000d")
        assert result == "a b c d"

    def test_exact_match_preferred(self) -> None:
        """Exact match is preferred over fuzzy."""
        matches = _find_all_matches("hello world", "hello")
        assert len(matches) == 1
        assert not matches[0].was_fuzzy
        assert (matches[0].start, matches[0].end) == (0, 5)

    def test_fuzzy_match_trailing_whitespace(self) -> None:
        """Fuzzy match handles trailing whitespace differences."""
        content = "def foo():   \n    pass\n"
        old = "def foo():\n    pass"
        matches = _find_all_matches(content, old)
        assert len(matches) == 1
        assert matches[0].was_fuzzy

    def test_no_match(self) -> None:
        """Returns empty list when text is not found."""
        assert _find_all_matches("hello world", "nonexistent") == []

    def test_count_exact(self) -> None:
        """Finds all exact occurrences."""
        assert len(_find_all_matches("aaa", "a")) == 3

    def test_count_fuzzy(self) -> None:
        """Finds fuzzy occurrences when exact match fails."""
        content = "hello   \nhello   \n"
        assert len(_find_all_matches(content, "hello\nhello")) == 1

    def test_empty_old_text_returns_no_matches(self) -> None:
        """Empty old_text should return no matches instead of hanging."""
        assert _find_all_matches("hello world", "") == []

    def test_old_text_normalized_to_empty_returns_no_matches(self) -> None:
        """Inputs that normalize to empty should return no matches."""
        assert _find_all_matches("hello world", "\n") == []


class TestReadFile:
    """Tests for FilesystemTools.read_file."""

    def test_read_simple(self, tools: FilesystemTools) -> None:
        """Reads a simple file with line numbers."""
        result = tools.read_file("hello.py")
        assert "print('hello')" in result
        assert "print('world')" in result
        assert "1|" in result

    def test_read_nested(self, tools: FilesystemTools) -> None:
        """Reads a file in a subdirectory."""
        result = tools.read_file("sub/nested.txt")
        assert "nested content" in result

    def test_read_missing(self, tools: FilesystemTools) -> None:
        """Returns error for missing files."""
        result = tools.read_file("nonexistent.py")
        assert "Error" in result

    def test_read_with_offset(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """Reads from a given offset."""
        content = "\n".join(f"line {i}" for i in range(1, 21))
        (tmp_base / "many.txt").write_text(content)
        result = tools.read_file("many.txt", offset=10)
        assert "line 10" in result
        assert "line 1|" not in result

    def test_read_with_limit(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """Respects line limit and shows pagination hint."""
        content = "\n".join(f"line {i}" for i in range(1, 21))
        (tmp_base / "many.txt").write_text(content)
        result = tools.read_file("many.txt", limit=5)
        assert "line 1" in result
        assert "offset=6" in result

    def test_read_offset_past_end(self, tools: FilesystemTools) -> None:
        """Returns error when offset exceeds file length."""
        result = tools.read_file("hello.py", offset=9999)
        assert "Error" in result
        assert "exceeds" in result

    def test_read_truncation_hint(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """Shows pagination hint for large files (>2000 lines)."""
        content = "\n".join(f"line {i}" for i in range(1, 3001))
        (tmp_base / "big.txt").write_text(content)
        result = tools.read_file("big.txt")
        assert "offset=" in result

    def test_read_not_a_file(self, tools: FilesystemTools) -> None:
        """Returns error when path is a directory."""
        result = tools.read_file("sub")
        assert "Error" in result
        assert "Not a file" in result

    def test_read_empty_file(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """Reading an existing empty file should succeed with empty output."""
        (tmp_base / "empty.txt").write_text("")
        result = tools.read_file("empty.txt")
        assert result == ""

    def test_read_rejects_non_positive_limit(self, tools: FilesystemTools) -> None:
        """Rejects invalid non-positive line limits."""
        result = tools.read_file("hello.py", limit=-1)
        assert "Error" in result
        assert "limit" in result

    def test_read_rejects_non_positive_offset(self, tools: FilesystemTools) -> None:
        """Rejects invalid non-positive offsets."""
        result = tools.read_file("hello.py", offset=0)
        assert "Error" in result
        assert "offset" in result

    def test_read_long_single_line_is_still_readable(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """Very long single-line files should return partial content, not an empty page."""
        (tmp_base / "single_long.txt").write_text("x" * 70_000)
        result = tools.read_file("single_long.txt")
        assert "1| " in result
        assert "[truncated]" in result

    def test_read_image_names_its_type_instead_of_returning_junk(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """An image read_file cannot decode is named as one, not decoded into replacement characters."""
        (tmp_base / "logo.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\xff\xfe")
        assert tools.read_file("logo.png") == "Error: logo.png is an image (image/png), not text."

    def test_read_undecodable_text_keeps_its_readable_parts(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """A text file that is not UTF-8 still reads, with its undecodable bytes replaced."""
        (tmp_base / "latin.txt").write_bytes(b"caf\xe9\n")
        assert tools.read_file("latin.txt") == "1| caf\ufffd"


def _one(old_text: str, new_text: str) -> list[dict[str, str]]:
    """Return the edits of a call that makes one replacement."""
    return [{"old_text": old_text, "new_text": new_text}]


class TestEditFile:
    """Tests for FilesystemTools.edit_file."""

    def test_exact_edit(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """Replaces exact text and reports where the new text landed, without a diff."""
        result = tools.edit_file("hello.py", _one("print('hello')", "print('hi')"))
        assert result == "Applied 1 edit to hello.py: line 1."
        assert (tmp_base / "hello.py").read_text() == "print('hi')\nprint('world')\n"

    def test_edits_match_the_original_file_not_each_other(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """Every old_text is matched against the file as it was, so two edits can swap lines."""
        (tmp_base / "swap.py").write_text("a = 1\nb = 2\nc = 3\n")
        result = tools.edit_file(
            "swap.py",
            [{"old_text": "a = 1", "new_text": "b = 2"}, {"old_text": "b = 2", "new_text": "a = 1"}],
        )
        assert result == "Applied 2 edits to swap.py: lines 1-2."
        assert (tmp_base / "swap.py").read_text() == "b = 2\na = 1\nc = 3\n"

    def test_reported_lines_are_in_the_new_file(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """Line ranges count the replaced text where it sits after all edits."""
        (tmp_base / "lines.py").write_text("one\ntwo\nthree\nfour\n")
        result = tools.edit_file(
            "lines.py",
            [{"old_text": "four\n", "new_text": "4\n"}, {"old_text": "one\n", "new_text": "1\n1.1\n1.2\n"}],
        )
        assert result == "Applied 2 edits to lines.py: lines 1-3, 6."
        assert (tmp_base / "lines.py").read_text() == "1\n1.1\n1.2\ntwo\nthree\n4\n"

    def test_replace_all(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """replace_all replaces every match."""
        (tmp_base / "dup.py").write_text("foo\nbar\nfoo\n")
        result = tools.edit_file("dup.py", [{"old_text": "foo", "new_text": "baz", "replace_all": True}])
        assert result == "Applied 1 edit (2 replacements) to dup.py: lines 1, 3."
        assert (tmp_base / "dup.py").read_text() == "baz\nbar\nbaz\n"

    def test_overlapping_edits_are_refused(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """Edits whose matches overlap are refused and nothing is written."""
        (tmp_base / "overlap.py").write_text("alpha beta gamma\n")
        result = tools.edit_file(
            "overlap.py",
            [
                {"old_text": "alpha", "new_text": "A"},
                {"old_text": "gamma", "new_text": "G"},
                {"old_text": "beta gamma", "new_text": "B"},
            ],
        )
        assert result == (
            "Error: edits[1] and edits[2] overlap at line 1. Merge them into one edit, or make old_text more specific."
            "\nNo changes written."
        )
        assert (tmp_base / "overlap.py").read_text() == "alpha beta gamma\n"

    def test_overlap_with_replace_all_says_it_changes_every_match(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """An overlap with a replace_all edit says that edit already changes every match."""
        (tmp_base / "cfg.py").write_text("import os\n\n\ndef get_cfg(path=None):\n    return get_cfg\n")
        result = tools.edit_file(
            "cfg.py",
            [
                {"old_text": "def get_cfg(path=None):", "new_text": "def load_config(path=None):"},
                {"old_text": "get_cfg", "new_text": "load_config", "replace_all": True},
            ],
        )
        assert result == (
            "Error: edits[0] and edits[1] overlap at line 4 (a replace_all edit replaces every match of its old_text). "
            "Merge them into one edit, or make old_text more specific.\nNo changes written."
        )

    def test_overlap_of_two_replace_all_edits(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """Two replace_all edits that overlap get the same advice."""
        (tmp_base / "abc.txt").write_text("alpha beta gamma\nalpha beta\nbeta gamma\n")
        result = tools.edit_file(
            "abc.txt",
            [
                {"old_text": "alpha beta", "new_text": "X", "replace_all": True},
                {"old_text": "beta gamma", "new_text": "Y", "replace_all": True},
            ],
        )
        assert result == (
            "Error: edits[0] and edits[1] overlap at line 1 (a replace_all edit replaces every match of its old_text). "
            "Merge them into one edit, or make old_text more specific.\nNo changes written."
        )

    def test_deeply_nested_string_edits_is_reported_not_raised(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """A string edits too deeply nested to decode gets the not-valid-JSON error instead of raising."""
        result = tools.edit_file("hello.py", "[" * 100_000)
        assert result.startswith("Error: edits must be a JSON array, but it arrived as a string that is not valid JSON")
        assert (tmp_base / "hello.py").read_text() == "print('hello')\nprint('world')\n"

    def test_overlap_line_is_numbered_as_read_file_numbers_lines(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """A file whose lines end in a lone CR names the overlap's line as read_file would."""
        (tmp_base / "cr.txt").write_bytes(b"one\rtwo three\rfour\r")
        result = tools.edit_file("cr.txt", [*_one("two three", "x"), *_one("three", "y")])
        assert result.startswith("Error: edits[0] and edits[1] overlap at line 2.")

    def test_replace_all_of_self_overlapping_text_goes_left_to_right(
        self,
        tools: FilesystemTools,
        tmp_base: Path,
    ) -> None:
        """replace_all replaces non-overlapping matches from left to right, as str.replace does."""
        (tmp_base / "a.txt").write_text("aaa\n")
        result = tools.edit_file("a.txt", [{"old_text": "aa", "new_text": "b", "replace_all": True}])
        assert result == "Applied 1 edit to a.txt: line 1."
        assert (tmp_base / "a.txt").read_text() == "aaa\n".replace("aa", "b")

    def test_identity_edit_is_not_reported(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """An edit that changes nothing in a multi-edit call is left out of the reported lines."""
        (tmp_base / "id.py").write_text("one\ntwo\nthree\n")
        result = tools.edit_file(
            "id.py",
            [{"old_text": "one", "new_text": "one"}, {"old_text": "three", "new_text": "3"}],
        )
        assert result == "Applied 2 edits to id.py: line 3."
        assert (tmp_base / "id.py").read_text() == "one\ntwo\n3\n"

    def test_one_failing_edit_writes_nothing(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """All edits apply or none does."""
        result = tools.edit_file(
            "hello.py",
            [{"old_text": "print('hello')", "new_text": "print('hi')"}, {"old_text": "missing", "new_text": "x"}],
        )
        assert result.startswith("Error: edits[1] not found in the file.")
        assert result.endswith("No changes written.")
        assert (tmp_base / "hello.py").read_text() == "print('hello')\nprint('world')\n"

    def test_not_found_names_the_closest_line(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """A missed old_text points at the line it most likely meant."""
        (tmp_base / "calc.py").write_text("import math\n\n\ndef compute_total(items):\n    return sum(items)\n")
        result = tools.edit_file("calc.py", _one("\ndef compute_totals(items):\n    pass\n", "x"))
        assert result == (
            "Error: old_text not found in the file.\nClosest line 4: def compute_total(items):\nNo changes written."
        )

    def test_not_found_names_up_to_three_close_lines(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """Several near lines are listed in file order, so the meant one is among them."""
        body = "".join(f"# filler line {i}\n" for i in range(17))
        body += "def fetch(url, timeout=30, headers=None):\n    pass\n\n\n\n\ndef fetch_json(url, timeout=30):\n"
        (tmp_base / "net.py").write_text(body)
        result = tools.edit_file("net.py", _one("def fetch(url: str, timeout: int = 30) -> str:", "x"))
        assert result == (
            "Error: old_text not found in the file.\nClosest lines: 18: def fetch(url, timeout=30, headers=None):"
            " | 24: def fetch_json(url, timeout=30):\nNo changes written."
        )

    def test_not_found_names_distinct_close_lines(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """Repeated lines count once, so they don't crowd out other candidates."""
        (tmp_base / "f.py").write_text("f(x=2)\nf(x=2)\nf(x=2)\nf(y=3)\n")
        result = tools.edit_file("f.py", _one("f(x=1)", "z"))
        assert (
            result
            == "Error: old_text not found in the file.\nClosest lines: 1: f(x=2) | 4: f(y=3)\nNo changes written."
        )

    def test_incidental_new_text_is_not_called_applied(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """A new_text found only inside a line, or inside old_text, still gets the closest line."""
        (tmp_base / "flag.py").write_text("flag = enabled\n")
        result = tools.edit_file("flag.py", _one("flag = enabled  # stale comment", "enabled"))
        assert result == "Error: old_text not found in the file.\nClosest line 1: flag = enabled\nNo changes written."

    def test_not_found_without_a_close_line(self, tools: FilesystemTools) -> None:
        """No hint when nothing in the file resembles old_text."""
        result = tools.edit_file("hello.py", _one("nonexistent text", "replacement"))
        assert result == "Error: old_text not found in the file.\nNo changes written."

    def test_closest_line_is_cut(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """A long closest line is cut to 200 characters."""
        (tmp_base / "long.py").write_text("x" * 500 + "\n")
        result = tools.edit_file("long.py", _one("x" * 499 + "y", "z"))
        assert f"Closest line 1: {'x' * 200}\nNo changes written." in result

    def test_several_matches_lists_their_lines(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """An ambiguous old_text names every line it matches and how to pick one."""
        (tmp_base / "dup.py").write_text("foo\nx\nfoo\nfoo\n")
        result = tools.edit_file("dup.py", _one("foo", "bar"))
        assert result == (
            "Error: old_text matches 3 places (lines 1, 3-4). Add nearby lines to old_text to pick one, "
            "or set replace_all.\nNo changes written."
        )
        assert (tmp_base / "dup.py").read_text() == "foo\nx\nfoo\nfoo\n"

    def test_edits_as_a_json_string(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """Edits a model sent as a JSON string still apply, through the validated tool call too."""
        edits = json.dumps(_one("print('hello')", "print('hi')"))
        assert (
            validated_entrypoint(tools.edit_file)(path="hello.py", edits=edits) == "Applied 1 edit to hello.py: line 1."
        )
        assert tools.edit_file("hello.py", json.dumps(_one("print('hi')", "print('hey')"))).startswith("Applied 1 edit")
        assert (tmp_base / "hello.py").read_text() == "print('hey')\nprint('world')\n"

    def test_edits_as_a_broken_json_string(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """A string that is no JSON is named as the problem, before the debris it left in other keys."""
        edits = '[{"old_text">def upload(client, key, data):\n    retries = 3'
        result = validated_entrypoint(tools.edit_file)(path="hello.py", edits=edits, new_text="x")
        assert result == (
            "Error: edits must be a JSON array, but it arrived as a string that is not valid JSON "
            "(it starts '[{\"old_text\">def upload(client'). "
            'Send edits as an array: edits=[{"old_text": "...", "new_text": "..."}].\nNo changes written.'
        )
        assert (tmp_base / "hello.py").read_text() == "print('hello')\nprint('world')\n"

    def test_legacy_flat_call_still_applies(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """A call with the old flat old_text and new_text arguments works, though the schema no longer shows them."""
        result = validated_entrypoint(tools.edit_file)(
            path="hello.py",
            old_text="print('hello')",
            new_text="print('hi')",
        )
        assert result == "Applied 1 edit to hello.py: line 1."
        assert (tmp_base / "hello.py").read_text() == "print('hi')\nprint('world')\n"

    def test_legacy_flat_call_passes_the_argument_gate(self, tools: FilesystemTools) -> None:
        """The CLI and MCP gates check the offered schema, which must still admit the old flat call."""
        offered = next(f for f in adapt_toolkit(tools).functions if f.name == "edit_file")
        validate_tool_arguments(dict(offered.parameters), {"path": "hello.py", "old_text": "a", "new_text": "b"})

    def test_unknown_arguments_show_the_shape(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """A call without edits gets an error that shows how to call it."""
        result = validated_entrypoint(tools.edit_file)(path="hello.py", old_str="print('hello')", new_str="x")
        assert result.startswith("Error:")
        assert '"old_text"' in result
        assert (tmp_base / "hello.py").read_text() == "print('hello')\nprint('world')\n"

    def test_schema_offers_only_path_and_edits(self, tools: FilesystemTools) -> None:
        """The model sees edits items with old_text, new_text and replace_all, and no top-level old_text."""
        parameters = tool_parameters(tools.edit_file)
        assert list(parameters["properties"]) == ["path", "edits"]
        items = parameters["properties"]["edits"]["items"]
        assert list(items["properties"]) == ["old_text", "new_text", "replace_all"]
        assert items["required"] == ["old_text", "new_text"]

    def test_crlf_and_bom_survive(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """Line endings and a byte order mark stay as they were."""
        (tmp_base / "win.txt").write_bytes(b"\xef\xbb\xbfline one\r\nline two\r\nline three\r\n")
        result = tools.edit_file(
            "win.txt",
            [{"old_text": "line one", "new_text": "first"}, {"old_text": "line three", "new_text": "third"}],
        )
        assert result == "Applied 2 edits to win.txt: lines 1, 3."
        assert (tmp_base / "win.txt").read_bytes() == b"\xef\xbb\xbffirst\r\nline two\r\nthird\r\n"

    def test_lf_edits_of_a_crlf_file_keep_crlf(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """An old_text written with LF matches a CRLF file, and its new_text lands with CRLF."""
        (tmp_base / "win.txt").write_bytes(b"line one\r\nline two\r\nline three\r\n")
        result = tools.edit_file("win.txt", _one("line one\nline two\n", "first\nsecond\nthird\n"))
        assert result == "Applied 1 edit to win.txt: lines 1-3."
        assert (tmp_base / "win.txt").read_bytes() == b"first\r\nsecond\r\nthird\r\nline three\r\n"

    def test_crlf_leading_lf_never_splits_a_pair(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """An old_text that starts with LF matches the whole CRLF, so no stray carriage return is left."""
        (tmp_base / "win.txt").write_bytes(b"a\r\nb\r\nc\r\n")
        result = tools.edit_file("win.txt", _one("\nb", "\nB"))
        assert result == "Applied 1 edit to win.txt: lines 1-2."
        assert (tmp_base / "win.txt").read_bytes() == b"a\r\nB\r\nc\r\n"

    def test_crlf_newline_only_edit(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """A newline-only edit of a CRLF file works on whole line endings."""
        (tmp_base / "win.txt").write_bytes(b"a\r\nb\r\n")
        result = tools.edit_file("win.txt", [{"old_text": "\n", "new_text": "\n\n", "replace_all": True}])
        assert result == "Applied 1 edit (2 replacements) to win.txt: lines 1-4."
        assert (tmp_base / "win.txt").read_bytes() == b"a\r\n\r\nb\r\n\r\n"

    def test_crlf_identical_edit_is_refused(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """Swapping an LF for the CRLF it stands for changes nothing, so it is refused."""
        (tmp_base / "win.txt").write_bytes(b"a\r\nb\r\n")
        result = tools.edit_file("win.txt", _one("a\r\n", "a\n"))
        assert "identical" in result
        assert (tmp_base / "win.txt").read_bytes() == b"a\r\nb\r\n"

    def test_mixed_endings_no_op_is_refused(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """In a file with mixed endings an edit that changes nothing is refused, and no ending is rewritten."""
        (tmp_base / "mixed.txt").write_bytes(b"a\nb\r\n")
        result = tools.edit_file("mixed.txt", _one("a\n", "a\n"))
        assert result.startswith("Error: the edits leave the file identical")
        assert (tmp_base / "mixed.txt").read_bytes() == b"a\nb\r\n"

    def test_mixed_endings_replace_all_keeps_each_ending(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """replace_all in a mixed file keeps the ending of every line."""
        (tmp_base / "mixed.txt").write_bytes(b"a\r\nb\na\r\n")
        result = tools.edit_file("mixed.txt", [{"old_text": "a", "new_text": "c", "replace_all": True}])
        assert result == "Applied 1 edit (2 replacements) to mixed.txt: lines 1, 3."
        assert (tmp_base / "mixed.txt").read_bytes() == b"c\r\nb\nc\r\n"

    def test_mixed_endings_are_matched_as_they_are(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """A mixed file is matched byte for byte, as origin/main matched it, so both LF pairs count."""
        (tmp_base / "mixed.txt").write_bytes(b"A\r\n\n\nB\n\nC")
        result = tools.edit_file("mixed.txt", _one("\n\n", "!"))
        assert result.startswith("Error: old_text matches 2 places")
        assert (tmp_base / "mixed.txt").read_bytes() == b"A\r\n\n\nB\n\nC"

    def test_lone_cr_in_an_edit_edits_a_crlf_file_as_it_is(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """An edit carrying a lone CR is applied byte for byte, so no CR is added beside it."""
        (tmp_base / "win.txt").write_bytes(b"a\r\nb\r\n")
        assert tools.edit_file("win.txt", _one("a", "z\r")) == "Applied 1 edit to win.txt: line 1."
        assert (tmp_base / "win.txt").read_bytes() == b"z\r\r\nb\r\n"
        (tmp_base / "win.txt").write_bytes(b"a\r\nb\r\n")
        assert tools.edit_file("win.txt", _one("a\r", "c")) == "Applied 1 edit to win.txt: line 1."
        assert (tmp_base / "win.txt").read_bytes() == b"c\nb\r\n"

    def test_identity_edit_copying_the_bom_is_refused(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """An old_text and new_text that both copy the byte order mark change nothing, and the mark stays single."""
        (tmp_base / "bom.txt").write_bytes("\ufeffa\n".encode())
        result = tools.edit_file("bom.txt", _one("\ufeffa", "\ufeffa"))
        assert result.startswith("Error: the edits leave the file identical")
        assert (tmp_base / "bom.txt").read_bytes() == b"\xef\xbb\xbfa\n"

    def test_fuzzy_match_keeps_the_bom(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """A fuzzy match at the start of the file leaves the byte order mark in place."""
        (tmp_base / "bom.txt").write_bytes("\ufeff\u201calpha\u201d\r\nx\r\n".encode())
        result = tools.edit_file("bom.txt", _one('"alpha"', '"beta"'))
        assert result.startswith("Applied 1 edit to bom.txt: line 1 (matched after normalizing")
        assert (tmp_base / "bom.txt").read_bytes() == b'\xef\xbb\xbf"beta"\r\nx\r\n'

    def test_old_text_with_the_bom_keeps_it(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """The byte order mark is file metadata: an old_text that copies it does not remove it."""
        (tmp_base / "bom.txt").write_bytes("\ufeffa\r\nb\r\n".encode())
        tools.edit_file("bom.txt", _one("\ufeffa", "c"))
        assert (tmp_base / "bom.txt").read_bytes() == b"\xef\xbb\xbfc\r\nb\r\n"

    @pytest.mark.parametrize(
        ("before", "old_text", "new_text", "after"),
        [
            ("x\na\n", "a", "\ufeffb", "x\n\ufeffb\n"),
            ("x\n\ufeffa\na\n", "\ufeffa", "b", "x\nb\na\n"),
            ('s="X"\n', "X", "\ufeff", 's="\ufeff"\n'),
            ('s="\ufeffX"\n', "\ufeffX", "Y", 's="Y"\n'),
        ],
    )
    def test_u_feff_away_from_byte_zero_is_text(
        self,
        tools: FilesystemTools,
        tmp_base: Path,
        before: str,
        old_text: str,
        new_text: str,
        after: str,
    ) -> None:
        """A U+FEFF that is not the file's byte order mark is matched and written byte for byte, as on main."""
        (tmp_base / "f.txt").write_bytes(before.encode())
        assert tools.edit_file("f.txt", _one(old_text, new_text)).startswith("Applied 1 edit")
        assert (tmp_base / "f.txt").read_bytes() == after.encode()

    def test_anchor_copying_the_bom_never_edits_a_later_line(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """An old_text that copies the BOM qualifies line 1, so it never silently edits another line."""
        (tmp_base / "bom.txt").write_bytes("\ufeffalpha   \nalpha\n".encode())
        result = tools.edit_file("bom.txt", _one("\ufeffalpha\n", "B\n"))
        assert result.startswith("Error: old_text matches 2 places")
        assert (tmp_base / "bom.txt").read_bytes() == "\ufeffalpha   \nalpha\n".encode()

    def test_fuzzy_end_stops_at_the_line_boundary(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """A fuzzy match ending at a line boundary leaves the next line's whitespace alone."""
        (tmp_base / "ws.txt").write_text("foo   \n   \nZ")
        tools.edit_file("ws.txt", _one("foo\n", "X\n"))
        assert (tmp_base / "ws.txt").read_bytes() == b"X\n   \nZ"

    def test_fuzzy_start_keeps_a_blank_line_s_whitespace(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """A fuzzy match starting at the newline after a whitespace-only line leaves that whitespace, as on main."""
        (tmp_base / "ws.txt").write_text("foo\n   \n\u201cZ\u201d\n")
        tools.edit_file("ws.txt", _one('\n"Z"', "\nW"))
        assert (tmp_base / "ws.txt").read_bytes() == b"foo\n   \nW\n"

    def test_many_replacements_merge_into_one_range(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """Adjacent replaced lines merge into one range, and the result counts the replacements."""
        (tmp_base / "many.txt").write_text("a\n" * 20000)
        result = tools.edit_file("many.txt", [{"old_text": "a", "new_text": "b", "replace_all": True}])
        assert result == "Applied 1 edit (20000 replacements) to many.txt: lines 1-20000."

    def test_line_list_is_capped(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """At most ten ranges are listed, then how many more."""
        (tmp_base / "many.txt").write_text("a\nx\n" * 30)
        result = tools.edit_file("many.txt", [{"old_text": "a", "new_text": "b", "replace_all": True}])
        assert result == (
            "Applied 1 edit (30 replacements) to many.txt: lines 1, 3, 5, 7, 9, 11, 13, 15, 17, 19, and 20 more."
        )
        several = tools.edit_file("many.txt", _one("x", "y"))
        assert several.startswith(
            "Error: old_text matches 30 places (lines 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, and 20 more).",
        )

    def test_deletion_reports_a_line_that_exists(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """A deletion names the line it happened at, or the end of the file."""
        (tmp_base / "del.txt").write_text("foo\nbar\nbaz\n")
        assert tools.edit_file("del.txt", _one("bar\n", "")) == "Applied 1 edit to del.txt: line 2."
        assert tools.edit_file("del.txt", _one("baz\n", "")) == "Applied 1 edit to del.txt: end of file."
        assert (tmp_base / "del.txt").read_text() == "foo\n"
        (tmp_base / "eof.txt").write_text("z\naabb")
        two = tools.edit_file("eof.txt", [{"old_text": "aa", "new_text": ""}, {"old_text": "bb", "new_text": ""}])
        assert two == "Applied 2 edits to eof.txt: end of file."

    def test_lines_follow_read_file(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """Lines are numbered as read_file numbers them, so a lone CR ends a line too."""
        (tmp_base / "cr.txt").write_bytes(b"A\rB\rC\r")
        assert tools.edit_file("cr.txt", _one("C", "D")) == "Applied 1 edit to cr.txt: line 3."
        assert tools.read_file("cr.txt").splitlines()[2].endswith("D")

    def test_unknown_edit_fields_are_refused(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """An edit item with a field it does not have is refused in one short line."""
        result = tools.edit_file("hello.py", [{"old_text": "print('world')", "new_text": "x", "line": 2}])
        assert result == (
            "Error: edits[0].line: Extra inputs are not permitted. "
            'Pass edits=[{"old_text": "...", "new_text": "..."}].\nNo changes written.'
        )
        assert (tmp_base / "hello.py").read_text() == "print('hello')\nprint('world')\n"

    def test_missing_field_is_one_short_line(self, tools: FilesystemTools) -> None:
        """A missing field gets one line naming it, not pydantic's report."""
        result = tools.edit_file("hello.py", [{"old_text": "print('hello')"}])
        assert result == (
            "Error: edits[0].new_text: Field required. "
            'Pass edits=[{"old_text": "...", "new_text": "..."}].\nNo changes written.'
        )

    def test_edits_and_flat_fields_together_are_refused(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """A call mixing edits with the old flat fields is refused, showing the one shape to use."""
        call = validated_entrypoint(tools.edit_file)
        result = call(path="hello.py", edits=_one("print('hello')", "x"), old_text="print('world')", new_text="y")
        assert result.startswith("Error: edit_file takes path and edits, not new_text, old_text. Pass edits=[")
        assert result.endswith("No changes written.")
        assert (tmp_base / "hello.py").read_text() == "print('hello')\nprint('world')\n"

    def test_null_edits_with_flat_fields_are_refused(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """Only a call that leaves edits out uses the flat fields; an explicit null with them is refused."""
        result = validated_entrypoint(tools.edit_file)(
            path="hello.py",
            edits=None,
            old_text="print('hello')",
            new_text="x",
        )
        assert result.startswith("Error: edit_file takes path and edits, not new_text, old_text.")
        assert (tmp_base / "hello.py").read_text() == "print('hello')\nprint('world')\n"

    def test_unknown_top_level_argument_gets_the_shape(self, tools: FilesystemTools) -> None:
        """A stray top-level argument of any type gets the shape, not a validation dump."""
        result = validated_entrypoint(tools.edit_file)(path="hello.py", edits=_one("print('hello')", "x"), force=True)
        assert result.startswith("Error: edit_file takes path and edits, not force. Pass edits=[")

    @pytest.mark.parametrize("empty", [[], "[]", None, ""])
    def test_every_empty_edits_form_gets_the_empty_error(self, tools: FilesystemTools, empty: object) -> None:
        """An empty list, its JSON, or no edits at all get the empty-edits error."""
        result = validated_entrypoint(tools.edit_file)(path="hello.py", edits=empty)
        assert result.startswith("Error: edits is empty. Pass edits=[")
        assert result.endswith("No changes written.")

    def test_fuzzy_edit_whitespace(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """Handles trailing whitespace differences via fuzzy matching."""
        (tmp_base / "ws.py").write_text("def foo():   \n    pass\n")
        result = tools.edit_file("ws.py", _one("def foo():\n    pass", "def bar():\n    pass"))
        assert result == "Applied 1 edit to ws.py: lines 1-2 (matched after normalizing whitespace/quotes)."
        assert (tmp_base / "ws.py").read_text() == "def bar():\n    pass\n"

    def test_fuzzy_note_names_the_edit(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """With several edits, the fuzzy note says which one matched loosely."""
        (tmp_base / "q.py").write_text("a = 1\nsay(\u201chi\u201d)\n")
        result = tools.edit_file(
            "q.py",
            [{"old_text": "a = 1", "new_text": "a = 2"}, {"old_text": 'say("hi")', "new_text": 'say("bye")'}],
        )
        assert result == "Applied 2 edits to q.py: lines 1-2 (edits[1] matched after normalizing whitespace/quotes)."
        assert (tmp_base / "q.py").read_text() == 'a = 2\nsay("bye")\n'

    def test_fuzzy_edit_multiline_preserves_line_boundaries(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """Fuzzy multiline edits should consume trailing spaces and line ending of matched lines."""
        (tmp_base / "fuzzy_multiline.py").write_text("foo   \nbar\n")
        result = tools.edit_file("fuzzy_multiline.py", _one("foo\n", "X\n"))
        assert "normalizing" in result
        assert (tmp_base / "fuzzy_multiline.py").read_text() == "X\nbar\n"

    def test_fuzzy_edit_single_line_consumes_trailing_whitespace_and_newline(
        self,
        tools: FilesystemTools,
        tmp_base: Path,
    ) -> None:
        """Fuzzy single-line edits should not leave trailing whitespace artifacts."""
        (tmp_base / "fuzzy_single_line.py").write_text("foo   \n")
        result = tools.edit_file("fuzzy_single_line.py", _one("foo\n", "X\n"))
        assert "normalizing" in result
        assert (tmp_base / "fuzzy_single_line.py").read_text() == "X\n"

    def test_fuzzy_edit_handles_composed_vs_decomposed_unicode(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """Fuzzy edits should replace full graphemes across NFC differences."""
        (tmp_base / "unicode.py").write_text("Cafe\u0301")
        result = tools.edit_file("unicode.py", _one("Café", "Tea"))
        assert "normalizing" in result
        assert (tmp_base / "unicode.py").read_text() == "Tea"

    def test_edit_missing_file(self, tools: FilesystemTools) -> None:
        """Returns error for missing files, saying nothing was written."""
        result = tools.edit_file("missing.py", _one("old", "new"))
        assert result == "Error: File not found: missing.py\nNo changes written."

    def test_edit_rejects_empty_old_text(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """Rejects empty old_text instead of attempting a replacement."""
        result = tools.edit_file("hello.py", [*_one("print('hello')", "x"), *_one("", "replacement")])
        assert result == "Error: edits[1].old_text is empty.\nNo changes written."
        assert (tmp_base / "hello.py").read_text() == "print('hello')\nprint('world')\n"

    def test_edit_rejects_empty_edits(self, tools: FilesystemTools) -> None:
        """An empty edits list is refused with the shape to use."""
        result = tools.edit_file("hello.py", [])
        assert result.startswith("Error: edits is empty.")
        assert '"old_text"' in result

    def test_edit_rejects_a_no_op(self, tools: FilesystemTools) -> None:
        """Edits that leave the file as it was are refused."""
        result = tools.edit_file("hello.py", _one("print('hello')", "print('hello')"))
        assert result.startswith("Error:")
        assert "identical" in result
        assert result.endswith("No changes written.")


def _edit_after_both_read(
    base_dir: str,
    file_access: FileAccess,
    path: str,
    edit: tuple[str, str],
    barrier: Any,  # noqa: ANN401 - a multiprocessing barrier, whose class the context makes.
    results: Any,  # noqa: ANN401 - a multiprocessing queue.
) -> None:
    """Run in a child process as a sandbox request: edit ``path``, waiting after the read until the other has read."""
    read = read_resolved_file

    def read_then_wait(base: Path, resolved: Path) -> bytes:
        content = read(base, resolved)
        with contextlib.suppress(threading.BrokenBarrierError):
            barrier.wait(timeout=1)
        return content

    filesystem_module.read_resolved_file = read_then_wait
    tools = FilesystemTools(base_dir=base_dir, file_access=file_access, in_sandbox_request=True)
    results.put(tools.edit_file(path, _one(*edit)))


def _write_while_holding(base_dir: str, held: Any, release: Any) -> None:  # noqa: ANN401 - multiprocessing events.
    """Run in a child process as a sandbox request: write ``a.txt``, pausing inside the directory lock."""
    write = write_resolved_file

    def write_after_release(base: Path, resolved: Path, payload: bytes) -> None:
        held.set()
        release.wait(timeout=60)
        write(base, resolved, payload)

    filesystem_module.write_resolved_file = write_after_release
    FilesystemTools(base_dir=base_dir, in_sandbox_request=True).write_file("a.txt", "runner\n")


def _reap(processes: list[Any]) -> None:
    """Join every child that started, terminating and then killing one that does not exit."""
    for process in processes:
        if process.pid is None:
            continue
        process.join(timeout=10)
        if process.is_alive():
            process.terminate()
            process.join(timeout=10)
        if process.is_alive():
            process.kill()
            process.join()


def _no_directory_lock(resolved: Path) -> None:
    msg = f"the primary took a directory lock for {resolved}"
    raise AssertionError(msg)


class TestEditFileConcurrency:
    """The primary serializes its own calls on one path in memory; sandbox requests lock the directory."""

    def test_toolkits_choose_their_lock_where_they_are_built(self, tmp_path: Path) -> None:
        """The sandbox runner builds request toolkits with the directory lock; the primary never does."""
        config_path = tmp_path / "config.yaml"
        config_path.write_text("models: {}\nagents: {}\n", encoding="utf-8")
        process_env = {"MINDROOM_SANDBOX_RUNNER_MODE": "true"}
        runtime_paths = resolve_primary_runtime_paths(
            config_path=config_path,
            storage_path=tmp_path / "storage",
            process_env=process_env,
        )
        tools = builtin_tool_registry()
        runner_toolkit, _entrypoint = sandbox_runner_module._resolve_entrypoint(
            runtime_paths=runtime_paths,
            config=sandbox_runner_module._runtime_config_or_empty(runtime_paths),
            tool_name="filesystem",
            function_name="edit_file",
            tools=tools,
        )
        primary_toolkit = get_tool_by_name("filesystem", runtime_paths, tools=tools, worker_target=None)

        assert runner_toolkit.in_sandbox_request is True
        assert primary_toolkit.in_sandbox_request is False

    def test_primary_never_waits_on_a_runner_s_directory_lock(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """While a runner request holds a directory's lock, the primary edits and writes a file beside it."""
        (tmp_path / "a.txt").write_text("a\n")
        (tmp_path / "b.txt").write_text("old\n")
        context = multiprocessing.get_context("spawn")
        held, release = context.Event(), context.Event()
        runner = context.Process(target=_write_while_holding, args=(str(tmp_path), held, release))
        monkeypatch.setattr(filesystem_module, "_directory_lock", _no_directory_lock)
        tools = FilesystemTools(base_dir=str(tmp_path))
        runner.start()
        try:
            assert held.wait(timeout=60)
            probe = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
            try:
                with pytest.raises(BlockingIOError):
                    fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
            finally:
                os.close(probe)
            assert tools.edit_file("b.txt", _one("old", "edited")) == "Applied 1 edit to b.txt: line 1."
            assert tools.write_file("b.txt", "written\n").startswith("Wrote")
            assert (tmp_path / "b.txt").read_text() == "written\n"
            assert (tmp_path / "a.txt").read_text() == "a\n"
        finally:
            release.set()
            _reap([runner])
        assert (tmp_path / "a.txt").read_text() == "runner\n"

    @pytest.mark.parametrize("where", ["inside", "outside"])
    def test_two_primary_toolkits_editing_one_path_both_land(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        where: str,
    ) -> None:
        """Two primary toolkits racing on one resolved path keep both edits, inside the workspace and outside it."""
        base_dir = tmp_path / "base"
        base_dir.mkdir()
        target = base_dir / "race.txt" if where == "inside" else tmp_path / "race.txt"
        target.write_text("AAAA\nBBBB\n")
        file_access = "workspace" if where == "inside" else "unrestricted"
        first_read, contended = threading.Event(), threading.Event()
        free_mutexes: list[Path] = []
        read, lock = read_resolved_file, filesystem_module._primary_file_lock

        def read_then_wait(base: Path, resolved: Path) -> bytes:
            content = read(base, resolved)
            if not first_read.is_set():
                first_read.set()
                assert contended.wait(timeout=30), "the second edit never contended for the lock"
            return content

        def probed_lock(resolved: Path) -> AbstractContextManager[None]:
            if first_read.is_set() and not contended.is_set():
                # The second edit: the shared mutex of this path must be held by the paused first edit.
                mutex = filesystem_module._PRIMARY_LOCKS.get(resolved)
                if mutex is None or mutex.acquire(blocking=False):
                    free_mutexes.append(resolved)
                    if mutex is not None:
                        mutex.release()
                contended.set()
            return lock(resolved)

        def second_edit() -> None:
            assert first_read.wait(timeout=30)
            results.append(
                FilesystemTools(base_dir=str(base_dir), file_access=file_access).edit_file(
                    str(target),
                    _one("BBBB", "b"),
                ),
            )

        monkeypatch.setattr(filesystem_module, "read_resolved_file", read_then_wait)
        monkeypatch.setattr(filesystem_module, "_primary_file_lock", probed_lock)
        monkeypatch.setattr(filesystem_module, "_directory_lock", _no_directory_lock)
        results: list[str] = []
        first = FilesystemTools(base_dir=str(base_dir), file_access=file_access)
        threads = [
            threading.Thread(target=lambda: results.append(first.edit_file(str(target), _one("AAAA", "A" * 50)))),
            threading.Thread(target=second_edit),
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=60)

        assert contended.is_set()
        assert not free_mutexes, "the second edit found the path's mutex free while the first edit was paused"
        assert all(result.startswith("Applied") for result in results), results
        assert target.read_text() == "A" * 50 + "\nb\n"

    @pytest.mark.parametrize("where", ["inside", "outside"])
    def test_edits_from_two_runner_processes_both_land(self, tmp_path: Path, where: str) -> None:
        """Two sandbox requests editing one file both land, as each worker request runs in its own process."""
        base_dir = tmp_path / "base"
        base_dir.mkdir()
        target = base_dir / "race.txt" if where == "inside" else tmp_path / "race.txt"
        target.write_text("AAAA\nBBBB\n")
        file_access = "workspace" if where == "inside" else "unrestricted"
        context = multiprocessing.get_context("spawn")
        barrier, results = context.Barrier(2), context.Queue()
        processes = [
            context.Process(
                target=_edit_after_both_read,
                args=(str(base_dir), file_access, str(target), edit, barrier, results),
            )
            for edit in (("AAAA", "A" * 50), ("BBBB", "b"))
        ]
        try:
            for process in processes:
                process.start()
            reports = [results.get(timeout=60) for _ in processes]
        finally:
            _reap(processes)

        assert all(report.startswith("Applied") for report in reports), reports
        assert target.read_text() == "A" * 50 + "\nb\n"

    def test_reap_skips_a_child_that_never_started(self) -> None:
        """Cleanup after a failed start joins only started children, so the start error is the one reported."""
        _reap([multiprocessing.get_context("spawn").Process(target=print)])

    def test_runner_lock_wait_is_bounded(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """A runner request that cannot get the directory lock fails with a busy error and changes nothing."""
        (tmp_path / "f.txt").write_text("old\n")
        monkeypatch.setattr(filesystem_module, "_WORKER_LOCK_TIMEOUT_SECONDS", 0.2)
        tools = FilesystemTools(base_dir=str(tmp_path), in_sandbox_request=True)
        descriptor = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            edited = tools.edit_file("f.txt", _one("old", "new"))
            written = tools.write_file("f.txt", "newer\n")
        finally:
            os.close(descriptor)

        assert edited.startswith("Error: another call is editing files in")
        assert edited.endswith("No changes written.")
        assert written.startswith("Error writing file: another call is editing files in")
        assert (tmp_path / "f.txt").read_text() == "old\n"

    def test_write_file_waits_for_an_edit_in_progress(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """A write_file that tries to lock while an edit is between its read and its write lands after the edit."""
        target = tmp_path / "race.txt"
        target.write_text("old\n")
        tools = FilesystemTools(base_dir=str(tmp_path))
        edit_read, write_waits = threading.Event(), threading.Event()
        read, lock = read_resolved_file, filesystem_module._primary_file_lock

        def read_then_wait(base: Path, resolved: Path) -> bytes:
            content = read(base, resolved)
            edit_read.set()
            assert write_waits.wait(timeout=30), "write_file never tried to take the lock"
            return content

        def observed_lock(resolved: Path) -> AbstractContextManager[None]:
            if edit_read.is_set():
                write_waits.set()
            return lock(resolved)

        def write() -> None:
            assert edit_read.wait(timeout=30)
            results.append(tools.write_file("race.txt", "new\n"))

        monkeypatch.setattr(filesystem_module, "read_resolved_file", read_then_wait)
        monkeypatch.setattr(filesystem_module, "_primary_file_lock", observed_lock)
        results: list[str] = []
        threads = [
            threading.Thread(target=lambda: results.append(tools.edit_file("race.txt", _one("old", "edited")))),
            threading.Thread(target=write),
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=60)

        assert write_waits.is_set()
        assert sorted(result.split()[0] for result in results) == ["Applied", "Wrote"], results
        assert target.read_text() == "new\n"

    @pytest.mark.skipif(os.geteuid() == 0, reason="root reads any directory")
    def test_unreadable_directory_is_edited_without_the_lock(self, tmp_path: Path) -> None:
        """In a sandbox request, a directory it may enter but not list still takes edits and writes, unlocked."""
        base_dir, locked = tmp_path / "base", tmp_path / "locked"
        base_dir.mkdir()
        locked.mkdir()
        (locked / "f.txt").write_text("old\n")
        tools = FilesystemTools(base_dir=str(base_dir), file_access="unrestricted", in_sandbox_request=True)
        locked.chmod(0o300)
        try:
            assert tools.edit_file(str(locked / "f.txt"), _one("old", "new")).startswith("Applied 1 edit")
            assert tools.write_file(str(locked / "f.txt"), "newer\n").startswith("Wrote")
        finally:
            locked.chmod(0o700)
        assert (locked / "f.txt").read_text() == "newer\n"

    def test_edits_in_different_directories_run_in_parallel(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Sandbox requests on files in different directories are not serialized: both reach the barrier together."""
        for name in ("one", "two"):
            (tmp_path / name).mkdir()
            (tmp_path / name / "f.txt").write_text(f"{name}\n")
        tools = FilesystemTools(base_dir=str(tmp_path), in_sandbox_request=True)
        barrier = threading.Barrier(2)
        read = read_resolved_file

        def read_then_wait(base: Path, resolved: Path) -> bytes:
            content = read(base, resolved)
            barrier.wait(timeout=10)
            return content

        monkeypatch.setattr(filesystem_module, "read_resolved_file", read_then_wait)
        results: list[str] = []
        threads = [
            threading.Thread(target=lambda n=name: results.append(tools.edit_file(f"{n}/f.txt", _one(n, n.upper()))))
            for name in ("one", "two")
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        assert not barrier.broken
        assert sorted(results) == ["Applied 1 edit to one/f.txt: line 1.", "Applied 1 edit to two/f.txt: line 1."]


class TestWriteFile:
    """Tests for FilesystemTools.write_file."""

    def test_write_new_file(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """Creates a new file."""
        result = tools.write_file("new.py", "content here\n")
        assert "Wrote" in result
        assert (tmp_base / "new.py").read_text() == "content here\n"

    def test_write_creates_dirs(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """Auto-creates parent directories."""
        result = tools.write_file("a/b/c.txt", "deep\n")
        assert "Wrote" in result
        assert (tmp_base / "a" / "b" / "c.txt").read_text() == "deep\n"

    def test_write_overwrite(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """Overwrites an existing file."""
        result = tools.write_file("hello.py", "overwritten\n")
        assert "Wrote" in result
        assert (tmp_base / "hello.py").read_text() == "overwritten\n"


def _use_ripgrep(monkeypatch: pytest.MonkeyPatch, ripgrep: bool) -> None:
    """Search with the installed ripgrep, skipping where there is none, or as if none were installed."""
    if not ripgrep:
        monkeypatch.setattr(shutil, "which", lambda _name: None)
    elif shutil.which("rg") is None:
        pytest.skip("ripgrep is not installed")


def _ripgrep_match_line_numbers(pattern: str, path: Path) -> list[int]:
    """Read match line numbers directly from the installed ripgrep."""
    # Buffered ripgrep counts NULs as extra line terminators on explicit files; mmap does not.
    result = subprocess.run(
        ["rg", "--json", "--color=never", "--", pattern, str(path.absolute())],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    events = map(json.loads, result.stdout.splitlines())
    return [event["data"]["line_number"] for event in events if event["type"] == "match"]


class TestGrep:
    """Tests for FilesystemTools.grep."""

    def test_grep_simple(self, tools: FilesystemTools) -> None:
        """Finds a simple pattern."""
        result = tools.grep("hello")
        assert "hello" in result

    def test_grep_no_match(self, tools: FilesystemTools) -> None:
        """Returns 'No matches' when nothing matches."""
        result = tools.grep("nonexistent_string_xyz")
        assert "No matches" in result

    def test_grep_with_glob(self, tools: FilesystemTools) -> None:
        """Filters by glob pattern."""
        result = tools.grep("content", glob="*.txt")
        assert "nested" in result

    def test_grep_with_glob_python_fallback(self, tools: FilesystemTools, monkeypatch: pytest.MonkeyPatch) -> None:
        """Python fallback should treat bare '*.ext' as recursive like ripgrep."""
        monkeypatch.setattr("mindroom.custom_tools.filesystem.shutil.which", lambda _name: None)
        result = tools.grep("content", glob="*.txt")
        assert "nested" in result

    def test_grep_with_absolute_glob_returns_error_in_fallback(
        self,
        tools: FilesystemTools,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Invalid absolute glob patterns should return an error, not raise."""
        monkeypatch.setattr("mindroom.custom_tools.filesystem.shutil.which", lambda _name: None)
        result = tools.grep("content", glob="/absolute/path/*.txt")
        assert "Error: Invalid glob pattern" in result

    def test_grep_with_absolute_glob_returns_error_with_rg(self, tools: FilesystemTools) -> None:
        """Absolute glob validation should not depend on ripgrep availability."""
        result = tools.grep("content", glob="/absolute/path/*.txt")
        assert "Error: Invalid glob pattern" in result

    def test_grep_python_fallback_respects_gitignore(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Python fallback should skip hidden and gitignored files for ripgrep parity."""
        subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True, text=True)
        (tmp_path / ".gitignore").write_text("ignored.txt\n")
        (tmp_path / "visible.txt").write_text("match me\n")
        (tmp_path / "ignored.txt").write_text("match me\n")
        (tmp_path / ".hidden.txt").write_text("match me\n")
        (tmp_path / ".hidden").mkdir()
        (tmp_path / ".hidden" / "inside.txt").write_text("match me\n")

        tools = FilesystemTools(base_dir=str(tmp_path))
        monkeypatch.setattr("mindroom.custom_tools.filesystem.shutil.which", lambda _name: None)
        result = tools.grep("match")

        assert "visible.txt:1:match me" in result
        assert "ignored.txt" not in result
        assert ".hidden.txt" not in result
        assert ".hidden/inside.txt" not in result

    def test_gitignore_checks_never_run_workspace_git_programs(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Worker code writes the workspace .git, so the primary's ignore check runs Git hardened."""
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        subprocess.run(["git", "init"], cwd=workspace, check=True, capture_output=True, text=True)
        marker = tmp_path / "fsmonitor-ran"
        hook = tmp_path / "fsmonitor-hook"
        hook.write_text(f"#!/bin/sh\ntouch '{marker}'\n", encoding="utf-8")
        hook.chmod(0o755)
        subprocess.run(["git", "config", "core.fsmonitor", str(hook)], cwd=workspace, check=True, capture_output=True)
        (workspace / ".gitignore").write_text("ignored.txt\n")
        (workspace / "visible.txt").write_text("match me\n")
        (workspace / "ignored.txt").write_text("match me\n")
        monkeypatch.setattr("mindroom.custom_tools.filesystem.shutil.which", lambda _name: None)

        result = FilesystemTools(base_dir=str(workspace)).grep("match")

        assert "visible.txt:1:match me" in result
        assert "ignored.txt" not in result
        assert not marker.exists()

    def test_grep_python_fallback_batches_gitignore_checks(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Python fallback should use one batched git check-ignore invocation."""
        subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True, text=True)
        (tmp_path / ".gitignore").write_text("ignored.txt\n")
        for i in range(6):
            (tmp_path / f"visible{i}.txt").write_text("needle\n")
        (tmp_path / "ignored.txt").write_text("needle\n")

        tools = FilesystemTools(base_dir=str(tmp_path))
        monkeypatch.setattr("mindroom.custom_tools.filesystem.shutil.which", lambda _name: None)

        run_calls = 0
        original_run = subprocess.run

        def counting_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[object]:
            nonlocal run_calls
            cmd = args[0] if args else kwargs.get("args")
            if isinstance(cmd, list) and "check-ignore" in cmd:
                run_calls += 1
            return original_run(*args, **kwargs)

        monkeypatch.setattr("mindroom.custom_tools.filesystem.subprocess.run", counting_run)
        result = tools.grep("needle")

        assert "visible0.txt" in result
        assert run_calls == 1

    def test_grep_python_fallback_does_not_follow_symlink_outside_base(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Fallback grep should ignore files reached via symlinks escaping base_dir."""
        outside_dir = tmp_path.parent / f"{tmp_path.name}_outside"
        outside_dir.mkdir(exist_ok=True)
        (outside_dir / "secret.txt").write_text("needle\n")
        try:
            (tmp_path / "link").symlink_to(outside_dir, target_is_directory=True)
        except (NotImplementedError, OSError):
            pytest.skip("Symlinks not supported on this platform")

        tools = FilesystemTools(base_dir=str(tmp_path))
        monkeypatch.setattr("mindroom.custom_tools.filesystem.shutil.which", lambda _name: None)
        result = tools.grep("needle", glob="link/*.txt")
        assert "secret.txt" not in result
        assert "No matches found." in result

    @pytest.mark.parametrize("ripgrep", [True, False], ids=["ripgrep", "no-ripgrep"])
    def test_workspace_grep_reads_matching_files_one_at_a_time_until_the_limit(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        ripgrep: bool,
    ) -> None:
        """One result from many large matching files holds one file at a time and reads only up to the limit."""
        _use_ripgrep(monkeypatch, ripgrep)
        size = 512 * 1024
        for index in range(16):
            (tmp_path / f"big{index:02}.txt").write_text("needle " + "x" * size)
        reads: list[str] = []
        real_read = read_regular_file_within_root

        def counting_read(root: Path, relative: Path, **kwargs: Any) -> bytes:  # noqa: ANN401
            reads.append(str(relative))
            return real_read(root, relative, **kwargs)

        monkeypatch.setattr(path_safety_module, "read_regular_file_within_root", counting_read)
        tools = FilesystemTools(base_dir=str(tmp_path))
        tracemalloc.start()
        try:
            result = tools.grep("needle", limit=1)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

        assert result.count("needle") == 1
        assert "[Results limited to 1 matches.]" in result
        # The reported file, and the next one, whose match shows there are more.
        assert len(reads) == 2
        assert peak < 6 * size

    def test_workspace_grep_decodes_by_the_byte_order_mark(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A UTF-16 file matches as text with its own line numbers, and a UTF-8 mark is not part of the first line."""
        _use_ripgrep(monkeypatch, ripgrep=True)
        (tmp_path / "wide.txt").write_bytes("first\nneedle café\n".encode("utf-16"))
        (tmp_path / "marked.txt").write_bytes("needle first\n".encode("utf-8-sig"))

        result = FilesystemTools(base_dir=str(tmp_path)).grep("^needle")

        assert sorted(result.splitlines()) == ["marked.txt:1:needle first", "wide.txt:2:needle café"]

    def test_run_ripgrep_enforces_global_match_limit(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """Ripgrep path should enforce a true global limit across files."""
        stdout = "\n".join(
            [
                json.dumps(
                    {
                        "type": "match",
                        "data": {
                            "path": {"text": "a.txt"},
                            "lines": {"text": "match one\n"},
                            "line_number": 1,
                        },
                    },
                ),
                json.dumps(
                    {
                        "type": "match",
                        "data": {
                            "path": {"text": "b.txt"},
                            "lines": {"text": "match two\n"},
                            "line_number": 1,
                        },
                    },
                ),
                json.dumps(
                    {
                        "type": "match",
                        "data": {
                            "path": {"text": "c.txt"},
                            "lines": {"text": "match three\n"},
                            "line_number": 1,
                        },
                    },
                ),
            ],
        )

        monkeypatch.setattr("mindroom.custom_tools.filesystem.shutil.which", lambda _name: "rg")
        monkeypatch.setattr(
            "mindroom.custom_tools.filesystem.subprocess.run",
            lambda *_args, **_kwargs: subprocess.CompletedProcess(
                args=["rg"],
                returncode=0,
                stdout=stdout,
                stderr="",
            ),
        )

        result = _run_ripgrep(
            "match",
            tmp_path,
            tmp_path,
            None,
            ignore_case=False,
            literal=False,
            context=0,
            limit=2,
            restrict_to_base_dir=False,
        )

        assert result is not None
        assert "a.txt:1:match one" in result
        assert "b.txt:1:match two" in result
        assert "c.txt:1:match three" not in result
        assert "Results limited to 2 matches" in result

    def test_run_ripgrep_limit_does_not_leak_context_of_excluded_match(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """Context from matches beyond limit should not appear in output."""
        stdout = "\n".join(
            [
                json.dumps(
                    {
                        "type": "context",
                        "data": {
                            "path": {"text": "a.txt"},
                            "lines": {"text": "before first\n"},
                            "line_number": 1,
                        },
                    },
                ),
                json.dumps(
                    {
                        "type": "match",
                        "data": {
                            "path": {"text": "a.txt"},
                            "lines": {"text": "first\n"},
                            "line_number": 2,
                        },
                    },
                ),
                json.dumps(
                    {
                        "type": "context",
                        "data": {
                            "path": {"text": "a.txt"},
                            "lines": {"text": "after first\n"},
                            "line_number": 3,
                        },
                    },
                ),
                json.dumps(
                    {
                        "type": "context",
                        "data": {
                            "path": {"text": "a.txt"},
                            "lines": {"text": "before second\n"},
                            "line_number": 6,
                        },
                    },
                ),
                json.dumps(
                    {
                        "type": "match",
                        "data": {
                            "path": {"text": "a.txt"},
                            "lines": {"text": "second\n"},
                            "line_number": 7,
                        },
                    },
                ),
            ],
        )

        monkeypatch.setattr("mindroom.custom_tools.filesystem.shutil.which", lambda _name: "rg")
        monkeypatch.setattr(
            "mindroom.custom_tools.filesystem.subprocess.run",
            lambda *_args, **_kwargs: subprocess.CompletedProcess(
                args=["rg"],
                returncode=0,
                stdout=stdout,
                stderr="",
            ),
        )

        result = _run_ripgrep(
            "match",
            tmp_path,
            tmp_path,
            None,
            ignore_case=False,
            literal=False,
            context=1,
            limit=1,
            restrict_to_base_dir=False,
        )

        assert result is not None
        assert "a.txt-1-before first" in result
        assert "a.txt:2:first" in result
        assert "a.txt-3-after first" in result
        assert "before second" not in result
        assert "a.txt:7:second" not in result
        assert "Results limited to 1 matches" in result

    def test_grep_context_deduplicates_overlapping_lines(
        self,
        tools: FilesystemTools,
        tmp_base: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Nearby matches with overlapping context should not duplicate shared lines."""
        (tmp_base / "overlap.txt").write_text("a\nmatch1\nb\nmatch2\nc\n")
        monkeypatch.setattr("mindroom.custom_tools.filesystem.shutil.which", lambda _name: None)
        result = tools.grep("match", path="overlap.txt", context=1)
        lines = result.strip().splitlines()
        # Line "b" (line 3) is shared context — must appear exactly once.
        b_lines = [line for line in lines if "-3-b" in line or ":3:b" in line]
        assert len(b_lines) == 1

    @pytest.mark.parametrize("ripgrep", [True, False], ids=["ripgrep", "no-ripgrep"])
    def test_workspace_grep_marks_a_match_inside_another_matchs_context_as_a_match(
        self,
        tools: FilesystemTools,
        tmp_base: Path,
        monkeypatch: pytest.MonkeyPatch,
        ripgrep: bool,
    ) -> None:
        """Matches on neighbouring lines are each reported as a match, as ripgrep reports them, with shared context once."""
        _use_ripgrep(monkeypatch, ripgrep)
        (tmp_base / "near.txt").write_text("a\nmatch1\nmatch2\nb\nc\nd\nmatch3\n")

        result = tools.grep("match", path="near.txt", context=1)

        assert result.splitlines() == [
            "near.txt-1-a",
            "near.txt:2:match1",
            "near.txt:3:match2",
            "near.txt-4-b",
            "near.txt-6-d",
            "near.txt:7:match3",
        ]
        unrestricted = FilesystemTools(base_dir=str(tmp_base), file_access="unrestricted")
        assert unrestricted.grep("match", path="near.txt", context=1) == result

    def test_grep_context_no_separator_lines(
        self,
        tools: FilesystemTools,
        tmp_base: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Python fallback context output should not contain '--' separator lines."""
        (tmp_base / "ctx.txt").write_text("a\nb\nmatch\nc\nd\n")
        monkeypatch.setattr("mindroom.custom_tools.filesystem.shutil.which", lambda _name: None)
        result = tools.grep("match", path="ctx.txt", context=1)
        assert "match" in result
        assert "\n--\n" not in result
        assert "-2-b" in result
        assert ":3:match" in result
        assert "-4-c" in result
        lines = result.strip().splitlines()
        assert all(line != "--" for line in lines)

    def test_grep_ignore_case(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """Supports case-insensitive search."""
        (tmp_base / "case.txt").write_text("Hello World\n")
        result = tools.grep("hello world", path="case.txt", ignore_case=True)
        assert "Hello World" in result

    def test_grep_invalid_regex(self, tools: FilesystemTools) -> None:
        """Handles invalid regex gracefully."""
        result = tools.grep("[invalid")
        assert isinstance(result, str)

    def test_workspace_grep_matches_in_ripgreps_dialect(
        self,
        tools: FilesystemTools,
        tmp_base: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Workspace grep matches as unrestricted grep does: a carriage return before a line end, POSIX and Unicode classes.

        A file named as the path that holds NUL bytes keeps its own line numbers too.
        """
        _use_ripgrep(monkeypatch, ripgrep=True)
        crlf_file = tmp_base / "crlf.txt"
        crlf_file.write_bytes(b"first\r\nsecond 42\nThird\n\x00\x00\nlast 7\n")
        digit_pattern = "[[:digit:]]+"
        _, last_digit_line = _ripgrep_match_line_numbers(digit_pattern, crlf_file)
        unrestricted = FilesystemTools(base_dir=str(tmp_base), file_access="unrestricted")

        for pattern, expected in (
            (r"\r$", "crlf.txt:1:first"),
            (digit_pattern, f"crlf.txt:2:second 42\ncrlf.txt:{last_digit_line}:last 7"),
            (r"\p{Lu}", "crlf.txt:3:Third"),
        ):
            assert tools.grep(pattern, path="crlf.txt") == expected
            assert unrestricted.grep(pattern, path="crlf.txt") == expected

    def test_workspace_grep_treats_binary_data_as_ripgrep_does_on_the_file(
        self,
        tools: FilesystemTools,
        tmp_base: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A directory search stops at a file's first NUL, and a search of the file by name goes past it, in both modes."""
        _use_ripgrep(monkeypatch, ripgrep=True)
        notes_file = tmp_base / "sub" / "notes.dat"
        notes_file.write_bytes(
            b"needle before\n" + b"filler line\n" * 20000 + b"\x00\n" + b"needle after\n",
        )
        _, after_nul_line = _ripgrep_match_line_numbers("needle", notes_file)
        unrestricted = FilesystemTools(base_dir=str(tmp_base), file_access="unrestricted")

        by_directory = tools.grep("needle", path="sub")
        by_name = tools.grep("needle", path="sub/notes.dat")

        assert by_directory == "sub/notes.dat:1:needle before"
        assert by_name == f"sub/notes.dat:1:needle before\nsub/notes.dat:{after_nul_line}:needle after"
        assert unrestricted.grep("needle", path="sub") == by_directory
        assert unrestricted.grep("needle", path="sub/notes.dat") == by_name

    def test_workspace_grep_keeps_the_files_a_configured_ripgrep_glob_selects(
        self,
        tools: FilesystemTools,
        tmp_base: Path,
        tmp_path_factory: pytest.TempPathFactory,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A glob in ripgrep's own config file selects files by their names in the workspace, in both modes."""
        _use_ripgrep(monkeypatch, ripgrep=True)
        ripgrep_config = tmp_path_factory.mktemp("ripgrep") / "config"
        ripgrep_config.write_text("--glob=*.py\n")
        monkeypatch.setenv("RIPGREP_CONFIG_PATH", str(ripgrep_config))
        (tmp_base / "sub" / "task.py").write_text("needle in python\n")
        (tmp_base / "sub" / "task.txt").write_text("needle in text\n")
        unrestricted = FilesystemTools(base_dir=str(tmp_base), file_access="unrestricted")

        by_directory = tools.grep("needle", path="sub")
        by_name = tools.grep("needle", path="sub/task.py")

        assert by_directory == "sub/task.py:1:needle in python"
        assert by_name == by_directory
        assert unrestricted.grep("needle", path="sub") == by_directory
        assert unrestricted.grep("needle", path="sub/task.py") == by_name

    @pytest.mark.parametrize("slow", ["nominating", "matching"])
    def test_workspace_grep_stops_a_slow_ripgrep_at_the_deadline(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        slow: str,
    ) -> None:
        """Nominating and matching both run in ripgrep under one deadline: the one still running then is killed."""
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        (workspace / "fast.txt").write_text("fast needle\n")
        (workspace / "slow.txt").write_text("slow needle\n")
        pid_file = tmp_path / "pid"
        hang = f"echo $$ > '{pid_file}'; exec sleep 60"
        match = {"path": {"text": "./confined"}, "lines": {"text": "fast needle\n"}, "line_number": 1}
        fake_ripgrep = tmp_path / "rg"
        fake_ripgrep.write_text(
            "#!/bin/sh\n"
            'case " $* " in *" --files-with-matches "*)\n'
            f"  printf '%s\\0' '{workspace}/fast.txt'\n"
            f"  {hang if slow == 'nominating' else ''}\n"
            f"  printf '%s\\0' '{workspace}/slow.txt'; exit 0;;\n"
            "esac\n"
            f'case "$(cat confined)" in slow*) {hang};; esac\n'
            f"printf '%s\\n' '{json.dumps({'type': 'match', 'data': match})}'\n",
        )
        fake_ripgrep.chmod(0o755)
        monkeypatch.setattr(shutil, "which", lambda _name: str(fake_ripgrep))
        monkeypatch.setattr(filesystem_module, "_GREP_TIMEOUT_SECONDS", 1.0)

        started = time.monotonic()
        result = FilesystemTools(base_dir=str(workspace)).grep("needle")
        elapsed = time.monotonic() - started

        assert result == "fast.txt:1:fast needle\n\n[grep timed out after 1 seconds; results are incomplete.]"
        assert 1.0 <= elapsed < 10
        with pytest.raises(ProcessLookupError):
            os.kill(int(pid_file.read_text()), 0)

    def test_workspace_grep_returns_ripgreps_refusal_of_a_pattern(
        self,
        tools: FilesystemTools,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A pattern Python accepts and ripgrep refuses is an error, as under unrestricted access, not an empty result."""
        _use_ripgrep(monkeypatch, ripgrep=True)

        result = tools.grep("hello(?=world)")

        assert result.startswith("Error running grep: ")
        assert "look-around" in result

    def test_grep_missing_path(self, tools: FilesystemTools) -> None:
        """Returns error for missing paths."""
        result = tools.grep("hello", path="nonexistent_dir")
        assert "Error" in result

    def test_grep_with_limit(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """Respects match limit."""
        (tmp_base / "repeat.txt").write_text("\n".join(f"match{i}" for i in range(50)))
        result = tools.grep("match", path="repeat.txt", limit=5)
        assert isinstance(result, str)

    def test_grep_python_fallback_limit_does_not_emit_extra_match(
        self,
        tools: FilesystemTools,
        tmp_base: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Python fallback should not emit the (limit+1)th match while detecting truncation."""
        (tmp_base / "limit.txt").write_text("match1\nmatch2\nmatch3\n")
        monkeypatch.setattr("mindroom.custom_tools.filesystem.shutil.which", lambda _name: None)
        result = tools.grep("match", path="limit.txt", limit=2)

        match_lines = [line for line in result.splitlines() if line.startswith("limit.txt:")]
        assert len(match_lines) == 2
        assert "limit.txt:3:match3" not in result
        assert "Results limited to 2 matches" in result

    def test_grep_limit_banner_not_shown_at_exact_count(
        self,
        tools: FilesystemTools,
        tmp_base: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Limit banner should not appear when total matches exactly equal the limit."""
        (tmp_base / "exact.txt").write_text("match\nmatch\nmatch\n")
        monkeypatch.setattr("mindroom.custom_tools.filesystem.shutil.which", lambda _name: None)
        result = tools.grep("match", path="exact.txt", limit=3)
        assert "match" in result
        assert "limited" not in result.lower()

    def test_grep_literal(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """Literal mode escapes regex special chars."""
        (tmp_base / "regex.txt").write_text("foo[bar]\nfoo.bar\n")
        result = tools.grep("[bar]", path="regex.txt", literal=True)
        assert "foo[bar]" in result

    def test_grep_dash_prefixed_pattern(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """Patterns starting with '-' should not be parsed as ripgrep flags."""
        (tmp_base / "flags.txt").write_text("--files\n--color\nregular\n")
        result = tools.grep("--files", path="flags.txt")
        assert "--files" in result
        assert "No matches" not in result

    def test_grep_line_truncation(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """Long match lines are truncated at 500 chars."""
        long_line = "x" * 600
        (tmp_base / "long.txt").write_text(long_line + "\n")
        result = tools.grep("x", path="long.txt")
        assert "[truncated]" in result

    def test_grep_python_fallback_single_file_shows_filename(
        self,
        tools: FilesystemTools,
        tmp_base: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Python fallback should show the filename, not '.', when path points to a single file."""
        (tmp_base / "a.txt").write_text("needle\n")
        monkeypatch.setattr("mindroom.custom_tools.filesystem.shutil.which", lambda _name: None)
        result = tools.grep("needle", path="a.txt")
        assert "a.txt:1:" in result
        assert ".:1:" not in result

    def test_grep_python_fallback_applies_global_output_truncation(
        self,
        tools: FilesystemTools,
        tmp_base: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Python fallback should enforce the same global output truncation limits."""
        monkeypatch.setattr("mindroom.custom_tools.filesystem.shutil.which", lambda _name: None)
        (tmp_base / "huge.txt").write_text("\n".join(f"match line {i}" for i in range(7000)))
        result = tools.grep("match", path="huge.txt", limit=7000)
        assert "[Output truncated." in result

    def test_grep_explicit_hidden_path_returns_matches(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """Explicit hidden path targets are not filtered — only recursive discovery excludes dotfiles."""
        (tmp_base / ".hidden_dir").mkdir()
        (tmp_base / ".hidden_dir" / "secret.txt").write_text("needle\n")
        result = tools.grep("needle", path=".hidden_dir")
        assert "needle" in result
        assert "No matches" not in result

    def test_grep_rg_and_fallback_emit_same_relative_paths(
        self,
        tools: FilesystemTools,
        tmp_base: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Ripgrep and Python fallback must emit the same relative path format."""
        (tmp_base / "parity.txt").write_text("needle\n")

        # Capture rg output (mocked with absolute paths like real rg)
        abs_path = str((tmp_base / "parity.txt").resolve())
        rg_stdout = json.dumps(
            {
                "type": "match",
                "data": {
                    "path": {"text": abs_path},
                    "lines": {"text": "needle\n"},
                    "line_number": 1,
                },
            },
        )
        monkeypatch.setattr("mindroom.custom_tools.filesystem.shutil.which", lambda _name: "rg")
        monkeypatch.setattr(
            "mindroom.custom_tools.filesystem.subprocess.run",
            lambda *_args, **_kwargs: subprocess.CompletedProcess(
                args=["rg"],
                returncode=0,
                stdout=rg_stdout,
                stderr="",
            ),
        )
        rg_result = FilesystemTools(base_dir=str(tmp_base), file_access="unrestricted").grep(
            "needle",
            path="parity.txt",
        )

        # Capture fallback output
        monkeypatch.setattr("mindroom.custom_tools.filesystem.shutil.which", lambda _name: None)
        fallback_result = tools.grep("needle", path="parity.txt")

        assert rg_result == fallback_result

    def test_grep_rg_and_fallback_parity_subdirectory(
        self,
        tools: FilesystemTools,
        tmp_base: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Parity for subdirectory targets: paths must include the subdirectory prefix."""
        abs_path = str((tmp_base / "sub" / "nested.txt").resolve())
        rg_stdout = json.dumps(
            {
                "type": "match",
                "data": {
                    "path": {"text": abs_path},
                    "lines": {"text": "nested content\n"},
                    "line_number": 1,
                },
            },
        )
        monkeypatch.setattr("mindroom.custom_tools.filesystem.shutil.which", lambda _name: "rg")
        monkeypatch.setattr(
            "mindroom.custom_tools.filesystem.subprocess.run",
            lambda *_args, **_kwargs: subprocess.CompletedProcess(
                args=["rg"],
                returncode=0,
                stdout=rg_stdout,
                stderr="",
            ),
        )
        rg_result = FilesystemTools(base_dir=str(tmp_base), file_access="unrestricted").grep("nested", path="sub")

        monkeypatch.setattr("mindroom.custom_tools.filesystem.shutil.which", lambda _name: None)
        fallback_result = tools.grep("nested", path="sub")

        assert rg_result == fallback_result
        assert "sub/nested.txt" in rg_result

    def test_grep_rg_and_fallback_parity_nested_single_file(
        self,
        tools: FilesystemTools,
        tmp_base: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Parity for single-file targets in subdirectories."""
        abs_path = str((tmp_base / "sub" / "nested.txt").resolve())
        rg_stdout = json.dumps(
            {
                "type": "match",
                "data": {
                    "path": {"text": abs_path},
                    "lines": {"text": "nested content\n"},
                    "line_number": 1,
                },
            },
        )
        monkeypatch.setattr("mindroom.custom_tools.filesystem.shutil.which", lambda _name: "rg")
        monkeypatch.setattr(
            "mindroom.custom_tools.filesystem.subprocess.run",
            lambda *_args, **_kwargs: subprocess.CompletedProcess(
                args=["rg"],
                returncode=0,
                stdout=rg_stdout,
                stderr="",
            ),
        )
        rg_result = FilesystemTools(base_dir=str(tmp_base), file_access="unrestricted").grep(
            "nested",
            path="sub/nested.txt",
        )

        monkeypatch.setattr("mindroom.custom_tools.filesystem.shutil.which", lambda _name: None)
        fallback_result = tools.grep("nested", path="sub/nested.txt")

        assert rg_result == fallback_result
        assert "sub/nested.txt" in rg_result


class TestLineTruncation:
    """Tests for per-line truncation in grep output."""

    def test_short_line_unchanged(self) -> None:
        """Lines under 500 chars are not modified."""
        assert _truncate_line("short") == "short"

    def test_long_line_truncated(self) -> None:
        """Lines over 500 chars get truncated with marker."""
        line = "a" * 600
        result = _truncate_line(line)
        assert len(result) < 600
        assert result.endswith("[truncated]")


class TestFindFiles:
    """Tests for FilesystemTools.find_files."""

    def test_find_py_files(self, tools: FilesystemTools) -> None:
        """Finds Python files."""
        result = tools.find_files("**/*.py")
        assert "hello.py" in result

    def test_find_txt_files(self, tools: FilesystemTools) -> None:
        """Finds text files in subdirectories."""
        result = tools.find_files("**/*.txt")
        assert "nested.txt" in result

    def test_find_no_match(self, tools: FilesystemTools) -> None:
        """Returns message when no files match."""
        result = tools.find_files("**/*.rs")
        assert "No files" in result

    def test_find_with_limit(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """Respects result limit."""
        for i in range(20):
            (tmp_base / f"file{i}.txt").write_text(f"content{i}")
        result = tools.find_files("*.txt", limit=5)
        assert "limited" in result.lower() or result.count("\n") <= 5

    def test_find_limit_banner_not_shown_at_exact_count(self, tmp_path: Path) -> None:
        """Limit banner should not appear when total files exactly equal the limit."""
        for i in range(3):
            (tmp_path / f"file{i}.txt").write_text("")
        tools = FilesystemTools(base_dir=str(tmp_path))
        result = tools.find_files("*.txt", limit=3)
        assert "limited" not in result.lower()

    def test_find_with_absolute_glob_returns_error(self, tools: FilesystemTools) -> None:
        """Invalid absolute glob patterns should return an error, not raise."""
        result = tools.find_files("/absolute/path/*.txt")
        assert "Error: Invalid glob pattern" in result

    def test_find_filters_dotfiles(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """find_files should exclude dotfiles and files inside dot-directories."""
        (tmp_base / ".hidden_file.txt").write_text("hidden")
        (tmp_base / ".hidden_dir").mkdir()
        (tmp_base / ".hidden_dir" / "inside.txt").write_text("inside hidden dir")
        result = tools.find_files("**/*.txt")
        assert "nested.txt" in result
        assert ".hidden_file.txt" not in result
        assert ".hidden_dir" not in result

    def test_find_searches_a_named_dot_directory(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """A dot directory named in path or in the pattern's leading directories is searched, not hidden."""
        staging = tmp_base / ".mindroom" / "runs" / "r1" / "memory"
        staging.mkdir(parents=True)
        (staging / "people.md").write_text("x")
        (staging / ".draft.md").write_text("x")

        by_path = tools.find_files("*.md", path=".mindroom/runs/r1/memory")
        by_pattern = tools.find_files(".mindroom/runs/*/memory/*.md")

        for result in (by_path, by_pattern):
            assert ".mindroom/runs/r1/memory/people.md" in result
            assert ".draft.md" not in result
        assert ".mindroom" not in tools.find_files("**/*.md")

    @staticmethod
    def _assert_find_parity(
        tools: FilesystemTools,
        monkeypatch: pytest.MonkeyPatch,
        pattern: str,
        *,
        path: str | None = None,
        limit: int = 1000,
    ) -> str:
        """Assert ripgrep and Python fallback produce identical find_files output."""
        _use_ripgrep(monkeypatch, ripgrep=True)
        rg_result = tools.find_files(pattern, path=path, limit=limit)
        with monkeypatch.context() as fallback_patch:
            _use_ripgrep(fallback_patch, ripgrep=False)
            py_result = tools.find_files(pattern, path=path, limit=limit)
        assert rg_result == py_result
        return rg_result

    def test_find_batches_gitignore_checks(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Non-recursive globs and recursive Python fallback batch check-ignore; ripgrep skips it at repo root."""
        subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True, text=True)
        (tmp_path / ".gitignore").write_text("ignored*.txt\n")
        for i in range(8):
            (tmp_path / f"visible{i}.txt").write_text("x")
        for i in range(4):
            (tmp_path / f"ignored{i}.txt").write_text("x")

        tools = FilesystemTools(base_dir=str(tmp_path))
        check_ignore_calls = 0
        original_run = subprocess.run

        def counting_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[object]:
            nonlocal check_ignore_calls
            cmd = args[0] if args else kwargs.get("args")
            if isinstance(cmd, list) and "check-ignore" in cmd:
                check_ignore_calls += 1
            return original_run(*args, **kwargs)

        monkeypatch.setattr("mindroom.custom_tools.filesystem.subprocess.run", counting_run)
        result = tools.find_files("*.txt")
        assert "visible0.txt" in result
        assert "ignored0.txt" not in result
        assert check_ignore_calls == 1

        if shutil.which("rg") is not None:
            assert tools.find_files("**/*.txt") == result
            assert check_ignore_calls == 1

        monkeypatch.setattr("mindroom.custom_tools.filesystem.shutil.which", lambda _name: None)
        assert tools.find_files("**/*.txt") == result
        assert check_ignore_calls == 2

    def test_find_does_not_follow_symlink_outside_base(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """find_files should ignore matches that resolve outside base_dir."""
        outside_dir = tmp_base.parent / "outside"
        outside_dir.mkdir()
        (outside_dir / "secret.txt").write_text("hidden")
        try:
            (tmp_base / "link").symlink_to(outside_dir, target_is_directory=True)
        except (NotImplementedError, OSError):
            pytest.skip("Symlinks not supported on this platform")

        result = tools.find_files("link/*.txt")
        assert "secret.txt" not in result
        assert "No files matching" in result

    def test_find_follows_symlink_inside_base_when_restricted(self, tmp_path: Path) -> None:
        """Restricted find_files should allow symlinks whose targets stay inside base_dir."""
        base_dir = tmp_path / "base"
        src_dir = base_dir / "src"
        target_dir = base_dir / "shared"
        base_dir.mkdir()
        src_dir.mkdir()
        target_dir.mkdir()
        (target_dir / "match.txt").write_text("visible")
        try:
            (src_dir / "link").symlink_to(target_dir, target_is_directory=True)
        except (NotImplementedError, OSError):
            pytest.skip("Symlinks not supported on this platform")

        tools = FilesystemTools(base_dir=str(base_dir))
        result = tools.find_files("link/*.txt", path="src")

        assert "src/link/match.txt" in result
        assert "No files matching" not in result

    def test_find_ripgrep_pattern_parity(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Ripgrep and Python fallback match across recursive globs, character classes, braces, and fallback patterns."""
        for rel in (
            "1.py",
            "^.py",
            "a.py",
            "hello.py",
            "{a,b}.py",
            ".hidden.py",
            "sub/mod.py",
            "sub/nested.txt",
            "src/a.tsx",
            "src/app/index.tsx",
            "src/app/util.ts",
            "docs/architecture/compaction.md",
            "docs/architecture/foo_1.md",
        ):
            (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / rel).write_text("x")

        tools = FilesystemTools(base_dir=str(tmp_path))
        assert "sub/mod.py" in self._assert_find_parity(tools, monkeypatch, "**/*.py")
        assert self._assert_find_parity(tools, monkeypatch, "src/**/*.tsx") == "src/a.tsx\nsrc/app/index.tsx"
        assert "src/app/util.ts" in self._assert_find_parity(tools, monkeypatch, "**")
        assert (
            self._assert_find_parity(tools, monkeypatch, "**/hello.py/**")
            == "No files matching '**/hello.py/**' found."
        )
        assert self._assert_find_parity(tools, monkeypatch, "**/sub/**") == "sub/mod.py\nsub/nested.txt"
        nested_only = self._assert_find_parity(tools, monkeypatch, "**/*/**")
        assert "hello.py" not in nested_only
        assert "sub/nested.txt" in nested_only
        assert self._assert_find_parity(tools, monkeypatch, "**/[!0-9].py") == "^.py\na.py"
        assert self._assert_find_parity(tools, monkeypatch, "docs/**/*[!a-z]*.md") == "docs/architecture/foo_1.md"
        assert self._assert_find_parity(tools, monkeypatch, "docs/**/*[.-_]*.md") == "docs/architecture/foo_1.md"
        assert self._assert_find_parity(tools, monkeypatch, "**/[^0-9].py") == "1.py\n^.py"
        assert self._assert_find_parity(tools, monkeypatch, "**/{a,b}.py") == "{a,b}.py"
        assert self._assert_find_parity(tools, monkeypatch, "hello.py") == "hello.py"
        assert self._assert_find_parity(tools, monkeypatch, ".hidden.py") == ".hidden.py"
        assert self._assert_find_parity(tools, monkeypatch, "sub/") == "No files matching 'sub/' found."
        assert "hello.py" in self._assert_find_parity(tools, monkeypatch, "sub/../**/*.py")
        assert self._assert_find_parity(tools, monkeypatch, "").startswith("Error: Invalid glob pattern")
        assert self._assert_find_parity(tools, monkeypatch, "/abs/*.py").startswith("Error: Invalid glob pattern")

    def test_find_ripgrep_gitignore_and_hidden_parity(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Ripgrep honors root/nested .gitignore, negations, named dot-dirs, hidden dotfiles, .ignore, and --no-config."""
        repo = tmp_path / "repo"
        repo.mkdir()
        subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
        (repo / ".gitignore").write_text(
            "*.log\nbuild/\n!build/keep.py\ndist/*\n!dist/keep.py\n.env*\n!.env.example\n",
        )
        (repo / ".ignore").write_text("visible.py\n")
        (cfg := tmp_path / "rg.conf").write_text("--hidden\n--no-ignore\n--glob=!visible.py\n")
        monkeypatch.setenv("RIPGREP_CONFIG_PATH", str(cfg))
        for rel in (
            "visible.py",
            "drop.log",
            ".secret.py",
            ".env.example",
            "sub/ok.py",
            "sub/drop.tmp",
            "build/drop.py",
            "build/keep.py",
            "dist/drop.py",
            "dist/keep.py",
            ".mindroom/runs/r1/memory/people.md",
            ".mindroom/runs/r1/memory/.draft.md",
        ):
            (repo / rel).parent.mkdir(parents=True, exist_ok=True)
            (repo / rel).write_text("x")
        (repo / "sub" / ".gitignore").write_text("*.tmp\n")

        tools = FilesystemTools(base_dir=str(repo))
        assert self._assert_find_parity(tools, monkeypatch, "**/*.py") == "dist/keep.py\nsub/ok.py\nvisible.py"
        assert self._assert_find_parity(tools, monkeypatch, "**/*.log") == "No files matching '**/*.log' found."
        assert self._assert_find_parity(tools, monkeypatch, "**/*.tmp") == "No files matching '**/*.tmp' found."
        assert self._assert_find_parity(tools, monkeypatch, "**/*.example") == "No files matching '**/*.example' found."
        assert (
            self._assert_find_parity(tools, monkeypatch, "**/*.py", path="build")
            == "No files matching '**/*.py' found."
        )
        assert (
            self._assert_find_parity(tools, monkeypatch, "build/**/*.py") == "No files matching 'build/**/*.py' found."
        )
        assert self._assert_find_parity(tools, monkeypatch, "**/*.py", path="dist") == "dist/keep.py"
        assert self._assert_find_parity(tools, monkeypatch, "dist/**/*.py") == "dist/keep.py"
        expected_md = ".mindroom/runs/r1/memory/people.md"
        assert self._assert_find_parity(tools, monkeypatch, "**/*.md", path=".mindroom/runs") == expected_md
        assert self._assert_find_parity(tools, monkeypatch, ".mindroom/runs/**/*.md") == expected_md

        # An ignored directory holding a force-tracked file must still be treated as ignored by the ripgrep root check.
        (repo / "generated").mkdir()
        (repo / "generated" / "manifest.json").write_text("{}")
        (repo / "generated" / "out.py").write_text("x")
        (repo / ".gitignore").write_text((repo / ".gitignore").read_text() + "generated/\n")
        subprocess.run(["git", "add", "-f", "generated/manifest.json"], cwd=repo, check=True)
        _use_ripgrep(monkeypatch, ripgrep=True)
        assert tools.find_files("generated/**/*.py") == "No files matching 'generated/**/*.py' found."
        assert tools.find_files("**/*.py", path="generated") == "No files matching '**/*.py' found."

    def test_find_ripgrep_nested_repos_and_submodules(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Ripgrep traverses submodules and nested clones while respecting their .gitignore files and hiding dotfiles."""
        _use_ripgrep(monkeypatch, ripgrep=True)
        upstream = tmp_path / "upstream"
        upstream.mkdir()
        subprocess.run(["git", "init", "-q"], cwd=upstream, check=True)
        subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=upstream, check=True)
        subprocess.run(["git", "config", "user.name", "Test"], cwd=upstream, check=True)
        (upstream / ".gitignore").write_text("sub_ignored.py\n")
        (upstream / "sub_kept.py").write_text("x")
        subprocess.run(["git", "add", ".gitignore", "sub_kept.py"], cwd=upstream, check=True)
        subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=upstream, check=True)

        repo = tmp_path / "repo"
        repo.mkdir()
        subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
        subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo, check=True)
        subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
        (repo / "top.py").write_text("x")
        subprocess.run(
            ["git", "-c", "protocol.file.allow=always", "submodule", "add", "-q", str(upstream), "submod"],
            cwd=repo,
            check=True,
        )
        (repo / "submod" / "sub_ignored.py").write_text("x")
        nested = repo / "nested_clone"
        nested.mkdir()
        subprocess.run(["git", "init", "-q"], cwd=nested, check=True)
        (nested / ".gitignore").write_text("ignored.py\n")
        (nested / "ignored.py").write_text("x")
        (nested / "kept.py").write_text("x")
        assert (
            FilesystemTools(base_dir=str(repo)).find_files("**/*.py")
            == "nested_clone/kept.py\nsubmod/sub_kept.py\ntop.py"
        )

        # Non-git workspace with nested git repo: rg skips nested repo's node_modules and keeps negated dotfiles hidden.
        ws = tmp_path / "ws"
        (ws / "repo1" / "node_modules" / "pkg").mkdir(parents=True)
        subprocess.run(["git", "init", "-q"], cwd=ws / "repo1", check=True)
        (ws / "repo1" / ".gitignore").write_text("node_modules/\n.env*\n!.env.example\n")
        (ws / "repo1" / "node_modules" / "pkg" / "index.js").write_text("x")
        (ws / "repo1" / "app.py").write_text("x")
        (ws / "repo1" / ".env.example").write_text("x")
        assert FilesystemTools(base_dir=str(ws)).find_files("**/*") == "repo1/app.py"

    def test_find_python_path_symlinks_wildcard_before_doublestar_and_tracked_ignored(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Non-recursive and wildcard-before-** patterns use Python glob with exact symlink and git-index parity."""
        repo = tmp_path / "repo"
        outside = tmp_path / "outside"
        (repo / "knowledge").mkdir(parents=True)
        (repo / ".agents").mkdir()
        (repo / "skills_src" / "deep").mkdir(parents=True)
        (repo / "real_docs").mkdir()
        outside.mkdir()
        (repo / "real_docs" / "guide.md").write_text("g")
        (repo / "skills_src" / "deep" / "SKILL.md").write_text("s")
        (repo / "AGENTS.md").write_text("a")
        (outside / "secret.md").write_text("out")
        (repo / "knowledge" / "docs").symlink_to(repo / "real_docs", target_is_directory=True)
        (repo / "linkdir").symlink_to(repo / "real_docs", target_is_directory=True)
        (repo / ".agents" / "pack").symlink_to(repo / "skills_src", target_is_directory=True)
        (repo / "CLAUDE.md").symlink_to(repo / "AGENTS.md")
        (repo / "evil.md").symlink_to(outside / "secret.md")
        subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
        subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo, check=True)
        subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
        (repo / ".gitignore").write_text("test_gmail*.py\n")
        (repo / "test_gmail_tools.py").write_text("x")
        subprocess.run(["git", "add", "-f", "test_gmail_tools.py"], cwd=repo, check=True)
        subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)

        tools = FilesystemTools(base_dir=str(repo))
        assert self._assert_find_parity(tools, monkeypatch, "knowledge/*/*.md") == "knowledge/docs/guide.md"
        assert self._assert_find_parity(tools, monkeypatch, "*/*.md", path="knowledge") == "knowledge/docs/guide.md"
        assert self._assert_find_parity(tools, monkeypatch, "*/guide.md") == "linkdir/guide.md\nreal_docs/guide.md"
        assert self._assert_find_parity(tools, monkeypatch, ".agents/*/**/SKILL.md") == ".agents/pack/deep/SKILL.md"
        assert self._assert_find_parity(tools, monkeypatch, "*.md") == "AGENTS.md\nCLAUDE.md"
        assert self._assert_find_parity(tools, monkeypatch, "test_gmail*.py") == "test_gmail_tools.py"

        # Negated classes inside recursive globs still use ripgrep traversal (not Python fallback).
        _use_ripgrep(monkeypatch, ripgrep=True)
        assert tools.find_files("**/[!x]*.md") == "AGENTS.md\nreal_docs/guide.md\nskills_src/deep/SKILL.md"
        assert tools.find_files("**/[!_]*gmail_tools.py") == "No files matching '**/[!_]*gmail_tools.py' found."

    def test_find_ripgrep_confinement_exit_codes_and_workspace_swap(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Ripgrep blocks outside symlinks and workspace swaps, allows internal prefix links, and handles exit codes 2/3."""
        workspace = tmp_path / "workspace"
        outside = tmp_path / "outside"
        (workspace / "src").mkdir(parents=True)
        (workspace / "shared" / "deep").mkdir(parents=True)
        outside.mkdir()
        (workspace / "shared" / "deep" / "match.txt").write_text("in")
        (outside / "secret.txt").write_text("out")
        (workspace / "link_out").symlink_to(outside, target_is_directory=True)
        (workspace / "src" / "link_in").symlink_to(workspace / "shared", target_is_directory=True)

        tools = FilesystemTools(base_dir=str(workspace))
        assert (
            self._assert_find_parity(tools, monkeypatch, "link_out/**/*.txt")
            == "No files matching 'link_out/**/*.txt' found."
        )
        assert self._assert_find_parity(tools, monkeypatch, "**/*.txt") == "shared/deep/match.txt"
        assert (
            self._assert_find_parity(tools, monkeypatch, "link_in/**/*.txt", path="src") == "src/link_in/deep/match.txt"
        )

        # Exit code 2 keeps partial results; exit code 3 falls back to Python.
        fake_rg = tmp_path / "rg"
        fake_rg.write_text("#!/bin/sh\nprintf 'shared/deep/match.txt\\0'\nexit 2\n")
        fake_rg.chmod(0o755)
        monkeypatch.setattr(shutil, "which", lambda _name: str(fake_rg))
        assert tools.find_files("**/*.txt") == "shared/deep/match.txt"
        fake_rg.write_text("#!/bin/sh\nexit 3\n")
        assert tools.find_files("**/*.txt") == "shared/deep/match.txt"

        # A relative rg path from PATH resolves in the primary's cwd, never inside the searched workspace.
        primary_cwd = tmp_path / "primary_cwd"
        (primary_cwd / "relbin").mkdir(parents=True)
        (primary_rg := primary_cwd / "relbin" / "rg").write_text("#!/bin/sh\nprintf 'shared/deep/match.txt\\0'\n")
        primary_rg.chmod(0o755)
        (workspace / "relbin").mkdir()
        (planted_rg := workspace / "relbin" / "rg").write_text("#!/bin/sh\nprintf 'PLANTED_RAN\\0'\n")
        planted_rg.chmod(0o755)
        with monkeypatch.context() as rel_patch:
            rel_patch.chdir(primary_cwd)
            rel_patch.setattr(shutil, "which", lambda _name: "relbin/rg")
            assert tools.find_files("**/*.txt") == "shared/deep/match.txt"

        # Workspace replaced by symlink during rg execution is rejected by post-flight confinement; pre-call returns Error.
        moved = tmp_path / "moved"
        fake_rg.write_text(
            f"#!/bin/sh\nmv '{workspace}' '{moved}'\nln -s '{outside}' '{workspace}'\nprintf 'secret.txt\\0'\n",
        )
        assert tools.find_files("**/*.txt") == "No files matching '**/*.txt' found."
        assert tools.find_files("**/*.txt").startswith("Error:")

    def test_find_ripgrep_timeout_kills_process_without_fallback(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Slow ripgrep is killed at _GREP_TIMEOUT_SECONDS and returns a timeout error without Python fallback."""
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        (workspace / "hello.py").write_text("x")
        pid_file = tmp_path / "pid"
        fake_rg = tmp_path / "rg"
        fake_rg.write_text(f"#!/bin/sh\necho $$ > '{pid_file}'\nexec sleep 60\n")
        fake_rg.chmod(0o755)
        monkeypatch.setattr(shutil, "which", lambda _name: str(fake_rg))
        monkeypatch.setattr(filesystem_module, "_GREP_TIMEOUT_SECONDS", 1.0)

        started = time.monotonic()
        result = FilesystemTools(base_dir=str(workspace)).find_files("**/*.py")
        elapsed = time.monotonic() - started

        assert result == "Error: find_files timed out after 1 seconds."
        assert 1.0 <= elapsed < 10
        with pytest.raises(ProcessLookupError):
            os.kill(int(pid_file.read_text()), 0)

    def test_find_ripgrep_sort_order_and_limit_parity(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Ripgrep preserves component-wise Path sort order and exact limit truncation behavior."""
        for rel in ("a/b.py", "a/d.py", "a-b/c.py", "z.py"):
            file_path = tmp_path / rel
            file_path.parent.mkdir(parents=True, exist_ok=True)
            file_path.write_text("x")

        tools = FilesystemTools(base_dir=str(tmp_path))
        expected = "a/b.py\na/d.py\na-b/c.py\nz.py"
        assert self._assert_find_parity(tools, monkeypatch, "**/*.py") == expected
        assert self._assert_find_parity(tools, monkeypatch, "**/*.py", limit=4) == expected
        assert self._assert_find_parity(tools, monkeypatch, "**/*.py", limit=2) == (
            "a/b.py\na/d.py\n\n[Results limited to 2. Narrow the pattern to see more.]"
        )


class TestLs:
    """Tests for FilesystemTools.ls."""

    def test_ls_root(self, tools: FilesystemTools) -> None:
        """Lists root directory with directory indicators."""
        result = tools.ls()
        assert "hello.py" in result
        assert "sub/" in result

    def test_ls_subdir(self, tools: FilesystemTools) -> None:
        """Lists a subdirectory."""
        result = tools.ls("sub")
        assert "nested.txt" in result

    def test_ls_missing(self, tools: FilesystemTools) -> None:
        """Returns error for missing paths."""
        result = tools.ls("nonexistent")
        assert "Error" in result

    def test_ls_not_dir(self, tools: FilesystemTools) -> None:
        """Returns error when path is not a directory."""
        result = tools.ls("hello.py")
        assert "Error" in result
        assert "Not a directory" in result

    def test_ls_includes_dotfiles(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """Includes dotfiles like PI's ls tool."""
        (tmp_base / ".hidden").write_text("secret")
        result = tools.ls()
        assert ".hidden" in result

    def test_ls_with_limit(self, tools: FilesystemTools, tmp_base: Path) -> None:
        """Respects entry limit."""
        for i in range(20):
            (tmp_base / f"item{i}.txt").write_text("")
        result = tools.ls(limit=5)
        assert "limited" in result.lower()

    def test_ls_limit_banner_not_shown_at_exact_count(self, tmp_path: Path) -> None:
        """Limit banner should not appear when total entries exactly equal the limit."""
        for i in range(3):
            (tmp_path / f"file{i}.txt").write_text("")
        tools = FilesystemTools(base_dir=str(tmp_path))
        result = tools.ls(limit=3)
        assert "limited" not in result.lower()

    def test_ls_rejects_non_positive_limit(self, tools: FilesystemTools) -> None:
        """Rejects invalid non-positive entry limits."""
        result = tools.ls(limit=0)
        assert "Error" in result
        assert "limit" in result


class TestPathTraversal:
    """Tests for path traversal prevention."""

    def test_read_traversal(self, tools: FilesystemTools) -> None:
        """Blocks read of files outside base directory."""
        result = tools.read_file("../../etc/passwd")
        assert "Error" in result

    def test_write_traversal(self, tools: FilesystemTools) -> None:
        """Blocks write of files outside base directory."""
        result = tools.write_file("../../tmp/evil.txt", "evil")
        assert "Error" in result

    def test_edit_traversal(self, tools: FilesystemTools) -> None:
        """Blocks edit of files outside base directory."""
        result = tools.edit_file("../../etc/passwd", _one("root", "hacked"))
        assert "Error" in result

    def test_absolute_outside_base(self, tools: FilesystemTools) -> None:
        """Blocks absolute paths outside base directory."""
        result = tools.read_file("/etc/hostname")
        assert "Error" in result

    def test_tilde_not_expanded(self, tools: FilesystemTools) -> None:
        """Tilde paths are not expanded and treated as literal relative paths."""
        result = tools.read_file("~/../../etc/passwd")
        assert "Error" in result


class TestPathSafetyHelpers:
    """Characterization tests for shared file/coding path helpers."""

    def test_resolve_base_dir_path_preserves_coding_blocked_message(self, tmp_path: Path) -> None:
        """Blocked path resolution should keep the coding-tool error text."""
        base_dir = tmp_path / "base"
        outside_dir = tmp_path / "outside"
        base_dir.mkdir()
        outside_dir.mkdir()
        outside_file = outside_dir / "secret.txt"
        outside_file.write_text("secret\n")

        expected = _blocked_base_dir_message(str(outside_file), outside_file, base_dir)
        with pytest.raises(ValueError, match=re.escape(expected)) as exc_info:
            resolve_base_dir_path(base_dir, str(outside_file))

        assert str(exc_info.value) == expected

    def test_format_path_for_output_prefers_base_relative_paths(self, tmp_path: Path) -> None:
        """Output formatting should use relative paths only inside base_dir."""
        base_dir = tmp_path / "base"
        outside_dir = tmp_path / "outside"
        base_file = base_dir / "src" / "app.py"
        outside_file = outside_dir / "secret.txt"
        base_file.parent.mkdir(parents=True)
        outside_dir.mkdir()

        tilde_file = base_dir / "~" / "notes.txt"
        tilde_draft = base_dir / "~draft.md"

        assert format_path_for_output(base_file, base_dir) == "src/app.py"
        assert format_path_for_output(base_file, base_dir, escape_leading_tilde=True) == "src/app.py"
        assert format_path_for_output(outside_file, base_dir) == str(outside_file)
        assert format_path_for_output(tilde_file, base_dir) == "~/notes.txt"
        assert format_path_for_output(tilde_file, base_dir, escape_leading_tilde=True) == "./~/notes.txt"
        assert format_path_for_output(tilde_draft, base_dir, escape_leading_tilde=True) == "./~draft.md"

    def test_split_search_pattern_preserves_absolute_and_parent_traversal_patterns(self, tmp_path: Path) -> None:
        """Glob-root splitting should preserve existing absolute and ../ behavior."""
        base_dir = tmp_path / "base"
        outside_dir = tmp_path / "outside"
        base_dir.mkdir()
        outside_dir.mkdir()

        absolute_root, absolute_pattern = split_search_pattern(base_dir, str(outside_dir / "*.txt"))
        parent_root, parent_pattern = split_search_pattern(base_dir, "../outside/*.txt")

        assert absolute_root == outside_dir.resolve()
        assert absolute_pattern == "*.txt"
        assert parent_root == outside_dir.resolve()
        assert parent_pattern == "*.txt"

    def test_resolve_base_dir_path_expands_tilde_only_when_unrestricted(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Tilde expansion applies only when unrestricted; restricted mode stays confined to base_dir."""
        base_dir = tmp_path / "base"
        tmp_home = tmp_path / "home"
        alice_home = tmp_path / "alice"
        base_dir.mkdir()
        tmp_home.mkdir()
        alice_home.mkdir()
        (tmp_home / "secret.txt").write_text("secret\n")
        monkeypatch.setenv("HOME", str(tmp_home))
        real_getpwnam = pwd.getpwnam
        monkeypatch.setattr(
            pwd,
            "getpwnam",
            lambda name: SimpleNamespace(pw_dir=str(alice_home)) if name == "alice" else real_getpwnam(name),
        )

        assert resolve_base_dir_path(base_dir, "~", restrict_to_base_dir=False) == tmp_home.resolve()
        assert (
            resolve_base_dir_path(base_dir, "~/secret.txt", restrict_to_base_dir=False)
            == (tmp_home / "secret.txt").resolve()
        )
        assert (
            resolve_base_dir_path(base_dir, "~alice/notes.txt", restrict_to_base_dir=False)
            == (alice_home / "notes.txt").resolve()
        )
        assert (
            resolve_base_dir_path(base_dir, "~mindroom-no-such-user.md", restrict_to_base_dir=False)
            == (base_dir / "~mindroom-no-such-user.md").resolve()
        )
        assert (
            resolve_base_dir_path(base_dir, "./~/literal.txt", restrict_to_base_dir=False)
            == (base_dir / "~" / "literal.txt").resolve()
        )

        assert (
            resolve_base_dir_path(base_dir, "~/secret.txt", restrict_to_base_dir=True)
            == (base_dir / "~" / "secret.txt").resolve()
        )
        assert (
            resolve_base_dir_path(base_dir, "~alice/notes.txt", restrict_to_base_dir=True)
            == (base_dir / "~alice" / "notes.txt").resolve()
        )

    def test_split_search_pattern_expands_tilde_patterns(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Glob-root splitting expands leading ~ without misparsing glob characters in HOME."""
        base_dir = tmp_path / "base"
        tmp_home = tmp_path / "home[1]"
        (tmp_home / "sub").mkdir(parents=True)
        base_dir.mkdir()
        monkeypatch.setenv("HOME", str(tmp_home))

        assert split_search_pattern(base_dir, "~/sub/*.txt") == ((tmp_home / "sub").resolve(), "*.txt")
        assert split_search_pattern(base_dir, "~/*.txt") == (tmp_home.resolve(), "*.txt")
        assert split_search_pattern(base_dir, "./~/sub/*.txt") == ((base_dir / "~" / "sub").resolve(), "*.txt")
        assert split_search_pattern(base_dir, "~*.txt") == (base_dir.resolve(), "~*.txt")


class TestFilesystemToolsFileAccess:
    """Tests for the coding tool's agent file_access mode."""

    def test_coding_tools_workspace_mode_rejects_outside_paths(self, tmp_path: Path) -> None:
        """Workspace mode refuses reads outside the workspace."""
        base = tmp_path / "ws"
        base.mkdir()
        outside = tmp_path / "outside.txt"
        outside.write_text("x")
        tools = FilesystemTools(base_dir=str(base), file_access="workspace")
        assert tools.read_file(str(outside)).startswith("Error")

    def test_coding_tools_unrestricted_mode_reads_outside_paths(self, tmp_path: Path) -> None:
        """Unrestricted mode reads files outside the workspace."""
        base = tmp_path / "ws"
        base.mkdir()
        outside = tmp_path / "outside.txt"
        outside.write_text("hello")
        tools = FilesystemTools(base_dir=str(base), file_access="unrestricted")
        assert "hello" in tools.read_file(str(outside))

    def test_default_workspace_mode_blocks_outside(self, tmp_path: Path) -> None:
        """Default behavior should still block outside-base paths."""
        base_dir = tmp_path / "base"
        outside_dir = tmp_path / "outside"
        base_dir.mkdir()
        outside_dir.mkdir()
        (outside_dir / "secret.txt").write_text("secret\n")

        tools = FilesystemTools(base_dir=str(base_dir))
        result = tools.read_file(str(outside_dir / "secret.txt"))

        assert "Error" in result
        assert "outside base_dir" in result
        assert "file_access to 'unrestricted'" in result

    def test_unrestricted_allows_outside(self, tmp_path: Path) -> None:
        """Unrestricted file access should allow absolute paths outside base_dir."""
        base_dir = tmp_path / "base"
        outside_dir = tmp_path / "outside"
        base_dir.mkdir()
        outside_dir.mkdir()
        outside_file = outside_dir / "secret.txt"

        tools = FilesystemTools(base_dir=str(base_dir), file_access="unrestricted")
        write_result = tools.write_file(str(outside_file), "outside\n")
        read_result = tools.read_file(str(outside_file))

        assert "Wrote" in write_result
        assert outside_file.read_text() == "outside\n"
        assert "outside" in read_result

    def test_unrestricted_relative_paths_still_work(self, tmp_path: Path) -> None:
        """Relative paths should still resolve from base_dir when unrestricted."""
        base_dir = tmp_path / "base"
        base_dir.mkdir()

        tools = FilesystemTools(base_dir=str(base_dir), file_access="unrestricted")
        write_result = tools.write_file("nested/file.txt", "workspace\n")
        read_result = tools.read_file("nested/file.txt")

        assert "Wrote" in write_result
        assert (base_dir / "nested" / "file.txt").read_text() == "workspace\n"
        assert "workspace" in read_result

    def test_workspace_mode_blocks_edit_outside(self, tmp_path: Path) -> None:
        """Restricted edit_file should reject files outside base_dir."""
        base_dir = tmp_path / "base"
        outside_dir = tmp_path / "outside"
        base_dir.mkdir()
        outside_dir.mkdir()
        outside_file = outside_dir / "secret.txt"
        outside_file.write_text("hello\n")

        tools = FilesystemTools(base_dir=str(base_dir))
        result = tools.edit_file(str(outside_file), _one("hello", "goodbye"))

        assert "Error" in result
        assert "outside base_dir" in result
        assert outside_file.read_text() == "hello\n"

    def test_unrestricted_allows_edit_outside(self, tmp_path: Path) -> None:
        """Unrestricted edit_file should work on files outside base_dir."""
        base_dir = tmp_path / "base"
        outside_dir = tmp_path / "outside"
        base_dir.mkdir()
        outside_dir.mkdir()
        outside_file = outside_dir / "secret.txt"
        outside_file.write_text("hello\n")

        tools = FilesystemTools(base_dir=str(base_dir), file_access="unrestricted")
        result = tools.edit_file(str(outside_file), _one("hello", "goodbye"))

        assert result.startswith("Applied 1 edit")
        assert outside_file.read_text() == "goodbye\n"

    def test_unrestricted_finds_files_outside(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """find_files and grep should work outside base_dir when unrestricted."""
        base_dir = tmp_path / "base"
        outside_dir = tmp_path / "outside"
        base_dir.mkdir()
        outside_dir.mkdir()
        outside_file = outside_dir / "match.txt"
        outside_file.write_text("needle\n")

        tools = FilesystemTools(base_dir=str(base_dir), file_access="unrestricted")
        monkeypatch.setattr("mindroom.custom_tools.filesystem.shutil.which", lambda _name: None)

        find_result = tools.find_files("*.txt", path=str(outside_dir))
        grep_result = tools.grep("needle", path=str(outside_dir), glob="*.txt")

        assert str(outside_file) in find_result
        assert f"{outside_file}:1:needle" in grep_result

    def test_unrestricted_supports_parent_traversal_patterns(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Unrestricted grep and find should honor ../ patterns relative to base_dir."""
        base_dir = tmp_path / "base"
        outside_dir = tmp_path / "outside"
        base_dir.mkdir()
        outside_dir.mkdir()
        outside_file = outside_dir / "match.txt"
        outside_file.write_text("needle\n")

        tools = FilesystemTools(base_dir=str(base_dir), file_access="unrestricted")
        monkeypatch.setattr("mindroom.custom_tools.filesystem.shutil.which", lambda _name: None)

        find_result = tools.find_files("../outside/*.txt")
        grep_result = tools.grep("needle", glob="../outside/*.txt")

        assert str(outside_file) in find_result
        assert f"{outside_file}:1:needle" in grep_result

    @pytest.mark.parametrize("ripgrep", [True, False], ids=["ripgrep", "python"])
    def test_unrestricted_expands_tilde_across_file_operations(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        ripgrep: bool,
    ) -> None:
        """Unrestricted file tools expand ~/... consistently across read, write, edit, delete, ls, find, and grep."""
        _use_ripgrep(monkeypatch, ripgrep)
        base_dir = tmp_path / "base"
        tmp_home = tmp_path / "home"
        base_dir.mkdir()
        (tmp_home / "sub").mkdir(parents=True)
        notes = tmp_home / "notes.txt"
        notes.write_text("hello home\n")
        match_file = tmp_home / "sub" / "match.py"
        match_file.write_text("needle = 1\n")
        obsolete = tmp_home / "obsolete.txt"
        obsolete.write_text("bye\n")
        monkeypatch.setenv("HOME", str(tmp_home))

        tools = FilesystemTools(base_dir=str(base_dir), file_access="unrestricted", enable_delete_file=True)

        assert "hello home" in tools.read_file("~/notes.txt")
        assert "Wrote" in tools.write_file("~/created/out.txt", "created\n")
        assert (tmp_home / "created" / "out.txt").read_text() == "created\n"
        assert tools.edit_file("~/notes.txt", _one("hello home", "updated home")).startswith("Applied 1 edit")
        assert notes.read_text() == "updated home\n"
        assert tools.delete_file("~/obsolete.txt") == "Deleted ~/obsolete.txt"
        assert not obsolete.exists()
        assert "notes.txt" in tools.ls("~")
        assert "match.py" in tools.ls("~/sub")
        assert str(match_file) in tools.find_files("*.py", path="~/sub")
        assert str(match_file) in tools.find_files("~/sub/*.py")
        assert str(match_file) in tools.find_files("~/sub/**/*.py")
        assert f"{match_file}:1:needle = 1" in tools.grep("needle", path="~/sub")
        assert f"{match_file}:1:needle = 1" in tools.grep("needle", path="~/sub/match.py")
        assert f"{match_file}:1:needle = 1" in tools.grep("needle", glob="~/sub/*.py")

    @pytest.mark.parametrize("ripgrep", [True, False], ids=["ripgrep", "python"])
    def test_unrestricted_missing_home_glob_parent_does_not_fallback_to_workspace_tilde(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        ripgrep: bool,
    ) -> None:
        """A ~/nonexistent/*.txt glob reports no matches instead of searching a literal workspace ~/... directory."""
        _use_ripgrep(monkeypatch, ripgrep)
        base_dir = tmp_path / "base"
        tmp_home = tmp_path / "home"
        (base_dir / "~" / "nonexistent").mkdir(parents=True)
        (base_dir / "~" / "nonexistent" / "trap.txt").write_text("needle\n")
        tmp_home.mkdir()
        monkeypatch.setenv("HOME", str(tmp_home))

        tools = FilesystemTools(base_dir=str(base_dir), file_access="unrestricted")

        assert tools.find_files("~/nonexistent/*.txt") == "No files matching '~/nonexistent/*.txt' found."
        assert tools.grep("needle", glob="~/nonexistent/*.txt") == "No matches found."

    @pytest.mark.parametrize("ripgrep", [True, False], ids=["ripgrep", "python"])
    def test_unrestricted_search_results_round_trip_literal_tilde_paths(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        ripgrep: bool,
    ) -> None:
        """Unrestricted find_files and grep prefix ./ on workspace ~/... paths so edits hit the workspace file."""
        _use_ripgrep(monkeypatch, ripgrep)
        base_dir = tmp_path / "base"
        tmp_home = tmp_path / "home"
        (base_dir / "~").mkdir(parents=True)
        tmp_home.mkdir()
        workspace_file = base_dir / "~" / "notes.txt"
        workspace_file.write_text("workspace needle\n")
        home_file = tmp_home / "notes.txt"
        home_file.write_text("home content\n")
        monkeypatch.setenv("HOME", str(tmp_home))

        tools = FilesystemTools(base_dir=str(base_dir), file_access="unrestricted", enable_delete_file=True)

        found_path = tools.find_files("**/*.txt")
        assert found_path == "./~/notes.txt"
        grep_result = tools.grep("workspace needle")
        assert grep_result == "./~/notes.txt:1:workspace needle"

        assert "workspace needle" in tools.read_file(found_path)
        assert tools.edit_file(found_path, _one("workspace needle", "edited literal")).startswith("Applied 1 edit")
        assert workspace_file.read_text() == "edited literal\n"
        assert home_file.read_text() == "home content\n"

        assert tools.delete_file(found_path) == "Deleted ./~/notes.txt"
        assert not workspace_file.exists()
        assert home_file.read_text() == "home content\n"

    def test_unrestricted_ls_escapes_leading_tilde_entries_in_base_dir(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Unrestricted ls() prefixes ./ onto ~ entries in base_dir so follow-up calls stay in base_dir."""
        base_dir = tmp_path / "base"
        tmp_home = tmp_path / "home"
        (base_dir / "~").mkdir(parents=True)
        (base_dir / "sub").mkdir()
        tmp_home.mkdir()
        (base_dir / "~" / "workspace_only.txt").write_text("workspace tilde\n")
        (base_dir / "~draft.txt").write_text("draft body\n")
        (base_dir / "readme.md").write_text("readme\n")
        (base_dir / "sub" / "~child.txt").write_text("child\n")
        (tmp_home / "home_only.txt").write_text("real home\n")
        monkeypatch.setenv("HOME", str(tmp_home))

        unrestricted = FilesystemTools(base_dir=str(base_dir), file_access="unrestricted")
        root_listing = unrestricted.ls().splitlines()
        assert root_listing == ["readme.md", "sub/", "./~/", "./~draft.txt"]
        assert unrestricted.ls(".") == "\n".join(root_listing)
        assert unrestricted.ls("sub") == "~child.txt"
        assert unrestricted.ls("./~/") == "workspace_only.txt"
        assert "workspace tilde" in unrestricted.read_file("./~/workspace_only.txt")
        assert "draft body" in unrestricted.read_file("./~draft.txt")

        workspace_tools = FilesystemTools(base_dir=str(base_dir), file_access="workspace")
        assert workspace_tools.ls().splitlines() == ["readme.md", "sub/", "~/", "~draft.txt"]

    @pytest.mark.parametrize("ripgrep", [True, False], ids=["ripgrep", "python"])
    def test_workspace_mode_does_not_escape_via_tilde(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        ripgrep: bool,
    ) -> None:
        """Workspace mode never expands ~/... to host HOME even when files exist there."""
        _use_ripgrep(monkeypatch, ripgrep)
        base_dir = tmp_path / "base"
        tmp_home = tmp_path / "home"
        base_dir.mkdir()
        (tmp_home / "sub").mkdir(parents=True)
        secret = tmp_home / "secret.txt"
        secret.write_text("top-secret\n")
        nested_secret = tmp_home / "sub" / "secret.py"
        nested_secret.write_text("top-secret\n")
        monkeypatch.setenv("HOME", str(tmp_home))

        tools = FilesystemTools(base_dir=str(base_dir), file_access="workspace", enable_delete_file=True)

        read_result = tools.read_file("~/secret.txt")
        assert read_result.startswith("Error:")
        assert "top-secret" not in read_result

        assert tools.edit_file("~/secret.txt", _one("top-secret", "hacked")).startswith("Error:")
        assert secret.read_text() == "top-secret\n"

        assert tools.delete_file("~/secret.txt").startswith("Error")
        assert secret.exists()

        assert tools.ls("~").startswith("Error:")
        assert tools.ls("~/sub").startswith("Error:")
        assert str(nested_secret) not in tools.find_files("*.py", path="~/sub")
        assert str(nested_secret) not in tools.find_files("~/sub/*.py")
        assert "top-secret" not in tools.grep("top-secret", path="~/sub")
        assert "top-secret" not in tools.grep("top-secret", path="~/secret.txt")
        assert "top-secret" not in tools.grep("top-secret", glob="~/sub/*.py")

        tools.write_file("~/secret.txt", "confined\n")
        assert secret.read_text() == "top-secret\n"
        assert (base_dir / "~" / "secret.txt").read_text() == "confined\n"

    @pytest.mark.parametrize("file_access", ["workspace", "unrestricted"])
    def test_literal_tilde_filename_in_workspace_is_readable(
        self,
        tmp_path: Path,
        file_access: FileAccess,
    ) -> None:
        """A workspace filename like ~draft.md (not an OS user) does not fail with RuntimeError."""
        base_dir = tmp_path / "base"
        base_dir.mkdir()
        (base_dir / "~draft.md").write_text("draft body\n")

        tools = FilesystemTools(base_dir=str(base_dir), file_access=file_access)

        assert "draft body" in tools.read_file("~draft.md")


class TestDeleteFile:
    """delete_file is offered only on request and keeps the write path rules."""

    def test_delete_file_is_offered_only_when_enabled(self) -> None:
        """The toolkit offers delete_file only with enable_delete_file."""
        assert "delete_file" not in FilesystemTools().functions
        assert "delete_file" in FilesystemTools(enable_delete_file=True).functions

    def test_delete_file_removes_a_file_or_an_empty_directory(self, tmp_path: Path) -> None:
        """A file and an empty directory go; a directory with files stays."""
        (tmp_path / "note.txt").write_text("x")
        (tmp_path / "empty").mkdir()
        (tmp_path / "full").mkdir()
        (tmp_path / "full" / "kept.txt").write_text("x")
        tool = FilesystemTools(base_dir=str(tmp_path), enable_delete_file=True)

        assert tool.delete_file("note.txt") == "Deleted note.txt"
        assert tool.delete_file("empty") == "Deleted empty"
        assert tool.delete_file("full").startswith("Error removing file:")
        assert sorted(path.name for path in tmp_path.iterdir()) == ["full"]

    def test_delete_file_blocked_when_restricted(self, tmp_path: Path) -> None:
        """Workspace file access refuses to delete outside the workspace."""
        base_dir = tmp_path / "base"
        base_dir.mkdir()
        outside_file = tmp_path / "secret.txt"
        outside_file.write_text("secret\n")
        tool = FilesystemTools(base_dir=str(base_dir), enable_delete_file=True)

        assert "outside base_dir" in tool.delete_file(str(outside_file))
        assert outside_file.exists()

    def test_delete_file_allowed_when_unrestricted(self, tmp_path: Path) -> None:
        """Unrestricted file access deletes outside the workspace."""
        base_dir = tmp_path / "base"
        base_dir.mkdir()
        outside_file = tmp_path / "secret.txt"
        outside_file.write_text("secret\n")
        tool = FilesystemTools(base_dir=str(base_dir), file_access="unrestricted", enable_delete_file=True)

        assert tool.delete_file(str(outside_file)) == f"Deleted {outside_file}"
        assert not outside_file.exists()


class TestGitMetadataWrites:
    """Agent file tools must not author Git metadata that MindRoom later runs Git against."""

    _CONFIG = "knowledge/docs/.git/config"
    _ORIGINAL = "[core]\n\tbare = false\n"

    @pytest.fixture
    def git_config(self, tmp_path: Path) -> Path:
        """Create a linked knowledge checkout's Git config inside the workspace."""
        config_path = tmp_path / self._CONFIG
        config_path.parent.mkdir(parents=True)
        config_path.write_text(self._ORIGINAL)
        return config_path

    def test_delete_file_and_writes_refuse_git_metadata_but_reads_work(self, tmp_path: Path, git_config: Path) -> None:
        """write_file and delete_file refuse .git paths, whatever their spelling, but reads still work."""
        (tmp_path / "linked").symlink_to(git_config.parent, target_is_directory=True)
        tool = FilesystemTools(base_dir=str(tmp_path), enable_delete_file=True)

        for result in (
            tool.write_file("knowledge/other/.git", "gitdir: elsewhere\n"),
            tool.write_file("knowledge/other/.GIT/config", "[core]\n"),
            tool.delete_file(self._CONFIG),
            tool.delete_file("linked/config"),
        ):
            assert "Git metadata" in result

        assert git_config.read_text() == self._ORIGINAL
        assert not (tmp_path / "knowledge" / "other").exists()
        assert tool.read_file(self._CONFIG).endswith("bare = false")

    def test_unrestricted_coding_tools_still_refuse_git_metadata_writes(self, tmp_path: Path) -> None:
        """Unrestricted file access keeps the .git write block."""
        base = tmp_path / "ws"
        (base / ".git").mkdir(parents=True)
        tools = FilesystemTools(base_dir=str(base), file_access="unrestricted")
        assert "Git metadata" in tools.write_file(".git/config", "[core]")
        assert not (base / ".git" / "config").exists()

    def test_coding_tools_block_git_metadata_writes(self, tmp_path: Path, git_config: Path) -> None:
        """write_file and edit_file refuse .git paths."""
        (tmp_path / "linked").symlink_to(git_config.parent, target_is_directory=True)
        tools = FilesystemTools(base_dir=str(tmp_path))

        assert "Git metadata" in tools.write_file(self._CONFIG, "[core]\n")
        assert "Git metadata" in tools.write_file("linked/config", "[core]\n")
        assert "Git metadata" in tools.edit_file(self._CONFIG, _one("bare = false", "bare = true"))

        assert git_config.read_text() == self._ORIGINAL


class TestRegistration:
    """Tests for tool registration."""

    def test_filesystem_is_registered_and_its_other_names_are_not(self) -> None:
        """Only filesystem is in the registry; file and coding are config aliases of it."""
        registry = builtin_tool_registry()
        assert "filesystem" in registry
        assert "file" not in registry.entries
        assert "coding" not in registry.entries

    def test_restrict_to_base_dir_field_removed(self) -> None:
        """Path tools follow the agent file_access instead of a per-tool restriction field."""
        field_names = {field.name for field in builtin_tool_registry().entries["filesystem"].config_fields}
        assert "restrict_to_base_dir" not in field_names

    def test_filesystem_tool_factory(self) -> None:
        """Factory returns the FilesystemTools class."""
        from mindroom.tools.filesystem import filesystem_tools  # noqa: PLC0415

        cls = filesystem_tools()
        assert cls is FilesystemTools

    def test_get_tool_by_name_builds_filesystem_for_its_other_names(self, tmp_path: Path) -> None:
        """A caller that asks for file or coding gets the filesystem toolkit."""
        config_path = tmp_path / "config.yaml"
        config_path.write_text("models: {}\nagents: {}\n", encoding="utf-8")
        runtime_paths = resolve_primary_runtime_paths(config_path=config_path, storage_path=tmp_path / "storage")
        tools = builtin_tool_registry()
        for name in ("file", "coding"):
            assert isinstance(get_tool_by_name(name, runtime_paths, tools=tools, worker_target=None), FilesystemTools)

    def test_toolkit_has_six_methods(self) -> None:
        """Toolkit exposes exactly the 6 expected methods."""
        tools = FilesystemTools()
        func_names = set(tools.functions)
        expected = {"read_file", "edit_file", "write_file", "grep", "find_files", "ls"}
        assert expected == func_names
