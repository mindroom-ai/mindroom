"""The filesystem tools for LLM agents, which the ``file`` and ``coding`` tool names also select.

Line-numbered reads with pagination, search-and-replace edits (several per call) with fuzzy matching,
ripgrep-backed grep, gitignore-aware file discovery, and an opt-in delete.
"""

from __future__ import annotations

import bisect
import difflib
import fnmatch
import itertools
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import unicodedata
from contextlib import AbstractContextManager, closing, contextmanager
from dataclasses import dataclass, replace
from glob import has_magic
from pathlib import Path, PurePath
from typing import TYPE_CHECKING, Annotated, Any, cast
from weakref import WeakValueDictionary

from pydantic import BaseModel, ConfigDict, Field, SkipValidation, TypeAdapter, ValidationError

from mindroom.file_locks import wait_for_exclusive_lock
from mindroom.git_invocation import hardened_git_command, hardened_git_env
from mindroom.llm.media import named_mime_type
from mindroom.media_delivery import SUPPORTED_IMAGE_FORMATS
from mindroom.path_confinement import is_git_metadata_path
from mindroom.path_safety import (
    blocked_git_metadata_message,
    expanded_tilde_root,
    format_path_for_output,
    is_within_base_dir,
    read_resolved_file,
    remove_resolved_path,
    resolve_base_dir_path,
    resolve_tool_base_dir,
    spelled_output_path,
    split_search_pattern,
    write_resolved_file,
)
from mindroom.shared_directories.tool_roots import no_shared_directory_roots, shared_directory_aware
from mindroom.tool_system.authoring import Toolkit, tool

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable, Iterator

    from mindroom.config.models import FileAccess
    from mindroom.shared_directories.tool_roots import SharedDirectoryRoot
    from mindroom.tool_system.tool_function import ToolFunction

__all__ = ["FilesystemTools", "image_read_error"]

_MAX_LINES = 2000
_MAX_BYTES = 50 * 1024  # 50KB
_MAX_LINE_CHARS = 500  # Per-line truncation for grep output
_DEFAULT_GREP_LIMIT = 100
_GREP_TIMEOUT_SECONDS = 30.0
_CONFINED_COPY = "confined"
_DEFAULT_FIND_LIMIT = 1000
_DEFAULT_LS_LIMIT = 500
_MAX_HINT_CHARS = 200
_MAX_LISTED_RANGES = 10
_EDITS_SHAPE = 'Pass edits=[{"old_text": "...", "new_text": "..."}].'
_NO_CHANGES = "\nNo changes written."
# The default of edit_file's edits, so a call that leaves them out differs from one that sends null.
_OMITTED: Any = cast("Any", object())
_WORKER_LOCK_TIMEOUT_SECONDS = 10.0
_PRIMARY_LOCKS: WeakValueDictionary[Path, threading.Lock] = WeakValueDictionary()
_PRIMARY_LOCKS_GUARD = threading.Lock()
# The image types view_file shows, which are never text and which read_file names it for.
_VIEWABLE_IMAGE_TYPES = frozenset(f"image/{image_format.lower()}" for image_format in SUPPORTED_IMAGE_FORMATS)


def image_read_error(path: str) -> str | None:
    """Return what read_file answers for ``path`` it cannot decode, if it names an image view_file shows."""
    mime_type = named_mime_type(path)
    if mime_type not in _VIEWABLE_IMAGE_TYPES:
        return None
    return f"Error: {path} is an image ({mime_type}), not text."


@dataclass
class _TruncateResult:
    """Result of a truncation operation."""

    content: str
    was_truncated: bool
    total_lines: int


def _truncate_head(
    content: str,
    max_lines: int = _MAX_LINES,
    max_bytes: int = _MAX_BYTES,
) -> _TruncateResult:
    """Keep the first N lines / max_bytes of content."""
    lines = content.splitlines(keepends=True)
    total = len(lines)
    kept: list[str] = []
    byte_count = 0
    for line in lines:
        line_bytes = len(line.encode("utf-8", errors="replace"))
        if len(kept) >= max_lines or byte_count + line_bytes > max_bytes:
            break
        kept.append(line)
        byte_count += line_bytes
    result = "".join(kept)
    return _TruncateResult(
        content=result,
        was_truncated=len(kept) < total,
        total_lines=total,
    )


def _truncate_to_max_bytes(text: str, max_bytes: int) -> str:
    """Truncate text to a maximum encoded byte length."""
    encoded = text.encode("utf-8", errors="replace")
    if len(encoded) <= max_bytes:
        return text
    truncated = encoded[:max_bytes]
    return truncated.decode("utf-8", errors="ignore")


# ── Fuzzy matching helpers ──────────────────────────────────────────

# Smart quotes / dashes / special spaces -> ASCII equivalents
# Matches PI coding editor's normalization (edit.ts)
_NORMALIZE_MAP = str.maketrans(
    {
        # Quotes
        "\u2018": "'",  # left single curly
        "\u2019": "'",  # right single curly
        "\u201c": '"',  # left double curly
        "\u201d": '"',  # right double curly
        "\u201e": '"',  # double low-9
        "\u201f": '"',  # double high-reversed-9
        # Dashes
        "\u2010": "-",  # hyphen
        "\u2011": "-",  # non-breaking hyphen
        "\u2012": "-",  # figure dash
        "\u2013": "-",  # en dash
        "\u2014": "-",  # em dash
        "\u2015": "-",  # horizontal bar
        "\u2212": "-",  # minus sign
        # Special spaces
        "\u00a0": " ",  # non-breaking space
        "\u2002": " ",  # en space
        "\u2003": " ",  # em space
        "\u2004": " ",  # three-per-em space
        "\u2005": " ",  # four-per-em space
        "\u2006": " ",  # six-per-em space
        "\u2007": " ",  # figure space
        "\u2008": " ",  # punctuation space
        "\u2009": " ",  # thin space
        "\u200a": " ",  # hair space
        "\u202f": " ",  # narrow no-break space
        "\u205f": " ",  # medium mathematical space
        "\u3000": " ",  # ideographic space
        # BOM
        "\ufeff": "",
    },
)


def _normalize_for_fuzzy(text: str) -> str:
    """Normalize text for fuzzy matching.

    - Strip trailing whitespace per line
    - Normalize Unicode quotes/dashes/spaces to ASCII
    - Normalize NFC
    """
    text = unicodedata.normalize("NFC", text)
    text = text.translate(_NORMALIZE_MAP)
    normalized_lines: list[str] = []
    for line in text.splitlines(keepends=True):
        body, line_ending = _split_line_body_ending(line)
        normalized_lines.append(body.rstrip() + line_ending)
    return "".join(normalized_lines)


@dataclass
class _MatchResult:
    """Result of a fuzzy find operation."""

    start: int
    end: int
    was_fuzzy: bool


@dataclass
class _NormalizedLineMap:
    """Per-line normalized-to-original offset mapping for fuzzy matches."""

    norm_to_orig: list[int]
    norm_len: int


def _split_line_body_ending(line: str) -> tuple[str, str]:
    """Split a line into body and line ending, preserving CRLF."""
    if line.endswith("\r\n"):
        return line[:-2], "\r\n"
    if line.endswith(("\n", "\r")):
        return line[:-1], line[-1]
    return line, ""


def _normalize_prefix_map(text: str) -> tuple[str, list[int]]:
    """Return normalized text and a map from normalized offsets to original offsets.

    Fast path is O(n): when input is already NFC (common for source files), translation
    is applied per character and offsets are accumulated linearly.
    Slow path keeps the exact prefix-based behavior for non-NFC inputs.
    """
    if unicodedata.is_normalized("NFC", text):
        return _normalize_prefix_map_linear(text)
    return _normalize_prefix_map_slow(text)


def _normalize_prefix_map_linear(text: str) -> tuple[str, list[int]]:
    """Build normalized text and offset map in O(n) for NFC input."""
    normalized_parts: list[str] = []
    offset_map = [0]

    for i, ch in enumerate(text, 1):
        mapped = ch.translate(_NORMALIZE_MAP)
        if not mapped:
            continue
        normalized_parts.append(mapped)
        offset_map.extend([i] * len(mapped))

    return "".join(normalized_parts), offset_map


def _normalize_prefix_map_slow(text: str) -> tuple[str, list[int]]:
    """Exact prefix-based mapping for non-NFC input."""
    normalized = unicodedata.normalize("NFC", text).translate(_NORMALIZE_MAP)
    offset_map = [0] * (len(normalized) + 1)
    prev_len = 0

    for i in range(1, len(text) + 1):
        current_len = len(unicodedata.normalize("NFC", text[:i]).translate(_NORMALIZE_MAP))
        current_len = min(current_len, len(normalized))
        prev_len = min(prev_len, current_len)
        for offset in range(prev_len + 1, current_len + 1):
            offset_map[offset] = i
        offset_map[current_len] = i
        prev_len = current_len

    for offset in range(1, len(offset_map)):
        offset_map[offset] = max(offset_map[offset], offset_map[offset - 1])

    return normalized, offset_map


def _build_normalized_line_maps(orig_lines: list[str]) -> list[_NormalizedLineMap]:
    """Build per-line maps from normalized offsets to original offsets."""
    line_maps: list[_NormalizedLineMap] = []
    for line in orig_lines:
        body, line_ending = _split_line_body_ending(line)
        normalized_body_full, body_offset_map = _normalize_prefix_map(body)
        normalized_body = normalized_body_full.rstrip()
        normalized_body_len = len(normalized_body)

        norm_to_orig = body_offset_map[: normalized_body_len + 1]
        # Consume stripped trailing whitespace in fuzzy replacements.
        norm_to_orig[normalized_body_len] = len(body)
        for i in range(1, len(line_ending) + 1):
            norm_to_orig.append(len(body) + i)

        line_maps.append(
            _NormalizedLineMap(
                norm_to_orig=norm_to_orig,
                norm_len=normalized_body_len + len(line_ending),
            ),
        )
    return line_maps


def _find_all_matches(content: str, old_text: str) -> list[_MatchResult]:
    """Find all non-overlapping occurrences, trying exact match first then fuzzy.

    Unified function: both counting and locating use the same code path,
    preventing disagreements between separate count and find operations.
    """
    if not old_text:
        return []

    # Try exact matches first
    matches: list[_MatchResult] = []
    pos = 0
    while True:
        idx = content.find(old_text, pos)
        if idx == -1:
            break
        matches.append(_MatchResult(start=idx, end=idx + len(old_text), was_fuzzy=False))
        pos = idx + len(old_text)
    if matches:
        return matches

    # Fuzzy: normalize both sides and find in normalized space
    norm_content = _normalize_for_fuzzy(content)
    norm_old = _normalize_for_fuzzy(old_text)
    if not norm_old or not norm_old.strip():
        return []

    orig_lines = content.splitlines(keepends=True)
    norm_lines = norm_content.splitlines(keepends=True)
    orig_offsets = _cumulative_offsets(orig_lines)
    norm_offsets = _cumulative_offsets(norm_lines)
    line_maps = _build_normalized_line_maps(orig_lines)

    pos = 0
    while True:
        idx = norm_content.find(norm_old, pos)
        if idx == -1:
            break
        norm_end = idx + len(norm_old)
        orig_start = _norm_to_orig_offset(idx, norm_offsets, orig_offsets, line_maps, len(content))
        orig_end = _norm_to_orig_offset(norm_end, norm_offsets, orig_offsets, line_maps, len(content), end=True)
        matches.append(
            _MatchResult(
                start=orig_start,
                end=orig_end,
                was_fuzzy=True,
            ),
        )
        pos = norm_end

    return matches


def _cumulative_offsets(lines: list[str]) -> list[int]:
    """Return cumulative character offsets for line boundaries."""
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    return offsets


def _norm_to_orig_offset(
    norm_offset: int,
    norm_offsets: list[int],
    orig_offsets: list[int],
    line_maps: list[_NormalizedLineMap],
    content_len: int,
    *,
    end: bool = False,
) -> int:
    """Map a character offset in normalized text to the original text; an ``end`` at a line boundary stays there.

    Uses line boundaries and per-line maps that account for NFC normalization,
    quote/dash translation, BOM removal, and trailing-whitespace stripping.
    """
    if not line_maps:
        return 0

    line_idx = bisect.bisect_right(norm_offsets, norm_offset) - 1
    line_idx = max(0, min(line_idx, len(line_maps) - 1))

    char_in_norm_line = norm_offset - norm_offsets[line_idx]
    if end and char_in_norm_line <= 0:
        # An exclusive end at a line boundary must not take the stripped whitespace of the line it starts.
        return orig_offsets[line_idx]
    line_map = line_maps[line_idx]
    char_in_norm_line = max(0, min(char_in_norm_line, line_map.norm_len))
    orig_in_line = line_map.norm_to_orig[char_in_norm_line]

    return min(orig_offsets[line_idx] + orig_in_line, content_len)


def _model_facing_schema(schema: dict[str, Any]) -> None:
    """Drop the titles and class docstring pydantic adds, which the model does not need."""
    schema.pop("description", None)
    for node in (schema, *schema["properties"].values()):
        node.pop("title", None)


class _Edit(BaseModel):
    """One replacement of edit_file."""

    model_config = ConfigDict(extra="forbid", json_schema_extra=_model_facing_schema)

    old_text: str = Field(description="Text to replace, copied exactly from the file.")
    new_text: str = Field(description="Replacement text.")
    replace_all: bool = Field(default=False, description="Replace every match, not just one.")


# edit_file validates its edits itself, so a malformed call gets one short line rather than pydantic's report.
_Edits = Annotated[list[_Edit], SkipValidation]
_EDITS = TypeAdapter(list[_Edit])


@contextmanager
def _primary_file_lock(resolved: Path) -> Iterator[None]:
    """Serialize the primary's writers of one resolved path in memory, never taking a lock worker code could hold."""
    with _PRIMARY_LOCKS_GUARD:
        # The local reference keeps the weakly held lock alive while this call waits on or holds it.
        lock = _PRIMARY_LOCKS.setdefault(resolved, threading.Lock())
    with lock:
        yield


@contextmanager
def _directory_lock(resolved: Path) -> Iterator[None]:
    """In a sandbox request, hold an exclusive lock on the nearest existing directory of ``resolved``.

    Each call opens its own descriptor, so separate requests wait for each other, then fail before any read or write.
    """
    directory = resolved.parent
    while not directory.is_dir():
        directory = directory.parent
    try:
        descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    except PermissionError:
        # A directory the caller may enter but not read holds no lock; such a call runs unlocked, as before.
        yield
        return
    try:
        if not wait_for_exclusive_lock(descriptor, timeout_seconds=_WORKER_LOCK_TIMEOUT_SECONDS):
            msg = f"another call is editing files in {directory}; try again"
            raise TimeoutError(msg)
        yield
    finally:
        os.close(descriptor)


def _line_ranges(text: str, spans: list[tuple[int, int]]) -> str:
    """Name the lines of ``text`` the ordered ``spans`` cover, as read_file numbers them, merged and capped."""
    lines = text.splitlines(keepends=True)
    offsets = _cumulative_offsets(lines)
    open_last_line = bool(lines) and lines[-1].splitlines() == [lines[-1]]

    def line_at(offset: int) -> int | None:
        line = bisect.bisect_right(offsets, offset)
        return line if line < len(offsets) else (len(lines) if open_last_line else None)

    merged: list[list[int | None]] = []
    for start, end in spans:
        first, last = line_at(start), line_at(max(start, end - 1))
        previous = merged[-1][1] if merged else None
        if first is not None and previous is not None and first <= previous + 1:
            merged[-1][1] = max(previous, last or first)
        elif first is not None or merged[-1:] != [[None, None]]:
            merged.append([first, last])
    words = [
        "end of file" if first is None else str(first) if first == last else f"{first}-{last}"
        for first, last in merged[:_MAX_LISTED_RANGES]
    ]
    if len(merged) > _MAX_LISTED_RANGES:
        words.append(f"and {len(merged) - _MAX_LISTED_RANGES} more")
    label = "" if words == ["end of file"] else "line " if len(words) == 1 and words[0].isdigit() else "lines "
    return label + ", ".join(words)


def _not_found_hint(content: str, edit: _Edit) -> str:
    """Name the lines most like old_text's first non-blank line."""
    first = next((line.strip() for line in edit.old_text.splitlines() if line.strip()), "")
    lines = content.splitlines()
    stripped = [line.strip() for line in lines]
    close = difflib.get_close_matches(first, list(dict.fromkeys(stripped)), n=3, cutoff=0.6) if first else []
    cut = _MAX_HINT_CHARS if len(close) == 1 else _MAX_HINT_CHARS // 2
    hits = [f"{index + 1}: {lines[index].rstrip()[:cut]}" for index in sorted(map(stripped.index, close))]
    return f"\nClosest lines: {' | '.join(hits)}" if len(hits) > 1 else f"\nClosest line {hits[0]}" if hits else ""


def _edits_argument(edits: object, legacy: dict[str, object]) -> list[_Edit] | str:
    """Return the edits a call asked for, a call in the old flat shape as one edit, or why not."""
    if isinstance(edits, str) and edits.strip():
        try:
            edits = json.loads(edits)
        except (ValueError, RecursionError):
            return (
                "edits must be a JSON array, but it arrived as a string that is not valid JSON "
                f"(it starts {edits[:30]!r}). Send edits as an array: {_EDITS_SHAPE.removeprefix('Pass ')}"
            )
    if legacy:
        # Calls written for the old flat shape send one old_text and new_text, which the schema no longer shows.
        if edits is not _OMITTED or set(legacy) != {"old_text", "new_text"}:
            return f"edit_file takes path and edits, not {', '.join(sorted(legacy))}. {_EDITS_SHAPE}"
        edits = [legacy]
    if not edits or edits is _OMITTED:
        return f"edits is empty. {_EDITS_SHAPE}"
    try:
        return _EDITS.validate_python(edits)
    except ValidationError as e:
        error = e.errors()[0]
        where = "".join(f"[{part}]" if isinstance(part, int) else f".{part}" for part in error["loc"])
        return f"edits{where}: {error['msg']}. {_EDITS_SHAPE}"


def _matched_spans(content: str, edits: list[_Edit]) -> list[tuple[_MatchResult, int]] | str:
    """Match every edit against ``content`` and return its spans in file order, each with its edit's index, or why not."""
    many = len(edits) > 1
    spans: list[tuple[_MatchResult, int]] = []
    for index, edit in enumerate(edits):
        who = f"edits[{index}]" if many else "old_text"
        if not edit.old_text:
            return f"{f'edits[{index}].' if many else ''}old_text is empty."
        matches = _find_all_matches(content, edit.old_text)
        if not matches:
            return f"{who} not found in the file.{_not_found_hint(content, edit)}"
        if len(matches) > 1 and not edit.replace_all:
            lines = _line_ranges(content, [(match.start, match.end) for match in matches])
            return (
                f"{who} matches {len(matches)} places ({lines}). "
                "Add nearby lines to old_text to pick one, or set replace_all."
            )
        spans.extend((match, index) for match in matches)
    spans.sort(key=lambda span: span[0].start)
    for (first, first_index), (second, second_index) in itertools.pairwise(spans):
        if second.start < first.end:
            low, high = sorted((first_index, second_index))
            covers = " (a replace_all edit replaces every match of its old_text)" * (
                edits[low].replace_all or edits[high].replace_all
            )
            return (
                f"edits[{low}] and edits[{high}] overlap at {_line_ranges(content, [(second.start, min(first.end, second.end))])}{covers}. "
                "Merge them into one edit, or make old_text more specific."
            )
    return spans


def _apply_edits(content: str, edits: list[_Edit]) -> tuple[str, int, str] | str:
    """Apply every edit to ``content`` as it is, returning the new content, its replacements and their lines, or why not.

    A match from byte zero of a file with a byte order mark takes the mark, and its replacement keeps it, once; any
    other U+FEFF is text. A file whose every line ends in CRLF is edited with LF endings, which the edits may use
    either way, and gets its CRLF back, unless an edit holds a lone CR; any other file is edited as it is.
    """
    bom = "\ufeff" if content.startswith("\ufeff") else ""
    pieces = [content, *(edit.old_text for edit in edits), *(edit.new_text for edit in edits)]
    crlf = content.count("\n") == content.count("\r\n") > 0 and all(p.count("\r") == p.count("\r\n") for p in pieces)
    text = content.replace("\r\n", "\n") if crlf else content
    for edit in edits:
        if crlf:
            edit.old_text, edit.new_text = edit.old_text.replace("\r\n", "\n"), edit.new_text.replace("\r\n", "\n")
    spans = _matched_spans(text, edits)
    if isinstance(spans, str):
        return spans
    parts: list[str] = []
    landed: list[tuple[int, int]] = []
    position = shift = 0
    for match, index in spans:
        new_text = edits[index].new_text
        if bom and match.start == 0:
            new_text = bom + new_text.removeprefix(bom)
        parts += [text[position : match.start], new_text]
        if new_text != text[match.start : match.end]:
            landed.append((match.start + shift, match.start + shift + len(new_text)))
        shift += len(new_text) - (match.end - match.start)
        position = match.end
    parts.append(text[position:])
    edited = "".join(parts)
    new_content = edited.replace("\n", "\r\n") if crlf else edited
    if new_content == content:
        return "the edits leave the file identical to what it was; new_text must differ from the text it replaces."

    report = _line_ranges(edited, landed)
    fuzzy = [f"edits[{index}]" for index in sorted({index for match, index in spans if match.was_fuzzy})]
    if fuzzy:
        report += f" ({', '.join(fuzzy) + ' ' if len(edits) > 1 else ''}matched after normalizing whitespace/quotes)"
    return new_content, len(spans), report


def _edit_resolved(base_dir: Path, resolved: Path, path: str, edits: list[_Edit]) -> str:
    """Apply ``edits`` to the file at ``resolved``, which the caller holds locked, and return the result or the error."""
    raw = _read_resolved(base_dir, resolved, path)
    if isinstance(raw, str):
        return raw + _NO_CHANGES
    applied = _apply_edits(raw.decode("utf-8", errors="replace"), edits)
    if isinstance(applied, str):
        return f"Error: {applied}{_NO_CHANGES}"
    new_content, replacements, report = applied
    try:
        write_resolved_file(base_dir, resolved, new_content.encode("utf-8"))
    except OSError as e:
        return f"Error writing file: {e}"
    counted = f" ({replacements} replacements)" if replacements > len(edits) else ""
    return f"Applied {len(edits)} edit{'s' if len(edits) > 1 else ''}{counted} to {path}: {report}."


def _is_git_repo(base_dir: Path) -> bool:
    """Check whether base_dir is inside a git working tree."""
    current = base_dir.resolve()
    return any((parent / ".git").exists() for parent in (current, *current.parents))


def _gitignored_paths(paths: list[Path], base_dir: Path, *, no_index: bool = False) -> set[Path]:
    """Return the subset of paths ignored by git using a single batched call."""
    if not paths or not _is_git_repo(base_dir):
        return set()

    base_resolved = base_dir.resolve()
    path_map: dict[str, list[Path]] = {}
    for candidate in paths:
        resolved = candidate.resolve()
        try:
            rel = resolved.relative_to(base_resolved)
            # "." would let patterns like "build/*" match the directory itself instead of its entries.
            token = str(resolved) if rel == Path() else str(rel)
        except ValueError:
            token = str(candidate)
        path_map.setdefault(token, []).append(candidate)

    payload = "\0".join(path_map.keys()) + "\0"
    args = ["check-ignore", "--stdin", "-z", *(["--no-index"] if no_index else [])]
    try:
        result = subprocess.run(
            hardened_git_command(args),
            check=False,
            cwd=str(base_dir),
            env=hardened_git_env(),
            input=payload.encode("utf-8"),
            capture_output=True,
            timeout=5,
        )
    except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
        return set()

    if result.returncode not in (0, 1):
        return set()

    ignored: set[Path] = set()
    for token in result.stdout.decode("utf-8", errors="replace").split("\0"):
        if not token:
            continue
        ignored.update(path_map.get(token, []))
    return ignored


def _format_read_output(content: str, offset: int | None, limit: int | None) -> str:
    """Format file content with line numbers and pagination hints."""
    all_lines = content.splitlines()
    total_lines = len(all_lines)

    if offset is not None and offset < 1:
        return "Error: offset must be >= 1."
    if limit is not None and limit < 1:
        return "Error: limit must be >= 1."

    start = offset or 1
    if total_lines == 0:
        if start > 1:
            return f"Error: offset {start} exceeds file length (0 lines)."
        return ""
    if start > total_lines:
        return f"Error: offset {start} exceeds file length ({total_lines} lines)."

    max_lines = limit if limit is not None else _MAX_LINES
    end = min(start + max_lines - 1, total_lines)
    selected = all_lines[start - 1 : end]

    selected, end = _apply_byte_limit(selected, start, end)

    width = len(str(start + len(selected) - 1))
    numbered = "\n".join(f"{start + i:>{width}}| {line}" for i, line in enumerate(selected))
    return numbered + _pagination_hint(start, end, total_lines)


def _apply_byte_limit(selected: list[str], start: int, end: int) -> tuple[list[str], int]:
    """Re-truncate selected lines if they exceed the max byte limit."""
    selected_text = "\n".join(selected)
    if len(selected_text.encode("utf-8", errors="replace")) <= _MAX_BYTES:
        return selected, end

    trunc = _truncate_head(selected_text, max_lines=len(selected), max_bytes=_MAX_BYTES)
    selected = trunc.content.splitlines()
    if not selected and selected_text:
        partial = _truncate_to_max_bytes(selected_text, _MAX_BYTES).rstrip("\n")
        selected = [f"{partial} [truncated]"]
    return selected, start + len(selected) - 1


def _pagination_hint(start: int, end: int, total: int) -> str:
    """Build a pagination hint suffix for truncated file reads."""
    if end < total:
        return f"\n\n[Showing lines {start}-{end} of {total}. Use offset={end + 1} to continue.]"
    if start > 1:
        return f"\n\n[Showing lines {start}-{end} of {total}.]"
    return ""


def _search_result_path(path: str) -> str:
    """Keep relative paths distinct from the error prefixes reserved by filesystem calls."""
    return f"./{path}" if path.startswith(("Error: ", "Error ")) else path


def _list_directory(target: Path, limit: int, *, escape_leading_tilde: bool = False) -> str:
    """List directory contents with directory indicators."""
    entries: list[str] = []
    try:
        for item in sorted(target.iterdir(), key=lambda p: p.name.lower()):
            if (spelled := spelled_output_path(item)) is not None:
                name = spelled
            elif escape_leading_tilde and item.name.startswith("~"):
                name = f"./{item.name}"
            else:
                name = item.name
            entries.append(_search_result_path(name) + ("/" if item.is_dir() else ""))
            if len(entries) > limit:
                break
    except OSError as e:
        return f"Error listing directory: {e}"

    if not entries:
        return "Directory is empty."

    was_limited = len(entries) > limit
    if was_limited:
        entries = entries[:limit]

    result = "\n".join(entries)
    if was_limited:
        result += f"\n\n[Listing limited to {limit} entries.]"
    return result


def _format_find_results(
    matched: Iterable[Path],
    base_dir: Path,
    pattern: str,
    limit: int,
    *,
    escape_leading_tilde: bool = False,
) -> str:
    """Format matched file paths with limit enforcement and truncation notice."""
    matches = [
        _search_result_path(format_path_for_output(candidate, base_dir, escape_leading_tilde=escape_leading_tilde))
        for candidate in itertools.islice(matched, limit + 1)
    ]
    if not matches:
        return f"No files matching '{pattern}' found."
    if len(matches) > limit:
        return "\n".join(matches[:limit]) + f"\n\n[Results limited to {limit}. Narrow the pattern to see more.]"
    return "\n".join(matches)


def _split_ripgrep_find_pattern(search_path: Path, pattern: str) -> tuple[Path, tuple[str, ...]] | None:
    """Split ``literal/**/<rest>`` into ``(effective_root, rest)``, or ``None`` for Python glob."""
    if not search_path.is_dir() or not pattern or "\x00" in pattern or pattern.endswith(("/", os.sep)):
        return None
    parts = Path(pattern).parts
    if not parts or ".." in parts:
        return None
    first_magic = next((i for i, part in enumerate(parts) if has_magic(part)), len(parts))
    rest = parts[first_magic:]
    return (search_path.joinpath(*parts[:first_magic]), rest) if rest and rest[0] == "**" else None


def _run_ripgrep_files(rg_binary: str, root: Path) -> bytes | str | None:
    """Run ``rg --files --null`` in ``root``; return raw stdout, a timeout error, or ``None`` to fall back."""
    args = [str(Path(rg_binary).resolve()), "--no-config", "--no-ignore-dot", "--no-ignore-global", "--files", "--null"]
    try:
        proc = subprocess.run(args, cwd=root, check=False, capture_output=True, timeout=_GREP_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        return f"Error: find_files timed out after {_GREP_TIMEOUT_SECONDS:g} seconds."
    except OSError:
        return None
    return b"" if proc.returncode == 1 else (proc.stdout if proc.returncode in (0, 2) else None)


def _parts_match(parts: tuple[str, ...], pattern_parts: tuple[str, ...]) -> bool:
    """Match path components against glob components, with ``**`` matching zero or more components."""
    p_idx = g_idx = 0
    star_g = star_p = -1
    while p_idx < len(parts):
        if g_idx < len(pattern_parts) and pattern_parts[g_idx] == "**":
            star_g, star_p = g_idx, p_idx
            g_idx += 1
        elif g_idx < len(pattern_parts) and fnmatch.fnmatch(parts[p_idx], pattern_parts[g_idx]):
            p_idx += 1
            g_idx += 1
        elif star_g != -1:
            star_p += 1
            p_idx, g_idx = star_p, star_g + 1
        else:
            return False
    return g_idx == len(pattern_parts)


def _match_ripgrep_files(stdout: bytes, effective_root: Path, rest: tuple[str, ...]) -> list[Path]:
    """Filter NUL-delimited relative paths from ripgrep component-by-component."""
    matched: list[Path] = []
    for raw_entry in stdout.split(b"\0"):
        if not raw_entry:
            continue
        rel_path = PurePath(os.fsdecode(raw_entry))
        # startswith(".") excludes dotfiles, dot-directories (e.g. !.env.example), and "..".
        if not rel_path.parts or rel_path.is_absolute() or any(part.startswith(".") for part in rel_path.parts):
            continue
        if _parts_match(rel_path.parts, rest):
            matched.append(effective_root / rel_path)
    matched.sort()
    return matched


def _find_files_ripgrep(
    search_path: Path,
    base_dir: Path,
    filter_root: Path,
    pattern: str,
    limit: int,
    *,
    escape_leading_tilde: bool = False,
) -> str | None:
    """Walk ``literal/**/<rest>`` matches with ripgrep, or return ``None`` to fall back to Python.

    Uses ripgrep's ``grep``-aligned traversal: skips symlinks during descent and applies ``.gitignore``
    rules without consulting the git index.
    """
    rg_binary = shutil.which("rg")
    split = None if rg_binary is None else _split_ripgrep_find_pattern(search_path, pattern)
    if rg_binary is None or split is None:
        return None
    effective_root, rest = split
    no_matches = f"No files matching '{pattern}' found."
    if (
        not effective_root.is_dir()
        or not is_within_base_dir(effective_root, filter_root)
        or (
            not (effective_root / ".git").exists()
            and _gitignored_paths([effective_root], effective_root, no_index=True)
        )
    ):
        return no_matches
    raw = _run_ripgrep_files(rg_binary, effective_root)
    if raw is None or isinstance(raw, str):
        return raw
    if not is_within_base_dir(effective_root, filter_root):
        return no_matches
    return _format_find_results(
        _match_ripgrep_files(raw, effective_root, rest),
        base_dir,
        pattern,
        limit,
        escape_leading_tilde=escape_leading_tilde,
    )


def _find_files_python(
    search_path: Path,
    base_dir: Path,
    filter_root: Path,
    pattern: str,
    limit: int,
    *,
    escape_leading_tilde: bool = False,
) -> str:
    """Glob for files in Python, filter hidden and gitignored entries, and format results."""
    try:
        candidates = [p for p in sorted(set(search_path.glob(pattern))) if p.is_file()]
    except (NotImplementedError, ValueError) as e:
        return f"Error: Invalid glob pattern '{pattern}': {e}"
    # A dot directory named in `path` or in the pattern's literal prefix was asked for, so only dot paths below it hide.
    parts = Path(pattern).parts
    named = parts[: next((index for index, part in enumerate(parts) if has_magic(part)), len(parts))]
    filtered = _filter_hidden_and_ignored(candidates, filter_root, search_path.joinpath(*named))
    return _format_find_results(
        filtered,
        base_dir,
        pattern,
        limit,
        escape_leading_tilde=escape_leading_tilde,
    )


def _find_files_in(
    search_path: Path,
    base_dir: Path,
    pattern: str,
    limit: int,
    restrict_to_base_dir: bool = True,
) -> str:
    """Find files via ripgrep for ``literal/**/<rest>`` globs, falling back to Python ``Path.glob``."""
    if glob_error := _validate_glob_pattern(pattern):
        return glob_error
    filter_root = base_dir if restrict_to_base_dir else search_path
    escape_leading_tilde = not restrict_to_base_dir
    if (
        rg_result := _find_files_ripgrep(
            search_path,
            base_dir,
            filter_root,
            pattern,
            limit,
            escape_leading_tilde=escape_leading_tilde,
        )
    ) is not None:
        return rg_result
    return _find_files_python(
        search_path,
        base_dir,
        filter_root,
        pattern,
        limit,
        escape_leading_tilde=escape_leading_tilde,
    )


def _read_resolved(base_dir: Path, resolved: Path, path: str) -> bytes | str:
    """Read the resolved file ``path`` names, or return the error."""
    if not resolved.exists():
        return f"Error: File not found: {path}"
    if not resolved.is_file():
        return f"Error: Not a file: {path}"
    try:
        return read_resolved_file(base_dir, resolved)
    except (OSError, ValueError) as e:
        return f"Error reading file: {e}"


class FilesystemTools(Toolkit):
    """Read, edit, write, search, list, and optionally delete files, with pagination hints and fuzzy edits."""

    offer_background_after = False
    offer_output_path = False

    def __init__(
        self,
        base_dir: str | None = None,
        file_access: FileAccess = "workspace",
        shared_directory_roots: Callable[[], tuple[SharedDirectoryRoot, ...]] = no_shared_directory_roots,
        *,
        in_sandbox_request: bool = False,
        enable_delete_file: bool = False,
    ) -> None:
        self.base_dir = resolve_tool_base_dir(base_dir)
        # Without a workspace the base dir is only the process working directory, which workspace access refuses.
        self.has_workspace = bool(base_dir)
        self.restrict_to_base_dir = file_access == "workspace"
        self.shared_directory_roots = shared_directory_roots
        self.in_sandbox_request = in_sandbox_request
        functions = [self.read_file, self.edit_file, self.write_file, self.grep, self.find_files, self.ls]
        super().__init__(name="filesystem", tools=[*functions, *([self.delete_file] if enable_delete_file else [])])

    def offered_function(self, function: ToolFunction) -> ToolFunction:
        """Keep wait budgets and output redirection on search tools whose results can be slow or large."""
        if function.name in {"grep", "find_files"}:
            return replace(function, offer_background_after=True, offer_output_path=True)
        return function

    def _file_lock(self, resolved: Path) -> AbstractContextManager[None]:
        return _directory_lock(resolved) if self.in_sandbox_request else _primary_file_lock(resolved)

    @tool(read_only=True)
    @shared_directory_aware("path", writes=False)
    def read_file(
        self,
        path: str,
        offset: int | None = None,
        limit: int | None = None,
    ) -> str:
        """Read a file with line numbers. Large files are automatically truncated with pagination hints.

        Args:
            path: File path (relative to working directory or absolute).
            offset: Starting line number (1-based). Use this to paginate through large files.
            limit: Maximum number of lines to return. Defaults to 2000.

        Returns:
            Line-numbered file content with pagination hints if truncated.

        """
        try:
            resolved = resolve_base_dir_path(self.base_dir, path, self.restrict_to_base_dir)
        except ValueError as e:
            return f"Error: {e}"
        raw = _read_resolved(self.base_dir, resolved, path)
        if isinstance(raw, str):
            return raw
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            if image_error := image_read_error(path):
                return image_error
            text = raw.decode("utf-8", errors="replace")
        return _format_read_output(text, offset, limit)

    @tool
    @shared_directory_aware("path", writes=True)
    def edit_file(
        self,
        path: str,
        edits: _Edits = _OMITTED,
        **legacy: object,
    ) -> str:
        """Replace exact text in one file. Read it first.

        Copy each old_text from the current file; edits match the original, not each other's results.
        Without replace_all, old_text must match one place. Whitespace/quote differences are tolerated.
        Edits must not overlap, and a replace_all edit already covers every match; merge nearby ones.
        If one fails, nothing is written.

        Args:
            path: File path, relative to working directory or absolute.
            edits: Non-empty list of replacements.
            **legacy: The old flat shape's old_text and new_text, taken as one edit.

        Returns:
            The lines each edit changed, or an error.

        """
        parsed = _edits_argument(edits, legacy)
        if isinstance(parsed, str):
            return f"Error: {parsed}{_NO_CHANGES}"
        try:
            resolved = resolve_base_dir_path(self.base_dir, path, self.restrict_to_base_dir)
        except ValueError as e:
            return f"Error: {e}{_NO_CHANGES}"
        if is_git_metadata_path(resolved):
            return blocked_git_metadata_message("writing file", path)
        try:
            with self._file_lock(resolved):
                return _edit_resolved(self.base_dir, resolved, path, parsed)
        except OSError as e:
            return f"Error: {e}{_NO_CHANGES}"

    @tool
    @shared_directory_aware("path", writes=True)
    def write_file(self, path: str, content: str) -> str:
        """Write content to a file, creating parent directories if needed.

        Args:
            path: File path (relative to working directory or absolute).
            content: The full file content to write.

        Returns:
            Confirmation with byte count written.

        """
        try:
            resolved = resolve_base_dir_path(self.base_dir, path, self.restrict_to_base_dir)
        except ValueError as e:
            return f"Error: {e}"
        if is_git_metadata_path(resolved):
            return blocked_git_metadata_message("writing file", path)

        try:
            with self._file_lock(resolved):
                write_resolved_file(self.base_dir, resolved, content.encode("utf-8"))
        except OSError as e:
            return f"Error writing file: {e}"

        byte_count = len(content.encode("utf-8"))
        lines = content.count("\n") + (1 if content and not content.endswith("\n") else 0)
        return f"Wrote {byte_count} bytes ({lines} lines) to {path}"

    @shared_directory_aware("path", writes=True)
    def delete_file(self, path: str) -> str:
        """Delete a file or an empty directory.

        Args:
            path: File or directory path (relative to working directory or absolute).

        """
        try:
            resolved = resolve_base_dir_path(self.base_dir, path, self.restrict_to_base_dir)
        except ValueError as e:
            return f"Error: {e}"
        if is_git_metadata_path(resolved):
            return blocked_git_metadata_message("removing file", path)
        try:
            with self._file_lock(resolved):
                remove_resolved_path(self.base_dir, resolved)
        except (OSError, ValueError) as e:
            return f"Error removing file: {e}"
        return f"Deleted {path}"

    @tool(read_only=True)
    @shared_directory_aware("path", writes=False)
    def grep(
        self,
        pattern: str,
        path: str | None = None,
        glob: str | None = None,
        ignore_case: bool = False,
        literal: bool = False,
        context: int = 0,
        limit: int = _DEFAULT_GREP_LIMIT,
    ) -> str:
        """Search file contents for a pattern.

        Args:
            pattern: Regex pattern (or literal string if literal=True) to search for.
            path: Directory or file to search in. Defaults to working directory.
            glob: File glob pattern to filter (e.g., "*.py", "*.ts").
            ignore_case: Whether to ignore case in matching.
            literal: Treat pattern as a literal string instead of regex.
            context: Number of context lines before and after each match.
            limit: Maximum number of matches to return. Defaults to 100.

        Returns:
            Matching lines with file paths and line numbers.
            During recursive search, hidden files/directories and gitignored
            files are automatically excluded. Explicit path targets are not
            filtered.

        """
        try:
            search_path = resolve_base_dir_path(self.base_dir, path or ".", self.restrict_to_base_dir)
        except ValueError as e:
            return f"Error: {e}"
        effective_glob = glob
        missing_expanded_root = False
        if not self.restrict_to_base_dir and glob is not None:
            normalized_path, normalized_glob = split_search_pattern(search_path, glob)
            if normalized_path.exists():
                search_path = normalized_path
                effective_glob = normalized_glob
            elif expanded_tilde_root(glob) is not None:
                effective_glob = normalized_glob
                missing_expanded_root = True

        validation_error = _validate_grep_request(search_path, path, effective_glob, limit, context)
        if validation_error:
            return validation_error
        if missing_expanded_root:
            return "No matches found."

        search = (pattern, search_path, self.base_dir, effective_glob, ignore_case, literal, context, limit)
        rg_result = _run_ripgrep(*search, self.restrict_to_base_dir)
        if rg_result is None:
            return _python_grep_fallback(*search, self.restrict_to_base_dir)
        return rg_result

    @tool(read_only=True)
    @shared_directory_aware("path", writes=False)
    def find_files(
        self,
        pattern: str,
        path: str | None = None,
        limit: int = _DEFAULT_FIND_LIMIT,
    ) -> str:
        """Find files matching a glob pattern.

        Args:
            pattern: Glob pattern (e.g., "*.py", "**/*.ts", "src/**/*.jsx").
            path: Directory to search in. Defaults to working directory.
            limit: Maximum number of results. Defaults to 1000.

        Returns:
            List of matching file paths, one per line.
            Hidden files/directories below the searched directory and gitignored
            files are automatically excluded from results; a hidden directory
            named in path or in the pattern's leading directories is searched.

        """
        try:
            search_path = resolve_base_dir_path(self.base_dir, path or ".", self.restrict_to_base_dir)
        except ValueError as e:
            return f"Error: {e}"
        search_pattern = pattern
        missing_expanded_root = False
        if not self.restrict_to_base_dir:
            normalized_path, normalized_pattern = split_search_pattern(search_path, pattern)
            if normalized_path.exists():
                search_path = normalized_path
                search_pattern = normalized_pattern
            elif expanded_tilde_root(pattern) is not None:
                search_pattern = normalized_pattern
                missing_expanded_root = True

        if not search_path.exists():
            return f"Error: Path not found: {path or '.'}"
        if limit < 1:
            return "Error: limit must be >= 1."
        if missing_expanded_root:
            if glob_error := _validate_glob_pattern(search_pattern):
                return glob_error
            return f"No files matching '{pattern}' found."

        return _find_files_in(
            search_path,
            self.base_dir,
            search_pattern,
            limit,
            restrict_to_base_dir=self.restrict_to_base_dir,
        )

    @tool(read_only=True)
    @shared_directory_aware("path", writes=False)
    def ls(self, path: str | None = None, limit: int = _DEFAULT_LS_LIMIT) -> str:
        """List directory contents with directory indicators.

        Args:
            path: Directory to list. Defaults to working directory.
            limit: Maximum number of entries. Defaults to 500.

        Returns:
            Sorted directory listing with '/' suffix on directories.
            Dotfiles are intentionally included.

        """
        try:
            target = resolve_base_dir_path(self.base_dir, path or ".", self.restrict_to_base_dir)
        except ValueError as e:
            return f"Error: {e}"

        if not target.exists():
            return f"Error: Path not found: {path or '.'}"
        if not target.is_dir():
            return f"Error: Not a directory: {path}"
        if limit < 1:
            return "Error: limit must be >= 1."

        return _list_directory(
            target,
            limit,
            escape_leading_tilde=not self.restrict_to_base_dir and target == self.base_dir,
        )


# ── Grep helpers ────────────────────────────────────────────────────


def _truncate_line(line: str, max_chars: int = _MAX_LINE_CHARS) -> str:
    """Truncate a single line if it exceeds max_chars."""
    if len(line) <= max_chars:
        return line
    return line[:max_chars] + " [truncated]"


@dataclass
class _RgEvent:
    """Parsed ripgrep JSON event."""

    event_type: str
    path_text: str
    line_text: str
    line_number: int


def _parse_rg_event(raw: str) -> _RgEvent | None:
    """Parse a single ripgrep JSON event line. Returns None for non-match/context events."""
    try:
        event = json.loads(raw)
    except json.JSONDecodeError:
        return None

    event_type = event.get("type")
    if event_type not in {"match", "context"}:
        return None

    data = event.get("data")
    if not isinstance(data, dict):
        return None
    path_data = data.get("path")
    lines_data = data.get("lines")
    line_number = data.get("line_number")
    if not isinstance(path_data, dict) or not isinstance(lines_data, dict) or not isinstance(line_number, int):
        return None
    path_text = path_data.get("text")
    line_text = lines_data.get("text")
    if not isinstance(path_text, str) or not isinstance(line_text, str):
        return None

    return _RgEvent(event_type=event_type, path_text=path_text, line_text=line_text, line_number=line_number)


def _rg_candidates(args: list[str], expired: threading.Event) -> Generator[Path]:
    """Yield the files a ``--files-with-matches --null`` ripgrep names, as it finds them, until the deadline.

    Closing it stops ripgrep, so no more of its output is ever held than one chunk of names.
    """
    with (
        tempfile.TemporaryFile() as errors,
        subprocess.Popen(args, stdout=subprocess.PIPE, stderr=errors, bufsize=0) as process,
    ):
        timer = threading.Timer(_GREP_TIMEOUT_SECONDS, process.kill)
        timer.start()
        try:
            pending = b""
            assert process.stdout is not None
            while chunk := process.stdout.read(1 << 16):
                *names, pending = (pending + chunk).split(b"\0")
                yield from (Path(os.fsdecode(name)) for name in names)
            if (code := process.wait()) < 0:
                expired.set()
            elif code not in (0, 1):
                errors.seek(0)
                stderr = errors.read(4096).decode(errors="replace").strip()
                raise subprocess.CalledProcessError(code, args, stderr=stderr)
        finally:
            timer.cancel()
            process.kill()


def _confined_rg_events(
    nominate: list[str],
    match: list[str],
    base_dir: Path,
    expired: threading.Event,
) -> Generator[_RgEvent]:
    """Yield what the ``match`` ripgrep finds in each file the ``nominate`` one names, until the deadline sets ``expired``.

    Ripgrep opens files by path, so what it finds in one only nominates it: the events come from a ripgrep run in a
    private directory on ``_CONFINED_COPY``, the bytes the capped no-follow reader returns, one file at a time, and
    a file that reader refuses is skipped.
    """
    deadline = time.monotonic() + _GREP_TIMEOUT_SECONDS
    with tempfile.TemporaryDirectory() as private, closing(_rg_candidates(nominate, expired)) as candidates:
        for candidate in candidates:
            try:
                payload = read_resolved_file(base_dir, resolve_base_dir_path(base_dir, str(candidate)))
            except (OSError, ValueError):
                continue
            Path(private, _CONFINED_COPY).write_bytes(payload)
            remaining = deadline - time.monotonic()
            try:
                found = subprocess.run(match, check=False, cwd=private, capture_output=True, timeout=remaining)
            except subprocess.TimeoutExpired:
                expired.set()
                return
            for event in filter(None, map(_parse_rg_event, found.stdout.decode().splitlines())):
                event.path_text = str(candidate)
                yield event


def _run_confined_ripgrep(nominate: list[str], match: list[str], base_dir: Path, limit: int, context: int) -> str:
    """Return the formatted results of a workspace search, with a note when the deadline cut it short."""
    expired = threading.Event()
    try:
        with closing(_confined_rg_events(nominate, match, base_dir, expired)) as events:
            output = _format_rg_output(events, limit, context, base_dir)
    except subprocess.CalledProcessError as error:
        return f"Error running grep: {error.stderr}" if error.stderr else "Error running grep."
    if not expired.is_set():
        return output
    return f"{output}\n\n[grep timed out after {_GREP_TIMEOUT_SECONDS:g} seconds; results are incomplete.]"


def _run_ripgrep(
    pattern: str,
    search_path: Path,
    base_dir: Path,
    glob_filter: str | None,
    ignore_case: bool,
    literal: bool,
    context: int,
    limit: int,
    restrict_to_base_dir: bool,
) -> str | None:
    """Run ripgrep and return formatted results. Returns None if rg is not available."""
    rg_binary = shutil.which("rg")
    if rg_binary is None:
        return None

    options = ["--color=never", *(["-i"] if ignore_case else []), *(["-F"] if literal else [])]
    report = [rg_binary, "--json", *options, *(["-C", str(context)] if context > 0 else [])]
    target = [*(["--glob", glob_filter] if glob_filter else []), "--", pattern, str(search_path)]
    if restrict_to_base_dir:
        nominate = [rg_binary, "--files-with-matches", "--null", *options, *target]
        # Searched as the path is, in a directory or by name, so binary data is treated as it is in the file itself;
        # no file's events are held past the match that shows the limit was reached.
        copy = "." if search_path.is_dir() else _CONFINED_COPY
        # The copy's own name is selected so a glob in ripgrep's config file, already applied in nominating, keeps it.
        mine = ["--no-ignore", f"--glob={_CONFINED_COPY}", "--threads=1", "--max-count", str(limit + 1)]
        match = [*report, *mine, "--", pattern, copy]
        return _run_confined_ripgrep(nominate, match, base_dir, limit, context)

    args = [*report, *target]
    try:
        result = subprocess.run(args, check=False, capture_output=True, text=True, timeout=_GREP_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        return f"Error: grep timed out after {_GREP_TIMEOUT_SECONDS:g} seconds."

    if result.returncode == 1:
        return "No matches found."
    if result.returncode not in (0, 1):
        stderr = result.stderr.strip()
        return f"Error running grep: {stderr}" if stderr else "Error running grep."

    return _format_rg_output(
        filter(None, map(_parse_rg_event, result.stdout.splitlines())),
        limit,
        context,
        base_dir,
        escape_leading_tilde=True,
    )


def _format_rg_line(event: _RgEvent, base_dir: Path, *, escape_leading_tilde: bool = False) -> str:
    """Format a ripgrep event as one output line."""
    marker = ":" if event.event_type == "match" else "-"
    rel_path = _search_result_path(
        format_path_for_output(event.path_text, base_dir, escape_leading_tilde=escape_leading_tilde),
    )
    return f"{rel_path}{marker}{event.line_number}{marker}{_truncate_line(event.line_text.rstrip())}"


def _append_trailing_context(
    output_lines: list[str],
    pending_context: list[_RgEvent],
    last_match: _RgEvent | None,
    context: int,
    base_dir: Path,
    *,
    escape_leading_tilde: bool = False,
) -> None:
    """Append only after-context for the last accepted match."""
    if context <= 0 or last_match is None:
        pending_context.clear()
        return

    for event in pending_context:
        if event.path_text != last_match.path_text:
            continue
        if last_match.line_number < event.line_number <= last_match.line_number + context:
            output_lines.append(_format_rg_line(event, base_dir, escape_leading_tilde=escape_leading_tilde))
    pending_context.clear()


def _format_rg_output(
    events: Iterable[_RgEvent],
    limit: int,
    context: int,
    base_dir: Path,
    *,
    escape_leading_tilde: bool = False,
) -> str:
    """Format ripgrep's match and context events as text lines, taking no more of them than ``limit`` needs."""
    output_lines: list[str] = []
    pending_context: list[_RgEvent] = []
    match_count = 0
    was_limited = False
    last_match: _RgEvent | None = None

    for event in events:
        if event.event_type == "context":
            pending_context.append(event)
            continue

        if match_count >= limit:
            was_limited = True
            _append_trailing_context(
                output_lines,
                pending_context,
                last_match,
                context,
                base_dir,
                escape_leading_tilde=escape_leading_tilde,
            )
            break

        if pending_context:
            output_lines.extend(
                _format_rg_line(context_event, base_dir, escape_leading_tilde=escape_leading_tilde)
                for context_event in pending_context
            )
            pending_context.clear()

        match_count += 1
        last_match = event
        output_lines.append(_format_rg_line(event, base_dir, escape_leading_tilde=escape_leading_tilde))

    if not was_limited:
        _append_trailing_context(
            output_lines,
            pending_context,
            last_match,
            context,
            base_dir,
            escape_leading_tilde=escape_leading_tilde,
        )

    if not output_lines:
        return "No matches found."

    output = "\n".join(output_lines)
    if was_limited:
        output += f"\n\n[Results limited to {limit} matches.]"

    trunc = _truncate_head(output)
    if trunc.was_truncated:
        return trunc.content.rstrip() + f"\n\n[Output truncated. {trunc.total_lines} total lines.]"
    return output.rstrip()


def _validate_glob_pattern(glob_filter: str | None) -> str | None:
    """Validate optional glob filter and return an error string when invalid."""
    if glob_filter is None:
        return None
    if Path(glob_filter).is_absolute():
        return f"Error: Invalid glob pattern '{glob_filter}': absolute paths are not allowed."
    return None


def _validate_grep_request(
    search_path: Path,
    path: str | None,
    glob_filter: str | None,
    limit: int,
    context: int,
) -> str | None:
    """Validate grep request arguments and return an error string when invalid."""
    if not search_path.exists():
        return f"Error: Path not found: {path or '.'}"
    if limit < 1:
        return "Error: limit must be >= 1."
    if context < 0:
        return "Error: context must be >= 0."
    return _validate_glob_pattern(glob_filter)


def _grep_file(
    filepath: Path,
    base_dir: Path,
    regex: re.Pattern[str],
    context: int,
    limit: int,
    results: list[str],
    match_count: int,
    restrict_to_base_dir: bool,
) -> int:
    """Search a single file for regex matches. Returns updated match_count."""
    try:
        resolved = resolve_base_dir_path(base_dir, str(filepath), restrict_to_base_dir)
        text = read_resolved_file(base_dir, resolved).decode("utf-8")
    except (OSError, ValueError):
        return match_count

    rel = _search_result_path(format_path_for_output(filepath, base_dir, escape_leading_tilde=not restrict_to_base_dir))

    lines = text.splitlines()
    emitted_through = context_through = -1
    for i, line in enumerate(lines):
        if regex.search(line):
            if match_count >= limit:
                # Signal truncation without emitting output for the extra match.
                return match_count + 1
            match_count += 1
            before = range(max(emitted_through + 1, i - context), i)
            results.extend(f"{rel}-{j + 1}-{_truncate_line(lines[j])}" for j in before)
            results.append(f"{rel}:{i + 1}:{_truncate_line(line)}")
            emitted_through, context_through = i, i + context
        elif i <= context_through:
            results.append(f"{rel}-{i + 1}-{_truncate_line(line)}")
            emitted_through = i
    return match_count


def _filter_hidden_and_ignored(files: list[Path], search_path: Path, visible_root: Path | None = None) -> list[Path]:
    """Filter out files outside ``search_path``, gitignored files, and dotfiles below ``visible_root``."""
    search_root = search_path.resolve()
    hidden_root = search_path if visible_root is None else visible_root
    visible: list[Path] = []
    for filepath in files:
        if not is_within_base_dir(filepath, search_root):
            continue
        if not filepath.is_file():
            continue
        try:
            rel = filepath.relative_to(hidden_root)
        except ValueError:
            rel = filepath.resolve()
        if any(part.startswith(".") for part in rel.parts):
            continue
        visible.append(filepath)

    ignored = _gitignored_paths(visible, search_path)
    return [f for f in visible if f not in ignored]


def _collect_grep_files(search_path: Path, glob_filter: str | None) -> list[Path] | str:
    """Collect and filter files for grep. Returns file list or error string."""
    if search_path.is_file():
        return [search_path]

    if glob_filter:
        patterns = [glob_filter]
        if "/" not in glob_filter and "\\" not in glob_filter and not glob_filter.startswith("**/"):
            # pathlib's "*.ext" only matches the top level, while ripgrep's --glob
            # applies recursively; include both so the fallback matches what ripgrep would.
            patterns.append(f"**/{glob_filter}")
    else:
        patterns = ["**/*"]

    files: list[Path] = []
    seen: set[Path] = set()
    for glob_pat in patterns:
        try:
            glob_matches = sorted(search_path.glob(glob_pat))
        except (NotImplementedError, ValueError) as e:
            return f"Error: Invalid glob pattern '{glob_pat}': {e}"
        for match in glob_matches:
            if match not in seen:
                seen.add(match)
                files.append(match)

    return _filter_hidden_and_ignored(files, search_path)


def _python_grep_fallback(
    pattern: str,
    search_path: Path,
    base_dir: Path,
    glob_filter: str | None,
    ignore_case: bool,
    literal: bool,
    context: int,
    limit: int,
    restrict_to_base_dir: bool,
) -> str:
    """Pure Python grep fallback when ripgrep is not available."""
    if literal:
        pattern = re.escape(pattern)
    flags = re.IGNORECASE if ignore_case else 0
    try:
        regex = re.compile(pattern, flags)
    except re.error as e:
        return f"Error: Invalid regex pattern: {e}"

    files_or_error = _collect_grep_files(search_path, glob_filter)
    if isinstance(files_or_error, str):
        return files_or_error

    results: list[str] = []
    match_count = 0
    for filepath in files_or_error:
        match_count = _grep_file(
            filepath,
            base_dir,
            regex,
            context,
            limit,
            results,
            match_count,
            restrict_to_base_dir,
        )
        if match_count > limit:
            break

    if not results:
        return "No matches found."

    was_limited = match_count > limit
    output = "\n".join(results)
    if was_limited:
        output += f"\n\n[Results limited to {limit} matches.]"
    trunc = _truncate_head(output)
    if trunc.was_truncated:
        return trunc.content + f"\n\n[Output truncated. {trunc.total_lines} total lines.]"
    return output.rstrip()
