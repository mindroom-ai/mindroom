"""Thread-export document serialization and filesystem reconciliation."""

from __future__ import annotations

import json
import os
import re
import shutil
import stat
import threading
from contextlib import suppress
from datetime import UTC, datetime
from functools import wraps
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, ParamSpec, TypeVar
from urllib.parse import quote, unquote

import yaml

from mindroom import yaml_io
from mindroom.atomic_file import atomic_write_bytes_at
from mindroom.logging_config import get_logger
from mindroom.path_confinement import MAX_READ_BYTES, open_directory_within_root, read_regular_file_within_root

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from mindroom.matrix.client_visible_messages import ResolvedVisibleMessage
    from mindroom.thread_export.models import ThreadExportRoom

_EXPORT_SCHEMA_VERSION = 1
_ROOM_INDEX_FILENAME = "index.json"
_ROOT_MARKER_FILENAME = ".mindroom-thread-exports"
_ROOT_MARKER_TEXT = '{"format":"mindroom-thread-exports","version":1}\n'
_THREAD_SUMMARY_CONTENT_KEY = "io.mindroom.thread_summary"
# The summary metadata keys `mindroom.thread_summary` reads to pick a thread's current summary.
_THREAD_SUMMARY_METADATA_KEYS = ("version", "summary", "generated_at", "model", "pinned")
_DIRECTORY_OPEN_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
# `thread.exported_at` is the only two-space-indented exported_at key a dump writes; scalar continuations indent further.
_EXPORTED_AT_LINE = re.compile(rb"^  exported_at: .*$", re.MULTILINE)
# An unchanged file differs from a new export only in that line's timestamp, so the comparison reads at most this much more.
_EXPORTED_AT_SLACK_BYTES = 64
# libyaml escapes every character outside the Basic Multilingual Plane in ten bytes, so a thread file can be
# two and a half times the message JSON the fetch guard counts; a larger file is refused before it is compared or written.
_MAX_THREAD_FILE_BYTES = 2 * MAX_READ_BYTES
# Worker code can replace index.json, and decoded JSON can take forty times its size in memory, so the drift check
# reads at most this much and rebuilds a larger index; thousands of indexed threads take far less.
# Worker-planted thread values can also serialize to far more than their file size, so a rebuild stops adding entries here.
_MAX_ROOM_INDEX_JSON_BYTES = 8 << 20
# Worker code can add thread files to a room directory, and a rebuild parses each one under the process-wide export lock,
# so one rebuild reads at most this much; four files at the read cap is far beyond an ordinary room.
_MAX_ROOM_INDEX_BYTES = 256 << 20
# The room index lists the thread files a rebuild left out for its read budget, so they do not count as filename drift.
_UNINDEXED_FILES_KEY = "unindexed_files"


logger = get_logger(__name__)
_P = ParamSpec("_P")
_R = TypeVar("_R")
_THREAD_EXPORT_MUTATION_LOCK = threading.RLock()
# Every export pass revisits the entries it leaves untouched, so each one warns once per process.
# Worker code can create entries without limit, so a full set starts over at the cost of one repeat warning per entry.
_MAX_WARNED_UNRECOGNIZED_ENTRIES = 4096
_WARNED_UNRECOGNIZED_ENTRIES: set[tuple[Path, str]] = set()
# A thread's last message timestamp, which orders the room index, and its entry there.
type _ThreadIndexEntry = tuple[int, dict[str, object]]
# A file's inode, size, and modification time, which replacing the file or an ordinary edit of it changes.
type FileIdentity = tuple[int, int, int]


class WrittenIndexEntry(NamedTuple):
    """The room index pair built from the payload a pass exported to one thread file, and that file's identity right after."""

    filename: str
    file_identity: FileIdentity
    pair: _ThreadIndexEntry


class _WrittenThread(NamedTuple):
    """Whether one thread export replaced its file, and the file's room index entry."""

    replaced: bool
    index_entry: WrittenIndexEntry | None


def _serialized_export_mutation(function: Callable[_P, _R]) -> Callable[_P, _R]:
    """Serialize target mutations so cleanup cannot race a replacement writer."""

    @wraps(function)
    def serialized(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        with _THREAD_EXPORT_MUTATION_LOCK:
            return function(*args, **kwargs)

    return serialized


class _UnsafeThreadExportPathError(RuntimeError):
    """Raised when an export path is unsafe or lacks ownership proof."""


def _safe_path_segment(value: str) -> str:
    """Return one filesystem-safe path segment while keeping Matrix IDs reversible."""
    encoded = quote(value.strip() or "unknown", safe="")
    if encoded in {".", ".."}:
        return encoded.replace(".", "%2E")
    return encoded


def _room_path_segment(room_key: str) -> str:
    """Return a room segment outside the export-root marker namespace."""
    encoded = _safe_path_segment(room_key)
    if encoded == _ROOT_MARKER_FILENAME:
        return f"%2E{encoded[1:]}"
    return encoded


def _is_encoded_room_segment(value: str) -> bool:
    """Return whether a directory name is one canonical room segment."""
    if value == _ROOT_MARKER_FILENAME:
        return False
    try:
        return _room_path_segment(unquote(value, errors="strict")) == value
    except UnicodeError:
        return False


def _is_thread_export_filename(value: str) -> bool:
    """Return whether a filename is one canonical Matrix thread export."""
    if not value.endswith(".yaml"):
        return False
    stem = value.removesuffix(".yaml")
    try:
        thread_id = unquote(stem, errors="strict")
    except UnicodeError:
        return False
    return thread_id.startswith("$") and f"{_safe_path_segment(thread_id)}.yaml" == value


def _unsafe_directory(path: Path, label: str) -> _UnsafeThreadExportPathError:
    """Return a normalized failure for an unsafe controlled directory component."""
    return _UnsafeThreadExportPathError(f"Refusing symlinked thread export {label}: {path}")


def canonicalize_output_dir(output_dir: Path) -> Path:
    """Reject a broad authored path and return an absolute lexical path."""
    if output_dir.name in {"", ".", ".."}:
        msg = f"Thread export output must end in an explicit directory name, not '.' or '..': {output_dir}"
        raise _UnsafeThreadExportPathError(msg)
    return Path(os.path.abspath(output_dir))  # noqa: PTH100 - resolve() would hide a final symlink


def _canonicalize_trusted_output_dir(
    output_dir: Path,
    trusted_root: Path | None,
) -> tuple[Path, Path | None]:
    """Return a lexical output path and its optional containing root."""
    canonical_output_dir = canonicalize_output_dir(output_dir)
    if trusted_root is None:
        return canonical_output_dir, None
    canonical_trusted_root = Path(os.path.abspath(trusted_root))  # noqa: PTH100
    outside_trusted_root = not canonical_output_dir.is_relative_to(
        canonical_trusted_root,
    )
    if canonical_output_dir == canonical_trusted_root or outside_trusted_root:
        msg = f"Thread export output must be a descendant of its trusted root: {canonical_output_dir}"
        raise _UnsafeThreadExportPathError(msg)
    return canonical_output_dir, canonical_trusted_root


def _open_directory_at(
    parent_fd: int,
    name: str,
    *,
    path: Path,
    label: str,
    create: bool,
) -> int | None:
    """Open one directory relative to a pinned parent without following symlinks."""
    try:
        with open_directory_within_root(parent_fd, name, create=create) as descriptor:
            return os.dup(descriptor)
    except FileNotFoundError:
        if not create:
            return None
        raise
    except OSError as exc:
        raise _unsafe_directory(path, label) from exc


def _open_anchored_directory(
    trusted_root: Path,
    relative_parts: tuple[str, ...],
    *,
    create: bool,
    final_label: str,
) -> int | None:
    """Open one descendant by descriptor-relative traversal without symlinks."""
    try:
        with open_directory_within_root(trusted_root, Path(*relative_parts[:-1]), create=create) as parent_fd:
            return _open_directory_at(
                parent_fd,
                relative_parts[-1],
                path=trusted_root.joinpath(*relative_parts),
                label=final_label,
                create=create,
            )
    except FileNotFoundError:
        if not create:
            return None
        raise
    except OSError as exc:
        raise _unsafe_directory(trusted_root.joinpath(*relative_parts[:-1]), "root parent") from exc


def _open_export_root(
    output_dir: Path,
    *,
    create: bool,
    trusted_root: Path | None = None,
) -> int | None:
    """Open the final export directory without following a symlink at that entry."""
    canonical_output_dir, canonical_trusted_root = _canonicalize_trusted_output_dir(
        output_dir,
        trusted_root,
    )
    if canonical_trusted_root is not None:
        return _open_anchored_directory(
            canonical_trusted_root,
            canonical_output_dir.relative_to(canonical_trusted_root).parts,
            create=create,
            final_label="root",
        )
    if create:
        canonical_output_dir.parent.mkdir(parents=True, exist_ok=True)
    try:
        parent_fd = os.open(canonical_output_dir.parent, _DIRECTORY_OPEN_FLAGS)
    except FileNotFoundError:
        if not create:
            return None
        raise
    except OSError as exc:
        raise _unsafe_directory(canonical_output_dir.parent, "root parent") from exc
    try:
        return _open_directory_at(
            parent_fd,
            canonical_output_dir.name,
            path=canonical_output_dir,
            label="root",
            create=create,
        )
    finally:
        os.close(parent_fd)


def _regular_file_at(directory_fd: int, filename: str) -> bool:
    """Return whether one descriptor-relative entry is a regular file."""
    try:
        mode = os.stat(filename, dir_fd=directory_fd, follow_symlinks=False).st_mode
    except FileNotFoundError:
        return False
    return stat.S_ISREG(mode)


def _atomic_temp_destination(filename: str) -> str | None:
    """Return the known-file destination encoded by an atomic-write temp name."""
    if not filename.startswith(".") or not filename.endswith(".tmp"):
        return None
    destination, separator, token = filename[1:-4].rpartition(".")
    if separator != "." or len(token) != 32 or any(character not in "0123456789abcdef" for character in token):
        return None
    return destination


def _is_room_export_temp_file(room_fd: int, filename: str) -> bool:
    """Return whether one regular file is exact residue from a room export write."""
    destination = _atomic_temp_destination(filename)
    return (
        destination is not None
        and (destination == _ROOM_INDEX_FILENAME or _is_thread_export_filename(destination))
        and _regular_file_at(room_fd, filename)
    )


def _is_room_export_file(room_fd: int, filename: str) -> bool:
    """Return whether one room entry is an exporter-owned regular file."""
    return (
        (filename == _ROOM_INDEX_FILENAME and _regular_file_at(room_fd, filename))
        or (_is_thread_export_filename(filename) and _regular_file_at(room_fd, filename))
        or _is_room_export_temp_file(room_fd, filename)
    )


def _room_contains_only_export_files(room_fd: int) -> bool:
    """Return whether one room directory contains an index and only exporter-owned files."""
    names = os.listdir(room_fd)
    return _regular_file_at(room_fd, _ROOM_INDEX_FILENAME) and all(
        _is_room_export_file(room_fd, name) for name in names
    )


def _contains_thread_export_file(room_fd: int) -> bool:
    """Return whether one pinned directory holds a committed Matrix thread export."""
    names = os.listdir(room_fd)
    return any(_is_thread_export_filename(name) and _regular_file_at(room_fd, name) for name in names)


def _open_canonical_room_directory(root_fd: int, output_dir: Path, name: str) -> int | None:
    """Open one canonically named, non-symlinked room directory below a pinned root."""
    if not _is_encoded_room_segment(name):
        return None
    try:
        mode = os.stat(name, dir_fd=root_fd, follow_symlinks=False).st_mode
    except FileNotFoundError:
        return None
    if not stat.S_ISDIR(mode):
        return None
    return _open_directory_at(
        root_fd,
        name,
        path=output_dir / name,
        label="room directory",
        create=False,
    )


def _recognizable_room_directory(root_fd: int, output_dir: Path, name: str) -> bool:
    """Return whether one root entry holds an index and nothing the exporter does not own."""
    room_fd = _open_canonical_room_directory(root_fd, output_dir, name)
    if room_fd is None:
        return False
    try:
        return _room_contains_only_export_files(room_fd)
    finally:
        os.close(room_fd)


def _has_valid_export_root_marker(root_fd: int) -> bool:
    """Return whether the marker contains the exact supported ownership text."""
    try:
        marker = read_regular_file_within_root(
            root_fd,
            _ROOT_MARKER_FILENAME,
            max_bytes=len(_ROOT_MARKER_TEXT.encode("utf-8")),
        )
    except (FileNotFoundError, ValueError):
        return False
    return marker == _ROOT_MARKER_TEXT.encode("utf-8")


def _unowned_export_root(path: Path) -> _UnsafeThreadExportPathError:
    """Return a failure for a root without MindRoom ownership proof."""
    return _UnsafeThreadExportPathError(
        f"Refusing unowned thread export root: {path}; "
        f"the root must be empty or contain a "
        f"{_ROOT_MARKER_FILENAME} file whose only line is {_ROOT_MARKER_TEXT.strip()}",
    )


def _claim_export_root(root_fd: int, output_dir: Path) -> None:
    """Install the marker on an empty root."""
    if _has_valid_export_root_marker(root_fd):
        return
    if not os.listdir(root_fd):
        _atomic_write_at(root_fd, _ROOT_MARKER_FILENAME, _ROOT_MARKER_TEXT.encode("utf-8"))
        return
    logger.warning(
        "Refusing to mark populated thread export root",
        output_dir=str(output_dir),
    )
    raise _unowned_export_root(output_dir)


def _require_owned_export_root(root_fd: int, output_dir: Path) -> None:
    """Require the marker before a destructive operation."""
    if _has_valid_export_root_marker(root_fd):
        return
    logger.warning(
        "Refusing destructive operation on markerless thread export root",
        output_dir=str(output_dir),
    )
    raise _unowned_export_root(output_dir)


@_serialized_export_mutation
def prepare_export_root(
    output_dir: Path,
    *,
    trusted_root: Path | None = None,
) -> None:
    """Create an export root if needed and install its marker when empty."""
    canonical_output_dir = canonicalize_output_dir(output_dir)
    root_fd = _open_export_root(
        canonical_output_dir,
        create=True,
        trusted_root=trusted_root,
    )
    assert root_fd is not None
    try:
        _claim_export_root(root_fd, canonical_output_dir)
    finally:
        os.close(root_fd)


def _open_owned_export_root(
    output_dir: Path,
    *,
    create: bool,
    trusted_root: Path | None = None,
) -> int | None:
    """Open an owned root, claiming empty storage only for write creation."""
    canonical_output_dir = canonicalize_output_dir(output_dir)
    root_fd = _open_export_root(
        canonical_output_dir,
        create=create,
        trusted_root=trusted_root,
    )
    if root_fd is None:
        return None
    try:
        if create:
            _claim_export_root(root_fd, canonical_output_dir)
        else:
            _require_owned_export_root(root_fd, canonical_output_dir)
    except Exception:
        os.close(root_fd)
        raise
    return root_fd


def _open_room_directory(
    root_fd: int,
    output_dir: Path,
    room: ThreadExportRoom,
    *,
    create: bool,
) -> int | None:
    """Open and pin one exporter-controlled room directory."""
    room_name = _room_path_segment(room.key)
    return _open_directory_at(
        root_fd,
        room_name,
        path=output_dir / room_name,
        label="room directory",
        create=create,
    )


def _open_existing_owned_room(output_dir: Path, room: ThreadExportRoom, *, trusted_root: Path | None) -> int | None:
    """Open one room's directory under an owned export root without creating either, or return None if either is missing."""
    root_fd = _open_owned_export_root(output_dir, create=False, trusted_root=trusted_root)
    if root_fd is None:
        return None
    try:
        return _open_room_directory(root_fd, output_dir, room, create=False)
    finally:
        os.close(root_fd)


def _fsync_directory_fd(directory_fd: int) -> None:
    """Best-effort flush one already-pinned directory."""
    with suppress(OSError):
        os.fsync(directory_fd)


def _read_bytes_at(directory_fd: int, filename: str, *, max_bytes: int) -> bytes | None:
    """Read a regular file relative to a pinned directory through a capped no-follow open."""
    try:
        return read_regular_file_within_root(directory_fd, filename, max_bytes=max_bytes)
    except (OSError, ValueError):
        return None


def _atomic_write_at(directory_fd: int, filename: str, data: bytes) -> None:
    """Publish bytes with the temporary naming scheme used by export cleanup."""
    atomic_write_bytes_at(directory_fd, filename, data, temp_prefix=f".{filename}.")


def _timestamp_iso(timestamp_ms: int) -> str | None:
    """Return UTC ISO timestamp for one Matrix millisecond timestamp."""
    if timestamp_ms <= 0:
        return None
    return datetime.fromtimestamp(timestamp_ms / 1000, tz=UTC).isoformat()


def _message_payload(message: ResolvedVisibleMessage) -> dict[str, object]:
    """Return one grep-friendly YAML message entry."""
    payload: dict[str, object] = {
        "event_id": message.event_id,
        "latest_event_id": message.latest_event_id,
        "sender": message.sender,
        "timestamp": message.timestamp,
        "body": message.body,
    }
    if timestamp_iso := _timestamp_iso(message.timestamp):
        payload["timestamp_iso"] = timestamp_iso
    if message.edited_timestamp is not None:
        payload["edited_timestamp"] = message.edited_timestamp
        if edited_timestamp_iso := _timestamp_iso(message.edited_timestamp):
            payload["edited_timestamp_iso"] = edited_timestamp_iso
    if message.thread_id is not None:
        payload["thread_id"] = message.thread_id
    if message.reply_to_event_id is not None:
        payload["reply_to_event_id"] = message.reply_to_event_id
    if message.stream_status is not None:
        payload["stream_status"] = message.stream_status
    msgtype = message.content.get("msgtype")
    if isinstance(msgtype, str) and msgtype != "m.text":
        payload["msgtype"] = msgtype
    return payload


def exported_content(message: ResolvedVisibleMessage) -> dict[str, Any]:
    """Return the only parts of one message's content that its export reads.

    A thread is fetched whole before it is written, so its messages keep these beside their bodies rather than every key their senders chose.
    """
    content: dict[str, Any] = {}
    if isinstance(msgtype := message.content.get("msgtype"), str):
        content["msgtype"] = msgtype
    if (reply_to_event_id := message.reply_to_event_id) is not None:
        content["m.relates_to"] = {"m.in_reply_to": {"event_id": reply_to_event_id}}
    if isinstance(meta := message.content.get(_THREAD_SUMMARY_CONTENT_KEY), dict):
        content[_THREAD_SUMMARY_CONTENT_KEY] = {
            key: value for key in _THREAD_SUMMARY_METADATA_KEYS if isinstance(value := meta.get(key), str | int)
        }
    return content


def thread_payload(
    *,
    room: ThreadExportRoom,
    thread_id: str,
    messages: list[ResolvedVisibleMessage],
    exported_at: datetime,
    summary: str | None,
) -> dict[str, object]:
    """Build one YAML document for a Matrix thread."""
    thread_block: dict[str, object] = {
        "id": thread_id,
        "source": "matrix",
    }
    if summary:
        thread_block["summary"] = summary
    thread_block["exported_at"] = exported_at.isoformat()
    thread_block["message_count"] = len(messages)
    return {
        "version": _EXPORT_SCHEMA_VERSION,
        "room": {
            "key": room.key,
            "id": room.room_id,
            "name": room.name,
            "alias": room.alias,
        },
        "thread": thread_block,
        "messages": [_message_payload(message) for message in messages],
    }


def _load_export_mapping(text: str) -> dict[str, Any] | None:
    """Parse worker-writable export YAML within the bounded loader's limits, or return None."""
    try:
        payload = yaml_io.safe_load_without_aliases(text)
    except yaml.YAMLError:
        return None
    return payload if isinstance(payload, dict) else None


def _thread_index_entry(filename: str, data: bytes) -> _ThreadIndexEntry | None:
    """Return one index pair from a thread file read up to one byte past the read cap."""
    whole = len(data) <= MAX_READ_BYTES
    try:
        # A file past the read cap was cut there, so only its header before the messages is decoded.
        text = (data if whole else data.partition(b"\nmessages:")[0]).decode("utf-8")
    except UnicodeDecodeError:
        return None
    payload = _load_export_mapping(text) if whole else None
    if payload is None:
        # Reading and parsing are bounded, so a thread too long for either is indexed from the header before its messages.
        header = _load_export_mapping(text.partition("\nmessages:")[0])
        if header is None:
            return None
        payload = {**header, "messages": []}
    return _payload_index_entry(filename, payload)


def _yaml_node_count(value: object) -> int:
    """Return how many YAML nodes the dump of one payload value holds, as the bounded loader counts them."""
    if isinstance(value, dict):
        return 1 + sum(1 + _yaml_node_count(item) for item in value.values())
    if isinstance(value, list):
        return 1 + sum(_yaml_node_count(item) for item in value)
    return 1


def _file_identity(status: os.stat_result) -> FileIdentity:
    """Return the parts of a file's status that replacing the file or an ordinary edit of it changes."""
    return status.st_ino, status.st_size, status.st_mtime_ns


def _written_index_entry(room_fd: int, filename: str, payload: dict[str, object]) -> WrittenIndexEntry | None:
    """Return the index pair a parse of the file just left for one built thread payload would give, with its identity."""
    try:
        status = os.stat(filename, dir_fd=room_fd, follow_symlinks=False)
    except OSError:
        # The export is on disk either way, so a file this check cannot see is left for the index rebuild to read.
        return None
    # A rebuild indexes a file past the read cap, or one the bounded loader refuses whole, from its header.
    # Of that loader's limits only the node count can refuse a built payload's dump, and libyaml gives every value back.
    whole = status.st_size <= MAX_READ_BYTES and _yaml_node_count(payload) <= yaml_io._MAX_UNTRUSTED_NODES
    pair = _payload_index_entry(filename, payload if whole else {**payload, "messages": []})
    return None if pair is None else WrittenIndexEntry(filename, _file_identity(status), pair)


def _payload_index_entry(filename: str, payload: dict[str, Any]) -> _ThreadIndexEntry | None:
    """Return one index pair from a thread export mapping."""
    thread = payload.get("thread")
    messages = payload.get("messages")
    if not isinstance(thread, dict) or not isinstance(messages, list):
        return None
    message_dicts = [message for message in messages if isinstance(message, dict)]
    entry: dict[str, object] = {
        "file": filename,
        "thread_id": thread.get("id"),
        "message_count": thread.get("message_count"),
        "participants": sorted(
            {sender for message in message_dicts if isinstance(sender := message.get("sender"), str)},
        ),
    }
    summary = thread.get("summary")
    if isinstance(summary, str):
        entry["summary"] = summary
    last_timestamp = 0
    if message_dicts:
        last_message = message_dicts[-1]
        if isinstance(raw_timestamp := last_message.get("timestamp"), int):
            last_timestamp = raw_timestamp
            entry["last_timestamp"] = raw_timestamp
        if isinstance(timestamp_iso := last_message.get("timestamp_iso"), str):
            entry["last_timestamp_iso"] = timestamp_iso
    return last_timestamp, entry


def _thread_files_newest_first(room_fd: int) -> list[tuple[str, os.stat_result]]:
    """Return the names and status of a room's recognizable regular thread files, most recently modified first."""
    candidates: list[tuple[int, str, os.stat_result]] = []
    for name in os.listdir(room_fd):
        if not _is_thread_export_filename(name):
            continue
        with suppress(FileNotFoundError):
            status = os.stat(name, dir_fd=room_fd, follow_symlinks=False)
            if stat.S_ISREG(status.st_mode):
                candidates.append((status.st_mtime_ns, name, status))
    return [(name, status) for _, name, status in sorted(candidates, reverse=True)]


def _room_index_payload(
    room_fd: int,
    output_dir: Path,
    room: ThreadExportRoom,
    written_entries: dict[str, WrittenIndexEntry],
) -> dict[str, object]:
    """Build one room index document from the recognizable thread files on disk, newest first within the read budget."""
    newest_first = _thread_files_newest_first(room_fd)
    indexed: list[_ThreadIndexEntry] = []
    unindexed: list[str] = []
    read_bytes = 0
    index_bytes = 0
    for position, (filename, status) in enumerate(newest_first):
        written = written_entries.get(filename)
        if written is not None and written.file_identity == _file_identity(status):
            # The file is still the one this pass exported, so it is charged the bytes a read would return and not parsed.
            read_bytes += min(status.st_size, MAX_READ_BYTES + 1)
            indexed_entry = written.pair
        else:
            try:
                # One byte past the cap shows whether the file was cut there.
                data = read_regular_file_within_root(room_fd, filename, max_bytes=MAX_READ_BYTES + 1, truncate=True)
            except (OSError, ValueError):
                continue
            # Each file is charged before it is parsed, so files that fail to parse spend the budget too.
            read_bytes += len(data)
            indexed_entry = _thread_index_entry(filename, data) if read_bytes <= _MAX_ROOM_INDEX_BYTES else None
        if indexed_entry is not None:
            index_bytes += len(json.dumps(indexed_entry[1], indent=2))
        if read_bytes > _MAX_ROOM_INDEX_BYTES or index_bytes > _MAX_ROOM_INDEX_JSON_BYTES:
            logger.warning(
                "Thread export files exceed the room index budget; leaving older threads out",
                output_dir=str(output_dir),
                room_key=room.key,
            )
            unindexed = sorted(name for name, _ in newest_first[position:])
            break
        if indexed_entry is not None:
            indexed.append(indexed_entry)
    indexed.sort(key=lambda item: item[0], reverse=True)
    entries = [entry for _, entry in indexed]
    payload: dict[str, object] = {
        "version": _EXPORT_SCHEMA_VERSION,
        "room": {
            "key": room.key,
            "id": room.room_id,
            "name": room.name,
            "alias": room.alias,
        },
        "thread_count": len(entries),
        "threads": entries,
    }
    if unindexed:
        payload[_UNINDEXED_FILES_KEY] = unindexed
    return payload


def _declared_room_index_filenames(room_fd: int) -> set[str] | None:
    """Return the thread filename set the current room index indexed or left out for its read budget."""
    data = _read_bytes_at(room_fd, _ROOM_INDEX_FILENAME, max_bytes=_MAX_ROOM_INDEX_JSON_BYTES)
    if data is None:
        return None
    try:
        payload = json.loads(data)
    except (RecursionError, ValueError):
        # Invalid JSON or UTF-8 raises ValueError, and lists nested past the recursion limit raise RecursionError.
        return None
    if (
        not isinstance(payload, dict)
        or not isinstance(threads := payload.get("threads"), list)
        or not isinstance(unindexed := payload.get(_UNINDEXED_FILES_KEY, []), list)
    ):
        return None
    filenames: set[str] = set()
    for entry in threads:
        if not isinstance(entry, dict) or not isinstance(filename := entry.get("file"), str):
            return None
        filenames.add(filename)
    for filename in unindexed:
        if not isinstance(filename, str):
            return None
        filenames.add(filename)
    return filenames


def _room_index_filename_set_matches(room_fd: int) -> bool:
    """Return whether index membership matches regular thread YAML files on disk."""
    declared_filenames = _declared_room_index_filenames(room_fd)
    if declared_filenames is None:
        return False
    disk_filenames = {
        filename
        for filename in os.listdir(room_fd)
        if _is_thread_export_filename(filename) and _regular_file_at(room_fd, filename)
    }
    return declared_filenames == disk_filenames


@_serialized_export_mutation
def write_room_index(
    output_dir: Path,
    room: ThreadExportRoom,
    *,
    thread_files_changed: bool = True,
    written_entries: Sequence[WrittenIndexEntry] = (),
    trusted_root: Path | None = None,
) -> None:
    """Rebuild a room index after YAML changes or detected filename-set drift.

    ``written_entries`` are the entries ``write_thread_payload`` returned in this pass; files without one, or changed since, are parsed.
    """
    room_fd = _open_existing_owned_room(output_dir, room, trusted_root=trusted_root)
    if room_fd is None:
        return
    try:
        if not thread_files_changed and _room_index_filename_set_matches(room_fd):
            return
        payload = _room_index_payload(room_fd, output_dir, room, {entry.filename: entry for entry in written_entries})
        data = f"{json.dumps(payload, indent=2)}\n".encode()
        # Only an index of the same size can be unchanged, so a larger one is replaced without being read.
        if _read_bytes_at(room_fd, _ROOM_INDEX_FILENAME, max_bytes=len(data)) != data:
            _atomic_write_at(room_fd, _ROOM_INDEX_FILENAME, data)
    finally:
        os.close(room_fd)


def room_has_thread_exports(
    output_dir: Path,
    room: ThreadExportRoom,
    *,
    trusted_root: Path | None = None,
) -> bool:
    """Return whether a safe room directory contains recognizable thread YAML."""
    root_fd = _open_export_root(
        output_dir,
        create=False,
        trusted_root=trusted_root,
    )
    if root_fd is None:
        return False
    try:
        room_fd = _open_room_directory(root_fd, output_dir, room, create=False)
    finally:
        os.close(root_fd)
    if room_fd is None:
        return False
    try:
        return _contains_thread_export_file(room_fd)
    finally:
        os.close(room_fd)


def thread_file_identities(
    output_dir: Path,
    room: ThreadExportRoom,
    *,
    trusted_root: Path | None = None,
) -> dict[str, FileIdentity]:
    """Return the identity of each recognizable regular thread file in one room's export directory, by name."""
    room_fd = _open_existing_owned_room(output_dir, room, trusted_root=trusted_root)
    if room_fd is None:
        return {}
    try:
        return {filename: _file_identity(status) for filename, status in _thread_files_newest_first(room_fd)}
    finally:
        os.close(room_fd)


def _log_unrecognized_entry(output_dir: Path, entry: str, *, room_key: str | None = None) -> None:
    """Warn once per root-relative entry path that deletion left it untouched, and log later passes at debug level."""
    warning_key = (output_dir, entry)
    log = logger.debug
    if warning_key not in _WARNED_UNRECOGNIZED_ENTRIES:
        if len(_WARNED_UNRECOGNIZED_ENTRIES) >= _MAX_WARNED_UNRECOGNIZED_ENTRIES:
            _WARNED_UNRECOGNIZED_ENTRIES.clear()
        _WARNED_UNRECOGNIZED_ENTRIES.add(warning_key)
        log = logger.warning
    log(
        "Leaving unrecognized thread export entry untouched",
        output_dir=str(output_dir),
        room_key=room_key,
        entry=entry,
    )


def _remove_room_export_entries(
    root_fd: int,
    output_dir: Path,
    room_name: str,
    *,
    room_key: str | None,
) -> bool:
    """Remove exporter-owned room entries, preserving and reporting everything else."""
    room_fd = _open_directory_at(
        root_fd,
        room_name,
        path=output_dir / room_name,
        label="room directory",
        create=False,
    )
    if room_fd is None:
        return False
    try:
        filenames = os.listdir(room_fd)  # noqa: PTH208 - room_fd pins the directory
        removed_files = False
        for filename in filenames:
            if _is_room_export_file(room_fd, filename):
                os.unlink(filename, dir_fd=room_fd)
                removed_files = True
            else:
                _log_unrecognized_entry(output_dir, f"{room_name}/{filename}", room_key=room_key)
        if removed_files:
            _fsync_directory_fd(room_fd)
        removed_directory = False
        if not os.listdir(room_fd):  # noqa: PTH208 - room_fd pins the directory
            with suppress(OSError):
                os.rmdir(room_name, dir_fd=root_fd)
                removed_directory = True
        return removed_files or removed_directory
    finally:
        os.close(room_fd)


@_serialized_export_mutation
def remove_room_export(
    output_dir: Path,
    room: ThreadExportRoom,
    *,
    trusted_root: Path | None = None,
) -> None:
    """Retract one room export, preserving and reporting entries the exporter does not own.

    Retraction is idempotent: once every exporter-owned entry is gone, later passes over the
    same room are quiet no-ops rather than a failure the operator can never clear.
    """
    root_fd = _open_owned_export_root(
        output_dir,
        create=False,
        trusted_root=trusted_root,
    )
    if root_fd is None:
        return
    room_name = _room_path_segment(room.key)
    try:
        try:
            mode = os.stat(room_name, dir_fd=root_fd, follow_symlinks=False).st_mode
        except FileNotFoundError:
            return
        if stat.S_ISLNK(mode):
            raise _unsafe_directory(output_dir / room_name, "room directory")
        if _recognizable_room_directory(root_fd, output_dir, room_name):
            if not shutil.rmtree.avoids_symlink_attacks:
                msg = "Safe descriptor-relative directory removal is unavailable"
                raise RuntimeError(msg)
            shutil.rmtree(room_name, dir_fd=root_fd)
            _fsync_directory_fd(root_fd)
            return
        if not stat.S_ISDIR(mode):
            _log_unrecognized_entry(output_dir, room_name, room_key=room.key)
            return
        if _remove_room_export_entries(root_fd, output_dir, room_name, room_key=room.key):
            _fsync_directory_fd(root_fd)
    finally:
        os.close(root_fd)


@_serialized_export_mutation
def remove_stale_thread_exports(
    output_dir: Path,
    room: ThreadExportRoom,
    thread_ids: Sequence[str] | None,
    *,
    trusted_root: Path | None = None,
    cutoff_ms: int | None = None,
) -> bool:
    """Remove recognizable files absent from a complete enumeration or published before the private history cutoff."""
    room_fd = _open_existing_owned_room(output_dir, room, trusted_root=trusted_root)
    if room_fd is None:
        return False
    try:
        expected_names = None if thread_ids is None else {f"{_safe_path_segment(t)}.yaml" for t in thread_ids}
        removed = False
        for filename in os.listdir(room_fd):  # noqa: PTH208 - room_fd pins the directory
            if not filename.endswith(".yaml"):
                continue
            absent = expected_names is not None and filename not in expected_names
            if not absent and cutoff_ms is None:
                continue
            try:
                status = os.stat(filename, dir_fd=room_fd, follow_symlinks=False)
            except FileNotFoundError:
                continue
            if not absent and cutoff_ms is not None and status.st_mtime_ns > cutoff_ms * 1_000_000:
                continue
            if not _is_thread_export_filename(filename) or not stat.S_ISREG(status.st_mode):
                _log_unrecognized_entry(output_dir, f"{_room_path_segment(room.key)}/{filename}", room_key=room.key)
                continue
            os.unlink(filename, dir_fd=room_fd)
            removed = True
        if removed:
            _fsync_directory_fd(room_fd)
        return removed
    finally:
        os.close(room_fd)


def _remove_reconciliation_room(root_fd: int, output_dir: Path, room_name: str) -> bool:
    """Remove a stale indexed room or its recognizable partial thread files."""
    if _recognizable_room_directory(root_fd, output_dir, room_name):
        if not shutil.rmtree.avoids_symlink_attacks:
            msg = "Safe descriptor-relative directory removal is unavailable"
            raise RuntimeError(msg)
        shutil.rmtree(room_name, dir_fd=root_fd)
        return True
    if not _is_encoded_room_segment(room_name):
        _log_unrecognized_entry(output_dir, room_name)
        return False
    try:
        mode = os.stat(room_name, dir_fd=root_fd, follow_symlinks=False).st_mode
    except FileNotFoundError:
        return False
    if stat.S_ISDIR(mode):
        return _remove_room_export_entries(root_fd, output_dir, room_name, room_key=None)
    _log_unrecognized_entry(output_dir, room_name)
    return False


@_serialized_export_mutation
def reconcile_room_directories(
    output_dir: Path,
    retained_room_keys: set[str],
    *,
    trusted_root: Path | None = None,
) -> None:
    """Remove recognizable room directories outside the retained authorization scope."""
    root_fd = _open_owned_export_root(
        output_dir,
        create=False,
        trusted_root=trusted_root,
    )
    if root_fd is None:
        return
    try:
        retained_names = {_room_path_segment(room_key) for room_key in retained_room_keys}
        removed = False
        for name in os.listdir(root_fd):  # noqa: PTH208 - root_fd pins the directory
            if name == _ROOT_MARKER_FILENAME or name in retained_names:
                continue
            removed = _remove_reconciliation_room(root_fd, output_dir, name) or removed
        if removed:
            _fsync_directory_fd(root_fd)
    finally:
        os.close(root_fd)


@_serialized_export_mutation
def clear_thread_export_root(
    output_dir: Path,
    *,
    trusted_root: Path | None = None,
) -> bool:
    """Remove exporter-owned content from one target, keep unrelated entries, and report whether any was removed."""
    root_fd = _open_owned_export_root(
        output_dir,
        create=False,
        trusted_root=trusted_root,
    )
    if root_fd is None:
        return False
    try:
        removed = False
        for name in os.listdir(root_fd):  # noqa: PTH208 - root_fd pins the directory
            if name == _ROOT_MARKER_FILENAME:
                continue
            removed = _remove_reconciliation_room(root_fd, output_dir, name) or removed
        if removed:
            _fsync_directory_fd(root_fd)
        return removed
    finally:
        os.close(root_fd)


def _differs_only_in_exported_at(existing: bytes, data: bytes) -> bool:
    """Return whether two serialized threads match outside their per-pass exported_at lines, without copying either."""
    old = _EXPORTED_AT_LINE.search(existing)
    new = _EXPORTED_AT_LINE.search(data)
    if old is None or new is None:
        return existing == data
    old_view, new_view = memoryview(existing), memoryview(data)
    return old_view[: old.start()] == new_view[: new.start()] and old_view[old.end() :] == new_view[new.end() :]


@_serialized_export_mutation
def write_thread_payload(
    output_dir: Path,
    room: ThreadExportRoom,
    thread_id: str,
    payload: dict[str, object],
    *,
    trusted_root: Path | None = None,
) -> _WrittenThread:
    """Write one thread payload built by ``thread_payload`` when changed; return whether it replaced the file, and the file's index entry."""
    data = yaml_io.safe_dump(payload, default_flow_style=False, sort_keys=False, allow_unicode=True, encoding="utf-8")
    if len(data) > _MAX_THREAD_FILE_BYTES:
        msg = f"Thread {thread_id} is too large to export: its file passes {_MAX_THREAD_FILE_BYTES >> 20} MiB"
        raise RuntimeError(msg)
    root_fd = _open_owned_export_root(
        output_dir,
        create=True,
        trusted_root=trusted_root,
    )
    if root_fd is None:
        msg = f"Failed to create thread export root: {output_dir}"
        raise RuntimeError(msg)
    try:
        room_fd = _open_room_directory(root_fd, output_dir, room, create=True)
    finally:
        os.close(root_fd)
    if room_fd is None:
        msg = f"Failed to create thread export room directory: {room.key}"
        raise RuntimeError(msg)
    try:
        filename = f"{_safe_path_segment(thread_id)}.yaml"
        # Compare bytes rather than parse them, so even a thread too long for the bounded parser is not rewritten unchanged.
        # A larger existing file has changed, so the read stops just past the new export's size, even above the read cap.
        existing = _read_bytes_at(room_fd, filename, max_bytes=len(data) + _EXPORTED_AT_SLACK_BYTES)
        replaced = existing is None or not _differs_only_in_exported_at(existing, data)
        if replaced:
            _atomic_write_at(room_fd, filename, data)
        return _WrittenThread(replaced=replaced, index_entry=_written_index_entry(room_fd, filename, payload))
    finally:
        os.close(room_fd)
