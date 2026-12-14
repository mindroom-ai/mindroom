"""Durable file-write helpers."""

from __future__ import annotations

import json
import os
from collections import OrderedDict
from pathlib import Path
from stat import S_IMODE
from tempfile import NamedTemporaryFile
from threading import Lock
from typing import TYPE_CHECKING, cast

from mindroom.constants import safe_replace

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = [
    "OverrideRecord",
    "create_directory_durable",
    "fsync_directory_durable",
    "load_cached_override_records",
    "write_bounded_override_records",
    "write_json_file_durable",
    "write_override_records",
]

type OverrideRecord = dict[str, str]
_override_load_cache: dict[Path, tuple[int, dict[str, OverrideRecord]]] = {}
_MAX_DURABLE_DIRECTORY_IDENTITIES = 4096
_DIRECTORY_FSYNC_SUPPORTED = os.name != "nt"
_durable_directory_identities: OrderedDict[Path, tuple[int, int]] = OrderedDict()
_durable_directory_identities_lock = Lock()


def create_directory_durable(path: Path, *, mode: int) -> None:
    """Create one directory and durably publish it when directory fsync is available."""
    path.mkdir(mode=mode, parents=True, exist_ok=True)
    stat = _apply_directory_mode(path, mode)
    identity = (stat.st_dev, stat.st_ino)
    with _durable_directory_identities_lock:
        if _durable_directory_identities.get(path) == identity:
            _durable_directory_identities.move_to_end(path)
            return
    fsync_directory_durable(path)
    fsync_directory_durable(path.parent)
    with _durable_directory_identities_lock:
        _durable_directory_identities[path] = identity
        _durable_directory_identities.move_to_end(path)
        if len(_durable_directory_identities) > _MAX_DURABLE_DIRECTORY_IDENTITIES:
            _durable_directory_identities.popitem(last=False)


def _apply_directory_mode(path: Path, mode: int) -> os.stat_result:
    """Apply one directory mode without following a link that replaced the directory.

    Directories under worker-mounted roots can be swapped for links by worker code, so the
    mode is read and set through a descriptor that refuses a link at the final component.
    A directory already at the mode is left alone, so a reader of a read-only mount is not
    forced to write.
    """
    if not _DIRECTORY_FSYNC_SUPPORTED:
        path.chmod(mode)
        return path.stat()
    directory_fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        directory_stat = os.fstat(directory_fd)
        if S_IMODE(directory_stat.st_mode) != mode:
            os.fchmod(directory_fd, mode)
        return directory_stat
    finally:
        os.close(directory_fd)


def _replace_file_durable(source: Path, target: Path) -> None:
    """Atomically replace one file and durably publish it when directory fsync is available."""
    source.replace(target)
    fsync_directory_durable(target.parent)


def write_json_file_durable(
    path: Path,
    payload: object,
    *,
    temp_dir: Path | None = None,
    strict_atomic_replace: bool = False,
    indent: int | None = None,
    sort_keys: bool = False,
    trailing_newline: bool = False,
) -> None:
    """Write JSON through an fsynced temp file, durable replacement, and directory fsync."""
    directory = temp_dir or path.parent
    path.parent.mkdir(parents=True, exist_ok=True)
    if directory != path.parent:
        directory.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=directory,
            prefix=f"{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temp_file:
            temp_path = directory / Path(temp_file.name).name
            json.dump(payload, temp_file, indent=indent, sort_keys=sort_keys)
            if trailing_newline:
                temp_file.write("\n")
            temp_file.flush()
            os.fsync(temp_file.fileno())
        if strict_atomic_replace:
            _replace_file_durable(temp_path, path)
        else:
            safe_replace(temp_path, path)
            _fsync_directory(path.parent)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def load_cached_override_records(
    path: Path,
    is_valid: Callable[[str, dict[object, object]], bool],
    only: str | None = None,
    *,
    for_update: bool = False,
) -> dict[str, OverrideRecord]:
    """Load records, caching only successful reads; writers require an uncached, readable snapshot."""
    try:
        mtime_ns = path.stat().st_mtime_ns
        cached = None if for_update else _override_load_cache.get(path)
        if cached is not None and cached[0] == mtime_ns:
            return _copy_override_records(cached[1], only)
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError, RecursionError) as exc:
        if for_update:
            msg = "Could not read the override store."
            raise OSError(msg) from exc
        return {}
    if not isinstance(data, dict):
        if for_update:
            msg = "Override store must contain a JSON object."
            raise OSError(msg)
        return {}
    records = {
        record_id: cast("OverrideRecord", record)
        for record_id, record in data.items()
        if isinstance(record_id, str) and isinstance(record, dict) and is_valid(record_id, record)
    }
    _override_load_cache[path] = (mtime_ns, records)
    return _copy_override_records(records, only)


def _copy_override_records(records: dict[str, OverrideRecord], only: str | None) -> dict[str, OverrideRecord]:
    """Return mutable records without exposing the cache's nested dictionaries."""
    wanted = records if only is None else records.keys() & {only}
    return {record_id: records[record_id].copy() for record_id in wanted}


def write_bounded_override_records(
    path: Path,
    records: dict[str, OverrideRecord],
    *,
    max_records: int,
) -> None:
    """Prune and durably replace one bounded override record file."""
    if len(records) > max_records:
        newest = sorted(records.items(), key=lambda item: item[1].get("set_at", ""), reverse=True)
        records = dict(newest[:max_records])
    write_override_records(path, records)


def write_override_records(path: Path, records: dict[str, OverrideRecord]) -> None:
    """Durably replace one override record file without evicting active records."""
    write_json_file_durable(path, records, indent=2, sort_keys=True)
    _override_load_cache.pop(path, None)


def _fsync_directory(directory: Path) -> None:
    """Best-effort flush of one directory entry after replace/copy fallback."""
    try:
        directory_fd = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        try:
            os.fsync(directory_fd)
        except OSError:
            return
    finally:
        os.close(directory_fd)


def fsync_directory_durable(directory: Path) -> None:
    """Flush one supported directory update and propagate durability failures."""
    if not _DIRECTORY_FSYNC_SUPPORTED:
        return
    # O_DIRECTORY fails fast on a FIFO swapped in at the name instead of blocking the open.
    directory_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)
