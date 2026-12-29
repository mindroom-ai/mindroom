"""Auto-flush state earlier releases wrote: the reply path's queue file, and progress and note tags in creation order."""

from __future__ import annotations

import json
import sqlite3
import stat
from typing import TYPE_CHECKING, Any

from mindroom.durable_write import write_json_file_durable
from mindroom.history.session_runs import matrix_turns, start_seq
from mindroom.logging_config import get_logger
from mindroom.runtime_env_policy import SESSION_STORAGE_PATH_ENV
from mindroom.session_storage.agent_storage import configured_progress_databases, open_progress_database
from mindroom.session_storage.schema import TableNames

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence
    from pathlib import Path

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.memory.auto_flush import FlushConversationState
    from mindroom.session_storage.store import ConversationStore, LoggedRun

__all__ = [
    "migrate_auto_flush_progress",
    "needs_legacy_flush_history",
    "released_note_covers",
    "released_note_turns",
    "remove_legacy_flush_queue",
]

_QUEUE_FILENAMES = ("memory_flush_state.json", "memory_flush_state.json.tmp")
# The released tag's spelling, which stays as released whatever the current tag becomes.
_RELEASED_TAG_PREFIX = "[auto_flush:"
logger = get_logger(__name__)


def migrate_auto_flush_progress(
    path: Path,
    runtime_paths: RuntimePaths,
    config: Config,
    new_conversation: Callable[[], FlushConversationState],
    *,
    blockers: list[str] | None = None,
    defer: bool = False,
) -> int:
    """Remove the old queue and convert resolvable cursors, or report the pending work."""
    _prepare_legacy_flush_queue(runtime_paths.storage_root, blockers, defer=defer)
    try:
        try:
            if stat.S_ISLNK(path.parent.lstat().st_mode) or not stat.S_ISREG(path.lstat().st_mode):
                return 0
        except (FileNotFoundError, NotADirectoryError):
            return 0
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, RecursionError):
            state = None
        if not isinstance(state, dict) or not isinstance(state.get("scopes"), dict):
            logger.warning("Invalid memory auto-flush progress", path=str(path))
            return 0
        legacy = _legacy_flush_entries(state["scopes"])
        if defer:
            if blockers is not None and any(legacy.values()):
                blockers.append(f"auto_flush: start with session_storage.backend=sqlite to convert {path}")
            return 0
        migrated = _migrate_flush_scopes(
            state,
            legacy,
            config,
            runtime_paths,
            new_conversation,
            blockers,
        )
        if migrated:
            write_json_file_durable(path, state, strict_atomic_replace=True)
            logger.info("Migrated memory auto-flush progress", migrated_count=migrated)
    except (OSError, TypeError, ValueError, RuntimeError, sqlite3.Error) as exc:
        if blockers is not None:
            blockers.append(f"auto_flush: could not migrate {path}")
        logger.warning("Could not migrate memory auto-flush progress", path=str(path), error_type=type(exc).__name__)
        return 0
    return migrated


def _prepare_legacy_flush_queue(storage_root: Path, blockers: list[str] | None, *, defer: bool) -> None:
    if not defer:
        try:
            remove_legacy_flush_queue(storage_root)
        except OSError as exc:
            if blockers is not None:
                blockers.append("auto_flush: could not remove legacy queue")
            logger.warning("Could not remove the legacy memory auto-flush queue", error_type=type(exc).__name__)
        return
    if blockers is None:
        return
    for name in _QUEUE_FILENAMES:
        path = storage_root / name
        try:
            path.lstat()
        except (FileNotFoundError, NotADirectoryError):
            continue
        except OSError:
            blockers.append(f"auto_flush: could not inspect {path}")
        else:
            blockers.append(f"auto_flush: start with session_storage.backend=sqlite to remove {path}")


def needs_legacy_flush_history(entry: Mapping[str, object]) -> bool:
    """Return whether a released cursor needs the session log to convert."""
    marker = entry.get("marker")
    return isinstance(marker, list) and bool(marker) and entry.get("seq") is None


def _retired_database_path(key: str, runtime_paths: RuntimePaths, config: Config) -> Path | None:
    prefix, _, name = key.partition("/")
    if (
        prefix == "agents"
        and name not in {"", ".", ".."}
        and "/" not in name
        and "\\" not in name
        and name not in config.agents
        and runtime_paths.env_value(SESSION_STORAGE_PATH_ENV) is None
    ):
        agents = runtime_paths.storage_root / "agent_state" / "agents"
        root = agents / name
        try:
            if stat.S_ISDIR(agents.lstat().st_mode) and stat.S_ISDIR(root.lstat().st_mode):
                return TableNames(name).database_path(root)
        except (OSError, ValueError):
            pass  # This historical root has no provable location.
    return None


def _legacy_flush_entries(scopes: dict[str, Any]) -> dict[str, dict[str, dict[str, Any]]]:
    return {
        key: {
            sid: entry
            for sid, entry in conversations.items()
            if isinstance(entry, dict) and ("marker" in entry or "recheck_at" in entry)
        }
        for key, conversations in scopes.items()
        if isinstance(conversations, dict)
    }


def _migrate_flush_scopes(
    state: dict[str, Any],
    legacy: dict[str, dict[str, dict[str, Any]]],
    config: Config,
    runtime_paths: RuntimePaths,
    new_conversation: Callable[[], FlushConversationState],
    blockers: list[str] | None,
) -> int:
    configured = (
        configured_progress_databases(config, runtime_paths)
        if any(needs_legacy_flush_history(entry) for entries in legacy.values() for entry in entries.values())
        else None
    )

    migrated = 0
    for key, entries in legacy.items():
        storage = None
        live = False
        if configured is not None and any(map(needs_legacy_flush_history, entries.values())):
            path = configured.paths.get(key)
            if configured.unresolved_shared_root or (
                path is None and (key in configured.paths or configured.unlisted_private_key(key))
            ):
                blocker = f"auto_flush: cannot verify the session database owner for {key}"
                if blockers is not None:
                    blockers.append(blocker)
                logger.warning(blocker)
            else:
                live = path is not None
                if path is None:
                    path = _retired_database_path(key, runtime_paths, config)
                if path is not None:
                    storage = open_progress_database(
                        path,
                        f"auto_flush: could not open the session database for {key}",
                        blockers if live else None,
                    )
        changed = _convert_flush_entries(entries, storage, new_conversation, blockers if live else None)
        state["scopes"][key].update(changed)
        migrated += len(changed)
    return migrated


def _convert_flush_entries(
    entries: dict[str, dict[str, Any]],
    storage: ConversationStore | None,
    new_conversation: Callable[[], FlushConversationState],
    blockers: list[str] | None,
) -> dict[str, dict[str, Any]]:
    changed = {}
    for session_id, entry in entries.items():
        seq = entry.get("seq")
        if "marker" in entry and not isinstance(entry["marker"], list):
            logger.warning("Memory auto-flush migration skipped a malformed marker", session_id=session_id)
            continue
        # An empty marker becomes the current unstarted cursor; the worker applies its live start time on first read.
        if needs_legacy_flush_history(entry):
            if storage is None:
                continue
            try:
                seq = _released_flush_start(entry, matrix_turns(storage, session_id))
            except Exception as exc:
                if blockers is not None and isinstance(exc, OSError | sqlite3.Error):
                    blockers.append(f"auto_flush: could not read the session log for {session_id}")
                # Like the runtime reader, isolate any decode failure to the session whose rows we read.
                logger.warning(
                    "Memory auto-flush migration skipped a session",
                    session_id=session_id,
                    error_type=type(exc).__name__,
                )
                continue
        changed[session_id] = {**{k: entry.get(k, v) for k, v in new_conversation().items()}, "seq": seq}
    return changed


# LEGACY_COMPAT: Push-model auto-flush queue file.
# Legacy format: `memory_flush_state.json`, and the `.tmp` copy a crash mid-write left, in the storage root, where each reply marked its session dirty for the worker.
# Last legacy release: v2026.10.335; replacement: v2026.10.336 reads stored conversations and keeps per-conversation progress in `tracking/memory_auto_flush.json`.
# Handling: both files are deleted at startup (or when progress is first created); queued turns are not flushed, and no earlier conversation is flushed again.
# Coverage: tests/test_memory_auto_flush.py::test_the_first_pass_removes_the_old_queue_and_flushes_only_later_turns.
def remove_legacy_flush_queue(storage_root: Path) -> None:
    """Delete the old auto-flush queue, which the progress file replaces."""
    for name in _QUEUE_FILENAMES:
        (storage_root / name).unlink(missing_ok=True)


# LEGACY_COMPAT: Memory auto-flush progress kept as the run key of the last turn flushed.
# Legacy format: A conversation's entry in `tracking/memory_auto_flush.json` with a `marker` list, the
# `[created_at, run_id]` of the last turn flushed or given up in creation order (empty before the first flush), and
# a `recheck_at` time; the current entry keeps `seq` instead.
# Last legacy release: v2026.10.725; replacement: the next release keeps the log place of that turn as `seq`.
# Handling: At configured startup, a marker M becomes the place before the first completed
# turn whose `(created_at, run_id)` is after M, saved in one progress write; an empty marker
# starts like a conversation first seen. No turn the released code had not flushed is lost. A turn it skipped, one
# that sorted before a flushed turn created in the same second, is not guaranteed to be recovered, since the marker
# cannot tell it from one flushed normally. A flushed turn is read once more when an unflushed one precedes it in the
# log, between turns created in the same second, so one extraction can repeat facts. An entry
# held back for an approval is read again once that turn's approval ends and saves it, which updates the conversation.
# If startup cannot prove ownership or read the DB, the worker leaves the cursor untouched until a repaired restart.
# Coverage: tests/test_memory_auto_flush.py::test_released_progress_reads_only_the_turns_after_its_marker,
# tests/test_memory_auto_flush.py::test_released_progress_that_never_flushed_starts_like_a_conversation_first_seen,
# tests/test_memory_auto_flush.py::test_legacy_flush_retries_on_startup_after_a_sessions_directory_listing_error, and
# tests/test_startup_convergence.py::test_background_passes_preserve_ambiguous_legacy_cursors_across_restarts.
def _released_flush_start(entry: Mapping[str, Any], turns: Sequence[LoggedRun]) -> int | None:
    """Return the place a released entry's unflushed turns follow, or None when it is current or never flushed."""
    marker = entry.get("marker")
    if not isinstance(marker, list) or not marker:
        return None
    key = (int(marker[0]), str(marker[1]))
    return start_seq(turns, older=lambda run: (run.created_at, run.run_id) <= key)


# LEGACY_COMPAT: Memory auto-flush notes tagged with the last turn of their batch.
# Legacy format: A daily-note entry starting `[auto_flush:<session_id>:<run_id>]`, naming the last turn of a batch
# taken in creation order; current notes start `[auto_flush:<session_id>@<seq>]`.
# Last legacy release: v2026.10.725; replacement: the next release tags each note with its last turn's log place.
# Handling: A note written before its progress was saved covers the pending turns whose `(created_at, run_id)` is at
# most its run's and whose place in the log is at most its run's, the turns its batch had read, so neither a retry nor
# the progress conversion writes it again. A turn created after it but placed earlier, or created before it but
# completed after it, such as one approved after the upgrade, is still flushed.
# Coverage: tests/test_memory_auto_flush.py::test_a_released_note_keeps_its_turn_from_being_flushed_again,
# tests/test_memory_auto_flush.py::test_a_turn_completed_after_a_released_note_is_flushed_once.
def released_note_turns(notes: Iterable[str], session_id: str, turns: Sequence[LoggedRun]) -> list[LoggedRun]:
    """Return the turns among ``turns`` that a released note of the conversation names."""
    prefix = f"{_RELEASED_TAG_PREFIX}{session_id}:"
    named = {note[len(prefix) :].partition("]")[0] for note in notes if note.startswith(prefix)}
    return [turn for turn in turns if turn.run.run_id in named]


def released_note_covers(named: Sequence[LoggedRun], turn: LoggedRun) -> bool:
    """Return whether a released note naming one of ``named`` covers ``turn``: at most its run in both orders."""
    key = (turn.run.created_at, turn.run.run_id)
    return any(key <= (note.run.created_at, note.run.run_id) and turn.seq <= note.seq for note in named)
