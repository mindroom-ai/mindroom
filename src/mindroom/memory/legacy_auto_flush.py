"""Auto-flush state earlier releases wrote: the reply path's queue file, and progress and note tags in creation order."""

from __future__ import annotations

import json
import sqlite3
import stat
from functools import partial
from typing import TYPE_CHECKING, Any

from mindroom.durable_write import write_json_file_durable
from mindroom.history.session_runs import matrix_turns, start_seq
from mindroom.logging_config import get_logger
from mindroom.runtime_env_policy import SESSION_STORAGE_PATH_ENV
from mindroom.session_storage.agent_storage import agent_session_database_path
from mindroom.session_storage.schema import TableNames
from mindroom.session_storage.store import AmbiguousConversationDatabaseError, open_prepared_conversation_store
from mindroom.tool_system.worker_routing import private_instances_root_path

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence
    from pathlib import Path

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.memory.auto_flush import FlushConversationState, FlushScope
    from mindroom.session_storage.store import ConversationStore, LoggedRun

__all__ = [
    "migrate_auto_flush_progress",
    "needs_legacy_flush_history",
    "released_flush_start",
    "released_note_covers",
    "released_note_turns",
    "remove_legacy_flush_queue",
]

_QUEUE_FILENAMES = ("memory_flush_state.json", "memory_flush_state.json.tmp")
# The released tag's spelling, which stays as released whatever the current tag becomes.
_RELEASED_TAG_PREFIX = "[auto_flush:"
logger = get_logger(__name__)

type _ScopeDiscovery = Callable[
    [Config, RuntimePaths, list[str], Callable[[Path | None, OSError], None]],
    list[FlushScope],
]


def migrate_auto_flush_progress(
    path: Path,
    runtime_paths: RuntimePaths,
    config: Config,
    scopes_for_agents: _ScopeDiscovery,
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
        state = json.loads(path.read_text(encoding="utf-8"))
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
            scopes_for_agents,
            new_conversation,
            blockers,
        )
        if migrated:
            write_json_file_durable(path, state, strict_atomic_replace=True)
            logger.info("Migrated memory auto-flush progress", migrated_count=migrated)
    except (OSError, TypeError, ValueError, RuntimeError, sqlite3.Error) as exc:
        if blockers is not None and isinstance(exc, OSError | sqlite3.Error):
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


def _migration_database_path(
    key: str,
    scope: FlushScope | None,
    runtime_paths: RuntimePaths,
    config: Config,
) -> Path:
    if scope is not None:
        return agent_session_database_path(scope.agent_name, config, runtime_paths, scope.execution_identity)

    prefix, _, name = key.partition("/")
    if (
        prefix == "agents"
        and name not in {"", ".", ".."}
        and "/" not in name
        and "\\" not in name
        and name not in config.agents
        and runtime_paths.env_value(SESSION_STORAGE_PATH_ENV) is None
    ):
        agents = runtime_paths.storage_root / "agents"
        root = agents / name
        if not agents.is_symlink() and not root.is_symlink():
            return TableNames(name).database_path(root)
    msg = "Cannot verify the session database location"
    raise ValueError(msg)


def _flush_migration_storage(
    key: str,
    scope: FlushScope | None,
    runtime_paths: RuntimePaths,
    config: Config,
    blockers: list[str] | None,
) -> ConversationStore | None:
    try:
        path = _migration_database_path(key, scope, runtime_paths, config)
        storage = open_prepared_conversation_store(path)
        if storage is not None:
            return storage
        logger.warning("Memory auto-flush migration could not find the session database", scope=key)
    except (OSError, ValueError, TypeError, RuntimeError, sqlite3.Error) as exc:
        if (
            blockers is not None
            and scope is not None
            and isinstance(exc, OSError | sqlite3.Error | AmbiguousConversationDatabaseError)
        ):
            blockers.append(f"auto_flush: could not open the session database for {key}")
        logger.warning("Memory auto-flush migration could not read the session database", scope=key, error=str(exc))
    return None


def _migration_scopes(
    config: Config,
    runtime_paths: RuntimePaths,
    scopes_for_agents: _ScopeDiscovery,
    history_keys: set[str],
    blockers: list[str] | None,
) -> dict[str, FlushScope | OSError | None]:
    pending = [] if blockers is None else blockers
    configured: dict[str, FlushScope | OSError | None] = {}
    private_root = private_instances_root_path(runtime_paths.storage_root)
    # Private state keys are `private_instances/<scope>/<agent_name>`, using the exact configured name.
    private_history_agents = {
        parts[2]
        for key in history_keys
        if len(parts := key.split("/")) == 3 and parts[0] == private_root.name and parts[1] not in {"", ".", ".."}
    }

    def on_scope_error(agent: str, state_root: Path | None, error: OSError) -> None:
        if state_root is None:
            pending.append(f"auto_flush: could not inspect the session scope for {agent}")
        elif (key := state_root.relative_to(private_root.parent).as_posix()) in history_keys:
            configured[key] = error

    for name, agent in config.agents.items():
        if agent.private is not None and name not in private_history_agents:
            continue
        try:
            scopes = scopes_for_agents(config, runtime_paths, [name], partial(on_scope_error, name))
        except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
            if isinstance(exc, OSError | sqlite3.Error):
                pending.append(f"auto_flush: could not inspect the session scope for {name}")
            logger.warning("Memory auto-flush migration skipped an agent scope", agent=name, error=str(exc))
            continue
        for scope in scopes:
            previous = configured.setdefault(scope.key, scope)
            if previous != scope and not isinstance(previous, OSError):
                configured[scope.key] = None
    return configured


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
    scopes_for_agents: _ScopeDiscovery,
    new_conversation: Callable[[], FlushConversationState],
    blockers: list[str] | None,
) -> int:
    history_keys = {key for key, entries in legacy.items() if any(map(needs_legacy_flush_history, entries.values()))}
    configured = (
        _migration_scopes(config, runtime_paths, scopes_for_agents, history_keys, blockers) if history_keys else {}
    )

    migrated = 0
    for key, entries in legacy.items():
        scope = configured.get(key)
        storage = None
        if isinstance(scope, OSError):
            if blockers is not None:
                blockers.append(f"auto_flush: could not read the private owner for {key}")
            logger.warning("Memory auto-flush migration could not read the private owner", scope=key, error=str(scope))
            scope = None
        elif history_count := sum(map(needs_legacy_flush_history, entries.values())):
            # A known but ambiguous scope must not fall back to the removed-agent path.
            if scope is None and key in configured:
                if blockers is not None:
                    blockers.append(f"auto_flush: unresolved shared-workspace legacy cursors in {key}")
                logger.warning(
                    "Memory auto-flush legacy cursors unresolved in a shared workspace",
                    scope=key,
                    unresolved_count=history_count,
                )
            else:
                storage = _flush_migration_storage(key, scope, runtime_paths, config, blockers)
        changed = _convert_flush_entries(entries, storage, new_conversation, blockers if scope is not None else None)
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
                seq = released_flush_start(entry, matrix_turns(storage, session_id))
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
# Handling: At startup (or on the next conversation read), a marker M becomes the place before the first completed
# turn whose `(created_at, run_id)` is after M, saved in one progress write; an empty marker
# starts like a conversation first seen. No turn the released code had not flushed is lost. A turn it skipped, one
# that sorted before a flushed turn created in the same second, is not guaranteed to be recovered, since the marker
# cannot tell it from one flushed normally. A flushed turn is read once more when an unflushed one precedes it in the
# log, between turns created in the same second, so one extraction can repeat facts. An entry
# held back for an approval is read again once that turn's approval ends and saves it, which updates the conversation.
# A configured peer sharing the state root or a sibling database prevents startup and the worker from guessing
# which log the cursor names. If checking for siblings fails with I/O, leave the cursor unchanged and retry next tick.
# Coverage: tests/test_memory_auto_flush.py::test_released_progress_reads_only_the_turns_after_its_marker,
# tests/test_memory_auto_flush.py::test_released_progress_that_never_flushed_starts_like_a_conversation_first_seen,
# tests/test_memory_auto_flush.py::test_legacy_flush_retries_a_sessions_directory_listing_error, and
# tests/test_startup_convergence.py::test_background_passes_preserve_ambiguous_legacy_cursors_across_restarts.
def released_flush_start(entry: Mapping[str, Any], turns: Sequence[LoggedRun]) -> int | None:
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
