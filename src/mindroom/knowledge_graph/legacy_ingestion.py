"""Knowledge-graph ingestion progress earlier releases kept as run keys in creation order."""

from __future__ import annotations

import json
import sqlite3
import stat
from functools import cache, partial
from typing import TYPE_CHECKING, Any, NamedTuple

from mindroom.durable_write import write_json_file_durable
from mindroom.history.session_runs import matrix_turns, start_seq
from mindroom.knowledge_graph.scope import graph_name_for_state_root, graph_scope_for_instance
from mindroom.logging_config import get_logger
from mindroom.requester_identity import agent_instances
from mindroom.session_storage.agent_storage import agent_session_database_path
from mindroom.session_storage.store import AmbiguousConversationDatabaseError, open_prepared_conversation_store

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence
    from pathlib import Path

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.knowledge_graph.ingestion import IngestionSessionState
    from mindroom.knowledge_graph.scope import GraphScope
    from mindroom.session_storage.store import ConversationStore, LoggedRun

__all__ = ["has_legacy_ingestion_markers", "migrate_ingestion_progress", "released_ingestion_markers"]

# A released ingestion marker is `[created_at, run_id, piece]`.
_RELEASED_MARKER_LENGTH = 3
logger = get_logger(__name__)

type _MarkerTranslator = Callable[[Mapping[str, Sequence[int | str]], Sequence[LoggedRun]], dict[str, list[int]] | None]


def migrate_ingestion_progress(
    runtime_paths: RuntimePaths,
    config: Config,
    new_session_state: Callable[[], IngestionSessionState],
    translate_markers: _MarkerTranslator,
    *,
    blockers: list[str] | None = None,
    defer: bool = False,
) -> int:
    """Convert the legacy progress files, resolving graphs only once a file needs migration."""
    pending = [] if blockers is None else blockers
    directory = runtime_paths.storage_root / "knowledge_graph" / "ingestion"
    if defer:
        _report_deferred_graph_progress(directory, pending)
        return 0

    listing_failures: list[str] = []

    @cache
    def configured_scopes() -> dict[str, GraphScope | OSError | None]:
        return _migration_scopes(config, runtime_paths, pending, listing_failures)

    unresolved_history = False
    migrated = 0
    for path, state, legacy in _legacy_graphs(directory, pending):
        history = sum(entry.old_marker for entry in legacy.values())
        scopes = configured_scopes() if state is None or history else {}
        active = path.stem in scopes
        if state is None:
            if active:
                pending.append(f"knowledge_graph: could not read {path}")
            else:
                unresolved_history = True
            continue
        scope = scopes.get(path.stem)
        history_unresolved = history > 0 and scope is None
        unresolved_history |= history_unresolved
        if isinstance(scope, OSError):
            pending.append(f"knowledge_graph: could not read the private owner for {path.stem}")
            logger.warning(
                "Knowledge graph migration could not read the private owner",
                graph=path.stem,
                error=str(scope),
            )
            scope = None
        elif active and history_unresolved:
            pending.append(f"knowledge_graph: unresolved shared-workspace legacy cursors in {path.stem}")
            logger.warning(
                "Knowledge graph legacy cursors unresolved in a shared workspace",
                graph=path.stem,
                unresolved_count=history,
            )
        storage = _migration_storage(scope, config, runtime_paths, pending) if scope is not None else None
        changed = _convert_graph_progress(path, legacy, storage, new_session_state, translate_markers, pending)
        if _save_graph_progress(path, state, changed):
            migrated += len(changed)
        elif path.stem in configured_scopes():
            pending.append(f"knowledge_graph: could not save {path}")
    # Graph names are opaque: a failed private listing matters if a history cursor or unreadable file has no known scope.
    pending.extend(listing_failures if unresolved_history else ())
    return migrated


def _report_deferred_graph_progress(directory: Path, pending: list[str]) -> None:
    pending.extend(
        f"knowledge_graph: could not read {path}"
        if state is None
        else f"knowledge_graph: start with session_storage.backend=sqlite to convert {path}"
        for path, state, _ in _legacy_graphs(directory, pending)
    )


def _save_graph_progress(
    path: Path,
    state: dict[str, Any],
    changed: dict[str, dict[str, Any]],
) -> bool:
    if not changed:
        return True
    state["sessions"].update(changed)
    try:
        write_json_file_durable(path, state, strict_atomic_replace=True)
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
        logger.warning("Could not save migrated graph ingestion progress", path=str(path), error=str(exc))
        return False
    logger.info("Migrated knowledge graph ingestion progress", graph=path.stem, migrated_count=len(changed))
    return True


class _LegacySession(NamedTuple):
    entry: dict[str, Any]
    markers: dict[str, Any]
    old_marker: bool


def has_legacy_ingestion_markers(markers: object) -> bool:
    """Return whether any marker still needs the session log to convert."""
    return isinstance(markers, dict) and any(
        isinstance(marker, list) and len(marker) == _RELEASED_MARKER_LENGTH for marker in markers.values()
    )


def _legacy_sessions(sessions: dict[str, Any]) -> Iterator[tuple[str, _LegacySession]]:
    for session_id, entry in sessions.items():
        if not isinstance(entry, dict) or not isinstance(markers := (entry.get("markers") or {}), dict):
            continue
        old_marker = has_legacy_ingestion_markers(markers)
        if old_marker or "recheck_at" in entry:
            yield session_id, _LegacySession(entry, markers, old_marker)


def _legacy_graphs(
    directory: Path,
    blockers: list[str],
) -> Iterator[tuple[Path, dict[str, Any] | None, dict[str, _LegacySession]]]:
    try:
        if not all(stat.S_ISDIR(path.lstat().st_mode) for path in (directory.parent, directory)):
            return
        # Path.glob suppresses scan errors, making unreadable directories look empty.
        paths = sorted(path for path in directory.iterdir() if path.name.endswith(".json"))
    except (FileNotFoundError, NotADirectoryError):
        return
    except OSError as exc:
        blockers.append(f"knowledge_graph: cannot list {directory}")
        logger.warning("Knowledge graph migration could not list ingestion files", path=str(directory), error=str(exc))
        return
    for path in paths:
        try:
            if (result := _read_legacy_graph(path)) is not None:
                yield path, *result
        except (FileNotFoundError, NotADirectoryError):
            continue
        except (OSError, ValueError, RecursionError) as exc:
            logger.warning("Knowledge graph migration skipped a file", path=str(path), error_type=type(exc).__name__)
            if isinstance(exc, OSError):
                yield path, None, {}


def _read_legacy_graph(path: Path) -> tuple[dict[str, Any], dict[str, _LegacySession]] | None:
    if not stat.S_ISREG(path.lstat().st_mode):
        return None
    state = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(state, dict) or not isinstance(sessions := state.get("sessions"), dict):
        logger.warning("Invalid knowledge graph ingestion progress", path=str(path))
        return None
    return (state, legacy) if (legacy := dict(_legacy_sessions(sessions))) else None


def _migration_scopes(
    config: Config,
    runtime_paths: RuntimePaths,
    pending: list[str],
    listing_failures: list[str],
) -> dict[str, GraphScope | OSError | None]:
    scopes: dict[str, GraphScope | OSError | None] = {}

    def on_scope_error(agent: str, state_root: Path | None, error: OSError) -> None:
        if state_root is None:
            listing_failures.append(f"knowledge_graph: could not list instances of {agent}")
        else:
            # The hash identifies a candidate cursor without treating the failed scope as proof of ownership.
            scopes[graph_name_for_state_root(state_root, config, runtime_paths)] = error

    for agent in config.agents:
        try:
            instances = agent_instances(config, runtime_paths, [agent], on_scope_error=partial(on_scope_error, agent))
        except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
            if isinstance(exc, OSError | sqlite3.Error):
                listing_failures.append(f"knowledge_graph: could not list instances of {agent}")
            logger.warning("Knowledge graph migration could not list agent instances", agent=agent, error=str(exc))
            continue
        for name, requester in instances:
            try:
                scope = graph_scope_for_instance(name, requester, config, runtime_paths)
            except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
                if isinstance(exc, OSError | sqlite3.Error):
                    pending.append(f"knowledge_graph: could not resolve scope for {name}")
                logger.warning("Knowledge graph migration skipped an agent scope", agent=name, error=str(exc))
                continue
            graph = scope.graph_name
            previous = scopes.setdefault(graph, scope)
            if previous != scope and not isinstance(previous, OSError):
                scopes[graph] = None
    return scopes


def _migration_storage(
    scope: GraphScope,
    config: Config,
    runtime_paths: RuntimePaths,
    pending: list[str],
) -> ConversationStore | None:
    try:
        path = agent_session_database_path(scope.agent_name, config, runtime_paths, scope.execution_identity)
        if (storage := open_prepared_conversation_store(path)) is not None:
            return storage
        logger.warning("Knowledge graph migration could not find the session database", graph=scope.graph_name)
    except (OSError, TypeError, ValueError, RuntimeError, sqlite3.Error) as exc:
        if isinstance(exc, OSError | sqlite3.Error | AmbiguousConversationDatabaseError):
            pending.append(f"knowledge_graph: could not read the session database for {scope.graph_name}")
        logger.warning(
            "Knowledge graph migration could not read the session database",
            graph=scope.graph_name,
            error=str(exc),
        )
    return None


def _convert_graph_progress(
    path: Path,
    legacy: dict[str, _LegacySession],
    storage: ConversationStore | None,
    new_session_state: Callable[[], IngestionSessionState],
    translate_markers: _MarkerTranslator,
    pending: list[str],
) -> dict[str, dict[str, Any]]:
    changed = {}
    for session_id, candidate in legacy.items():
        entry, markers, old_marker = candidate
        if old_marker:
            if storage is None:
                continue
            try:
                current = translate_markers(markers, matrix_turns(storage, session_id))
            except Exception as exc:
                # Only active graphs receive a storage handle. Preserve their retryable failures.
                if isinstance(exc, OSError | sqlite3.Error):
                    pending.append(f"knowledge_graph: could not read session {session_id} for {path.stem}")
                # Like the runtime reader, isolate any decode failure to the session whose rows we read.
                logger.warning(
                    "Knowledge graph migration skipped a session",
                    path=str(path),
                    session_id=session_id,
                    error_type=type(exc).__name__,
                )
                continue
            if current is None:
                logger.warning("Knowledge graph migration skipped a session with mixed marker formats", path=str(path))
                continue
            markers = current
        changed[session_id] = {**{k: entry.get(k, v) for k, v in new_session_state().items()}, "markers": markers}
    return changed


# LEGACY_COMPAT: Knowledge-graph ingestion progress kept as run keys.
# Legacy format: A conversation's entry in `knowledge_graph/ingestion/<graph>.json` whose `markers` map each episode
# kind to `[created_at, run_id, piece]`, the run key of the last run ingested and how many of its lines were covered
# (`RUN_DONE` when all), with a `recheck_at` time; a kind without a marker had every run new. The current markers
# are `[seq, piece]`.
# Last legacy release: v2026.10.725; replacement: the next release keeps the log place of that run in each marker.
# Handling: At startup (or on the next conversation read), each kind's marker M becomes `[place, RUN_DONE]`, the place
# before the first completed turn whose `(created_at, run_id)` is after M, or not before it when M stopped part-way
# through a split run, so that run is rendered again from its start and its done pieces repeat once, repeating their
# extraction; a kind without a marker starts at the log's beginning, and an entry with no marker at all starts as a
# conversation first seen does. The converted entries are saved in one progress write. No turn the released code
# had not ingested is lost. A turn it skipped, one that sorted before an ingested turn created in the same second, is
# not guaranteed to be recovered. An ingested turn is rendered again when an uningested one precedes it in the log,
# which repeats its extraction cost and can add provenance, since episodes carry no stable id.
# A configured peer sharing the state root or a sibling database prevents startup and the worker from guessing
# which log the cursor names. If the worker cannot check for siblings, the cursor also stays unchanged.
# Coverage: tests/test_knowledge_graph_ingestion.py::test_released_progress_ingests_only_the_turns_after_its_markers,
# tests/test_knowledge_graph_ingestion.py::test_released_progress_part_way_through_a_run_renders_it_again, and
# tests/test_startup_convergence.py::test_background_passes_preserve_ambiguous_legacy_cursors_across_restarts.
def released_ingestion_markers(
    markers: Mapping[str, Sequence[int | str]],
    turns: Sequence[LoggedRun],
    *,
    kinds: Sequence[str],
    run_done: int,
) -> dict[str, list[int]] | None:
    """Return the current markers of every kind for released ``markers``, or None when they are current or empty."""
    if not markers or any(len(marker) != _RELEASED_MARKER_LENGTH for marker in markers.values()):
        return None
    return {
        kind: [_released_place(marker, turns, run_done) if (marker := markers.get(kind)) else 0, run_done]
        for kind in kinds
    }


def _released_place(marker: Sequence[int | str], turns: Sequence[LoggedRun], run_done: int) -> int:
    """Return the place after the turns a released marker covers: up to its run, and that run once it was done.

    Part-way through a split run, that run is rendered again from its start.
    """
    key = (int(marker[0]), str(marker[1]))
    if int(marker[2]) >= run_done:
        return start_seq(turns, older=lambda run: (run.created_at, run.run_id) <= key)
    return start_seq(turns, older=lambda run: (run.created_at, run.run_id) < key)
