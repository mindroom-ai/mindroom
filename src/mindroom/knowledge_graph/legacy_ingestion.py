"""Knowledge-graph ingestion progress earlier releases kept as run keys in creation order."""

from __future__ import annotations

import json
import sqlite3
from collections import defaultdict
from typing import TYPE_CHECKING, Any, NamedTuple

from mindroom.durable_write import write_json_file_durable
from mindroom.history.session_runs import matrix_turns, start_seq
from mindroom.knowledge_graph.scope import graph_scope_for_instance
from mindroom.logging_config import get_logger
from mindroom.requester_identity import agent_instances
from mindroom.session_storage.agent_storage import agent_session_database_path
from mindroom.session_storage.legacy_cursor_ownership import LegacyCursorOwnership
from mindroom.session_storage.store import open_prepared_conversation_store

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence
    from pathlib import Path

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.knowledge_graph.ingestion import IngestionSessionState
    from mindroom.knowledge_graph.scope import GraphScope
    from mindroom.session_storage.store import ConversationStore, LoggedRun

__all__ = ["migrate_ingestion_progress", "released_ingestion_markers"]

# A released ingestion marker is `[created_at, run_id, piece]`.
_RELEASED_MARKER_LENGTH = 3
logger = get_logger(__name__)

type _MarkerTranslator = Callable[[Mapping[str, Sequence[int | str]], Sequence[LoggedRun]], dict[str, list[int]] | None]


def migrate_ingestion_progress(
    runtime_paths: RuntimePaths,
    config: Config,
    new_session_state: Callable[[], IngestionSessionState],
    translate_markers: _MarkerTranslator,
) -> int:
    """Convert the legacy progress files, resolving graphs only once a file needs migration."""
    directory = runtime_paths.storage_root / "knowledge_graph" / "ingestion"
    scopes: dict[str, set[GraphScope]] | None = None
    migrated = 0
    for path, state, legacy in _legacy_graphs(directory):
        if scopes is None:
            scopes = _migration_scopes(config, runtime_paths)
        if path.stem not in scopes:
            logger.debug("Knowledge graph migration skipped an orphaned graph", graph=path.stem)
            continue
        candidates = scopes[path.stem]
        scope = next(iter(candidates)) if len(candidates) == 1 else None
        ownership = None
        storage = None
        if any(entry.old_marker for entry in legacy.values()):
            if scope is None:
                ownership = LegacyCursorOwnership.open(candidates, config, runtime_paths)
            else:
                storage = _migration_storage(scope, config, runtime_paths)
        changed = _convert_graph_progress(
            path,
            legacy,
            storage,
            new_session_state,
            translate_markers,
            scope=scope,
            ownership=ownership,
        )
        if ownership is not None:
            ownership.warn_unresolved(
                progress="knowledge graph",
                scope=path.stem,
                count=sum(entry.old_marker and session_id not in changed for session_id, entry in legacy.items()),
            )
        if changed:
            try:
                _save_graph_migration(path, state, changed)
            except (OSError, ValueError, RuntimeError) as exc:
                logger.warning("Could not save migrated graph ingestion progress", path=str(path), error=str(exc))
                continue
            migrated += len(changed)
            logger.info("Migrated knowledge graph ingestion progress", graph=path.stem, migrated_count=len(changed))
    return migrated


def _save_graph_migration(
    path: Path,
    state: dict[str, Any],
    changed: dict[str, tuple[str, dict[str, Any]]],
) -> None:
    moved: dict[str, dict[str, Any]] = defaultdict(dict)
    for session_id, (target, entry) in changed.items():
        if target == path.stem:
            state["sessions"][session_id] = entry
        else:
            moved[target][session_id] = entry
    # A crash can leave a duplicate, never a lost cursor. Existing destinations always win on retry.
    for target, entries in moved.items():
        destination = path.with_name(f"{target}.json")
        if destination.exists(follow_symlinks=False):
            if not destination.is_file(follow_symlinks=False):
                msg = f"Cannot merge into a non-regular progress file: {destination}"
                raise ValueError(msg)
            updated = json.loads(destination.read_bytes())
            if not isinstance(updated, dict) or not isinstance(updated.get("sessions"), dict):
                msg = f"Cannot merge into invalid ingestion progress: {destination}"
                raise ValueError(msg)
        else:
            updated = {"started_at": state.get("started_at", 0), "sessions": {}}
        sessions = updated["sessions"]
        if missing := {session_id: entry for session_id, entry in entries.items() if session_id not in sessions}:
            sessions.update(missing)
            write_json_file_durable(destination, updated, strict_atomic_replace=True)
        for session_id in entries:
            del state["sessions"][session_id]
    write_json_file_durable(path, state, strict_atomic_replace=True)


class _LegacySession(NamedTuple):
    entry: dict[str, Any]
    markers: dict[str, Any]
    old_marker: bool


def _legacy_sessions(sessions: dict[str, Any]) -> Iterator[tuple[str, _LegacySession]]:
    for session_id, entry in sessions.items():
        if not isinstance(entry, dict) or not isinstance(markers := (entry.get("markers") or {}), dict):
            continue
        old_marker = any(isinstance(m, list) and len(m) == _RELEASED_MARKER_LENGTH for m in markers.values())
        if old_marker or "recheck_at" in entry:
            yield session_id, _LegacySession(entry, markers, old_marker)


def _legacy_graphs(directory: Path) -> Iterator[tuple[Path, dict[str, Any], dict[str, _LegacySession]]]:
    try:
        if directory.parent.is_symlink() or directory.is_symlink() or not directory.is_dir():
            return
        # Path.glob suppresses scan errors, making unreadable directories look empty.
        paths = sorted(path for path in directory.iterdir() if path.name.endswith(".json"))
    except OSError as exc:
        logger.warning("Knowledge graph migration could not list ingestion files", path=str(directory), error=str(exc))
        return
    for path in paths:
        try:
            if not path.is_file(follow_symlinks=False):
                continue
            state = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(state, dict) or not isinstance(sessions := state.get("sessions"), dict):
                logger.warning("Invalid knowledge graph ingestion progress", path=str(path))
                continue
            if legacy := dict(_legacy_sessions(sessions)):
                yield path, state, legacy
        except (OSError, ValueError, RuntimeError) as exc:
            logger.warning("Knowledge graph migration skipped a file", path=str(path), error_type=type(exc).__name__)


def _migration_scopes(config: Config, runtime_paths: RuntimePaths) -> dict[str, set[GraphScope]]:
    scopes: dict[str, set[GraphScope]] = {}
    for agent in config.agents:
        try:
            instances = agent_instances(config, runtime_paths, [agent])
        except (OSError, ValueError, RuntimeError) as exc:
            logger.warning("Knowledge graph migration could not list agent instances", agent=agent, error=str(exc))
            continue
        for name, requester in instances:
            try:
                scope = graph_scope_for_instance(name, requester, config, runtime_paths)
            except (OSError, ValueError, RuntimeError) as exc:
                logger.warning("Knowledge graph migration skipped an agent scope", agent=name, error=str(exc))
                continue
            scopes.setdefault(scope.graph_name, set()).add(scope)
            scopes.setdefault(scope.progress_key, set()).add(scope)
    return scopes


def _migration_storage(scope: GraphScope, config: Config, runtime_paths: RuntimePaths) -> ConversationStore | None:
    try:
        path = agent_session_database_path(scope.agent_name, config, runtime_paths, scope.execution_identity)
        if (storage := open_prepared_conversation_store(path)) is not None:
            return storage
        logger.warning("Knowledge graph migration could not find the session database", graph=scope.graph_name)
    except (OSError, TypeError, ValueError, RuntimeError, sqlite3.Error) as exc:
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
    *,
    scope: GraphScope | None,
    ownership: LegacyCursorOwnership[GraphScope] | None,
) -> dict[str, tuple[str, dict[str, Any]]]:
    changed = {}
    for session_id, candidate in legacy.items():
        entry, markers, old_marker = candidate
        target = path.stem
        if old_marker:
            owner, store = scope, storage
            if ownership is not None:
                match = ownership.resolve(session_id, _released_ingestion_run_keys(markers))
                if match is None:
                    continue
                owner, store = match
                # A released kind with no cursor does not need to prove ownership.
                markers = {kind: marker for kind, marker in markers.items() if marker != []}
            if store is None:
                continue
            try:
                current = translate_markers(markers, matrix_turns(store, session_id))
            except Exception as exc:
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
            if owner is not None:
                target = owner.progress_key
        changed[session_id] = (
            target,
            {**{k: entry.get(k, v) for k, v in new_session_state().items()}, "markers": markers},
        )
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
# conversation first seen does. In a shared graph, all run keys must prove the same unique owner.
# Converted entries are saved in one progress write. No turn the released code had not ingested is lost.
# A turn it skipped, one that sorted before an ingested turn created in the same second, is
# not guaranteed to be recovered. An ingested turn is rendered again when an uningested one precedes it in the log,
# which repeats its extraction cost and can add provenance, since episodes carry no stable id.
# Coverage: tests/test_knowledge_graph_ingestion.py::test_released_progress_ingests_only_the_turns_after_its_markers
# and tests/test_knowledge_graph_ingestion.py::test_released_progress_part_way_through_a_run_renders_it_again.
def _released_ingestion_run_keys(markers: Mapping[str, object]) -> list[tuple[int, str]]:
    keys: list[tuple[int, str]] = []
    for marker in markers.values():
        if marker == []:
            continue
        if not isinstance(marker, list) or len(marker) != _RELEASED_MARKER_LENGTH:
            return []
        created_at, run_id, _ = marker
        if type(created_at) is not int or not isinstance(run_id, str) or not run_id:
            return []
        keys.append((created_at, run_id))
    return keys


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
