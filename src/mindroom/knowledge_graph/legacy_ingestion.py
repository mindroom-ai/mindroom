"""Knowledge-graph ingestion progress earlier releases kept as run keys in creation order."""

from __future__ import annotations

import json
import sqlite3
import stat
from functools import cache, partial
from typing import TYPE_CHECKING, Any, NamedTuple

from mindroom.durable_write import write_json_file_durable
from mindroom.history.session_runs import matrix_turns, start_seq
from mindroom.knowledge_graph.scope import GRAPH_NAME_PREFIX, graph_name_for_state_root
from mindroom.logging_config import get_logger
from mindroom.session_storage.agent_storage import configured_progress_databases, open_progress_database

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence
    from pathlib import Path

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.knowledge_graph.ingestion import IngestionSessionState
    from mindroom.session_storage.store import ConversationStore, LoggedRun

__all__ = ["has_legacy_ingestion_markers", "migrate_ingestion_progress"]

# A released ingestion marker is `[created_at, run_id, piece]`.
_RELEASED_MARKER_LENGTH = 3
logger = get_logger(__name__)

type _MarkerTranslator = Callable[[Mapping[str, Sequence[int | str]], Sequence[LoggedRun]], dict[str, list[int]] | None]


def migrate_ingestion_progress(
    runtime_paths: RuntimePaths,
    config: Config,
    new_session_state: Callable[[], IngestionSessionState],
    *,
    kinds: Sequence[str],
    run_done: int,
    blockers: list[str] | None = None,
    defer: bool = False,
) -> int:
    """Convert the legacy progress files, resolving graphs only once a file needs migration."""
    pending = [] if blockers is None else blockers
    directory = runtime_paths.storage_root / "knowledge_graph" / "ingestion"
    if defer:
        _report_deferred_graph_progress(directory, pending)
        return 0

    @cache
    def configured_graphs() -> tuple[dict[str, Path | None], bool]:
        databases = configured_progress_databases(config, runtime_paths)
        graphs: dict[str, Path | None] = {}
        for key, database in databases.paths.items():
            graph = graph_name_for_state_root(runtime_paths.storage_root / key, config, runtime_paths)
            graphs[graph] = None if graph in graphs or databases.unresolved_shared_root else database
        return graphs, databases.opaque_uncertainty

    migrate_markers = partial(_released_ingestion_markers, kinds=kinds, run_done=run_done)
    migrated = 0
    for path, state, legacy in _legacy_graphs(directory, pending):
        history = any(entry.old_marker for entry in legacy.values())
        graphs, opaque_uncertainty = configured_graphs() if state is None or history else ({}, False)
        active = path.stem in graphs
        database = graphs.get(path.stem)
        if state is None:
            if active or opaque_uncertainty:
                pending.append(f"knowledge_graph: could not read {path}")
            continue
        if history and database is None and (active or opaque_uncertainty):
            blocker = f"knowledge_graph: cannot verify the session database owner for {path.stem}"
            pending.append(blocker)
            logger.warning(blocker)
        storage = (
            open_progress_database(
                database,
                f"knowledge_graph: could not read the session database for {path.stem}",
                pending,
            )
            if database is not None
            else None
        )
        changed = _convert_graph_progress(path, legacy, storage, new_session_state, migrate_markers, pending)
        if _save_graph_progress(path, state, changed):
            migrated += len(changed)
        elif path.stem in configured_graphs()[0]:
            pending.append(f"knowledge_graph: could not save {path}")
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
        paths = sorted(
            path for path in directory.iterdir() if path.name.startswith(GRAPH_NAME_PREFIX) and path.suffix == ".json"
        )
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
# Handling: At configured startup, each kind's marker M becomes `[place, RUN_DONE]`, the place
# before the first completed turn whose `(created_at, run_id)` is after M, or not before it when M stopped part-way
# through a split run, so that run is rendered again from its start and its done pieces repeat once, repeating their
# extraction; a kind without a marker starts at the log's beginning, and an entry with no marker at all starts as a
# conversation first seen does. The converted entries are saved in one progress write. No turn the released code
# had not ingested is lost. A turn it skipped, one that sorted before an ingested turn created in the same second, is
# not guaranteed to be recovered. An ingested turn is rendered again when an uningested one precedes it in the log,
# which repeats its extraction cost and can add provenance, since episodes carry no stable id.
# If startup cannot prove ownership or read the DB, the worker leaves the cursor untouched until a repaired restart.
# Coverage: tests/test_knowledge_graph_ingestion.py::test_released_progress_ingests_only_the_turns_after_its_markers,
# tests/test_knowledge_graph_ingestion.py::test_released_progress_part_way_through_a_run_renders_it_again, and
# tests/test_startup_convergence.py::test_background_passes_preserve_ambiguous_legacy_cursors_across_restarts.
def _released_ingestion_markers(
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
