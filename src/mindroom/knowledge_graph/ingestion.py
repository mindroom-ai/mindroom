"""Background ingestion: the finished turns of graph-enabled agents become graph episodes.

Stored sessions are the source of truth; a per-graph state file records how far each conversation has been ingested,
so a restart resumes where the last pass stopped and changing the embedder or the generation, which names a new graph,
starts over.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import sqlite3
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, TypedDict

from mindroom.ai_policy import agent_ai_policy_scope
from mindroom.automations.threads import automation_threads
from mindroom.background_tasks import run_blocking_until_complete
from mindroom.contacts.turns import contact_session_check
from mindroom.durable_write import write_json_file_durable
from mindroom.entity_resolution import prepared_entity_names_by_user_id
from mindroom.history.session_runs import (
    Cursor,
    back_off,
    caught_up,
    due_conversations,
    matrix_turns,
    start_seq,
    unredacted,
)
from mindroom.knowledge_graph.async_support import UnusableExtractionError
from mindroom.knowledge_graph.episodes import (
    RUN_DONE,
    RenderedEpisode,
    classify_thread,
    newest_display_names,
    render_episodes,
)
from mindroom.knowledge_graph.legacy_ingestion import released_ingestion_markers
from mindroom.knowledge_graph.names import entity_names
from mindroom.knowledge_graph.scope import graph_scopes
from mindroom.knowledge_graph.store import record_knowledge_graph_failure
from mindroom.knowledge_graph.usage import UsageTarget
from mindroom.logging_config import get_logger
from mindroom.session_storage.agent_storage import agent_session_database_path, create_session_storage
from mindroom.session_storage.preflight import existing_session_database

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.history.session_runs import DueConversation, RedactedEventIds
    from mindroom.knowledge_graph.names import EntityNames
    from mindroom.knowledge_graph.scope import GraphScope
    from mindroom.knowledge_graph.store import GraphStore
    from mindroom.session_storage.store import LoggedRun

logger = get_logger(__name__)

_DAY_SECONDS = 86_400
_IDLE_POLL_SECONDS = 30
_FIRST_RETRY_SECONDS = 60
_MAX_RETRY_SECONDS = 3600
# An episode whose extraction output is unusable this often, or that has failed for this long, is dropped, so it
# cannot cost model calls forever; an outage shorter than that loses nothing.
_MAX_BAD_OUTPUTS = 5
_MAX_FAILING_SECONDS = 3 * 86_400
# Episodes one conversation adds per pass, so a long backlog cannot hold up every other conversation.
_MAX_EPISODES_PER_PASS = 20
# Graphs ingested at once. Each still adds one episode at a time, because Graphiti resolves an episode's entities against
# what its graph already holds, and each episode already makes many model calls at once.
_CONCURRENT_GRAPHS = 4
_EPISODE_KINDS = ("conversation", "tool_results")
_WAKE_EVENTS: set[asyncio.Event] = set()
# Stands for listing the maintained graphs in the worker's health outcomes; no graph is named like it.
_LISTING = ""


class _SessionState(Cursor):
    # Where each episode kind has ingested to, as `[seq, lines]`, so a failing kind never repeats the other; empty
    # until the conversation is first read.
    markers: dict[str, list[int]]
    # Consecutive failures of the current episode whose model output could not be used, which drop it.
    bad_outputs: int
    # The failing episode, as its kind and where that kind stopped, which stays put while it fails; empty when none.
    failing_piece: list[int | str]


class _GraphState(TypedDict):
    started_at: float
    sessions: dict[str, _SessionState]


def wake_knowledge_graph_ingestion(*, after_seconds: float = 0) -> None:
    """Run an ingestion pass after ``after_seconds`` instead of at the next interval; call on the event loop."""

    def wake() -> None:
        for event in _WAKE_EVENTS:
            event.set()

    asyncio.get_running_loop().call_later(after_seconds, wake)


def _new_session_state() -> _SessionState:
    return {
        "updated_at": 0,
        "markers": {},
        "failures": 0,
        "bad_outputs": 0,
        "failing_since": 0,
        "failing_piece": [],
        "retry_at": 0,
    }


async def migrate_legacy_knowledge_graph_ingestion_state(runtime_paths: RuntimePaths, config: Config) -> int:
    """Convert progress for every resolvable graph, without starting ingestion or creating databases."""
    return await run_blocking_until_complete(_migrate_ingestion_state, runtime_paths, config)


def _migrate_ingestion_state(runtime_paths: RuntimePaths, config: Config) -> int:
    directory = runtime_paths.storage_root / "knowledge_graph" / "ingestion"
    if directory.parent.is_symlink() or directory.is_symlink() or not directory.is_dir():
        return 0
    scopes = {scope.graph_name: scope for scope in graph_scopes(config, runtime_paths, include_disabled=True)}
    migrated = 0
    for path in sorted(directory.glob("*.json")):
        try:
            if path.is_file(follow_symlinks=False):
                migrated += _migrate_graph_progress(path, scopes.get(path.stem), config, runtime_paths)
        except (OSError, TypeError, ValueError, RuntimeError, sqlite3.Error) as exc:
            logger.warning("Knowledge graph migration skipped a file", path=str(path), error_type=type(exc).__name__)
    return migrated


def _legacy_graph_sessions(sessions: dict[str, Any]) -> Iterator[tuple[str, dict[str, Any], dict[str, Any], bool]]:
    for session_id, entry in sessions.items():
        if not isinstance(entry, dict) or not isinstance(markers := (entry.get("markers") or {}), dict):
            continue
        has_old_marker = any(isinstance(marker, list) and len(marker) == 3 for marker in markers.values())
        if has_old_marker or "recheck_at" in entry:
            yield session_id, entry, markers, has_old_marker


def _migrate_graph_progress(path: Path, scope: GraphScope | None, config: Config, runtime_paths: RuntimePaths) -> int:
    state = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(state, dict) or not isinstance(sessions := state.get("sessions"), dict):
        msg = "Invalid knowledge graph ingestion progress"
        raise TypeError(msg)
    legacy = list(_legacy_graph_sessions(sessions))
    if not legacy:
        return 0
    if scope is None:
        logger.debug("Knowledge graph migration skipped an orphaned graph", graph=path.stem)
        return 0

    name, identity = scope.agent_name, scope.execution_identity
    db_path = agent_session_database_path(name, config, runtime_paths, execution_identity=identity)
    storage = (
        create_session_storage(name, config, runtime_paths, identity) if existing_session_database(db_path) else None
    )
    migrated = 0
    for session_id, entry, markers, has_old_marker in legacy:
        try:
            turns = matrix_turns(storage, session_id) if storage is not None else []
            current = released_ingestion_markers(markers, turns, kinds=_EPISODE_KINDS, run_done=RUN_DONE)
        except (OSError, ValueError, TypeError, RuntimeError, sqlite3.Error) as exc:
            logger.warning("Knowledge graph migration skipped a session", path=str(path), error_type=type(exc).__name__)
            continue
        if current is None and has_old_marker:
            logger.warning("Knowledge graph migration skipped a session with mixed marker formats", path=str(path))
            continue
        sessions[session_id] = {
            **{k: entry.get(k, v) for k, v in _new_session_state().items()},
            "markers": current or markers,
        }
        migrated += 1
    if migrated:
        write_json_file_durable(path, state, strict_atomic_replace=True)
        logger.info("Migrated knowledge graph ingestion progress", graph=path.stem, migrated_count=migrated)
    return migrated


def _progress(
    sessions: dict[str, _SessionState],
    session_id: str,
    turns: list[LoggedRun],
    *,
    cutoff: float,
) -> _SessionState:
    """Return the conversation's progress, with where each kind starts fixed when it is first read."""
    entry = sessions.setdefault(session_id, _new_session_state())
    markers = released_ingestion_markers(entry["markers"], turns, kinds=_EPISODE_KINDS, run_done=RUN_DONE)
    if markers is None:
        if entry["markers"]:
            return entry
        # A conversation nothing was ingested from yet starts after the backfill window, so a long conversation adds
        # only its recent turns, however it was first recorded.
        start = start_seq(turns, older=lambda run: run.created_at < cutoff)
        markers = {kind: [start, RUN_DONE] for kind in _EPISODE_KINDS}
    # Rebuilt rather than updated, so a released entry's `recheck_at` leaves the file.
    current: _SessionState = {
        "updated_at": entry["updated_at"],
        "markers": markers,
        "failures": entry["failures"],
        "bad_outputs": entry["bad_outputs"],
        "failing_since": entry["failing_since"],
        "failing_piece": entry["failing_piece"],
        "retry_at": entry["retry_at"],
    }
    sessions[session_id] = current
    return current


def _finish(entry: _SessionState, updated_at: int) -> None:
    """Record every new turn as done, so the conversation waits for news."""
    caught_up(entry, updated_at)
    entry.update(bad_outputs=0, failing_piece=[])


def _back_off(entry: _SessionState, now: float) -> None:
    """Count one more consecutive failure and wait longer before trying the conversation again."""
    back_off(entry, now, first_seconds=_FIRST_RETRY_SECONDS, max_seconds=_MAX_RETRY_SECONDS)


def _report_failure(message: str, exc: Exception, **context: str) -> None:
    logger.warning(message, error=f"{type(exc).__name__}: {str(exc)[:200]}", **context)
    # Health is unauthenticated and error text can quote conversation content, so it gets only the failure's kind.
    record_knowledge_graph_failure(f"{message}: {type(exc).__name__}")


@dataclass
class KnowledgeGraphIngestionWorker:
    """Keep the graph of every graph-enabled agent and private instance filled with its new finished turns."""

    runtime_paths: RuntimePaths
    config_provider: Callable[[], Config | None]
    store: GraphStore
    redacted_event_ids: RedactedEventIds
    _wake_event: asyncio.Event = field(default_factory=asyncio.Event, init=False)
    _slots: asyncio.Semaphore = field(default_factory=lambda: asyncio.Semaphore(_CONCURRENT_GRAPHS), init=False)
    # Whether each maintained graph's last pass was clean, kept only after a pass that tried something, so one graph's
    # clean pass never hides another's failure.
    _clean: dict[str, bool] = field(default_factory=dict, init=False)
    # Graphs a look found still in a pass, which take one more pass before they stop, so a wake is never lost.
    _looked_again: set[str] = field(default_factory=set, init=False)
    # The graphs the latest look listed, by name, and the config it listed them under, which passes reuse, since
    # listing reads every private instance's records.
    _listed: dict[str, GraphScope] = field(default_factory=dict, init=False)
    _listed_config: Config | None = field(default=None, init=False)

    async def run(self) -> None:
        """Start a pass loop for every maintained graph that is not filling, every interval or wake, until cancelled."""
        _WAKE_EVENTS.add(self._wake_event)
        fills: dict[str, asyncio.Task[None]] = {}
        try:
            while True:
                # Cleared before looking, so a wake that arrives meanwhile looks again at once.
                self._wake_event.clear()
                config = self.config_provider()
                interval = _IDLE_POLL_SECONDS
                if config is not None and config.knowledge_graph_agents():
                    interval = config.knowledge_graph.ingest.interval_seconds
                    try:
                        scopes = await self._maintained_graphs(config)
                    except Exception as exc:
                        _report_failure("Knowledge graph ingestion pass failed", exc)
                        scopes = []
                    fills = {name: fill for name, fill in fills.items() if not fill.done()}
                    for scope in scopes:
                        if scope.graph_name in fills:
                            self._looked_again.add(scope.graph_name)
                        else:
                            fills[scope.graph_name] = asyncio.create_task(self._fill(scope.graph_name))
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(self._wake_event.wait(), timeout=interval)
        finally:
            _WAKE_EVENTS.discard(self._wake_event)
            for fill in fills.values():
                fill.cancel()
            await asyncio.gather(*fills.values(), return_exceptions=True)

    async def _fill(self, graph_name: str) -> None:
        """Run one graph's passes back to back, so a long backlog in another graph never holds it up.

        Stop after a pass that added nothing, unless a look arrived during it, or once the config changes, leaving the
        next look to ``run``, which starts the graph again if the new config still maintains it.
        """
        while True:
            async with self._slots:
                # Read once a place is free, so a pass that waited for one never runs on settings changed meanwhile.
                self._looked_again.discard(graph_name)
                config = self.config_provider()
                if config is None:
                    return
                # The latest look's graphs hold only for the config it listed them under.
                scope = self._listed.get(graph_name) if config is self._listed_config else None
                if scope is None:
                    # The next look starts what the new config maintains, such as this graph's next generation.
                    self._wake_event.set()
                    return
                progressed = await self._ingest_graph(config, scope, now=time.time())
            if not progressed and graph_name not in self._looked_again:
                return

    async def _maintained_graphs(self, config: Config) -> list[GraphScope]:
        """Return the graphs the current config maintains, and stop counting the others, or a failed listing, toward health."""
        # This reads every private instance's records, so it stays off the event loop.
        try:
            scopes = await asyncio.to_thread(graph_scopes, config, self.runtime_paths)
        except Exception:
            # Until a listing succeeds, so a clean pass of a graph listed earlier cannot clear the failure.
            self._clean[_LISTING] = False
            raise
        self._listed = {scope.graph_name: scope for scope in scopes}
        self._listed_config = config
        self._clean = {name: clean for name, clean in self._clean.items() if name in self._listed}
        return scopes

    def _hold_failure(self, scope: GraphScope, message: str, exc: Exception) -> None:
        """Report a graph's failure and keep health failing until its next clean pass, however others' passes end."""
        self._clean[scope.graph_name] = False
        _report_failure(message, exc, agent=scope.agent_name)

    async def _ingest_graph(self, config: Config, scope: GraphScope, *, now: float) -> bool:
        """Ingest up to ``max_sessions_per_cycle`` of one graph's idle conversations with new turns, in a held place.

        Return whether any conversation added something, so the graph's backlog is worked through without waiting.
        """
        outcomes: list[bool] = []
        progressed: list[bool] = []
        # A pass that fails holds its graph's health failing and leaves its pass loop running.
        try:
            # These read files, so they stay off the event loop.
            automation_thread_ids = await asyncio.to_thread(automation_threads, self.runtime_paths)
            agent_keys = await asyncio.to_thread(prepared_entity_names_by_user_id, config, self.runtime_paths)
            names = entity_names(config, agent_keys)
            budget = config.knowledge_graph.ingest.max_sessions_per_cycle
            state = await asyncio.to_thread(self._load_state, scope.graph_name, now)
            due, changed, unreadable = await asyncio.to_thread(
                self._due_sessions,
                config,
                scope,
                state,
                now,
                budget,
            )
            for exc in unreadable:
                self._hold_failure(scope, "Knowledge graph ingestion could not read a conversation", exc)
            if changed:
                await self._persist(scope.graph_name, state)
                # A conversation finished while listing is a clean outcome; one it could not read saved its failure.
                outcomes.append(True)
            results = []
            for session in due:
                if self.config_provider() is not config:
                    break
                results.append(await self._ingest(config, scope, state, session, automation_thread_ids, names, now))
            # A conversation that added nothing, such as one whose agent is not running or whose first episode
            # failed, is looked at again later and is not counted.
            progressed = [result for result in results if result is not None]
            outcomes.extend(progressed)
            # A conversation's failure is saved with it, so health stays failing until it succeeds, even across
            # passes in which it is not due.
            if any(entry["failures"] for entry in state["sessions"].values()):
                outcomes.append(False)
        except Exception as exc:
            self._hold_failure(scope, "Knowledge graph ingestion failed for an agent", exc)
            outcomes.append(False)
            progressed = []
        # A pass that tried nothing drops the graph's outcome, so the graph no longer holds health failing.
        if outcomes:
            self._clean[scope.graph_name] = all(outcomes)
        else:
            self._clean.pop(scope.graph_name, None)
        # Health clears at the end of any pass once every maintained graph's last pass that tried something was clean;
        # a conversation still waiting for its retry makes each of its graph's passes unclean.
        if self._clean and all(self._clean.values()):
            record_knowledge_graph_failure(None)
        return bool(progressed)

    def _due_sessions(
        self,
        config: Config,
        scope: GraphScope,
        state: _GraphState,
        now: float,
        limit: int,
    ) -> tuple[list[DueConversation], bool, list[Exception]]:
        """Return up to ``limit`` idle conversations with news, whether listing changed the state, and read errors.

        The caller reports each conversation it could not read on the event loop, where its graph's health is held.
        """
        settings = config.knowledge_graph.ingest
        storage = create_session_storage(
            scope.agent_name,
            config,
            self.runtime_paths,
            execution_identity=scope.execution_identity,
        )
        sessions = state["sessions"]
        scan = due_conversations(
            storage,
            sessions,
            agent_name=scope.agent_name,
            since=int(state["started_at"]) - settings.backfill_days * _DAY_SECONDS,
            now=now,
            idle_seconds=settings.idle_seconds,
            limit=limit,
            skip=contact_session_check(config, self.runtime_paths, scope.agent_name),
        )
        for session_id, updated_at in scan.empty:
            _finish(sessions.setdefault(session_id, _new_session_state()), updated_at)
        for unreadable in scan.unreadable:
            _back_off(sessions.setdefault(unreadable.session_id, _new_session_state()), now)
        return (
            scan.due,
            bool(scan.empty or scan.unreadable),
            [unreadable.error for unreadable in scan.unreadable],
        )

    async def _ingest(
        self,
        config: Config,
        scope: GraphScope,
        state: _GraphState,
        session: DueConversation,
        automation_thread_ids: set[str],
        names: EntityNames,
        now: float,
    ) -> bool | None:
        """Ingest a bounded number of one conversation's new episodes and return whether none failed or was dropped.

        Return None when nothing was added because its agent cannot say yet what was redacted, the check failed, or the
        first episode failed and waits for its retry, which leaves the conversation for a later pass.
        """
        settings = config.knowledge_graph.ingest
        try:
            kept = await unredacted(session, scope.agent_name, self.redacted_event_ids)
        except Exception as exc:
            # One conversation whose redactions cannot be checked must not stop the agent's others.
            self._hold_failure(scope, "Knowledge graph ingestion could not check a conversation for redactions", exc)
            _back_off(state["sessions"].setdefault(session.session_id, _new_session_state()), now)
            await self._persist(scope.graph_name, state)
            return None
        if kept is None:
            return None
        entry = _progress(
            state["sessions"],
            session.session_id,
            session.turns,
            cutoff=state["started_at"] - settings.backfill_days * _DAY_SECONDS,
        )
        thread_kind = classify_thread(session.turns, automation_thread_ids)
        # From every finished turn, not only the new ones, so a person keeps their name in a turn stored without it.
        display_names = await asyncio.to_thread(newest_display_names, kept)
        clean = True
        added = 0
        for kind in _EPISODE_KINDS:
            seq, lines = entry["markers"][kind]
            marker = (seq, lines)
            # A run whose pieces are partly done is rendered again, and its done pieces are skipped below.
            new_turns = [turn for turn in kept if (turn.seq, RUN_DONE) > marker]
            # Rendering redacts every tool result of the backlog, which must not stall the event loop.
            episodes = await asyncio.to_thread(
                render_episodes,
                new_turns,
                thread_kind=thread_kind,
                episode_kind=kind,
                agent_name=scope.agent_name,
                settings=settings,
                names=names,
                display_names=display_names,
            )
            for rendered in episodes:
                if rendered.progress <= marker:
                    continue
                if self.config_provider() is not config:
                    return clean if added else None
                usage = UsageTarget(
                    scope.agent_name,
                    session.session_id,
                    scope.execution_identity,
                    rendered.requester_id,
                )
                with agent_ai_policy_scope(config, scope.agent_name):
                    outcome = await self._add(scope, state, entry, kind, rendered, usage, now)
                if outcome is None:
                    return False if added else None
                clean = clean and outcome
                added += 1
                # A long backlog spreads over passes; the conversation stays due because its update time is unchanged.
                if added >= _MAX_EPISODES_PER_PASS:
                    return clean
            if new_turns:
                entry["markers"][kind] = [new_turns[-1].seq, RUN_DONE]
        _finish(entry, session.updated_at)
        await self._persist(scope.graph_name, state)
        return clean

    async def _add(
        self,
        scope: GraphScope,
        state: _GraphState,
        entry: _SessionState,
        kind: str,
        rendered: RenderedEpisode,
        usage: UsageTarget,
        now: float,
    ) -> bool | None:
        """Add one episode; return True when added, False when dropped, and None when it waits for a later pass."""
        piece = [kind, *entry["markers"][kind]]
        try:
            await self.store.add_episode(scope, rendered.episode, usage)
            dropped = False
        except Exception as exc:
            if entry["failing_piece"] != piece:
                # The counts belong to one episode, so another kind's successes never reset them.
                entry.update(failures=0, bad_outputs=0, failing_since=0, failing_piece=piece)
            # Only output the model got wrong counts here; a setup error such as a bad embedder waits like an outage.
            entry["bad_outputs"] = entry["bad_outputs"] + 1 if isinstance(exc, UnusableExtractionError) else 0
            entry["failing_since"] = entry["failing_since"] or now
            self._hold_failure(scope, "Knowledge graph ingestion failed", exc)
            if entry["bad_outputs"] < _MAX_BAD_OUTPUTS and now - entry["failing_since"] < _MAX_FAILING_SECONDS:
                _back_off(entry, now)
                await self._persist(scope.graph_name, state)
                return None
            logger.exception(
                "Knowledge graph dropped an episode it could not extract",
                agent=scope.agent_name,
                episode=rendered.episode.name,
            )
            dropped = True
        # Every piece records its progress, added or dropped, so a retry never repeats it.
        if entry["failing_piece"] == piece:
            entry.update(failures=0, bad_outputs=0, failing_since=0, failing_piece=[])
        entry["markers"][kind] = list(rendered.progress)
        await self._persist(scope.graph_name, state)
        return not dropped

    async def _persist(self, graph_name: str, state: _GraphState) -> None:
        await asyncio.to_thread(write_json_file_durable, self._state_path(graph_name), state)

    def _state_path(self, graph_name: str) -> Path:
        return self.runtime_paths.storage_root / "knowledge_graph" / "ingestion" / f"{graph_name}.json"

    def _load_state(self, graph_name: str, now: float) -> _GraphState:
        try:
            return json.loads(self._state_path(graph_name).read_text(encoding="utf-8"))
        except FileNotFoundError:
            pass
        except ValueError:
            # Starting over re-extracts recent conversations, which Graphiti merges with what it already holds.
            logger.warning("Knowledge graph ingestion state was unreadable; starting over", graph=graph_name)
        # Saved at once, so the backfill window stays anchored to when the graph started.
        state: _GraphState = {"started_at": now, "sessions": {}}
        write_json_file_durable(self._state_path(graph_name), state)
        return state
