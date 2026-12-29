"""Shrinkable mixed-operation coverage for the conversation log's compaction invariants.

Each example drives one conversation through appends, compaction chunks, chunks
whose summary call races another writer, approvals that pause and later
complete, mid-turn folds of a running turn that then completes, stops, pauses,
or crashes, stale whole-row session writes, late saves of old runs, redactions,
and reopens, starting from an empty or a pre-archive database. Summaries name
the runs they cover, and ``<run>~`` for the part of a running turn a fold took,
so after every step the test checks exactly what replay represents.
"""

from __future__ import annotations

import json
import sqlite3
import tempfile
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

from mindroom import run_metadata_keys
from mindroom.history.replay import current_summary_text
from mindroom.history.storage import (
    _remove_redacted_event_from_history,
    append_compaction_chunk,
    append_fold,
    read_chunk_basis,
    read_fold_basis,
    read_scope_seen_event_ids,
)
from mindroom.history.types import HistoryScope
from mindroom.llm.messages import Message
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.session_storage import summary_rows
from mindroom.session_storage.agent_storage import create_agent_state_storage
from mindroom.session_storage.legacy_agno3_schema import AgnoTableNames, agno_runs_sql
from mindroom.session_storage.legacy_scope_metadata import (
    LEGACY_COMPACTION_METADATA_KEY,
    LEGACY_MATRIX_HISTORY_METADATA_KEY,
)
from mindroom.session_storage.types import ConversationSession, session_state_snapshot
from tests.history_helpers import folded_run_ids, stored_run_ids
from tests.support.sessions import seed_session, seed_session_state

if TYPE_CHECKING:
    from mindroom.session_storage.store import ConversationStore

_SCOPE = HistoryScope(kind="agent", scope_id="code")
_SESSION = "session"


def _session_row() -> ConversationSession:
    """Return the conversation's row; each save gets its own, since a save updates the session it is given."""
    return ConversationSession(kind="agent", session_id=_SESSION, owner_id="code")


_LEGACY_RUNS = ("legacy-1", "legacy-2")


@dataclass(frozen=True)
class Action:
    """One generated operation on the conversation."""

    kind: str
    count: int = 1
    index: int = 0


def _event(run_id: str) -> str:
    return f"${run_id}"


def _summary_of(run_ids: set[str]) -> str:
    return "|".join(sorted(run_ids))


def _covered(session: ConversationSession) -> set[str]:
    """Return the run ids the replayed summary covers, and ``<run>~`` for each running turn part it folded."""
    return set(session.summary.text.split("|")) if session.summary is not None else set()


def _segment_owners(covered: set[str]) -> set[str]:
    return {token[:-1] for token in covered if token.endswith("~")}


class _Runner:
    """Drive one conversation and check the log invariants after every step."""

    def __init__(self, root: Path, *, legacy: bool) -> None:
        self._root = root
        self._created: list[str] = []
        self._redacted: set[str] = set()
        self._removed: set[str] = set()
        self._paused: list[str] = []
        self._snapshots: list[ConversationSession] = []
        # The lowest `seq` a redaction in the current step may delete from; ``None`` when it may delete nothing.
        self._cut_floor: int | None = None
        self._moved: set[str] = set()
        # The turn that is running now, which folds mid-turn and has no stored row unless it paused before.
        self._running: str | None = None
        # A running turn whose fold was refused compacts no more until it ends, as the mid-turn hook stops.
        self._fold_stopped: set[str] = set()
        # Redacted sources of a running turn that had stored nothing yet; the next reply's cleanup removes its writes.
        self._redacted_while_running: set[str] = set()
        # Runs whose stored part a retirement may remove in the current step, because they folded mid-turn.
        self._retirable: set[str] = set()
        if legacy:
            self._seed_legacy()
        else:
            seed_session(self._open(), _session_row())
        self._storage = self._open()
        self._stored = set(stored_run_ids(self._storage, _SESSION))
        self._seqs = self._run_seqs()

    def run(self, actions: list[Action]) -> None:
        operations = {
            "add": self._add,
            "pause": self._pause,
            "resume": self._resume,
            "compact": self._compact,
            "race": self._race,
            "snapshot": self._snapshot,
            "stale_write": self._stale_write,
            "resurrect": self._resurrect,
            "redact": self._redact,
            "reopen": self._reopen,
            "fold": self._fold,
            "end": self._end,
        }
        for action in actions:
            self._cut_floor = None
            self._moved = set()
            self._retirable = set()
            operations[action.kind](action)
            # Redaction cleanup runs again before every reply, so what a running turn stores after its source
            # was redacted, while nothing of it was stored yet, goes before anything replays it.
            for event_id in sorted(self._redacted_while_running):
                self._apply_redaction(event_id)
            self._check()

    def _open(self) -> ConversationStore:
        return create_agent_state_storage("code", self._root)

    def _seed_legacy(self) -> None:
        """Write the session as the destructive compactor left it after folding the legacy runs, which the open converts.

        Releases before the archive had no summary-row tables and replayed the session row's summary.
        """
        metadata = {
            LEGACY_COMPACTION_METADATA_KEY: {
                "version": 2,
                "states": {_SCOPE.key: {"compacted_run_ids": list(_LEGACY_RUNS)}},
            },
            LEGACY_MATRIX_HISTORY_METADATA_KEY: {
                "version": 1,
                "states": {_SCOPE.key: {"seen_event_ids": [_event(run_id) for run_id in _LEGACY_RUNS]}},
            },
        }
        names = AgnoTableNames("code")
        database = names.database_path(self._root)
        database.parent.mkdir(parents=True)
        with closing(sqlite3.connect(database)) as connection, connection:
            for statement in agno_runs_sql(names):
                connection.execute(statement)
            connection.execute(
                "INSERT INTO code_sessions (session_id, session_type, agent_id, metadata, summary, created_at) "
                "VALUES (?, 'agent', 'code', ?, ?, 0)",
                (_SESSION, json.dumps(metadata), json.dumps({"summary": _summary_of(set(_LEGACY_RUNS))})),
            )

    def _load(self) -> ConversationSession:
        session = self._storage.load_session(_SESSION)
        assert session is not None
        return session

    def _new_run(self, run_id: str, status: RunStatus) -> RunRecord:
        return RunRecord(
            run_id=run_id,
            agent_id="code",
            session_id=_SESSION,
            status=status,
            content=f"answer {run_id}",
            messages=[Message(role="user", content=f"question {run_id}")],
            metadata={
                run_metadata_keys.MATRIX_EVENT_ID_METADATA_KEY: _event(run_id),
                run_metadata_keys.MATRIX_SEEN_EVENT_IDS_METADATA_KEY: [_event(run_id)],
            },
        )

    def _add(self, _action: Action) -> None:
        run_id = f"r{len(self._created)}"
        self._storage.save_run(_session_row(), self._new_run(run_id, RunStatus.completed), record_usage=False)
        self._created.append(run_id)

    def _pause(self, _action: Action) -> None:
        run_id = f"r{len(self._created)}"
        self._storage.save_run(_session_row(), self._new_run(run_id, RunStatus.paused), record_usage=False)
        self._created.append(run_id)
        self._paused.append(run_id)

    def _resume(self, action: Action) -> None:
        """Complete a waiting approval, which then sorts after the turns it waited for."""
        waiting = [run_id for run_id in self._paused if run_id in self._stored]
        if not waiting:
            return
        run_id = waiting[action.index % len(waiting)]
        self._paused.remove(run_id)
        self._storage.save_run(_session_row(), self._new_run(run_id, RunStatus.completed), record_usage=False)
        self._moved.add(run_id)

    def _chunk(self, count: int) -> tuple[ConversationSession, list[str], str] | None:
        """Return the oldest loaded visible runs a compaction would fold next and the summary it would write."""
        session = self._load()
        chunk = [
            run.run_id
            for run in session.runs
            if isinstance(run, RunRecord) and run.run_id and run.status == RunStatus.completed
        ][:count]
        if not chunk:
            return None
        return session, chunk, _summary_of(_covered(session) | set(chunk))

    def _append(self, session: ConversationSession, chunk: list[str], summary: str, basis: object) -> bool:
        row_id = append_compaction_chunk(
            storage=self._storage,
            session=session,
            basis=basis,  # type: ignore[arg-type]
            included_run_ids=chunk,
            summary=summary,
        )
        return row_id is not None

    def _basis(self, session: ConversationSession, run_ids: list[str]) -> object:
        by_id = {run.run_id: run for run in session.runs}
        return read_chunk_basis(
            self._storage,
            session,
            [by_id[run_id] for run_id in run_ids],
            previous_summary=current_summary_text(session),
        )

    def _compact(self, action: Action) -> None:
        chunk = self._chunk(action.count)
        if chunk is None:
            return
        session, run_ids, summary = chunk
        basis = self._basis(session, run_ids)
        assert basis is not None
        assert self._append(session, run_ids, summary, basis)

    def _race(self, action: Action) -> None:
        """Load a chunk, let another compaction or a redaction commit before its basis read or during its summary call."""
        chunk = self._chunk(action.count)
        if chunk is None:
            return
        session, run_ids, summary = chunk
        compaction = action.index % 2 == 0
        during_summary_call = action.index % 4 >= 2
        basis = self._basis(session, run_ids) if during_summary_call else None
        assert basis is not None or not during_summary_call
        if compaction:
            self._compact(Action("compact", count=1))
        else:
            self._redact(action)
        if not during_summary_call:
            basis = self._basis(session, run_ids)
            assert basis is None or not compaction
        if basis is not None:
            appended = self._append(session, run_ids, summary, basis)
            if compaction:
                assert not appended
            elif not during_summary_call:
                # A redaction that left the chunk and its summary alone, committed before the basis read.
                assert appended

    def _fold(self, action: Action) -> None:
        """Fold the running turn mid-turn, starting a new turn or resuming a waiting approval when none runs.

        With ``count == 3`` another compaction commits during the fold's summary call, which voids the fold.
        """
        if self._running is None:
            waiting = [run_id for run_id in self._paused if run_id in self._stored]
            if action.index % 2 and waiting:
                self._running = waiting[action.index % len(waiting)]
                self._paused.remove(self._running)
            else:
                self._running = f"r{len(self._created)}"
                self._created.append(self._running)
        run_id = self._running
        if run_id in self._fold_stopped:
            return
        session = ConversationSession(kind="agent", session_id=_SESSION, owner_id="code")
        basis = read_fold_basis(self._storage, session)
        assert basis is not None
        previous = set(basis.summary.split("|")) if basis.summary is not None else set()
        summary = _summary_of(previous | {run.run_id for run in basis.runs if run.run_id} | {f"{run_id}~"})
        racing = action.count == 3 and self._chunk(1) is not None
        if racing:
            self._compact(Action("compact", count=1))
        appended = append_fold(
            self._storage,
            session=session,
            basis=basis,
            summary=summary,
            fold=summary_rows.Fold(
                run=self._new_run(run_id, RunStatus.running),
                messages=(),
                member_run_ids=frozenset(),
            ),
        )
        assert appended == (not racing and run_id not in self._removed)
        if not appended:
            self._fold_stopped.add(run_id)
        if appended and run_id in self._stored:
            self._moved.add(run_id)

    def _end(self, action: Action) -> None:
        """End the running turn: it completes, stops, pauses for approval, or crashes without a save."""
        if self._running is None:
            return
        run_id, self._running = self._running, None
        self._fold_stopped.discard(run_id)
        outcome = action.index % 4
        if outcome == 3:
            return
        status = (RunStatus.completed, RunStatus.cancelled, RunStatus.paused)[outcome]
        stored_paused = run_id in self._stored and run_id not in self._stored_visible()
        self._storage.save_run(_session_row(), self._new_run(run_id, status), record_usage=False)
        if status == RunStatus.paused:
            self._paused.append(run_id)
        elif status == RunStatus.completed and stored_paused:
            self._moved.add(run_id)

    def _stored_visible(self) -> set[str]:
        """Return the stored runs whose stored status is visible; saving one again keeps its place."""
        with sqlite3.connect(self._root / "sessions" / "code.db") as connection:
            return {
                run_id
                for (run_id,) in connection.execute(
                    "SELECT run_id FROM code_sessions_log_runs WHERE status NOT IN ('PAUSED', 'CANCELLED', 'ERROR')",
                )
            }

    def _fold_rows(self) -> dict[int, tuple[int, str]]:
        with sqlite3.connect(self._root / "sessions" / "code.db") as connection:
            return {
                row_id: (through, run_id)
                for row_id, through, run_id in connection.execute(
                    "SELECT id, through, fold_run_id FROM code_sessions_log_summaries WHERE fold_run_id IS NOT NULL",
                )
            }

    def _latest_barrier(self) -> int | None:
        with sqlite3.connect(self._root / "sessions" / "code.db") as connection:
            (barrier,) = connection.execute(
                "SELECT MAX(id) FROM code_sessions_log_summaries WHERE summary IS NULL",
            ).fetchone()
        return barrier

    def _snapshot(self, _action: Action) -> None:
        self._snapshots.append(self._load())

    def _stale_write(self, action: Action) -> None:
        """Write an older snapshot's session state back, as a concurrent run's end would."""
        if self._snapshots:
            snapshot = self._snapshots[action.index % len(self._snapshots)]
            seed_session_state(self._storage, snapshot, session_state_snapshot(snapshot.session_state))

    def _resurrect(self, action: Action) -> None:
        """Save an old copy of a run that no longer loads, as a late run save would."""
        loaded = {run.run_id for run in self._load().runs}
        copies = [run for snapshot in self._snapshots for run in snapshot.runs if run.run_id not in loaded]
        if copies:
            run = copies[action.index % len(copies)]
            self._storage.save_run(_session_row(), run, record_usage=False)

    def _redact(self, action: Action) -> None:
        events = [_event(run_id) for run_id in (*_LEGACY_RUNS, *self._created)]
        event_id = events[action.index % len(events)]
        owners = {owner for _through, owner in self._fold_rows().values()}
        if event_id[1:] == self._running and event_id[1:] not in self._stored | owners:
            self._redacted_while_running.add(event_id)
        self._apply_redaction(event_id)

    def _apply_redaction(self, event_id: str) -> None:
        run_id = event_id[1:]
        before = set(stored_run_ids(self._storage, _SESSION))
        # The cut starts at the earliest element holding the event: the legacy row before every run while
        # its summary is in force, otherwise the run that answered it unless that run is retired or gone.
        if run_id in _LEGACY_RUNS:
            legacy = summary_rows.legacy_event_ids(self._storage, session_id=_SESSION, scope_key=_SCOPE.key)
            floor = -1 if legacy is not None else None
        elif run_id in before - self._behind_latest_barrier():
            floor = self._run_seqs()[run_id]
        else:
            floor = None
        fold_rows = self._fold_rows()
        barrier = self._latest_barrier()
        _remove_redacted_event_from_history(self._storage, session=self._load(), event_id=event_id)
        # A run goes whole, so a cut that removed one of its fold rows starts right after that row.
        remaining = self._fold_rows()
        for row_id, (through, owner) in fold_rows.items():
            if row_id not in remaining:
                floor = through + 1 if floor is None else min(floor, through + 1)
                self._removed.add(owner)
        if self._latest_barrier() != barrier:
            # Retirement removes every run that folded mid-turn, wherever it sorts.
            owners = {owner for _through, owner in fold_rows.values()}
            self._retirable |= owners
            self._removed |= owners
        if floor is not None:
            self._cut_floor = floor if self._cut_floor is None else min(self._cut_floor, floor)
        self._removed |= before - set(stored_run_ids(self._storage, _SESSION))
        self._redacted.add(event_id)

    def _reopen(self, _action: Action) -> None:
        self._storage = self._open()

    def _run_seqs(self) -> dict[str, int]:
        with sqlite3.connect(self._root / "sessions" / "code.db") as connection:
            return dict(connection.execute("SELECT run_id, seq FROM code_sessions_log_runs").fetchall())

    def _behind_latest_barrier(self) -> set[str]:
        with sqlite3.connect(self._root / "sessions" / "code.db") as connection:
            (barrier,) = connection.execute(
                "SELECT through FROM code_sessions_log_summaries WHERE summary IS NULL ORDER BY id DESC LIMIT 1",
            ).fetchone() or (None,)
        return {run_id for run_id, seq in self._run_seqs().items() if barrier is not None and seq <= barrier}

    def _check(self) -> None:
        session = self._load()
        loaded = {run.run_id for run in session.runs if run.run_id}
        visible = {run.run_id for run in session.runs if run.run_id and run.status == RunStatus.completed}
        folded = set(folded_run_ids(self._storage, _SESSION))
        covered = _covered(session)
        stored = set(stored_run_ids(self._storage, _SESSION))
        seqs = self._run_seqs()

        # Replay is the latest summary plus the visible runs after it; no folded run loads.
        assert not loaded & folded
        # Every folded run after the latest barrier is covered by the replayed summary (I1).
        retired = self._behind_latest_barrier()
        if session.summary is not None:
            assert folded - retired <= covered
        # The summary covers only runs that are stored and not retired, and the legacy runs while their
        # summary is in force, so a retired or cut run never comes back through a chunk's input.
        owners = _segment_owners(covered)
        assert covered - set(_LEGACY_RUNS) - {f"{owner}~" for owner in owners} <= stored - retired
        # A running turn's folded part replays only while no cut or retirement removed that turn.
        assert not owners & self._removed
        if covered & set(_LEGACY_RUNS):
            assert summary_rows.legacy_event_ids(self._storage, session_id=_SESSION, scope_key=_SCOPE.key)
        # Compaction moves no run row; only a completed approval moves, to the end.
        for run_id, seq in self._seqs.items():
            if run_id in seqs and run_id not in self._moved:
                assert seqs[run_id] == seq
        for run_id in self._moved & set(seqs):
            assert seqs[run_id] == max(seqs.values())
        # Redacted content never replays: it is gone from loaded runs, the summary, and every stored run
        # except a retired one behind the latest barrier, which neither replays nor counts as seen.
        for event_id in self._redacted:
            assert event_id[1:] not in loaded
            assert event_id[1:] not in covered
            assert f"{event_id[1:]}~" not in covered
            assert event_id[1:] not in stored - retired
        # A run a cut removed never returns, whatever late save arrives.
        assert not stored & self._removed
        # Nothing stored is lost except by a redaction, which loses only the runs at or after its cut.
        lost = self._stored - stored - self._retirable
        if self._cut_floor is None:
            assert not lost
        else:
            assert all(self._seqs[run_id] >= self._cut_floor for run_id in lost)
        self._stored = stored
        self._seqs = seqs
        # Seen ids are exactly the events replay represents, so nothing is repeated or dropped.
        expected_seen = {_event(run_id) for run_id in visible | (covered - {f"{owner}~" for owner in owners}) | owners}
        assert read_scope_seen_event_ids(self._storage, session) == expected_seen


_ACTIONS = st.builds(
    Action,
    kind=st.sampled_from(
        (
            "add",
            "add",
            "add",
            "pause",
            "resume",
            "compact",
            "race",
            "snapshot",
            "stale_write",
            "resurrect",
            "redact",
            "reopen",
            "fold",
            "fold",
            "end",
        ),
    ),
    count=st.integers(1, 3),
    index=st.integers(0, 30),
)


@pytest.mark.timeout(300)
@settings(max_examples=60, deadline=None, print_blob=True, suppress_health_check=[HealthCheck.too_slow])
@given(actions=st.lists(_ACTIONS, min_size=1, max_size=30), legacy=st.booleans())
@example(
    actions=[
        Action("add"),
        Action("add"),
        Action("snapshot"),
        Action("compact"),
        Action("race"),
        Action("redact", index=3),
        Action("stale_write"),
        Action("reopen"),
    ],
    legacy=True,
)
@example(
    actions=[
        Action("add"),
        Action("add"),
        Action("add"),
        Action("snapshot"),
        Action("compact", count=2),
        Action("resurrect"),
        Action("compact"),
        Action("redact", index=1),
        Action("stale_write"),
        Action("add"),
        Action("compact", count=2),
    ],
    legacy=False,
)
@example(
    # Retiring a legacy summary for a loaded redaction leaves folded runs outside replay.
    actions=[
        Action("add"),
        Action("add"),
        Action("compact"),
        Action("redact", index=3),
        Action("add"),
        Action("compact"),
    ],
    legacy=True,
)
@example(
    # A stale copy of a run a redaction removed is saved again.
    actions=[
        Action("add"),
        Action("add"),
        Action("snapshot"),
        Action("compact"),
        Action("redact", index=0),
        Action("resurrect"),
    ],
    legacy=False,
)
@example(
    # A retirement barrier survives a later cut that lands before it.
    actions=[
        Action("add"),
        Action("pause"),
        Action("add"),
        Action("compact"),
        Action("redact", index=4),
        Action("redact", index=3),
        Action("add"),
    ],
    legacy=True,
)
@example(
    # An approval paused before a compaction completes after it and replays after the summary.
    actions=[
        Action("pause"),
        Action("add"),
        Action("add"),
        Action("compact", count=2),
        Action("resume"),
        Action("compact"),
    ],
    legacy=False,
)
@example(
    # A redaction of a run the chunk loaded lands before the chunk reads its basis.
    actions=[Action("add"), Action("add"), Action("add"), Action("race", count=3, index=9)],
    legacy=False,
)
@example(
    # A redaction retires the legacy summary the chunk loaded before the chunk reads its basis.
    actions=[Action("add"), Action("add"), Action("add"), Action("race", count=1, index=9)],
    legacy=True,
)
@example(
    # A turn folds, pauses, waits for newer turns, folds them on resume, and one of them is redacted.
    actions=[
        Action("add"),
        Action("fold", index=0),
        Action("end", index=2),
        Action("add"),
        Action("add"),
        Action("fold", index=1),
        Action("redact", index=5),
        Action("end", index=0),
    ],
    legacy=False,
)
@example(
    # A turn folds and crashes; a redaction of what it read removes the fold and fences the turn.
    actions=[Action("add"), Action("fold", index=0), Action("end", index=3), Action("redact", index=3)],
    legacy=False,
)
@example(
    # A legacy redaction retires the summaries while a turn that folded is running.
    actions=[Action("add"), Action("fold", index=0), Action("redact", index=2), Action("fold"), Action("end")],
    legacy=True,
)
@example(
    # The running turn's source is redacted before any fold of it is stored, after a refused fold.
    actions=[Action("add"), Action("add"), Action("fold", count=3), Action("redact", index=4), Action("fold")],
    legacy=False,
)
@example(
    # The running turn's source is redacted while nothing of it is stored, and the turn then saves.
    actions=[Action("add"), Action("fold", count=3), Action("redact", index=3), Action("end", index=0)],
    legacy=False,
)
@example(
    # A pre-reply compaction commits during a fold's summary call.
    actions=[Action("add"), Action("add"), Action("fold", count=3), Action("end")],
    legacy=False,
)
def test_generated_compaction_histories_keep_the_log_invariants(actions: list[Action], *, legacy: bool) -> None:
    """Interleaved compaction, races, approvals, stale writes, and redaction never lose, repeat, or leak history."""
    with tempfile.TemporaryDirectory() as root:
        _Runner(Path(root), legacy=legacy).run(actions)
