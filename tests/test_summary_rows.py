"""Summary rows of the conversation log: loads, appends and their compare, folds, cuts, retirement, and legacy summaries."""

from __future__ import annotations

import json
import re
from dataclasses import replace
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import pytest

from mindroom import run_metadata_keys
from mindroom.history.mid_turn_compaction import _folded_calls
from mindroom.history.redacted_messages import blank_redacted_messages
from mindroom.history.storage import (
    append_compaction_chunk,
    append_fold,
    read_chunk_basis,
    read_fold_basis,
    set_force_compaction,
)
from mindroom.history.types import HistoryScope
from mindroom.llm.message_meta import MessageMeta, ModelProvenance
from mindroom.llm.messages import Message
from mindroom.llm.runs import RunRecord, RunStatus, TeamRunRecord, ToolExecution
from mindroom.prompt_rendering.message_tags import render_msg_tag
from mindroom.session_storage import summary_rows
from mindroom.session_storage.agent_storage import create_state_storage, state_store_key
from mindroom.session_storage.dialect import array, relation, stamp, table
from mindroom.session_storage.dialect import scope as store_scope
from mindroom.session_storage.redaction import RedactionBasis, read_redaction_basis
from mindroom.session_storage.store import ConversationStore, watch_session_row
from mindroom.session_storage.summary_rows import Fold, StoredPrefixProof, _CoveredRun
from mindroom.session_storage.types import ConversationSession
from tests.support.sessions import delete_runs, seed_session_row

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from mindroom.config.database import ResolvedStoreDatabase
    from mindroom.llm.runs import AnyRunRecord
    from mindroom.session_storage.store import SaveOutcome
    from mindroom.session_storage.types import SessionKind

_AGENT = "agent:code"
_TEAM = "team:crew"
_NON_VISIBLE = {RunStatus.paused, RunStatus.cancelled, RunStatus.error}


def _session(kind: SessionKind = "agent") -> ConversationSession:
    return ConversationSession(session_id="s1", kind=kind, owner_id="crew" if kind == "team" else "code")


def _run(
    run_id: str,
    status: RunStatus = RunStatus.completed,
    *,
    seen: Sequence[str] = (),
    answered: Sequence[str] = (),
    messages: Sequence[Message] | None = None,
    agent_id: str = "code",
    parent: str | None = None,
) -> RunRecord:
    return RunRecord(
        run_id=run_id,
        agent_id=agent_id,
        session_id="s1",
        parent_run_id=parent,
        status=status,
        messages=list(messages) if messages is not None else [Message(role="user", content=f"question {run_id}")],
        metadata={
            run_metadata_keys.MATRIX_EVENT_ID_METADATA_KEY: f"${run_id}",
            run_metadata_keys.MATRIX_SOURCE_EVENT_IDS_METADATA_KEY: [f"${run_id}", *answered],
            run_metadata_keys.MATRIX_SEEN_EVENT_IDS_METADATA_KEY: [f"${run_id}", *seen],
        },
    )


def _team_run(run_id: str, status: RunStatus = RunStatus.completed, **fields: Any) -> TeamRunRecord:  # noqa: ANN401
    return TeamRunRecord(
        run_id=run_id,
        team_id="crew",
        session_id="s1",
        status=status,
        metadata={run_metadata_keys.MATRIX_EVENT_ID_METADATA_KEY: f"${run_id}"},
        **fields,
    )


def _save(store: ConversationStore, *runs: AnyRunRecord, kind: SessionKind = "agent") -> list[SaveOutcome]:
    return [store.save_run(_session(kind), run, record_usage=False) for run in runs]


def _latest_id(store: ConversationStore, scope_key: str = _AGENT) -> int | None:
    latest = summary_rows.latest_row(store, session_id="s1", scope_key=scope_key)
    return latest.id if latest is not None else None


def _covered_runs(store: ConversationStore, *, session_id: str, run_ids: Sequence[str]) -> list[_CoveredRun]:
    with store.transaction(write=False) as connection:
        return summary_rows._select_covered_runs(
            connection,
            store.names,
            session_id=session_id,
            run_ids=run_ids,
            snapshots={},
        )


def _chunk(store: ConversationStore, run_ids: list[str], summary: str, scope_key: str = _AGENT) -> int | None:
    """Append a pre-reply compaction chunk folding ``run_ids`` onto the latest row, as compaction commits one."""
    return summary_rows.append_summary(
        store,
        session_id="s1",
        scope_key=scope_key,
        proof=StoredPrefixProof(
            based_on=_latest_id(store, scope_key),
            covered=tuple(_covered_runs(store, session_id="s1", run_ids=run_ids)),
        ),
        summary=summary,
    )


def _basis(store: ConversationStore, scope_key: str) -> tuple[int | None, list[_CoveredRun]]:
    """Read a fold's basis: the latest row and the visible top-level runs a load returns after it."""
    loaded = store.load_session("s1")
    run_ids = [
        run.run_id
        for run in (loaded.runs if loaded is not None else [])
        if run.parent_run_id is None and run.status not in _NON_VISIBLE
    ]
    return _latest_id(store, scope_key), _covered_runs(store, session_id="s1", run_ids=run_ids)


def _fold(
    store: ConversationStore,
    run: AnyRunRecord,
    summary: str,
    *,
    folded: Sequence[Message] = (),
    members: Sequence[str] = (),
    basis: tuple[int | None, list[_CoveredRun]] | None = None,
) -> int | None:
    """Fold the stored runs a load replays and part of the running ``run``, as a mid-turn fold commits."""
    scope_key = _TEAM if isinstance(run, TeamRunRecord) else _AGENT
    based_on, covered = basis or _basis(store, scope_key)
    return summary_rows.append_summary(
        store,
        session_id="s1",
        scope_key=scope_key,
        proof=StoredPrefixProof(based_on=based_on, covered=tuple(covered)),
        summary=summary,
        fold=Fold(run=run, messages=tuple(folded), member_run_ids=frozenset(members)),
        initial_session=_session("team" if scope_key == _TEAM else "agent"),
    )


@pytest.fixture
def store(tmp_path: Path, conversation_database: ResolvedStoreDatabase) -> ConversationStore:
    """Open an agent's conversation store on the backend under test."""
    return _open(tmp_path, conversation_database, HistoryScope(kind="agent", scope_id="code"))


@pytest.fixture
def team_store(tmp_path: Path, conversation_database: ResolvedStoreDatabase) -> ConversationStore:
    """Open a distinct team store with the same table vocabulary."""
    return _open(tmp_path / "team", conversation_database, HistoryScope(kind="team", scope_id="crew"))


def _open(path: Path, database: ResolvedStoreDatabase, owner: HistoryScope) -> ConversationStore:
    if database.backend == "sqlite":
        return create_state_storage("code", path, owner)
    return ConversationStore.from_database(path / "sessions" / "code.db", database, state_store_key("code", owner))


def _query(store: ConversationStore, sql: str, *parameters: object) -> list[tuple[Any, ...]]:
    with store.transaction(write=False) as connection:
        query = re.sub(r"\bcode_sessions_log_\w+\b", lambda m: relation(connection, m[0]), sql)
        return connection.execute(query, parameters).fetchall()


def _seed_removed(store: ConversationStore, session_id: str, run_id: str) -> None:
    with store.transaction(write=True, session_id=session_id) as connection:
        column, value = stamp(connection)
        connection.execute(
            f"INSERT INTO {table(connection, store.names.log_removed)} ({column}session_id, run_id) VALUES ({value}?, ?)",  # noqa: S608
            (session_id, run_id),
        )


def _log(store: ConversationStore, scope_key: str = _AGENT) -> list[str]:
    """Return the scope's top-level runs and summary rows in log order, as ``run:<id>`` and ``row:<summary>``."""
    entries = [
        ((seq, 0), f"run:{run_id}")
        for run_id, seq in _query(
            store,
            "SELECT run_id, seq FROM code_sessions_log_runs WHERE session_id = 's1' AND parent_run_id IS NULL "
            "AND scope_key = ?",
            scope_key,
        )
    ]
    entries += [
        ((through, row_id), f"row:{summary}")
        for row_id, through, summary in _query(
            store,
            "SELECT id, through, summary FROM code_sessions_log_summaries WHERE session_id = 's1' AND scope_key = ?",
            scope_key,
        )
    ]
    return [label for _key, label in sorted(entries)]


def _keys(store: ConversationStore) -> dict[str, tuple[int, int]]:
    """Return the key of every run and summary row of the agent scope, by run id or summary text."""
    runs = _query(store, "SELECT run_id, seq, 0 FROM code_sessions_log_runs WHERE scope_key = ?", _AGENT)
    rows = _query(store, "SELECT summary, through, id FROM code_sessions_log_summaries WHERE scope_key = ?", _AGENT)
    return {name: (seq, row_id) for name, seq, row_id in [*runs, *rows]}


def _loaded(store: ConversationStore) -> ConversationSession:
    session = store.load_session("s1")
    assert session is not None
    return session


def _loaded_ids(store: ConversationStore) -> list[str]:
    return [run.run_id for run in _loaded(store).runs]


def _replayed(store: ConversationStore) -> str | None:
    summary = _loaded(store).summary
    return summary.text if summary is not None else None


def _edit(store: ConversationStore, event_id: str, scope_key: str = _AGENT) -> bool:
    return summary_rows.cut_at_event(store, session_id="s1", scope_key=scope_key, event_id=event_id, match="answered")


def _redact(store: ConversationStore, event_id: str, scope_key: str = _AGENT) -> bool:
    """Cut what a redacted event built, deciding about a legacy summary in force as redaction cleanup does."""
    session = _session("team" if scope_key == _TEAM else "agent")
    legacy = summary_rows.legacy_event_ids(store, session_id="s1", scope_key=scope_key)
    if legacy is not None and event_id in legacy:
        summary_rows.cut_at_legacy_row(store, session=session, scope_key=scope_key)
        return True
    if not summary_rows.cut_at_event(store, session_id="s1", scope_key=scope_key, event_id=event_id, match="any"):
        return False
    if legacy is not None:
        summary_rows.retire(store, session=session, scope_key=scope_key)
    return True


def _removed(store: ConversationStore) -> set[str]:
    return {run_id for (run_id,) in _query(store, "SELECT run_id FROM code_sessions_log_removed")}


def _seed_legacy_row(store: ConversationStore, summary: str, event_ids: Sequence[str]) -> None:
    """Store a legacy summary row as a conversion adopts one, sorting before every run."""
    seed_session_row(store, _session())
    with store.transaction(write=True, session_id="s1") as connection:
        column, value = stamp(connection)
        encoded = array(connection, event_ids)
        connection.execute(
            f"INSERT INTO {table(connection, store.names.log_summaries)} ({column}session_id, scope_key, through, "  # noqa: S608
            "summary, legacy, event_ids, seen_event_ids, created_at) "
            f"VALUES ({value}'s1', ?, 0, ?, ?, ?, ?, 1700000000)",
            (_AGENT, summary, True, encoded, encoded),
        )


def _ids(raw: str | list[str] | None) -> set[str]:
    return set(json.loads(raw) if isinstance(raw, str) else raw or [])


def _call(call_id: str) -> Message:
    return Message(role="assistant", tool_calls=[{"id": call_id, "type": "function", "function": {"name": "probe"}}])


def _result(call_id: str) -> Message:
    return Message(role="tool", tool_call_id=call_id, content=f"{call_id} output")


# --- Loads ---------------------------------------------------------------------------------------


def test_fresh_storage_has_summary_tables(store: ConversationStore) -> None:
    """Every conversation database opens with the summary-row and removed-run tables, which cascade from the session row."""
    _save(store, _run("r0"))
    assert _chunk(store, ["r0"], "earlier") is not None
    _seed_removed(store, "s1", "gone")
    with store.transaction(write=True, session_id="s1") as connection:
        connection.execute(
            f"DELETE FROM {table(connection, store.names.sessions)} WHERE {store_scope(connection)}session_id = 's1'",  # noqa: S608
        )
    assert _query(store, "SELECT COUNT(*) FROM code_sessions_log_summaries") == [(0,)]
    assert _query(store, "SELECT COUNT(*) FROM code_sessions_log_removed") == [(0,)]


def test_load_returns_runs_after_the_latest_summary_and_every_non_visible_run(store: ConversationStore) -> None:
    """A summary row hides the visible runs it covers; paused runs and later runs still load."""
    _save(store, _run("r0"), _run("r1", RunStatus.paused), _run("r2"), _run("r3"), _run("r4"))
    assert _chunk(store, ["r0"], "first") is not None
    assert _chunk(store, ["r2"], "second") is not None

    assert _loaded_ids(store) == ["r1", "r3", "r4"]


def test_load_without_summary_rows_returns_every_run(store: ConversationStore) -> None:
    """A conversation that never compacted loads every run."""
    _save(store, _run("r0"), _run("r1"))

    assert _loaded_ids(store) == ["r0", "r1"]


def test_load_keeps_member_rows_with_their_team_run(team_store: ConversationStore) -> None:
    """Member runs load with their team run wherever their ``seq`` sits, and stay hidden with a covered one."""
    _save(
        team_store,
        _run("m0", parent="t0", agent_id="helper"),
        _team_run("t0"),
        _run("m1", parent="t1", agent_id="helper"),
        _team_run("t1"),
        kind="team",
    )
    assert _chunk(team_store, ["t0"], "team summary", _TEAM) is not None

    assert _loaded_ids(team_store) == ["m1", "t1"]


# --- Appends and their compare -------------------------------------------------------------------


def test_a_chunk_covers_its_runs_without_changing_any_run_row(store: ConversationStore) -> None:
    """Each chunk appends a row through its newest run; run rows stay as they were and replay starts after it."""
    _save(store, *(_run(f"r{index}") for index in range(5)))
    before = _query(store, "SELECT * FROM code_sessions_log_runs ORDER BY run_id")

    assert _chunk(store, ["r0", "r1"], "S1") is not None
    assert _chunk(store, ["r3", "r2"], "S2") is not None

    assert _query(store, "SELECT * FROM code_sessions_log_runs ORDER BY run_id") == before
    assert _query(store, "SELECT through FROM code_sessions_log_summaries ORDER BY id") == [(2,), (4,)]
    assert _loaded_ids(store) == ["r4"]
    assert _replayed(store) == "S2"


def test_covered_runs_read_seq_and_status_in_log_order(store: ConversationStore) -> None:
    """A basis reads where the runs sort and whether they replay, in ``seq`` order, and nothing of another session."""
    _save(store, _run("r0"), _run("p1", RunStatus.paused), _run("r2"))

    covered = _covered_runs(store, session_id="s1", run_ids=["r2", "p1", "r0", "missing"])

    assert covered == [
        _CoveredRun("r0", 1, RunStatus.completed.value),
        _CoveredRun("p1", 2, RunStatus.paused.value),
        _CoveredRun("r2", 3, RunStatus.completed.value),
    ]
    assert [run.visible for run in covered] == [True, False, True]
    assert _covered_runs(store, session_id="s2", run_ids=["r0"]) == []


@pytest.mark.parametrize(
    "change",
    ["stale base", "covered behind the latest row", "covered run gone", "covered run saved again", "status"],
)
def test_an_append_refuses_input_that_changed_since_it_was_read(store: ConversationStore, change: str) -> None:
    """A summary covers what its basis read; a newer row, a folded run, or a deleted or changed run voids it."""
    _save(store, _run("r0"), _run("r1"), _run("r2"))
    covered = _covered_runs(store, session_id="s1", run_ids=["r1"])
    based_on = None
    if change == "stale base":
        assert _chunk(store, ["r0"], "another response's chunk") is not None
    elif change == "covered behind the latest row":
        assert _chunk(store, ["r0", "r1"], "another response's chunk") is not None
        based_on = _latest_id(store)
    elif change == "covered run gone":
        assert delete_runs(store, ["r1"], session_id="s1") == {"r1"}
    elif change == "covered run saved again":
        # A discard fences nothing, so a late save stores the run again, at a new place.
        assert delete_runs(store, ["r1"], session_id="s1") == {"r1"}
        assert _save(store, _run("r1")) == ["written"]
    else:
        interrupted = _run("r1", RunStatus.cancelled)
        assert store.save_interrupted_record(_session(), interrupted) == "written"
    rows_before = _query(store, "SELECT id, summary FROM code_sessions_log_summaries")

    appended = summary_rows.append_summary(
        store,
        session_id="s1",
        scope_key=_AGENT,
        proof=StoredPrefixProof(based_on=based_on, covered=tuple(covered)),
        summary="stale",
    )

    assert appended is None
    assert _query(store, "SELECT id, summary FROM code_sessions_log_summaries") == rows_before


@pytest.mark.parametrize("change", ["redaction", "retirement", "another compaction", "interrupted record"])
def test_a_chunk_refuses_history_that_changed_after_the_session_loaded(store: ConversationStore, change: str) -> None:
    """A chunk summarizes the session as it loaded, so a change that landed before its basis read voids it."""
    _save(store, *(_run(f"r{index}") for index in range(4)))
    assert _chunk(store, ["r0"], "S1") is not None
    session = _loaded(store)
    if change == "redaction":
        assert _redact(store, "$r2")
    elif change == "retirement":
        summary_rows.retire(store, session=_session(), scope_key=_AGENT)
    elif change == "another compaction":
        assert _chunk(store, ["r1"], "S2 by another response") is not None
    else:
        assert store.save_interrupted_record(_session(), _run("r2", RunStatus.cancelled)) == "written"

    assert read_chunk_basis(store, session, session.runs, previous_summary="S1") is None


def test_a_chunk_builds_on_the_summary_it_loaded(store: ConversationStore) -> None:
    """With nothing changed since the session loaded, the chunk reads its basis."""
    _save(store, *(_run(f"r{index}") for index in range(3)))
    assert _chunk(store, ["r0"], "S1") is not None
    session = _loaded(store)

    basis = read_chunk_basis(store, session, session.runs, previous_summary="S1")

    assert basis is not None
    assert [run.run_id for run in basis.covered] == ["r1", "r2"]


def test_a_summary_id_is_never_handed_out_again_after_a_cut_deletes_the_newest_row(store: ConversationStore) -> None:
    """A fold built on a summary a cut deleted is refused even when another chunk lands in the same window."""
    _save(store, _run("r0"), _run("r1"))
    assert _chunk(store, ["r0"], "S1") is not None
    newest = _chunk(store, ["r1"], "S2 with the redacted turn")
    basis = _basis(store, _AGENT)
    assert basis == (newest, [])
    assert _redact(store, "$r1")
    _save(store, _run("r3"))
    replacement = _chunk(store, ["r3"], "S3 by another response")

    assert replacement is not None
    assert replacement > newest  # type: ignore[operator]
    assert _fold(store, _run("live"), "S4 on the redacted text", basis=basis) is None
    assert _log(store) == ["run:r0", "row:S1", "run:r3", "row:S3 by another response"]


def test_the_fold_fence_checks_the_run_and_its_team_run_within_the_session(store: ConversationStore) -> None:
    """A fold whose running run or team run a cut removed writes nothing; another session's removed set does not fence."""
    seed_session_row(store, _session())
    seed_session_row(store, ConversationSession(session_id="s2", kind="agent", owner_id="code"))
    _seed_removed(store, "s1", "gone")
    _seed_removed(store, "s2", "elsewhere")

    assert _fold(store, _run("gone"), "S") is None
    assert _fold(store, _run("member", parent="gone"), "S") is None
    assert _fold(store, _run("elsewhere"), "S") is not None
    assert _log(store) == ["row:S", "run:elsewhere"]


@pytest.mark.parametrize("fence", [("gone", None), ("member", "gone")], ids=["run", "parent"])
def test_a_cut_fences_a_historical_chunk_even_with_a_valid_prefix(
    store: ConversationStore,
    fence: tuple[str, str | None],
) -> None:
    """Cutting a later turn leaves the older prefix valid, but the cut turn can no longer checkpoint it."""
    _save(store, _run("history"), _run("gone"))
    session = _loaded(store)
    basis = read_chunk_basis(store, session, session.runs[:1], previous_summary=None)
    assert basis is not None
    assert _redact(store, "$gone")

    assert (
        append_compaction_chunk(
            store,
            session=session,
            basis=basis,
            included_run_ids=("history",),
            summary="forbidden prefix",
            checkpoint_for=fence,
        )
        is None
    )
    assert _log(store) == ["run:history"]
    row_id = append_compaction_chunk(
        store,
        session=session,
        basis=basis,
        included_run_ids=("history",),
        summary="valid prefix",
        checkpoint_for=("live", None),
    )
    assert row_id is not None
    assert row_id == _latest_id(store)
    assert _log(store) == ["run:history", "row:valid prefix"]


def test_through_is_the_newest_covered_run_or_the_latest_row(store: ConversationStore) -> None:
    """A chunk or fold sorts after its newest covered run; a fold that covers none, and a barrier, sort with the latest row."""
    first = _fold(store, _run("first-turn"), "F0")
    _save(store, _run("first-turn"), _run("r1"), _run("r2"))
    assert _chunk(store, ["r2", "r1"], "S1") is not None
    _save(store, _run("r3"))
    covering = _fold(store, _run("live"), "F1")
    empty = _fold(store, _run("live"), "F2")
    summary_rows.retire(store, session=_session(), scope_key=_AGENT)

    throughs = _query(store, "SELECT id, summary, through FROM code_sessions_log_summaries ORDER BY id")
    seqs = dict(_query(store, "SELECT run_id, seq FROM code_sessions_log_runs"))
    assert first is not None
    assert covering is not None
    assert empty is not None
    assert [(summary, through) for _id, summary, through in throughs] == [
        ("F0", 0),
        ("S1", seqs["r2"]),
        ("F1", seqs["r3"]),
        ("F2", seqs["r3"]),
        (None, seqs["r3"]),
    ]


def test_a_rows_event_sets_come_from_the_stored_runs_and_the_fold(store: ConversationStore) -> None:
    """A reply linked during the summary call counts, and a fold's row adds its running run's events and keeps them."""
    _save(store, _run("r0", seen=["$context-r0"]), _run("r1"))
    basis = _basis(store, _AGENT)
    reply = {run_metadata_keys.MATRIX_RESPONSE_EVENT_ID_METADATA_KEY: "$reply-r0"}
    assert store.patch_run_metadata("s1", "r0", reply)
    live = _run("live", seen=["$context-live"], answered=["$coalesced-live"])

    assert _fold(store, live, "S", basis=basis) is not None

    [(event_ids, seen, fold_run_id, fold_event_ids, fold_seen)] = _query(
        store,
        "SELECT event_ids, seen_event_ids, fold_run_id, fold_event_ids, fold_seen_event_ids "
        "FROM code_sessions_log_summaries",
    )
    run_events = {"$r0", "$context-r0", "$reply-r0", "$r1"}
    live_seen = {"$live", "$context-live"}
    assert _ids(seen) == run_events | live_seen
    assert _ids(event_ids) == run_events | live_seen | {"$coalesced-live"}
    assert fold_run_id == "live"
    assert _ids(fold_event_ids) == {"$live", "$coalesced-live"}
    assert _ids(fold_seen) == live_seen
    assert (
        summary_rows.history_event_ids(store, session_id="s1", scope_key=_AGENT, kind="seen") == run_events | live_seen
    )


def test_a_chunk_row_keeps_no_fold_provenance(store: ConversationStore) -> None:
    """Only a fold's row names a running run and its provenance."""
    _save(store, _run("r0"))
    assert _chunk(store, ["r0"], "S") is not None

    latest = summary_rows.latest_row(store, session_id="s1", scope_key=_AGENT)

    assert latest is not None
    assert (latest.fold_run_id, latest.fold_event_ids, latest.fold_seen_event_ids) == (None, frozenset(), frozenset())
    assert not latest.legacy
    assert summary_rows.legacy_event_ids(store, session_id="s1", scope_key=_AGENT) is None
    [(answered, seen)] = _query(store, "SELECT fold_event_ids, fold_seen_event_ids FROM code_sessions_log_summaries")
    assert not _ids(answered)
    assert not _ids(seen)


def test_the_latest_row_is_the_scopes_newest_barrier_included(store: ConversationStore) -> None:
    """The latest row decides replay, a barrier included, and another scope's rows do not count."""
    assert summary_rows.latest_row(store, session_id="s1", scope_key=_AGENT) is None
    _save(store, _run("r0"), _run("other", agent_id="other"))
    assert _chunk(store, ["r0"], "S") is not None
    assert _chunk(store, ["other"], "other scope's", scope_key="agent:other") is not None
    latest = summary_rows.latest_row(store, session_id="s1", scope_key=_AGENT)
    assert latest is not None
    assert (latest.summary, latest.key, latest.event_ids) == ("S", (1, 1), {"$r0"})

    summary_rows.retire(store, session=_session(), scope_key=_AGENT)

    barrier = summary_rows.latest_row(store, session_id="s1", scope_key=_AGENT)
    assert barrier is not None
    assert (barrier.summary, barrier.key) == (None, (1, 3))


# --- Folds ----------------------------------------------------------------------------------------


def test_a_fold_sorts_after_the_runs_it_covers_and_its_run_after_it(store: ConversationStore) -> None:
    """Replay is the fold's summary and the rest of the turn, which sorts after it once it saves."""
    _save(store, _run("r1"), _run("r2"))
    running = _run("live")

    assert _fold(store, running, "S") is not None
    assert _save(store, running) == ["written"]

    assert _log(store) == ["run:r1", "run:r2", "row:S", "run:live"]
    assert _loaded_ids(store) == ["live"]
    assert _replayed(store) == "S"


def test_a_fold_without_a_stored_run_stores_it_cancelled_with_its_folded_messages(store: ConversationStore) -> None:
    """The running run gets a cancelled row with its live scalars and metadata, which never replays what it folded."""
    prompt = Message(role="user", content="do it")
    live = _run("live", RunStatus.running, messages=[prompt, _call("c1"), _result("c1")])
    live.tools = [ToolExecution(tool_call_id="c1", tool_name="probe")]

    row_id = _fold(store, live, "S", folded=[_call("c1"), _result("c1")])

    [(status, has_tools, metadata)] = _query(
        store,
        "SELECT status, has_tools, metadata FROM code_sessions_log_runs WHERE run_id = 'live'",
    )
    assert (status, has_tools) == (RunStatus.cancelled.value, False)
    assert _query(store, "SELECT COUNT(*) FROM code_sessions_log_tools") == [(0,)]
    assert json.loads(metadata) == live.metadata
    assert _query(store, "SELECT DISTINCT folded_by FROM code_sessions_log_messages") == [(row_id,)]
    [stored] = _loaded(store).runs
    assert (stored.run_id, stored.status, stored.messages) == ("live", RunStatus.cancelled, [])


@pytest.mark.parametrize("kind", ["agent", "team"])
def test_a_first_turn_fold_creates_the_session_row_of_its_scope(
    store: ConversationStore,
    team_store: ConversationStore,
    kind: SessionKind,
) -> None:
    """A first turn whose summary call reported no usage still commits its fold, on a row of the scope's kind."""
    store = team_store if kind == "team" else store
    running: AnyRunRecord = _team_run("live", RunStatus.running) if kind == "team" else _run("live", RunStatus.running)

    assert _fold(store, running, "S") is not None

    loaded = _loaded(store)
    assert (loaded.kind, loaded.owner_id) == (kind, "crew" if kind == "team" else "code")
    assert loaded.summary is not None
    assert loaded.summary.text == "S"
    assert _log(store, _TEAM if kind == "team" else _AGENT) == ["row:S", "run:live"]


@pytest.mark.parametrize("kind", ["agent", "team"])
def test_a_first_turn_fold_reports_the_session_row_it_created(
    store: ConversationStore,
    team_store: ConversationStore,
    kind: SessionKind,
) -> None:
    """The fold that creates its session's row tells the block watching that session; a later fold tells none."""
    store = team_store if kind == "team" else store
    running: AnyRunRecord = _team_run("live", RunStatus.running) if kind == "team" else _run("live", RunStatus.running)
    scope = HistoryScope(kind=kind, scope_id="crew" if kind == "team" else "code")

    with watch_session_row(scope, "s1") as first:
        assert _fold(store, running, "S") is not None
    with watch_session_row(scope, "s1") as later:
        assert _fold(store, running, "T") is not None

    assert (first.created, later.created) == (True, False)


def test_a_stored_paused_run_moves_after_its_fold_and_stays_there_once_completed(store: ConversationStore) -> None:
    """A resumed approval folds the turns that happened while it waited, and sorts after them."""
    paused = _run("paused", RunStatus.paused)
    _save(store, _run("r1"), paused, _run("r2"))

    assert _fold(store, paused, "S") is not None

    assert _log(store) == ["run:r1", "run:r2", "row:S", "run:paused"]
    assert _loaded_ids(store) == ["paused"]
    paused.status = RunStatus.completed
    assert _save(store, paused) == ["written"]
    assert _log(store) == ["run:r1", "run:r2", "row:S", "run:paused"]
    assert _loaded_ids(store) == ["paused"]


def test_a_second_fold_of_a_running_run_covers_no_run_twice(store: ConversationStore) -> None:
    """The log knows the first fold covered the stored runs, so the second covers none and sorts with it."""
    _save(store, _run("r1"))
    running = _run("live")

    assert _fold(store, running, "S1") is not None
    assert _fold(store, running, "S2") is not None
    assert _save(store, running) == ["written"]

    assert _log(store) == ["run:r1", "row:S1", "row:S2", "run:live"]
    assert _replayed(store) == "S2"


@pytest.mark.parametrize("kind", ["agent", "team"])
def test_a_run_loads_without_the_messages_its_folds_took(
    store: ConversationStore,
    team_store: ConversationStore,
    kind: SessionKind,
) -> None:
    """A copy saved before a fold, such as a paused approval, replays only what the fold left in the run."""
    store = team_store if kind == "team" else store
    prompt, later = Message(role="user", content="do it"), Message(role="assistant", content="step after the fold")
    messages = [prompt, _call("c1"), _result("c1"), later]
    paused: AnyRunRecord = (
        _team_run("paused", RunStatus.paused, messages=messages)
        if kind == "team"
        else _run("paused", RunStatus.paused, messages=messages)
    )
    _save(store, paused, kind=kind)

    assert _fold(store, paused, "S", folded=messages[1:3]) is not None

    for _ in range(2):
        [stored] = _loaded(store).runs
        assert [message.content for message in stored.messages] == ["do it", "step after the fold"]
    # The paused copy saved again keeps the folded rows folded.
    assert _save(store, paused, kind=kind) == ["written"]
    [stored] = _loaded(store).runs
    assert [message.content for message in stored.messages] == ["do it", "step after the fold"]


def test_a_fold_flags_the_member_runs_that_ended_and_keeps_an_earlier_folds_flag(team_store: ConversationStore) -> None:
    """Members a fold covered keep the id of the first fold that took them."""
    team_run = _team_run("team-run", RunStatus.running)
    _save(team_store, _run("m1", parent="team-run", agent_id="helper"), kind="team")

    first = _fold(team_store, team_run, "S1", members=["m1"])
    _save(team_store, _run("m2", parent="team-run", agent_id="helper"), kind="team")
    second = _fold(team_store, team_run, "S2", members=["m1", "m2"])

    assert dict(
        _query(team_store, "SELECT run_id, folded_by FROM code_sessions_log_runs WHERE parent_run_id IS NOT NULL"),
    ) == {
        "m1": first,
        "m2": second,
    }


def test_a_fold_flags_no_run_but_its_own_members(team_store: ConversationStore) -> None:
    """A named top-level run, or a member of another team run, is not the fold's to take."""
    _save(team_store, _team_run("t0"), _run("other-member", parent="t0", agent_id="helper"), kind="team")

    assert _fold(team_store, _team_run("live", RunStatus.running), "S", members=["t0", "other-member"]) is not None

    assert _query(team_store, "SELECT run_id FROM code_sessions_log_runs WHERE folded_by IS NOT NULL") == []


def test_a_crash_after_a_fold_replays_its_summary_and_a_late_pre_fold_copy_hides_what_it_folded(
    store: ConversationStore,
) -> None:
    """The restarted attempt replays the summary; a copy saved from before the fold cannot replay its part twice."""
    _save(store, _run("r1"), _run("r2"))
    prompt = Message(role="user", content="do it")
    crashed = _run("crashed", RunStatus.running, messages=[prompt, _call("c1"), _result("c1")])
    assert _fold(store, crashed, "S", folded=crashed.messages[1:]) is not None

    loaded = _loaded(store)
    assert loaded.summary is not None
    assert loaded.summary.text == "S"
    assert [(run.run_id, run.status) for run in loaded.runs] == [("crashed", RunStatus.cancelled)]
    crashed.status = RunStatus.cancelled
    assert _save(store, crashed) == ["written"]
    [stored] = _loaded(store).runs
    assert [message.content for message in stored.messages] == ["do it"]


def test_a_fold_keeps_what_its_turn_read_seen_after_the_turn_stops(store: ConversationStore) -> None:
    """Thread context a stopped turn folded into the summary does not return as unseen context."""
    _save(store, _run("r1"))
    running = _run("live", seen=["$context"])
    assert _fold(store, running, "S") is not None
    running.status = RunStatus.cancelled
    running.metadata = {}
    assert _save(store, running) == ["written"]

    assert "$context" in summary_rows.history_event_ids(store, session_id="s1", scope_key=_AGENT, kind="seen")


def test_folded_tool_call_ids_are_the_folded_messages_and_members_calls(team_store: ConversationStore) -> None:
    """Interrupted records leave out every call a fold summarized: folded calls, results, and folded members' tools.

    The turn recorder's set from the live folds and the store's from the flagged rows are the same.
    """
    team_run = _team_run("team-run", RunStatus.running)
    folded_member = _run("m1", parent="team-run", agent_id="helper")
    folded_member.tools = [ToolExecution(tool_call_id="member-call", tool_name="probe")]
    later_member = _run("m2", parent="team-run", agent_id="helper")
    later_member.tools = [ToolExecution(tool_call_id="later-member-call", tool_name="probe")]
    toolless_member = _run("m0", parent="team-run", agent_id="helper")
    team_run.ended_member_runs = [folded_member, later_member, toolless_member]
    _save(team_store, folded_member, later_member, toolless_member, kind="team")
    orphan_result = _result("orphan-result")
    unnamed_call = Message(role="assistant", tool_calls=[{"type": "function", "function": {"name": "probe"}}])
    folded = [_call("c1"), _result("c1"), unnamed_call]
    assert _fold(team_store, team_run, "S1", folded=folded, members=["m1", "m0"]) is not None
    assert _fold(team_store, team_run, "S2", folded=[_call("c2"), orphan_result]) is not None
    team_run.messages = [Message(role="user", content="go"), _call("kept-call")]
    team_run.status = RunStatus.completed
    assert _save(team_store, team_run, kind="team") == ["written"]

    calls = summary_rows.folded_tool_call_ids(team_store, session_id="s1", run_id="team-run")

    assert calls == {"c1", "c2", "orphan-result", "member-call"}
    recorded = _folded_calls(Fold(run=team_run, messages=tuple(folded), member_run_ids=frozenset({"m1", "m0"})))
    recorded |= _folded_calls(Fold(run=team_run, messages=(_call("c2"), orphan_result), member_run_ids=frozenset()))
    assert recorded == calls
    assert summary_rows.folded_tool_call_ids(team_store, session_id="s1", run_id="m1") == set()
    assert summary_rows.folded_tool_call_ids(team_store, session_id="s2", run_id="team-run") == set()


# --- Cuts -----------------------------------------------------------------------------------------


def test_redacting_a_compacted_run_restores_the_runs_before_it(store: ConversationStore) -> None:
    """A cut removes the run holding the event and everything after it; earlier covered runs replay again."""
    _save(store, *(_run(f"r{index}") for index in range(5)))
    assert _chunk(store, ["r0", "r1"], "S1") is not None
    assert _chunk(store, ["r2", "r3"], "S2") is not None

    assert _redact(store, "$r3")

    assert _loaded_ids(store) == ["r2"]
    assert _replayed(store) == "S1"
    assert _save(store, _run("r3"), _run("r4")) == ["removed", "removed"]
    assert _log(store) == ["run:r0", "run:r1", "row:S1", "run:r2"]
    assert _removed(store) == {"r3", "r4"}


def test_a_pending_approval_before_the_cut_survives(store: ConversationStore) -> None:
    """A run paused before the redacted turn did not see it and stays resumable."""
    _save(store, _run("p0", RunStatus.paused), _run("r1"), _run("r2"), _run("r3"))
    assert _chunk(store, ["r1", "r2"], "S1") is not None

    assert _redact(store, "$r2")

    assert _loaded_ids(store) == ["p0", "r1"]
    assert _replayed(store) is None
    assert _keys(store)["p0"] == (1, 0)


def _redaction_basis(store: ConversationStore) -> RedactionBasis:
    with store.transaction(write=False) as connection:
        return read_redaction_basis(connection, store.names, session_id="s1", scope_key=_AGENT)


@pytest.mark.parametrize("conversation_database", ["sqlite"], indirect=True)
def test_redaction_decodes_summary_event_ids_stored_as_sqlite_blobs(store: ConversationStore) -> None:
    """SQLite summary provenance may contain serialized JSON in a BLOB rather than TEXT."""
    _save(store, _run("first"))
    assert _chunk(store, ["first"], "S1") is not None
    with store.transaction(write=True, session_id="s1") as connection:
        connection.execute(
            "UPDATE code_sessions_log_summaries SET event_ids = ?, fold_event_ids = ?, fold_seen_event_ids = ?",
            (b'["$covered"]', b'["$answered"]', b'["$seen"]'),
        )
    basis = _redaction_basis(store)
    (row,) = basis.rows
    assert row.event_ids == {"$covered"}
    assert {"$answered", "$seen"} <= basis.candidates()
    assert basis.first_removed_seq(["$seen"]) == row.through + 1


def test_a_cut_takes_a_run_that_folded_on_both_sides_of_its_pause_whole(store: ConversationStore) -> None:
    """Redacting a turn the resumed run folded removes that run, its earlier fold, and everything after it.

    The read-only cut starts where the redaction's cut does; a cut at a fold row keeps the run that row sorts after,
    and an event no element holds cuts nothing.
    """
    _save(store, _run("r1"))
    running = _run("approval", RunStatus.running)
    assert _fold(store, running, "S1") is not None
    running.status = RunStatus.paused
    assert _save(store, running) == ["written"]
    _save(store, _run("r2"), _run("r3"))
    assert _fold(store, running, "S2") is not None
    assert _keys(store) == {"r1": (1, 0), "S1": (1, 1), "r2": (3, 0), "r3": (4, 0), "S2": (4, 2), "approval": (5, 0)}
    basis = _redaction_basis(store)
    assert basis.first_removed_seq(["$r3"]) == 2
    assert basis.first_removed_seq(["$r1", "$r3"]) == 1
    assert basis.first_removed_seq(["$unknown"]) is None

    assert _redact(store, "$r3")

    assert _log(store) == ["run:r1"]
    assert _loaded_ids(store) == ["r1"]
    assert _replayed(store) is None
    assert _removed(store) == {"r2", "r3", "approval"}


def test_redaction_candidates_are_every_event_an_element_holds_for_a_cut(store: ConversationStore) -> None:
    """Runs of every status and fold rows after the latest barrier hold events; what the barrier retired does not."""
    _save(store, _run("old", seen=["$old-context"]))
    assert _chunk(store, ["old"], "S0") is not None
    summary_rows.retire(store, session=_session(), scope_key=_AGENT)
    _save(store, _run("done"), _run("asks", RunStatus.paused, seen=["$asked"]), _run("failed", RunStatus.error))
    _save(store, _run("member", parent="done"))
    assert _fold(store, _run("live", seen=["$context"]), "S") is not None
    assert delete_runs(store, ["live"], session_id="s1") == {"live"}

    basis = _redaction_basis(store)
    candidates = basis.candidates()

    assert candidates == {"$done", "$asks", "$asked", "$failed", "$live", "$context"}
    assert all(basis.first_removed_seq([event]) for event in candidates)


def test_editing_a_turn_an_older_resumed_run_folded_removes_that_run(store: ConversationStore) -> None:
    """The resumed run's fold summarized the edited turn, so the run built on it goes; the runs before both stay."""
    paused = _run("paused", RunStatus.paused)
    _save(store, _run("r1"), paused, _run("r2"))
    assert _chunk(store, ["r1"], "S0") is not None
    assert _fold(store, paused, "S1") is not None
    assert _log(store) == ["run:r1", "row:S0", "run:r2", "row:S1", "run:paused"]

    assert _edit(store, "$r2")

    assert _log(store) == ["run:r1", "row:S0"]
    assert _replayed(store) == "S0"


@pytest.mark.parametrize("later", [True, False], ids=["later-run", "fold-last"])
@pytest.mark.parametrize("discarded", [False, True], ids=["run-stored", "run-discarded"])
def test_redacting_an_event_only_the_running_turn_read_cuts_at_its_fold(
    store: ConversationStore,
    discarded: bool,
    later: bool,
) -> None:
    """The fold's provenance holds what its turn read, even once that run's row is discarded, and the cut fences it."""
    _save(store, _run("r1"))
    running = _run("live", seen=["$context"])
    assert _fold(store, running, "S") is not None
    if later:
        _save(store, _run("r3"))
    if discarded:
        assert delete_runs(store, ["live"], session_id="s1") == {"live"}

    assert _redact(store, "$context")

    assert _log(store) == ["run:r1"]
    assert _save(store, running) == ["removed"]
    assert _log(store) == ["run:r1"]
    assert _replayed(store) is None


def test_a_fold_row_holds_what_its_turn_answered_for_an_edit_and_what_it_read_for_a_redaction(
    store: ConversationStore,
) -> None:
    """A message the running turn only read is no reply of it, so editing that message keeps the fold."""
    _save(store, _run("r1"))
    running = _run("live", seen=["$context"])
    assert _fold(store, running, "S") is not None
    assert delete_runs(store, ["live"], session_id="s1") == {"live"}

    assert not _edit(store, "$context")
    assert _log(store) == ["run:r1", "row:S"]
    assert _edit(store, "$live")
    assert _log(store) == ["run:r1"]


def test_editing_a_retried_turn_whose_second_attempt_folded_the_first_removes_both(store: ConversationStore) -> None:
    """Both attempts answered the edited message, so neither the first attempt nor the fold survives."""
    _save(store, _run("r0"), _run("attempt-1"))
    second = _run("attempt-2", answered=["$attempt-1"])
    assert _fold(store, second, "S") is not None
    assert _save(store, second) == ["written"]

    assert _edit(store, "$attempt-1")

    assert _log(store) == ["run:r0"]


def test_editing_a_message_a_later_turn_folded_removes_that_turn(store: ConversationStore) -> None:
    """A later turn's fold covered the edited turn, so the edit removes the fold and the later turn."""
    _save(store, _run("r0"), _run("r1"))
    later = _run("bot-turn")
    assert _fold(store, later, "S") is not None
    assert _save(store, later) == ["written"]

    assert _edit(store, "$r1")

    assert _log(store) == ["run:r0"]


def test_a_reply_linked_to_a_covered_run_is_cut_when_redacted(store: ConversationStore) -> None:
    """The link joins the covering row's event sets, so redacting the reply cuts that run and what came after it."""
    _save(store, _run("r1"), _run("r2"), _run("r3"))
    assert _chunk(store, ["r1", "r2"], "S") is not None
    assert store.patch_run_metadata("s1", "r2", {run_metadata_keys.MATRIX_RESPONSE_EVENT_ID_METADATA_KEY: "$reply-r2"})
    assert "$reply-r2" in summary_rows.history_event_ids(store, session_id="s1", scope_key=_AGENT, kind="all")

    assert _redact(store, "$reply-r2")

    assert _log(store) == ["run:r1"]
    assert _replayed(store) is None


def test_edit_cuts_a_summary_whose_range_answered_the_event(store: ConversationStore) -> None:
    """Editing a message a covered run answered removes that run, its summary, and what followed."""
    _save(store, _run("r0"), _run("r1"), _run("r2"))
    assert _chunk(store, ["r0", "r1"], "S1") is not None

    assert _edit(store, "$r1")

    assert _loaded_ids(store) == ["r0"]
    assert _replayed(store) is None


def test_an_edit_of_a_message_a_run_only_read_cuts_nothing(store: ConversationStore) -> None:
    """An edit cuts what answered the message; a redaction also cuts what only read it."""
    _save(store, _run("r0", seen=["$context"]), _run("r1"))
    assert _chunk(store, ["r0"], "S1") is not None

    assert not _edit(store, "$context")
    assert _replayed(store) == "S1"
    assert _redact(store, "$context")
    assert _loaded_ids(store) == []
    assert _log(store) == []


def test_an_edit_removes_the_following_runs_even_without_metadata(store: ConversationStore) -> None:
    """Everything after the run that answered the edited message goes, including runs with no metadata."""
    bare = RunRecord(run_id="bare-after", agent_id="code", session_id="s1", status=RunStatus.completed)
    _save(store, _run("before"), _run("matched"), bare, _run("after"))

    assert _edit(store, "$matched")

    assert _loaded_ids(store) == ["before"]


def test_an_edit_removes_a_team_run_with_its_members(team_store: ConversationStore) -> None:
    """Team edit regeneration deletes the stale team run and its member rows from the team session."""
    _save(
        team_store,
        _run("member", parent="original", agent_id="helper"),
        _team_run("original"),
        _team_run("other"),
        kind="team",
    )

    assert _edit(team_store, "$original", _TEAM)

    assert _loaded_ids(team_store) == []
    assert _query(team_store, "SELECT run_id FROM code_sessions_log_runs") == []
    assert _removed(team_store) == {"original", "other", "member"}


@pytest.mark.parametrize(
    ("metadata_key", "edited"),
    [
        (run_metadata_keys.MATRIX_SOURCE_EVENT_IDS_METADATA_KEY, "$first"),
        (run_metadata_keys.MATRIX_TURN_DISCOVERY_EVENT_IDS_METADATA_KEY, "$selection"),
    ],
    ids=["coalesced-source", "discovery-alias"],
)
def test_an_edit_matches_every_event_a_run_answered(store: ConversationStore, metadata_key: str, edited: str) -> None:
    """A coalesced batch member or an interactive discovery alias identifies the run that answered it."""
    run = RunRecord(
        run_id="answer",
        agent_id="code",
        session_id="s1",
        status=RunStatus.completed,
        metadata={run_metadata_keys.MATRIX_EVENT_ID_METADATA_KEY: "$primary", metadata_key: [edited, "$primary"]},
    )
    _save(store, run)

    assert _edit(store, edited)

    assert _loaded_ids(store) == []


def test_a_cut_stays_in_its_scope_and_session(store: ConversationStore) -> None:
    """Runs and rows of another agent's scope, and of another session, sort apart and stay."""
    _save(store, _run("r0"), _run("other-0", agent_id="other"), _run("r1"), _run("other-1", agent_id="other"))
    assert _chunk(store, ["other-0"], "other scope's", scope_key="agent:other") is not None
    elsewhere = ConversationSession(session_id="s2", kind="agent", owner_id="code")
    assert store.save_run(elsewhere, _run("s2-holder"), record_usage=False) == "written"
    assert not _redact(store, "$s2-holder")
    store.save_run(
        elsewhere,
        RunRecord(run_id="s2-run", agent_id="code", session_id="s2", status=RunStatus.completed),
        record_usage=False,
    )

    assert _redact(store, "$r0")

    assert _log(store) == []
    assert _log(store, "agent:other") == ["run:other-0", "row:other scope's", "run:other-1"]
    assert _query(store, "SELECT run_id FROM code_sessions_log_runs WHERE session_id = 's2' ORDER BY seq") == [
        ("s2-holder",),
        ("s2-run",),
    ]
    assert not _redact(store, "$other-1")


def test_a_member_run_holds_no_event_of_its_own(team_store: ConversationStore) -> None:
    """Only top-level runs are cut at; a member run goes with its team run."""
    _save(
        team_store,
        _run("m1", parent="t1", agent_id="helper", seen=["$only-the-member"]),
        _team_run("t1"),
        kind="team",
    )

    assert not _redact(team_store, "$only-the-member", "agent:helper")
    assert not _redact(team_store, "$only-the-member", _TEAM)

    assert _query(team_store, "SELECT run_id FROM code_sessions_log_runs ORDER BY seq") == [("m1",), ("t1",)]


def test_a_late_save_of_a_cut_run_or_its_member_writes_nothing(team_store: ConversationStore) -> None:
    """A stale copy of a run a cut removed, or of its member, is never written back."""
    _save(team_store, _run("m1", parent="t1", agent_id="helper"), _team_run("t1"), _team_run("t2"), kind="team")

    assert _redact(team_store, "$t1", _TEAM)

    late_member = _run("m2", parent="t1", agent_id="helper")
    assert _save(team_store, _team_run("t1"), late_member, kind="team") == ["removed", "removed"]
    assert _loaded_ids(team_store) == []
    assert _fold(team_store, _team_run("t2", RunStatus.running), "S") is None


def test_redacting_a_team_turn_that_folded_removes_its_member_runs(team_store: ConversationStore) -> None:
    """A team turn's fold goes with the turn, and its delegated member runs go with it."""
    _save(team_store, _team_run("t0"), kind="team")
    team_run = _team_run("team-run", RunStatus.running)
    _save(team_store, _run("member", parent="team-run", agent_id="helper"), kind="team")
    assert _fold(team_store, team_run, "S", members=["member"]) is not None
    team_run.status = RunStatus.completed
    assert _save(team_store, team_run, kind="team") == ["written"]

    assert _redact(team_store, "$team-run", _TEAM)

    assert _log(team_store, _TEAM) == ["run:t0"]
    assert _loaded_ids(team_store) == ["t0"]
    assert _query(team_store, "SELECT run_id FROM code_sessions_log_runs ORDER BY seq") == [("t0",)]


# --- Retirement and legacy summaries --------------------------------------------------------------


def test_retiring_writes_a_barrier_and_removes_every_run_that_folded_mid_turn(store: ConversationStore) -> None:
    """A run whose stored part starts mid-turn would replay without what it built on once its summary retires."""
    _save(store, _run("r1"))
    done = _run("done")
    assert _fold(store, done, "S1") is not None
    assert _save(store, done) == ["written"]
    running = _run("live")
    assert _fold(store, running, "S2") is not None
    # The running turn discarded its row, as an empty run does; its fold still names it.
    assert delete_runs(store, ["live"], session_id="s1") == {"live"}

    summary_rows.retire(store, session=_session(), scope_key=_AGENT)

    assert _log(store) == ["run:r1", "row:S1", "row:S2", "row:None"]
    assert _removed(store) == {"done", "live"}
    assert _save(store, running) == ["removed"]
    assert _replayed(store) is None
    assert _loaded_ids(store) == []
    # The retired folds' provenance holds nothing any more.
    assert not _redact(store, "$done")
    assert not _redact(store, "$live")


def test_a_barrier_is_a_row_without_text_events_or_provenance(
    store: ConversationStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A retirement's barrier records when it was written, through the latest row, with empty event sets."""
    _save(store, _run("r1"))
    assert _chunk(store, ["r1"], "S1") is not None
    monkeypatch.setattr(summary_rows, "time", lambda: 1_750_000_000.5)

    summary_rows.retire(store, session=_session(), scope_key=_AGENT)

    [barrier] = _query(
        store,
        "SELECT through, summary, legacy, created_at, fold_run_id, event_ids, seen_event_ids, fold_event_ids, "
        "fold_seen_event_ids FROM code_sessions_log_summaries WHERE summary IS NULL",
    )
    assert barrier[:5] == (1, None, False, 1_750_000_000, None)
    assert all(not _ids(raw) for raw in barrier[5:])


def test_a_barrier_hides_what_it_retired_from_replay_seen_ids_and_cuts(store: ConversationStore) -> None:
    """Retired summaries and the runs behind them count for nothing, while runs after the barrier still do."""
    _save(store, _run("r1", seen=["$context"]), _run("p2", RunStatus.paused), _run("r3"))
    assert _chunk(store, ["r1", "r3"], "S1") is not None
    assert summary_rows.history_event_ids(store, session_id="s1", scope_key=_AGENT, kind="all") >= {"$r1", "$context"}

    summary_rows.retire(store, session=_session(), scope_key=_AGENT)
    _save(store, _run("r4"))

    assert summary_rows.history_event_ids(store, session_id="s1", scope_key=_AGENT, kind="all") == set()
    assert summary_rows.history_event_ids(store, session_id="s1", scope_key=_AGENT, kind="seen") == set()
    assert _loaded_ids(store) == ["p2", "r4"]
    assert not _redact(store, "$context")
    assert _chunk(store, ["r4"], "S2") is not None
    assert summary_rows.history_event_ids(store, session_id="s1", scope_key=_AGENT, kind="seen") == {"$r4"}
    summary_rows.retire(store, session=_session(), scope_key=_AGENT)
    assert not _redact(store, "$r4")
    assert summary_rows.history_event_ids(store, session_id="s1", scope_key=_AGENT, kind="seen") == set()
    assert _redact(store, "$p2")
    assert _log(store) == ["run:r1", "row:None", "row:None"]


def test_a_fold_racing_a_retirement_is_refused(store: ConversationStore) -> None:
    """Retirement appends a barrier, so a fold read before it would summarize retired history again."""
    _save(store, _run("r1"))
    basis = _basis(store, _AGENT)
    summary_rows.retire(store, session=_session(), scope_key=_AGENT)

    assert _fold(store, _run("live"), "S", basis=basis) is None
    # A barrier with no summary before it covers nothing, so the runs still replay.
    assert _log(store) == ["row:None", "run:r1"]


def test_legacy_event_ids_report_a_legacy_summary_while_it_is_in_force(store: ConversationStore) -> None:
    """A legacy summary is in force while it has text and no barrier follows it, summaries on top of it included."""
    assert summary_rows.legacy_event_ids(store, session_id="s1", scope_key=_AGENT) is None
    _seed_legacy_row(store, "legacy summary", ["$legacy"])
    _save(store, _run("r1"), _run("r2"))
    assert _chunk(store, ["r1"], "legacy summary and r1") is not None

    assert summary_rows.legacy_event_ids(store, session_id="s1", scope_key=_AGENT) == {"$legacy"}
    assert _log(store) == ["row:legacy summary", "run:r1", "row:legacy summary and r1", "run:r2"]

    summary_rows.retire(store, session=_session(), scope_key=_AGENT)

    assert summary_rows.legacy_event_ids(store, session_id="s1", scope_key=_AGENT) is None


@pytest.mark.parametrize("legacy_rows", [1, 2])
def test_cutting_at_the_legacy_row_removes_the_whole_scope(store: ConversationStore, legacy_rows: int) -> None:
    """A legacy summary cannot be split by run, so redacting what it may contain clears every run and row after it."""
    for _ in range(legacy_rows):
        _seed_legacy_row(store, "legacy summary", ["$legacy"])
    _save(store, _run("r1"), _run("p2", RunStatus.paused), _run("r3"))
    assert _chunk(store, ["r1"], "legacy summary and r1") is not None

    assert _redact(store, "$legacy")

    assert _log(store) == []
    assert _loaded_ids(store) == []
    assert _replayed(store) is None
    assert _removed(store) == {"r1", "p2", "r3"}


def test_cutting_at_the_legacy_row_does_nothing_once_it_retired(store: ConversationStore) -> None:
    """A retired legacy summary is not in force, so there is nothing to cut at."""
    _seed_legacy_row(store, "legacy summary", ["$legacy"])
    _save(store, _run("r1"))
    summary_rows.retire(store, session=_session(), scope_key=_AGENT)

    summary_rows.cut_at_legacy_row(store, session=_session(), scope_key=_AGENT)

    assert _log(store) == ["row:legacy summary", "row:None", "run:r1"]


def test_redacting_a_loaded_run_retires_a_legacy_summary(store: ConversationStore) -> None:
    """Legacy summaries lack complete provenance, so removing a run for any other event retires them."""
    _seed_legacy_row(store, "legacy summary", ["$legacy"])
    _save(store, _run("r1"), _run("r2"), _run("r3"))
    assert _chunk(store, ["r1"], "legacy summary and r1") is not None

    assert _redact(store, "$r3")

    assert _replayed(store) is None
    assert _loaded_ids(store) == ["r2"]
    assert summary_rows.legacy_event_ids(store, session_id="s1", scope_key=_AGENT) is None
    assert summary_rows.history_event_ids(store, session_id="s1", scope_key=_AGENT, kind="seen") == set()
    assert _log(store) == ["row:legacy summary", "run:r1", "row:legacy summary and r1", "row:None", "run:r2"]


def test_a_retired_legacy_summary_stays_retired_after_a_later_cut(store: ConversationStore) -> None:
    """A cut before the retirement barrier brings back neither the retired summaries nor the runs behind it."""
    _seed_legacy_row(store, "legacy summary", ["$legacy"])
    _save(store, _run("r1"), _run("c1", RunStatus.cancelled, seen=["$late-redaction"]), _run("r2"), _run("r3"))
    assert _chunk(store, ["r1"], "legacy summary and r1") is not None
    assert _redact(store, "$r3")

    assert _redact(store, "$late-redaction")

    assert _replayed(store) is None
    assert _loaded_ids(store) == []
    assert _log(store) == ["row:legacy summary", "run:r1", "row:legacy summary and r1", "row:None"]


def test_an_edit_keeps_a_legacy_summary_in_force(store: ConversationStore) -> None:
    """An edit cuts what answered the message and never clears or retires a legacy summary, even one that may hold it."""
    _seed_legacy_row(store, "legacy summary", ["$r1"])
    _save(store, _run("r0"), _run("r1"))

    assert _edit(store, "$r1")

    assert _replayed(store) == "legacy summary"
    assert _loaded_ids(store) == ["r0"]
    assert summary_rows.legacy_event_ids(store, session_id="s1", scope_key=_AGENT) == {"$r1"}


def test_text_compaction_cas_rejects_same_seq_interrupted_answer_replacement(store: ConversationStore) -> None:
    """An in-place save_interrupted_record rewrite without moving seq invalidates chunk and fold CAS proofs."""
    _save(store, _run("r0"), _run("r1"))
    session = _loaded(store)
    stale_snapshot = _loaded(store)
    chunk_basis = read_chunk_basis(store, session, session.runs, previous_summary=None)
    fold_basis = read_fold_basis(store, session)
    assert chunk_basis is not None
    assert fold_basis is not None
    seq_before = _query(store, "SELECT run_id, seq FROM code_sessions_log_runs ORDER BY seq")

    separate = _loaded(store)
    rewritten = separate.runs[0]
    rewritten.messages[0].content = "Edited in place without moving the log sequence."
    assert store.save_interrupted_record(separate, rewritten) == "written"
    assert _query(store, "SELECT run_id, seq FROM code_sessions_log_runs ORDER BY seq") == seq_before

    # Both already-captured proofs and a fresh proof carrying the stale snapshot reject publication of the rewritten run.
    stale_proof = read_chunk_basis(store, stale_snapshot, stale_snapshot.runs, previous_summary=None)
    assert stale_proof is not None
    assert not append_compaction_chunk(
        store,
        session=stale_snapshot,
        basis=stale_proof,
        included_run_ids=("r0",),
        summary="stale snapshot chunk",
    )
    assert not append_compaction_chunk(
        store,
        session=session,
        basis=chunk_basis,
        included_run_ids=("r0",),
        summary="stale chunk",
    )
    assert not append_fold(
        store,
        session=session,
        basis=fold_basis,
        summary="stale fold",
        fold=Fold(run=_run("live"), messages=(), member_run_ids=frozenset()),
    )
    assert _query(store, "SELECT id, summary FROM code_sessions_log_summaries") == []

    # Publication compares only the included prefix: rewriting an unincluded suffix run does not block chunk 1.
    fresh = _loaded(store)
    stale_remaining = list(fresh.runs)
    chunk_proof = read_chunk_basis(store, fresh, stale_remaining, previous_summary=None)
    assert chunk_proof is not None
    suffix_writer = _loaded(store)
    suffix_writer.runs[1].messages[0].content = "Suffix rewritten in place."
    assert store.save_interrupted_record(suffix_writer, suffix_writer.runs[1]) == "written"
    assert append_compaction_chunk(
        store,
        session=fresh,
        basis=chunk_proof,
        included_run_ids=("r0",),
        summary="S0 unaffected by suffix",
    )
    # Chunk 1 reloaded fresh.runs with the rewritten r1, while stale_remaining still holds the old snapshot.
    # A new chunk-2 proof built from stale_remaining must bind to the stale snapshot (not fresh.runs) and reject.
    assert fresh.runs[0].messages[0].content == "Suffix rewritten in place."
    assert stale_remaining[1].messages[0].content != "Suffix rewritten in place."
    stale_chunk2_proof = read_chunk_basis(
        store,
        fresh,
        stale_remaining[1:],
        previous_summary="S0 unaffected by suffix",
    )
    assert stale_chunk2_proof is not None
    assert not append_compaction_chunk(
        store,
        session=fresh,
        basis=stale_chunk2_proof,
        included_run_ids=("r1",),
        summary="S1 stale suffix",
    )
    assert _replayed(store) == "S0 unaffected by suffix"
    assert _loaded(store).runs[0].messages[0].content == "Suffix rewritten in place."

    fresh_chunk2_proof = read_chunk_basis(
        store,
        fresh,
        fresh.runs,
        previous_summary="S0 unaffected by suffix",
    )
    assert fresh_chunk2_proof is not None
    assert append_compaction_chunk(
        store,
        session=fresh,
        basis=fresh_chunk2_proof,
        included_run_ids=("r1",),
        summary="S1 fresh suffix",
    )


def test_ordinary_chunk_permits_unrelated_later_append_while_idle_tail_guard_rejects_paused_or_metadata_change(
    store: ConversationStore,
) -> None:
    """Ordinary chunks permit unrelated later appends; idle tail proofs reject paused runs and scope-state drift."""
    _save(store, _run("r0"), _run("r1"))
    session = _loaded(store)
    ordinary = read_chunk_basis(store, session, session.runs[:1], previous_summary=None)
    idle_for_paused = read_chunk_basis(
        store,
        session,
        session.runs,
        previous_summary=None,
        require_unmodified_tail=True,
    )
    assert ordinary is not None
    assert idle_for_paused is not None

    # A paused member run leaves the top-level tail seq unchanged but must fail the idle proof.
    separate = _loaded(store)
    paused_member = _run("paused-member", RunStatus.paused, parent="r1")
    assert store.save_interrupted_record(separate, paused_member) == "written"
    assert not append_compaction_chunk(
        store,
        session=session,
        basis=idle_for_paused,
        included_run_ids=("r0", "r1"),
        summary="idle with paused member",
        require_unmodified_tail=True,
    )

    # An unrelated later top-level run still permits the ordinary chunk covering only r0.
    _save(store, _run("r2"))
    assert append_compaction_chunk(
        store,
        session=session,
        basis=ordinary,
        included_run_ids=("r0",),
        summary="S0",
    )
    assert _replayed(store) == "S0"

    # A concurrent scope-metadata change (e.g. queued manual compaction) rejects an idle tail proof.
    assert delete_runs(store, ["paused-member"], session_id="s1") == {"paused-member"}
    fresh = _loaded(store)
    idle_for_meta = read_chunk_basis(
        store,
        fresh,
        fresh.runs,
        previous_summary="S0",
        require_unmodified_tail=True,
    )
    assert idle_for_meta is not None
    other = _loaded(store)
    set_force_compaction(store, session=other, forced=True, focus="keep decisions")
    assert not append_compaction_chunk(
        store,
        session=fresh,
        basis=idle_for_meta,
        included_run_ids=("r1", "r2"),
        summary="idle after manual flag",
        require_unmodified_tail=True,
    )
    assert _replayed(store) == "S0"


@pytest.mark.asyncio
async def test_blanking_deleted_prompts_preserves_order_and_only_writes_once(store: ConversationStore) -> None:
    """An untagged answer loses its prompt; a tagged coalesced answer keeps its other source."""
    tag = render_msg_tag(sender="@ash:x", event_id="$deleted", body="Old words.")
    note = render_msg_tag(sender="@ash:x", event_id="$deleted", body="[message deleted]")
    kept = render_msg_tag(sender="@ash:x", event_id="$kept", body="Keep these words.")
    relay = Message(role="user", content=render_msg_tag(sender="@ash:x", event_id="$other", body="Relay."))
    model = ModelProvenance("scripted", "Synthetic")
    answer = Message(role="assistant", content=f"Quoting {tag}", meta=MessageMeta(model=model))
    coalesced = Message(role="user", content=f"{tag}\n{kept}")
    assert (
        _save(
            store,
            _run("relay", answered=("$deleted",), messages=[relay, answer]),
            _run("coalesced", answered=("$deleted", "$kept"), messages=[coalesced, answer]),
            _run("untouched"),
            _run("waiting", RunStatus.paused),
        )
        == ["written"] * 4
    )
    before = store.list_runs("s1")
    query = "SELECT seq, status FROM code_sessions_log_runs WHERE session_id = ? ORDER BY seq"
    ordering = _query(store, query, "s1")

    async def redacted(ids: tuple[str, ...]) -> dict[str, str | None]:
        assert "$deleted" in ids
        return {"$deleted": None}

    async def blank() -> list[str]:
        return await blank_redacted_messages(lambda: store, "s1", redacted, waiting_run_id="waiting")

    with patch.object(
        ConversationStore,
        "save_interrupted_record",
        autospec=True,
        side_effect=ConversationStore.save_interrupted_record,
    ) as save:
        assert await blank() == ["$deleted"]
        assert save.call_count == 2
        assert await blank() == ["$deleted"]
        assert save.call_count == 2

    assert _query(store, query, "s1") == ordering
    assert store.list_runs("s1") == [
        replace(before[0], messages=[replace(relay, content="[message deleted]"), answer]),
        replace(before[1], messages=[replace(coalesced, content=f"{note}\n{kept}"), answer]),
        *before[2:],
    ]
