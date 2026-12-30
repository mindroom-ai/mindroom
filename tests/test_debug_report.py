"""Tests for `mindroom debug-report`."""

from __future__ import annotations

import dataclasses
import json
import os
import sqlite3
import sys
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from typer.testing import CliRunner

from mindroom.cli import debug_report_collection as debug_report_module
from mindroom.cli.debug_report import _resolve_sources
from mindroom.cli.debug_report_collection import (
    DebugReportSources,
    _postgres_query,
    _read_journal,
    _read_jsonl_records,
    _read_log_lines,
    _read_runs,
    _sqlite_query,
    build_debug_report,
    collect_ids,
)
from mindroom.cli.main import app
from mindroom.constants import resolve_runtime_paths
from mindroom.event_journal.opening import _event_journal_sqlite_path
from mindroom.event_journal.schema import POSTGRES_DIALECT, SQLITE_DIALECT, schema_statements
from mindroom.history.session_context import _team_scope_state_root
from mindroom.history.types import HistoryScope
from mindroom.llm.messages import Message
from mindroom.llm.runs import RunRecord, RunStatus, ToolExecution
from mindroom.providers.pipeline import request_log as request_log_stage
from mindroom.session_ids import create_session_id
from mindroom.session_storage import summary_rows
from mindroom.session_storage.agent_storage import (
    create_agent_state_storage,
    prepare_conversation_database,
    state_store_key,
)
from mindroom.session_storage.legacy_agno3_conversion import _BACKUP_SUFFIX
from mindroom.session_storage.store import ConversationStore
from mindroom.session_storage.types import ConversationSession
from mindroom.storage_format import CURRENT_STORAGE_FORMAT_VERSION
from mindroom.tool_system import tool_calls
from mindroom.tool_system.worker_routing import (
    agent_scope_root_path,
    agent_workspace_root_path,
    private_instance_scope_root_path,
)
from mindroom.usage.storage import SYSTEM_USAGE_STORAGE_NAME
from tests.history_helpers import store_fold
from tests.runtime_fixture_helpers import test_runtime_paths
from tests.session_storage.agno_layout import recorded_owner
from tests.session_storage.goldens import golden_stores
from tests.support.postgres import postgres_journal_schema_url
from tests.support.sessions import seed_session

if sys.version_info >= (3, 14):
    from compression import zstd
else:
    from backports import zstd

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence
    from typing import Any, TextIO

    from mindroom.config.database import ResolvedStoreDatabase

ROOM = "!room:example.com"

runner = CliRunner()


def _report() -> dict[str, object]:
    return {
        "type": "io.mindroom.bug_report",
        "version": 1,
        "target": {"roomId": ROOM, "threadId": "$root", "eventId": "$reply"},
        "events": [
            {"event": {"event_id": "$root", "content": {"body": "hi"}}, "latestEdit": None},
            {"event": {"event_id": "~!room:example.com:m1", "content": {}}, "latestEdit": None},
            {
                "event": {
                    "event_id": "$reply",
                    "content": {"io.mindroom.ai_run": {"run_id": "run-1", "session_id": f"{ROOM}:$root"}},
                },
                "latestEdit": {
                    "event_id": "$edit",
                    "content": {"m.new_content": {"io.mindroom.ai_run": {"run_id": "run-2"}}},
                },
            },
        ],
    }


def test_collect_ids_reads_targets_events_edits_and_nested_ai_runs() -> None:
    """Targets, events, edits, and ai_run blocks nested in m.new_content all contribute ids."""
    ids = collect_ids(_report())
    assert ids.room_id == ROOM
    assert ids.thread_id == "$root"
    assert ids.event_ids == frozenset({"$root", "$reply", "$edit"})
    assert ids.run_ids == frozenset({"run-1", "run-2"})
    assert ids.session_ids == frozenset({f"{ROOM}:$root"})


def test_collect_ids_merges_flags_and_derives_unthreaded_session() -> None:
    """Flags merge in, local echoes are dropped, and an unthreaded room maps to a bare-room session."""
    ids = collect_ids(None, event_ids=["$a", "~local"], room_id=ROOM)
    assert ids.event_ids == frozenset({"$a"})
    assert ids.session_ids == frozenset({ROOM})
    assert not ids.is_empty()
    assert collect_ids(None).is_empty()


_TURN_INSERT = (
    "INSERT INTO turns (agent_name, turn_key, anchor_event_id, room_id, completed, history_scope_json, "
    "command_execution_started, updated_at) VALUES (?, ?, ?, ?, TRUE, ?, FALSE, 1)"
)
_SOURCE_INSERT = "INSERT INTO turn_sources (agent_name, event_id, turn_key, ordinal) VALUES (?, ?, ?, 0)"
_ALIAS_INSERT = "INSERT INTO turn_aliases (agent_name, turn_key, event_id) VALUES (?, ?, ?)"
_REVISION_INSERT = (
    "INSERT INTO turn_revisions (agent_name, turn_key, revision_id, source_event_id, timestamp_ms, response_event_id) "
    "VALUES (?, ?, ?, ?, ?, ?)"
)
_REDACTION_INSERT = "INSERT INTO event_redactions (agent_name, room_id, event_id) VALUES (?, ?, ?)"
_SCOPE = {"kind": "agent", "scope_id": "general"}
_JOURNAL_INSERT = (
    "INSERT INTO journal_events (principal_id, event_id, room_id, thread_id, kind, sender, "
    "origin_server_ts, source_json, membership_epoch, state) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
)
_OUTBOX_INSERT = (
    "INSERT INTO matrix_delivery_outbox (principal_id, delivery_id, stage, event_type, room_id, membership_epoch, "
    "thread_id, transaction_id, payload_json, result_json, created_at_ns) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
)


def test_runtime_names_and_paths_copied_by_the_reader_match_the_runtime(tmp_path: Path) -> None:
    """The reader stays stdlib-only, so its copies of runtime names and file layouts are pinned to the originals."""
    assert collect_ids(None, room_id=ROOM, thread_id="$root").session_ids == {create_session_id(ROOM, "$root")}
    assert collect_ids(None, room_id=ROOM).session_ids == {create_session_id(ROOM, None)}
    assert debug_report_module._TOOL_CALL_ROTATIONS == tool_calls._TOOL_CALL_LOG_BACKUPS

    runtime_paths = resolve_runtime_paths(
        config_path=tmp_path / "absent.yaml",
        storage_path=tmp_path / "storage",
        process_env={},
    )
    sources = _resolve_sources(runtime_paths)
    assert sources.llm_request_log_dir == runtime_paths.storage_root / "logs" / "llm_requests"

    tool_call_log = tool_calls._tool_call_log_path(runtime_paths.storage_root)
    request_log = request_log_stage._daily_log_path(None, runtime_paths.storage_root, datetime.now().astimezone())
    for log in (tool_call_log, request_log):
        log.parent.mkdir(parents=True)
        log.write_text(json.dumps({"correlation_id": "$user"}) + "\n", encoding="utf-8")
    document = build_debug_report(sources, collect_ids(None, event_ids=["$user"]), generated_at="now")
    assert document["sources"]["tool_calls"]["paths"] == [str(tool_call_log)]
    assert document["sources"]["llm_requests"]["paths"] == [str(request_log)]
    # No journal exists yet, so the missing source names where the reader looked.
    assert document["sources"]["turns"]["paths"] == [str(_event_journal_sqlite_path(runtime_paths.storage_root))]


def _seed_turn(db: sqlite3.Connection, source: str, *, aliases: Sequence[str] = ()) -> None:
    """Store one answered turn of one source, keyed by that source, as the runtime's rows hold it."""
    db.execute(_TURN_INSERT, ("general", f"turn{source}", source, ROOM, json.dumps(_SCOPE)))
    db.execute(_SOURCE_INSERT, ("general", source, f"turn{source}"))
    for alias in aliases:
        db.execute(_ALIAS_INSERT, ("general", f"turn{source}", alias))


def _seed_journal(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db:
        for statement in schema_statements(SQLITE_DIALECT):
            db.execute(statement)
        _seed_turn(db, "$user", aliases=("$relayed",))
        _seed_turn(db, "$unrelated")
        db.execute(_REVISION_INSERT, ("general", "turn$user", "$edit", "$user", 5, "$answer"))
        db.executemany(_REDACTION_INSERT, [("general", ROOM, "$late"), ("general", ROOM, "$unrelated")])
        alice, bob = "@alice:example.com", "@bob:example.com"
        db.executemany(
            _JOURNAL_INSERT,
            [
                ("general@x", "$user", ROOM, "$root", "message", alice, 1, '{"a": 1}', 1, "settled"),
                ("general@x", "$late", ROOM, "$root", "message", alice, 2, "{}", 1, "pending"),
                ("general@x", "$other", "!other:example.com", "", "message", bob, 3, "{}", 1, "settled"),
            ],
        )
        payload = json.dumps({"msgtype": "m.text", "body": "answer"})
        db.executemany(
            _OUTBOX_INSERT,
            [
                ("general@x", "d1", "final", "m.room.message", ROOM, 1, "$root", "t1", payload, '{"ok": true}', 1),
                ("general@x", "d2", "final", "m.room.message", ROOM, 1, "$elsewhere", "t2", payload, None, 2),
            ],
        )
        db.commit()


def test_read_journal_matches_events_and_thread_and_decodes_json(tmp_path: Path) -> None:
    """Turns match by source event id, journal rows by event id or thread, and JSON columns come back decoded."""
    path = tmp_path / "event_journal.db"
    _seed_journal(path)
    ids = collect_ids(None, event_ids=["$user"], room_id=ROOM, thread_id="$root")
    with _sqlite_query(path) as query:
        results = _read_journal(query, ids, str(path))

    turns = results["turns"]
    assert turns.status == "ok"
    assert [item["anchor_event_id"] for item in turns.items] == ["$user"]
    assert turns.items[0]["history_scope_json"] == _SCOPE
    assert [source["event_id"] for source in turns.items[0]["sources"]] == ["$user"]
    assert [alias["event_id"] for alias in turns.items[0]["aliases"]] == ["$relayed"]
    (revision,) = turns.items[0]["revisions"]
    assert (revision["revision_id"], revision["timestamp_ms"], revision["response_event_id"]) == ("$edit", 5, "$answer")
    # A redaction is reported for an event the thread admitted, even when no turn answered it.
    assert [item["event_id"] for item in results["event_redactions"].items] == ["$late"]

    events = results["journal_events"].items
    assert [item["event_id"] for item in events] == ["$user", "$late"]
    assert events[0]["source_json"] == {"a": 1}
    outbox = results["delivery_outbox"]
    assert outbox.status == "ok"
    assert [item["delivery_id"] for item in outbox.items] == ["d1"]
    assert outbox.items[0]["payload_json"] == {"msgtype": "m.text", "body": "answer"}
    assert outbox.items[0]["result_json"] == {"ok": True}


def test_read_journal_matches_a_turn_by_the_message_it_answers_for(tmp_path: Path) -> None:
    """A turn whose source differs from the reported event still matches through the message it answers for."""
    path = tmp_path / "event_journal.db"
    _seed_journal(path)
    with closing(sqlite3.connect(path)) as db:
        _seed_turn(db, "$relay", aliases=("$original",))
        db.commit()
    with _sqlite_query(path) as query:
        results = _read_journal(query, collect_ids(None, event_ids=["$original"]), str(path))
    assert [item["anchor_event_id"] for item in results["turns"].items] == ["$relay"]


def test_read_journal_returns_the_turns_of_every_event_in_the_thread(tmp_path: Path) -> None:
    """Naming only the room and thread still returns the turn of a later event the thread admitted."""
    path = tmp_path / "event_journal.db"
    _seed_journal(path)
    with closing(sqlite3.connect(path)) as db:
        _seed_turn(db, "$late")
        db.commit()
    ids = collect_ids(None, room_id=ROOM, thread_id="$root")
    assert ids.event_ids == frozenset({"$root"})
    with _sqlite_query(path) as query:
        results = _read_journal(query, ids, str(path))
    assert [item["event_id"] for item in results["journal_events"].items] == ["$user", "$late"]
    assert sorted(item["anchor_event_id"] for item in results["turns"].items) == ["$late", "$user"]


def test_read_journal_without_thread_matches_event_ids_only(tmp_path: Path) -> None:
    """Without a thread, only the named events are read and the outbox is not queried."""
    path = tmp_path / "event_journal.db"
    _seed_journal(path)
    with _sqlite_query(path) as query:
        results = _read_journal(query, collect_ids(None, event_ids=["$late"], room_id=ROOM), str(path))
    assert [item["event_id"] for item in results["journal_events"].items] == ["$late"]
    assert results["delivery_outbox"].items == []


def test_sqlite_query_is_read_only(tmp_path: Path) -> None:
    """The reader opens the database read-only, so it cannot change the stored data."""
    path = tmp_path / "event_journal.db"
    _seed_journal(path)
    with _sqlite_query(path) as query, pytest.raises(sqlite3.OperationalError):
        query("DELETE FROM turns", [])


def test_sqlite_query_accepts_a_relative_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A relative database path resolves against the working directory instead of raising."""
    _seed_journal(tmp_path / "event_journal.db")
    monkeypatch.chdir(tmp_path)
    with _sqlite_query(Path("event_journal.db")) as query:
        assert len(query("SELECT * FROM turns", [])) == 2


def test_postgres_query_reads_the_journal_and_cannot_write(postgres_journal_url: str) -> None:
    """The PostgreSQL reader returns the same shape as SQLite and refuses writes on its autocommit connection."""
    import psycopg  # noqa: PLC0415 - psycopg ships with the optional postgres extra

    database_url = postgres_journal_schema_url(postgres_journal_url)
    with psycopg.connect(database_url, autocommit=True) as db:
        for statement in schema_statements(POSTGRES_DIALECT):
            db.execute(statement)
        db.execute(_TURN_INSERT.replace("?", "%s"), ("general", "turn$user", "$user", ROOM, json.dumps(_SCOPE)))
        db.execute(_SOURCE_INSERT.replace("?", "%s"), ("general", "$user", "turn$user"))

    ids = collect_ids(None, event_ids=["$user"], room_id=ROOM, thread_id="$root")
    with _postgres_query(database_url) as query:
        results = _read_journal(query, ids, "postgres")
        with pytest.raises(psycopg.errors.ReadOnlySqlTransaction):
            query("DELETE FROM turns", [])

    (turn,) = results["turns"].items
    assert (turn["agent_name"], turn["turn_key"], turn["anchor_event_id"], turn["room_id"]) == (
        "general",
        "turn$user",
        "$user",
        ROOM,
    )
    assert turn["history_scope_json"] == _SCOPE
    assert [source["event_id"] for source in turn["sources"]] == ["$user"]
    assert results["journal_events"].items == []
    with psycopg.connect(database_url, autocommit=True) as db:
        assert db.execute("SELECT count(*) FROM turns").fetchone() == (1,)


def _seed_runs(state_root: Path, session_id: str, runs: Sequence[tuple[str, int]]) -> None:
    """Persist one session holding `(run_id, created_at)` runs in the conversation database under `state_root`."""
    storage = create_agent_state_storage(state_root.name, state_root)
    seed_session(
        storage,
        ConversationSession(
            kind="agent",
            session_id=session_id,
            owner_id=state_root.name,
            runs=[
                RunRecord(
                    run_id=run_id,
                    agent_id=state_root.name,
                    session_id=session_id,
                    user_id="@alice:example.com",
                    created_at=created_at,
                    status=RunStatus.completed,
                    metadata={"matrix_event_id": "$user"},
                    messages=[Message(role="user", content=f"question {run_id}")],
                    tools=[ToolExecution(tool_call_id=f"{run_id}-{call}", tool_name="shell") for call in "ab"],
                )
                for run_id, created_at in runs
            ],
            created_at=1_723_837_600,
        ),
    )


def _seed_general_runs(storage_root: Path) -> None:
    _seed_runs(storage_root / "agent_state" / "agents" / "general", f"{ROOM}:$root", [("run-1", 1_723_837_600)])
    _seed_runs(
        storage_root / "agent_state" / "agents" / "general",
        "!other:example.com",
        [("run-other", 1_723_837_600)],
    )


def test_read_runs_matches_session_and_decodes_its_rows(tmp_path: Path) -> None:
    """Runs match by session id, and each run row comes with its message and tool rows, JSON columns as nested objects."""
    _seed_general_runs(tmp_path)
    ids = collect_ids(None, room_id=ROOM, thread_id="$root")
    result = _read_runs(tmp_path, ids, agent_root=tmp_path / "agent_state")
    assert result.status == "ok"
    [item] = result.items
    assert item["run_id"] == "run-1"
    assert item["table"] == "general_sessions_log_runs"
    assert item["metadata"] == {"matrix_event_id": "$user"}
    assert item["record"]["user_id"] == "@alice:example.com"
    assert [(message["folded_by"], message["data"]["content"]) for message in item["messages"]] == [
        (None, "question run-1"),
    ]
    assert [tool["tool_call_id"] for tool in item["tools"]] == ["run-1-a", "run-1-b"]


def test_read_runs_names_the_fold_that_took_a_message(tmp_path: Path) -> None:
    """A message a mid-turn fold took follows the run's stored messages and names that fold's summary row."""
    _seed_general_runs(tmp_path)
    storage = create_agent_state_storage("general", tmp_path / "agent_state" / "agents" / "general")
    scope = HistoryScope(kind="agent", scope_id="general")
    fold_id = store_fold(storage, f"{ROOM}:$root", scope, "run-1", tool_call_ids=["call-1"])

    result = _read_runs(
        tmp_path,
        collect_ids(None, room_id=ROOM, thread_id="$root"),
        agent_root=tmp_path / "agent_state",
    )

    [item] = result.items
    assert [(message["folded_by"], message["data"].get("tool_call_id")) for message in item["messages"]] == [
        (None, None),
        (fold_id, "call-1"),
    ]


def test_read_runs_lists_a_folds_messages_in_its_order_when_some_were_stored(
    tmp_path: Path,
    conversation_database: ResolvedStoreDatabase,
) -> None:
    """A fold that takes messages the run already stored, beside ones it did not, lists them in the fold's order."""
    state_root = tmp_path / "agent_state" / "agents" / "general"
    scope = HistoryScope(kind="agent", scope_id="general")
    storage = (
        ConversationStore.from_database(
            state_root / "sessions" / "general.db",
            conversation_database,
            state_store_key("general", scope),
        )
        if conversation_database.backend == "postgres"
        else create_agent_state_storage("general", state_root)
    )
    session = ConversationSession(kind="agent", session_id=f"{ROOM}:$root", owner_id="general")
    stored = [Message(role="user", content=f"m{index}", id=f"m{index}") for index in range(1, 6)]
    run = RunRecord(
        run_id="run-1",
        agent_id="general",
        session_id=session.session_id,
        status=RunStatus.paused,
        messages=stored,
    )
    assert storage.save_run(session, run, record_usage=False) == "written"
    unstored = [Message(role="tool", content=f"r{index}", id=f"r{index}", tool_call_id=f"c{index}") for index in (1, 2)]
    # The fold takes the turn's later stored exchanges and the ones after them that no save stored yet.
    folded = (stored[3], stored[4], *unstored)
    fold_id = summary_rows.append_summary(
        storage,
        session_id=session.session_id,
        scope_key=scope.key,
        proof=summary_rows.StoredPrefixProof(based_on=None, covered=()),
        summary="S",
        fold=summary_rows.Fold(run=run, messages=folded, member_run_ids=frozenset()),
    )

    sources = dataclasses.replace(_sources(tmp_path), session_storage=conversation_database)
    result = build_debug_report(sources, collect_ids(None, room_id=ROOM, thread_id="$root"), generated_at="now")

    [item] = result["sources"]["runs"]["items"]
    assert [(message["folded_by"], message["data"]["content"]) for message in item["messages"]] == [
        (None, "m1"),
        (None, "m2"),
        (None, "m3"),
        (fold_id, "m4"),
        (fold_id, "m5"),
        (fold_id, "r1"),
        (fold_id, "r2"),
    ]


def test_read_runs_reads_converted_goldens_and_names_unconverted_databases(tmp_path: Path) -> None:
    """A database from before storage v2 is an error until it is converted; then its runs read, its backup never."""
    goldens = [store for store in golden_stores() if store.db_path.startswith(("agents/", "teams/"))]
    assert any(store.db_path.startswith("agents/") and store.sessions for store in goldens)
    databases = [
        store.restore(tmp_path / "agent_state" if store.db_path.startswith("agents/") else tmp_path)
        for store in goldens
    ]
    ids = dataclasses.replace(
        collect_ids(None, event_ids=["$x"]),
        session_ids=frozenset(session_id for store in goldens for session_id in store.sessions),
    )

    unconverted = _read_runs(tmp_path, ids, agent_root=tmp_path / "agent_state")

    assert unconverted.status == "error"
    assert unconverted.error is not None
    assert unconverted.error.count("not converted to the current storage layout") == len(databases)

    for store, database in zip(goldens, databases, strict=True):
        prepare_conversation_database(database, store.names, recorded_owner(database))
        assert database.with_name(f"{database.name}{_BACKUP_SUFFIX}").is_file()
    converted = _read_runs(tmp_path, ids, agent_root=tmp_path / "agent_state")

    assert converted.status == "ok"
    assert converted.error is None
    assert converted.paths == sorted(str(database) for database in databases)
    for store, database in zip(goldens, databases, strict=True):
        stored = ConversationStore(database)
        for session_id in store.sessions:
            reported = {item["run_id"]: item for item in converted.items if item["session_id"] == session_id}
            runs = stored.list_runs(session_id)
            if store.db_path.startswith("agents/"):
                assert reported
            assert sorted(reported) == sorted(run.run_id for run in runs)
            for run in runs:
                replayed = [message["data"] for message in reported[run.run_id]["messages"] if not message["folded_by"]]
                assert replayed == [message.to_dict() for message in run.messages]
                assert reported[run.run_id]["tools"] == run.to_dict().get("tools")


def test_read_runs_matches_a_run_id_alone(tmp_path: Path) -> None:
    """Without a room there is no session to match, and a run is still found by its run ID."""
    _seed_general_runs(tmp_path)
    ids = dataclasses.replace(collect_ids(None, event_ids=["$x"]), run_ids=frozenset({"run-other"}))
    assert ids.session_ids == frozenset()
    result = _read_runs(tmp_path, ids, agent_root=tmp_path / "agent_state")
    assert [item["run_id"] for item in result.items] == ["run-other"]


def test_read_runs_keeps_the_newest_runs_across_databases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Beyond the cap the oldest runs by created_at are dropped and counted, even within one table inserted out of order.

    The kept runs come oldest first.
    """
    monkeypatch.setattr(debug_report_module, "_MAX_RUNS", 2)
    _seed_runs(
        tmp_path / "agent_state" / "agents" / "general",
        ROOM,
        [("run-300", 300), ("run-100", 100), ("run-200", 200)],
    )
    _seed_runs(tmp_path / "teams" / "crew", ROOM, [("run-250", 250)])

    result = _read_runs(tmp_path, collect_ids(None, room_id=ROOM), agent_root=tmp_path / "agent_state")

    assert result.status == "ok"
    assert [item["run_id"] for item in result.items] == ["run-250", "run-300"]
    assert result.dropped == 2
    assert {item["table"] for item in result.items} == {"general_sessions_log_runs", "crew_sessions_log_runs"}


def test_read_runs_reads_only_the_runtime_session_database_layouts(tmp_path: Path) -> None:
    """Agent, team, private-instance, and system databases are read; a sessions/ folder in a workspace is not.

    The state roots come from the runtime's own helpers, so the reader's copied layouts are pinned to them.
    """
    runtime_paths = test_runtime_paths(tmp_path)
    root = runtime_paths.storage_root
    state_roots = [
        agent_scope_root_path(root / "agent_state", "general"),
        _team_scope_state_root(storage_name="crew", runtime_paths=runtime_paths),
        private_instance_scope_root_path(root / "agent_state", "worker-1") / "helper",
        root / SYSTEM_USAGE_STORAGE_NAME,
    ]
    for state_root in [*state_roots, agent_workspace_root_path(root, "general")]:
        _seed_runs(state_root, f"{ROOM}:$root", [(f"run-{state_root.name}", 1_723_837_600)])

    result = _read_runs(root, collect_ids(None, room_id=ROOM, thread_id="$root"), agent_root=root / "agent_state")

    assert result.paths == sorted(str(state_root / "sessions" / f"{state_root.name}.db") for state_root in state_roots)
    assert sorted(item["run_id"] for item in result.items) == ["run-crew", "run-general", "run-helper", "run-system"]


def test_read_runs_reports_missing_databases(tmp_path: Path) -> None:
    """A session root without databases is reported as missing."""
    result = _read_runs(tmp_path, collect_ids(None, room_id=ROOM), agent_root=tmp_path / "agent_state")
    assert result.status == "missing"


def _seed_files(storage_root: Path) -> None:
    tracking = storage_root / "tracking"
    tracking.mkdir(parents=True, exist_ok=True)
    (tracking / "tool_calls.jsonl.1").write_text(
        json.dumps({"tool_name": "old", "correlation_id": "$user"}) + "\n",
        encoding="utf-8",
    )
    (tracking / "tool_calls.jsonl").write_text(
        json.dumps({"tool_name": "shell", "correlation_id": "$user", "result": "ok"})
        + "\n"
        + json.dumps({"tool_name": "other", "correlation_id": "$elsewhere"})
        + "\n"
        + "not json $user\n",
        encoding="utf-8",
    )
    llm = storage_root / "logs" / "llm_requests"
    llm.mkdir(parents=True, exist_ok=True)
    (llm / "llm-requests-2026-10-03.jsonl").write_text(
        json.dumps({"request_log_id": "r1", "session_id": f"{ROOM}:$root", "full_prompt": "p"})
        + "\n"
        + json.dumps({"record": "response", "request_log_id": "r1", "correlation_id": "$user"})
        + "\n"
        + json.dumps({"request_log_id": "r2", "session_id": ROOM})
        + "\n",
        encoding="utf-8",
    )
    (storage_root / "logs" / "mindroom_20261003_120000.log").write_text(
        "2026 [info] Dispatching event_id=$user\n"
        f"2026 [info] room heartbeat room_id={ROOM}\n"
        "2026 [info] run started run_id=run-1 " + "x" * 5000 + "\n",
        encoding="utf-8",
    )


def _sources(storage_root: Path, *, journal_postgres_url: str | None = None) -> DebugReportSources:
    return DebugReportSources(
        storage_root=storage_root,
        session_root=storage_root,
        journal_postgres_url=journal_postgres_url,
        llm_request_log_dir=storage_root / "logs" / "llm_requests",
    )


def test_jsonl_and_log_readers_match_structured_fields_and_bound_output(tmp_path: Path) -> None:
    """Records match by correlation, reply target, or session; log lines by event or run id, capped per line."""
    _seed_files(tmp_path)
    ids = dataclasses.replace(
        collect_ids(None, event_ids=["$user"], room_id=ROOM, thread_id="$root"),
        run_ids=frozenset({"run-1"}),
    )

    tracking = tmp_path / "tracking"
    tools = _read_jsonl_records(
        [tracking / "tool_calls.jsonl.1", tracking / "tool_calls.jsonl"],
        ids,
        location=tracking / "tool_calls.jsonl",
    )
    assert [item["tool_name"] for item in tools.items] == ["old", "shell"]

    llm_dir = tmp_path / "logs" / "llm_requests"
    llm = _read_jsonl_records(sorted(llm_dir.glob("llm-requests-*.jsonl")), ids, location=llm_dir)
    assert [item.get("record", "request") for item in llm.items] == ["request", "response"]

    logs = _read_log_lines(sorted((tmp_path / "logs").glob("mindroom_*.log")), ids, location=tmp_path / "logs")
    assert [item["line"] for item in logs.items] == [1, 3]
    assert logs.truncated == 1
    assert len(logs.items[1]["text"]) == debug_report_module._MAX_LOG_LINE_CHARS


def test_debug_report_reads_archived_and_live_request_logs_in_order(tmp_path: Path) -> None:
    """Archive records precede any same-day late appends, and days sort in ascending order."""
    sources = _sources(tmp_path)
    sources.llm_request_log_dir.mkdir(parents=True)
    paths = []
    for day, archived in [(3, False), (2, False), (1, False), (2, True)]:
        path = sources.llm_request_log_dir / (f"llm-requests-2026-10-{day:02}.jsonl" + (".zst" if archived else ""))
        record = json.dumps({"correlation_id": "$user", "request_log_id": path.name}).encode() + b"\n"
        path.write_bytes(zstd.compress(record) if archived else record)
        paths.append(path)
    result = build_debug_report(sources, collect_ids(None, event_ids=["$user"]), generated_at="now")
    source = result["sources"]["llm_requests"]
    expected = [paths[2], paths[3], paths[1], paths[0]]
    assert source["status"] == "ok"
    assert source["paths"] == [str(path) for path in expected]
    assert [item["request_log_id"] for item in source["items"]] == [path.name for path in expected]


@pytest.mark.parametrize("error_type", [FileNotFoundError, NotADirectoryError, PermissionError])
def test_debug_report_surfaces_discovery_errors_for_an_existing_log_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error_type: type[OSError],
) -> None:
    """Only a missing directory is a missing source; other listing errors reach the report's guard."""
    sources = _sources(tmp_path)
    sources.llm_request_log_dir.mkdir(parents=True)
    iterdir = Path.iterdir

    def fail_on_request_logs(path: Path) -> Iterator[Path]:
        if path == sources.llm_request_log_dir:
            msg = "Cannot list request logs"
            raise error_type(msg)
        return iterdir(path)

    monkeypatch.setattr(Path, "iterdir", fail_on_request_logs)
    result = build_debug_report(sources, collect_ids(None, event_ids=["$user"]), generated_at="now")
    source = result["sources"]["llm_requests"]
    assert source["status"] == "error"
    assert "Cannot list request logs" in source["error"]


@pytest.mark.parametrize("archive_listed", [False, True])
def test_jsonl_reader_handles_a_log_rotating_between_discovery_and_open(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    archive_listed: bool,
) -> None:
    """Follow a newly published archive, but do not reread an archive already in the source list."""
    plain = tmp_path / "llm-requests-2026-10-03.jsonl"
    archive = plain.with_suffix(".jsonl.zst")
    payload = b'{"request_log_id":"rotating","correlation_id":"$user"}\n'
    plain.write_bytes(payload)
    paths = [plain]
    if archive_listed:
        archive.write_bytes(zstd.compress(payload))
        paths.insert(0, archive)
    open_jsonl = debug_report_module._open_jsonl

    def rotate_before_open(path: Path) -> TextIO:
        if path == plain:
            archive.write_bytes(zstd.compress(payload))
            plain.unlink()
        return open_jsonl(path)

    monkeypatch.setattr(debug_report_module, "_open_jsonl", rotate_before_open)
    result = _read_jsonl_records(paths, collect_ids(None, event_ids=["$user"]), location=tmp_path)
    assert result.status == "ok"
    assert [item["request_log_id"] for item in result.items] == ["rotating"]
    if not archive_listed:
        assert result.error is None
        assert result.paths == [str(archive)]


@pytest.mark.parametrize("healthy", [True, False])
def test_jsonl_reader_isolates_each_corrupt_archive(tmp_path: Path, *, healthy: bool) -> None:
    """A truncated archive and an invalid header must not hide records in a separate readable file."""
    corrupt = tmp_path / "invalid.jsonl.zst"
    truncated = tmp_path / "truncated.jsonl.zst"
    frame = zstd.compress(b"{}\n")
    corrupt.write_bytes(b"\x00" + frame[1:])
    truncated.write_bytes(frame[:-1])
    good = tmp_path / "valid.jsonl"
    if healthy:
        good.write_text('{"correlation_id":"$user","request_log_id":"healthy"}\n', encoding="utf-8")
    paths = [corrupt, good, truncated]
    result = _read_jsonl_records(paths, collect_ids(None, event_ids=["$user"]), location=tmp_path)
    assert result.status == ("ok" if healthy else "error")
    assert [item["request_log_id"] for item in result.items] == (["healthy"] if healthy else [])
    assert result.error is not None
    assert str(corrupt) in result.error
    assert str(truncated) in result.error
    # A lookup with only a run ID must not even try to decompress/parse these files.
    run_only = dataclasses.replace(collect_ids(None), run_ids=frozenset({"run-1"}))
    skipped = _read_jsonl_records(paths, run_only, location=tmp_path)
    assert skipped.status == "ok"
    assert skipped.error is None
    assert not skipped.items


def test_jsonl_reader_matches_a_record_by_its_reply_target_alone(tmp_path: Path) -> None:
    """A record without a matching correlation or session still matches through reply_to_event_id."""
    log = tmp_path / "tool_calls.jsonl"
    log.write_text(
        json.dumps({"tool_name": "replied", "correlation_id": "$other", "reply_to_event_id": "$user"})
        + "\n"
        + json.dumps({"tool_name": "unrelated", "correlation_id": "$other", "reply_to_event_id": "$other"})
        + "\n",
        encoding="utf-8",
    )
    result = _read_jsonl_records([log], collect_ids(None, event_ids=["$user"]), location=log)
    assert [item["tool_name"] for item in result.items] == ["replied"]


def test_jsonl_reader_skips_records_whose_identifiers_are_not_strings(tmp_path: Path) -> None:
    """A list or object where an identifier belongs matches nothing and does not abort the read."""
    log = tmp_path / "tool_calls.jsonl"
    odd = [
        {"tool_name": "list", "correlation_id": ["$user"]},
        {"tool_name": "object", "reply_to_event_id": {"id": "$user"}},
        {"tool_name": "session", "session_id": [f"{ROOM}:$root"]},
        {"tool_name": "number", "correlation_id": 7, "reply_to_event_id": None},
    ]
    log.write_text(
        "".join(json.dumps(record) + "\n" for record in [*odd, {"tool_name": "plain", "correlation_id": "$user"}]),
        encoding="utf-8",
    )
    ids = collect_ids(None, event_ids=["$user"], room_id=ROOM, thread_id="$root")
    result = _read_jsonl_records([log], ids, location=log)
    assert result.status == "ok"
    assert [item["tool_name"] for item in result.items] == ["plain"]


def test_jsonl_reader_caps_records_keeping_the_newest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Beyond the cap the oldest records are dropped and counted: the newest file's record is the one kept."""
    monkeypatch.setattr(debug_report_module, "_MAX_JSONL_RECORDS", 1)
    _seed_files(tmp_path)
    tracking = tmp_path / "tracking"
    result = _read_jsonl_records(
        [tracking / "tool_calls.jsonl.1", tracking / "tool_calls.jsonl"],
        collect_ids(None, event_ids=["$user"]),
        location=tracking / "tool_calls.jsonl",
    )
    assert [item["tool_name"] for item in result.items] == ["shell"]
    assert result.dropped == 1


def test_log_reader_caps_lines_keeping_the_newest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Older thread lines beyond the cap are dropped so the reported turn's line, written last, is kept."""
    monkeypatch.setattr(debug_report_module, "_MAX_LOG_LINES", 2)
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "mindroom_20261002_120000.log").write_text(
        "older thread_id=$root " + "x" * 5000 + "\n" + "older thread_id=$root\n",
        encoding="utf-8",
    )
    (logs / "mindroom_20261003_120000.log").write_text(
        "older thread_id=$root\nreported event_id=$reported thread_id=$root\n",
        encoding="utf-8",
    )

    result = _read_log_lines(
        sorted(logs.glob("mindroom_*.log")),
        collect_ids(None, event_ids=["$reported"], room_id=ROOM, thread_id="$root"),
        location=logs,
    )

    assert [(item["file"], item["line"]) for item in result.items] == [
        ("mindroom_20261003_120000.log", 1),
        ("mindroom_20261003_120000.log", 2),
    ]
    assert result.items[-1]["text"] == "reported event_id=$reported thread_id=$root"
    assert result.dropped == 2
    # The truncated line was dropped, so no kept line is truncated.
    assert result.truncated == 0


def test_build_debug_report_marks_missing_sources(tmp_path: Path) -> None:
    """An install with no data at all reports every source as missing instead of failing."""
    document = build_debug_report(_sources(tmp_path), collect_ids(None, event_ids=["$x"]), generated_at="now")
    assert {name: source["status"] for name, source in document["sources"].items()} == dict.fromkeys(
        document["sources"],
        "missing",
    )


@pytest.mark.parametrize("relative", ["agents/example", "private_instances/user/example"])
@pytest.mark.parametrize("interrupted", [False, True])
def test_debug_report_explains_pending_agent_state_relocation(tmp_path: Path, relative: str, interrupted: bool) -> None:
    """Explain why a legacy SQLite store was not read instead of reporting missing sessions."""
    database = tmp_path / relative / "sessions/example.db"
    database.parent.mkdir(parents=True)
    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE example (id text)")
    if interrupted:
        _seed_runs(tmp_path / "agent_state/agents/example", f"{ROOM}:$root", [("partial", 1)])
    ids = collect_ids(None, event_ids=["$x"])
    result = build_debug_report(_sources(tmp_path), ids, generated_at="now")["sources"]["runs"]
    assert result["status"] == "error"
    assert result["paths"] == [str(tmp_path / "agent_state")]
    assert "Agent state v2 relocation is pending" in result["error"]


@pytest.mark.parametrize("current", [False, True], ids=["staging-only", "stamped-v2"])
def test_debug_report_checks_staging_and_format_stamp(tmp_path: Path, current: bool) -> None:
    """An interrupted copy can outlast the source DB; a v2 stamp makes stray legacy files irrelevant."""
    session_id = f"{ROOM}:$root"
    _seed_runs(tmp_path / "agent_state/agents/example", session_id, [("relocated", 1)])
    if current:
        _seed_runs(tmp_path / "agents/example", session_id, [("stray", 2)])
        stamp = tmp_path / "tracking/storage_format.json"
        stamp.parent.mkdir()
        stamp.write_text(json.dumps({"format_version": CURRENT_STORAGE_FORMAT_VERSION}), encoding="utf-8")
    else:
        (tmp_path / "agent_state/.migration-v2").mkdir()
    ids = collect_ids(None, room_id=ROOM, thread_id="$root")
    result = build_debug_report(_sources(tmp_path), ids, generated_at="now")["sources"]["runs"]
    if current:
        assert result["status"] == "ok"
        assert [item["run_id"] for item in result["items"]] == ["relocated"]
        assert result["error"] is None
    else:
        assert result["status"] == "error"
        assert "relocation is pending" in result["error"]


@pytest.mark.parametrize("safe_db", ["teams/ops", "system", "corrupt"])
def test_pending_relocation_still_reads_non_agent_runs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    safe_db: str,
) -> None:
    """Report healthy team/system runs and errors without opening legacy or partially copied agent databases."""
    session_id = f"{ROOM}:$root"
    for root in ("agents/legacy", "agent_state/agents/partial"):
        _seed_runs(tmp_path / root, session_id, [(root, 1)])
    broken = tmp_path / "teams/broken/sessions/broken.db"
    _write_corrupt_database(broken)
    if safe_db != "corrupt":
        _seed_runs(tmp_path / safe_db, session_id, [("safe-run", 2)])
    original = debug_report_module._read_run_database

    def read(path: Path, conditions: Sequence[str], params: Sequence[object]) -> tuple[int, list[dict[str, Any]]]:
        assert path.is_relative_to(tmp_path / "teams") or path.is_relative_to(tmp_path / "system")
        return original(path, conditions, params)

    monkeypatch.setattr(debug_report_module, "_read_run_database", read)
    ids = collect_ids(None, room_id=ROOM, thread_id="$root")
    result = build_debug_report(_sources(tmp_path), ids, generated_at="now")["sources"]["runs"]
    assert "Agent state v2 relocation is pending" in result["error"]
    assert str(broken) in result["error"]
    if safe_db == "corrupt":
        assert result["status"] == "error"
        assert result["paths"] == [str(tmp_path / "agent_state"), str(broken)]
    else:
        assert result["status"] == "ok"
        assert [item["run_id"] for item in result["items"]] == ["safe-run"]


def _write_corrupt_database(path: Path) -> None:
    path.parent.mkdir(parents=True)
    path.write_bytes(b"this is not a sqlite database" * 100)


def test_read_runs_keeps_healthy_databases_when_one_fails(tmp_path: Path) -> None:
    """A corrupt session database is named in `error` while the runs of a healthy one are still returned."""
    _seed_general_runs(tmp_path)
    broken = tmp_path / "agent_state" / "agents" / "x" / "sessions" / "x.db"
    _write_corrupt_database(broken)

    result = _read_runs(
        tmp_path,
        collect_ids(None, room_id=ROOM, thread_id="$root"),
        agent_root=tmp_path / "agent_state",
    )

    assert result.status == "ok"
    assert [item["run_id"] for item in result.items] == ["run-1"]
    assert result.error is not None
    assert result.error.startswith(f"{broken}: DatabaseError")
    assert "general.db" not in result.error


@pytest.mark.parametrize("inaccessible", [False, True], ids=["overlapping", "inaccessible"])
def test_debug_report_keeps_journal_and_logs_when_session_volume_is_unsafe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    inaccessible: bool,
) -> None:
    """An invalid SQLite path must not hide other sources or silently read a fallback DB."""
    root = tmp_path / "storage"
    session_parent = tmp_path / "restricted"
    session_root = session_parent / "sessions" if inaccessible else root
    paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=root,
        process_env={"MINDROOM_SESSION_STORAGE_PATH": str(session_root)},
    )
    paths.config_path.write_text("{}", encoding="utf-8")
    _seed_runs(root / "agent_state/agents/general", f"{ROOM}:$root", [("fallback", 1)])
    _seed_journal(_event_journal_sqlite_path(root))
    log = tool_calls._tool_call_log_path(paths.storage_root)
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(json.dumps({"correlation_id": "$user"}) + "\n", encoding="utf-8")

    expected_error = "MINDROOM_SESSION_STORAGE_PATH must not be the storage root"
    if inaccessible:
        expected_error = "Cannot inspect session volume parent"
        original_stat = Path.stat

        def deny_session_parent(path: Path, *, follow_symlinks: bool = True) -> os.stat_result:
            if path == session_parent:
                raise PermissionError(expected_error)
            return original_stat(path, follow_symlinks=follow_symlinks)

        monkeypatch.setattr(Path, "stat", deny_session_parent)
    monkeypatch.setattr(debug_report_module, "_read_sqlite_session_source", lambda *_: pytest.fail("read fallback DB"))
    ids = collect_ids(None, room_id=ROOM, thread_id="$root", event_ids=["$user"])
    sources = build_debug_report(_resolve_sources(paths), ids, generated_at="now")["sources"]
    assert sources["runs"]["status"] == "error"
    assert expected_error in sources["runs"]["error"]
    assert not sources["runs"]["items"]
    assert sources["turns"]["status"] == "ok"
    assert "$user" in [item["anchor_event_id"] for item in sources["turns"]["items"]]
    assert sources["tool_calls"]["status"] == "ok"
    assert [item["correlation_id"] for item in sources["tool_calls"]["items"]] == ["$user"]


def test_build_debug_report_marks_every_journal_source_when_the_journal_cannot_be_read(tmp_path: Path) -> None:
    """A journal missing its tables (an older install) marks every journal source as an error."""
    journal = tmp_path / "tracking" / "event_journal.db"
    journal.parent.mkdir(parents=True)
    with closing(sqlite3.connect(journal)) as db:
        db.execute("CREATE TABLE unrelated (id INTEGER)")
    _seed_files(tmp_path)

    document = build_debug_report(_sources(tmp_path), collect_ids(_report()), generated_at="now")

    sources = document["sources"]
    for name in ("turns", "event_redactions", "journal_events", "delivery_outbox"):
        assert sources[name]["status"] == "error"
        assert "no such table" in sources[name]["error"]
    assert sources["tool_calls"]["status"] == "ok"


def test_build_debug_report_marks_journal_sources_with_the_given_journal_error(tmp_path: Path) -> None:
    """A journal that could not be located is an error on every journal source, and the SQLite file is not read."""
    _seed_journal(tmp_path / "tracking" / "event_journal.db")
    _seed_files(tmp_path)
    sources = dataclasses.replace(_sources(tmp_path), journal_error="no database URL")

    document = build_debug_report(sources, collect_ids(None, event_ids=["$user"]), generated_at="now")

    for name in ("turns", "event_redactions", "journal_events", "delivery_outbox"):
        assert document["sources"][name]["status"] == "error"
        assert document["sources"][name]["error"] == "no database URL"
        assert document["sources"][name]["paths"] == ["event journal"]
        assert document["sources"][name]["items"] == []
    assert document["sources"]["tool_calls"]["status"] == "ok"


def test_build_debug_report_marks_journal_sources_when_postgres_is_unreachable(tmp_path: Path) -> None:
    """A PostgreSQL journal that refuses the connection marks every journal source as an error."""
    pytest.importorskip("psycopg")
    _seed_files(tmp_path)

    unreachable = "postgresql://nobody@127.0.0.1:1/none?connect_timeout=1"
    document = build_debug_report(
        _sources(tmp_path, journal_postgres_url=unreachable),
        collect_ids(_report()),
        generated_at="now",
    )

    sources = document["sources"]
    for name in ("turns", "event_redactions", "journal_events", "delivery_outbox"):
        assert sources[name]["status"] == "error"
        assert sources[name]["error"]
        assert sources[name]["paths"] == ["postgres"]
    assert sources["tool_calls"]["status"] == "ok"


def test_build_debug_report_marks_journal_sources_when_psycopg_is_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without the postgres extra the journal sources name the missing dependency and the others are still read."""
    monkeypatch.setitem(sys.modules, "psycopg", None)
    _seed_files(tmp_path)

    document = build_debug_report(
        _sources(tmp_path, journal_postgres_url="postgresql://nobody@127.0.0.1:1/none"),
        collect_ids(_report(), event_ids=["$user"]),
        generated_at="now",
    )

    sources = document["sources"]
    for name in ("turns", "event_redactions", "journal_events", "delivery_outbox"):
        assert sources[name]["status"] == "error"
        assert "psycopg" in sources[name]["error"]
        assert "mindroom[postgres]" in sources[name]["error"]
        assert sources[name]["paths"] == ["postgres"]
    assert sources["tool_calls"]["status"] == "ok"
    assert [item["tool_name"] for item in sources["tool_calls"]["items"]] == ["old", "shell"]


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")
def test_build_debug_report_survives_an_unreadable_tracking_directory(tmp_path: Path) -> None:
    """An unreadable parent directory makes `is_file()` raise; the affected sources error and the rest still report."""
    _seed_journal(tmp_path / "tracking" / "event_journal.db")
    _seed_files(tmp_path)
    tracking = tmp_path / "tracking"
    tracking.chmod(0o000)
    try:
        document = build_debug_report(_sources(tmp_path), collect_ids(_report()), generated_at="now")
    finally:
        tracking.chmod(0o700)

    sources = document["sources"]
    for name in ("turns", "event_redactions", "journal_events", "delivery_outbox", "tool_calls"):
        assert sources[name]["status"] == "error"
        assert "PermissionError" in sources[name]["error"]
    assert sources["llm_requests"]["status"] == "ok"
    assert sources["log_lines"]["status"] == "ok"


def _write_config(path: Path) -> None:
    path.write_text(
        "models:\n  default:\n    provider: anthropic\n    id: claude-sonnet-5-6\n"
        "agents:\n  general:\n    display_name: General Agent\n    model: default\n"
        "router:\n  model: default\n"
        "matrix_space:\n  enabled: false\n",
        encoding="utf-8",
    )


def test_cli_writes_backend_report_for_a_chat_bug_report(tmp_path: Path) -> None:
    """A bug report file yields a JSON document with every source and a per-source summary on stderr."""
    config = tmp_path / "config.yaml"
    _write_config(config)
    storage = tmp_path / "storage"
    _seed_journal(storage / "tracking" / "event_journal.db")
    _seed_general_runs(storage)
    _seed_files(storage)
    report = tmp_path / "bug-report.json"
    report.write_text(json.dumps(_report()), encoding="utf-8")
    output = tmp_path / "backend.json"

    result = runner.invoke(app, ["debug-report", str(report), "-c", str(config), "-s", str(storage), "-o", str(output)])

    assert result.exit_code == 0, result.output
    document = json.loads(output.read_text(encoding="utf-8"))
    assert document["identifiers"]["roomId"] == ROOM
    assert set(document["sources"]) == {
        "turns",
        "event_redactions",
        "journal_events",
        "delivery_outbox",
        "runs",
        "tool_calls",
        "llm_requests",
        "log_lines",
    }
    assert document["sources"]["runs"]["items"][0]["run_id"] == "run-1"
    assert "runs: ok, 1 items" in result.output.splitlines()


def test_cli_shows_the_error_of_a_source_that_could_not_be_read(tmp_path: Path) -> None:
    """A failing source is summarized with its error on stderr while the other sources are still collected."""
    config = tmp_path / "config.yaml"
    _write_config(config)
    storage = tmp_path / "storage"
    _seed_journal(storage / "tracking" / "event_journal.db")
    _write_corrupt_database(storage / "agent_state" / "agents" / "x" / "sessions" / "x.db")
    output = tmp_path / "backend.json"

    result = runner.invoke(
        app,
        ["debug-report", "-e", "$user", "-r", ROOM, "-c", str(config), "-s", str(storage), "-o", str(output)],
    )

    assert result.exit_code == 0, result.output
    document = json.loads(output.read_text(encoding="utf-8"))
    assert document["sources"]["runs"]["status"] == "error"
    assert [item["anchor_event_id"] for item in document["sources"]["turns"]["items"]] == ["$user"]
    assert f"runs: error, 0 items ({document['sources']['runs']['error']})" in result.output.splitlines()
    assert "turns: ok, 1 items" in result.output


def test_cli_shows_the_error_of_a_source_that_is_ok_with_a_partial_failure(tmp_path: Path) -> None:
    """One unreadable session database leaves runs ok, and the stderr summary still names what failed."""
    config = tmp_path / "config.yaml"
    _write_config(config)
    storage = tmp_path / "storage"
    _seed_general_runs(storage)
    _write_corrupt_database(storage / "agent_state" / "agents" / "x" / "sessions" / "x.db")
    output = tmp_path / "backend.json"

    result = runner.invoke(
        app,
        ["debug-report", "-r", ROOM, "-t", "$root", "-c", str(config), "-s", str(storage), "-o", str(output)],
    )

    assert result.exit_code == 0, result.output
    runs = json.loads(output.read_text(encoding="utf-8"))["sources"]["runs"]
    assert runs["status"] == "ok"
    assert [item["run_id"] for item in runs["items"]] == ["run-1"]
    assert f"runs: ok, 1 items ({runs['error']})" in result.output.splitlines()


def test_cli_reports_journal_errors_when_the_postgres_url_is_not_configured(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A postgres journal whose DSN resolves from nowhere is an error, never a silent read of the SQLite file."""
    monkeypatch.delenv("MINDROOM_EVENT_CACHE_DATABASE_URL", raising=False)
    config = tmp_path / "config.yaml"
    _write_config(config)
    config.write_text(config.read_text(encoding="utf-8") + "event_journal:\n  backend: postgres\n", encoding="utf-8")
    storage = tmp_path / "storage"
    _seed_journal(storage / "tracking" / "event_journal.db")
    _seed_files(storage)
    output = tmp_path / "backend.json"

    result = runner.invoke(
        app,
        ["debug-report", "-e", "$user", "-c", str(config), "-s", str(storage), "-o", str(output)],
    )

    assert result.exit_code == 0, result.output
    sources = json.loads(output.read_text(encoding="utf-8"))["sources"]
    for name in ("turns", "event_redactions", "journal_events", "delivery_outbox"):
        assert sources[name]["status"] == "error"
        assert sources[name]["items"] == []
        assert "MINDROOM_EVENT_CACHE_DATABASE_URL" in sources[name]["error"]
    assert sources["tool_calls"]["status"] == "ok"
    assert "Warning:" not in result.output
    assert "turns: error, 0 items (PostgreSQL event journal requires" in result.output


@pytest.mark.parametrize(
    "section",
    [
        "session_storage: false",
        "session_storage: []",
        "session_storage: {}\ndatabase: false",
        "session_storage: {}\ndatabase: []",
    ],
)
def test_cli_reports_invalid_falsy_session_database_settings(tmp_path: Path, section: str) -> None:
    """A falsy section of the wrong type must not silently route the report to SQLite."""
    config = tmp_path / "config.yaml"
    _write_config(config)
    config.write_text(config.read_text(encoding="utf-8") + section + "\n", encoding="utf-8")
    storage = tmp_path / "storage"
    _seed_general_runs(storage)
    output = tmp_path / "backend.json"

    result = runner.invoke(
        app,
        ["debug-report", "-r", ROOM, "-t", "$root", "-c", str(config), "-s", str(storage), "-o", str(output)],
    )

    assert result.exit_code == 0, result.output
    runs = json.loads(output.read_text(encoding="utf-8"))["sources"]["runs"]
    assert (runs["status"], runs["items"]) == ("error", [])
    assert runs["error"] == "PostgreSQL session storage configuration could not be resolved"


def _write_request_log(directory: Path, request_log_id: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "llm-requests-2026-10-03.jsonl").write_text(
        json.dumps({"request_log_id": request_log_id, "correlation_id": "$user"}) + "\n",
        encoding="utf-8",
    )


def test_cli_reads_a_relative_request_log_dir_from_the_working_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A relative debug.llm_request_log_dir is read from the working directory, where the runtime writes it."""
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    config = config_dir / "config.yaml"
    _write_config(config)
    config.write_text(
        config.read_text(encoding="utf-8") + "debug:\n  llm_request_log_dir: request-logs\n",
        encoding="utf-8",
    )
    workdir = tmp_path / "workdir"
    _write_request_log(workdir / "request-logs", "in-working-directory")
    _write_request_log(config_dir / "request-logs", "beside-config")
    monkeypatch.chdir(workdir)
    output = tmp_path / "backend.json"

    result = runner.invoke(
        app,
        ["debug-report", "-e", "$user", "-c", str(config), "-s", str(tmp_path / "storage"), "-o", str(output)],
    )

    assert result.exit_code == 0, result.output
    llm_requests = json.loads(output.read_text(encoding="utf-8"))["sources"]["llm_requests"]
    assert [item["request_log_id"] for item in llm_requests["items"]] == ["in-working-directory"]


def test_cli_reads_the_config_without_migrating_it(tmp_path: Path) -> None:
    """A config the runtime would migrate on load (retired authorization.global_users) is left byte-for-byte as is."""
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    config = config_dir / "config.yaml"
    _write_config(config)
    config.write_text(config.read_text(encoding="utf-8") + "authorization:\n  global_users: []\n", encoding="utf-8")
    original = config.read_bytes()
    storage = tmp_path / "storage"
    _seed_journal(storage / "tracking" / "event_journal.db")
    output = tmp_path / "backend.json"

    result = runner.invoke(
        app,
        ["debug-report", "-e", "$user", "-c", str(config), "-s", str(storage), "-o", str(output)],
    )

    assert result.exit_code == 0, result.output
    assert config.read_bytes() == original
    assert [path.name for path in config_dir.iterdir()] == ["config.yaml"]
    turns = json.loads(output.read_text(encoding="utf-8"))["sources"]["turns"]
    assert [item["anchor_event_id"] for item in turns["items"]] == ["$user"]


def test_cli_reads_settings_from_a_config_the_runtime_would_reject(tmp_path: Path) -> None:
    """An invalid but parseable config still supplies the request-log directory, and the report is written."""
    config = tmp_path / "config.yaml"
    request_logs = tmp_path / "request-logs"
    config.write_text(
        "agents:\n  general:\n    model: no-such-model\nnot_a_config_section: 1\n"
        f"debug:\n  llm_request_log_dir: {request_logs}\n",
        encoding="utf-8",
    )
    _write_request_log(request_logs, "from-invalid-config")
    output = tmp_path / "backend.json"

    result = runner.invoke(
        app,
        ["debug-report", "-e", "$user", "-c", str(config), "-s", str(tmp_path / "storage"), "-o", str(output)],
    )

    assert result.exit_code == 0, result.output
    llm_requests = json.loads(output.read_text(encoding="utf-8"))["sources"]["llm_requests"]
    assert [item["request_log_id"] for item in llm_requests["items"]] == ["from-invalid-config"]
    assert "Warning" not in result.output


def test_cli_reports_journal_errors_when_the_event_journal_section_is_invalid(tmp_path: Path) -> None:
    """An event_journal section the runtime would reject is a journal error, never a guess at the SQLite file."""
    config = tmp_path / "config.yaml"
    config.write_text("event_journal:\n  backend: mysql\n", encoding="utf-8")
    storage = tmp_path / "storage"
    _seed_journal(storage / "tracking" / "event_journal.db")
    _seed_files(storage)
    output = tmp_path / "backend.json"

    result = runner.invoke(
        app,
        ["debug-report", "-e", "$user", "-c", str(config), "-s", str(storage), "-o", str(output)],
    )

    assert result.exit_code == 0, result.output
    sources = json.loads(output.read_text(encoding="utf-8"))["sources"]
    for name in ("turns", "event_redactions", "journal_events", "delivery_outbox"):
        assert sources[name]["status"] == "error"
        assert "EventJournalConfig" in sources[name]["error"]
        assert sources[name]["items"] == []
    assert sources["tool_calls"]["status"] == "ok"


def test_cli_fails_when_the_given_config_does_not_exist(tmp_path: Path) -> None:
    """A --config path that does not exist is an error instead of a silent fall back to default locations."""
    missing = tmp_path / "missing.yaml"
    result = runner.invoke(app, ["debug-report", "-e", "$user", "-c", str(missing), "-s", str(tmp_path)])
    assert result.exit_code == 1
    assert f"config file not found: {missing}" in result.output


def test_cli_notes_default_locations_when_the_default_config_is_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without --config and without a config at the default path, the default journal is read and stderr says so."""
    missing = tmp_path / "absent.yaml"
    monkeypatch.setenv("MINDROOM_CONFIG_PATH", str(missing))
    storage = tmp_path / "storage"
    _seed_journal(storage / "tracking" / "event_journal.db")
    output = tmp_path / "backend.json"

    result = runner.invoke(app, ["debug-report", "-e", "$user", "-s", str(storage), "-o", str(output)])

    assert result.exit_code == 0, result.output
    assert f"Note: no config at {missing}; using default storage locations." in result.output
    document = json.loads(output.read_text(encoding="utf-8"))
    assert document["type"] == "io.mindroom.debug_report"
    assert document["sources"]["turns"]["status"] == "ok"
    assert [item["anchor_event_id"] for item in document["sources"]["turns"]["items"]] == ["$user"]


@pytest.mark.parametrize(
    "content",
    [
        pytest.param("agents: [unclosed-test-marker\n", id="unparseable"),
        pytest.param("- not\n- a mapping\n", id="not-a-mapping"),
    ],
)
def test_cli_reports_database_errors_when_the_config_exists_but_cannot_be_read(tmp_path: Path, content: str) -> None:
    """An unreadable config may select PostgreSQL; stale SQLite journal and conversation data are never substituted."""
    config = tmp_path / "config.yaml"
    config.write_text(content, encoding="utf-8")
    storage = tmp_path / "storage"
    _seed_journal(storage / "tracking" / "event_journal.db")
    _seed_general_runs(storage)
    _seed_files(storage)
    output = tmp_path / "backend.json"

    result = runner.invoke(
        app,
        [
            "debug-report",
            "-e",
            "$user",
            "-r",
            ROOM,
            "-t",
            "$root",
            "-c",
            str(config),
            "-s",
            str(storage),
            "-o",
            str(output),
        ],
    )

    assert result.exit_code == 0, result.output
    document = output.read_text(encoding="utf-8")
    sources = json.loads(document)["sources"]
    for name in ("turns", "event_redactions", "journal_events", "delivery_outbox", "runs"):
        assert sources[name]["status"] == "error"
        assert sources[name]["items"] == []
        assert sources[name]["error"].startswith("config could not be read: ")
        assert sources[name]["paths"] == ["session storage" if name == "runs" else "event journal"]
    assert "unclosed-test-marker" not in document
    # The request-log directory stays at its default, so the sources that do not depend on the config are still read.
    assert sources["llm_requests"]["status"] == "ok"
    assert {item["request_log_id"] for item in sources["llm_requests"]["items"]} == {"r1"}
    assert sources["tool_calls"]["status"] == "ok"
    assert "turns: error, 0 items (config could not be read: " in result.output


def test_cli_prints_the_document_to_stdout_without_an_output_file(tmp_path: Path) -> None:
    """Without --output the JSON goes to stdout."""
    config = tmp_path / "config.yaml"
    _write_config(config)
    storage = tmp_path / "storage"
    _seed_journal(storage / "tracking" / "event_journal.db")

    result = runner.invoke(app, ["debug-report", "-e", "$user", "-c", str(config), "-s", str(storage)])

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["type"] == "io.mindroom.debug_report"


@pytest.mark.parametrize("to_file", [True, False], ids=["output-file", "stdout"])
def test_cli_writes_valid_json_for_a_lone_surrogate_in_stored_json(tmp_path: Path, *, to_file: bool) -> None:
    """A lone-surrogate escape the journal stored survives as the same escape, in an output file and on stdout."""
    config = tmp_path / "config.yaml"
    _write_config(config)
    storage = tmp_path / "storage"
    journal = storage / "tracking" / "event_journal.db"
    _seed_journal(journal)
    with closing(sqlite3.connect(journal)) as db:
        source = '{"body": "broken \\ud83d emoji"}'
        db.execute(_JOURNAL_INSERT, ("general@x", "$garbled", ROOM, "", "message", "@a:x", 4, source, 1, "settled"))
        db.commit()
    output = tmp_path / "backend.json"
    args = ["debug-report", "-e", "$garbled", "-c", str(config), "-s", str(storage)]

    result = runner.invoke(app, [*args, "-o", str(output)] if to_file else args)

    assert result.exit_code == 0, result.output
    text = output.read_text(encoding="utf-8") if to_file else result.stdout
    assert "\\ud83d" in text
    events = json.loads(text)["sources"]["journal_events"]["items"]
    assert [event["source_json"] for event in events] == [{"body": "broken \ud83d emoji"}]


def test_build_debug_report_keeps_values_the_json_decoder_refuses(tmp_path: Path) -> None:
    """A 5,000-digit integer or deep nesting keeps a column's raw text or skips a JSONL line instead of aborting."""
    huge = "{" + '"n": ' + "1" * 5000 + "}"
    deep = "[" * 100_000 + "]" * 100_000
    journal = tmp_path / "tracking" / "event_journal.db"
    _seed_journal(journal)
    with closing(sqlite3.connect(journal)) as db:
        for source, scope in (("$huge", huge), ("$deep", deep)):
            db.execute(_TURN_INSERT, ("general", f"turn{source}", source, ROOM, scope))
            db.execute(_SOURCE_INSERT, ("general", source, f"turn{source}"))
        db.commit()
    _seed_files(tmp_path)
    with (tmp_path / "tracking" / "tool_calls.jsonl").open("a", encoding="utf-8") as handle:
        handle.write('{"tool_name": "huge", "correlation_id": "$user", "n": ' + "1" * 5000 + "}\n")
        handle.write('{"tool_name": "deep", "correlation_id": "$user", "x": ' + deep + "}\n")

    document = build_debug_report(
        _sources(tmp_path),
        collect_ids(None, event_ids=["$user", "$huge", "$deep"]),
        generated_at="now",
    )

    sources = document["sources"]
    turns = {item["anchor_event_id"]: item["history_scope_json"] for item in sources["turns"]["items"]}
    assert turns == {"$deep": deep, "$huge": huge, "$user": _SCOPE}
    assert sources["tool_calls"]["status"] == "ok"
    assert [item["tool_name"] for item in sources["tool_calls"]["items"]] == ["old", "shell"]


@pytest.mark.parametrize("args", [[], ["--thread", "~local"]], ids=["nothing", "local-echo-thread"])
def test_cli_requires_an_identifier(tmp_path: Path, args: list[str]) -> None:
    """With nothing to look up, such as only a local echo that never reached the server, the command fails."""
    result = runner.invoke(app, ["debug-report", *args, "-s", str(tmp_path)])
    assert result.exit_code == 1
    assert "at least one of --event, --room, --thread" in result.output


@pytest.mark.parametrize(
    "content",
    [
        pytest.param(b"\xff\xfe\x00\x80 not text", id="binary"),
        pytest.param(b'{"type": "io.mindroom.bug_report", "n": ' + b"1" * 5000 + b"}", id="huge-integer"),
        pytest.param(b"[" * 100_000 + b"]" * 100_000, id="deep-nesting"),
    ],
)
def test_cli_rejects_an_unreadable_bug_report(tmp_path: Path, content: bytes) -> None:
    """A file that is not UTF-8 text, or JSON the decoder refuses, is refused with a message instead of a traceback."""
    report = tmp_path / "bug-report.json"
    report.write_bytes(content)
    result = runner.invoke(app, ["debug-report", str(report), "-s", str(tmp_path)])
    assert result.exit_code == 1
    assert "cannot read" in result.output


def test_cli_rejects_a_file_that_is_not_a_bug_report(tmp_path: Path) -> None:
    """A JSON file of another type is refused instead of producing an empty report."""
    other = tmp_path / "other.json"
    other.write_text('{"type": "something"}', encoding="utf-8")
    result = runner.invoke(app, ["debug-report", str(other), "-s", str(tmp_path)])
    assert result.exit_code == 1
    assert "not a MindRoom Chat bug report" in result.output


@pytest.mark.parametrize(
    "shape",
    [
        pytest.param({"target": "!room:example.com"}, id="target-string"),
        pytest.param({"target": ["!room:example.com"]}, id="target-list"),
        pytest.param({"events": {"event": {"event_id": "$a"}}}, id="events-object"),
        pytest.param({"events": "$a"}, id="events-string"),
        pytest.param({"events": ["$a"]}, id="events-of-strings"),
        pytest.param({"events": [{"event": {"event_id": "$a"}}, None]}, id="events-with-null"),
    ],
)
def test_cli_rejects_a_bug_report_with_malformed_target_or_events(tmp_path: Path, shape: dict[str, object]) -> None:
    """A report whose target is not an object or whose events are not a list of objects is refused up front."""
    malformed = tmp_path / "malformed.json"
    malformed.write_text(json.dumps({"type": "io.mindroom.bug_report", **shape}), encoding="utf-8")
    result = runner.invoke(app, ["debug-report", str(malformed), "-e", "$user", "-s", str(tmp_path)])
    assert result.exit_code == 1
    assert "not a MindRoom Chat bug report" in result.output
    assert "Traceback" not in result.output
