"""Conversation-store and session seeding helpers."""

import asyncio
import json
import sqlite3
import threading
from collections.abc import (
    Callable,
    Collection,
    Mapping,
    Sequence,
)
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock

import pytest

from mindroom.config.main import Config
from mindroom.history.session_context import (
    ScopeSessionContext,
    resolve_bound_team_scope,
)
from mindroom.session_storage.legacy_usage_totals import add_pre_ledger_baselines
from mindroom.session_storage.schema import quote_identifier
from mindroom.session_storage.store import (
    ConversationStore,
    _session_state,
    _write_session_state,
    delete_runs_in_transaction,
    ensure_session_row,
    persist_to,
    runs_without,
)

if TYPE_CHECKING:
    from mindroom.llm.runs import AnyRunRecord
    from mindroom.session_storage.types import ConversationSession


def unstored_team_scope_context(
    config: Config,
    member_names: Sequence[str],
    *,
    team_name: str | None,
) -> ScopeSessionContext:
    """Return the scope context of a team with no stored session, whose store keeps nothing, for building a team."""
    storage = MagicMock()
    return ScopeSessionContext(
        scope=resolve_bound_team_scope(member_names=member_names, config=config, team_name=team_name),
        storage=storage,
        session=None,
        session_id="session-1",
        storage_factory=lambda: storage,
    )


def record_store_threads(monkeypatch: pytest.MonkeyPatch, *method_names: str) -> dict[str, list[str]]:
    """Record the name of the thread each call of the named ``ConversationStore`` methods runs on, by method.

    A database's lane runs its operations on a thread named ``conversation-store``.
    """
    threads: dict[str, list[str]] = {name: [] for name in method_names}

    def recording(real: Callable[..., Any], calls: list[str]) -> Callable[..., Any]:
        def recorded(self: "ConversationStore", *args: object, **kwargs: object) -> object:
            calls.append(threading.current_thread().name)
            return real(self, *args, **kwargs)

        return recorded

    for name in method_names:
        monkeypatch.setattr(ConversationStore, name, recording(getattr(ConversationStore, name), threads[name]))
    return threads


def seed_session_row(storage: "ConversationStore", session: "ConversationSession") -> None:
    """Create the session's row from its fields unless one exists, as the store's first write of a session does."""
    with storage.transaction(write=True, session_id=session.session_id) as connection:
        created = ensure_session_row(connection, storage.names, session)
    if created is not None:
        session.stored_session_state = created


def seed_session_state(storage: "ConversationStore", session: "ConversationSession", state: "dict[str, Any]") -> None:
    """Store ``state`` as the session row's ``session_state``, creating the row if needed, and leave the rest alone.

    No store method writes the state alone: a run save carries it. Tests stand in for another run's save with this.
    ``session.stored_session_state`` then records it as the row's, as the store's writes do, so ``state`` must not
    change afterwards.
    """
    with storage.transaction(write=True) as connection:
        ensure_session_row(connection, storage.names, session)
        _write_session_state(connection, storage.names, session.session_id, state)
    session.stored_session_state = state


def stored_session_state(storage: "ConversationStore", session_id: str) -> "dict[str, Any]":
    """Return the ``session_state`` the row of session ``session_id`` holds, as a load reads it, without its runs."""
    with storage.transaction(write=False) as connection:
        (session_state,) = connection.execute(
            f"SELECT session_state FROM {quote_identifier(storage.names.sessions)} WHERE session_id = ?",  # noqa: S608
            (session_id,),
        ).fetchone()
    return _session_state(session_state)


def seed_session(storage: "ConversationStore", session: "ConversationSession") -> "ConversationSession":
    """Create the session's row from its fields, then save every run it holds with ``save_run``, and return the session.

    Production code saves runs one at a time as they finish; tests seed whole histories with this instead. The runs
    are saved as conversation writes, so the usage ledger and session totals stay empty; ``persist_session`` seeds
    those too. A row that already exists keeps its fields; change them through the store's field writers.
    """
    seed_session_row(storage, session)
    for run in _in_save_order(session.runs):
        storage.save_run(session, run, record_usage=False)
    return session


def persist_session(storage: "ConversationStore", session: "ConversationSession") -> "ConversationSession":
    """Seed the session as ``seed_session`` does, but save each run as its turn's terminal record, usage included."""
    seed_session_row(storage, session)
    persist_runs(storage, session, *_in_save_order(session.runs))
    return session


def _in_save_order(runs: "Sequence[AnyRunRecord]") -> "list[AnyRunRecord]":
    """Return ``runs`` with each team run's members moved right before it, the order a team turn saves them in.

    Members finish before their team run, and a member saved after its finished team run is final, so it writes
    nothing. A member whose team run is not among ``runs`` keeps its place.
    """
    top_level_ids = {run.run_id for run in runs if run.parent_run_id is None}
    ordered: list[AnyRunRecord] = []
    for run in runs:
        if run.parent_run_id is None:
            ordered += [*(member for member in runs if member.parent_run_id == run.run_id), run]
        elif run.parent_run_id not in top_level_ids:
            ordered.append(run)
    return ordered


def persist_runs(storage: "ConversationStore", session: "ConversationSession", *runs: "AnyRunRecord") -> None:
    """Hand each run to ``persist_to`` in order, as a turn hands over its terminal record, recording its usage too.

    Only that save writes the usage ledger. The saves run on an event loop of their own, so sync and async tests
    alike can call this.
    """
    persist = persist_to(storage, session)

    async def persist_all() -> None:
        for run in runs:
            await persist(run)

    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(asyncio.run, persist_all()).result()


def delete_runs(
    storage: "ConversationStore",
    run_ids: Collection[str],
    *,
    session_id: str,
    session: "ConversationSession | None" = None,
) -> set[str]:
    """Delete the session's runs ``run_ids`` with their member runs and messages, as another writer's delete does.

    No summary row goes and no removed run is recorded, as when a run that holds a fold's row ends as no turn.
    ``session``, when given, then holds none of the runs; returns the deleted ids.
    """
    with storage.transaction(write=True, session_id=session_id) as connection:
        deleted = delete_runs_in_transaction(connection, storage.names, run_ids, session_id=session_id)
    if session is not None:
        session.runs = runs_without(session.runs, run_ids)
    return deleted


def seed_session_metrics(storage: "ConversationStore", session_id: str, totals: "Mapping[str, object]") -> None:
    """Write ``totals`` as the session row's stored usage totals, as an older release's run saves left them.

    The step to layout version 7 then keeps what they count beyond the session's run rows, as opening the database
    at this release does.
    """
    with storage.transaction(write=True) as connection:
        (raw,) = connection.execute(
            f"SELECT session_data FROM {quote_identifier(storage.names.sessions)} WHERE session_id = ?",  # noqa: S608
            (session_id,),
        ).fetchone()
        session_data = json.loads(raw) if raw else {}
        session_data["session_metrics"] = dict(totals)
        connection.execute(
            f"UPDATE {quote_identifier(storage.names.sessions)} SET session_data = ? WHERE session_id = ?",  # noqa: S608
            (json.dumps(session_data), session_id),
        )
        add_pre_ledger_baselines(connection, storage.names)


def create_agno_2_sessions_db(path: "Path") -> "Path":
    """Write the agno 2.6.12 ``code_sessions`` fixture database to ``path`` and return it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fixture = Path(__file__).parents[1] / "fixtures" / "agno_2_6_12_code_sessions.sql"
    connection = sqlite3.connect(path)
    try:
        connection.executescript(fixture.read_text(encoding="utf-8"))
    finally:
        connection.close()
    return path
