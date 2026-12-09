"""SQLite and Postgres parity fixtures."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import pytest_asyncio

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Callable
    from pathlib import Path

    from mindroom.config.database import ResolvedStoreDatabase
    from mindroom.event_journal.store import EventJournalStore


def _parity_database(request: pytest.FixtureRequest, *, prefix: str) -> ResolvedStoreDatabase:
    from mindroom.config.database import ResolvedStoreDatabase  # noqa: PLC0415

    if request.param == "sqlite":
        return ResolvedStoreDatabase(backend="sqlite")

    from tests.support.postgres import postgres_schema_target  # noqa: PLC0415

    return postgres_schema_target(request.getfixturevalue("postgres_journal_url"), prefix=prefix).store_database()


@pytest.fixture(params=("sqlite", "postgres"))
def conversation_database(request: pytest.FixtureRequest) -> ResolvedStoreDatabase:
    """Use SQLite or a separate PostgreSQL schema per conversation parity case."""
    return _parity_database(request, prefix="session")


@pytest.fixture(params=("sqlite", "postgres"))
def workflow_database(request: pytest.FixtureRequest) -> ResolvedStoreDatabase:
    """Use SQLite or a separate PostgreSQL schema per workflow parity case."""
    return _parity_database(request, prefix="workflow")


@pytest_asyncio.fixture(params=("sqlite", "postgres"), ids=("sqlite", "postgres"))
async def journal_database(
    request: pytest.FixtureRequest,
    tmp_path: Path,
) -> AsyncGenerator[Callable[[], EventJournalStore]]:
    """Return an opener onto one empty database, per supported backend.

    Parametrized rather than duplicated so a rule can only be proven for one
    backend by also proving it for the other.

    An opener rather than a store, because a store is one process's connections
    and not the database itself. Whether two bots sharing a database can step on
    each other is a question only a second store over the same database can ask,
    and every store this hands out is closed when the test ends.
    """
    from mindroom.event_journal.store import EventJournalStore  # noqa: PLC0415

    backend = str(request.param)
    if backend == "sqlite":
        database_path = tmp_path / "event_journal.db"

        def connect() -> EventJournalStore:
            return EventJournalStore.open_sqlite(database_path)
    else:
        from tests.support import postgres  # noqa: PLC0415

        scoped_url = postgres.postgres_journal_schema_url(request.getfixturevalue("postgres_journal_url"))

        def connect() -> EventJournalStore:
            return EventJournalStore.open_postgres(scoped_url)

    opened: list[EventJournalStore] = []

    def opener() -> EventJournalStore:
        store = connect()
        opened.append(store)
        return store

    try:
        yield opener
    finally:
        for store in opened:
            await store.close()


@pytest.fixture
def journal_store(journal_database: Callable[[], EventJournalStore]) -> EventJournalStore:
    """Return one open event-journal store per supported backend.

    Opening is synchronous and closing belongs to ``journal_database``, so this
    is a plain fixture. The store is still parametrized over both backends,
    because that comes from the fixture it asks for.
    """
    return journal_database()
