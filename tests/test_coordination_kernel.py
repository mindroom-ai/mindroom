"""Durable coordination contracts shared by SQLite and PostgreSQL."""

from __future__ import annotations

from contextlib import closing
from typing import TYPE_CHECKING

import pytest

from mindroom.coordination.models import MemberStatus
from mindroom.coordination.store import CoordinationStore
from tests.support.postgres import postgres_schema_target

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from mindroom.config.database import ResolvedStoreDatabase


@pytest.fixture(params=["sqlite", "postgres"])
def database(request: pytest.FixtureRequest, tmp_path: Path) -> Path | ResolvedStoreDatabase:
    """Use a disposable database on either backend."""
    if request.param == "sqlite":
        return tmp_path / "coord.sqlite3"
    return postgres_schema_target(request.getfixturevalue("postgres_journal_url"), prefix="coord").store_database()


@pytest.fixture
def store(database: Path | ResolvedStoreDatabase) -> Iterator[CoordinationStore]:
    """Open a store for the current backend."""
    with closing(CoordinationStore(database)) as opened:
        yield opened


def running(store: CoordinationStore, scope: str, member: str) -> str:
    """Claim and start one turn."""
    (claim,) = store.claim_activation(scope, member, reason="test").wakes
    store.mark_running(scope, member, claim.activation_id)
    return claim.activation_id


def test_scope_and_member(store: CoordinationStore) -> None:
    """A scope starts with an idle owner and can start one worker."""
    scope = store.open_scope("agent", "room", "user").value.scope_id
    assert store.get_scope(scope).requester_user_id == "user"
    store.add_member(scope, "worker", "helper")
    activation = running(store, scope, "worker")
    assert store.get_member(scope, "worker").active_activation_id == activation
    assert [member.member_name for member in store.list_members(scope)] == ["owner", "worker"]
    assert store.get_member(scope, "worker").status == MemberStatus.RUNNING
