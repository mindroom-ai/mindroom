"""Small SQL building blocks for sharing SQLite and store-scoped PostgreSQL queries."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from mindroom.session_storage.postgres_backend import PostgresSession
from mindroom.session_storage.schema import quote_identifier

if TYPE_CHECKING:
    import sqlite3
    from collections.abc import Collection


__all__ = ["Connection", "array", "matching", "relation", "scope", "stamp", "table"]


type Connection = sqlite3.Connection | PostgresSession


def table(connection: Connection, name: str) -> str:
    """The physical table; writes must include the store's key/predicate."""
    return connection.table(name) if isinstance(connection, PostgresSession) else quote_identifier(name)


def relation(connection: Connection, name: str) -> str:
    """A read relation containing only the current store, including when joined to other relations."""
    target = table(connection, name)
    if isinstance(connection, PostgresSession):
        if connection.store_key is not None:
            if name == connection.names.log_meta:
                return "target_store"
            return f"(SELECT * FROM {target} WHERE store_id = (SELECT store_id FROM target_store))"  # noqa: S608
        return f"(SELECT * FROM {target} WHERE store_id = {connection.store_id or 'NULL'})"  # noqa: S608
    return target


def stamp(connection: Connection) -> tuple[str, str]:
    """The leading column and value in an INSERT, also the leading column of conflict keys."""
    if isinstance(connection, PostgresSession):
        assert connection.store_id is not None
        return "store_id, ", f"{connection.store_id}, "
    return "", ""


def scope(connection: Connection) -> str:
    """The leading WHERE predicate in an UPDATE or DELETE."""
    if isinstance(connection, PostgresSession):
        assert connection.store_id is not None
        return f"store_id = {connection.store_id} AND "
    return ""


def matching(connection: Connection, column: str, *, sql_type: str = "text", negate: bool = False) -> str:
    """A bound set-membership predicate with native PostgreSQL arrays."""
    if isinstance(connection, PostgresSession):
        return f"{column} {'<> ALL' if negate else '= ANY'}(?::{sql_type}[])"
    return f"{column} {'NOT IN' if negate else 'IN'} (SELECT value FROM json_each(?))"  # noqa: S608


def array(connection: Connection, values: Collection[str] | Collection[int]) -> list[str | int] | str:
    """Adapt a bound set or summary event list."""
    items: list[str | int] = list(values)
    return items if isinstance(connection, PostgresSession) else json.dumps(items)
