"""In-memory stand-in for the subset of the Supabase query builder the backend uses.

Rows are plain dicts per table. Filters compare values as strings, like PostgREST query parameters.
Embedded many-to-one selects such as ``subscription:subscriptions(*)`` or ``accounts(email)`` resolve through
``<table>_id`` columns.
RPC calls are recorded in ``rpc_calls``; unmodeled RPCs return ``rpc_results[name]`` (default None).
Deleting an auth user through ``auth.admin`` records it and removes its ``accounts`` row, like the ON DELETE CASCADE.
A counted select whose range starts past the matching rows fails, like PostgREST's 416 (PGRST103).
A ``head`` select returns only the count, like PostgREST's HEAD request.
``max_rows`` caps the rows one select returns, like PostgREST's ``db-max-rows``.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from postgrest.exceptions import APIError

_EMBED = re.compile(r"(?:(\w+):)?(\w+)\(([^)]*)\)")
# Embedded table -> foreign key column on the parent row.
_FOREIGN_KEYS = {"subscriptions": "subscription_id", "accounts": "account_id"}


@dataclass
class FakeResult:
    """Query result exposing ``data`` like the Supabase client."""

    data: Any
    count: int | None = None


@dataclass
class FakeQuery:
    """One chained query against a fake table."""

    db: FakeSupabase
    table_name: str
    action: str = "select"
    columns: str = "*"
    payload: dict[str, Any] | None = None
    filters: list[tuple[str, str, Any]] = field(default_factory=list)
    order_by: list[tuple[str, bool]] = field(default_factory=list)
    count_rows: bool = False
    head: bool = False
    row_range: tuple[int, int] | None = None
    row_limit: int | None = None
    single_row: bool = False
    conflict_column: str | None = None
    negate_next: bool = False

    def select(self, columns: str = "*", *, count: str | None = None, head: bool = False) -> FakeQuery:
        self.columns, self.count_rows, self.head = columns, count == "exact", head
        return self

    def update(self, payload: dict[str, Any]) -> FakeQuery:
        self.action, self.payload = "update", payload
        return self

    def delete(self) -> FakeQuery:
        self.action = "delete"
        return self

    def insert(self, payload: dict[str, Any]) -> FakeQuery:
        self.action, self.payload = "insert", payload
        return self

    def upsert(self, payload: dict[str, Any], *, on_conflict: str) -> FakeQuery:
        self.action, self.payload, self.conflict_column = "upsert", payload, on_conflict
        return self

    @property
    def not_(self) -> FakeQuery:
        self.negate_next = True
        return self

    def _filter(self, op: str, column: str, value: Any) -> FakeQuery:  # noqa: ANN401
        self.filters.append((f"not.{op}" if self.negate_next else op, column, value))
        self.negate_next = False
        return self

    def filter(self, column: str, operator: str, criteria: str) -> FakeQuery:
        return self._filter(operator, column, criteria)

    def eq(self, column: str, value: Any) -> FakeQuery:  # noqa: ANN401
        assert value is not None, "Use is_(column, 'null') to match NULL"
        return self._filter("eq", column, value)

    def neq(self, column: str, value: Any) -> FakeQuery:  # noqa: ANN401
        return self.not_.eq(column, value)

    def gt(self, column: str, value: Any) -> FakeQuery:  # noqa: ANN401
        return self._filter("gt", column, value)

    def in_(self, column: str, values: list[Any]) -> FakeQuery:
        return self._filter("in", column, values)

    def is_(self, column: str, value: str) -> FakeQuery:
        assert value == "null"
        return self._filter("is", column, None)

    def order(self, column: str, *, desc: bool = False) -> FakeQuery:
        self.order_by.append((column, desc))
        return self

    def range(self, start: int, end: int) -> FakeQuery:
        self.row_range = (start, end)
        return self

    def limit(self, count: int) -> FakeQuery:
        self.row_limit = count
        return self

    def single(self) -> FakeQuery:
        self.single_row = True
        return self

    def _matches(self, row: dict[str, Any]) -> bool:
        for op, column, value in self.filters:
            negated = op.startswith("not.")
            if _matches_filter(op.removeprefix("not."), row.get(column), value) == negated:
                return False
        return True

    def _project(self, row: dict[str, Any]) -> dict[str, Any]:
        projected = dict(row)
        for alias, table, _columns in _EMBED.findall(self.columns):
            key = row.get(_FOREIGN_KEYS[table])
            match = next((r for r in self.db.tables.get(table, []) if str(r["id"]) == str(key)), None)
            projected[alias or table] = dict(match) if match else None
        return projected

    def execute(self) -> FakeResult:
        rows = self.db.tables.setdefault(self.table_name, [])
        if self.action == "insert":
            assert self.payload is not None
            row = {"id": str(uuid.uuid4()), **self.payload}
            if self.table_name == "instance_members":
                row.setdefault("invited_at", datetime.now(UTC).isoformat())
            rows.append(row)
            return FakeResult([dict(row)])
        if self.action == "upsert":
            assert self.payload is not None
            assert self.conflict_column is not None
            key = str(self.payload[self.conflict_column])
            existing = next((row for row in rows if str(row.get(self.conflict_column)) == key), None)
            if existing is None:
                existing = {"id": str(uuid.uuid4())}
                rows.append(existing)
            existing.update(self.payload)
            return FakeResult([dict(existing)])
        matched = [row for row in rows if self._matches(row)]
        if self.action == "update":
            assert self.payload is not None
            for row in matched:
                row.update(self.payload)
            return FakeResult([dict(row) for row in matched])
        if self.action == "delete":
            self.db.tables[self.table_name] = [row for row in rows if not self._matches(row)]
            return FakeResult([dict(row) for row in matched])
        # Sorting by the last key first keeps earlier keys decisive, like ORDER BY a, b.
        for column, desc in reversed(self.order_by):
            matched.sort(key=lambda row, column=column: str(row.get(column) or ""), reverse=desc)
        count = len(matched) if self.count_rows else None
        if self.head:
            return FakeResult([], count)
        if count is not None and self.row_range and self.row_range[0] > count:
            raise APIError({"code": "PGRST103", "message": "Requested range not satisfiable"})
        if self.row_range:
            matched = matched[self.row_range[0] : self.row_range[1] + 1]
        if self.row_limit is not None:
            matched = matched[: self.row_limit]
        if self.db.max_rows is not None:
            matched = matched[: self.db.max_rows]
        projected = [self._project(row) for row in matched]
        if self.single_row:
            assert len(projected) == 1, f"single() matched {len(projected)} rows in {self.table_name}"
            return FakeResult(projected[0])
        return FakeResult(projected, count)


def _matches_filter(op: str, current: Any, value: Any) -> bool:  # noqa: ANN401
    if op == "eq":
        return str(current) == str(value)
    if op == "gt":
        return current is not None and current > value
    if op == "in":
        return str(current) in {str(v) for v in value}
    if op == "imatch":
        return current is not None and re.search(value, current, re.IGNORECASE) is not None
    assert op == "is"
    return current is None


@dataclass
class FakeRpc:
    """One pending RPC call, recorded when executed."""

    db: FakeSupabase
    name: str
    params: dict[str, Any]

    def execute(self) -> FakeResult:
        self.db.rpc_calls.append((self.name, self.params))
        if self.name == "write_instance_member":
            return self._write_instance_member()
        return FakeResult(self.db.rpc_results.get(self.name))

    def _write_instance_member(self) -> FakeResult:
        instance_id = self.params["p_instance_id"]
        instance = self.db.row("instances", instance_id=instance_id)
        subscription = self.db.row("subscriptions", id=instance["subscription_id"])
        if instance.get("multi_user_ready_at") is None or subscription["tier"] != self.params["p_tier"]:
            raise APIError({"code": "PT403", "message": "Workspace readiness or plan changed"})

        proposed = self.params["p_member"]
        table = self.db.table("instance_members")
        rows = [row for row in self.db.tables.get("instance_members", []) if row["instance_id"] == instance_id]
        member_id = proposed.get("id")
        claiming = member_id is not None
        account_id = proposed.get("account_id")
        email = (proposed.get("invited_email") or "").strip().lower()
        if not email or (claiming and account_id is None):
            return FakeResult([])
        if claiming:
            target = next((row for row in rows if row["id"] == member_id), None)
            if (
                not target
                or target["status"] != "invited"
                or target["role"] != "member"
                or target.get("account_id") is not None
                or target.get("joined_at") is not None
                or target["invited_at"] != self.params["p_expected_at"]
                or target["invited_email"].lower() != email
            ):
                return FakeResult([])

        occupied = {"active"} if claiming else {"active", "invited"}
        limit = self.params["p_max_members"]
        if limit is not None and sum(row["status"] in occupied for row in rows) >= limit:
            raise APIError({"code": "PT403", "message": "This workspace has reached its plan seat limit."})

        if claiming:
            if any(row["status"] == "active" and row.get("account_id") == account_id for row in rows):
                raise APIError({"code": "23505", "message": "idx_instance_members_active_account"})
            now = datetime.now(UTC).isoformat()
            prior = min(
                (
                    row
                    for row in rows
                    if row["role"] == "member"
                    and row["status"] == "revoked"
                    and row.get("account_id") == account_id
                    and row.get("joined_at") is not None
                ),
                key=lambda row: (row["joined_at"], row["id"]),
                default=None,
            )
            if prior:
                self.db.table("instance_members").delete().eq("id", member_id).execute()
                return (
                    table.update({"status": "active", "invited_email": email, "revoked_at": None, "updated_at": now})
                    .eq("id", prior["id"])
                    .execute()
                )
            return (
                table.update({"status": "active", "joined_at": now, "account_id": account_id})
                .eq("id", member_id)
                .execute()
            )

        if any(row["status"] in occupied and row["invited_email"].lower() == email for row in rows):
            raise APIError({"code": "23505", "message": "idx_instance_members_active_email"})
        if any(row["matrix_localpart"] == proposed["matrix_localpart"] for row in rows):
            raise APIError({"code": "23505", "message": "instance_members_instance_id_matrix_localpart_key"})
        return table.insert(
            {
                "instance_id": instance_id,
                "invited_email": email,
                "matrix_localpart": proposed["matrix_localpart"],
                "account_id": None,
                "invited_by": proposed.get("invited_by"),
                "role": "member",
                "status": "invited",
            }
        ).execute()


@dataclass
class FakeAuthAdmin:
    """The ``auth.admin`` user API; set ``error`` to make deletions fail."""

    db: FakeSupabase
    deleted_users: list[str] = field(default_factory=list)
    error: Exception | None = None

    def delete_user(self, user_id: str) -> None:
        if self.error is not None:
            raise self.error
        self.deleted_users.append(user_id)
        self.db.tables["accounts"] = [row for row in self.db.tables.get("accounts", []) if row["id"] != user_id]


@dataclass
class FakeAuth:
    admin: FakeAuthAdmin


@dataclass
class FakeSupabase:
    """Minimal Supabase client backed by per-table row lists."""

    tables: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    rpc_calls: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    rpc_results: dict[str, Any] = field(default_factory=dict)
    max_rows: int | None = None
    auth: FakeAuth = field(init=False)

    def __post_init__(self) -> None:
        self.auth = FakeAuth(FakeAuthAdmin(self))

    def table(self, name: str) -> FakeQuery:
        return FakeQuery(self, name)

    def rpc(self, name: str, params: dict[str, Any]) -> FakeRpc:
        return FakeRpc(self, name, params)

    def row(self, table: str, **match: Any) -> dict[str, Any]:  # noqa: ANN401
        """Return the single row matching every given column."""
        rows = [r for r in self.tables.get(table, []) if all(str(r.get(k)) == str(v) for k, v in match.items())]
        assert len(rows) == 1, rows
        return rows[0]
