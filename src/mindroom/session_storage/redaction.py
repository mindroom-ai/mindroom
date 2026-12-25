"""Read a scope's summary/provenance rows and decide where a redaction cuts its log."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from mindroom.run_metadata_keys import MATRIX_RESPONSE_EVENT_ID_METADATA_KEY
from mindroom.session_storage.codec import decoded_mapping, seen_event_ids, source_event_ids
from mindroom.session_storage.dialect import relation
from mindroom.session_storage.postgres_backend import PostgresSession
from mindroom.session_storage.schema import NON_VISIBLE_RUN_STATUS_SQL, NON_VISIBLE_RUN_STATUS_VALUES
from mindroom.usage.turn import predecessor_run_ids

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Sequence

    from mindroom.session_storage.dialect import Connection
    from mindroom.session_storage.schema import TableNames


__all__ = [
    "LogKey",
    "RedactionBasis",
    "SummaryRow",
    "barrier_key",
    "expand_cut",
    "first_holder",
    "read_redaction_basis",
    "scope_runs",
    "summary_rows",
]


type LogKey = tuple[int, int]
# An element of a scope's log a cut can start at, with the event ids it answered and read.
type _Holder = tuple[LogKey, frozenset[str], frozenset[str]]


@dataclass(frozen=True, slots=True)
class SummaryRow:
    """One summary row of a scope; a barrier has no text, and only a fold's row names a run and its provenance."""

    id: int
    through: int
    summary: str | None
    legacy: bool
    event_ids: frozenset[str]
    fold_run_id: str | None
    fold_event_ids: frozenset[str]
    fold_seen_event_ids: frozenset[str]

    @property
    def key(self) -> LogKey:
        """Where the row sorts among its scope's runs, each of which sorts at ``(seq, 0)``."""
        return (self.through, self.id)


@dataclass(frozen=True, slots=True)
class RedactionBasis:
    """What a redaction cut of one scope's log is decided from, read in one transaction.

    A reader that asks the journal which events were redacted between reading this and deciding keeps deciding from
    this snapshot, so a cut that removed the history meanwhile cannot hide the turns it removed.
    """

    rows: tuple[SummaryRow, ...]
    holders: tuple[_Holder, ...]
    runs: tuple[tuple[str, int], ...]

    def candidates(self) -> set[str]:
        """Return every event id an element of the log holds for a redaction, so ``cut_at_event`` can cut at it."""
        return set().union(*(answered | seen for _, answered, seen in self.holders))

    def first_removed_seq(self, event_ids: Collection[str]) -> int | None:
        """Return the ``seq`` of the first run a redaction of any of ``event_ids`` removes, or None when none is held.

        The cut starts where ``cut_at_event`` starts it, so a run goes whole; a cut at a fold row keeps the run that
        row sorts after. Runs placed from the returned ``seq`` on are removed; the scope's earlier runs stay.
        """
        holder = first_holder(self.holders, event_ids, "any")
        if holder is None:
            return None
        through, row_id = expand_cut(self.rows, self.runs, holder).start
        return through + 1 if row_id else through


def read_redaction_basis(
    connection: Connection,
    names: TableNames,
    *,
    session_id: str,
    scope_key: str,
    event_filter: tuple[str, Literal["answered", "any"]] | None = None,
) -> RedactionBasis:
    """Read the cut basis, optionally projecting only provenance relevant to one event."""
    rows = summary_rows(connection, names, session_id=session_id, scope_key=scope_key, event_filter=event_filter)
    retired_through, barrier_id = barrier_key(rows)
    runs = connection.execute(
        f"SELECT run_id, seq, status, CASE WHEN status IN ({NON_VISIBLE_RUN_STATUS_SQL}) OR seq > ? "  # noqa: S608
        f"THEN metadata END FROM {relation(connection, names.log_runs)} "
        "WHERE session_id = ? AND parent_run_id IS NULL AND scope_key = ?",
        (retired_through, session_id, scope_key),
    ).fetchall()
    holders: list[_Holder] = [
        (row.key, row.fold_event_ids, row.fold_seen_event_ids) for row in rows if row.id > barrier_id
    ]
    replies: dict[str, set[str]] = {}
    # Latest first: only the run that ended a reply is linked to its message, and it names the runs that began the reply.
    for run_id, seq, status, raw_metadata in sorted(runs, key=lambda run: run[1], reverse=True):
        if seq > retired_through or status in NON_VISIBLE_RUN_STATUS_VALUES:
            metadata = decoded_mapping(raw_metadata)
            if reply := (metadata or {}).get(MATRIX_RESPONSE_EVENT_ID_METADATA_KEY):
                for earlier in predecessor_run_ids(metadata):
                    replies.setdefault(earlier, set()).add(reply)
            seen = seen_event_ids(metadata) | replies.get(run_id, set())
            holders.append(((seq, 0), frozenset(source_event_ids(metadata)), frozenset(seen)))
    return RedactionBasis(
        tuple(rows),
        tuple(sorted(holders, key=lambda h: h[0])),
        tuple((run_id, seq) for run_id, seq, *_ in runs),
    )


@dataclass(frozen=True, slots=True)
class _Expanded:
    """Where a cut starts once it takes every run whole, and the rows, top-level runs, and running runs it removes."""

    start: LogKey
    rows: list[SummaryRow]
    owners: set[str]


def expand_cut(rows: Sequence[SummaryRow], runs: Sequence[tuple[str, int]], cut: LogKey) -> _Expanded:
    """Return the cut at ``cut`` taken back to the earliest fold row of a run it removes.

    When a removed top-level run of ``runs``, or the running run of a removed fold row, owns a fold row earlier in the
    log, the cut starts at that row instead, so no run keeps part of what it built on.
    """
    while True:
        top_level = {run_id for run_id, seq in runs if (seq, 0) >= cut}
        deleted_rows = [row for row in rows if row.summary is not None and row.key >= cut]
        owners = top_level | {row.fold_run_id for row in deleted_rows if row.fold_run_id is not None}
        earlier = [row.key for row in rows if row.fold_run_id in owners and row.key < cut]
        if not earlier:
            return _Expanded(cut, deleted_rows, owners)
        cut = min(earlier)


def scope_runs(
    connection: Connection,
    names: TableNames,
    session_id: str,
    scope_key: str,
) -> list[tuple[str, int]]:
    """Return ``(run_id, seq)`` of every top-level run of the scope."""
    return connection.execute(
        f"SELECT run_id, seq FROM {relation(connection, names.log_runs)} "  # noqa: S608
        "WHERE session_id = ? AND parent_run_id IS NULL AND scope_key = ?",
        (session_id, scope_key),
    ).fetchall()


def first_holder(
    holders: Iterable[_Holder],
    event_ids: Collection[str],
    match: Literal["answered", "any"],
) -> LogKey | None:
    """Return the key of the first of ``holders`` that holds any of ``event_ids``, for an edit or a redaction."""
    for key, answered, seen in holders:
        if not answered.isdisjoint(event_ids) or (match == "any" and not seen.isdisjoint(event_ids)):
            return key
    return None


def barrier_key(rows: Sequence[SummaryRow]) -> LogKey:
    """Return the key of the scope's latest barrier, or ``(0, 0)`` without one; nothing behind it counts."""
    return next((row.key for row in reversed(rows) if row.summary is None), (0, 0))


def _decoded(raw_event_ids: str | bytes | bytearray | list[str] | None) -> frozenset[str]:
    if isinstance(raw_event_ids, (str, bytes, bytearray)):
        return frozenset(json.loads(raw_event_ids))
    return frozenset(raw_event_ids or ())


def summary_rows(
    connection: Connection,
    names: TableNames,
    *,
    session_id: str,
    scope_key: str,
    latest_only: bool = False,
    event_filter: tuple[str, Literal["answered", "any"]] | None = None,
) -> list[SummaryRow]:
    """Return the scope's summary rows, oldest first, or only its latest one."""
    fold_columns, params = "fold_event_ids, fold_seen_event_ids", ()
    if event_filter is not None and isinstance(connection, PostgresSession):
        event, match = event_filter
        match_array = "fold_event_ids" if match == "answered" else "(fold_event_ids || fold_seen_event_ids)"
        fold_columns = ", ".join(
            f"CASE WHEN {match_array} && ?::text[] THEN {column} END"
            for column in ("fold_event_ids", "fold_seen_event_ids")
        )
        params = ([event], [event])
    rows = [
        SummaryRow(
            row_id,
            through,
            summary,
            bool(legacy),
            _decoded(ids),
            fold_run_id,
            _decoded(answered),
            _decoded(seen),
        )
        for row_id, through, summary, legacy, ids, fold_run_id, answered, seen in connection.execute(
            f"SELECT id, through, summary, legacy, event_ids, fold_run_id, {fold_columns} "  # noqa: S608
            f"FROM {relation(connection, names.log_summaries)} WHERE session_id = ? AND scope_key = ? "
            f"ORDER BY id DESC{' LIMIT 1' if latest_only else ''}",
            (*params, session_id, scope_key),
        )
    ]
    return rows[::-1]
