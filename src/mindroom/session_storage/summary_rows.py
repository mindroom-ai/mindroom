"""Summary rows of the conversation log: appending summaries, reading what they cover, and cutting.

A scope's history is its top-level runs in ``seq`` order with summary rows between them. A run sorts at ``(seq, 0)``
and a row at ``(through, id)``, so a row sorts after the newest run it covers and before every later run. A visible
run is covered once its ``seq`` is at most the ``through`` of its scope's latest row, a barrier included, and replay is
that row's text followed by the runs it does not cover. Compaction only appends rows. Edits and redactions cut: they
delete the earliest element holding the event and everything after it, which returns the runs a deleted summary
covered to replay.

Each row keeps the event ids of the runs it covers, so redaction checks compacted history without reading them. A
mid-turn fold's row also keeps its provenance, the event ids its running run had answered and read at the fold, so a
cut finds what the fold summarized even once that run's row is gone; what the fold took stays in its run's message
rows, flagged so it never replays.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from time import time
from typing import TYPE_CHECKING, Any, Literal

from mindroom.history.run_visibility import replays_in_scope
from mindroom.history.types import (
    HistoricalCheckpointBlockedError,
    HistoryScopeState,
    history_scope_state_from_metadata,
    owner_scope,
    replayed_summary_text,
)
from mindroom.llm.messages import Message
from mindroom.llm.runs import RunStatus
from mindroom.native_compaction import replay_basis
from mindroom.session_storage.codec import decoded_mapping, seen_event_ids, source_event_ids, summary_event_sets
from mindroom.session_storage.dialect import Connection, array, matching, relation, stamp, table
from mindroom.session_storage.dialect import scope as store_scope
from mindroom.session_storage.postgres_backend import PostgresSession
from mindroom.session_storage.redaction import (
    SummaryRow,
    barrier_key,
    expand_cut,
    first_holder,
    read_redaction_basis,
    scope_runs,
    summary_rows,
)
from mindroom.session_storage.schema import NON_VISIBLE_RUN_STATUS_SQL, NON_VISIBLE_RUN_STATUS_VALUES
from mindroom.session_storage.store import (
    database_owner,
    delete_runs_in_transaction,
    ensure_session_row,
    is_removed,
    read_run_messages,
    report_created_row,
    save_native_after_checkpoint,
    store_fold,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Mapping, Sequence

    from mindroom.llm.runs import AnyRunRecord
    from mindroom.session_storage.redaction import LogKey
    from mindroom.session_storage.schema import TableNames
    from mindroom.session_storage.store import ConversationStore
    from mindroom.session_storage.types import ConversationSession

__all__ = [
    "Fold",
    "FoldBasis",
    "StoredPrefixProof",
    "append_summary",
    "attach_native_after_checkpoint",
    "cut_at_event",
    "cut_at_legacy_row",
    "folded_tool_call_ids",
    "has_folded_wake",
    "history_event_ids",
    "latest_row",
    "legacy_event_ids",
    "read_fold_basis",
    "read_prefix_proof",
    "redaction_candidates",
    "retire",
    "summarized_tool_call_ids",
]


@dataclass(frozen=True, slots=True)
class _CoveredRun:
    """A run a summary read before its summary call, holding its stored order, status, and source snapshot."""

    run_id: str
    seq: int
    status: str
    # Source snapshot compared only for the runs actually included at publication; catches in-place interrupted rewrites.
    snapshot: AnyRunRecord | None = field(default=None, compare=False, repr=False)

    @property
    def visible(self) -> bool:
        """Whether the run replays as model history, so a summary may fold it."""
        return self.status not in NON_VISIBLE_RUN_STATUS_VALUES


@dataclass(frozen=True, slots=True)
class StoredPrefixProof:
    """Atomic snapshot proof of a scope's stored prefix, validated inside the publishing write transaction."""

    based_on: int | None
    covered: tuple[_CoveredRun, ...]
    tail: tuple[int, str, str] | None = None
    expected_scope_state: HistoryScopeState | None = None
    reject_paused: bool = False

    def subset(self, included_run_ids: Collection[str], *, keep_tail_guard: bool = True) -> StoredPrefixProof:
        """Return a proof covering only ``included_run_ids``, optionally retaining the idle-tail guards."""
        included = tuple(run for run in self.covered if run.run_id in included_run_ids)
        if not keep_tail_guard:
            return StoredPrefixProof(based_on=self.based_on, covered=included)
        return StoredPrefixProof(
            based_on=self.based_on,
            covered=included,
            tail=self.tail,
            expected_scope_state=self.expected_scope_state,
            reject_paused=self.reject_paused,
        )


@dataclass(frozen=True, slots=True)
class FoldBasis:
    """Atomic snapshot of what a mid-turn fold builds on: latest summary, visible runs, pruned map, and prefix proof."""

    proof: StoredPrefixProof
    summary: str | None
    runs: tuple[AnyRunRecord, ...]
    pruned_tool_outputs: dict[str, int]
    has_paused_run: bool


@dataclass(frozen=True, slots=True)
class Fold:
    """What a mid-turn fold took: the live running record, the exchanges it summarized, and its ended member runs."""

    run: AnyRunRecord
    messages: tuple[Message, ...]
    member_run_ids: frozenset[str]


def latest_row(storage: ConversationStore, *, session_id: str, scope_key: str) -> SummaryRow | None:
    """Return the scope's latest summary row, whose text replays."""
    with storage.transaction(write=False) as connection:
        rows = summary_rows(connection, storage.names, session_id=session_id, scope_key=scope_key, latest_only=True)
    return rows[-1] if rows else None


def _select_covered_runs(
    connection: Connection,
    names: TableNames,
    *,
    session_id: str,
    run_ids: Sequence[str],
    snapshots: Mapping[str, AnyRunRecord],
) -> list[_CoveredRun]:
    if not run_ids:
        return []
    selected = matching(connection, "run_id")
    rows = connection.execute(
        f"SELECT run_id, seq, status FROM {relation(connection, names.log_runs)} "  # noqa: S608
        f"WHERE session_id = ? AND {selected} ORDER BY seq",
        (session_id, array(connection, run_ids)),
    ).fetchall()
    return [_CoveredRun(run_id, seq, status, snapshots.get(run_id)) for run_id, seq, status in rows]


def _messages_match(expected: AnyRunRecord, stored: Sequence[Message]) -> bool:
    paused = expected.status is RunStatus.paused
    kept = [
        message for message in expected.messages if not message.from_history and (paused or message.role != "system")
    ]
    if expected.status is RunStatus.completed:
        # The proof compares what the summary read, including video metadata but not completed video bytes.
        kept = [
            replace(
                message,
                videos=[replace(video, content=b"") if video.content else video for video in message.videos],
            )
            if message.videos
            else message
            for message in kept
        ]
    if kept == list(stored):
        return True
    return len(kept) == len(stored) and all(
        current == actual or Message.from_dict(current.to_dict()) == actual
        for current, actual in zip(kept, stored, strict=True)
    )


def _has_paused_run(connection: Connection, names: TableNames, session_id: str) -> bool:
    return (
        connection.execute(
            f"SELECT 1 FROM {relation(connection, names.log_runs)} WHERE session_id = ? AND status = ? LIMIT 1",  # noqa: S608
            (session_id, RunStatus.paused.value),
        ).fetchone()
        is not None
    )


def _latest_top_level_run(
    connection: Connection,
    names: TableNames,
    session_id: str,
) -> tuple[int, str, str] | None:
    return connection.execute(
        f"SELECT seq, run_id, status FROM {relation(connection, names.log_runs)} "  # noqa: S608
        "WHERE session_id = ? AND parent_run_id IS NULL ORDER BY seq DESC LIMIT 1",
        (session_id,),
    ).fetchone()


def _stored_scope_state(connection: Connection, names: TableNames, session_id: str) -> HistoryScopeState | None:
    row = connection.execute(
        f"SELECT metadata FROM {relation(connection, names.sessions)} WHERE session_id = ?",  # noqa: S608
        (session_id,),
    ).fetchone()
    return history_scope_state_from_metadata(decoded_mapping(row[0])) if row is not None else None


def read_prefix_proof(
    storage: ConversationStore,
    *,
    session: ConversationSession,
    runs: Sequence[AnyRunRecord],
    previous_summary: str | None,
    require_unmodified_tail: bool = False,
) -> StoredPrefixProof | None:
    """Capture a stored-prefix proof for ``runs`` in one transaction, retaining those exact run snapshots."""
    session_id, scope, names = session.session_id, owner_scope(session), storage.names
    snapshots = {run.run_id: run for run in runs}
    run_ids = list(snapshots)
    with storage.transaction(write=False) as connection:
        latest = summary_rows(connection, names, session_id=session_id, scope_key=scope.key, latest_only=True)
        based_on = latest[-1].id if latest else None
        latest_summary = replayed_summary_text(latest[-1].summary) if latest else None
        covered = _select_covered_runs(connection, names, session_id=session_id, run_ids=run_ids, snapshots=snapshots)
        if (
            latest_summary != previous_summary
            or {run.run_id for run in covered if run.visible} != set(run_ids)
            or any(run.snapshot is not None and run.snapshot.status.value != run.status for run in covered)
        ):
            return None
        tail: tuple[int, str, str] | None = None
        expected_scope_state: HistoryScopeState | None = None
        if require_unmodified_tail:
            expected_tail = next((run for run in reversed(session.runs) if run.parent_run_id is None), None)
            tail = _latest_top_level_run(connection, names, session_id)
            expected_scope_state = history_scope_state_from_metadata(session.metadata)
            if (
                expected_tail is None
                or tail is None
                or tail[1:] != (expected_tail.run_id, expected_tail.status.value)
                or _has_paused_run(connection, names, session_id)
                or _stored_scope_state(connection, names, session_id) != expected_scope_state
            ):
                return None
    return StoredPrefixProof(
        based_on=based_on,
        covered=tuple(covered),
        tail=tail,
        expected_scope_state=expected_scope_state,
        reject_paused=require_unmodified_tail,
    )


def read_fold_basis(storage: ConversationStore, *, session: ConversationSession) -> FoldBasis | None:
    """Atomically load the latest summary, visible stored runs, pruned tool outputs, and prefix proof."""
    session_id, scope, names = session.session_id, owner_scope(session), storage.names
    with storage.transaction(write=False) as connection:
        latest = summary_rows(connection, names, session_id=session_id, scope_key=scope.key, latest_only=True)
        based_on = latest[-1].id if latest else None
        latest_summary = replayed_summary_text(latest[-1].summary) if latest else None
        loaded = storage.read_log(connection, session_id)
        runs = tuple(run for run in (loaded.runs if loaded is not None else ()) if replays_in_scope(run, scope))
        covered = _select_covered_runs(
            connection,
            names,
            session_id=session_id,
            run_ids=[run.run_id for run in runs],
            snapshots={run.run_id: run for run in runs},
        )
        if {run.run_id for run in covered if run.visible} != {run.run_id for run in runs}:
            return None
        pruned_tool_outputs = (
            history_scope_state_from_metadata(decoded_mapping(loaded.row[1])).pruned_tool_output_map()
            if loaded is not None
            else {}
        )
        has_paused_run = _has_paused_run(connection, names, session_id)
    return FoldBasis(
        proof=StoredPrefixProof(based_on=based_on, covered=tuple(covered)),
        summary=latest_summary,
        runs=runs,
        pruned_tool_outputs=pruned_tool_outputs,
        has_paused_run=has_paused_run,
    )


def _validate_prefix_proof(
    connection: Connection,
    names: TableNames,
    *,
    session_id: str,
    scope_key: str,
    proof: StoredPrefixProof,
) -> tuple[SummaryRow | None, int, list[dict[str, Any] | None]] | None:
    """Validate ``proof`` inside a write transaction, decoding only the included runs' unfolded messages."""
    if (
        (proof.tail is not None and _latest_top_level_run(connection, names, session_id) != proof.tail)
        or (proof.reject_paused and _has_paused_run(connection, names, session_id))
        or (
            proof.expected_scope_state is not None
            and _stored_scope_state(connection, names, session_id) != proof.expected_scope_state
        )
    ):
        return None
    latest = summary_rows(connection, names, session_id=session_id, scope_key=scope_key, latest_only=True)
    latest_row = latest[-1] if latest else None
    through = latest_row.through if latest_row is not None else 0
    # A row never sorts behind the latest one: that would return what it folded to replay.
    if (latest_row.id if latest_row is not None else None) != proof.based_on or any(
        run.seq <= through for run in proof.covered
    ):
        return None
    if not proof.covered:
        return latest_row, through, []
    selected = matching(connection, "run_id")
    stored = connection.execute(
        f"SELECT run_id, seq, status, metadata FROM {relation(connection, names.log_runs)} "  # noqa: S608
        f"WHERE session_id = ? AND {selected}",
        (session_id, array(connection, [run.run_id for run in proof.covered])),
    ).fetchall()
    current = {run_id: (seq, status) for run_id, seq, status, _ in stored}
    if any(current.get(run.run_id) != (run.seq, run.status) for run in proof.covered):
        return None
    checked = [run for run in proof.covered if run.snapshot is not None]
    if checked:
        # IDs and seq alone cannot detect save_interrupted_record replacing messages in place.
        stored_messages = read_run_messages(connection, names, [run.run_id for run in checked])
        if any(
            run.snapshot is not None and not _messages_match(run.snapshot, stored_messages.get(run.run_id, ()))
            for run in checked
        ):
            return None
    return latest_row, through, [decoded_mapping(metadata) for *_, metadata in stored]


def attach_native_after_checkpoint(
    storage: ConversationStore,
    *,
    session: ConversationSession,
    proof: StoredPrefixProof,
    runs: Sequence[AnyRunRecord],
    checkpoint: dict[str, Any],
) -> bool:
    """Add a checkpoint to one unchanged, unfolded answer, without replacing its provenance or touching the session row."""
    session_id, scope, names = session.session_id, owner_scope(session), storage.names
    if proof.tail is None or not runs or [run.run_id for run in runs] != [run.run_id for run in proof.covered]:
        return False
    answer = runs[-1].messages[-1] if runs[-1].messages else None
    if answer is None or answer.role != "assistant" or answer.from_history or not answer.id:
        return False

    def write(connection: Connection) -> bool:
        validated = _validate_prefix_proof(connection, names, session_id=session_id, scope_key=scope.key, proof=proof)
        if validated is None:
            return False
        latest_row, through, _ = validated
        visible_ids = [
            row[0]
            for row in connection.execute(
                f"SELECT run_id FROM {relation(connection, names.log_runs)} "  # noqa: S608
                "WHERE session_id = ? AND parent_run_id IS NULL AND scope_key = ? AND kind = ? "
                f"AND seq > ? AND status NOT IN ({NON_VISIBLE_RUN_STATUS_SQL}) ORDER BY seq",
                (session_id, scope.key, scope.kind, through),
            )
        ]
        if visible_ids != [run.run_id for run in proof.covered]:
            return False
        summary = replayed_summary_text(latest_row.summary) if latest_row is not None else None
        if replay_basis(summary, runs) != checkpoint["basis"]:
            return False
        return save_native_after_checkpoint(connection, names, session_id, runs[-1].run_id, answer.id, checkpoint)

    return storage.write_transaction(session_id, write, session=session)


def append_summary(
    storage: ConversationStore,
    *,
    session_id: str,
    scope_key: str,
    proof: StoredPrefixProof,
    summary: str,
    fold: Fold | None = None,
    session: ConversationSession | None = None,
    initial_session: ConversationSession | None = None,
    checkpoint_for: tuple[str, str | None] | None = None,
    checkpoint_allowed: Callable[[], bool] | None = None,
) -> int | None:
    """Append a summary unless its proof or fence failed; raise if a pause or reload blocks a historical checkpoint."""
    names = storage.names

    fence_run = (fold.run.run_id, fold.run.parent_run_id) if fold is not None else checkpoint_for

    def write(connection: Connection) -> tuple[int | None, bool]:
        if fence_run is not None and is_removed(connection, names, session_id, *fence_run):
            return None, False
        validated = _validate_prefix_proof(connection, names, session_id=session_id, scope_key=scope_key, proof=proof)
        if validated is None:
            return None, False
        _, through, run_metadata = validated
        empty = [] if isinstance(connection, PostgresSession) else None
        provenance = (None, empty, empty)
        if fold is not None:
            live = fold.run.metadata
            # The running run's events count even when it later ends paused, cancelled, or failed.
            run_metadata.append(live)
            provenance = (
                fold.run.run_id,
                array(connection, sorted(source_event_ids(live))),
                array(connection, sorted(seen_event_ids(live))),
            )
        # The summary row references the session row, which a first turn's fold may be the first to need.
        created = initial_session is not None and ensure_session_row(connection, names, initial_session) is not None
        column, value = stamp(connection)
        event_ids, seen = summary_event_sets(run_metadata)
        # Recheck live config after the storage queue and transaction lock, without masking a stale proof.
        if checkpoint_for is not None and (
            _has_paused_run(connection, names, session_id)
            or (checkpoint_allowed is not None and not checkpoint_allowed())
        ):
            raise HistoricalCheckpointBlockedError
        inserted = connection.execute(
            f"INSERT INTO {table(connection, names.log_summaries)} ({column}session_id, scope_key, through, summary, "  # noqa: S608
            "event_ids, seen_event_ids, created_at, fold_run_id, fold_event_ids, fold_seen_event_ids) "
            f"VALUES ({value}?, ?, ?, ?, ?, ?, ?, ?, ?, ?) RETURNING id",
            (
                session_id,
                scope_key,
                # With nothing covered, the row sorts where the latest one does.
                max((run.seq for run in proof.covered), default=through),
                summary,
                array(connection, sorted(event_ids)),
                array(connection, sorted(seen)),
                int(time()),
                *provenance,
            ),
        ).fetchone()
        assert inserted is not None
        (row_id,) = inserted
        if fold is not None:
            store_fold(connection, names, session_id, fold.run, fold.messages, fold.member_run_ids, row_id)
        return row_id, created

    if initial_session is not None and initial_session.session_id != session_id:
        msg = "Summary owner must be in the same session"
        raise ValueError(msg)
    row_id, created = storage.write_transaction(session_id, write, session=session)
    if created and initial_session is not None:
        report_created_row(initial_session)
    return row_id


def has_folded_wake(storage: ConversationStore, *, session_id: str, scope_key: str, event_ids: Collection[str]) -> bool:
    """Return whether a scope's fold took a wake for these sources, possibly in an earlier attempt."""
    if not event_ids:
        return False
    names = storage.names
    with storage.transaction(write=False) as connection:
        pg = isinstance(connection, PostgresSession)
        wake = "m.is_wake" if pg else "json_extract(m.data, '$.provider_data.mindroom_runtime_event') = 'wake'"
        overlap = (
            "s.fold_event_ids && ?::text[]"
            if pg
            else "EXISTS (SELECT 1 FROM json_each(s.fold_event_ids) WHERE value IN (SELECT value FROM json_each(?)))"
        )
        row = connection.execute(
            f"SELECT 1 FROM {relation(connection, names.log_summaries)} AS s "  # noqa: S608
            f"JOIN {relation(connection, names.log_messages)} AS m ON m.run_id = s.fold_run_id AND m.folded_by = s.id "
            "WHERE s.session_id = ? AND s.scope_key = ? "
            f"AND {wake} AND {overlap} LIMIT 1",
            (session_id, scope_key, array(connection, sorted(event_ids))),
        ).fetchone()
    return row is not None


def folded_tool_call_ids(storage: ConversationStore, *, session_id: str, run_id: str) -> set[str]:
    """Return the tool calls the mid-turn folds of ``run_id`` summarized, from the rows they flagged.

    They are the calls and results of the run's folded messages and the calls of its folded member runs, since the
    whole delegation folds with each member run that ended before the fold.
    """
    names = storage.names
    with storage.transaction(write=False) as connection:
        runs = relation(connection, names.log_runs)
        messages = connection.execute(
            f"SELECT data FROM {relation(connection, names.log_messages)} WHERE folded_by IS NOT NULL AND run_id = "  # noqa: S608
            f"(SELECT run_id FROM {runs} WHERE session_id = ? AND run_id = ?)",
            (session_id, run_id),
        ).fetchall()
        member_tools = connection.execute(
            f"SELECT tool.data FROM {relation(connection, names.log_tools)} AS tool JOIN {runs} AS run "  # noqa: S608
            "ON run.run_id = tool.run_id "
            "WHERE run.session_id = ? AND run.parent_run_id = ? AND run.folded_by IS NOT NULL",
            (session_id, run_id),
        ).fetchall()
    return summarized_tool_call_ids(
        [json.loads(data) for (data,) in messages],
        [json.loads(data) for (data,) in member_tools],
    )


def summarized_tool_call_ids(
    messages: Iterable[Mapping[str, Any]],
    member_tools: Iterable[Mapping[str, Any]],
) -> set[str]:
    """Return the tool calls a fold summarized, from the stored dicts of its messages and its members' tool executions.

    They are the messages' calls and results and the members' calls. The turn recorder reads a live fold through it
    and ``folded_tool_call_ids`` the rows folds flagged, so an interrupted record leaves out the same calls either way.
    """
    call_ids = {call.get("id") for message in messages for call in message.get("tool_calls") or []}
    call_ids |= {message.get("tool_call_id") for message in messages}
    call_ids |= {tool.get("tool_call_id") for tool in member_tools}
    return {call_id for call_id in call_ids if isinstance(call_id, str)}


def history_event_ids(
    storage: ConversationStore,
    *,
    session_id: str,
    scope_key: str,
    kind: Literal["seen", "all"],
) -> set[str]:
    """Return the event ids the scope's summary rows after its latest barrier fold, as seen or as redaction matches them."""
    column = "seen_event_ids" if kind == "seen" else "event_ids"
    with storage.transaction(write=False) as connection:
        summaries = relation(connection, storage.names.log_summaries)
        expand = (
            f"unnest(row.{column}) AS events(value)"
            if isinstance(connection, PostgresSession)
            else f"json_each(row.{column})"
        )
        rows = connection.execute(
            f"SELECT value FROM {summaries} AS row, {expand} "  # noqa: S608
            "WHERE row.session_id = ? AND row.scope_key = ? AND row.id > COALESCE("
            f"(SELECT MAX(id) FROM {summaries} WHERE session_id = ? AND scope_key = ? AND summary IS NULL), 0)",
            (session_id, scope_key, session_id, scope_key),
        ).fetchall()
    return {row[0] for row in rows}


def redaction_candidates(storage: ConversationStore, *, session_id: str) -> set[str]:
    """Read the events a redaction could cut at without loading any runs' messages."""
    names = storage.names
    with storage.transaction(write=False) as connection:
        scope = database_owner(connection, names)
        return read_redaction_basis(connection, names, session_id=session_id, scope_key=scope.key).candidates()


def cut_at_event(
    storage: ConversationStore,
    *,
    session_id: str,
    scope_key: str,
    event_id: str,
    match: Literal["answered", "any"],
    session: ConversationSession | None = None,
    keeping: Collection[str] = (),
) -> bool:
    """Delete the earliest element of the scope's log that holds ``event_id`` and everything after it.

    An edit matches what a run answered; a redaction (``"any"``) also what it read or wrote. A top-level run holds the
    event through its stored metadata unless the latest barrier retired it, and a fold's row through its provenance, so
    the fold's summary is cut even once its run's row is gone. Returns whether any element held the event.
    ``session``, when given, is the loaded session whose log is cut, named by ``session_id``; it then holds the runs
    and summary a load returns. No cut starts at an element that read every event of ``keeping``, when it names any.
    """
    names = storage.names

    def write(connection: Connection) -> bool:
        basis = read_redaction_basis(
            connection,
            names,
            session_id=session_id,
            scope_key=scope_key,
            event_filter=(event_id, match),
        )
        holders = [holder for holder in basis.holders if not (keeping and holder[2].issuperset(keeping))]
        holder = first_holder(holders, {event_id}, match)
        if holder is None:
            return False
        _cut(connection, names, session_id, basis.rows, basis.runs, holder)
        return True

    return storage.write_transaction(session_id, write, session=session)


# LEGACY_COMPAT: Content-free summaries of history compacted before the archive existed.
# Legacy format: A ``legacy`` summary row at ``through = 0`` that a conversion adopted from a scope whose runs the
# destructive compactor deleted, leaving only ``session.summary`` and the seen ids it may contain (see
# ``session_storage/legacy_compaction_state.py`` for provenance and the one-time migration).
# Last legacy release: v2026.9.314; replacement: v2026.9.315 kept compacted runs (now summary rows).
# Handling: ``legacy_event_ids`` reports what such a summary may contain while it is in force (it has
# text and no barrier follows it); ``cut_at_legacy_row`` removes it with every run and later row, since
# it cannot be split by run; ``retire`` appends a barrier that stops every summary of the scope from
# replaying or counting while runs stay stored, as ``history/storage.py`` decides for redactions.
# Coverage: tests/test_summary_rows.py::test_legacy_event_ids_report_a_legacy_summary_while_it_is_in_force,
# tests/test_summary_rows.py::test_cutting_at_the_legacy_row_removes_the_whole_scope, and
# tests/test_summary_rows.py::test_a_retired_legacy_summary_stays_retired_after_a_later_cut.
def legacy_event_ids(storage: ConversationStore, *, session_id: str, scope_key: str) -> frozenset[str] | None:
    """Return the event ids a legacy summary in force may contain, or ``None`` when none is in force."""
    with storage.transaction(write=False) as connection:
        in_force = _legacy_in_force(summary_rows(connection, storage.names, session_id=session_id, scope_key=scope_key))
    return frozenset().union(*(row.event_ids for row in in_force)) if in_force else None


def cut_at_legacy_row(storage: ConversationStore, *, session: ConversationSession, scope_key: str) -> None:
    """Delete the legacy summary in force and everything after it: every run and later row of the scope.

    ``session`` is the loaded session whose log is cut; it then holds the runs and summary a load returns.
    """
    session_id, names = session.session_id, storage.names

    def write(connection: Connection) -> None:
        rows = summary_rows(connection, names, session_id=session_id, scope_key=scope_key)
        if legacy := _legacy_in_force(rows):
            _cut(
                connection,
                names,
                session_id,
                rows,
                scope_runs(connection, names, session_id, scope_key),
                legacy[0].key,
            )

    storage.write_transaction(session_id, write, session=session)


def _legacy_in_force(rows: Sequence[SummaryRow]) -> list[SummaryRow]:
    """Return the legacy summary rows after the scope's latest barrier, each of which has text."""
    _, barrier_id = barrier_key(rows)
    return [row for row in rows if row.id > barrier_id and row.legacy]


def retire(storage: ConversationStore, *, session: ConversationSession, scope_key: str) -> None:
    """Stop every summary of the scope from replaying or counting as seen, keeping the runs stored.

    A run that folded mid-turn goes with its member runs, since its stored part would replay without what it built
    on. ``session`` is the loaded session whose summaries retire; it then holds the runs and summary a load returns.
    """
    session_id, names = session.session_id, storage.names

    def write(connection: Connection) -> None:
        rows = summary_rows(connection, names, session_id=session_id, scope_key=scope_key)
        column, value = stamp(connection)
        connection.execute(
            f"INSERT INTO {table(connection, names.log_summaries)} ({column}session_id, scope_key, through, created_at) "  # noqa: S608
            f"VALUES ({value}?, ?, ?, ?)",
            (session_id, scope_key, rows[-1].through if rows else 0, int(time())),
        )
        _remove_runs(connection, names, session_id, {row.fold_run_id for row in rows if row.fold_run_id is not None})

    storage.write_transaction(session_id, write, session=session)


def _cut(
    connection: Connection,
    names: TableNames,
    session_id: str,
    rows: Sequence[SummaryRow],
    runs: Sequence[tuple[str, int]],
    cut: LogKey,
) -> None:
    """Delete every top-level run and non-barrier row at or after ``cut``, with member runs, and record the removed runs.

    ``runs`` are the scope's top-level runs as read in the caller's transaction. A run goes whole (``expand_cut``). Every
    deleted run and the running run of every deleted fold row count as removed, which also fences a running run whose
    row is gone; such a run's member rows go too, as a member saved after its team run's row went may hold one.
    """
    expanded = expand_cut(rows, runs, cut)
    _remove_runs(connection, names, session_id, expanded.owners)
    if expanded.rows:
        selected = matching(connection, "id", sql_type="bigint")
        connection.execute(
            f"DELETE FROM {table(connection, names.log_summaries)} WHERE {store_scope(connection)}{selected}",  # noqa: S608
            (array(connection, [row.id for row in expanded.rows]),),
        )


def _remove_runs(connection: Connection, names: TableNames, session_id: str, run_ids: set[str]) -> None:
    """Delete runs ``run_ids`` with their member runs, and record them and every run deleted as removed.

    A run without a row is recorded too, so neither it nor a member of it writes again.
    """
    if not run_ids:
        return
    deleted = delete_runs_in_transaction(connection, names, run_ids, session_id=session_id)
    values = array(connection, sorted(run_ids | deleted))
    target = table(connection, names.log_removed)
    if isinstance(connection, PostgresSession):
        connection.execute(
            f"INSERT INTO {target} (store_id, run_id, session_id) "  # noqa: S608
            "SELECT ?, value, ? FROM unnest(?::text[]) AS ids(value) ON CONFLICT DO NOTHING",
            (connection.store_id, session_id, values),
        )
    else:
        connection.execute(
            f"INSERT OR IGNORE INTO {target} (run_id, session_id) SELECT value, ? FROM json_each(?)",  # noqa: S608
            (session_id, values),
        )
