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

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass, field
from time import time
from typing import TYPE_CHECKING, Any, Literal

from mindroom.history.run_visibility import replays_in_scope
from mindroom.history.types import (
    HistoryScopeState,
    history_scope_state_from_metadata,
    owner_scope,
    replayed_summary_text,
)
from mindroom.llm.messages import Message
from mindroom.llm.runs import RunStatus
from mindroom.native_compaction import AFTER_CHECKPOINT_KEY, replay_basis
from mindroom.session_storage.schema import NON_VISIBLE_RUN_STATUS_SQL, NON_VISIBLE_RUN_STATUS_VALUES, quote_identifier
from mindroom.session_storage.store import (
    decoded_mapping,
    delete_runs_in_transaction,
    ensure_session_row,
    is_removed,
    report_created_row,
    seen_event_ids,
    source_event_ids,
    store_fold,
    summary_event_sets,
)

if TYPE_CHECKING:
    import sqlite3
    from collections.abc import Collection, Iterable, Mapping, Sequence

    from mindroom.llm.runs import AnyRunRecord
    from mindroom.session_storage.schema import TableNames
    from mindroom.session_storage.store import ConversationStore
    from mindroom.session_storage.types import ConversationSession

type _Key = tuple[int, int]
# An element of a scope's log a cut can start at, with the event ids it answered and read.
type _Holder = tuple[_Key, frozenset[str], frozenset[str]]


@dataclass(frozen=True, slots=True)
class _SummaryRow:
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
    def key(self) -> _Key:
        """Where the row sorts among its scope's runs, each of which sorts at ``(seq, 0)``."""
        return (self.through, self.id)


@dataclass(frozen=True, slots=True)
class CoveredRun:
    """A run a summary read before its summary call, as it was stored then."""

    run_id: str
    seq: int
    status: str
    # Digest of the run's unfolded log_messages rows at snapshot time; catches in-place interrupted rewrites.
    messages_digest: bytes | None = field(default=None, compare=False)

    @property
    def visible(self) -> bool:
        """Whether the run replays as model history, so a summary may fold it."""
        return self.status not in NON_VISIBLE_RUN_STATUS_VALUES


@dataclass(frozen=True, slots=True)
class StoredPrefixProof:
    """Atomic snapshot proof of a scope's stored prefix, validated inside the publishing write transaction."""

    based_on: int | None
    covered: tuple[CoveredRun, ...]
    tail: tuple[int, str, str] | None = None
    expected_scope_state: HistoryScopeState | None = None
    reject_paused: bool = False

    @property
    def tail_seq(self) -> int | None:
        """Return the top-level tail sequence pinned by this proof, if any."""
        return self.tail[0] if self.tail is not None else None

    def subset(self, included_run_ids: Collection[str]) -> StoredPrefixProof:
        """Return a proof covering only ``included_run_ids`` while preserving row and tail guards."""
        return StoredPrefixProof(
            based_on=self.based_on,
            covered=tuple(run for run in self.covered if run.run_id in included_run_ids),
            tail=self.tail,
            expected_scope_state=self.expected_scope_state,
            reject_paused=self.reject_paused,
        )


@dataclass(frozen=True, slots=True)
class _PrefixSnapshot:
    """One-transaction read of a scope's latest summary, visible runs, pruned tool outputs, and prefix proof."""

    proof: StoredPrefixProof
    summary: str | None
    runs: tuple[AnyRunRecord, ...]
    pruned_tool_outputs: dict[str, int]


@dataclass(frozen=True, slots=True)
class _ValidatedPrefix:
    """Store-side state confirmed by ``_validate_prefix_proof`` inside one write transaction."""

    latest_row: _SummaryRow | None
    through: int
    run_metadata: list[dict[str, Any] | None]


@dataclass(frozen=True, slots=True)
class Fold:
    """What a mid-turn fold took: the live running record, the exchanges it summarized, and its ended member runs."""

    run: AnyRunRecord
    messages: tuple[Message, ...]
    member_run_ids: frozenset[str]


def latest_row(storage: ConversationStore, *, session_id: str, scope_key: str) -> _SummaryRow | None:
    """Return the scope's latest summary row, whose text replays."""
    with storage.transaction(write=False) as connection:
        rows = _rows(connection, storage.names, session_id=session_id, scope_key=scope_key, latest_only=True)
    return rows[-1] if rows else None


def _run_message_rows(
    connection: sqlite3.Connection,
    names: TableNames,
    run_ids: Sequence[str],
) -> dict[str, list[tuple[int, str, str]]]:
    """Return each run's unfolded ``(ord, message_id, data)`` rows in ``ord`` order."""
    if not run_ids:
        return {}
    by_run: defaultdict[str, list[tuple[int, str, str]]] = defaultdict(list)
    for run_id, order, message_id, data in connection.execute(
        f"SELECT run_id, ord, message_id, data FROM {quote_identifier(names.log_messages)} "  # noqa: S608
        "WHERE folded_by IS NULL AND run_id IN (SELECT value FROM json_each(?)) ORDER BY run_id, ord",
        (json.dumps(list(run_ids)),),
    ):
        by_run[run_id].append((order, message_id, data))
    return dict(by_run)


def _digest_message_rows(rows: Sequence[tuple[int, str, str]]) -> bytes:
    """Hash unfolded message rows with length-prefixed framing to detect any in-place rewrite."""
    hasher = hashlib.blake2b(digest_size=16)
    for order, message_id, data in rows:
        hasher.update(f"{order}:{len(message_id)}:{message_id}:{len(data)}:".encode())
        hasher.update(data.encode())
    return hasher.digest()


def _covered_runs_with_rows(
    connection: sqlite3.Connection,
    names: TableNames,
    *,
    session_id: str,
    run_ids: Sequence[str],
) -> tuple[list[CoveredRun], dict[str, list[tuple[int, str, str]]]]:
    if not run_ids:
        return [], {}
    rows = connection.execute(
        f"SELECT run_id, seq, status FROM {quote_identifier(names.log_runs)} "  # noqa: S608
        "WHERE session_id = ? AND run_id IN (SELECT value FROM json_each(?)) ORDER BY seq",
        (session_id, json.dumps(list(run_ids))),
    ).fetchall()
    found_ids = [run_id for run_id, _, _ in rows]
    message_rows = _run_message_rows(connection, names, found_ids)
    covered = [
        CoveredRun(
            run_id=run_id,
            seq=seq,
            status=status,
            messages_digest=_digest_message_rows(message_rows.get(run_id, ())),
        )
        for run_id, seq, status in rows
    ]
    return covered, message_rows


def _stored_messages_match(expected: AnyRunRecord, rows: Sequence[tuple[int, str, str]]) -> bool:
    paused = expected.status is RunStatus.paused
    expected_messages = [
        message for message in expected.messages if not message.from_history and (paused or message.role != "system")
    ]
    if len(expected_messages) != len(rows):
        return False
    for current, (_, _, data) in zip(expected_messages, rows, strict=True):
        stored = Message.from_dict(json.loads(data))
        if current != stored and Message.from_dict(current.to_dict()) != stored:
            return False
    return True


def _has_paused_run(connection: sqlite3.Connection, names: TableNames, session_id: str) -> bool:
    return (
        connection.execute(
            f"SELECT 1 FROM {quote_identifier(names.log_runs)} WHERE session_id = ? AND status = ? LIMIT 1",  # noqa: S608
            (session_id, RunStatus.paused.value),
        ).fetchone()
        is not None
    )


def _latest_top_level_run(
    connection: sqlite3.Connection,
    names: TableNames,
    session_id: str,
) -> tuple[int, str, str] | None:
    return connection.execute(
        f"SELECT seq, run_id, status FROM {quote_identifier(names.log_runs)} "  # noqa: S608
        "WHERE session_id = ? AND parent_run_id IS NULL ORDER BY seq DESC LIMIT 1",
        (session_id,),
    ).fetchone()


def _stored_scope_state(
    connection: sqlite3.Connection,
    names: TableNames,
    session_id: str,
) -> HistoryScopeState | None:
    session_row = connection.execute(
        f"SELECT metadata FROM {quote_identifier(names.sessions)} WHERE session_id = ?",  # noqa: S608
        (session_id,),
    ).fetchone()
    return history_scope_state_from_metadata(decoded_mapping(session_row[0])) if session_row is not None else None


def _read_tail_guard(
    connection: sqlite3.Connection,
    names: TableNames,
    session: ConversationSession,
) -> tuple[tuple[int, str, str], HistoryScopeState] | None:
    expected_tail = next((run for run in reversed(session.runs) if run.parent_run_id is None), None)
    if expected_tail is None:
        return None
    stored_tail = _latest_top_level_run(connection, names, session.session_id)
    if (
        stored_tail is None
        or stored_tail[1:] != (expected_tail.run_id, expected_tail.status.value)
        or _has_paused_run(connection, names, session.session_id)
    ):
        return None
    expected_scope_state = history_scope_state_from_metadata(session.metadata)
    if _stored_scope_state(connection, names, session.session_id) != expected_scope_state:
        return None
    return stored_tail, expected_scope_state


def _tail_guard_matches(
    connection: sqlite3.Connection,
    names: TableNames,
    session_id: str,
    proof: StoredPrefixProof,
) -> bool:
    if proof.tail is not None and _latest_top_level_run(connection, names, session_id) != proof.tail:
        return False
    if proof.reject_paused and _has_paused_run(connection, names, session_id):
        return False
    return (
        proof.expected_scope_state is None
        or _stored_scope_state(connection, names, session_id) == proof.expected_scope_state
    )


def _loaded_runs_match_stored(
    covered: Sequence[CoveredRun],
    expected_by_id: Mapping[str, AnyRunRecord],
    message_rows: Mapping[str, Sequence[tuple[int, str, str]]],
) -> bool:
    for run in covered:
        expected = expected_by_id.get(run.run_id)
        if expected is not None and (
            expected.status.value != run.status
            or not _stored_messages_match(expected, message_rows.get(run.run_id, ()))
        ):
            return False
    return True


def read_prefix_proof(
    storage: ConversationStore,
    *,
    session: ConversationSession,
    run_ids: Sequence[str],
    previous_summary: str | None,
    require_unmodified_tail: bool = False,
) -> StoredPrefixProof | None:
    """Capture a stored-prefix proof for ``run_ids`` in one transaction, verifying against loaded ``session`` runs."""
    session_id, scope, names = session.session_id, owner_scope(session), storage.names
    expected_by_id = {run.run_id: run for run in session.runs}
    with storage.transaction(write=False) as connection:
        latest = _rows(connection, names, session_id=session_id, scope_key=scope.key, latest_only=True)
        based_on = latest[-1].id if latest else None
        latest_summary = replayed_summary_text(latest[-1].summary) if latest else None
        covered, message_rows = _covered_runs_with_rows(connection, names, session_id=session_id, run_ids=run_ids)
        if (
            latest_summary != previous_summary
            or {run.run_id for run in covered if run.visible} != set(run_ids)
            or not _loaded_runs_match_stored(covered, expected_by_id, message_rows)
        ):
            return None
        tail: tuple[int, str, str] | None = None
        expected_scope_state: HistoryScopeState | None = None
        if require_unmodified_tail:
            tail_guard = _read_tail_guard(connection, names, session)
            if tail_guard is None:
                return None
            tail, expected_scope_state = tail_guard
    return StoredPrefixProof(
        based_on=based_on,
        covered=tuple(covered),
        tail=tail,
        expected_scope_state=expected_scope_state,
        reject_paused=require_unmodified_tail,
    )


def read_prefix_snapshot(storage: ConversationStore, *, session: ConversationSession) -> _PrefixSnapshot | None:
    """Atomically load the latest summary, visible stored runs, pruned tool outputs, and prefix proof."""
    session_id, scope, names = session.session_id, owner_scope(session), storage.names
    with storage.transaction(write=False) as connection:
        latest = _rows(connection, names, session_id=session_id, scope_key=scope.key, latest_only=True)
        based_on = latest[-1].id if latest else None
        latest_summary = replayed_summary_text(latest[-1].summary) if latest else None
        loaded = storage.read_log(connection, session_id)
        runs = tuple(run for run in (loaded.runs if loaded is not None else ()) if replays_in_scope(run, scope))
        run_ids = [run.run_id for run in runs]
        covered, _ = _covered_runs_with_rows(connection, names, session_id=session_id, run_ids=run_ids)
        if {run.run_id for run in covered if run.visible} != set(run_ids):
            return None
        pruned_tool_outputs = (
            history_scope_state_from_metadata(decoded_mapping(loaded.row[1])).pruned_tool_output_map()
            if loaded is not None
            else {}
        )
    return _PrefixSnapshot(
        proof=StoredPrefixProof(based_on=based_on, covered=tuple(covered)),
        summary=latest_summary,
        runs=runs,
        pruned_tool_outputs=pruned_tool_outputs,
    )


def _digests_match_stored(
    connection: sqlite3.Connection,
    names: TableNames,
    covered: Sequence[CoveredRun],
) -> bool:
    digest_ids = [run.run_id for run in covered if run.messages_digest is not None]
    if not digest_ids:
        return True
    # IDs and seq alone cannot detect save_interrupted_record replacing messages in place.
    message_rows = _run_message_rows(connection, names, digest_ids)
    return all(
        _digest_message_rows(message_rows.get(run.run_id, ())) == run.messages_digest
        for run in covered
        if run.messages_digest is not None
    )


def _validate_prefix_proof(
    connection: sqlite3.Connection,
    names: TableNames,
    *,
    session_id: str,
    scope_key: str,
    proof: StoredPrefixProof,
) -> _ValidatedPrefix | None:
    """Validate ``proof`` inside a write transaction; return confirmed row state or None when stale."""
    if not _tail_guard_matches(connection, names, session_id, proof):
        return None
    latest = _rows(connection, names, session_id=session_id, scope_key=scope_key, latest_only=True)
    latest_row = latest[-1] if latest else None
    through = latest_row.through if latest_row is not None else 0
    # A row never sorts behind the latest one: that would return what it folded to replay.
    if (latest_row.id if latest_row is not None else None) != proof.based_on or any(
        run.seq <= through for run in proof.covered
    ):
        return None
    if not proof.covered:
        return _ValidatedPrefix(latest_row=latest_row, through=through, run_metadata=[])
    run_ids = [run.run_id for run in proof.covered]
    stored = connection.execute(
        f"SELECT run_id, seq, status, metadata FROM {quote_identifier(names.log_runs)} "  # noqa: S608
        "WHERE session_id = ? AND run_id IN (SELECT value FROM json_each(?))",
        (session_id, json.dumps(run_ids)),
    ).fetchall()
    current = {run_id: (seq, status) for run_id, seq, status, _ in stored}
    if any(current.get(run.run_id) != (run.seq, run.status) for run in proof.covered) or not _digests_match_stored(
        connection,
        names,
        proof.covered,
    ):
        return None
    return _ValidatedPrefix(
        latest_row=latest_row,
        through=through,
        run_metadata=[decoded_mapping(metadata) for *_, metadata in stored],
    )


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
    with storage.log_transaction(session_id, session=session) as connection:
        validated = _validate_prefix_proof(
            connection,
            names,
            session_id=session_id,
            scope_key=scope.key,
            proof=proof,
        )
        if validated is None:
            return False
        visible_ids = [
            row[0]
            for row in connection.execute(
                f"SELECT run_id FROM {quote_identifier(names.log_runs)} "  # noqa: S608
                "WHERE session_id = ? AND parent_run_id IS NULL AND scope_key = ? AND kind = ? "
                f"AND seq > ? AND status NOT IN ({NON_VISIBLE_RUN_STATUS_SQL}) ORDER BY seq",
                (session_id, scope.key, scope.kind, validated.through),
            )
        ]
        if visible_ids != [run.run_id for run in proof.covered]:
            return False
        summary = replayed_summary_text(validated.latest_row.summary) if validated.latest_row is not None else None
        if replay_basis(summary, runs) != checkpoint["basis"]:
            return False
        table = quote_identifier(names.log_messages)
        return bool(
            connection.execute(
                f"UPDATE {table} SET data = json_set(data, ?, json(?)) "  # noqa: S608
                "WHERE run_id = ? AND message_id = ? AND folded_by IS NULL "
                "AND json_extract(data, ?) IS NOT ?",
                (
                    f"$.provider_data.{AFTER_CHECKPOINT_KEY}",
                    json.dumps(checkpoint),
                    runs[-1].run_id,
                    answer.id,
                    f"$.provider_data.{AFTER_CHECKPOINT_KEY}.route",
                    checkpoint["route"],
                ),
            ).rowcount,
        )


def append_summary(
    storage: ConversationStore,
    *,
    session_id: str,
    scope_key: str,
    based_on: int | None = None,
    covered: Sequence[CoveredRun] = (),
    summary: str,
    proof: StoredPrefixProof | None = None,
    fold: Fold | None = None,
    session: ConversationSession | None = None,
    initial_session: ConversationSession | None = None,
) -> int | None:
    """Append one summary row after the newest covered run, unless its input went stale; return its id.

    The input is stale when ``proof`` (or ``based_on`` / ``covered``) no longer matches the stored log: the scope's
    latest row changed, a covered run sorts at or behind that row, a covered run is gone or has another ``seq``,
    status, or unfolded message content than was read, an idle-tail guard no longer holds, or a cut removed the
    fold's running run or its team run. The row's event sets come from the covered runs as they are stored now, so
    metadata linked during the summary call counts, and for a fold also from the running run's live metadata, which
    the row keeps as its provenance. A fold then stores what it took out of its run (``store_fold``).
    ``initial_session``, when given, is the empty session row the append creates first when no write has yet, as a
    first turn's fold needs when its summary call reported no usage. ``session``, when given, then holds the runs and
    summary a load returns.
    """
    created, names = None, storage.names
    effective_proof = proof if proof is not None else StoredPrefixProof(based_on=based_on, covered=tuple(covered))
    with storage.log_transaction(session_id, session=session) as connection:
        validated = _validate_prefix_proof(
            connection,
            names,
            session_id=session_id,
            scope_key=scope_key,
            proof=effective_proof,
        )
        if validated is None:
            return None
        run_metadata = list(validated.run_metadata)
        provenance: tuple[str | None, ...] = (None, None, None)
        if fold is not None:
            if is_removed(connection, names, session_id, fold.run.run_id, fold.run.parent_run_id):
                return None
            live = fold.run.metadata
            # The running run's events count even when it later ends paused, cancelled, or failed.
            run_metadata.append(live)
            provenance = (fold.run.run_id, _encoded(source_event_ids(live)), _encoded(seen_event_ids(live)))
        # The summary row references the session row, which a first turn's fold may be the first to need.
        if initial_session is not None and ensure_session_row(connection, names, initial_session) is not None:
            created = initial_session
        event_ids, seen = summary_event_sets(run_metadata)
        (row_id,) = connection.execute(
            f"INSERT INTO {quote_identifier(names.log_summaries)} (session_id, scope_key, through, summary, "  # noqa: S608
            "event_ids, seen_event_ids, created_at, fold_run_id, fold_event_ids, fold_seen_event_ids) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) RETURNING id",
            (
                session_id,
                scope_key,
                # With nothing covered, the row sorts where the latest one does.
                max((run.seq for run in effective_proof.covered), default=validated.through),
                summary,
                _encoded(event_ids),
                _encoded(seen),
                int(time()),
                *provenance,
            ),
        ).fetchone()
        if fold is not None:
            store_fold(connection, names, session_id, fold.run, fold.messages, fold.member_run_ids, row_id)
    if created is not None:
        report_created_row(created)
    return row_id


def has_folded_wake(storage: ConversationStore, *, session_id: str, scope_key: str, event_ids: Collection[str]) -> bool:
    """Return whether a scope's fold took a wake for these sources, possibly in an earlier attempt."""
    if not event_ids:
        return False
    names = storage.names
    with storage.transaction(write=False) as connection:
        row = connection.execute(
            f"SELECT 1 FROM {quote_identifier(names.log_summaries)} AS s "  # noqa: S608
            f"JOIN {quote_identifier(names.log_messages)} AS m ON m.run_id = s.fold_run_id AND m.folded_by = s.id "
            "WHERE s.session_id = ? AND s.scope_key = ? "
            "AND json_extract(m.data, '$.provider_data.mindroom_runtime_event') = 'wake' "
            "AND EXISTS (SELECT 1 FROM json_each(s.fold_event_ids) WHERE value IN (SELECT value FROM json_each(?))) "
            "LIMIT 1",
            (session_id, scope_key, json.dumps(sorted(event_ids))),
        ).fetchone()
    return row is not None


def folded_tool_call_ids(storage: ConversationStore, *, session_id: str, run_id: str) -> set[str]:
    """Return the tool calls the mid-turn folds of ``run_id`` summarized, from the rows they flagged.

    They are the calls and results of the run's folded messages and the calls of its folded member runs, since the
    whole delegation folds with each member run that ended before the fold.
    """
    names = storage.names
    runs = quote_identifier(names.log_runs)
    with storage.transaction(write=False) as connection:
        messages = connection.execute(
            f"SELECT data FROM {quote_identifier(names.log_messages)} WHERE folded_by IS NOT NULL AND run_id = "  # noqa: S608
            f"(SELECT run_id FROM {runs} WHERE session_id = ? AND run_id = ?)",
            (session_id, run_id),
        ).fetchall()
        member_tools = connection.execute(
            f"SELECT tool.data FROM {quote_identifier(names.log_tools)} AS tool JOIN {runs} AS run "  # noqa: S608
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
    summaries = quote_identifier(storage.names.log_summaries)
    with storage.transaction(write=False) as connection:
        rows = connection.execute(
            f"SELECT value FROM {summaries} AS row, json_each(row.{column}) "  # noqa: S608
            "WHERE row.session_id = ? AND row.scope_key = ? AND row.id > COALESCE("
            f"(SELECT MAX(id) FROM {summaries} WHERE session_id = ? AND scope_key = ? AND summary IS NULL), 0)",
            (session_id, scope_key, session_id, scope_key),
        ).fetchall()
    return {row[0] for row in rows}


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
    with storage.log_transaction(session_id, session=session) as connection:
        basis = read_redaction_basis(connection, names, session_id=session_id, scope_key=scope_key)
        holders = [holder for holder in basis.holders if not (keeping and holder[2].issuperset(keeping))]
        holder = _first_holder(holders, {event_id}, match)
        if holder is None:
            return False
        _cut(connection, names, session_id, basis.rows, basis.runs, holder)
    return True


@dataclass(frozen=True, slots=True)
class RedactionBasis:
    """What a redaction cut of one scope's log is decided from, read in one transaction.

    A reader that asks the journal which events were redacted between reading this and deciding keeps deciding from
    this snapshot, so a cut that removed the history meanwhile cannot hide the turns it removed.
    """

    rows: tuple[_SummaryRow, ...]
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
        holder = _first_holder(self.holders, event_ids, "any")
        if holder is None:
            return None
        through, row_id = _expanded(self.rows, self.runs, holder).start
        return through + 1 if row_id else through


def read_redaction_basis(
    connection: sqlite3.Connection,
    names: TableNames,
    *,
    session_id: str,
    scope_key: str,
) -> RedactionBasis:
    """Read what a redaction cut of the scope's log is decided from, in the caller's transaction."""
    rows = _rows(connection, names, session_id=session_id, scope_key=scope_key)
    return RedactionBasis(
        rows=tuple(rows),
        holders=tuple(_holders(connection, names, session_id, scope_key, rows)),
        runs=tuple(_scope_runs(connection, names, session_id, scope_key)),
    )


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
        in_force = _legacy_in_force(_rows(connection, storage.names, session_id=session_id, scope_key=scope_key))
    return frozenset().union(*(row.event_ids for row in in_force)) if in_force else None


def cut_at_legacy_row(storage: ConversationStore, *, session: ConversationSession, scope_key: str) -> None:
    """Delete the legacy summary in force and everything after it: every run and later row of the scope.

    ``session`` is the loaded session whose log is cut; it then holds the runs and summary a load returns.
    """
    session_id, names = session.session_id, storage.names
    with storage.log_transaction(session_id, session=session) as connection:
        rows = _rows(connection, names, session_id=session_id, scope_key=scope_key)
        if legacy := _legacy_in_force(rows):
            _cut(
                connection,
                names,
                session_id,
                rows,
                _scope_runs(connection, names, session_id, scope_key),
                legacy[0].key,
            )


def _legacy_in_force(rows: Sequence[_SummaryRow]) -> list[_SummaryRow]:
    """Return the legacy summary rows after the scope's latest barrier, each of which has text."""
    _, barrier_id = _barrier_key(rows)
    return [row for row in rows if row.id > barrier_id and row.legacy]


def retire(storage: ConversationStore, *, session: ConversationSession, scope_key: str) -> None:
    """Stop every summary of the scope from replaying or counting as seen, keeping the runs stored.

    A run that folded mid-turn goes with its member runs, since its stored part would replay without what it built
    on. ``session`` is the loaded session whose summaries retire; it then holds the runs and summary a load returns.
    """
    session_id, names = session.session_id, storage.names
    with storage.log_transaction(session_id, session=session) as connection:
        rows = _rows(connection, names, session_id=session_id, scope_key=scope_key)
        connection.execute(
            f"INSERT INTO {quote_identifier(names.log_summaries)} (session_id, scope_key, through, created_at) "  # noqa: S608
            "VALUES (?, ?, ?, ?)",
            (session_id, scope_key, rows[-1].through if rows else 0, int(time())),
        )
        _remove_runs(connection, names, session_id, {row.fold_run_id for row in rows if row.fold_run_id is not None})


def _cut(
    connection: sqlite3.Connection,
    names: TableNames,
    session_id: str,
    rows: Sequence[_SummaryRow],
    runs: Sequence[tuple[str, int]],
    cut: _Key,
) -> None:
    """Delete every top-level run and non-barrier row at or after ``cut``, with member runs, and record the removed runs.

    ``runs`` are the scope's top-level runs as read in the caller's transaction. A run goes whole (``_expanded``). Every
    deleted run and the running run of every deleted fold row count as removed, which also fences a running run whose
    row is gone; such a run's member rows go too, as a member saved after its team run's row went may hold one.
    """
    expanded = _expanded(rows, runs, cut)
    _remove_runs(connection, names, session_id, expanded.owners)
    connection.execute(
        f"DELETE FROM {quote_identifier(names.log_summaries)} "  # noqa: S608
        "WHERE id IN (SELECT value FROM json_each(?))",
        (json.dumps([row.id for row in expanded.rows]),),
    )


@dataclass(frozen=True, slots=True)
class _Expanded:
    """Where a cut starts once it takes every run whole, and the rows, top-level runs, and running runs it removes."""

    start: _Key
    rows: list[_SummaryRow]
    owners: set[str]


def _expanded(rows: Sequence[_SummaryRow], runs: Sequence[tuple[str, int]], cut: _Key) -> _Expanded:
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


def _scope_runs(
    connection: sqlite3.Connection,
    names: TableNames,
    session_id: str,
    scope_key: str,
) -> list[tuple[str, int]]:
    """Return ``(run_id, seq)`` of every top-level run of the scope."""
    return connection.execute(
        f"SELECT run_id, seq FROM {quote_identifier(names.log_runs)} "  # noqa: S608
        "WHERE session_id = ? AND parent_run_id IS NULL AND scope_key = ?",
        (session_id, scope_key),
    ).fetchall()


def _holders(
    connection: sqlite3.Connection,
    names: TableNames,
    session_id: str,
    scope_key: str,
    rows: Sequence[_SummaryRow],
) -> list[_Holder]:
    """Return each element of the scope's log a cut can start at, in log order, with what it answered and read.

    A top-level run of any status holds events through its stored metadata unless the latest barrier retired it, and
    a fold's row through its provenance, so the fold's summary is cut even once its run's row is gone.
    """
    retired_through, barrier_id = _barrier_key(rows)
    runs = connection.execute(
        f"SELECT seq, metadata FROM {quote_identifier(names.log_runs)} WHERE session_id = ? "  # noqa: S608
        "AND parent_run_id IS NULL AND scope_key = ? "
        f"AND (status IN ({NON_VISIBLE_RUN_STATUS_SQL}) OR seq > ?)",
        (session_id, scope_key, retired_through),
    ).fetchall()
    holders: list[_Holder] = [
        (row.key, row.fold_event_ids, row.fold_seen_event_ids) for row in rows if row.id > barrier_id
    ]
    for seq, raw_metadata in runs:
        metadata = decoded_mapping(raw_metadata)
        holders.append(((seq, 0), frozenset(source_event_ids(metadata)), frozenset(seen_event_ids(metadata))))
    return sorted(holders, key=lambda holder: holder[0])


def _first_holder(
    holders: Iterable[_Holder],
    event_ids: Collection[str],
    match: Literal["answered", "any"],
) -> _Key | None:
    """Return the key of the first of ``holders`` that holds any of ``event_ids``, for an edit or a redaction."""
    for key, answered, seen in holders:
        if not answered.isdisjoint(event_ids) or (match == "any" and not seen.isdisjoint(event_ids)):
            return key
    return None


def _remove_runs(connection: sqlite3.Connection, names: TableNames, session_id: str, run_ids: set[str]) -> None:
    """Delete runs ``run_ids`` with their member runs, and record them and every run deleted as removed.

    A run without a row is recorded too, so neither it nor a member of it writes again.
    """
    deleted = delete_runs_in_transaction(connection, names, run_ids, session_id=session_id)
    connection.execute(
        f"INSERT OR IGNORE INTO {quote_identifier(names.log_removed)} (run_id, session_id) "  # noqa: S608
        "SELECT value, ? FROM json_each(?)",
        (session_id, json.dumps(sorted(run_ids | deleted))),
    )


def _barrier_key(rows: Sequence[_SummaryRow]) -> _Key:
    """Return the key of the scope's latest barrier, or ``(0, 0)`` without one; nothing behind it counts."""
    return next((row.key for row in reversed(rows) if row.summary is None), (0, 0))


def _encoded(event_ids: Collection[str]) -> str:
    return json.dumps(sorted(event_ids))


def _decoded(raw_event_ids: str | None) -> frozenset[str]:
    return frozenset(json.loads(raw_event_ids)) if raw_event_ids is not None else frozenset()


def _rows(
    connection: sqlite3.Connection,
    names: TableNames,
    *,
    session_id: str,
    scope_key: str,
    latest_only: bool = False,
) -> list[_SummaryRow]:
    """Return the scope's summary rows, oldest first, or only its latest one."""
    rows = [
        _SummaryRow(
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
            "SELECT id, through, summary, legacy, event_ids, fold_run_id, fold_event_ids, fold_seen_event_ids "  # noqa: S608
            f"FROM {quote_identifier(names.log_summaries)} WHERE session_id = ? AND scope_key = ? "
            f"ORDER BY id DESC{' LIMIT 1' if latest_only else ''}",
            (session_id, scope_key),
        )
    ]
    return rows[::-1]
