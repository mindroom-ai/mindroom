"""Runtime owner of durable compaction state.

This module owns the durable compaction-state locations of a stored session;
outside it, only the session loader and the run-metadata patch in
``session_storage/store.py``, which adds the event ids a patch links to the summary
row covering the run, the open-time conversion in
``session_storage/legacy_agno3_conversion.py``, and the owner adoption in
``session_storage/legacy_agent_session_owners.py``, which moves summary rows to their
agent's scope, read or write summary rows directly:

- the summary rows of the conversation log (``session_storage/summary_rows.py``), positioned
  between the runs by ``seq``; replay is the scope's latest summary row and the
  runs it does not cover, and ``session.summary`` is derived from that row on read
- the database owner's history state under ``MINDROOM_HISTORY_METADATA_KEY``: whether its next run
  compacts first, which tool outputs replay as placeholders, and any idle compaction waiting to be shown

Nothing else the summary rows already know is stored: the event ids compacted
history represents are derived from them when seen ids are read. A metadata change
applies to the metadata the stored row holds, under the write lock, so it never
restores what another writer dropped, and every write here leaves the in-memory
session holding what the store does.

Compaction appends summary rows and never deletes a run (a mid-turn fold stores
only its own run after its row); edits and redactions cut the log,
deleting one element and everything after it, which returns the runs a deleted
summary covered to replay (see ``tests/test_compaction_fuzz.py`` for the invariants).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from enum import Enum
from functools import partial
from typing import TYPE_CHECKING, Any, Final

from mindroom.background_tasks import run_blocking_until_complete
from mindroom.history.run_visibility import replays_in_scope, run_in_scope
from mindroom.history.tool_pruning import PRUNED_TOOL_OUTPUT_VERSION
from mindroom.history.types import (
    HistoryScope,
    HistoryScopeState,
    history_scope_state_from_metadata,
    owner_scope,
    replayed_summary_text,
    with_force_compaction,  # noqa: F401 - re-export the metadata helper
    with_force_compaction_flag,
    with_pending_idle_compaction,
    with_pruned_tool_outputs,
)
from mindroom.session_storage import summary_rows
from mindroom.session_storage.lanes import run_session_storage_operation
from mindroom.session_storage.store import ConversationStore, save_compaction_usage, seen_event_ids, source_event_ids
from mindroom.session_storage.summary_rows import (  # noqa: F401 - re-export fold storage contract
    Fold,
    StoredPrefixProof,
    summarized_tool_call_ids,
)
from mindroom.session_storage.types import ConversationSession

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence

    from mindroom.history.types import PendingIdleCompaction
    from mindroom.llm.provider import ModelIdentity
    from mindroom.llm.runs import AnyRunRecord
    from mindroom.llm.usage import MessageMetrics, ProviderCall


async def record_summary_usage(
    model: ModelIdentity,
    usage: MessageMetrics,
    *,
    storage: ConversationStore | Callable[[], ConversationStore],
    session_id: str,
    requester_id: str | None,
    initial_session: ConversationSession | None = None,
    provider_calls: tuple[ProviderCall, ...] = (),
) -> None:
    """Record a summary request's returned counters and attempts, even when the summary is rejected."""
    await run_session_storage_operation(
        (lambda store=storage: store) if isinstance(storage, ConversationStore) else storage,
        partial(
            save_compaction_usage,
            session_id=session_id,
            requester_id=requester_id,
            model=model,
            usage=usage,
            initial_session=initial_session,
            provider_calls=provider_calls,
        ),
    )


def new_scope_session(*, session_id: str, scope: HistoryScope) -> ConversationSession:
    """Return the empty session row the first run of ``session_id`` in ``scope`` starts from."""
    created_at = int(datetime.now(UTC).timestamp())
    return ConversationSession(
        session_id=session_id,
        kind=scope.kind,
        owner_id=scope.scope_id,
        created_at=created_at,
    )


def read_scope_state(session: ConversationSession) -> HistoryScopeState:
    """Return the compaction state of the scope owning ``session``."""
    return history_scope_state_from_metadata(session.metadata)


def has_queued_force_compaction(storage: ConversationStore, session_id: str) -> bool:
    """Return whether the database owner must compact before its next run in session ``session_id``.

    Reads only the session row's metadata, which holds the request; loading the session would also decode every
    stored run, which takes seconds on a long session.
    """
    return history_scope_state_from_metadata(storage.read_session_metadata(session_id)).force_compact_before_next_run


def read_scope_seen_event_ids(storage: ConversationStore, session: ConversationSession) -> set[str]:
    """Return the Matrix event ids the replayed history of the scope owning ``session`` already represents.

    Loaded runs carry their own ids, and the summary rows supply those of compacted history.
    """
    scope = owner_scope(session)
    seen = summary_rows.history_event_ids(storage, session_id=session.session_id, scope_key=scope.key, kind="seen")
    for run in session.runs:
        if replays_in_scope(run, scope):
            seen.update(seen_event_ids(run.metadata))
    return seen


def _read_scope_history_event_ids(storage: ConversationStore, session: ConversationSession) -> set[str]:
    """Return every Matrix event id the stored history of the scope owning ``session`` derives from.

    These are the ids redaction cleanup matches: what each loaded top-level run consumed,
    answered, or wrote, including a run paused for approval, and what compacted
    history represents.
    """
    scope = owner_scope(session)
    event_ids = summary_rows.history_event_ids(storage, session_id=session.session_id, scope_key=scope.key, kind="all")
    for run in session.runs:
        if run_in_scope(run, scope) and run.parent_run_id is None:
            event_ids |= seen_event_ids(run.metadata) | source_event_ids(run.metadata)
    return event_ids


def remove_runs_answering(
    storage: ConversationStore,
    session_id: str,
    scope: HistoryScope,
    event_id: str,
    *,
    keeping: Collection[str] = (),
) -> bool:
    """Remove the first element of the scope's history that answered ``event_id`` and everything after it.

    Later model output may build on that reply, so the whole suffix goes; when a
    compacted run answered the event, so does the summary that folded it.
    A run that read every revision of ``keeping`` answered the edit those revisions
    are, not what the edit replaces, so the removal never starts at it.
    Returns True if anything was removed.
    """
    return summary_rows.cut_at_event(
        storage,
        session_id=session_id,
        scope_key=scope.key,
        event_id=event_id,
        match="answered",
        keeping=keeping,
    )


def _remove_redacted_event_from_history(
    storage: ConversationStore,
    *,
    session: ConversationSession,
    event_id: str,
    legacy_source_event_id: str | None = None,
) -> bool:
    """Remove the part of the history of the scope owning ``session`` that derives from a redacted Matrix event.

    The first element that answered, read, or wrote the event goes with everything
    after it, and the runs a removed summary covered replay again. ``session`` is synced
    to the stored result.
    Returns whether the scope's history changed.
    """
    session_id, scope = session.session_id, owner_scope(session)
    legacy_event_ids = summary_rows.legacy_event_ids(storage, session_id=session_id, scope_key=scope.key)
    if legacy_event_ids is not None and _legacy_summary_may_contain(event_id, legacy_source_event_id, legacy_event_ids):
        summary_rows.cut_at_legacy_row(storage, session=session, scope_key=scope.key)
        return True
    if not summary_rows.cut_at_event(
        storage,
        # The id repeats the session's: `remove_runs_answering` cuts with the id alone, so this function takes both.
        session_id=session_id,
        scope_key=scope.key,
        event_id=event_id,
        match="any",
        session=session,
    ):
        return False
    if legacy_event_ids is not None:
        summary_rows.retire(storage, session=session, scope_key=scope.key)
    return True


async def remove_history_of_redacted_events(
    storage: ConversationStore,
    session: ConversationSession,
    redacted_history_events: Callable[[tuple[str, ...]], Awaitable[Mapping[str, str | None]]],
) -> list[str]:
    """Remove the history of the scope owning ``session`` derived from events since redacted, and return those events.

    ``redacted_history_events`` maps each redacted event to the source a legacy summary
    consumed it through, or None. A cut can bring older runs back to replay that read
    another redacted event, so the check repeats until a pass removes nothing new.
    ``session`` is synced to the stored result.
    """
    removed_event_ids: list[str] = []
    while True:
        event_ids = await run_blocking_until_complete(_read_scope_history_event_ids, storage, session)
        if not event_ids:
            return removed_event_ids
        redacted = await redacted_history_events(tuple(sorted(event_ids)))
        newly_removed: list[str] = []
        for event_id in sorted(set(redacted).difference(removed_event_ids)):
            removal = partial(
                _remove_redacted_event_from_history,
                session=session,
                event_id=event_id,
                legacy_source_event_id=redacted[event_id],
            )
            if await run_session_storage_operation(lambda: storage, removal):
                newly_removed.append(event_id)
        if not newly_removed:
            return removed_event_ids
        removed_event_ids.extend(newly_removed)


# LEGACY_COMPAT: Redaction of history compacted before the archive existed.
# Legacy format: A legacy summary row (see ``session_storage/legacy_compaction_state.py``) whose summary
# is still in force and whose provenance is only the seen ids the migration captured.
# Last legacy release: v2026.9.314; replacement: v2026.9.315 recorded exact per-run provenance.
# Handling: That summary cannot be split by run, and every later summary includes it. An event it
# may contain (its captured seen ids or retained source ownership) cuts at it, removing every run and
# later summary of the scope. A cut for any other event, of loaded or folded runs, retires the summaries,
# because provenance from before per-scope seen ids may be incomplete; runs stay, and folded runs stay
# stored without counting as compacted history. This matches how redaction treated such a summary before.
# Coverage: tests/test_compaction_redaction.py::test_redacting_legacy_provenance_clears_summary_and_folded_runs,
# tests/test_compaction_redaction.py::test_legacy_provenance_wins_over_a_later_folded_hit,
# tests/test_compaction_redaction.py::test_removing_a_loaded_run_retires_a_legacy_summary, and
# tests/test_compaction_redaction.py::test_removing_only_folded_runs_retires_a_legacy_summary.
def _legacy_summary_may_contain(
    event_id: str,
    legacy_source_event_id: str | None,
    legacy_event_ids: frozenset[str],
) -> bool:
    """Return whether a summary written before the archive existed may contain the redacted event."""
    return event_id in legacy_event_ids or legacy_source_event_id in legacy_event_ids


class _Unset(Enum):
    VALUE = "unset"


_UNSET: Final = _Unset.VALUE


def set_force_compaction(
    storage: ConversationStore,
    *,
    session: ConversationSession,
    forced: bool,
    focus: str | None = None,
    intent_id: str | None = None,
    expected_intent_id: str | None | _Unset = _UNSET,
    expected_focus: str | None | _Unset = _UNSET,
) -> None:
    """Store whether the next run of the scope owning ``session`` compacts first.

    The request, its optional focus, and its optional intent id change together in the stored row, and ``session``
    holds that metadata. When clearing (``forced=False``), passing ``expected_intent_id`` (including ``None`` for a
    legacy request lacking an intent id) or ``expected_focus`` performs a compare-and-clear so a newer queued request
    is preserved.
    """
    target_focus = focus if forced else None
    target_intent_id = intent_id if forced else None

    def change(metadata: dict[str, Any] | None) -> dict[str, Any] | None:
        state = history_scope_state_from_metadata(metadata)
        if not forced:
            if not state.force_compact_before_next_run:
                return metadata
            if expected_intent_id is not _UNSET and state.compaction_intent_id != expected_intent_id:
                return metadata
            if expected_focus is not _UNSET and state.compaction_focus != expected_focus:
                return metadata
        elif (
            state.force_compact_before_next_run
            and state.compaction_focus == target_focus
            and state.compaction_intent_id == target_intent_id
        ):
            return metadata
        return with_force_compaction_flag(
            metadata,
            forced=forced,
            focus=target_focus,
            intent_id=target_intent_id,
        )

    storage.update_metadata(session, change)


def set_pending_idle_compaction(
    storage: ConversationStore,
    *,
    session: ConversationSession,
    pending: PendingIdleCompaction | None,
    expected_id: str | None = None,
) -> None:
    """Store or clear the pending entry, matching ``expected_id`` when given."""

    def change(metadata: dict[str, Any] | None) -> dict[str, Any] | None:
        if expected_id is not None:
            current = history_scope_state_from_metadata(metadata).pending_idle_compaction
            if current is None or current.id != expected_id:
                return metadata
        return with_pending_idle_compaction(metadata, pending)

    storage.update_metadata(session, change)


def update_pruned_tool_outputs(
    storage: ConversationStore,
    *,
    session: ConversationSession,
    add_ids: Collection[str],
    live_ids: Collection[str] | None = None,
    pruned_tool_output_version: int = PRUNED_TOOL_OUTPUT_VERSION,
) -> dict[str, int]:
    """Merge new marks atomically without changing existing versions, discarding marks outside given live ids."""

    def change(metadata: dict[str, Any] | None) -> dict[str, Any] | None:
        previous = history_scope_state_from_metadata(metadata).pruned_tool_output_map()
        pruned = {**dict.fromkeys(add_ids, pruned_tool_output_version), **previous}
        if live_ids is not None:
            pruned = {key: kept for key, kept in pruned.items() if key in live_ids}
        return metadata if pruned == previous else with_pruned_tool_outputs(metadata, pruned)

    storage.update_metadata(session, change)
    return read_scope_state(session).pruned_tool_output_map()


def _latest_summary_row(storage: ConversationStore, session: ConversationSession) -> tuple[int | None, str | None]:
    """Return the id of the owner scope's latest summary row and its text as replay reads it, or ``None`` for each."""
    latest = summary_rows.latest_row(storage, session_id=session.session_id, scope_key=owner_scope(session).key)
    if latest is None:
        return None, None
    return latest.id, replayed_summary_text(latest.summary)


def latest_summary_row_id(storage: ConversationStore, session: ConversationSession) -> int | None:
    """Return the current summary row id for the session's owner."""
    return _latest_summary_row(storage, session)[0]


@dataclass(frozen=True)
class ChunkBasis:
    """Atomic snapshot proof of what one compaction chunk or native checkpoint builds on."""

    proof: StoredPrefixProof

    @property
    def based_on(self) -> int | None:
        """Return the latest summary row id captured in this proof."""
        return self.proof.based_on

    @property
    def covered(self) -> tuple[summary_rows.CoveredRun, ...]:
        """Return the candidate runs captured in this proof."""
        return self.proof.covered


def read_chunk_basis(
    storage: ConversationStore,
    session: ConversationSession,
    run_ids: Sequence[str],
    *,
    previous_summary: str | None,
    require_unmodified_tail: bool = False,
) -> ChunkBasis | None:
    """Read an atomic stored-prefix proof for ``run_ids`` after ``previous_summary``, before its summary call.

    Returns ``None`` when the owner scope's stored history no longer matches ``session``: the latest row's text is not
    ``previous_summary``, a candidate run is gone, hidden, or had its status or unfolded messages replaced in place, or
    (when ``require_unmodified_tail`` is set) the top-level tail, paused-run state, or scope metadata changed.
    """
    proof = summary_rows.read_prefix_proof(
        storage,
        session=session,
        run_ids=run_ids,
        previous_summary=previous_summary,
        require_unmodified_tail=require_unmodified_tail,
    )
    return ChunkBasis(proof=proof) if proof is not None else None


def append_compaction_chunk(
    storage: ConversationStore,
    *,
    session: ConversationSession,
    basis: ChunkBasis,
    included_run_ids: Collection[str],
    summary: str,
    require_unmodified_tail: bool = False,
) -> bool:
    """Durably append one compaction chunk's summary row to the scope owning ``session``, before the next chunk.

    Validates ``basis.proof`` inside the write transaction, rejecting changes to the latest row, covered run rows or
    unfolded messages, and (when ``require_unmodified_tail`` is set) the tail, paused runs, or scope state.
    ``session`` then holds the stored result. Returns whether the row was appended.
    """
    if require_unmodified_tail and basis.proof.tail_seq is None:
        return False
    proof = (
        basis.proof.subset(included_run_ids)
        if require_unmodified_tail
        else StoredPrefixProof(
            based_on=basis.proof.based_on,
            covered=tuple(run for run in basis.proof.covered if run.run_id in included_run_ids),
        )
    )
    row_id = summary_rows.append_summary(
        storage,
        session_id=session.session_id,
        scope_key=owner_scope(session).key,
        proof=proof,
        summary=summary,
        session=session,
    )
    return row_id is not None


def persist_native_after_checkpoint(
    storage: ConversationStore,
    *,
    session: ConversationSession,
    basis: ChunkBasis,
    runs: Sequence[AnyRunRecord],
    checkpoint: dict[str, Any],
) -> bool:
    """Attach a post-answer checkpoint to the unchanged tail of the covered scope."""
    assert basis.proof.tail_seq is not None
    return summary_rows.attach_native_after_checkpoint(
        storage,
        session=session,
        proof=basis.proof,
        runs=runs,
        checkpoint=checkpoint,
    )


@dataclass(frozen=True)
class FoldBasis:
    """Atomic snapshot of what a mid-turn fold builds on: latest summary, visible runs, pruned map, and prefix proof."""

    proof: StoredPrefixProof
    summary: str | None
    runs: tuple[AnyRunRecord, ...]
    pruned_tool_outputs: dict[str, int]

    @property
    def based_on(self) -> int | None:
        """Return the latest summary row id captured in this proof."""
        return self.proof.based_on

    @property
    def covered(self) -> tuple[summary_rows.CoveredRun, ...]:
        """Return the covered runs captured in this proof."""
        return self.proof.covered


def read_fold_basis(storage: ConversationStore, session: ConversationSession) -> FoldBasis | None:
    """Atomically read the scope's latest summary row, visible stored runs, pruned map, and stored-prefix proof.

    The stored log, not the running loop's own session, is authoritative for what earlier folds covered, so
    the basis is read from it in one transaction. A stored copy of the running run is paused or cancelled, so it never
    counts as visible. Returns ``None`` when the stored snapshot is inconsistent.
    """
    snapshot = summary_rows.read_prefix_snapshot(storage, session=session)
    if snapshot is None:
        return None
    return FoldBasis(
        proof=snapshot.proof,
        summary=snapshot.summary,
        runs=snapshot.runs,
        pruned_tool_outputs=snapshot.pruned_tool_outputs,
    )


def append_fold(
    storage: ConversationStore,
    *,
    session: ConversationSession,
    basis: FoldBasis,
    summary: str,
    fold: Fold,
) -> bool:
    """Append a mid-turn fold's summary row to the scope owning ``session`` and store what it took.

    Nothing is written when its basis proof went stale (including in-place message rewrites) or a cut removed its run.
    ``session``, the turn's own, then holds what a fresh load does, so a request rebuilt from it within the turn, as a
    delegation continuation is, replays only what the summary does not cover.
    """
    scope = owner_scope(session)
    row_id = summary_rows.append_summary(
        storage,
        session_id=session.session_id,
        scope_key=scope.key,
        proof=basis.proof,
        summary=summary,
        fold=fold,
        session=session,
        initial_session=new_scope_session(session_id=session.session_id, scope=scope),
    )
    return row_id is not None


def run_folded_tool_call_ids(storage: ConversationStore, *, session_id: str, run_id: str) -> set[str]:
    """Return the tool calls the run's mid-turn folds summarized, from the rows they flagged."""
    return summary_rows.folded_tool_call_ids(storage, session_id=session_id, run_id=run_id)
