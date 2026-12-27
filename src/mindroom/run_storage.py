"""Where one agent or team run stores, the terminal record it hands over, and the persist callback that keeps both.

A turn binds the session its attempts save into to its scope context and takes each attempt's ``RunStorage`` from it
(``bind_turn_session``); any other run in a scope takes it from the scope context it runs in (``scope_run_storage``).
The run's hooks and resume read the same value, and the tool catalog takes its store.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from mindroom.ai_run_metadata import prepared_context_tokens_from_metadata
from mindroom.llm.events import RunFinished
from mindroom.llm.runs import RunStatus, TeamRunRecord
from mindroom.run_metadata_keys import PREPARED_HISTORY_MODEL_RUN_METADATA_KEY
from mindroom.session_storage.store import persist_to

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from mindroom.agent_loop.run import Persist
    from mindroom.history.session_context import ScopeSessionContext
    from mindroom.history.types import HistoryScope
    from mindroom.llm.runs import AnyRunRecord, RunRecord
    from mindroom.response_turn import TurnRunState
    from mindroom.run_telemetry import TurnTelemetry
    from mindroom.session_storage.store import ConversationStore
    from mindroom.session_storage.types import ConversationSession
    from mindroom.usage.storage import IndependentUsageKind


@dataclass(frozen=True)
class RunStorage:
    """Where one run is stored: the scope's store, the session whose state its tools share, and the scope.

    An agent turn outside a scope has no ``scope``, and a run without a ``store`` stores nothing. ``replays``, when
    given, says which terminal records the run hands over are stored as turns that later prompts replay; any other,
    such as a response turn's empty reply, records only its usage. ``usage_kind`` records the run's usage as that
    helper (``ResponseTurnContext.usage_kind``).
    """

    store: ConversationStore | None
    session: ConversationSession
    scope: HistoryScope | None
    replays: Callable[[AnyRunRecord], bool] | None = None
    usage_kind: IndependentUsageKind | None = None
    telemetry: TurnTelemetry | None = None
    prepared_history_model: str | None = None
    # Finalize the record before observing it or taking snapshots of usage and replayable messages.
    before_persist: Callable[[AnyRunRecord], Awaitable[None] | None] | None = None


def scope_run_storage(
    scope_context: ScopeSessionContext,
    *,
    telemetry: TurnTelemetry | None = None,
) -> RunStorage:
    """Return where a run in ``scope_context`` is stored, giving a scope without a stored session its first one."""
    session = scope_context.stored_or_first_session()
    return RunStorage(scope_context.storage, session, scope_context.scope, telemetry=telemetry)


def bind_turn_session(
    run: TurnRunState,
    *,
    replays: Callable[[AnyRunRecord], bool],
    usage_kind: IndependentUsageKind | None = None,
) -> RunStorage:
    """Bind the session the turn's runs save into to its scope context, and return where its next attempt is stored.

    ``replays`` says which of the attempt's terminal records are stored as turns (``replays_as_turn``), and
    ``usage_kind`` which helper their usage counts as, if any. A scope without a stored session gets its first
    session, which stays on the turn's scope context, so a later attempt of the same turn replays this one's run, as a
    reload of the scope would. A turn whose usage counts as a helper keeps no run, so it stores in no scope either: a
    mid-turn fold stays in its own run instead of leaving a summary of what it read in the scope.
    """
    run.scope_context = run.scope.with_session()
    storage = scope_run_storage(run.scope_context, telemetry=run.record.telemetry)
    return replace(storage, replays=replays, usage_kind=usage_kind, scope=storage.scope if usage_kind is None else None)


@dataclass
class TerminalRecord[R: AnyRunRecord]:
    """The terminal ``kind`` record one run handed over.

    It comes from the run's persist callback however the run ended, and from the ``RunFinished`` that hands it over.
    A team run's persist callback also receives its members' records, which the team record's ``ended_member_runs``
    hold.
    """

    kind: type[R]
    record: R | None = None

    def collect(self, event: object) -> bool:
        """Keep the record a ``RunFinished`` carries; return whether ``event`` stops here instead of passing on.

        The consumer handles completion or approval. An error record passes through so downstream observers
        can capture the failed run before its exception propagates.
        """
        if isinstance(event, RunFinished):
            assert isinstance(event.record, self.kind)
            self.record = event.record
            return event.record.status is not RunStatus.error
        return False

    def keep(self, record: AnyRunRecord) -> None:
        """Keep ``record`` when it is of this run's kind, which passes over a team's member records."""
        if isinstance(record, self.kind):
            self.record = record

    def terminal(self, name: str) -> R:
        """Return the record the run ended with, which a run that finished without raising always handed over.

        ``name`` names the run in the error when it handed none over: its run id, or the entity it ran as.
        """
        if self.record is None:
            raise without_terminal_record(self.kind, name)
        return self.record


def without_terminal_record(kind: type[RunRecord | TeamRunRecord], name: str) -> RuntimeError:
    """Return the error for a ``kind`` run named ``name`` that finished without handing over its terminal record."""
    entity = "team" if kind is TeamRunRecord else "agent"
    return RuntimeError(f"{entity} run {name!r} ended without its terminal record")


def resumed_prepared_history_model(record: AnyRunRecord) -> str | None:
    """Recover the route whose replay was measured before an approval pause."""
    prepared = (record.metadata or {}).get(PREPARED_HISTORY_MODEL_RUN_METADATA_KEY)
    if isinstance(prepared, str) and prepared:
        return prepared
    # A pause without a separate prepared route measured the route it paused on.
    return (record.model_name or None) if prepared_context_tokens_from_metadata(record.metadata) is not None else None


def persist_into[R: AnyRunRecord](
    terminal: TerminalRecord[R] | None,
    storage: RunStorage,
    *,
    on_saved: Callable[[AnyRunRecord], Awaitable[None]] | None = None,
) -> Persist[AnyRunRecord]:
    """Return the persist callback of one run: keep its terminal record in ``terminal`` when given, then store it.

    Every record the run hands over is stored where ``storage`` stores, as a turn or only its usage as ``storage``
    says, which updates the session the run loaded, a team's member rows included; a run without a store stores
    nothing. ``on_saved``, when given, runs after each record whose turn row is written.
    """
    store_persist = (
        persist_to(
            storage.store,
            storage.session,
            replays=storage.replays,
            usage_kind=storage.usage_kind,
            on_saved=on_saved,
        )
        if storage.store is not None
        else None
    )

    async def persist(record: AnyRunRecord) -> None:
        if (
            record.model_name
            and (prepared := storage.prepared_history_model) is not None
            and record.model_name != prepared
            and record.parent_run_id is None
        ):
            record.metadata = {**(record.metadata or {}), PREPARED_HISTORY_MODEL_RUN_METADATA_KEY: prepared}
        if storage.before_persist is not None and (pending := storage.before_persist(record)) is not None:
            await pending
        if terminal is not None:
            terminal.keep(record)
        if storage.telemetry is not None:
            storage.telemetry.observe(record)
        if store_persist is not None:
            await store_persist(record)

    return persist


__all__ = [
    "RunStorage",
    "TerminalRecord",
    "bind_turn_session",
    "persist_into",
    "resumed_prepared_history_model",
    "scope_run_storage",
    "without_terminal_record",
]
