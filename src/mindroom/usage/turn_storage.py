"""Hydrate a turn's named predecessors before handing its record to usage projection."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from mindroom.llm.runs import EMPTY_PROVIDER_CALLS, TeamRunRecord
from mindroom.llm.usage import Decoded
from mindroom.logging_config import get_logger
from mindroom.session_storage.lanes import run_session_storage_operation
from mindroom.usage.turn import dispatch_order, predecessor_run_ids, retained_predecessor_calls

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Mapping, Sequence

    from mindroom.llm.runs import AnyRunRecord, ProviderCalls, RunRecord
    from mindroom.session_storage.store import ConversationStore

__all__ = ["prior_approval_provider_calls", "prior_provider_calls", "read_prior_provider_calls"]

logger = get_logger(__name__)


async def prior_approval_provider_calls(record: AnyRunRecord, store: ConversationStore) -> Decoded[ProviderCalls]:
    """Recover a paused turn's spent attempts, not other turns' sends in the session."""
    if record.parent_run_id is not None or (session_id := record.session_id) is None:
        return EMPTY_PROVIDER_CALLS
    return await prior_provider_calls(
        lambda: store,
        session_id,
        record.metadata,
        include_members=isinstance(record, TeamRunRecord),
    )


def read_prior_provider_calls(
    store: ConversationStore,
    session_id: str,
    run_ids: Collection[str],
    *,
    include_members: bool,
    retained_runs: Sequence[RunRecord] = (),
) -> Decoded[ProviderCalls]:
    """Read the ledger first: it can hold attempts absent from otherwise complete replay rows."""
    try:
        evidence = store.run_provider_calls(session_id, tuple(run_ids), include_members=include_members)
        return Decoded(tuple(sorted(evidence.value, key=dispatch_order)), evidence.complete)
    except Exception:
        logger.exception("prior_provider_calls_unavailable", session_id=session_id)
        return retained_predecessor_calls(retained_runs, run_ids)


async def prior_provider_calls(
    store: Callable[[], ConversationStore],
    session_id: str,
    metadata: Mapping[str, Any] | None,
    *,
    include_members: bool,
) -> Decoded[ProviderCalls]:
    """Read usable attempts from a turn's named predecessors in dispatch order."""
    try:
        if not (spent := predecessor_run_ids(metadata)):
            return EMPTY_PROVIDER_CALLS
        return await run_session_storage_operation(
            store,
            lambda opened: read_prior_provider_calls(opened, session_id, spent, include_members=include_members),
            session_id=session_id,
        )
    except Exception:
        logger.exception("prior_provider_calls_unavailable", session_id=session_id)
        return Decoded((), False)
