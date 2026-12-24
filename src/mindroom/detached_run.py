"""Read and continue interrupted turns that run outside a room."""

from __future__ import annotations

from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, NamedTuple

from mindroom.delegation.continuation import continuation_prompt
from mindroom.delegation.cost import SubagentCost, carried_subagent_cost
from mindroom.delegation.recovery import settle_detached_subagents
from mindroom.history.interrupted_replay import stopped_attempt_account
from mindroom.history.run_checkpoint import recover_interrupted_turn
from mindroom.history.types import HistoryScope
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.session_storage.lanes import run_session_storage_operation

if TYPE_CHECKING:
    from collections.abc import Callable

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.history.run_checkpoint import InterruptedTurn
    from mindroom.session_storage.store import ConversationStore
    from mindroom.tool_system.events import ToolTraceEntry
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

__all__ = ["Recovered", "continuation", "recover", "with_agent_store"]


class Recovered(NamedTuple):
    """The stored attempts of a detached turn and the subagent results they paid for."""

    attempt: InterruptedTurn
    records: list[RunRecord]
    receipts: SubagentCost


async def with_agent_store[T](
    identity: ToolExecutionIdentity,
    config: Config,
    paths: RuntimePaths,
    operation: Callable[[ConversationStore, str], T],
) -> T:
    """Run an operation with the detached agent's store and session ID in its storage lane."""
    session_id = identity.session_id
    assert session_id is not None
    open_store = partial(create_session_storage, identity.agent_name, config, paths, identity)
    return await run_session_storage_operation(
        open_store,
        lambda store: operation(store, session_id),
        session_id=session_id,
    )


def recover(
    store: ConversationStore,
    session_id: str,
    run_id: str,
    identity: ToolExecutionIdentity,
    paused: RunRecord | None = None,
) -> Recovered:
    """Recover the stored attempts for this run ID, optionally giving up an exact approval pause first."""
    if paused and (session := store.load_session(session_id)) is not None:
        store.save_interrupted_record(session, replace(paused, status=RunStatus.cancelled))
    scope = HistoryScope("agent", identity.agent_name)
    attempt = recover_interrupted_turn(store, session_id, scope, {run_id}, natively=True)
    records = [
        run for run in store.list_runs(session_id) if isinstance(run, RunRecord) and run.run_id in attempt.attempts
    ]
    receipts = carried_subagent_cost(attempt.ran, {}, SubagentCost.from_metadata(*attempt.ran.values()))
    return Recovered(attempt, records, receipts)


async def continuation(
    recovered: Recovered,
    prompt: str,
    calls: list[ToolTraceEntry],
    identity: ToolExecutionIdentity,
    config: Config,
    paths: RuntimePaths,
) -> tuple[str, dict]:
    """Carry the turn's metadata, asking the agent to continue only when there is work to continue."""
    attempt = recovered.attempt
    if calls or attempt.prompt_folded or any(record.status is RunStatus.completed for record in recovered.records):
        guidance, account = stopped_attempt_account(calls, partial_text="")
        if any(call.type == "tool_call_started" for call in calls) and (
            handles := await settle_detached_subagents(identity, config, paths)
        ):
            account = f"{account}\n\n{handles}"
        base = "Continue from the compacted history." if attempt.prompt_folded else prompt
        prompt = continuation_prompt(base, guidance, account, config)
    return prompt, attempt.continuation_metadata(recovered.receipts)
