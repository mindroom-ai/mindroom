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
from mindroom.history.session_context import create_scope_session_storage
from mindroom.history.types import HistoryScope
from mindroom.llm.runs import RunRecord, RunStatus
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
    operation: Callable[[ConversationStore], T],
) -> T:
    """Run an operation in the detached agent's conversation storage lane."""
    open_store = partial(
        create_scope_session_storage,
        scope=HistoryScope("agent", identity.agent_name),
        config=config,
        runtime_paths=paths,
        execution_identity=identity,
    )
    return await run_session_storage_operation(open_store, operation, session_id=identity.session_id)


def recover(
    store: ConversationStore,
    run_id: str,
    identity: ToolExecutionIdentity,
    paused: RunRecord | None = None,
) -> Recovered:
    """Recover the stored attempts for this run ID, optionally giving up an exact approval pause first."""
    session_id = identity.session_id
    assert session_id is not None
    if paused and (session := store.load_session(session_id)) is not None:
        store.save_interrupted_record(session, replace(paused, status=RunStatus.cancelled))
    attempt = recover_interrupted_turn(
        store,
        session_id,
        HistoryScope("agent", identity.agent_name),
        {run_id},
        natively=True,
    )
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
    """Prepare the prompt and metadata that continue a stopped turn."""
    guidance, account = stopped_attempt_account(calls, partial_text="")
    if any(call.type == "tool_call_started" for call in calls) and (
        handles := await settle_detached_subagents(identity, config, paths)
    ):
        account = f"{account}\n\n{handles}"
    attempt = recovered.attempt
    base = "Continue from the compacted history." if attempt.prompt_folded else prompt
    return continuation_prompt(base, guidance, account, config), attempt.continuation_metadata(recovered.receipts)
