"""Consume a detached team turn as one leader reply with the usage of its entire roster."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Protocol

from mindroom.agent_loop.model_loop import ModelCallBudget
from mindroom.ai_run_metadata import ai_run_extra_content_from_metadata, build_ai_run_metadata_content
from mindroom.delegation.cost import SubagentCost, receiving_subagent_cost
from mindroom.error_handling import describe_reply_error
from mindroom.llm.events import RunFinished
from mindroom.llm.runs import RunStatus, TeamRunRecord
from mindroom.run_metadata_keys import AI_RUN_METADATA_KEY
from mindroom.run_storage import TerminalRecord
from mindroom.teams.envelope import detached_team_events
from mindroom.teams.runtime import MemberEvent
from mindroom.tool_system.context_bound_streams import closing_async_stream
from mindroom.turn_model import ModelScope, TurnBudget, resolve_turn_model

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from mindroom.agent_loop.build import InlineToolApproval
    from mindroom.agent_loop.model_loop import LoopStopReason
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.owner_run_options import OwnerRun
    from mindroom.teams.runtime import TeamRunEvent
    from mindroom.tool_system.events import StreamInputChunk
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

__all__ = ["run_detached_team"]


class _ChunkObserver(Protocol):
    async def __call__(
        self,
        chunk: StreamInputChunk,
        /,
        *,
        member: str | None = None,
        run_id: str | None = None,
    ) -> None: ...


async def _collect(
    events: AsyncIterator[TeamRunEvent],
    observe: _ChunkObserver | None,
) -> tuple[TeamRunRecord | None, Exception | None]:
    terminal = TerminalRecord(TeamRunRecord)
    async with closing_async_stream(events):
        while True:
            try:
                event = await anext(events)
            except StopAsyncIteration:
                return terminal.record, None
            except Exception as exc:
                return terminal.record, exc
            if terminal.collect(event) or observe is None:
                continue
            # Keep observer exceptions outside model error settlement.
            if isinstance(event, MemberEvent):
                if not isinstance(event.event, RunFinished):
                    await observe(event.event, member=event.member_id, run_id=event.run_id)
            else:
                await observe(event)


@dataclass(frozen=True, slots=True)
class _TeamOutcome:
    text: str
    metadata: dict[str, Any]
    stop_reason: LoopStopReason | Literal["completed", "error"]
    model_calls: int
    error: tuple[str, str] | None


async def run_detached_team(
    config: Config,
    paths: RuntimePaths,
    identity: ToolExecutionIdentity,
    prompt: str,
    *,
    session_id: str,
    max_model_calls: int | None,
    model_prompt: str | None,
    observe: _ChunkObserver | None,
    inline_tool_approval: InlineToolApproval | None,
    owner_run: OwnerRun | None = None,
) -> _TeamOutcome:
    """Drain one detached team stream under its caller's owned resources and authority."""
    team = identity.agent_name
    model_scope, turn_budget = ModelScope(entity=team), TurnBudget(None, identity.requester_id)
    model = resolve_turn_model(config, paths, model_scope, turn_budget)
    budget = ModelCallBudget(
        config.resolve_scope(team).max_model_calls_per_turn if max_model_calls is None else max_model_calls,
    )
    with receiving_subagent_cost(SubagentCost()):
        record, failure = await _collect(
            detached_team_events(
                team,
                prompt,
                session_id,
                config,
                paths,
                execution_identity=identity,
                budget=turn_budget,
                model_call_budget=budget,
                model_prompt=model_prompt,
                inline_tool_approval=inline_tool_approval,
                owner_run=owner_run,
            ),
            observe,
        )
        if failure is None and (record is None or record.status not in (RunStatus.completed, RunStatus.cancelled)):
            failure = RuntimeError("The team did not complete.")
        error = None if failure is None else describe_reply_error(failure, model_label=model.model_name)
        metadata = {}
        if record is not None:
            metadata = build_ai_run_metadata_content(
                config,
                record,
                model_name=model.model_name,
                session_id=session_id,
                status=record.status,
                error_info=None if error is None else error.to_wire(),
            )
            stored = (ai_run_extra_content_from_metadata(record.metadata) or {}).get(AI_RUN_METADATA_KEY, {})
            metadata[AI_RUN_METADATA_KEY].update(
                {key: stored[key] for key in ("prepared_context", "compaction") if key in stored},
            )
    stop: Literal["interrupted", "completed"] = (
        "interrupted" if record is not None and record.status is RunStatus.cancelled else "completed"
    )
    return _TeamOutcome(
        text=(record.handover_content if record is not None else None) or "",
        metadata=metadata,
        stop_reason="error" if error is not None else budget.stop_reason or stop,
        model_calls=budget.started,
        error=None if error is None else (error.kind, error.summary),
    )
