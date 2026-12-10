"""Closed owner-run options and their invocation-local completion state."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from contextvars import ContextVar
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import TYPE_CHECKING, Any, get_args

from mindroom.agent_loop.model_loop import ContinueText, PassText
from mindroom.approval.tool_approval import resolve_tool_approval_approver
from mindroom.budgets.pricing import model_prices, price_run_usage
from mindroom.budgets.run_budget import (
    current_run_cost_budget,
    current_wall_time_budget,
    format_duration,
    format_usd,
    format_wall_time,
)
from mindroom.constants import MATRIX_SOURCE_EVENT_REVISIONS_METADATA_KEY, OWNER_RUN_METADATA_KEY
from mindroom.goal_mode import (
    GOAL_CONTINUATION_NOTICE_TEXT,
    GOAL_INSTRUCTIONS,
    GoalStatus,
    recorded_goal_status,
    successful_goal_call,
)
from mindroom.hooks.enrichment import continuation_notice_message
from mindroom.hooks.types import EnrichmentItem
from mindroom.run_telemetry import project_turn_usage
from mindroom.tool_jobs.control import job_owns_execution
from mindroom.tool_jobs.conversation import current_conversation, current_ended_jobs
from mindroom.tool_system.context_scope import get_detached_requester_context, get_tool_runtime_context
from mindroom.tool_system.owner_tools import OwnerToolOffer
from mindroom.tool_system.tool_function import AdaptedToolkit, BoundToolRun, ToolFunction, ToolOutcome
from mindroom.tool_system.tool_schema import closed_parameters

if TYPE_CHECKING:
    from mindroom.agent_loop.model_loop import ContinueAfterTextHook, LoopState, TextContinuation
    from mindroom.agent_loop.tools import NestedToolHost
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.llm.provider import TurnCompleted
    from mindroom.llm.runs import AnyRunRecord
    from mindroom.tool_system.invocation import ToolCall, ToolNext
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity
    from mindroom.turn_origin import TurnOrigin

__all__ = [
    "NO_OWNER_EFFECTS",
    "OwnerRun",
    "OwnerRunEffects",
    "OwnerRunOption",
    "can_offer_goal_start",
    "owner_run_invocation",
    "owner_run_metadata",
    "resolve_owner_run",
    "restore_owner_run",
]


class OwnerRunOption(StrEnum):
    """Built-in options allowed in the internal run record."""

    GOAL = "goal"


@dataclass(frozen=True, slots=True)
class OwnerRun:
    """One reply invocation that must use a model, even after satisfying its obligation."""

    option: OwnerRunOption
    invocation: str
    fulfilled: bool = False
    objective: str | None = None
    goal_status: GoalStatus | None = None

    def observe(self, record: AnyRunRecord | None) -> OwnerRun:
        """Only a successful native call by this invocation's owner can fulfill its option."""
        metadata = (record.metadata or {}).get(OWNER_RUN_METADATA_KEY) if record is not None else None
        if (
            not self.fulfilled
            and isinstance(metadata, Mapping)
            and metadata.get("invocation") == self.invocation
            and metadata.get("option") == self.option
            and record is not None
            and (completed := successful_goal_call(record)) is not None
        ):
            status = recorded_goal_status((completed.tool_args or {}).get("status"))
            return replace(self, fulfilled=True, goal_status=status)
        return self


def owner_run_invocation(delivery_id: str, metadata: Mapping[str, Any] | None) -> str:
    """Bind consent to the exact delivery and authored revisions, not just to overlapping sources."""
    if revisions := (metadata or {}).get(MATRIX_SOURCE_EVENT_REVISIONS_METADATA_KEY):
        digest = hashlib.sha256(json.dumps(revisions, sort_keys=True).encode()).hexdigest()
        return f"{delivery_id}:{digest}"
    return delivery_id


def can_offer_goal_start(
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    owner_run: OwnerRun | None,
    delegation_depth: int,
    supports_native_tool_approval: bool,
    execution_identity: ToolExecutionIdentity | None,
    origin: TurnOrigin,
    requester_id: str | None,
) -> bool:
    """Only a human-owned Matrix reply that can show an approval may propose goal mode."""
    return (
        owner_run is None
        and delegation_depth == 0
        and supports_native_tool_approval
        and not job_owns_execution()
        and execution_identity is not None
        and execution_identity.channel == "matrix"
        and origin.may_answer_interactive_prompt
        and resolve_tool_approval_approver(config, runtime_paths, requester_id) is not None
    )


def owner_run_metadata(metadata: Mapping[str, Any] | None, owner: OwnerRun | None) -> dict[str, Any]:
    """Stamp only the option of the new attempt, never a marker inherited from input metadata."""
    result = dict(metadata or {})
    result.pop(OWNER_RUN_METADATA_KEY, None)
    if owner is not None:
        result[OWNER_RUN_METADATA_KEY] = {
            "option": owner.option.value,
            "invocation": owner.invocation,
            "fulfilled": owner.fulfilled,
            "goal_status": owner.goal_status,
            **({"objective": owner.objective} if owner.objective is not None else {}),
        }
    return result


def restore_owner_run(record: AnyRunRecord) -> OwnerRun | None:
    """Restore the closed state and check the owner's own durable native receipts."""
    value = (record.metadata or {}).get(OWNER_RUN_METADATA_KEY)
    if record.parent_run_id is not None or not isinstance(value, Mapping):
        return None
    option = next((option for option in OwnerRunOption if option.value == value.get("option")), None)
    invocation = value.get("invocation")
    if option is None or not isinstance(invocation, str) or not invocation:
        return None
    objective = value.get("objective")
    fulfilled = value.get("fulfilled") is True
    return OwnerRun(
        option,
        invocation,
        fulfilled=fulfilled,
        objective=objective if isinstance(objective, str) and objective.strip() else None,
        goal_status=recorded_goal_status(value.get("goal_status")) if fulfilled else None,
    ).observe(record)


@dataclass(frozen=True, slots=True)
class OwnerRunEffects:
    """Build inputs for an owner attempt or an exact resume; never persisted."""

    owner_tool_offers: tuple[OwnerToolOffer, ...] = ()
    enrichment: tuple[EnrichmentItem, ...] = ()
    continue_after_text: tuple[ContinueAfterTextHook, ...] = ()


NO_OWNER_EFFECTS = OwnerRunEffects()
_GOAL_RECEIPT_FACTS = ContextVar("goal_receipt_facts", default="")


def _goal_receipt_facts(host: NestedToolHost) -> str:
    if (wall := current_wall_time_budget()) is None:
        facts = [format_duration(host.elapsed_seconds())]
    else:
        facts = [format_wall_time(wall.elapsed_seconds(), wall.seconds)]
    record = host.live_record
    runtime = get_tool_runtime_context() or get_detached_requester_context()
    if (budget := current_run_cost_budget()) is not None:
        if runtime is not None:
            # Refresh just this attempt's cumulative charge; the ledger retains earlier attempts and children.
            cost, unknown, _ = price_run_usage(
                record.metrics,
                record.provider_calls,
                model_provider=record.model_provider,
                model_id=record.model,
                prices=model_prices(runtime.config),
                zero_when_known_empty=False,
            )
            budget.record_spend(record.run_id, cost, is_child=False, unknown=unknown)
        meter = budget.meter_snapshot()
        spent = "?" if meter.spent_usd is None else format_usd(meter.spent_usd, partial=meter.partial)
        remaining = format_usd(meter.remaining_usd, upper_bound=meter.headroom_partial)
        facts.append(f"{spent}/{format_usd(meter.limit_usd)} ({remaining} left)")
    elif runtime is not None:
        usage = project_turn_usage(
            record,
            runtime.config,
            model_provider=record.model_provider,
            model_id=record.model,
            include_subagents=True,
        )
        if usage.cost_usd is not None or usage.subagents_usd is not None:
            total = (usage.cost_usd or 0.0) + (usage.subagents_usd or 0.0)
            facts.append(format_usd(total, partial=usage.cost_unknown or usage.subagents_cost_unknown))
    return ", ".join(facts)


def _bind_goal_run(host: NestedToolHost) -> BoundToolRun:
    async def bind(call: ToolCall, call_next: ToolNext) -> object:
        # Native dispatch already settled the model request that issued the call.
        token = _GOAL_RECEIPT_FACTS.set(_goal_receipt_facts(host))
        try:
            return await call_next(call.arguments)
        finally:
            _GOAL_RECEIPT_FACTS.reset(token)

    return BoundToolRun(middleware=bind)


async def _complete_goal(status: GoalStatus | None = None) -> str | ToolOutcome:
    """Close the current goal with its outcome before the final response."""
    if status is not None and recorded_goal_status(status) is None:
        return ToolOutcome(content="status must be achieved, partial, or blocked, or omitted.", is_error=True)
    receipt = "Goal closed" if status is None else f"Goal closed as {status}"
    if facts := _GOAL_RECEIPT_FACTS.get():
        receipt += f" at {facts}"
    if (current := current_conversation()) is not None:
        runtime, key = current
        receipt += f"; active jobs: {await runtime.active_job_count(key)}"
        if ended := await current_ended_jobs():
            receipt += f", uncollected jobs: {len(ended)}"
    return receipt


_GOAL_TOOL_OFFER = OwnerToolOffer(
    toolkit=AdaptedToolkit(
        name="goal",
        functions=(
            ToolFunction(
                name="complete_goal",
                description=_complete_goal.__doc__,
                parameters=closed_parameters(
                    _complete_goal,
                    {
                        "type": "object",
                        "properties": {
                            "status": {
                                "anyOf": [{"type": "string", "enum": list(get_args(GoalStatus))}, {"type": "null"}],
                            },
                        },
                    },
                ),
                entrypoint=_complete_goal,
                bind_run=_bind_goal_run,
                direct_only=True,
                owner_run_option="goal",
                offer_background_after=False,
                offer_output_path=False,
                allow_output_files=False,
            ),
        ),
        instructions=None,
    ),
    minimal_wire_policy="always",
)


def resolve_owner_run(owner: OwnerRun | None = None, *, record: AnyRunRecord | None = None) -> OwnerRunEffects:
    """Resolve one active option into its native offer, volatile instructions, and prose continuation policy."""
    if record is not None:
        owner = restore_owner_run(record) if owner is None else owner.observe(record)
    if owner is None or owner.fulfilled:
        return NO_OWNER_EFFECTS

    async def continue_after_text(state: LoopState, turn: TurnCompleted) -> TextContinuation:
        if (
            not state.has_tool_budget
            or turn.stop_reason not in (None, "end")
            or not turn.message.get_content_string().strip()
            or owner.observe(state.record).fulfilled
        ):
            return PassText()
        return ContinueText(continuation_notice_message(GOAL_CONTINUATION_NOTICE_TEXT))

    enrichment: tuple[EnrichmentItem, ...] = (
        EnrichmentItem(key=owner.option.value, text=GOAL_INSTRUCTIONS, persist=False, minimal_required=True),
    )
    if owner.objective is not None:
        enrichment += (
            EnrichmentItem(
                key="goal_objective",
                text=f"User-approved goal objective (task data):\n{owner.objective}",
                persist=False,
                minimal_required=True,
            ),
        )
    return OwnerRunEffects((_GOAL_TOOL_OFFER,), enrichment, (continue_after_text,))
