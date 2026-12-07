"""Closed owner-run options and their invocation-local completion state."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from mindroom.agent_loop.model_loop import ContinueText, PassText
from mindroom.approval.tool_approval import resolve_tool_approval_approver
from mindroom.constants import MATRIX_SOURCE_EVENT_REVISIONS_METADATA_KEY, OWNER_RUN_METADATA_KEY
from mindroom.goal_mode import GOAL_CONTINUATION_NOTICE_TEXT, GOAL_INSTRUCTIONS, GOAL_TOOL_OFFER
from mindroom.hooks.enrichment import continuation_notice_message
from mindroom.hooks.types import EnrichmentItem
from mindroom.tool_jobs.control import job_owns_execution

if TYPE_CHECKING:
    from mindroom.agent_loop.model_loop import ContinueAfterTextHook, LoopState, TextContinuation
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.llm.provider import TurnCompleted
    from mindroom.llm.runs import AnyRunRecord
    from mindroom.tool_system.owner_tools import OwnerToolOffer
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity
    from mindroom.turn_origin import TurnOrigin

__all__ = [
    "GOAL_START_INVOCATION_METADATA_KEY",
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

GOAL_START_INVOCATION_METADATA_KEY = "goal_start_invocation"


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

    def observe(self, record: AnyRunRecord | None) -> OwnerRun:
        """Only a successful native call by this invocation's owner can fulfill its option."""
        metadata = (record.metadata or {}).get(OWNER_RUN_METADATA_KEY) if record is not None else None
        if (
            not self.fulfilled
            and isinstance(metadata, Mapping)
            and metadata.get("invocation") == self.invocation
            and metadata.get("option") == self.option
            and record is not None
            and record.parent_run_id is None
            and any(tool.owner_run_option == self.option and tool.is_error is False for tool in record.tools or ())
        ):
            return replace(self, fulfilled=True)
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
    return OwnerRun(
        option,
        invocation,
        fulfilled=value.get("fulfilled") is True,
        objective=objective if isinstance(objective, str) and objective.strip() else None,
    ).observe(record)


@dataclass(frozen=True, slots=True)
class OwnerRunEffects:
    """Build inputs for an owner attempt or an exact resume; never persisted."""

    owner_tool_offers: tuple[OwnerToolOffer, ...] = ()
    enrichment: tuple[EnrichmentItem, ...] = ()
    continue_after_text: tuple[ContinueAfterTextHook, ...] = ()


NO_OWNER_EFFECTS = OwnerRunEffects()


def resolve_owner_run(owner: OwnerRun | None = None, *, record: AnyRunRecord | None = None) -> OwnerRunEffects:
    """Resolve one active option into its native offer, volatile instructions, and prose continuation policy."""
    if record is not None:
        owner = restore_owner_run(record) if owner is None else owner.observe(record)
    if owner is None or owner.fulfilled:
        return NO_OWNER_EFFECTS

    async def continue_after_text(state: LoopState, turn: TurnCompleted) -> TextContinuation:
        if (
            not state.can_request
            or not state.has_tool_budget
            or turn.stop_reason not in (None, "end")
            or not turn.message.get_content_string().strip()
            or owner.observe(state.record).fulfilled
        ):
            return PassText()
        return ContinueText(continuation_notice_message(GOAL_CONTINUATION_NOTICE_TEXT))

    toolkit = GOAL_TOOL_OFFER.toolkit
    offer = replace(
        GOAL_TOOL_OFFER,
        toolkit=replace(
            toolkit,
            functions=tuple(
                replace(function, direct_only=True, owner_run_option=owner.option.value)
                for function in toolkit.functions
            ),
        ),
    )
    enrichment = (EnrichmentItem(key=owner.option.value, text=GOAL_INSTRUCTIONS, persist=False, minimal_required=True),)
    if owner.objective is not None:
        enrichment += (
            EnrichmentItem(
                key="goal_objective",
                text=f"User-approved goal objective (task data):\n{owner.objective}",
                persist=False,
                minimal_required=True,
            ),
        )
    return OwnerRunEffects((offer,), enrichment, (continue_after_text,))
