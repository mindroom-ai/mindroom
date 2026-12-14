"""Run one child turn inside its caller's tool call and settle it before returning."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import TYPE_CHECKING

from mindroom.delegation.lifecycle import (
    child_run_context,
    finish_child_turn,
    reserve_child_turn,
    start_child_turn,
)
from mindroom.delegation.parent_updates import parent_channel_result
from mindroom.delegation.sessions import subagent_liveness
from mindroom.failure_text import failure_text
from mindroom.logging_config import get_logger
from mindroom.redaction import redact_sensitive_text
from mindroom.response_turn import ResponsePausedForApproval

if TYPE_CHECKING:
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.delegation.state import DelegationChild, DirectChildResponseRunner
    from mindroom.knowledge.refresh_scheduler import KnowledgeRefreshScheduler
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

__all__ = ["run_direct_child_turn"]

logger = get_logger(__name__)


@dataclass(frozen=True)
class _DirectChildResult:
    """What one settled child turn returns to the tool call that ran it."""

    text: str
    receipt: str
    completed: bool
    handoff: str


async def run_direct_child_turn(
    child: DelegationChild,
    *,
    owner: ToolExecutionIdentity,
    parent_run_id: str | None,
    config: Config,
    runtime_paths: RuntimePaths,
    refresh_scheduler: KnowledgeRefreshScheduler | None,
    run_child: DirectChildResponseRunner,
    approval_config: Config | None = None,
) -> _DirectChildResult:
    """Reserve, run, and settle one child turn.

    A refused reservation raises ``SubagentSessionError`` and an approval pause
    raises ``ResponsePausedForApproval``; every other outcome is settled here.
    """
    async with subagent_liveness(child, runtime_paths):
        try:
            await reserve_child_turn(child, owner=owner, runtime_paths=runtime_paths)
        except asyncio.CancelledError:
            await _settle_cancelled(child, config=config, runtime_paths=runtime_paths)
            raise
        observation = None
        try:
            await start_child_turn(
                child,
                parent_run_id=parent_run_id,
                config=config,
                runtime_paths=runtime_paths,
                caller_execution_identity=owner,
            )
            async with child_run_context(child, config=config, runtime_paths=runtime_paths) as observation:
                response = await run_child(
                    child,
                    prompt=child.task,
                    config=config,
                    runtime_paths=runtime_paths,
                    refresh_scheduler=refresh_scheduler,
                    supports_native_tool_approval=False,
                    approval_config=approval_config,
                )
        except asyncio.CancelledError:
            await _settle_cancelled(child, config=config, runtime_paths=runtime_paths)
            raise
        except ResponsePausedForApproval:
            raise
        except Exception as error:
            logger.exception(
                "Delegation failed",
                from_agent=child.caller_agent_name,
                to_agent=child.child_agent_name,
                error=str(error),
            )
            # What the failed child hands its caller, credentials redacted.
            reason = redact_sensitive_text(failure_text(error))
            receipt = await finish_child_turn(
                child,
                config=config,
                runtime_paths=runtime_paths,
                status="failed",
                reason=reason,
            )
            text, completed = f"Delegation to '{child.child_agent_name}' failed: {reason}", False
        else:
            receipt = await finish_child_turn(
                child,
                config=config,
                runtime_paths=runtime_paths,
                status="failed",
                reason="Delegated run ended without a retained terminal outcome.",
            )
            text, completed = child.result or response, child.status == "completed"
            if observation.current_record() is None and response:
                text += f"\n\nPartial text (not a final answer):\n{redact_sensitive_text(response)}"
        handoff = parent_channel_result(observation.parent_channel, "") if observation is not None else ""
        return _DirectChildResult(text, receipt, completed, handoff)


async def _settle_cancelled(child: DelegationChild, *, config: Config, runtime_paths: RuntimePaths) -> None:
    await finish_child_turn(
        child,
        config=config,
        runtime_paths=runtime_paths,
        status="cancelled",
        reason="Delegation cancelled.",
    )
