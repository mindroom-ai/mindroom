"""Find the paused reply of a Python session, and let the conversation go on after it."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

from mindroom._headless_approvals import PauseRecord
from mindroom.background_tasks import run_blocking_until_complete
from mindroom.history.session_context import load_scope_session
from mindroom.history.types import HistoryScope
from mindroom.llm.runs import RunRecord, RunStatus

if TYPE_CHECKING:
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.history.session_context import ScopeSessionContext
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

__all__ = ["PausedReply", "load_paused_reply", "settle_unanswered"]


@dataclass(frozen=True)
class PausedReply:
    """A reply that waits for approval (``paused``), or whose resume was claimed and never stored its ending."""

    scope: ScopeSessionContext
    run: RunRecord
    record: PauseRecord


async def load_paused_reply(
    config: Config,
    paths: RuntimePaths,
    identity: ToolExecutionIdentity,
    session_id: str,
) -> PausedReply | None:
    """Read the session's unsettled reply from storage, which every process shares."""
    scope = await run_blocking_until_complete(
        load_scope_session,
        HistoryScope(kind="agent", scope_id=identity.agent_name),
        session_id,
        paths,
        config,
        identity,
    )
    for run in reversed(scope.session.runs if scope.session is not None else []):
        if (
            isinstance(run, RunRecord)
            and run.status in (RunStatus.paused, RunStatus.cancelled)
            and (record := PauseRecord.of(run)) is not None
        ):
            return PausedReply(scope, run, record)
    return None


async def settle_unanswered(paused: PausedReply) -> None:
    """Refuse a further message while a person can still decide a call of the paused reply."""
    now = time.time_ns()
    if waiting := [call for call in paused.record.calls if call.decision is None and now < call.expires_at_ns]:
        names = ", ".join(f"{call.tool_name} ({call.tool_call_id})" for call in waiting)
        msg = f"The conversation waits for approval of {names}; {paused.run.user_id} must resume() it first"
        raise RuntimeError(msg)
