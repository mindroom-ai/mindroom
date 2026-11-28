"""A child-only tool for private updates and attachment handoffs to its immediate caller."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Literal

from mindroom.delegation.lifecycle import running_child_run
from mindroom.delegation.parent_updates import (
    MAX_ATTACHMENTS_PER_NOTIFY,
    record_parent_update,
    scoped_parent_attachment,
)
from mindroom.delegation.state import child_execution_identity
from mindroom.tool_jobs.control import current_job_id
from mindroom.tool_jobs.runtime import get_background_runtime
from mindroom.tool_system.authoring import Toolkit
from mindroom.tool_system.runtime_context import (
    attachment_id_available_in_tool_runtime_context,
    get_tool_runtime_context,
)

if TYPE_CHECKING:
    from mindroom.delegation.lifecycle import ChildRunObservation
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity


class SubagentParentTools(Toolkit):
    """Notify the parent without using the inherited Matrix conversation."""

    def __init__(self, observation: ChildRunObservation) -> None:
        self._observation = observation
        self._owner = child_execution_identity(observation.child)
        super().__init__(name="subagent", tools=[self.notify_parent])

    @classmethod
    def build(cls, *, enabled: bool) -> SubagentParentTools | None:
        """Build only for a live delegated child, not for workflow nodes."""
        obs = running_child_run()
        return cls(obs) if enabled and obs is not None and obs.child.workflow_run_id is None else None

    def matches_caller(self, owner: ToolExecutionIdentity) -> bool:
        """Authorize only the tool's live, bound child execution."""
        return running_child_run() is self._observation and self._owner == owner

    async def notify_parent(
        self,
        message: str = "",
        attachment_ids: list[str] | None = None,
        kind: Literal["update", "blocker"] = "update",
    ) -> str:
        """Privately send a progress update, urgent blocker, or registered attachment IDs to your caller."""
        obs = self._observation
        if not self.matches_caller(child_execution_identity(obs.child)):
            return "notify_parent is only available to its bound subagent."
        ids = tuple(dict.fromkeys(aid.strip() for aid in attachment_ids or ()))
        if kind not in ("update", "blocker") or not (message.strip() or ids):
            return 'Provide a message or attachment IDs, and use kind="update" or "blocker".'
        if len(ids) > MAX_ATTACHMENTS_PER_NOTIFY:
            return f"Pass at most {MAX_ATTACHMENTS_PER_NOTIFY} attachment IDs per notification."
        context = get_tool_runtime_context()
        for aid in ids:
            if (
                context is None
                or not attachment_id_available_in_tool_runtime_context(context, aid)
                or scoped_parent_attachment(
                    aid,
                    storage_path=context.storage_path,
                    room_id=context.room_id,
                    thread_id=context.resolved_thread_id,
                )
                is None
            ):
                return f"Attachment {aid!r} must be available to you and retained in this conversation; use attachment(register)."
        update = None
        if (
            obs.parent is None
            and obs.child.depth == 1
            and context is not None
            and (job_id := current_job_id())
            and (runtime := get_background_runtime(context.runtime_paths)) is not None
        ):
            update = await runtime.record_parent_update(
                job_id,
                delegation_id=obs.child.delegation_id,
                message=message,
                attachment_ids=ids,
                kind=kind,
            )
        delivery = "parent_job"
        if update is None:
            obs.parent_channel, update = record_parent_update(
                obs.parent_channel,
                message=message,
                attachment_ids=ids,
                kind=kind,
                created_at=datetime.now(UTC).isoformat(),
            )
            delivery = "on_return"
        return json.dumps(
            {"status": "recorded", "seq": update.seq, "kind": kind, "attachment_ids": ids, "delivery": delivery},
        )
