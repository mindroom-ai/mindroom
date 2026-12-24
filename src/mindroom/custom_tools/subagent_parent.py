"""Private communication tools for a subagent and its conversation."""

from __future__ import annotations

import asyncio
import json
from dataclasses import asdict
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Literal

from mindroom.delegation.lifecycle import running_child_run
from mindroom.delegation.parent_updates import (
    MAX_ATTACHMENTS_PER_NOTIFY,
    record_parent_update,
    scoped_parent_attachment,
)
from mindroom.delegation.state import child_execution_identity, subagent_starter
from mindroom.delegation.steering import (
    MAX_PENDING_STEERS,
    MAX_STEERING_CHARS,
    MAX_TOTAL_STEERS_PER_TURN,
    STEERING_UNAVAILABLE,
    SteeringReceipt,
    valid_steering_id,
)
from mindroom.tool_jobs.background_after import validate_wait_seconds
from mindroom.tool_jobs.control import current_job_id
from mindroom.tool_jobs.instances import get_background_runtime
from mindroom.tool_jobs.runtime import validate_job_list_bounds
from mindroom.tool_system.authoring import Toolkit
from mindroom.tool_system.context_scope import get_tool_runtime_context
from mindroom.tool_system.runtime_context import attachment_id_available_in_tool_runtime_context

if TYPE_CHECKING:
    from mindroom.delegation.lifecycle import ChildRunObservation
    from mindroom.delegation.steering import SteeringChannel
    from mindroom.tool_jobs.runtime import BackgroundJob
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

__all__ = ["SubagentParentTools"]


class SubagentParentTools(Toolkit):
    """Talk to your parent or peers without posting in Matrix."""

    def __init__(self, observation: ChildRunObservation) -> None:
        self._observation = observation
        self._owner = child_execution_identity(observation.child)
        self._channel = observation.steering
        self._peer_runtime = observation.peer_runtime
        peers = (self.list_peers, self.send_peer_message, self.wait_for_peer_message) if self._peer_runtime else ()
        super().__init__(name="subagent", tools=(self.notify_parent, *peers))

    @classmethod
    def build(cls, *, enabled: bool) -> SubagentParentTools | None:
        """Build only for a live delegated child, not for workflow nodes."""
        obs = running_child_run()
        return cls(obs) if enabled and obs is not None and obs.child.workflow_run_id is None else None

    def matches_caller(self, owner: ToolExecutionIdentity) -> bool:
        """Authorize only the tool's live, bound child execution."""
        return running_child_run() is self._observation and self._owner == owner

    def _peer_jobs(self, prefix: str = "") -> list[tuple[BackgroundJob, SteeringChannel | None]]:
        channel, job_id = self._channel, current_job_id()
        if channel is None or self._peer_runtime is None or not job_id or not self.matches_caller(self._owner):
            return []
        return self._peer_runtime.peer_jobs(job_id, channel.storage_root, prefix=prefix)

    async def list_peers(self, limit: int = 20, offset: int = 0) -> str:
        """List other running subagents in this conversation, newest first."""
        validate_job_list_bounds(limit, offset)
        return json.dumps(
            {
                "peers": [
                    {
                        "id": channel.subagent_id,
                        "agent": channel.child_agent_name,
                        "title": job.adapter["child"].get("title", ""),
                        "started_by": channel.started_by,
                        "state": "awaiting_approval"
                        if job.status == "awaiting_approval"
                        else "waiting"
                        if channel.waits
                        else "working",
                    }
                    for job, channel in self._peer_jobs()[offset : offset + limit]
                    if channel is not None
                ],
            },
        )

    async def send_peer_message(self, to: str, text: str) -> str:  # noqa: PLR0911 - Return each refusal directly.
        """Queue text for a peer's next request. Use its ID or a unique prefix of at least 8 hex characters."""
        if not 0 < len(text.strip()) <= MAX_STEERING_CHARS:
            return f"Provide 1 to {MAX_STEERING_CHARS} characters of text."
        peers = self._peer_jobs(to) if valid_steering_id(to) else []
        peers = [pair for pair in peers if pair[1] is not None] or peers
        if not peers:
            return STEERING_UNAVAILABLE
        if len(peers) > 1:
            return f'Subagent ID prefix "{to}" matches several peers. Pass the full ID.'
        job, channel = peers[0]
        child = self._observation.child
        if channel is not None:
            outcome = channel.enqueue(
                text,
                sender_id=child.subagent_id,
                sender_agent=child.child_agent_name,
                sender_title=child.title,
            )
            if isinstance(outcome, SteeringReceipt):
                return json.dumps({"status": "queued", **asdict(outcome)})
            if outcome == "full":
                return f"You already have {MAX_PENDING_STEERS} pending messages for this peer."
            if outcome == "limit":
                return f"You reached the limit of {MAX_TOTAL_STEERS_PER_TURN} messages for this peer's turn."
        starter = subagent_starter(job.owner.session_id, job.depth)
        return (
            f"Subagent {job.adapter['child']['subagent_id']} no longer runs. Its starter ({starter}) can continue it."
        )

    async def wait_for_peer_message(self, wait_seconds: float) -> str:
        """Wait for a message or a positive, finite timeout. If you have running children, use job(action="wait")."""
        seconds = validate_wait_seconds(wait_seconds, argument="wait_seconds")
        if not seconds:
            return "Pass a positive, finite wait_seconds."
        if (channel := self._channel) is None or self._peer_runtime is None or not self.matches_caller(self._owner):
            return STEERING_UNAVAILABLE
        try:
            with channel.waiting():
                async with asyncio.timeout(seconds):
                    await channel.released.wait()
        except TimeoutError:
            return "No message arrived before the timeout."
        return "A message is queued for your next request."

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
                or scoped_parent_attachment(context, aid) is None
            ):
                return f"Attachment {aid!r} must be available to you and retained in this conversation; use attachment(register)."
        update = None
        if (
            context is not None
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
