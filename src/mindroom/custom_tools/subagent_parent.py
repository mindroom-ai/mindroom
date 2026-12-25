"""Private communication tools for a subagent and its conversation."""

from __future__ import annotations

import asyncio
import json
from dataclasses import asdict
from datetime import UTC, datetime
from itertools import islice
from typing import TYPE_CHECKING, Literal

from mindroom.delegation.lifecycle import running_child_run
from mindroom.delegation.parent_updates import (
    MAX_ATTACHMENTS_PER_NOTIFY,
    record_parent_update,
    scoped_parent_attachment,
)
from mindroom.delegation.state import child_execution_identity
from mindroom.delegation.steering import (
    MAX_PENDING_STEERS,
    MAX_STEERING_CHARS,
    MAX_TOTAL_STEERS_PER_TURN,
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
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

__all__ = ["SubagentParentTools"]

_PEER_UNAVAILABLE = "No running subagent here has that ID. Use list_peers. If it ended, its starter can continue it."
_PEER_UNBOUND = "Peer tools are only available to their bound subagent."


class SubagentParentTools(Toolkit):
    """Talk to your parent or peers without posting in Matrix."""

    def __init__(self, observation: ChildRunObservation) -> None:
        self._observation = observation
        self._owner = child_execution_identity(observation.child)
        peers = (self.list_peers, self.send_peer_message, self.wait_for_peer_message) if observation.steering else ()
        super().__init__(name="subagent", tools=(self.notify_parent, *peers))

    @classmethod
    def build(cls, *, enabled: bool) -> SubagentParentTools | None:
        """Build only for a live delegated child, not for workflow nodes."""
        obs = running_child_run()
        return cls(obs) if enabled and obs is not None and obs.child.workflow_run_id is None else None

    def matches_caller(self, owner: ToolExecutionIdentity) -> bool:
        """Authorize only the tool's live, bound child execution."""
        return running_child_run() is self._observation and self._owner == owner

    def _peer_channel(self) -> SteeringChannel | None:
        return self._observation.steering if running_child_run() is self._observation else None

    async def list_peers(self, limit: int = 20, offset: int = 0) -> str:
        """List the other subagents running in this conversation, newest first, and your own ID."""
        validate_job_list_bounds(limit, offset)
        if (sender := self._peer_channel()) is None:
            return _PEER_UNBOUND
        peers = islice(sender.peers(""), offset, offset + limit)
        rows = [
            {
                "id": peer.subagent_id,
                "agent": peer.child_agent_name,
                "title": peer.title,
                "started_by": peer.started_by,
                "state": peer.child_status,
            }
            for peer in peers
        ]
        return json.dumps({"you": {"id": sender.subagent_id, "started_by": sender.started_by}, "peers": rows})

    async def send_peer_message(self, to: str, text: str) -> str:
        """Send a private message to another running subagent. It arrives before its next step; queued does not mean read.

        Args:
            to: An `id` from `list_peers`, not a name, or a unique prefix of at least 8 characters.
            text: The message.

        """
        if not 0 < len(text.strip()) <= MAX_STEERING_CHARS:
            return f"Provide 1 to {MAX_STEERING_CHARS} characters of text."
        sender = self._peer_channel()
        peers = list(islice(sender.peers(to), 2)) if sender is not None and valid_steering_id(to) else []
        if not peers:
            return _PEER_UNAVAILABLE
        if len(peers) > 1:
            return f'Subagent ID prefix "{to}" matches several peers. Pass the full ID.'
        outcome = peers[0].enqueue(text, sender=sender)
        if isinstance(outcome, SteeringReceipt):
            return json.dumps({"status": "queued", **asdict(outcome)})
        return {
            "closed": _PEER_UNAVAILABLE,
            "full": f"You already have {MAX_PENDING_STEERS} pending messages for this peer.",
            "limit": f"You reached the limit of {MAX_TOTAL_STEERS_PER_TURN} messages for this peer's turn.",
        }[outcome]

    async def wait_for_peer_message(self, wait_seconds: float) -> str:
        """Wait until a message from another subagent arrives or `wait_seconds` pass. You read it in your next step.

        Messages also arrive without waiting, so wait only when you have nothing else to do.
        If you have running subagents of your own, use `job(action="wait")` instead.
        """
        seconds = validate_wait_seconds(wait_seconds, argument="wait_seconds")
        if not seconds:
            return "Pass a positive, finite wait_seconds."
        if (channel := self._peer_channel()) is None:
            return _PEER_UNBOUND
        try:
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
