"""Four conversation-aware Matrix message actions for agents."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path  # noqa: TC003 - tool config sync evaluates constructor type hints at runtime.
from threading import Lock
from typing import TYPE_CHECKING, ClassVar, Literal

from mindroom.contacts.parties import personal_room_of
from mindroom.contacts.store import is_contact_room
from mindroom.contacts.turns import contact_room
from mindroom.custom_tools.attachment_helpers import (
    explicit_thread_root,
    resolve_context_thread_id,
    resolve_requested_room_id,
    room_access_allowed,
)
from mindroom.custom_tools.matrix_agent_discovery import CONTACT_STATUS_UNAVAILABLE, available_room_agents
from mindroom.custom_tools.matrix_conversation_operations import MatrixMessageOperationResult, MatrixMessageOperations
from mindroom.custom_tools.matrix_helpers import check_rate_limit
from mindroom.custom_tools.matrix_message_idempotency import (
    MatrixMessageIdempotencyError,
    claim_matrix_message_send,
)
from mindroom.custom_tools.room_read_history import read_room_history_window
from mindroom.custom_tools.thread_link_delivery import link_delivered_thread
from mindroom.custom_tools.tool_payloads import custom_tool_payload, tool_context_or_error
from mindroom.delegation.lifecycle import running_child_run
from mindroom.requester_identity import is_human_requester_id
from mindroom.thread_summary.notices import ThreadSummaryWriteError, validate_thread_summary_text
from mindroom.tool_system.authoring import Toolkit
from mindroom.tool_system.context_scope import current_tool_call

if TYPE_CHECKING:
    from mindroom.config.models import FileAccess
    from mindroom.custom_tools.matrix_message_idempotency import MatrixMessageSendClaim
    from mindroom.custom_tools.room_read_history import RoomReadHistoryWindow
    from mindroom.tool_system.runtime_context import ToolRuntimeContext

__all__ = ["MatrixMessageTools"]

_CONTACT_ROOM_KEY_ERROR = "Error: idempotency_key cannot be used in a contact room"
_CONTACT_ROOM_TITLE_ERROR = "Error: title cannot be used in a contact room"
_CONTACT_TURN_ERROR = (
    "Error: in a contact conversation you can only write to this room, or send a message without recipient or "
    "idempotency_key to your owner's personal room, in its timeline or a new thread"
)


def _human_approved_send() -> bool:
    """The reply can report this exact approved action, but cannot substitute for it."""
    call = current_tool_call()
    return (
        call is not None
        and call.context.human_approved
        and call.arguments.get("action") == "send"
        and (call.function.registered_toolkit, call.function.name) == ("matrix_message", "matrix_message")
    )


def _contact_target_error(
    context: ToolRuntimeContext,
    room_id: str,
    *,
    action: str,
    recipient: str | None,
    thread_id: str | None,
    idempotency_key: str | None,
    title: str | None,
) -> str | None:
    """Return why this turn may not act in ``room_id`` this way, or None when it may.

    A keyed retry into a room that is or was a contact room would deliver a message prepared under outdated rules,
    and a thread title bypasses the contact policy.
    A turn in such a room is a contact turn, even after a removal mid-turn, and beyond its room it may only report to
    its owner's personal room: a recipient, one of the owner's threads, or a key shared with the owner's keyed sends
    would act with the owner's authority.
    """
    config = context.current_config
    paths = context.runtime_paths
    blocked_error = (
        _CONTACT_ROOM_KEY_ERROR
        if idempotency_key is not None
        else (_CONTACT_ROOM_TITLE_ERROR if title is not None else None)
    )
    if blocked_error is not None and (
        contact_room(config, paths, room_id, context.agent_name) is not None
        or is_contact_room(paths, room_id, include_unaccepted_inbound=False)
    ):
        return blocked_error
    contact = contact_room(config, paths, context.room_id, context.agent_name)
    if contact is None or room_id == context.room_id:
        return None
    record, side = contact
    report = action == "send" and recipient is None and idempotency_key is None and thread_id in {None, "room"}
    if report and personal_room_of(config, paths, record.party(side).local_owner) == (context.agent_name, room_id):
        return None
    return _CONTACT_TURN_ERROR


def _subagent_parent_thread_error(
    context: ToolRuntimeContext,
    thread_id: str | None,
    *,
    new_thread: bool,
    workflow: bool,
) -> str | None:
    """Refuse a child send only after its final destination is known."""
    if new_thread or thread_id != context.resolved_thread_id:
        return None
    alternative = (
        '`workflow_peers.send_peer_message(to="script", ...)`' if workflow else "`notify_parent` (toolkit `subagent`)"
    )
    return (
        f"Subagents cannot send to the inherited conversation. Use {alternative} or return a final answer to your caller. "
        "To post separately, use `new_thread=True`."
    )


@dataclass(frozen=True, slots=True)
class _DispatchTarget:
    thread_id: str | None
    room_mode: bool
    starts_thread: bool
    recipient: str | None
    recipient_user_id: str | None
    title: str | None
    history_window: RoomReadHistoryWindow | None = None


async def _resolve_dispatch_target(
    context: ToolRuntimeContext,
    room_id: str,
    *,
    recipient: str | None,
    thread_id: str | None,
    new_thread: bool,
    title: str | None,
    send_claim: MatrixMessageSendClaim | None,
) -> _DispatchTarget | str:
    """Resolve the actual destination, honoring an existing keyed send's stored intent."""
    stored_intent = send_claim.intent if send_claim is not None else None
    if stored_intent is not None:
        recipient = stored_intent.recipient
        thread_id = stored_intent.thread_id
        new_thread = stored_intent.starts_thread
        title = stored_intent.title
    recipient_user_id = None
    # A team member posts from the team's account, so its message follows the team's thread mode.
    room_mode = (
        context.config.get_entity_thread_mode(
            context.recipient,
            context.runtime_paths,
            room_id=room_id,
        )
        == "room"
    )
    if recipient is not None:
        candidates = await available_room_agents(context, room_id)
        if candidates is None:
            return CONTACT_STATUS_UNAVAILABLE
        selected = next((candidate for candidate in candidates if candidate.name == recipient), None)
        if selected is None:
            names = ", ".join(candidate.name for candidate in candidates) or "none"
            return f"Recipient '{recipient}' is not available in this room. Available recipients: {names}."
        recipient_user_id = selected.matrix_user_id
        if stored_intent is not None and recipient_user_id != stored_intent.recipient_user_id:
            return "The original Matrix recipient is no longer available."
        if recipient_user_id == context.client.user_id and not is_human_requester_id(
            context.requester_id,
            context.config,
            context.runtime_paths,
        ):
            return "Self-messaging requires a human requester. Use run_subagent for a fresh self-run in this runtime."
        room_mode = selected.thread_mode == "room"
        if room_mode and (stored_intent is None or stored_intent.event_id is None):
            if new_thread or thread_id not in {None, "room"}:
                return f"Recipient '{recipient}' uses room conversations. Omit new_thread/thread_id or use thread_id=\"room\"."
            thread_id = "room"
    # A replayed keyed send delivers its stored target, so only a new request resolves its thread.
    window = None
    if stored_intent is None and thread_id is not None and thread_id != "room":
        window = await read_room_history_window(context, room_id)
        thread_id = await explicit_thread_root(
            context,
            room_id=room_id,
            thread_id=thread_id,
            read_event_info=None if window.is_unrestricted else window.readable_event_info,
        )
    effective_thread_id = (
        stored_intent.thread_id
        if stored_intent is not None
        else resolve_context_thread_id(
            context,
            room_id=room_id,
            thread_id=thread_id,
            allow_context_fallback=not new_thread,
            room_timeline_sentinel="room",
        )
    )
    starts_thread = new_thread or (
        stored_intent is None and recipient is not None and not room_mode and effective_thread_id is None
    )
    return _DispatchTarget(
        thread_id=effective_thread_id,
        room_mode=(room_mode or thread_id == "room") and not new_thread,
        starts_thread=starts_thread,
        recipient=recipient,
        recipient_user_id=recipient_user_id,
        title=title,
        history_window=window,
    )


def _optional_string(value: str | None, name: str) -> str | None:
    if value is None:
        return None
    if not value.strip():
        msg = f"{name} must be a non-empty string when provided."
        raise ValueError(msg)
    return value.strip()


class MatrixMessageTools(Toolkit):
    """Send, read, edit, and react in the current or an explicitly selected conversation."""

    _rate_limit_lock: ClassVar[Lock] = Lock()
    _recent_actions: ClassVar[dict[tuple[str, str, str], deque[float]]] = defaultdict(deque)
    _RATE_LIMIT_WINDOW_SECONDS: ClassVar[float] = 30.0
    _RATE_LIMIT_MAX_ACTIONS: ClassVar[int] = 12
    _MAX_ATTACHMENTS_PER_CALL: ClassVar[int] = 5
    _DEFAULT_READ_LIMIT: ClassVar[int] = 20
    _MAX_READ_LIMIT: ClassVar[int] = 50

    def __init__(
        self,
        *,
        tool_output_workspace_root: Path | None = None,
        file_access: FileAccess = "workspace",
    ) -> None:
        self._operations = MatrixMessageOperations(
            tool_output_workspace_root=tool_output_workspace_root,
            file_access=file_access,
        )
        super().__init__(name="matrix_message", tools=[self.matrix_message])

    @staticmethod
    def _payload(status: str, **kwargs: object) -> str:
        return custom_tool_payload("matrix_message", status, **kwargs)

    @classmethod
    def _check_rate_limit(cls, context: ToolRuntimeContext, room_id: str, *, weight: int = 1) -> str | None:
        return check_rate_limit(
            lock=cls._rate_limit_lock,
            recent_actions=cls._recent_actions,
            window_seconds=cls._RATE_LIMIT_WINDOW_SECONDS,
            max_actions=cls._RATE_LIMIT_MAX_ACTIONS,
            tool_name="matrix_message",
            context=context,
            room_id=room_id,
            weight=weight,
        )

    async def matrix_message(  # noqa: C901, PLR0911, PLR0912
        self,
        action: Literal["send", "read", "edit", "react"],
        message: str | None = None,
        recipient: str | None = None,
        room_id: str | None = None,
        thread_id: str | None = None,
        new_thread: bool = False,
        title: str | None = None,
        event_id: str | None = None,
        attachments: list[str] | None = None,
        limit: int | None = None,
        idempotency_key: str | None = None,
    ) -> str:
        """Send, read, edit, or react to Matrix messages.

        `send` and `read` default to this conversation; another room never inherits its thread. When a normal Matrix reply is available, use it for text here without a recipient or attachments.

        Set recipient to an agent/team name from matrix_room(action="agents") to request a response, including from yourself for a human requester. Only that recipient is dispatched; without recipient, names in the body do not start agents. Room-mode recipients use the room timeline and cannot accept new_thread or an explicit thread. Sending returns immediately; run_subagent waits for an answer.

        Send text, attachments, or both. attachments is an ordered list of att_* IDs or file paths inside the agent workspace (max 5). Use ./ for a filename starting with att_. Files arrive before recipient dispatch.

        edit/react require event_id; react uses message as emoji (default 👍). Interactive prompts require normal response delivery. Use matrix_room for room details and thread discovery.

        Args:
            action: send, read, edit, or react.
            message: Text to send/edit, or reaction emoji.
            recipient: Agent/team name to request a response from; send only.
            room_id: Room ID, alias, configured room key, or joined-room display name; current room by default.
            thread_id: Thread root ID; current conversation by default, "room" for room timeline.
            new_thread: Start a separate thread; send only, cannot combine with thread_id.
            title: Pinned thread title; send + new_thread only.
            event_id: Message event ID to edit or react to.
            attachments: Ordered att_* IDs or workspace file paths; send only, maximum 5.
            limit: Messages to read, 1-50; default 20.
            idempotency_key: Nonblank key (max 256 characters) for durable text-only send retries.
                Same requester, agent, room, and key replay the first prepared message and target.
                Completed receipts last eight days; pending sends never expire.

        """
        if isinstance(context := tool_context_or_error(self._payload, "Matrix messaging"), str):
            return context
        if idempotency_key is None:
            context = replace(context, config=context.current_config, config_provider=None)
        try:
            recipient = _optional_string(recipient, "recipient")
            thread_id = _optional_string(thread_id, "thread_id")
            event_id = _optional_string(event_id, "event_id")
        except ValueError as exc:
            return self._payload("error", action=action, message=str(exc))
        references = [reference.strip() for reference in attachments or [] if reference.strip()]
        if len(references) > self._MAX_ATTACHMENTS_PER_CALL:
            return self._payload("error", message="attachments cannot exceed 5 per call.")
        if action != "send" and (recipient is not None or new_thread or references):
            return self._payload("error", message="recipient, new_thread, and attachments are only supported for send.")
        if title is not None:
            if action != "send" or not new_thread:
                return self._payload("error", message="title is only supported for send with new_thread=True.")
            try:
                title = validate_thread_summary_text(title, field_name="title")
            except ThreadSummaryWriteError as exc:
                return self._payload("error", action=action, message=str(exc))
        if idempotency_key is not None:
            if not idempotency_key.strip() or len(idempotency_key) > 256:
                return self._payload("error", message="idempotency_key must be nonblank and at most 256 characters.")
            if action != "send" or references:
                return self._payload(
                    "error",
                    message="idempotency_key is only supported for text sends without attachments.",
                )
        if new_thread and thread_id is not None:
            return self._payload("error", message="Use either new_thread=True or thread_id, not both.")
        if event_id is not None and action not in {"edit", "react"}:
            return self._payload("error", message="event_id is only supported for edit and react.")
        resolved_room_id, room_error = await resolve_requested_room_id(context, room_id, contact_room_ok=True)
        if room_error is not None or resolved_room_id is None:
            return self._payload("error", message=room_error)
        try:
            target_error = _contact_target_error(
                context,
                resolved_room_id,
                action=action,
                recipient=recipient,
                thread_id=thread_id,
                idempotency_key=idempotency_key,
                title=title,
            )
            if target_error is not None:
                return self._payload("error", room_id=resolved_room_id, message=target_error)
            allowed = await room_access_allowed(context, resolved_room_id, contact_room_ok=True)
        except (OSError, ValueError):
            return self._payload("error", room_id=resolved_room_id, message=CONTACT_STATUS_UNAVAILABLE)
        if not allowed:
            return self._payload("error", room_id=resolved_room_id, message="Not authorized to access the target room.")
        dispatch = partial(
            self._dispatch_action,
            action=action,
            message=message,
            recipient=recipient,
            room_id=resolved_room_id,
            thread_id=thread_id,
            new_thread=new_thread,
            title=title,
            event_id=event_id,
            attachments=references,
            limit=limit,
        )
        first_delivery = True
        if idempotency_key is None:
            result = await dispatch(context)
        else:
            try:
                async with claim_matrix_message_send(context, resolved_room_id, idempotency_key) as claim:
                    context = claim.context
                    first_delivery = claim.intent is None  # Pending and completed replays both skip pairing.
                    result = await dispatch(context, send_claim=claim)
            except (MatrixMessageIdempotencyError, OSError, ValueError) as exc:
                return self._payload("error", action="send", room_id=resolved_room_id, message=str(exc))
        # The receipt is durable and the store lock is released before any optional marker I/O.
        if (
            action == "send"
            and first_delivery
            and result.status == "ok"
            and isinstance(delivered_thread_id := result.fields.get("thread_id"), str)
            and isinstance(delivered_event_id := result.fields.get("event_id"), str)
        ):
            await link_delivered_thread(
                context,
                room_id=resolved_room_id,
                thread_id=delivered_thread_id,
                event_id=delivered_event_id,
            )
        return self._payload(result.status, **result.fields)

    async def _dispatch_action(
        self,
        context: ToolRuntimeContext,
        *,
        action: str,
        message: str | None,
        recipient: str | None,
        room_id: str,
        thread_id: str | None,
        new_thread: bool,
        title: str | None,
        event_id: str | None,
        attachments: list[str],
        limit: int | None,
        send_claim: MatrixMessageSendClaim | None = None,
    ) -> MatrixMessageOperationResult:
        child = running_child_run() if action == "send" and room_id == context.room_id else None
        rate_limit = partial(self._check_rate_limit, context, room_id, weight=1 + len(attachments))
        # Keep the original rate-limit order except where a child's final target must be checked first.
        if child is None and (error := rate_limit()) is not None:
            return MatrixMessageOperationResult("error", {"room_id": room_id, "message": error})
        if action == "read" and room_id == context.room_id and thread_id == context.resolved_thread_id:
            # The active root is already canonical; use the same path as an implicit current-thread read.
            thread_id = None
        target = await _resolve_dispatch_target(
            context,
            room_id,
            recipient=recipient,
            thread_id=thread_id,
            new_thread=new_thread,
            title=title,
            send_claim=send_claim,
        )
        if isinstance(target, str):
            return MatrixMessageOperationResult("error", {"message": target})
        if (
            child is not None
            and (
                error := _subagent_parent_thread_error(
                    context,
                    target.thread_id,
                    new_thread=target.starts_thread,
                    workflow=child.child.workflow_run_id is not None,
                )
                or rate_limit()
            )
            is not None
        ):
            return MatrixMessageOperationResult("error", {"room_id": room_id, "message": error})
        # Opening a claim hasn't prepared a send yet. Honor already prepared sends, including pending retries.
        if (
            action == "send"
            and context.matrix_reply_available
            and room_id == context.room_id
            and not target.starts_thread
            and target.thread_id == context.resolved_thread_id
            and target.recipient_user_id is None
            and not attachments
            and (send_claim is None or send_claim.intent is None)
            and not _human_approved_send()
        ):
            return MatrixMessageOperationResult(
                "error",
                {
                    "action": action,
                    "room_id": room_id,
                    "message": 'Write the message directly in your normal response instead of calling matrix_message(action="send").',
                },
            )
        return await self._operations.dispatch_action(
            context,
            action=action,
            message=message,
            attachments=attachments,
            room_id=room_id,
            event_id=event_id,
            thread_id=target.thread_id,
            recipient_user_id=target.recipient_user_id,
            room_mode=target.room_mode,
            new_thread=target.starts_thread,
            send_claim=send_claim,
            recipient_name=target.recipient,
            title=target.title,
            history_window=target.history_window,
            read_limit=max(1, min(limit if limit is not None else self._DEFAULT_READ_LIMIT, self._MAX_READ_LIMIT)),
        )
