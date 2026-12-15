"""Conversation-level Matrix operations used by model-facing Matrix tools."""

from __future__ import annotations

import asyncio
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import nio

from mindroom.attachments.storage import AttachmentRecord
from mindroom.constants import ATTACHMENT_IDS_KEY, ORIGINAL_SENDER_KEY, SKIP_MENTIONS_KEY, SOURCE_KIND_KEY
from mindroom.contacts.policy import ContactVerdict, check_contact_message
from mindroom.contacts.turns import contact_room
from mindroom.custom_tools.attachments import (
    resolve_send_attachment,
    send_resolved_attachments,
)
from mindroom.custom_tools.matrix_message_idempotency import MatrixMessageIdempotencyError
from mindroom.custom_tools.matrix_message_origin import prepare_origin, publish_origin
from mindroom.custom_tools.room_read_history import read_room_history_window
from mindroom.dispatch_source import TRUSTED_INTERNAL_RELAY_SOURCE_KIND
from mindroom.interactive import parse_and_format_interactive
from mindroom.logging_config import get_logger
from mindroom.matrix.client_delivery import edit_message_result, send_message_result, send_room_event_result
from mindroom.matrix.client_visible_messages import (
    is_visible_room_message,
    message_preview,
    resolve_latest_visible_messages,
    resolve_latest_visible_polls,
    trusted_visible_sender_ids,
)
from mindroom.matrix.conversation_reads import complete_thread_history
from mindroom.matrix.event_types import POLL_START_EVENT_TYPES, VISIBLE_MESSAGE_EVENT_TYPES
from mindroom.matrix.guarded_rooms import allowed_send
from mindroom.matrix.inline_media import strip_inline_media_from_content
from mindroom.matrix.mentions import room_message_formatter
from mindroom.matrix.message_builder import build_reaction_content
from mindroom.matrix.provenance import TurnOutput
from mindroom.matrix.thread_fork_access import authorize_cross_room_fork_access
from mindroom.matrix.thread_forks import with_fork_prefix
from mindroom.matrix.thread_links import Endpoint
from mindroom.matrix_content_keys import STREAM_VISIBLE_BODY_KEY, SUPPRESS_PUSH_KEY
from mindroom.requester_identity import is_human_requester_id
from mindroom.thread_summary.notices import set_initial_thread_summary
from mindroom.tool_system.events import body_without_tool_markers, has_tool_trace, strip_visible_tool_markers
from mindroom.turn_restrictions import TurnRestrictions

if TYPE_CHECKING:
    from collections.abc import Sequence
    from contextlib import AbstractContextManager
    from pathlib import Path

    from mindroom.config.models import FileAccess
    from mindroom.custom_tools.matrix_message_idempotency import MatrixMessageSendClaim
    from mindroom.custom_tools.room_read_history import RoomReadHistoryWindow
    from mindroom.matrix.client_visible_messages import ResolvedVisibleMessage
    from mindroom.matrix.runtime_media import RuntimeEncryptedMediaAttachment
    from mindroom.tool_system.runtime_context import ToolRuntimeContext

__all__ = ["MatrixMessageOperationResult", "MatrixMessageOperations"]

logger = get_logger(__name__)

_DIRECT_INTERACTIVE_ERROR = "Interactive prompts are only supported in normal agent responses."
_CONTACT_TEXT_ONLY_ERROR = "Error: contact rooms accept text only"


def _message_payload(
    message: ResolvedVisibleMessage,
    *,
    room_id: str | None = None,
) -> dict[str, object]:
    """Return one message for the agent, with its text free of tool display markers."""
    payload = message.to_dict()
    if room_id is not None and message.room_id not in (None, room_id):
        payload = {**payload, "room_id": message.room_id}
    stripped = strip_inline_media_from_content(message.content)
    if not has_tool_trace(message.content):
        return {**payload, "content": stripped} if stripped is not message.content else payload
    body = strip_visible_tool_markers(message.body)
    # The rendered HTML and the streaming canonical body repeat the markers, and the plain body carries the text.
    dropped = {"format", "formatted_body", STREAM_VISIBLE_BODY_KEY}
    content = {key: value for key, value in stripped.items() if key not in dropped}
    content["body"] = strip_visible_tool_markers(str(content.get("body", "")))
    return {**payload, "body": body, "content": content}


@dataclass(frozen=True)
class MatrixMessageOperationResult:
    """Structured result produced before tool-specific JSON serialization."""

    status: Literal["ok", "error"]
    fields: dict[str, object]


@dataclass
class _MessageSendState:
    """Delivered event IDs retained even when a later part of one send fails."""

    room_id: str
    thread_id: str | None
    event_id: str | None = None
    attachment_event_ids: list[str] = field(default_factory=list)
    resolved_attachment_ids: list[str] = field(default_factory=list)
    newly_registered_attachment_ids: list[str] = field(default_factory=list)


def _contact_policy_fields(verdict: ContactVerdict | None, done: str) -> dict[str, str]:
    """Return the result fields that tell the agent the contact policy changed what went out, and to what."""
    if verdict is None or not verdict.rewritten:
        return {}
    return {"note": f"{done} (changed by the contact policy)", "sent_text": verdict.text}


def _policy_approved(verdict: ContactVerdict | None) -> AbstractContextManager[None]:
    """Return the scope a send runs in: one that reaches the turn's guarded contact room once the policy approved it."""
    return allowed_send() if verdict is not None else nullcontext()


def _format_direct_text(text: str) -> str | None:
    """Format plain direct-tool text, rejecting prompts without durable ownership."""
    response = parse_and_format_interactive(text, extract_mapping=True)
    return response.formatted_text if response.interactive_metadata is None else None


class MatrixMessageOperations:
    """Run Matrix message operations below the model-facing tool adapter."""

    def __init__(
        self,
        *,
        tool_output_workspace_root: Path | None = None,
        file_access: FileAccess = "workspace",
    ) -> None:
        self._tool_output_workspace_root = tool_output_workspace_root
        self._file_access = file_access

    @staticmethod
    def _result(status: Literal["ok", "error"], **kwargs: object) -> MatrixMessageOperationResult:
        return MatrixMessageOperationResult(status=status, fields=kwargs)

    async def _contact_gate(
        self,
        context: ToolRuntimeContext,
        *,
        action: Literal["send", "edit", "react"],
        room_id: str,
        thread_id: str | None,
        text: str | None,
        text_only: bool,
    ) -> ContactVerdict | MatrixMessageOperationResult | None:
        """Run the contact policy on a message into a contact room of this agent, before anything is sent or stored.

        Return None for any other room, the verdict whose text to send, or the result that stops the message.
        A removed contact's room takes nothing more, even from a turn that started before the removal or a message
        whose policy check was still running.
        """
        contact = contact_room(context.current_config, context.runtime_paths, room_id, context.agent_name)
        if contact is None:
            return None
        record, side = contact
        removed = self._result(
            "error",
            action=action,
            room_id=room_id,
            message=f"Error: contact {record.id} was removed, so nothing more can be sent into its room",
        )
        if record.status != "active":
            return removed
        if text is None or not text_only:
            return self._result("error", action=action, room_id=room_id, message=_CONTACT_TEXT_ONLY_ERROR)
        verdict = await check_contact_message(
            context,
            record,
            side,
            room_id=room_id,
            thread_id=thread_id,
            text=text,
            adds_message=action == "send",
        )
        current = contact_room(context.current_config, context.runtime_paths, room_id, context.agent_name)
        if current is None or current[0].status != "active":
            return removed
        if verdict.action == "send":
            return verdict
        retry = " Revise the message and send it again." if verdict.action == "revise" else ""
        return self._result("error", action=action, room_id=room_id, message=f"Not sent: {verdict.feedback}{retry}")

    async def _send_matrix_text(
        self,
        context: ToolRuntimeContext,
        *,
        room_id: str,
        text: str,
        thread_id: str | None,
        recipient_user_id: str | None,
        known_latest_thread_event_id: str | None = None,
        attachment_ids: list[str] | None = None,
        send_claim: MatrixMessageSendClaim | None = None,
        recipient_name: str | None = None,
        starts_thread: bool = False,
        title: str | None = None,
        attach_origin: bool = True,
    ) -> str | None:
        latest_thread_event_id = await context.conversation_reader.latest_thread_event_id(
            room_id=room_id,
            thread_id=thread_id,
            known_latest_thread_event_id=known_latest_thread_event_id,
        )
        extra_content: dict[str, Any] = {}
        acting_requester = None
        if recipient_user_id is None:
            extra_content[SKIP_MENTIONS_KEY] = True
        else:
            extra_content[SUPPRESS_PUSH_KEY] = True
            if context.requester_id != context.client.user_id and is_human_requester_id(
                context.requester_id,
                context.config,
                context.runtime_paths,
            ):
                extra_content[ORIGINAL_SENDER_KEY] = context.requester_id
                extra_content[SOURCE_KIND_KEY] = TRUSTED_INTERNAL_RELAY_SOURCE_KIND
            elif context.requester_id in context.config.bot_accounts:
                # Name a bot-account requester the way ordinary agent replies do, so the recipient checks its access.
                acting_requester = context.requester_id
        if attachment_ids:
            extra_content[ATTACHMENT_IDS_KEY] = attachment_ids
        origin_content, remote_origin = (
            await prepare_origin(
                context,
                room_id,
                thread_id,
                starts_thread=starts_thread,
            )
            if attach_origin
            else ({}, None)
        )
        extra_content.update(origin_content)
        content = room_message_formatter(context.client, room_id, context.config, context.runtime_paths)(
            f"{recipient_user_id} {text}".strip() if recipient_user_id else text,
            thread_event_id=thread_id,
            latest_thread_event_id=latest_thread_event_id,
            extra_content=extra_content or None,
        )
        if recipient_user_id is not None:
            # Formatting also finds names in quoted task text. Only the explicit
            # recipient should dispatch, regardless of those incidental mentions.
            content["m.mentions"] = {"user_ids": [recipient_user_id]}
        provenance = TurnOutput(context.turn_restrictions, acting_requester=acting_requester)
        if send_claim is not None:
            await send_claim.prepare(
                content,
                provenance=provenance,
                recipient=recipient_name,
                recipient_user_id=recipient_user_id,
                thread_id=thread_id,
                starts_thread=starts_thread,
                title=title,
                remote_origin=remote_origin,
            )
            event_id, _ = await send_claim.deliver()
            assert send_claim.intent is not None
            await publish_origin(
                context,
                remote_origin,
                Endpoint(room_id, thread_id or event_id),
                event_id,
                transaction_id=f"{send_claim.intent.transaction_id}-origin",
            )
            return event_id
        delivered = await send_message_result(context.client, room_id, content, provenance=provenance)
        if delivered is None:
            return None
        await publish_origin(
            context,
            remote_origin,
            Endpoint(room_id, thread_id or delivered.event_id),
            delivered.event_id,
        )
        return delivered.event_id

    async def _send_message_attachments(
        self,
        context: ToolRuntimeContext,
        state: _MessageSendState,
        attachments: list[AttachmentRecord | RuntimeEncryptedMediaAttachment],
        *,
        room_mode: bool,
        needs_thread: bool,
        suppress_push: bool = False,
        attach_origin: bool = False,
    ) -> str | None:
        thread_id = state.thread_id
        starts = thread_id is None and not room_mode and (needs_thread or len(attachments) > 1)
        origin_content, remote_origin = (
            await prepare_origin(context, state.room_id, thread_id, starts_thread=starts)
            if attach_origin
            else ({}, None)
        )
        if thread_id is None and not room_mode:
            if state.event_id is not None:
                thread_id = state.event_id
            elif needs_thread or len(attachments) > 1:
                first_ids, error = await send_resolved_attachments(
                    context,
                    room_id=state.room_id,
                    thread_id=None,
                    attachments=attachments[:1],
                    suppress_push=suppress_push,
                    first_message_content=origin_content or None,
                )
                state.attachment_event_ids.extend(first_ids)
                if error is not None or not first_ids:
                    return error or "Failed to send the first attachment."
                thread_id = first_ids[0]
                await publish_origin(context, remote_origin, Endpoint(state.room_id, thread_id), thread_id)
                origin_content, remote_origin = {}, None
                attachments = attachments[1:]
        state.thread_id = thread_id
        if attachments:
            sent_ids, error = await send_resolved_attachments(
                context,
                room_id=state.room_id,
                thread_id=thread_id,
                attachments=attachments,
                known_latest_thread_event_id=(
                    state.attachment_event_ids[-1] if state.attachment_event_ids else state.event_id
                ),
                suppress_push=suppress_push,
                first_message_content=origin_content or None,
            )
            if sent_ids:
                event_id = sent_ids[0]
                await publish_origin(context, remote_origin, Endpoint(state.room_id, thread_id or event_id), event_id)
            state.attachment_event_ids.extend(sent_ids)
            return error
        return None

    async def _apply_initial_title(
        self,
        context: ToolRuntimeContext,
        *,
        room_id: str,
        thread_id: str,
        title: str,
        message_count: int,
        known_latest_thread_event_id: str | None,
        send_claim: MatrixMessageSendClaim | None = None,
    ) -> dict[str, object]:
        intent = send_claim.intent if send_claim is not None else None
        if intent is not None and intent.title_event_id is not None:
            return {"title": title, "title_event_id": intent.title_event_id}
        restrictions = TurnRestrictions.combine(
            (context.turn_restrictions, None if intent is None else intent.title_denials),
        )
        timeout_scope = asyncio.timeout(send_claim.title_timeout_seconds) if send_claim is not None else nullcontext()
        try:
            async with timeout_scope:
                written = await set_initial_thread_summary(
                    context.client,
                    room_id,
                    thread_id,
                    title,
                    provenance=TurnOutput(restrictions),
                    message_count=message_count,
                    conversation_reader=context.conversation_reader,
                    known_latest_thread_event_id=known_latest_thread_event_id,
                    transaction_id=f"{intent.transaction_id}-title" if intent is not None else None,
                    already_normalized=True,
                )
        except Exception as exc:
            error_detail = (
                "timed out" if isinstance(exc, TimeoutError) and not str(exc) else (str(exc) or type(exc).__name__)
            )
            logger.warning(
                "Failed to set initial thread title",
                room_id=room_id,
                thread_id=thread_id,
                error=error_detail,
            )
            return {"warning": f"Message sent, but failed to set thread title: {error_detail}"}
        if send_claim is not None:
            try:
                await send_claim.record_title(written.event_id)
            except (MatrixMessageIdempotencyError, OSError, ValueError) as exc:
                logger.warning(
                    "Failed to record initial thread title receipt",
                    room_id=room_id,
                    thread_id=thread_id,
                    title_event_id=written.event_id,
                    error=str(exc),
                )
        return {"title": written.summary, "title_event_id": written.event_id}

    async def _complete_send(
        self,
        context: ToolRuntimeContext,
        state: _MessageSendState,
        *,
        title: str | None,
        message_count: int,
        latest_event_id: str | None,
        send_claim: MatrixMessageSendClaim | None = None,
        contact_verdict: ContactVerdict | None = None,
    ) -> MatrixMessageOperationResult:
        title_fields = (
            await self._apply_initial_title(
                context,
                room_id=state.room_id,
                thread_id=state.thread_id,
                title=title,
                message_count=message_count,
                known_latest_thread_event_id=latest_event_id,
                send_claim=send_claim,
            )
            if title is not None and state.thread_id is not None
            else {}
        )
        return self._result(
            "ok",
            action="send",
            **asdict(state),
            **_contact_policy_fields(contact_verdict, "Sent"),
            **title_fields,
        )

    async def _message_send(  # noqa: C901, PLR0911, PLR0912
        self,
        context: ToolRuntimeContext,
        *,
        message: str | None,
        attachments: list[str],
        room_id: str,
        thread_id: str | None,
        recipient_user_id: str | None,
        room_mode: bool,
        new_thread: bool,
        send_claim: MatrixMessageSendClaim | None = None,
        recipient_name: str | None = None,
        title: str | None = None,
    ) -> MatrixMessageOperationResult:
        if send_claim is not None and send_claim.intent is not None:
            event_id, resolved_thread_id = await send_claim.deliver(replay=True)
            if resolved_thread_id is not None:
                await publish_origin(
                    context,
                    send_claim.intent.remote_origin,
                    Endpoint(room_id, resolved_thread_id),
                    event_id,
                    transaction_id=f"{send_claim.intent.transaction_id}-origin",
                )
            return await self._complete_send(
                context,
                _MessageSendState(room_id=room_id, thread_id=resolved_thread_id, event_id=event_id),
                title=send_claim.intent.title,
                message_count=1,
                latest_event_id=event_id,
                send_claim=send_claim,
            )
        text = (message or "").strip() or None
        if text is None and not attachments:
            return self._result("error", action="send", message="Provide message, attachments, or both.")
        if text is not None:
            text = _format_direct_text(text)
            if text is None:
                return self._result("error", action="send", room_id=room_id, message=_DIRECT_INTERACTIVE_ERROR)
        contact_verdict = await self._contact_gate(
            context,
            action="send",
            room_id=room_id,
            thread_id=thread_id,
            text=text,
            text_only=not attachments,
        )
        if isinstance(contact_verdict, MatrixMessageOperationResult):
            return contact_verdict
        if contact_verdict is not None:
            text = contact_verdict.text

        state = _MessageSendState(room_id=room_id, thread_id=thread_id)
        resolved: list[AttachmentRecord | RuntimeEncryptedMediaAttachment] = []
        for reference in attachments:
            resolution = resolve_send_attachment(
                context,
                reference,
                workspace_root=self._tool_output_workspace_root,
                file_access=self._file_access,
            )
            if isinstance(resolution, str):
                return self._result("error", action="send", message=resolution, **asdict(state))
            attachment, newly_registered = resolution
            resolved.append(attachment)
            state.resolved_attachment_ids.append(attachment.attachment_id)
            if newly_registered:
                state.newly_registered_attachment_ids.append(attachment.attachment_id)

        if (
            recipient_user_id is not None
            and room_mode
            and any(not isinstance(file, AttachmentRecord) for file in resolved)
        ):
            return self._result(
                "error",
                action="send",
                message="Turn-scoped media requires a threaded recipient conversation. Use new_thread=True with a thread-mode recipient, or send a registered local file.",
                **asdict(state),
            )

        # An agent must receive the files before the message that dispatches it.
        media_starts_thread = (
            recipient_user_id is not None and bool(resolved) and state.thread_id is None and not room_mode
        )
        if recipient_user_id is not None and resolved:
            error = await self._send_message_attachments(
                context,
                state,
                resolved,
                room_mode=room_mode,
                needs_thread=True,
                suppress_push=True,
                attach_origin=media_starts_thread,
            )
            if error is not None:
                return self._result("error", action="send", message=error, **asdict(state))
        sent_text = text is not None or recipient_user_id is not None
        if sent_text:
            text_starts_thread = state.thread_id is None and (
                new_thread or (not room_mode and (recipient_user_id is not None or bool(resolved)))
            )
            with _policy_approved(contact_verdict):
                state.event_id = await self._send_matrix_text(
                    context,
                    room_id=room_id,
                    text=text or "",
                    send_claim=send_claim,
                    recipient_name=recipient_name,
                    starts_thread=text_starts_thread,
                    thread_id=state.thread_id,
                    recipient_user_id=recipient_user_id,
                    attachment_ids=state.resolved_attachment_ids if recipient_user_id is not None else None,
                    known_latest_thread_event_id=(
                        state.attachment_event_ids[-1] if state.attachment_event_ids else None
                    ),
                    title=title,
                    attach_origin=not media_starts_thread,
                )
            if state.event_id is None:
                return self._result(
                    "error",
                    action="send",
                    message="Failed to send message to Matrix.",
                    **asdict(state),
                )
            if text_starts_thread:
                state.thread_id = state.event_id
        if recipient_user_id is None and resolved:
            error = await self._send_message_attachments(
                context,
                state,
                resolved,
                room_mode=room_mode,
                needs_thread=new_thread,
                attach_origin=not sent_text,
            )
            if error is not None:
                return self._result("error", action="send", message=error, **asdict(state))
        if state.event_id is None and state.attachment_event_ids:
            state.event_id = state.attachment_event_ids[0]
        latest_event_id = (
            state.attachment_event_ids[-1]
            if recipient_user_id is None and state.attachment_event_ids
            else state.event_id
        )
        return await self._complete_send(
            context,
            state,
            title=title,
            message_count=int(sent_text) + len(state.attachment_event_ids),
            latest_event_id=latest_event_id,
            send_claim=send_claim,
            contact_verdict=contact_verdict,
        )

    async def _message_react(
        self,
        context: ToolRuntimeContext,
        *,
        message: str | None,
        room_id: str,
        thread_id: str | None,
        event_id: str | None,
        target_verified: bool = False,
        history_window: RoomReadHistoryWindow | None = None,
    ) -> MatrixMessageOperationResult:
        if event_id is None:
            return self._result("error", action="react", message="event_id is required.")

        reaction = (message or "").strip() or "👍"
        contact_verdict = await self._contact_gate(
            context,
            action="react",
            room_id=room_id,
            thread_id=thread_id,
            text=reaction,
            text_only=True,
        )
        if isinstance(contact_verdict, MatrixMessageOperationResult):
            return contact_verdict
        if not target_verified:
            window = history_window or await read_room_history_window(context, room_id)
            if not window.is_unrestricted and await window.readable_event_info(event_id) is None:
                return self._result("error", action="react", room_id=room_id, message="Target event is unavailable.")
        if contact_verdict is not None:
            reaction = contact_verdict.text
        with _policy_approved(contact_verdict):
            response = await send_room_event_result(
                context.client,
                room_id,
                "m.reaction",
                build_reaction_content(event_id, reaction),
                provenance=TurnOutput(context.turn_restrictions),
                operation="matrix_message_react",
            )
        if isinstance(response, nio.RoomSendResponse):
            return self._result(
                "ok",
                action="react",
                room_id=room_id,
                reacted_event_id=event_id,
                reaction=reaction,
                event_id=response.event_id,
                **_contact_policy_fields(contact_verdict, "Reacted"),
            )
        return self._result(
            "error",
            action="react",
            room_id=room_id,
            reacted_event_id=event_id,
            reaction=reaction,
            response=str(response),
        )

    async def _message_read(
        self,
        context: ToolRuntimeContext,
        *,
        room_id: str,
        effective_thread_id: str | None,
        read_limit: int,
        history_window: RoomReadHistoryWindow | None,
    ) -> MatrixMessageOperationResult:
        if effective_thread_id is not None:
            return await self._thread_read_payload(
                context,
                room_id=room_id,
                thread_id=effective_thread_id,
                read_limit=read_limit,
                history_window=history_window,
            )

        # Include encrypted wire events so the owned client can decrypt them
        # before visible-message projection and edit folding.
        response = await context.client.room_messages(
            room_id,
            limit=read_limit,
            direction=nio.MessageDirection.back,
            message_filter={"types": [*VISIBLE_MESSAGE_EVENT_TYPES, "m.room.encrypted"]},
        )
        if not isinstance(response, nio.RoomMessagesResponse):
            return self._result(
                "error",
                action="read",
                room_id=room_id,
                response=str(response),
            )

        # Edits are folded onto the messages they revise, the same thing the
        # thread read gets for free: it reads the projection, which holds one
        # row per logical message. A raw timeline has no such row, so a message
        # edited three times is three `m.room.message` events, and a model
        # handed all three reads one corrected sentence as three near-identical
        # ones. Ordered by the original's timestamp, because an edit corrects a
        # message rather than moving it to the end of the room.
        timeline = list(reversed(response.chunk))
        resolved = await resolve_latest_visible_messages(
            [event for event in timeline if is_visible_room_message(event)],
            context.client,
            trusted_sender_ids=trusted_visible_sender_ids(context.config, context.runtime_paths),
        )
        resolved.update(resolve_latest_visible_polls(timeline, context.client, room_id))
        window = history_window or await read_room_history_window(context, room_id)
        messages = sorted(
            [message for message in resolved.values() if await window.allows_message(message)],
            key=lambda message: message.timestamp,
        )[-read_limit:]
        return self._result(
            "ok",
            action="read",
            room_id=room_id,
            limit=read_limit,
            messages=[_message_payload(message) for message in messages],
        )

    @staticmethod
    def _build_edit_options(
        context: ToolRuntimeContext,
        *,
        room_id: str | None = None,
        messages: Sequence[ResolvedVisibleMessage],
    ) -> list[dict[str, object]]:
        current_user_id = context.client.user_id
        options: list[dict[str, object]] = []
        for message in reversed(messages):
            if room_id is not None and message.room_id not in (None, room_id):
                continue
            event_id = message.event_id
            sender = message.sender
            can_edit = not message.is_poll and current_user_id is not None and sender == current_user_id
            option: dict[str, object] = {
                "event_id": event_id,
                "sender": sender,
                "can_edit": can_edit,
                "body_preview": message_preview(body_without_tool_markers(message.body, message.content)),
            }
            if can_edit:
                option["edit_action"] = {"action": "edit", "event_id": event_id}
            options.append(option)
        return options

    async def _thread_read_payload(
        self,
        context: ToolRuntimeContext,
        *,
        room_id: str,
        thread_id: str,
        read_limit: int,
        history_window: RoomReadHistoryWindow | None,
    ) -> MatrixMessageOperationResult:
        reader = context.conversation_reader
        window = history_window or await read_room_history_window(context, room_id)
        local_history = thread_messages = await complete_thread_history(reader, room_id, thread_id)
        root = next((message for message in thread_messages if message.event_id == thread_id), None)
        if root is not None and await window.allows_message(root, thread_history=local_history):
            # A fork reads as its parent's messages up to the fork point, then its own.
            thread_messages = await with_fork_prefix(
                thread_messages,
                room_id=room_id,
                thread_id=thread_id,
                read_thread=lambda parent_room_id, parent_id: complete_thread_history(
                    reader,
                    parent_room_id,
                    parent_id,
                ),
                authorize_cross_room=lambda hop: authorize_cross_room_fork_access(
                    client=context.client,
                    config=context.config,
                    runtime_paths=context.runtime_paths,
                    hop=hop,
                    requester_id=context.requester_id,
                    nonblocking=False,
                    output_room_id=context.room_id,
                ),
                logger=logger,
            )
        windows = {room_id: window}
        visible_messages = []
        for message in reversed(thread_messages):
            source_room = message.room_id or room_id
            if source_room not in windows:
                windows[source_room] = await read_room_history_window(context, source_room)
            known_history = local_history if source_room == room_id and message.thread_id == thread_id else None
            if await windows[source_room].allows_message(message, thread_history=known_history):
                visible_messages.append(message)
                if len(visible_messages) == read_limit:
                    break
        visible_messages.reverse()
        return self._result(
            "ok",
            action="read",
            room_id=room_id,
            thread_id=thread_id,
            limit=read_limit,
            messages=[_message_payload(message, room_id=room_id) for message in visible_messages],
            edit_options=self._build_edit_options(context, room_id=room_id, messages=visible_messages),
        )

    async def _message_edit(  # noqa: PLR0911
        self,
        context: ToolRuntimeContext,
        *,
        room_id: str,
        thread_id: str | None,
        event_id: str | None,
        message: str | None,
        history_window: RoomReadHistoryWindow | None,
    ) -> MatrixMessageOperationResult:
        if event_id is None:
            return self._result("error", action="edit", message="event_id is required for edit.")
        new_text = (message or "").strip()
        if not new_text:
            return self._result("error", action="edit", message="message is required for edit.")

        formatted_text = _format_direct_text(new_text)
        if formatted_text is None:
            return self._result("error", action="edit", room_id=room_id, message=_DIRECT_INTERACTIVE_ERROR)
        contact_verdict = await self._contact_gate(
            context,
            action="edit",
            room_id=room_id,
            thread_id=thread_id,
            text=formatted_text,
            text_only=True,
        )
        if isinstance(contact_verdict, MatrixMessageOperationResult):
            return contact_verdict
        window = history_window or await read_room_history_window(context, room_id)
        target = await window.readable_event_info(event_id)
        if target is None or target.event_type != "m.room.message":
            error = (
                'Use polls(action="edit") to edit a poll.'
                if target is not None and target.event_type in POLL_START_EVENT_TYPES
                else "Target event is unavailable."
            )
            return self._result("error", action="edit", room_id=room_id, message=error)
        if contact_verdict is not None:
            formatted_text = contact_verdict.text
        content = room_message_formatter(context.client, room_id, context.config, context.runtime_paths)(
            formatted_text,
        )
        with _policy_approved(contact_verdict):
            delivered = await edit_message_result(
                context.client,
                room_id,
                event_id,
                content,
                formatted_text,
                provenance=TurnOutput(context.turn_restrictions),
            )
        if delivered is None:
            return self._result(
                "error",
                action="edit",
                room_id=room_id,
                thread_id=thread_id,
                edited_event_id=event_id,
                message="Failed to edit message in Matrix.",
            )
        return self._result(
            "ok",
            action="edit",
            room_id=room_id,
            thread_id=thread_id,
            edited_event_id=event_id,
            event_id=delivered.event_id,
            **_contact_policy_fields(contact_verdict, "Edited"),
        )

    async def dispatch_action(
        self,
        context: ToolRuntimeContext,
        *,
        action: str,
        message: str | None,
        attachments: list[str],
        room_id: str,
        event_id: str | None,
        thread_id: str | None,
        recipient_user_id: str | None,
        room_mode: bool,
        new_thread: bool,
        read_limit: int,
        send_claim: MatrixMessageSendClaim | None = None,
        recipient_name: str | None = None,
        title: str | None = None,
        history_window: RoomReadHistoryWindow | None = None,
    ) -> MatrixMessageOperationResult:
        """Dispatch one authorized action with an already resolved conversation."""
        if action == "send":
            return await self._message_send(
                context,
                message=message,
                attachments=attachments,
                send_claim=send_claim,
                recipient_name=recipient_name,
                room_id=room_id,
                thread_id=thread_id,
                recipient_user_id=recipient_user_id,
                room_mode=room_mode,
                new_thread=new_thread,
                title=title,
            )
        if action == "read":
            return await self._message_read(
                context,
                room_id=room_id,
                effective_thread_id=thread_id,
                read_limit=read_limit,
                history_window=history_window,
            )
        if action == "react":
            return await self._message_react(
                context,
                message=message,
                room_id=room_id,
                thread_id=thread_id,
                event_id=event_id,
                history_window=history_window,
            )
        return await self._message_edit(
            context,
            room_id=room_id,
            thread_id=thread_id,
            event_id=event_id,
            message=message,
            history_window=history_window,
        )
