"""Move a Matrix thread into another room by copying its conversation."""

from __future__ import annotations

import html
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

from mindroom.constants import (
    COPIED_MENTIONS_KEY,
    INLINE_MEDIA_CONTENT_KEY,
    ORIGINAL_SENDER_KEY,
    SKIP_MENTIONS_KEY,
    TOOL_TRACE_CONTENT_KEY,
    UNFINISHED_REPLY_STATUSES,
)
from mindroom.custom_tools.attachment_helpers import (
    resolve_current_room_thread_root,
    resolve_requested_room_id,
    room_access_allowed,
)
from mindroom.custom_tools.tool_payloads import custom_tool_payload, tool_context_or_error
from mindroom.entity_resolution import entity_identity_registry
from mindroom.matrix.client_delivery import (
    MatrixDeliveryFailure,
    resolve_room_encryption_outcome,
    send_message_result,
)
from mindroom.matrix.client_room_admin import get_room_members
from mindroom.matrix.conversation_reads import complete_thread_history
from mindroom.matrix.identity import MatrixID
from mindroom.matrix.inline_media import copy_referenced_inline_media, register_inline_media
from mindroom.matrix.media import is_matrix_media_msgtype
from mindroom.matrix.member_display_names import room_member_display_names
from mindroom.matrix.message_builder import build_thread_relation
from mindroom.matrix.sidecar_content import holds_unresolved_sidecar
from mindroom.requester_identity import is_historical_managed_entity_id
from mindroom.thread_tags import RESOLVED_THREAD_TAG, ThreadTagsError, get_thread_tags, set_thread_tag
from mindroom.thread_utils import history_mentioned_user_ids
from mindroom.tool_system.authoring import Toolkit
from mindroom.tool_system.events import is_visible_tool_marker_line
from mindroom.turn_restrictions import (
    TurnRestrictions,
    turn_restrictions_extra_content,
    turn_restrictions_from_trusted_content,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    import nio

    from mindroom.matrix.client_visible_messages import ResolvedVisibleMessage
    from mindroom.tool_system.runtime_context import ToolRuntimeContext

# Everything else on a message is run, stream, delivery, relation, or relay
# state that belongs to the original event and would mislead the runtime or
# clients if it reappeared on a copy.
_COPIED_CONTENT_KEYS = (
    "msgtype",
    "body",
    "format",
    "formatted_body",
    "url",
    "file",
    "info",
    "filename",
    "geo_uri",
    "org.matrix.msc3245.voice",
    "org.matrix.msc1767.audio",
    TOOL_TRACE_CONTENT_KEY,
)


def _plan_thread_copy(
    messages: Sequence[ResolvedVisibleMessage],
    *,
    entity_name_for_sender: Callable[[str], str | None],
    sender_is_historically_managed: Callable[[str], bool],
    mover_id: str,
    display_names: Mapping[str, str],
    mentioned_user_ids: Callable[[dict[str, Any]], list[str]],
    turn_restrictions: TurnRestrictions,
    carry_inline_media: bool = False,
) -> list[dict[str, Any]]:
    """Return the message contents, without thread relations, that recreate one thread in another room.

    The moving agent, ``mover_id``, re-posts its own messages as they appeared,
    so it still sees its earlier replies as its own turns. It re-posts
    everyone else's with their name visible.

    Only a current entity may speak for another sender; a historical one can
    still supply denials on its original message.
    """
    plan: list[dict[str, Any]] = []
    for message in messages:
        if message.content.get("msgtype") == "m.notice" or message.stream_status in UNFINISHED_REPLY_STATUSES:
            continue
        content = {key: message.content[key] for key in _COPIED_CONTENT_KEYS if key in message.content}
        if carry_inline_media:
            copy_referenced_inline_media(message.content, content)
        # Copies are history, never requests: no mention in them may wake an agent.
        content[SKIP_MENTIONS_KEY] = True
        content["m.mentions"] = {}
        if mentioned := mentioned_user_ids(message.content):
            # The copy keeps counting them as mentioned earlier in the thread, so a team the thread formed carries on.
            content[COPIED_MENTIONS_KEY] = mentioned
        trace = content.get(TOOL_TRACE_CONTENT_KEY)
        if isinstance(trace, dict) and trace.get("version") == 3:
            # No read put this trace's calls back in the text, so nothing vouches for where it puts them.
            del content[TOOL_TRACE_CONTENT_KEY]
        original = (
            turn_restrictions_from_trusted_content(message.content)
            if sender_is_historically_managed(message.sender)
            else None
        )
        restrictions = TurnRestrictions.combine((turn_restrictions, original))
        content.update(turn_restrictions_extra_content(restrictions, derived=True))
        named = message.sender == mover_id
        speaks_for = message.content.get(ORIGINAL_SENDER_KEY)
        if isinstance(speaks_for, str) and speaks_for and entity_name_for_sender(message.sender) is not None:
            # MindRoom's own posts on someone's behalf (voice transcripts,
            # handoffs, earlier move copies) keep who they speak for, because
            # prompts label them with that person. A human's own field is never copied,
            # so a person cannot make a copy claim another author.
            content[ORIGINAL_SENDER_KEY] = speaks_for
            # An earlier move's copy, which mentions nobody, already names its author.
            named = named or message.content.get(SKIP_MENTIONS_KEY) is True
        if not named:
            _attribute_relay(content, message.sender, display_names.get(message.sender, message.sender))
        plan.append(content)
    return plan


def _attribute_relay(content: dict[str, Any], sender: str, name: str) -> None:
    """Name the original poster on a copy of someone else's message."""
    # No source kind: the relay is attributed in prompts but never becomes a human turn.
    content.setdefault(ORIGINAL_SENDER_KEY, sender)
    body = str(content.get("body", ""))
    if is_matrix_media_msgtype(content.get("msgtype")):
        # With a filename present, clients show the body as the caption.
        content["filename"] = content.get("filename") or body
    # A leading tool marker must stay a line of its own to remain recognizable display chrome.
    separator = "\n\n" if is_visible_tool_marker_line(body.split("\n", 1)[0]) else " "
    content["body"] = f"{name}:{separator}{body}"
    if "formatted_body" in content:
        content["formatted_body"] = f"<strong>{html.escape(name)}</strong>: {content['formatted_body']}"


@dataclass(frozen=True, slots=True)
class _PreparedMove:
    """A move whose preconditions all hold, ready to post."""

    target_room_id: str
    root_id: str
    last_event_id: str
    plan: list[dict[str, Any]]
    skipped: int


class ThreadMoveTools(Toolkit):
    """Tools for moving a Matrix thread from the current room into another room."""

    offer_output_path = False

    def __init__(self) -> None:
        super().__init__(name="thread_move", tools=[self.move_thread])

    @staticmethod
    def _payload(status: str, **kwargs: object) -> str:
        return custom_tool_payload("thread_move", status, **kwargs)

    async def move_thread(self, room_id: str, thread_id: str | None = None) -> str:
        """Move the current or specified thread in the current room into another room.

        Copies the thread's messages into a new thread in the target room and copies its tags.
        The original thread gets a link to the copy and is marked resolved.

        Args:
            room_id: Target room ID, alias, or configured room name.
            thread_id: Thread root or reply event ID in the current room.
                Omit to move the active thread.

        """
        if isinstance(context := tool_context_or_error(self._payload, "Thread move"), str):
            return context
        prepared = await _prepare_move(context, room_id, thread_id)
        if isinstance(prepared, str):
            return self._payload("error", message=prepared)

        via = MatrixID.parse(context.client.user_id).domain
        new_root_id: str | None = None
        previous_event_id: str | None = None
        for copied, planned in enumerate(prepared.plan):
            content = planned
            if new_root_id is not None:
                relation = build_thread_relation(new_root_id, latest_thread_event_id=previous_event_id)
                content = {**planned, "m.relates_to": relation}
            delivered = await send_message_result(
                context.client,
                prepared.target_room_id,
                content,
                operation="thread_move",
            )
            if delivered is not None:
                new_root_id = new_root_id or delivered.event_id
            if delivered is None or _lost_content(content, delivered.content_sent):
                # The source thread stays untouched, so the user can retry or delete the partial copy.
                partial = {} if new_root_id is None else {"link": _permalink(prepared.target_room_id, new_root_id, via)}
                return self._payload(
                    "error",
                    message=f"Copied {copied} of {len(prepared.plan)} messages before a send failed.",
                    **partial,
                )
            if isinstance(inline_media := planned.get(INLINE_MEDIA_CONTENT_KEY), dict):
                for mxc_uri, encrypted_file in inline_media.items():
                    register_inline_media(prepared.target_room_id, mxc_uri, encrypted_file)
            previous_event_id = delivered.event_id
        assert new_root_id is not None

        # The copy is complete, so later failures are reported rather than
        # failing the move: a retry would only duplicate the thread.
        link = _permalink(prepared.target_room_id, new_root_id, via)
        warnings: list[str] = []
        tags_copied = await _copy_tags(context, prepared, new_root_id, warnings)
        await _mark_source_moved(context, prepared, link, warnings)
        return self._payload(
            "ok",
            room_id=prepared.target_room_id,
            thread_id=new_root_id,
            link=link,
            copied=len(prepared.plan),
            skipped=prepared.skipped,
            tags_copied=tags_copied,
            warnings=warnings,
        )


async def _prepare_move(  # noqa: PLR0911
    context: ToolRuntimeContext,
    room_id: str,
    thread_id: str | None,
) -> _PreparedMove | str:
    """Check every precondition before anything is written, or return why the move is refused."""
    root_id, thread_error = await resolve_current_room_thread_root(context, thread_id)
    if thread_error is not None:
        return thread_error
    assert root_id is not None
    target_room_id, room_error = await resolve_requested_room_id(context, room_id)
    if room_error is not None:
        return room_error
    assert target_room_id is not None
    if target_room_id == context.room_id:
        return "The thread is already in this room."
    # Membership comes first: an agent missing from the target room cannot
    # read its members, which the access check would report as a denial.
    members = await get_room_members(context.client, target_room_id)
    if members is None or context.client.user_id not in members:
        return f"Invite {context.transport_agent_name or context.agent_name} to the target room before moving a thread there."
    if not await room_access_allowed(context, target_room_id):
        return "Not authorized to access the target room."
    history = await complete_thread_history(context.conversation_reader, context.room_id, root_id)
    if not history.is_full_history:
        return "This thread could not be read in full, so it cannot be moved."
    carry_inline_media = await _check_move_encryption(context.client, context.room_id, target_room_id)
    if isinstance(carry_inline_media, str):
        return carry_inline_media
    config, runtime_paths = context.current_config, context.runtime_paths
    plan = _plan_thread_copy(
        history,
        entity_name_for_sender=entity_identity_registry(config, runtime_paths).current_entity_name_for_user_id,
        sender_is_historically_managed=lambda sender: is_historical_managed_entity_id(sender, config, runtime_paths),
        mover_id=context.client.user_id,
        display_names=room_member_display_names(context.room) if context.room is not None else {},
        mentioned_user_ids=lambda content: history_mentioned_user_ids(content, config, runtime_paths),
        turn_restrictions=context.turn_restrictions,
        carry_inline_media=carry_inline_media,
    )
    if not plan:
        return "This thread has no messages to move."
    return _PreparedMove(
        target_room_id=target_room_id,
        root_id=root_id,
        last_event_id=history[-1].event_id,
        plan=plan,
        skipped=len(history) - len(plan),
    )


async def _check_move_encryption(client: nio.AsyncClient, source_room_id: str, target_room_id: str) -> bool | str:
    """Refuse encrypted-to-plaintext moves; otherwise return whether both rooms are encrypted."""
    source_encrypted = await resolve_room_encryption_outcome(client, source_room_id, operation="thread_move")
    target_encrypted = await resolve_room_encryption_outcome(client, target_room_id, operation="thread_move")
    if isinstance(source_encrypted, MatrixDeliveryFailure) or isinstance(target_encrypted, MatrixDeliveryFailure):
        return "Could not determine whether the source and target rooms are encrypted."
    if source_encrypted and not target_encrypted:
        return "Cannot move a thread from an encrypted room into an unencrypted room."
    return source_encrypted and target_encrypted


async def _copy_tags(
    context: ToolRuntimeContext,
    prepared: _PreparedMove,
    new_root_id: str,
    warnings: list[str],
) -> list[str]:
    """Copy every tag of the source thread to the new thread and return the copied tag names."""
    try:
        state = await get_thread_tags(context.client, context.room_id, prepared.root_id)
    except ThreadTagsError as exc:
        warnings.append(f"Could not read the thread's tags: {exc}")
        return []
    records = state.tags if state is not None else {}
    copied: list[str] = []
    for tag, record in sorted(records.items()):
        source = record.state_event or {}
        sender, content = source.get("sender"), source.get("content")
        inherited = (
            turn_restrictions_from_trusted_content(content)
            if isinstance(sender, str)
            and isinstance(content, Mapping)
            and is_historical_managed_entity_id(sender, context.current_config, context.runtime_paths)
            else None
        )
        try:
            await set_thread_tag(
                context.client,
                prepared.target_room_id,
                new_root_id,
                tag,
                set_by=context.requester_id,
                note=record.note,
                data=record.data,
                turn_restrictions=TurnRestrictions.combine((context.turn_restrictions, inherited)).derived(),
            )
        except ThreadTagsError as exc:
            warnings.append(f"Could not copy tag {tag}: {exc}")
            continue
        copied.append(tag)
    return copied


async def _mark_source_moved(
    context: ToolRuntimeContext,
    prepared: _PreparedMove,
    link: str,
    warnings: list[str],
) -> None:
    """Point the original thread to its copy and mark it resolved."""
    notice = {
        "msgtype": "m.notice",
        "body": f"Moved to {link}",
        **turn_restrictions_extra_content(context.turn_restrictions, derived=True),
        SKIP_MENTIONS_KEY: True,
        "m.mentions": {},
        "m.relates_to": build_thread_relation(prepared.root_id, latest_thread_event_id=prepared.last_event_id),
    }
    if await send_message_result(context.client, context.room_id, notice, operation="thread_move") is None:
        warnings.append("Could not post the move notice in the original thread.")
    try:
        await set_thread_tag(
            context.client,
            context.room_id,
            prepared.root_id,
            RESOLVED_THREAD_TAG,
            set_by=context.requester_id,
            turn_restrictions=context.turn_restrictions,
        )
    except ThreadTagsError as exc:
        warnings.append(f"Could not mark the original thread resolved: {exc}")
    else:
        context.resolved_thread_ids.add(prepared.root_id)


def _lost_content(content: dict[str, Any], content_sent: dict[str, Any]) -> bool:
    """Return whether a large message went out cut short because its full content could not be attached."""
    # A message that fits goes out unchanged; one that does not carries its full content as an attachment.
    return content_sent != content and not holds_unresolved_sidecar(content_sent)


def _permalink(room_id: str, event_id: str, via: str) -> str:
    """Return a matrix.to link to one event; room IDs in recent room versions name no server, so pass one."""
    return f"https://matrix.to/#/{quote(room_id, safe='')}/{quote(event_id, safe='')}?via={quote(via, safe='')}"
