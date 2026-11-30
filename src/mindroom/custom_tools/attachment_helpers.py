"""Shared helpers used by multiple custom tool modules."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from mindroom.authorization import is_sender_allowed_for_responder
from mindroom.contacts.turns import contact_room
from mindroom.custom_tools.matrix_user_reads import joined_owner_rooms
from mindroom.matrix.client_room_admin import get_room_members, resolve_room_reference
from mindroom.matrix.projected_thread_membership import resolve_thread_root_event_id
from mindroom.requester_identity import (
    equivalent_requester_ids,
    is_human_requester_id,
    resolve_human_requester_alias,
)
from mindroom.room_model_policy import (
    effective_room_policy,
    may_read_room_under_policy,
    may_send_to_room_under_policy,
    refresh_room_model_policy,
)
from mindroom.tool_system.room_policy import tool_room_lock_observer

if TYPE_CHECKING:
    import nio

    from mindroom.tool_system.runtime_context import ToolRuntimeContext


async def requester_joined_target_room(context: ToolRuntimeContext, room_id: str, *, strict: bool = False) -> bool:
    """Return whether the requester currently belongs to one requested room.

    Responder access answers whether a requester may converse with this agent,
    never whether they belong to one specific room, so any room other than the
    conversation room additionally requires proven current membership, and with
    ``strict`` that room does as well. A membership fetch that
    fails counts as not joined.

    Only a human principal can hold that membership. A managed sender is joined
    to every room its agent serves, so its own membership would prove nothing,
    and an agent relaying another agent's message must stay in their shared
    conversation.
    """
    if room_id == context.room_id and not strict:
        return True
    config = context.current_config
    if not is_human_requester_id(context.requester_id, config, context.runtime_paths):
        return False
    member_ids = await get_room_members(context.client, room_id)
    return member_ids is not None and not member_ids.isdisjoint(
        equivalent_requester_ids(context.requester_id, config, context.runtime_paths),
    )


async def room_access_allowed(
    context: ToolRuntimeContext,
    room_id: str,
    *,
    contact_room_ok: bool = False,
    require_membership: bool = False,
) -> bool:
    """Return whether the requester may act in the given room.

    The agent's own contact room, active or removed and even as the current room, is open only to callers that set
    ``contact_room_ok``: they only read it, or they run the contact policy on everything they post there and post
    nothing into a removed contact's room, as ``matrix_message`` does.
    From any other room, only the agent's owner, who is only invited to it, may act there, since there the agent
    speaks for its owner.
    ``require_membership`` (a listing across rooms) also requires the requester to be joined now, in every room.
    """
    if not room_id:
        return False
    config = context.current_config
    contact = contact_room(config, context.runtime_paths, room_id, context.agent_name)
    if contact is not None and not contact_room_ok:
        return False
    if room_id == context.room_id:
        return not require_membership or await requester_joined_target_room(
            context,
            room_id,
            strict=True,
        )
    if not is_sender_allowed_for_responder(
        context.requester_id,
        context.agent_name,
        room_id,
        config,
        context.runtime_paths,
        context.require_agent_reply_memberships(),
    ):
        return False
    if contact is None:
        return await requester_joined_target_room(context, room_id)
    record, side = contact
    owner = record.party(side).owner
    return resolve_human_requester_alias(context.requester_id, config, context.runtime_paths) == owner and (
        not require_membership or await requester_joined_target_room(context, room_id)
    )


async def room_model_access_allowed(
    context: ToolRuntimeContext,
    room_id: str | None,
    *,
    write: bool = False,
    client: nio.AsyncClient | None = None,
) -> bool:
    """Check the model lock independently of requester access, refreshing foreign rooms before use."""
    config, paths = context.current_config, context.runtime_paths
    target = None
    if room_id is not None and room_id != context.room_id:
        observer = tool_room_lock_observer(context, room_id)
        # Only the owner's HTTP-only write fallback needs an explicit membership proof.
        if write and client is not None and observer is None:
            if effective_room_policy(config, paths, context.room_id) is None:
                return True
            joins = await joined_owner_rooms(client)
        else:
            joins = None
        target = await refresh_room_model_policy(
            config,
            paths,
            room_id,
            observer or client or context.client,
            joined_rooms=joins,
        )
    target_unusable = target is not None and target.is_fail_closed
    if not write:
        return room_id is not None and not target_unusable and may_read_room_under_policy(config, paths, room_id)
    # A source lock established during the turn must also constrain outgoing data.
    source = effective_room_policy(config, paths, context.room_id)
    if room_id is None or target_unusable:
        return source is None
    return may_send_to_room_under_policy(config, paths, room_id, current_policy=source)


async def resolve_requested_room_id(
    context: ToolRuntimeContext,
    room_id: str | None,
) -> tuple[str | None, str | None]:
    """Resolve the requested room target or return a validation error.

    A configured room name or an alias resolves to its room ID; anything that names no room is unknown.
    """
    if room_id is None:
        return context.room_id, None
    normalized_room_id = room_id.strip()
    if not normalized_room_id:
        return None, "room_id must be a non-empty string."
    resolved_room_id = await resolve_room_reference(context.client, normalized_room_id, context.runtime_paths)
    if not isinstance(resolved_room_id, str):
        return None, f"Unknown room {normalized_room_id!r}; pass a room ID, alias, or configured room name."
    return resolved_room_id, None


def resolve_context_thread_id(
    context: ToolRuntimeContext,
    *,
    room_id: str,
    thread_id: str | None,
    allow_context_fallback: bool = True,
    room_timeline_sentinel: str | None = None,
) -> str | None:
    """Return a target thread ID only when it is valid for the chosen room."""
    if room_timeline_sentinel is not None and thread_id == room_timeline_sentinel:
        return None
    if thread_id is not None:
        return thread_id
    if allow_context_fallback and room_id == context.room_id:
        return context.resolved_thread_id
    return None


@dataclass(frozen=True)
class _CanonicalToolThreadTarget:
    """Shared tool-facing thread-target normalization result."""

    requested_thread_id: str | None
    canonical_thread_id: str | None
    error: str | None = None


async def resolve_canonical_tool_thread_target(
    context: ToolRuntimeContext,
    *,
    room_id: str,
    thread_id: str | None,
    allow_context_fallback: bool = True,
    fail_closed_on_normalization_error: bool = False,
    allow_standalone_root: bool = False,
) -> _CanonicalToolThreadTarget:
    """Resolve one tool thread target into the canonical thread root or a stable error."""
    requested_thread_id = resolve_context_thread_id(
        context,
        room_id=room_id,
        thread_id=thread_id,
        allow_context_fallback=allow_context_fallback,
    )
    if requested_thread_id is None:
        return _CanonicalToolThreadTarget(
            requested_thread_id=None,
            canonical_thread_id=None,
            error="thread_id is required when no active thread context is available for the target room.",
        )

    try:
        canonical_thread_id = await resolve_thread_root_event_id(
            context.conversation_reader,
            context.relations,
            room_id,
            requested_thread_id,
            allow_standalone_root=allow_standalone_root,
        )
    except Exception:
        if not fail_closed_on_normalization_error:
            raise
        canonical_thread_id = None
    if canonical_thread_id is None:
        return _CanonicalToolThreadTarget(
            requested_thread_id=requested_thread_id,
            canonical_thread_id=None,
            error="Failed to resolve a canonical thread root for the target event.",
        )

    return _CanonicalToolThreadTarget(
        requested_thread_id=requested_thread_id,
        canonical_thread_id=canonical_thread_id,
    )


async def explicit_thread_root(context: ToolRuntimeContext, *, room_id: str, thread_id: str) -> str:
    """Return the root of the thread an explicit thread ID belongs to, or the ID itself.

    Matrix rejects a reply as a thread root, so a reply event ID resolves to its
    thread's root. Unlike the thread tools, an ID whose thread cannot be proven is
    not refused but kept as given: a room-level message no thread contains yet
    can start one, and the homeserver answers for an ID it cannot use.
    """
    target = await resolve_canonical_tool_thread_target(
        context,
        room_id=room_id,
        thread_id=thread_id,
        fail_closed_on_normalization_error=True,
    )
    return target.canonical_thread_id or thread_id


async def resolve_current_room_thread_root(
    context: ToolRuntimeContext,
    thread_id: str | None,
    *,
    allow_standalone_root: bool = False,
) -> tuple[str | None, str | None]:
    """Return the root of one thread in the current room, or why none resolves.

    The active thread is already its root; an explicit thread root or reply
    event ID resolves through the thread's relations and fails closed.
    """
    if thread_id is None:
        if context.resolved_thread_id is None:
            return None, "thread_id is required when no active thread context is available."
        return context.resolved_thread_id, None
    target = await resolve_canonical_tool_thread_target(
        context,
        room_id=context.room_id,
        thread_id=thread_id,
        fail_closed_on_normalization_error=True,
        allow_standalone_root=allow_standalone_root,
    )
    return target.canonical_thread_id, target.error
