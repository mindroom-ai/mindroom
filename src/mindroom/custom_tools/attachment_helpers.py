"""Shared helpers used by multiple custom tool modules."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from aiohttp import ClientError

from mindroom.authorization import ReplyMembershipPendingError, is_sender_allowed_for_responder
from mindroom.contacts.turns import contact_room
from mindroom.matrix.client_room_admin import get_room_members, resolve_room_reference
from mindroom.matrix.projected_thread_membership import resolve_thread_root_event_id
from mindroom.requester_identity import (
    equivalent_requester_ids,
    is_human_requester_id,
    resolve_human_requester_alias,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from mindroom.matrix.event_info import EventInfo
    from mindroom.tool_system.runtime_context import ToolRuntimeContext

__all__ = [
    "explicit_thread_root",
    "requester_joined_target_room",
    "resolve_canonical_tool_thread_target",
    "resolve_context_thread_id",
    "resolve_current_room_thread_root",
    "resolve_requested_room_id",
    "room_access_allowed",
]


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
    return await _requester_joined_status(context, room_id, strict=strict) is True


async def _requester_joined_status(context: ToolRuntimeContext, room_id: str, *, strict: bool = False) -> bool | None:
    """Check requester membership, returning None when the roster cannot be read."""
    if room_id == context.room_id and not strict:
        return True
    config = context.current_config
    if not is_human_requester_id(context.requester_id, config, context.runtime_paths):
        return False
    member_ids = await get_room_members(context.client, room_id)
    if member_ids is None:
        return None
    return not member_ids.isdisjoint(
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
    status = await _room_access_status(
        context,
        room_id,
        contact_room_ok=contact_room_ok,
        require_membership=require_membership,
    )
    return status is True


async def _room_access_status(
    context: ToolRuntimeContext,
    room_id: str,
    *,
    contact_room_ok: bool = False,
    require_membership: bool = False,
) -> bool | None:
    """Check room access, distinguishing a denial from unverified membership."""
    if not room_id:
        return False
    config = context.current_config
    contact = contact_room(config, context.runtime_paths, room_id, context.agent_name)
    if contact is not None and not contact_room_ok:
        return False
    if room_id == context.room_id:
        return await _requester_joined_status(context, room_id, strict=True) if require_membership else True
    try:
        allowed = is_sender_allowed_for_responder(
            context.requester_id,
            context.agent_name,
            room_id,
            config,
            context.runtime_paths,
            context.require_agent_reply_memberships(),
            require_resolved_membership=True,
        )
    except ReplyMembershipPendingError:
        allowed = None
    if allowed is not True:
        return allowed
    if contact is not None:
        record, side = contact
        owner = record.party(side).owner
        requester_is_owner = resolve_human_requester_alias(context.requester_id, config, context.runtime_paths) == owner
        if not require_membership or not requester_is_owner:
            return requester_is_owner
    return await _requester_joined_status(context, room_id)


def _joined_room_name_candidates(context: ToolRuntimeContext, name: str) -> tuple[list[str], list[str]]:
    """Collect exact-case and remaining case-insensitive candidates, in that order."""
    rooms = getattr(context.client, "rooms", None)
    if not isinstance(rooms, Mapping):
        return [], []
    exact: list[str] = []
    folded: list[str] = []
    folded_name = name.casefold()
    for candidate_id, room in rooms.items():
        if not isinstance(candidate_id, str) or not candidate_id.startswith("!"):
            continue
        names = {
            stripped
            for attr in ("display_name", "name")
            if isinstance(value := getattr(room, attr, None), str) and (stripped := value.strip())
        }
        if any(candidate.casefold() == folded_name for candidate in names):
            (exact if name in names else folded).append(candidate_id)
    return exact, folded


async def _joined_room_name_matches(context: ToolRuntimeContext, name: str, *, contact_room_ok: bool) -> list[str]:
    """Return accessible exact matches, falling back to case-insensitive matches."""
    # A contact turn borrows the owner's identity but must not discover their rooms.
    try:
        if contact_room(context.current_config, context.runtime_paths, context.room_id, context.agent_name) is not None:
            return []
    except (OSError, ValueError):
        return []

    for candidates in _joined_room_name_candidates(context, name):
        matches = []
        for candidate_id in candidates:
            try:
                status = await _room_access_status(context, candidate_id, contact_room_ok=contact_room_ok)
            except (OSError, ValueError, ClientError, TimeoutError):
                status = None
            if status is None:
                return []  # The failed check could hide the intended target or a name collision.
            if status:
                matches.append(candidate_id)
        if matches:
            return matches
    return []


async def resolve_requested_room_id(
    context: ToolRuntimeContext,
    room_id: str | None,
    *,
    contact_room_ok: bool = False,
) -> tuple[str | None, str | None]:
    """Resolve the requested room target or return a validation error.

    Room IDs, aliases, and configured room keys take precedence. Otherwise match joined-room names the requester
    may access, preferring exact case. Contact turns cannot use name lookup. Callers must still authorize access to
    the resolved room before acting.
    """
    if room_id is None:
        return context.room_id, None
    normalized_room_id = room_id.strip()
    if not normalized_room_id:
        return None, "room_id must be a non-empty string."
    resolved_room_id = await resolve_room_reference(context.client, normalized_room_id, context.runtime_paths)
    if isinstance(resolved_room_id, str):
        return resolved_room_id, None
    if resolved_room_id is None and normalized_room_id not in context.current_config.managed_room_keys():
        matches = await _joined_room_name_matches(context, normalized_room_id, contact_room_ok=contact_room_ok)
        if len(matches) == 1:
            return matches[0], None
        if matches:
            preview = ", ".join(sorted(matches)[:5]) + (", ..." if len(matches) > 5 else "")
            return None, (
                f"Ambiguous room name {normalized_room_id!r}; matches multiple rooms ({preview}). "
                "Pass a room ID or alias instead."
            )
    return None, f"Unknown room {normalized_room_id!r}; pass a room ID, alias, or configured room name."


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
    read_event_info: Callable[[str], Awaitable[EventInfo | None]] | None = None,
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
            read_event_info=read_event_info,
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


async def explicit_thread_root(
    context: ToolRuntimeContext,
    *,
    room_id: str,
    thread_id: str,
    read_event_info: Callable[[str], Awaitable[EventInfo | None]] | None = None,
) -> str:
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
        read_event_info=read_event_info,
    )
    return target.canonical_thread_id or thread_id


async def resolve_current_room_thread_root(
    context: ToolRuntimeContext,
    thread_id: str | None,
    *,
    allow_standalone_root: bool = False,
    read_event_info: Callable[[str], Awaitable[EventInfo | None]] | None = None,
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
        read_event_info=read_event_info,
    )
    return target.canonical_thread_id, target.error
