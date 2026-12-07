"""Admission for draft editing and dictation by authenticated Matrix client users."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from fastapi import HTTPException

from mindroom.agent_reply_membership import AgentReplyMembershipIndex
from mindroom.api.app_state import app_state
from mindroom.api.auth import is_administrator
from mindroom.authorization import ReplyMembershipPendingError, is_sender_allowed_for_responder
from mindroom.constants import ROUTER_AGENT_NAME
from mindroom.entity_resolution import prepared_entity_names_by_user_id
from mindroom.logging_config import get_logger
from mindroom.requester_identity import is_access_checked_requester_id, resolve_human_requester_alias

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping, Sequence

    from fastapi import Request

    from mindroom.api.config_lifecycle import ApiSnapshot
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths

__all__ = ["authorize_composer_user"]

logger = get_logger(__name__)
_ACCESS_TIMEOUT_SECONDS = 20.0
_MEMBERSHIP_UNAVAILABLE = "Room membership is currently unavailable."
_FORBIDDEN = "You are not authorized to use composer editing on this MindRoom."


def _allowed_any_responder(
    user_id: str,
    responder_names: Sequence[str],
    room_id: str | None,
    config: Config,
    runtime_paths: RuntimePaths,
    memberships: AgentReplyMembershipIndex,
) -> tuple[bool, bool]:
    any_pending = False
    for name in responder_names:
        try:
            if is_sender_allowed_for_responder(
                user_id,
                name,
                room_id,
                config,
                runtime_paths,
                memberships,
                require_resolved_membership=True,
            ):
                return True, False
        except ReplyMembershipPendingError:
            any_pending = True
    return False, any_pending


async def _refresh_memberships(refresh: Callable[[], Awaitable[None]]) -> None:
    try:
        async with asyncio.timeout(_ACCESS_TIMEOUT_SECONDS):
            await refresh()
    except Exception:
        logger.debug("composer_membership_refresh_failed")


async def _read_room_members(
    room_members: Callable[[str], Awaitable[Mapping[str, str | None]]] | None,
    room_id: str,
) -> Mapping[str, str | None]:
    if room_members is None:
        raise HTTPException(503, _MEMBERSHIP_UNAVAILABLE)
    try:
        async with asyncio.timeout(_ACCESS_TIMEOUT_SECONDS):
            return await room_members(room_id)
    except Exception:
        logger.debug("composer_room_membership_read_failed", room_id=room_id)
        raise HTTPException(503, _MEMBERSHIP_UNAVAILABLE) from None


async def _require_joined_room(
    request: Request,
    user_id: str,
    room_id: str,
) -> Mapping[str, str | None]:
    if not room_id:
        raise HTTPException(400, "Room ID must not be blank.")
    members = await _read_room_members(app_state(request.app).room_members, room_id)
    if user_id not in members:
        raise HTTPException(403, "Not a member of this room.")
    return members


async def _authorized_in_room(
    request: Request,
    user_id: str,
    room_id: str,
    config: Config,
    runtime_paths: RuntimePaths,
    memberships: AgentReplyMembershipIndex,
    members: Mapping[str, str | None] | None,
) -> bool:
    state = app_state(request.app)
    if members is None:
        members = await _read_room_members(state.room_members, room_id)
    if user_id not in members:
        return False
    entity_by_user_id = prepared_entity_names_by_user_id(config, runtime_paths)
    present_responders = tuple(name for member_id in members if (name := entity_by_user_id.get(member_id)) is not None)
    if not present_responders:
        return False
    room_responders = (
        present_responders if ROUTER_AGENT_NAME in present_responders else (*present_responders, ROUTER_AGENT_NAME)
    )
    allowed, pending = _allowed_any_responder(user_id, room_responders, room_id, config, runtime_paths, memberships)
    if allowed:
        return True
    embedded = state.embedded
    if embedded is not None:
        resolved = resolve_human_requester_alias(user_id, config, runtime_paths)
        await _refresh_memberships(
            lambda: memberships.refresh_until_member(
                resolved,
                room_id,
                config,
                runtime_paths,
                embedded.refresh_agent_reply_memberships_when_needed,
            ),
        )
        allowed, pending = _allowed_any_responder(
            user_id,
            room_responders,
            room_id,
            config,
            runtime_paths,
            memberships,
        )
        if allowed:
            return True
    if pending:
        raise HTTPException(503, _MEMBERSHIP_UNAVAILABLE)
    return False


async def _instance_responder_access(
    request: Request,
    user_id: str,
    config: Config,
    runtime_paths: RuntimePaths,
    memberships: AgentReplyMembershipIndex,
) -> tuple[bool, bool]:
    responders = (*config.agents, *config.teams)
    allowed, pending = _allowed_any_responder(user_id, responders, None, config, runtime_paths, memberships)
    embedded = app_state(request.app).embedded
    if not allowed and embedded is not None and (pending or memberships.needs_refresh(config)):
        await _refresh_memberships(embedded.refresh_agent_reply_memberships_when_needed)
        return _allowed_any_responder(user_id, responders, None, config, runtime_paths, memberships)
    return allowed, pending


async def authorize_composer_user(
    request: Request,
    user_id: str,
    snapshot: ApiSnapshot,
    config: Config,
    *,
    room_id: str | None,
    require_joined_room: bool = False,
) -> None:
    """Admit admins and users allowed to converse with a responder, including guests with a room grant.

    A supplied rewrite room must be joined even for a user with a global grant; dictation uses its room only to grant
    access it could not grant instance-wide.
    """
    runtime_paths = snapshot.runtime_paths
    if not is_access_checked_requester_id(user_id, config, runtime_paths):
        raise HTTPException(403, _FORBIDDEN)
    room_id = room_id.strip() if room_id is not None else None
    members = (
        await _require_joined_room(request, user_id, room_id) if require_joined_room and room_id is not None else None
    )
    if is_administrator(user_id, snapshot):
        return

    embedded = app_state(request.app).embedded
    memberships = embedded.agent_reply_memberships if embedded is not None else AgentReplyMembershipIndex()
    allowed, pending = await _instance_responder_access(request, user_id, config, runtime_paths, memberships)
    if allowed:
        return
    if room_id and await _authorized_in_room(request, user_id, room_id, config, runtime_paths, memberships, members):
        return
    if pending:
        raise HTTPException(503, _MEMBERSHIP_UNAVAILABLE)
    raise HTTPException(403, _FORBIDDEN)
