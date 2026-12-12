"""Read-only, live-authorized cross-room activity for MindRoom clients."""

import asyncio
from functools import partial
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import AwareDatetime

from mindroom.agent_activity.models import ActionCategory, ActionStatus, AgentActionDetail, AgentActionListResponse
from mindroom.agent_activity.query import ActionFilters, ActivityQuery, InvalidActivityQueryError
from mindroom.agent_activity.visibility import RoomVisibility, agent_filter
from mindroom.api.app_state import ensure_app_state
from mindroom.api.config_lifecycle import bind_current_request_snapshot
from mindroom.plugin_http import ClientUser, client_rooms, require_client_user
from mindroom.requester_identity import is_access_checked_requester_id, resolve_human_requester_alias

__all__ = ["get_agent_action", "list_agent_actions", "router"]

router = APIRouter(prefix="/api/audit", tags=["agent-activity"])


async def _query(request: Request, user: ClientUser) -> ActivityQuery:
    snapshot = bind_current_request_snapshot(request)
    config, paths = snapshot.runtime_config, snapshot.runtime_paths
    if config is None:
        raise HTTPException(503, "Agent activity is unavailable.")
    if not is_access_checked_requester_id(user.user_id, config, paths):
        raise HTTPException(403, "You are not authorized to read agent activity.")
    state = ensure_app_state(request.app)
    embedded = state.embedded
    if embedded is None or embedded.activity_store is None:
        raise HTTPException(503, "Agent activity is unavailable.")
    requester = resolve_human_requester_alias(user.user_id, config, paths)
    # Keys of room_bots are entities, not rooms. Intersect all their live joined room caches.
    live_rooms = frozenset(
        room
        for bot in (state.room_bots or {}).values()
        if bot.running and bot.client is not None
        for room in bot.client.rooms
    )
    return ActivityQuery(
        embedded.activity_store,
        await asyncio.to_thread(agent_filter, config, paths, requester),
        RoomVisibility(user.user_id, live_rooms, partial(client_rooms, request), state.room_history),
        embedded.redacted_event_ids,
    )


@router.get("/agent-actions")
async def list_agent_actions(
    request: Request,
    user: Annotated[ClientUser, Depends(require_client_user)],
    room_id: Annotated[str | None, Query(max_length=1024)] = None,
    agent_name: Annotated[str | None, Query(max_length=128)] = None,
    category: ActionCategory | None = None,
    status: ActionStatus | None = None,
    since: AwareDatetime | None = None,
    until: AwareDatetime | None = None,
    q: Annotated[str | None, Query(max_length=128)] = None,
    limit: int = 50,
    cursor: str | None = None,
) -> AgentActionListResponse:
    """List the client's visible actions newest-first, across rooms or within one room."""
    query = await _query(request, user)
    try:
        return await query.page(ActionFilters(room_id, agent_name, category, status, since, until, q), limit, cursor)
    except InvalidActivityQueryError as exc:
        raise HTTPException(exc.status_code, str(exc)) from exc


@router.get("/agent-actions/{action_id}")
async def get_agent_action(
    request: Request,
    user: Annotated[ClientUser, Depends(require_client_user)],
    action_id: str,
) -> AgentActionDetail:
    """Read activity detail without distinguishing absence from denial."""
    query = await _query(request, user)
    action = await query.detail(action_id)
    if action is None:
        raise HTTPException(404, "Agent action not found.")
    return action
