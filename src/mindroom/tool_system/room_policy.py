"""Room provenance for durable work that resumes outside its originating turn."""

from __future__ import annotations

import asyncio
from collections.abc import Container
from contextlib import asynccontextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING

from mindroom.room_model_policy import (
    RoomModelPolicy,
    current_room_model_policy,
    refresh_joined_room_model_lock,
    resolve_origin_rooms_policy,
    room_model_policy_scope,
)
from mindroom.room_settings import allowed_models_state_recent
from mindroom.tool_system.runtime_context import ToolRuntimeContext

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from contextlib import AbstractAsyncContextManager

    import nio

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.tool_system.runtime_context import ToolExecutionContext

_origins: ContextVar[tuple[str, ...]] = ContextVar("durable_origin_room_ids", default=())


def tool_origin_room_ids(*room_ids: str | None) -> tuple[str, ...]:
    """Capture parent provenance and trusted room IDs, keeping each room once."""
    active = current_room_model_policy()
    policy_room = active.room_id if isinstance(active, RoomModelPolicy) else None
    return tuple(dict.fromkeys(room for room in (*_origins.get(), policy_room, *room_ids) if room is not None))


@asynccontextmanager
async def live_tool_room_policy(
    config: Config,
    paths: RuntimePaths,
    origin_room_ids: tuple[str, ...],
    context: ToolRuntimeContext | None,
    *,
    force: bool = True,
    require_verified: bool = False,
) -> AsyncIterator[None]:
    """Recheck the saved origins, optionally requiring a successful forced read for each room."""
    origins = tool_origin_room_ids(*origin_room_ids)
    force_refresh = force or require_verified

    async def refresh(room: str) -> str | None:
        client = tool_room_lock_observer(context, room)
        verified = await refresh_joined_room_model_lock(paths, room, client, force=force_refresh)
        # A detached attempt without an observer can use a recent observation from this primary's sync.
        if verified is True or (verified is None and not require_verified and allowed_models_state_recent(paths, room)):
            return None
        return room

    unrefreshed = await asyncio.gather(*(refresh(room) for room in origins))
    unread = next((room for room in unrefreshed if room is not None), None)
    policy = (
        RoomModelPolicy(unread, (), "Could not verify origin room model lock state")
        if unread is not None
        else resolve_origin_rooms_policy(config, paths, origins)
    )
    token = _origins.set(origins)
    try:
        with room_model_policy_scope(policy):
            yield
    finally:
        _origins.reset(token)


def tool_room_lock_observer(context: ToolRuntimeContext | None, room_id: str) -> nio.AsyncClient | None:
    """Find a joined MindRoom observer in the tool's context, if any."""
    if context is None:
        return None
    rooms = getattr(context.client, "rooms", None)
    if isinstance(rooms, Container) and room_id in rooms:
        return context.client
    room_steward = getattr(context.orchestrator, "room_steward", None)
    steward = room_steward(room_id) if room_steward is not None else None
    client = getattr(steward, "client", None)
    rooms = getattr(client, "rooms", None)
    return client if isinstance(rooms, Container) and room_id in rooms else None


def tool_context_room_policy(
    context: ToolExecutionContext,
    origin_room_ids: tuple[str, ...],
    *,
    force: bool = True,
    require_verified: bool = False,
) -> AbstractAsyncContextManager[None]:
    """Scope work owned by a saved runtime, also checking its Matrix conversation when it has one."""
    return live_tool_room_policy(
        context.current_config,
        context.runtime_paths,
        tool_origin_room_ids(context.execution_identity.room_id, *origin_room_ids),
        context if isinstance(context, ToolRuntimeContext) else None,
        force=force,
        require_verified=require_verified,
    )
