"""Room provenance for durable work that resumes outside its originating turn."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from contextlib import asynccontextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING

from mindroom.room_model_policy import (
    RoomModelPolicy,
    current_room_model_policy,
    resolve_origin_rooms_policy,
    room_model_policy_scope,
)
from mindroom.room_settings import ALLOWED_MODELS, allowed_models_state_recent, refresh_room_setting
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
        if (client := _origin_client(context, room)) is None:
            return room
        read = await refresh_room_setting(ALLOWED_MODELS, client, paths, room, force=force_refresh, put_state=None)
        return room if require_verified and not read.ok else None

    unrefreshed = await asyncio.gather(*(refresh(room) for room in origins))
    # Without verified reads, a detached attempt can use a recent observation from this primary's sync.
    unread = next(
        (
            room
            for room in unrefreshed
            if room is not None and (require_verified or not allowed_models_state_recent(paths, room))
        ),
        None,
    )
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


def _origin_client(context: ToolRuntimeContext | None, room: str) -> nio.AsyncClient | None:
    if context is None:
        return None
    rooms = getattr(context.client, "rooms", None)
    # A client adapter without a room cache can only act for its bound conversation.
    joined = room in rooms if isinstance(rooms, Mapping) else room == context.room_id
    if joined:
        return context.client
    # A client that left an origin may still read the state it had when it left, so use an observer there instead.
    steward = context.orchestrator.room_steward(room) if context.orchestrator is not None else None
    return steward.client if steward is not None else None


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
