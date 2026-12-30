"""Viewer-scoped discovery for the invite picker and device-pinned secret answers."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel

from mindroom.access_policy import resolve_responder_access
from mindroom.agent_reply_membership import AgentReplyMembershipIndex, agent_reply_membership_policy_changed
from mindroom.api.app_state import app_state
from mindroom.api.client_sessions import presented_session
from mindroom.api.config_lifecycle import bind_current_request_snapshot, rebind_current_request_snapshot
from mindroom.authorization import ReplyMembershipPendingError, is_sender_allowed_for_responder
from mindroom.config.personal_agents import live_generated_agent_owners
from mindroom.entity_resolution import prepared_entity_names_by_user_id
from mindroom.logging_config import get_logger
from mindroom.matrix.http_protocol import matrix_http_enabled
from mindroom.matrix.invited_rooms_store import is_inviter_allowed
from mindroom.plugin_http import ClientUser, require_client_user
from mindroom.requester_identity import is_access_checked_requester_id, resolve_human_requester_alias
from mindroom.room_steward import matrix_http_bot_client

if TYPE_CHECKING:
    from mindroom.api.app_state import EmbeddedRuntime
    from mindroom.api.config_lifecycle import ApiSnapshot
    from mindroom.bot import AgentBot
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths

__all__ = ["ClientAgent", "ClientAgentsResponse", "list_client_agents", "matrix_devices_router", "router"]

router = APIRouter(prefix="/api/client", tags=["client-agents"])
matrix_devices_router = APIRouter(prefix="/api/client-sessions")
logger = get_logger(__name__)
_ACCESS_TIMEOUT_SECONDS = 20.0


class ClientAgent(BaseModel):
    """The public Matrix identity and kind of a discoverable responder."""

    user_id: str
    kind: Literal["agent", "team"]


class ClientAgentsResponse(BaseModel):
    """The responders visible to the authenticated viewer."""

    agents: list[ClientAgent]


def _visible_agents(
    user_id: str,
    config: Config,
    runtime_paths: RuntimePaths,
    memberships: AgentReplyMembershipIndex,
    embedded: EmbeddedRuntime | None,
    live_owners: dict[str, list[str]] | None,
    *,
    include_current_rooms: bool,
) -> tuple[list[ClientAgent], bool] | None:
    """Scan visibility, returning None if a candidate needs a live roster read first."""
    requester = resolve_human_requester_alias(user_id, config, runtime_paths)
    cojoined_rooms = memberships.cojoined_rooms_by_user_id(user_id, config) if include_current_rooms else {}
    agents: list[ClientAgent] = []
    pending = False
    for entity_id, name in sorted(prepared_entity_names_by_user_id(config, runtime_paths).items()):
        team = config.teams.get(name)
        if name not in config.agents and team is None:
            continue
        if embedded is not None and embedded.agent_is_disabled(name):
            continue
        generated = config.generated_agent(name)
        if generated is not None:
            if requester not in (config.generated_agent_owners(name) or ()):
                continue
            # The roster can revoke an owner before the next config publication.
            if live_owners is None:
                return None
            if requester not in live_owners.get(name, ()):
                continue
        membership_pending = False
        try:
            allowed = is_sender_allowed_for_responder(
                user_id,
                name,
                cojoined_rooms.get(entity_id),
                config,
                runtime_paths,
                memberships,
                require_resolved_membership=True,
            )
        except ReplyMembershipPendingError:
            allowed = False
            membership_pending = True

        # Only shared responders can be discovered on the strength of a future room invite.
        if not allowed and (
            generated is not None
            or (team is not None and any(config.generated_agent(member) is not None for member in team.agents))
            or not resolve_responder_access(config, name).current_room_members
            or not is_inviter_allowed(config, runtime_paths, name, user_id)
        ):
            pending |= membership_pending
            continue
        agents.append(ClientAgent(user_id=entity_id, kind="team" if team is not None else "agent"))
    return agents, pending


async def _refresh_memberships_and_rebind_snapshot(request: Request, embedded: EmbeddedRuntime) -> ApiSnapshot:
    try:
        async with asyncio.timeout(_ACCESS_TIMEOUT_SECONDS):
            await embedded.refresh_agent_reply_memberships_when_needed()
    except Exception:
        logger.debug("client_agents_membership_refresh_failed")
    # A refresh can span a hot reload; binding again would keep the old pinned snapshot.
    return rebind_current_request_snapshot(request)


@router.get("/agents")
async def list_client_agents(
    request: Request,
    user: Annotated[ClientUser, Depends(require_client_user)],
) -> ClientAgentsResponse:
    """List prepared agents and teams the viewer may discover, including unjoined responders."""
    return await _discover_agents(request, user.user_id, include_current_rooms=False)


async def _discover_agents(request: Request, user_id: str, *, include_current_rooms: bool) -> ClientAgentsResponse:
    """Resolve discovery against the current runtime, restarting after asynchronous refresh and roster reads."""
    snapshot = bind_current_request_snapshot(request)
    refreshed = False
    live_owners: dict[str, list[str]] | None = None
    while True:
        config, runtime_paths = snapshot.runtime_config, snapshot.runtime_paths
        if config is None:
            raise HTTPException(503, "Agent discovery is not available.")
        if not is_access_checked_requester_id(user_id, config, runtime_paths):
            raise HTTPException(403, "You are not authorized to discover agents on this MindRoom.")

        embedded = app_state(request.app).embedded
        memberships = embedded.agent_reply_memberships if embedded is not None else AgentReplyMembershipIndex()
        if not refreshed and embedded is not None and memberships.needs_refresh(config):
            snapshot = await _refresh_memberships_and_rebind_snapshot(request, embedded)
            refreshed = True
            live_owners = None
            continue
        visibility = _visible_agents(
            user_id,
            config,
            runtime_paths,
            memberships,
            embedded,
            live_owners,
            include_current_rooms=include_current_rooms,
        )
        if visibility is None:
            owners = await asyncio.to_thread(live_generated_agent_owners, runtime_paths)
            current = rebind_current_request_snapshot(request)
            # Recheck loop-owned state even if config did not change during the read.
            live_owners = owners if current is snapshot else None
            replacement = current.runtime_config
            if refreshed and replacement is not None and replacement is not config:
                # Keep the attempt spent unless the roster wait crossed into a different policy.
                refreshed = not agent_reply_membership_policy_changed(config, replacement)
            snapshot = current
            continue
        agents, pending = visibility
        if pending and not refreshed and embedded is not None:
            snapshot = await _refresh_memberships_and_rebind_snapshot(request, embedded)
            refreshed = True
            live_owners = None
            continue
        if pending and embedded is not None and not memberships.knows_joined_rooms():
            raise HTTPException(503, "Room membership is currently unavailable.")
        return ClientAgentsResponse(agents=agents)


class _MatrixDevicePin(BaseModel):
    user_id: str
    device_id: str
    ed25519: str
    curve25519: str


class _MatrixDevicesResponse(BaseModel):
    v: Literal[1] = 1
    devices: list[_MatrixDevicePin]


def _device_pin(bot: AgentBot, paths: RuntimePaths) -> _MatrixDevicePin | None:
    client = matrix_http_bot_client(bot, paths)
    target = bot.orchestrator.matrix_http_target
    if (
        client is None
        or client.olm is None
        or not client.device_id
        or client.on_matrix_http_event is None
        or target is None
        or target.closing
    ):
        return None
    keys = client.olm.account.identity_keys
    return _MatrixDevicePin(
        user_id=client.user_id,
        device_id=client.device_id,
        ed25519=keys["ed25519"].rstrip("="),
        curve25519=keys["curve25519"].rstrip("="),
    )


@matrix_devices_router.get("/matrix-devices")
async def _list_matrix_devices(request: Request) -> _MatrixDevicesResponse:
    """Supply trusted HTTPS pins only for currently reachable devices visible to this client session."""
    session = presented_session(request)
    paths = bind_current_request_snapshot(request).runtime_paths
    if not matrix_http_enabled(paths):
        return _MatrixDevicesResponse(devices=[])
    discovery = await _discover_agents(request, session.user_id, include_current_rooms=True)
    presented_session(request)  # A room-membership or roster read could outlast the session.
    visible = {agent.user_id for agent in discovery.agents}
    devices = [
        pin
        for bot in (app_state(request.app).room_bots or {}).values()
        if bot.client is not None and bot.client.user_id in visible and (pin := _device_pin(bot, paths)) is not None
    ]
    return _MatrixDevicesResponse(devices=sorted(devices, key=lambda pin: (pin.user_id, pin.device_id)))
