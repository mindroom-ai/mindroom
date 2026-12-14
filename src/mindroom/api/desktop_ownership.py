"""Read-only discovery of the caller's user-owned Desktop agents."""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated

from fastapi import APIRouter, Header, HTTPException, Request
from pydantic import BaseModel

from mindroom.api.app_state import app_state
from mindroom.api.config_lifecycle import bind_current_request_snapshot, rebind_current_request_snapshot
from mindroom.desktop.configuration import desktop_pairing_error, desktop_pairing_owners, read_desktop_pairing_roster
from mindroom.entity_resolution import MissingManagedEntityAccountError, current_entity_id
from mindroom.matrix_identifiers import has_agent_username
from mindroom.matrix_openid import MatrixOpenIDError, verify_unbound_matrix_openid
from mindroom.requester_identity import is_historical_managed_entity_id, is_human_requester_id

if TYPE_CHECKING:
    from mindroom.api.app_state import EmbeddedRuntime
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths

__all__ = ["OWNED_AGENTS_PATH", "OwnedDesktopAgent", "OwnedDesktopAgentsResponse", "owned_agents", "router"]

router = APIRouter(tags=["Desktop"])
OWNED_AGENTS_PATH = "/v1/desktop/owned-agents"
_NOT_READY_DETAIL = "Desktop agents are not ready yet. Please retry."


class OwnedDesktopAgent(BaseModel):
    """A listed agent's Matrix ID and the config name used for Desktop pairing."""

    user_id: str
    agent_name: str


class OwnedDesktopAgentsResponse(BaseModel):
    """Active agents the caller can pair over Desktop."""

    owned_agents: list[OwnedDesktopAgent]


def _require_human_requester(user_id: str, config: Config, paths: RuntimePaths) -> None:
    if (
        has_agent_username(user_id)
        or is_historical_managed_entity_id(user_id, config, paths)
        or not is_human_requester_id(user_id, config, paths)
    ):
        raise HTTPException(403, "Only human Matrix accounts can discover owned Desktop agents.")


def _discover_owned_agents(
    config: Config,
    paths: RuntimePaths,
    user_id: str,
    embedded: EmbeddedRuntime | None,
) -> list[OwnedDesktopAgent]:
    # A pending reload may introduce an agent the current snapshot cannot enumerate yet.
    if embedded is not None and (
        embedded.response_admission_gate.closed or embedded.config_reload_status().status in {"unavailable", "pending"}
    ):
        raise HTTPException(503, _NOT_READY_DETAIL)

    roster = read_desktop_pairing_roster(paths)

    def can_pair(candidate: Config, name: str) -> bool:
        owners = desktop_pairing_owners(candidate, name, paths, roster=roster)
        return user_id in (owners or ()) and desktop_pairing_error(candidate, name) is None

    if embedded is None:
        return [
            OwnedDesktopAgent(user_id=current_entity_id(name, paths).full_id, agent_name=name)
            for name in config.agents
            if can_pair(config, name)
        ]

    agents = []
    for name in config.agents:
        bot = embedded.agent_bot(name)
        disabled = embedded.agent_is_disabled(name)
        applied = bot.config if bot is not None else config
        if applied is not config:
            _require_human_requester(user_id, applied, paths)
        applied_can_pair = can_pair(applied, name)
        if disabled:
            # Fleet-wide edits can also retry startup; source-only edits never do.
            if not can_pair(config, name) or (
                bot is not None
                and applied_can_pair
                and (
                    applied is config
                    or (
                        applied.runtime_model_dump() == config.runtime_model_dump()
                        and applied.tool_approval == config.tool_approval
                    )
                )
            ):
                continue
        elif not applied_can_pair and (applied is config or not can_pair(config, name)):
            continue
        # A committed grant may still be pending, and fleet replacement quiesces ingestion before clearing running.
        if (
            disabled
            or not applied_can_pair
            or bot is None
            or not bot.running
            or bot.client is None
            or not bot.observes_room_members
            or not bot.accepting_work
            or bot.ingestion_quiesced
        ):
            # A 200 omission looks like a stable lack of ownership to clients.
            raise HTTPException(503, _NOT_READY_DETAIL)
        agents.append(OwnedDesktopAgent(user_id=bot.matrix_id.full_id, agent_name=name))
    return agents


@router.get(OWNED_AGENTS_PATH)
async def owned_agents(
    request: Request,
    openid_token: Annotated[str | None, Header(alias="X-Matrix-OpenID-Token")] = None,
) -> OwnedDesktopAgentsResponse:
    """List the Matrix IDs and config names of active, pairing-eligible agents the caller owns."""
    token = (openid_token or "").strip()
    if not token:
        raise HTTPException(401, "Missing Matrix OpenID token.")

    paths = bind_current_request_snapshot(request).runtime_paths
    try:
        user_id = await verify_unbound_matrix_openid(token, paths)
    except MatrixOpenIDError as error:
        raise HTTPException(error.status_code, error.detail) from None

    snapshot = rebind_current_request_snapshot(request)
    config = snapshot.runtime_config
    if config is None:
        raise HTTPException(503, "Desktop ownership configuration is unavailable.")
    _require_human_requester(user_id, config, paths)

    try:
        agents = _discover_owned_agents(config, paths, user_id, app_state(request.app).embedded)
    except MissingManagedEntityAccountError:
        raise HTTPException(503, "Desktop agent identities are not available yet.") from None
    return OwnedDesktopAgentsResponse(owned_agents=sorted(agents, key=lambda agent: (agent.user_id, agent.agent_name)))
