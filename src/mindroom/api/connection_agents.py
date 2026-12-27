"""Canonical user access and agent tool targets for Connections and MCP callers."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, Literal

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict

from mindroom.agent_reply_membership import AgentReplyMembershipIndex
from mindroom.api.auth import require_same_origin
from mindroom.authorization import is_sender_allowed_for_agent_credential_management, is_sender_allowed_for_responder
from mindroom.config.resolution import agent_policy
from mindroom.entity_resolution import prepared_entity_names_by_user_id
from mindroom.matrix.identity import try_parse_historical_matrix_user_id
from mindroom.mcp_gateway.types import GatewayOwner
from mindroom.origins import deployment_origin, is_local_origin
from mindroom.requester_identity import resolve_human_requester_alias
from mindroom.runtime_resolution import resolve_agent_execution
from mindroom.tool_system.plugins import ConfigPlugins, config_plugins
from mindroom.tool_system.worker_routing import WorkerScope, build_tool_execution_identity

if TYPE_CHECKING:
    from collections.abc import Awaitable

    from fastapi import Request

    from mindroom.api.config_lifecycle import ApiSnapshot
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.tool_system.worker_routing import ResolvedWorkerTarget, ToolExecutionIdentity

__all__ = [
    "CONNECTIONS_HEADERS",
    "SHARED_CREDENTIALS_GATEWAY_MESSAGE",
    "AccountScope",
    "AgentToolContext",
    "ConnectionUserContext",
    "EmptyMutation",
    "build_connection_agent_target",
    "masked_oauth_call",
    "oauth_account_scope",
    "require_connections_public_origin",
    "require_connections_same_origin",
    "require_current_account",
    "resolve_connection_agent",
    "resolve_connection_user",
]

CONNECTIONS_HEADERS = {"Cache-Control": "private, no-store", "Referrer-Policy": "no-referrer"}


class EmptyMutation(BaseModel):
    """The body of a portal change that takes no fields, so a misspelled field is refused rather than ignored."""

    model_config = ConfigDict(extra="forbid")


type AccountScope = WorkerScope | Literal["unscoped"]


def oauth_account_scope(worker_scope: WorkerScope | None, *, requester_scoped: bool) -> AccountScope:
    """Report the credential audience: requester-owned OAuth always uses a per-user target."""
    return "user" if requester_scoped else worker_scope or "unscoped"


def require_current_account(matches: bool) -> None:
    """Refuse a stale review of the authorized account target without exposing the new target."""
    if not matches:
        raise HTTPException(
            412,
            "Account access changed. Reopen Connections and review who can use this account.",
            headers=CONNECTIONS_HEADERS,
        )


SHARED_CREDENTIALS_GATEWAY_MESSAGE = (
    "This shared agent runs tools with credentials shared by all its users and is not available through MCP. "
    "Use it in MindRoom chat."
)


def require_connections_public_origin(request: Request, runtime_paths: RuntimePaths) -> str:
    """Return this deployment's origin, refusing one that is plain HTTP outside local addresses."""
    expected = deployment_origin(runtime_paths.env_value("MINDROOM_PUBLIC_URL"), str(request.base_url))
    if expected is None or not (expected.startswith("https://") or is_local_origin(expected)):
        raise HTTPException(
            403,
            "Connections require an HTTPS public origin, or HTTP on a local address",
            headers=CONNECTIONS_HEADERS,
        )
    return expected


def require_connections_same_origin(
    request: Request,
    runtime_paths: RuntimePaths,
    *,
    detail: str = "Connection changes require a same-origin request",
) -> None:
    """Reject mutations from another origin (shared helper for connections and egress routes)."""
    expected = require_connections_public_origin(request, runtime_paths)
    require_same_origin(
        request,
        expected,
        detail=detail,
        headers=CONNECTIONS_HEADERS,
    )


async def masked_oauth_call[T](call: Awaitable[T], detail: str) -> T:
    """Await a portal route's OAuth call; a refusal keeps its status but says only `detail`, with the portal headers."""
    try:
        return await call
    except HTTPException as exc:
        raise HTTPException(exc.status_code, detail, headers=CONNECTIONS_HEADERS) from exc


@dataclass(frozen=True)
class AgentToolContext:
    """One authorized agent with an explicit requester and execution target."""

    agent_name: str
    requester_id: str
    config: Config
    runtime_paths: RuntimePaths
    execution_identity: ToolExecutionIdentity
    worker_target: ResolvedWorkerTarget

    @cached_property
    def plugins(self) -> ConfigPlugins:
        """The plugin view this request captures on first use, so its tools and tool hooks share one generation."""
        return config_plugins(self.config, self.runtime_paths)


@dataclass(frozen=True)
class ConnectionUserContext:
    """A verified user and the agent choices allowed by the current configuration."""

    owner: GatewayOwner
    config: Config
    runtime_paths: RuntimePaths
    agent_names: tuple[str, ...]
    personal_agent_name: str | None
    credential_agent_names: tuple[str, ...]
    gateway_agent_names: tuple[str, ...]

    @property
    def visible_agent_names(self) -> tuple[str, ...]:
        """Show agents the user can execute or whose credentials they can manage, in config declaration order."""
        eligible = set(self.agent_names) | set(self.credential_agent_names)
        return tuple(name for name in self.config.agents if name in eligible)


def resolve_connection_user(
    snapshot: ApiSnapshot,
    authenticated_user_id: str,
    *,
    account_id: str | None = None,
    membership_index: AgentReplyMembershipIndex | None = None,
    include_current_rooms: bool = False,
) -> ConnectionUserContext:
    """Resolve current agent eligibility without constructing execution targets."""
    paths = snapshot.runtime_paths
    agent_name = (paths.env_value("MINDROOM_CONNECTIONS_AGENT") or "").strip()
    config = snapshot.runtime_config
    if config is None:
        raise HTTPException(503, "Connections are unavailable", headers=CONNECTIONS_HEADERS)
    if agent_name and (agent_name not in config.agents or config.agents[agent_name].private is None):
        raise HTTPException(403, "MINDROOM_CONNECTIONS_AGENT must name a private agent", headers=CONNECTIONS_HEADERS)
    if try_parse_historical_matrix_user_id(authenticated_user_id) is None:
        raise HTTPException(
            403,
            "Connections require a verified Matrix identity",
            headers=CONNECTIONS_HEADERS,
        )
    requester_id = resolve_human_requester_alias(authenticated_user_id, config, paths)
    memberships = membership_index if membership_index is not None else AgentReplyMembershipIndex()
    rooms = {}
    if include_current_rooms:
        cojoined = memberships.cojoined_rooms_by_user_id(requester_id, config)
        if cojoined:
            rooms = {
                name: cojoined[mxid]
                for mxid, name in prepared_entity_names_by_user_id(config, paths).items()
                if mxid in cojoined
            }
    usable = tuple(
        name
        for name in config.agents
        if is_sender_allowed_for_responder(requester_id, name, rooms.get(name), config, paths, memberships)
    )
    personal_agent_name = agent_name if agent_name in usable else None
    # Users manage their own connections on every agent they may use; shared ones need explicit authority.
    managed = tuple(
        name
        for name, agent in config.agents.items()
        if agent.private is None
        and is_sender_allowed_for_agent_credential_management(requester_id, name, config, paths)
    )
    # With a shared or unset worker scope, every requester runs tools with the same credentials and worker.
    # The gateway runs tools without the agent's instructions, so those agents need an explicit opt-in.
    gateway = tuple(
        name
        for name in usable
        if agent_policy(config, name).effective_execution_scope in {"user", "user_agent"}
        or config.agents[name].mcp_gateway_shared_credentials
    )
    return ConnectionUserContext(
        GatewayOwner(authenticated_user_id, requester_id, account_id),
        config,
        paths,
        usable,
        personal_agent_name,
        managed,
        gateway,
    )


def _connection_agent_identity_and_target(
    config: Config,
    runtime_paths: RuntimePaths,
    requester_id: str,
    agent_name: str,
) -> tuple[ToolExecutionIdentity, ResolvedWorkerTarget]:
    """Build the execution identity and worker target for one agent and requester."""
    identity = build_tool_execution_identity(
        channel="mcp",
        agent_name=agent_name,
        runtime_paths=runtime_paths,
        requester_id=requester_id,
        room_id=None,
        thread_id=None,
        resolved_thread_id=None,
        session_id=None,
    )
    return identity, resolve_agent_execution(
        agent_name,
        config,
        runtime_paths,
        execution_identity=identity,
    ).worker_target


def build_connection_agent_target(
    config: Config,
    runtime_paths: RuntimePaths,
    requester_id: str,
    agent_name: str,
) -> ResolvedWorkerTarget:
    """Build an agent worker target for authorized connection and credential operations."""
    return _connection_agent_identity_and_target(config, runtime_paths, requester_id, agent_name)[1]


def resolve_connection_agent(
    user: ConnectionUserContext,
    agent_name: str,
) -> AgentToolContext:
    """Build one eligible agent target using its actual privacy and execution scope."""
    if agent_name not in user.agent_names:
        raise HTTPException(404, "Agent is not available", headers=CONNECTIONS_HEADERS)
    identity, target = _connection_agent_identity_and_target(
        user.config,
        user.runtime_paths,
        user.owner.requester_id,
        agent_name,
    )
    return AgentToolContext(
        agent_name,
        user.owner.requester_id,
        user.config,
        user.runtime_paths,
        identity,
        target,
    )
