"""Dashboard credential scope resolution and authorization checks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from fastapi import HTTPException, Request

from mindroom.api import config_lifecycle
from mindroom.api.auth_user import request_auth_user
from mindroom.authorization import (
    is_sender_allowed_for_agent_credential_management,
    is_sender_allowed_for_agent_oauth_connection,
)
from mindroom.config.resolution import agent_policy
from mindroom.matrix.identity import try_parse_historical_matrix_user_id
from mindroom.requester_identity import is_platform_administrator, resolve_human_requester_alias
from mindroom.tool_system.worker_routing import ToolExecutionIdentity, WorkerScope, build_requester_execution_identity

if TYPE_CHECKING:
    from mindroom.agent_policy import ResolvedAgentPolicy
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths

__all__ = [
    "AgentNotConnectableError",
    "build_dashboard_execution_identity",
    "dashboard_scope_label",
    "reject_unbound_private_dashboard_requester",
    "require_agent_credential_management_authorized",
    "require_agent_oauth_connection_authorized",
    "require_platform_administrator_authorized",
    "resolve_dashboard_agent_execution_scope_request",
    "resolve_dashboard_execution_scope_override",
]


class AgentNotConnectableError(HTTPException):
    """The request names an agent that is unknown or the requester may not connect accounts for.

    Its detail repeats that name from the request, which browser pages never show.
    """


@dataclass(frozen=True)
class _DashboardAgentExecutionScopeResolution:
    """Resolved dashboard scope request for one agent selection."""

    agent_name: str | None
    persisted_policy: ResolvedAgentPolicy | None
    persisted_execution_scope: WorkerScope | None
    requested_execution_scope: WorkerScope | None
    execution_scope_override_provided: bool
    draft_scope_preview: bool


def reject_unbound_private_dashboard_requester(
    execution_scope: WorkerScope,
    execution_identity: ToolExecutionIdentity,
) -> None:
    """Reject private-scope dashboard requests without a Matrix requester identity."""
    if execution_scope not in {"user", "user_agent"}:
        return
    if try_parse_historical_matrix_user_id(execution_identity.requester_id):
        return
    raise HTTPException(
        status_code=400,
        detail=(
            "Dashboard credential management for private user scopes requires a Matrix requester identity. "
            "Set MINDROOM_OWNER_USER_ID to your Matrix user ID, or run MindRoom under Matrix authentication."
        ),
    )


def build_dashboard_execution_identity(
    request: Request,
    agent_name: str,
    *,
    config: Config | None,
    runtime_paths: RuntimePaths,
) -> ToolExecutionIdentity:
    """Build one dashboard-scoped execution identity for API credential and tool lookups.

    This is a boundary helper for dashboard/API requests only.
    It uses the authenticated dashboard user as the requester, not any Matrix sender,
    and it exists solely so dashboard previews hit the same scoped-runtime seams as
    live requests once an execution scope is chosen.
    """
    auth_user = request_auth_user(request)
    requester_id = auth_user.requester_id(runtime_paths) if auth_user is not None else None
    if requester_id is not None and config is not None:
        requester_id = resolve_human_requester_alias(requester_id, config, runtime_paths)
    return build_requester_execution_identity(
        agent_name=agent_name,
        runtime_paths=runtime_paths,
        requester_id=requester_id,
    )


def dashboard_scope_label(
    *,
    config_labeled_scope: str,
    execution_scope: WorkerScope | None,
    execution_scope_override_provided: bool,
) -> str:
    """Return the user-facing scope label for one dashboard request."""
    if execution_scope_override_provided:
        if execution_scope is None:
            return "execution_scope=unscoped"
        return f"execution_scope={execution_scope}"
    return config_labeled_scope


def resolve_dashboard_execution_scope_override(
    request: Request,
) -> tuple[bool, WorkerScope | None]:
    """Return the explicit dashboard execution-scope override, if one was provided."""
    raw_execution_scope = request.query_params.get("execution_scope")
    if raw_execution_scope is None or raw_execution_scope == "":
        return False, None
    if raw_execution_scope == "unscoped":
        return True, None
    if raw_execution_scope in {"shared", "user", "user_agent"}:
        return True, raw_execution_scope
    raise HTTPException(
        status_code=400,
        detail=("Query parameter 'execution_scope' must be one of 'shared', 'user', 'user_agent', or 'unscoped'."),
    )


def resolve_dashboard_agent_execution_scope_request(
    *,
    config: Config,
    agent_name: str | None,
    execution_scope_override_provided: bool,
    execution_scope_override: WorkerScope | None,
    allow_draft_override: bool,
) -> _DashboardAgentExecutionScopeResolution:
    """Resolve one dashboard execution-scope request against persisted agent config.

    Tools may preview draft execution scopes, but persistent credential writes must
    stay bound to the saved config. This helper keeps that policy in one place.
    """
    if agent_name is None:
        if execution_scope_override_provided:
            raise HTTPException(
                status_code=400,
                detail="Query parameter 'execution_scope' requires agent_name on the dashboard API.",
            )
        return _DashboardAgentExecutionScopeResolution(
            agent_name=None,
            persisted_policy=None,
            persisted_execution_scope=None,
            requested_execution_scope=None,
            execution_scope_override_provided=False,
            draft_scope_preview=False,
        )

    if agent_name not in config.agents:
        if not allow_draft_override:
            raise AgentNotConnectableError(status_code=404, detail=f"Unknown agent: {agent_name}")
        # A draft agent exists only in the dashboard's unsaved config, so resolve it
        # as an agent-less scope preview: no persisted policy, no per-agent
        # authorization, and never an authoritative credential status.
        return _DashboardAgentExecutionScopeResolution(
            agent_name=None,
            persisted_policy=None,
            persisted_execution_scope=None,
            requested_execution_scope=(
                execution_scope_override if execution_scope_override_provided else config.defaults.worker_scope
            ),
            execution_scope_override_provided=execution_scope_override_provided,
            draft_scope_preview=True,
        )

    persisted_policy = agent_policy(config, agent_name)
    persisted_execution_scope = persisted_policy.effective_execution_scope
    requested_execution_scope = (
        execution_scope_override if execution_scope_override_provided else persisted_execution_scope
    )
    draft_scope_preview = execution_scope_override_provided and requested_execution_scope != persisted_execution_scope
    if draft_scope_preview and not allow_draft_override:
        requested_scope_label = dashboard_scope_label(
            config_labeled_scope=persisted_policy.scope_label,
            execution_scope=requested_execution_scope,
            execution_scope_override_provided=True,
        )
        persisted_scope_label = persisted_policy.scope_label
        raise HTTPException(
            status_code=409,
            detail=(
                f"Save the configuration before managing credentials for agent '{agent_name}' with "
                f"{requested_scope_label}. Persisted scope is {persisted_scope_label}."
            ),
        )
    return _DashboardAgentExecutionScopeResolution(
        agent_name=agent_name,
        persisted_policy=persisted_policy,
        persisted_execution_scope=persisted_execution_scope,
        requested_execution_scope=requested_execution_scope,
        execution_scope_override_provided=execution_scope_override_provided,
        draft_scope_preview=draft_scope_preview,
    )


def require_agent_credential_management_authorized(
    request: Request,
    *,
    config: Config,
    runtime_paths: RuntimePaths,
    agent_name: str,
) -> ToolExecutionIdentity:
    """Require the dashboard requester to be allowed to manage one agent's credentials."""
    execution_identity = build_dashboard_execution_identity(
        request,
        agent_name,
        config=config,
        runtime_paths=runtime_paths,
    )
    requester_id = execution_identity.requester_id
    if requester_id is None or not is_sender_allowed_for_agent_credential_management(
        requester_id,
        agent_name=agent_name,
        config=config,
        runtime_paths=runtime_paths,
    ):
        raise HTTPException(status_code=403, detail=f"Not authorized to manage credentials for agent '{agent_name}'")
    return execution_identity


def require_agent_oauth_connection_authorized(
    request: Request,
    *,
    config: Config,
    runtime_paths: RuntimePaths,
    agent_name: str,
    requester_owned: bool = False,
) -> ToolExecutionIdentity:
    """Require requester-private or managed-agent authority for OAuth connections."""
    execution_identity = build_dashboard_execution_identity(
        request,
        agent_name,
        config=config,
        runtime_paths=runtime_paths,
    )
    requester_id = execution_identity.requester_id
    if requester_id is None or not is_sender_allowed_for_agent_oauth_connection(
        requester_id,
        agent_name,
        config,
        runtime_paths,
        config_lifecycle.app_state(request.app).runtime.agent_reply_memberships,
        requester_owned=requester_owned,
    ):
        raise AgentNotConnectableError(
            status_code=403,
            detail=f"Not authorized to manage OAuth connections for agent '{agent_name}'",
        )
    return execution_identity


def require_platform_administrator_authorized(
    request: Request,
    *,
    config: Config,
    runtime_paths: RuntimePaths,
) -> ToolExecutionIdentity:
    """Require platform-administrator authority for a global credential target."""
    execution_identity = build_dashboard_execution_identity(
        request,
        "global_credentials",
        config=config,
        runtime_paths=runtime_paths,
    )
    requester_id = execution_identity.requester_id
    if requester_id is None or not is_platform_administrator(requester_id, config, runtime_paths):
        raise HTTPException(status_code=403, detail="Not authorized to manage global credential configuration")
    return execution_identity
