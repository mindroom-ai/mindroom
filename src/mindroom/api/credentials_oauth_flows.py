"""Pending OAuth state for dashboard, conversation and Chat credential flows.

Owns issue/consume of the opaque OAuth state that binds one OAuth connect
request to its authorization mode and credential target.
"""

from __future__ import annotations

import hashlib
import secrets
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

from fastapi import HTTPException, Request

from mindroom.api import config_lifecycle
from mindroom.api.auth_user import AuthSource, require_request_auth_user
from mindroom.api.connection_agents import CONNECTIONS_HEADERS, require_connections_public_origin
from mindroom.api.dashboard_credential_scope import resolve_dashboard_execution_scope_override
from mindroom.oauth.providers import OAuthProviderError
from mindroom.oauth.state import consume_opaque_oauth_state, issue_opaque_oauth_state, read_opaque_oauth_state

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from mindroom.constants import RuntimePaths
    from mindroom.tool_system.worker_routing import WorkerScope

__all__ = [
    "CONNECTIONS_PENDING_OAUTH_STATE_KIND",
    "PendingOAuthState",
    "consume_connections_oauth_callback",
    "consume_connections_oauth_receipt",
    "consume_pending_oauth_request",
    "issue_connections_oauth_receipt",
    "issue_pending_oauth_state",
    "pending_oauth_opener_notice",
    "pending_oauth_state_browser_auth_source",
]

_PENDING_OAUTH_STATE_TTL_SECONDS = 600
_PENDING_OAUTH_STATE_KIND = "dashboard_oauth_state"
CONNECTIONS_PENDING_OAUTH_STATE_KIND = "connections_api_oauth_state"
_CONNECTIONS_OAUTH_RECEIPT_KIND = "connections_api_oauth_receipt"
# The hosted Google relay's sealed code lives at most five minutes; a return code must not extend that window.
_CONNECTIONS_OAUTH_RECEIPT_TTL_SECONDS = 180


@dataclass(frozen=True)
class PendingOAuthState:
    """Pending OAuth connect request bound to its initiating authorization mode.

    `group_members` holds one credential target per member of a consent group sign-in, empty for any other flow.
    """

    agent_name: str | None
    execution_scope_override_provided: bool
    execution_scope_override: WorkerScope | None
    payload: dict[str, str] | None
    code_verifier: str | None
    token_url: str | None
    credential_service: str | None = None
    group_members: tuple[dict[str, str], ...] = ()
    include_optional_scopes: bool = False
    egress_flow: bool = False
    egress_service: str | None = None


def issue_pending_oauth_state(
    request: Request,
    service: str,
    agent_name: str | None = None,
    *,
    payload: dict[str, str] | None = None,
    code_verifier: str | None = None,
    token_url: str | None = None,
    browser_user_required: bool = True,
    opener_origin: str | None = None,
    flow_id: str | None = None,
    credential_service: str | None = None,
    group_members: Sequence[Mapping[str, str]] = (),
    include_optional_scopes: bool = False,
    egress_flow: bool = False,
    egress_service: str | None = None,
    completion_secret: str | None = None,
) -> str:
    """Create opaque OAuth state bound to a browser user or conversation capability.

    `opener_origin` is the already validated origin of the page that started the flow, which the popup's last page
    tells how the flow ended. `flow_id` correlates that notice with one UI popup, without exposing its OAuth state.
    `credential_service` is the name the callback stores the connection under instead of the
    provider's own, for an Agent Keys service's own account. `group_members` is each member's credential target for a
    consent group sign-in. An `egress_flow` verifies access without toolkit-specific settings.
    """
    if browser_user_required:
        auth_user = require_request_auth_user(request)
        execution_scope_override_provided, execution_scope_override = resolve_dashboard_execution_scope_override(
            request,
        )
    else:
        auth_user = None
        execution_scope_override_provided, execution_scope_override = False, None
    runtime_paths = config_lifecycle.bind_current_request_snapshot(request).runtime_paths
    kind = _PENDING_OAUTH_STATE_KIND
    chat_binding: dict[str, str] = {}
    if auth_user is not None and auth_user.source is AuthSource.CONNECTIONS_BEARER:
        # Chat starts always issue both.
        assert completion_secret
        assert flow_id
        kind = CONNECTIONS_PENDING_OAUTH_STATE_KIND
        chat_binding = {
            "client_origin": request.headers["origin"],
            "deployment_origin": require_connections_public_origin(request, runtime_paths),
            "secret_digest": _completion_secret_digest(completion_secret),
            "egress_service": egress_service or "",
        }
    return issue_opaque_oauth_state(
        runtime_paths,
        kind=kind,
        ttl_seconds=_PENDING_OAUTH_STATE_TTL_SECONDS,
        data={
            "service": service,
            "user_id": auth_user.user_id if auth_user is not None else "",
            "auth_source": auth_user.source.value if auth_user is not None else "",
            "browser_user_required": browser_user_required,
            "agent_name": agent_name or "",
            "execution_scope_override_provided": execution_scope_override_provided,
            "execution_scope_override": execution_scope_override or "",
            "payload": payload or {},
            "code_verifier": code_verifier or "",
            "token_url": token_url or "",
            "opener_origin": opener_origin or "",
            "flow_id": flow_id or "",
            "credential_service": credential_service or "",
            "include_optional_scopes": include_optional_scopes,
            "egress_flow": egress_flow,
            **chat_binding,
            # Only a consent group sign-in records members.
            **({"group_members": [dict(member) for member in group_members]} if group_members else {}),
        },
    )


def _completion_secret_digest(secret: str) -> str:
    return hashlib.sha256(secret.encode("ascii")).hexdigest()


def _invalid_receipt() -> HTTPException:
    return HTTPException(400, "OAuth return code is invalid or expired", headers=CONNECTIONS_HEADERS)


def consume_connections_oauth_callback(
    request: Request,
    paths: RuntimePaths,
    service: str,
    state: str,
) -> dict[str, object] | None:
    """Consume Chat's pending provider state, never a standalone, dashboard or MCP flow's state."""
    try:
        data = read_opaque_oauth_state(paths, kind=CONNECTIONS_PENDING_OAUTH_STATE_KIND, token=state)
    except OAuthProviderError:
        return None  # The standalone path can validate its own kind.
    if data.get("service") != service or data.get("deployment_origin") != require_connections_public_origin(
        request,
        paths,
    ):
        raise _invalid_receipt()
    try:
        return consume_opaque_oauth_state(paths, kind=CONNECTIONS_PENDING_OAUTH_STATE_KIND, token=state)
    except OAuthProviderError as exc:
        raise _invalid_receipt() from exc


def issue_connections_oauth_receipt(request: Request, data: dict[str, object], code: str) -> str:
    """Hold the unexchanged provider code in opaque, expiring state, not in the browser's receipt."""
    paths = config_lifecycle.bind_current_request_snapshot(request).runtime_paths
    return issue_opaque_oauth_state(
        paths,
        kind=_CONNECTIONS_OAUTH_RECEIPT_KIND,
        ttl_seconds=_CONNECTIONS_OAUTH_RECEIPT_TTL_SECONDS,
        data={**data, "code": code},
    )


def consume_connections_oauth_receipt(
    request: Request,
    *,
    provider: str,
    flow_id: str,
    completion_secret: str,
    receipt: str,
) -> tuple[PendingOAuthState, str]:
    """Match all parts of the authenticated Chat flow before irreversibly consuming its receipt."""
    user = require_request_auth_user(request)
    paths = config_lifecycle.bind_current_request_snapshot(request).runtime_paths
    try:
        data = read_opaque_oauth_state(paths, kind=_CONNECTIONS_OAUTH_RECEIPT_KIND, token=receipt)
    except OAuthProviderError as exc:
        raise _invalid_receipt() from exc
    if (
        user.source is not AuthSource.CONNECTIONS_BEARER
        or data.get("auth_source") != user.source
        or data.get("user_id") != user.user_id
        or data.get("client_origin") != request.headers.get("origin")
        or data.get("deployment_origin") != require_connections_public_origin(request, paths)
    ):
        raise HTTPException(403, "OAuth return code is not for this Connections session", headers=CONNECTIONS_HEADERS)
    digest = data.get("secret_digest")
    code = data.get("code")
    if (
        data.get("service") != provider
        or data.get("flow_id") != flow_id
        or not isinstance(digest, str)
        or not secrets.compare_digest(digest, _completion_secret_digest(completion_secret))
        or not isinstance(code, str)
        or not code
    ):
        raise _invalid_receipt()
    try:
        consume_opaque_oauth_state(paths, kind=_CONNECTIONS_OAUTH_RECEIPT_KIND, token=receipt)
    except OAuthProviderError as exc:
        raise _invalid_receipt() from exc
    return _parse_pending_oauth_state(data), code


def _read_pending_oauth_request(request: Request, service: str, state: str) -> dict[str, object]:
    """Read and validate pending OAuth state without consuming it."""
    runtime_paths = config_lifecycle.bind_current_request_snapshot(request).runtime_paths
    try:
        data = read_opaque_oauth_state(runtime_paths, kind=_PENDING_OAUTH_STATE_KIND, token=state)
    except OAuthProviderError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if data.get("service") != service:
        raise HTTPException(status_code=400, detail="OAuth state does not match this integration")
    return data


def pending_oauth_state_browser_auth_source(request: Request, service: str, state: str) -> str | None:
    """Return how the browser user that issued pending OAuth state authenticated, or None when none is bound."""
    data = _read_pending_oauth_request(request, service, state)
    if data.get("browser_user_required") is False:
        return None
    auth_source = data.get("auth_source")
    return auth_source if isinstance(auth_source, str) else ""


def pending_oauth_opener_notice(request: Request, service: str, state: str | None) -> tuple[str | None, str | None]:
    """Read the recorded opener origin and UI flow ID without consuming the state or failing for unusable state."""
    if not state:
        return None, None
    try:
        data = _read_pending_oauth_request(request, service, state)
    except HTTPException:
        return None, None
    origin = data.get("opener_origin")
    flow_id = data.get("flow_id")
    return (
        origin if isinstance(origin, str) and origin else None,
        flow_id if isinstance(flow_id, str) and flow_id else None,
    )


def _string_mapping(value: object) -> dict[str, str] | None:
    """Return `value` when it is a mapping of strings to strings, as pending state stores one."""
    if isinstance(value, dict) and all(isinstance(key, str) and isinstance(item, str) for key, item in value.items()):
        return cast("dict[str, str]", value)
    return None


def _group_members(value: object) -> tuple[dict[str, str], ...]:
    """Return every member a consent group sign-in's pending state stores, none for any other sign-in's state.

    A malformed member list refuses the callback, so a consent group sign-in never stores its grant for fewer services.
    """
    if value is None:
        return ()
    members = tuple(_string_mapping(member) for member in value) if isinstance(value, list) else ()
    if not members or None in members:
        raise HTTPException(status_code=400, detail="OAuth state does not record its consent group members correctly")
    return cast("tuple[dict[str, str], ...]", members)


def consume_pending_oauth_request(request: Request, service: str, state: str) -> PendingOAuthState:
    """Consume and validate a previously issued OAuth state token."""
    runtime_paths = config_lifecycle.bind_current_request_snapshot(request).runtime_paths
    data = _read_pending_oauth_request(request, service, state)
    browser_user_required = data.get("browser_user_required") is not False
    if browser_user_required and data.get("user_id") != require_request_auth_user(request).user_id:
        raise HTTPException(status_code=403, detail="OAuth state does not belong to the current user")
    try:
        consume_opaque_oauth_state(runtime_paths, kind=_PENDING_OAUTH_STATE_KIND, token=state)
    except OAuthProviderError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _parse_pending_oauth_state(data)


def _parse_pending_oauth_state(data: dict[str, object]) -> PendingOAuthState:
    execution_scope_raw = data.get("execution_scope_override")
    execution_scope_override = execution_scope_raw if execution_scope_raw in {"shared", "user", "user_agent"} else None
    agent_name = data.get("agent_name")
    code_verifier = data.get("code_verifier")
    token_url = data.get("token_url")
    credential_service = data.get("credential_service")
    egress_service = data.get("egress_service")
    return PendingOAuthState(
        agent_name=agent_name if isinstance(agent_name, str) and agent_name else None,
        execution_scope_override_provided=data.get("execution_scope_override_provided") is True,
        execution_scope_override=cast("WorkerScope | None", execution_scope_override),
        payload=_string_mapping(data.get("payload")),
        code_verifier=code_verifier if isinstance(code_verifier, str) and code_verifier else None,
        token_url=token_url if isinstance(token_url, str) and token_url else None,
        credential_service=credential_service if isinstance(credential_service, str) and credential_service else None,
        group_members=_group_members(data.get("group_members")),
        include_optional_scopes=data.get("include_optional_scopes") is True,
        egress_flow=data.get("egress_flow") is True,
        egress_service=egress_service if isinstance(egress_service, str) and egress_service else None,
    )
