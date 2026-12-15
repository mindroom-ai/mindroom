"""Generic OAuth API routes."""

from __future__ import annotations

import asyncio
import json
import re
import secrets
from contextlib import contextmanager
from dataclasses import dataclass, replace
from html import escape
from typing import TYPE_CHECKING, Annotated, Literal
from urllib.parse import urlencode, urlparse

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from pydantic import BaseModel, Field

from mindroom.api import config_lifecycle
from mindroom.api.app_state import app_state
from mindroom.api.auth import (
    allow_connections_session_for_oauth_flow,
    authenticate_user,
    dashboard_cors_origins,
    login_redirect_for_request,
    oauth_callback_hostname,
    verify_user,
)
from mindroom.api.auth_user import AuthSource, AuthUser, request_auth_user
from mindroom.api.config_lifecycle import snapshot_oauth_providers
from mindroom.api.connection_agents import CONNECTIONS_HEADERS
from mindroom.api.credentials_oauth_flows import (
    consume_connections_oauth_callback,
    consume_pending_oauth_request,
    issue_connections_oauth_receipt,
    issue_pending_oauth_state,
    pending_oauth_opener_notice,
    pending_oauth_state_browser_auth_source,
)
from mindroom.api.credentials_target import (
    resolve_request_credentials_target,
    resolve_requester_credentials_target,
    worker_target_for_credentials_target,
)
from mindroom.api.dashboard_credential_scope import (
    AgentNotConnectableError,
    build_dashboard_execution_identity,
    require_agent_oauth_connection_authorized,
)
from mindroom.authorization import is_sender_allowed_for_agent_oauth_connection
from mindroom.background_tasks import run_coroutine_until_complete
from mindroom.config.resolution import authored_tool_entries
from mindroom.credentials.manager import get_runtime_credentials_manager
from mindroom.logging_config import get_logger
from mindroom.oauth.credential_binding import (
    OAuthCredentialBinding,
    OAuthCredentialBindingParseError,
    oauth_credential_binding,
    oauth_credential_binding_payload,
    parse_oauth_credential_binding_payload,
)
from mindroom.oauth.credential_lifecycle import (
    OAuthCredentialConflictError,
    OAuthCredentialContext,
    OAuthCredentialsStatus,
    OAuthGroupMember,
    exchange_and_store_oauth_credentials,
    exchange_and_store_oauth_group_credentials,
    load_oauth_credentials_snapshot,
    load_oauth_credentials_status,
    oauth_account_label,
    oauth_credentials_have_scopes,
    oauth_credentials_usable,
    oauth_verified_claim,
    refresh_oauth_credentials,
    resolve_oauth_credential_context,
    verify_oauth_access,
)
from mindroom.oauth.credential_store import OAuthCredentialUnreadableError
from mindroom.oauth.discovery import client_id_metadata_document
from mindroom.oauth.google import with_google_account_picker
from mindroom.oauth.providers import (
    OAuthAccessVerificationResult,
    OAuthClaimValidationError,
    OAuthClientConfigResolution,
    OAuthClientSetupUnavailableError,
    OAuthConnectionIssue,
    OAuthProvider,
    OAuthProviderError,
    OAuthRefreshRejectedError,
    OAuthRuntimeBootstrapper,
    OAuthUserFacingError,
    is_oauth_loopback_hostname,
    is_valid_hosted_oauth_callback_for_request,
    oauth_consent_group_provider,
)
from mindroom.oauth.reset import (
    BrowserOAuthResetIntent,
    OAuthResetTargetError,
    consume_browser_oauth_reset_intent,
    lookup_browser_oauth_reset_intent,
    resolve_oauth_reset_target,
)
from mindroom.oauth.reset_execution import OAuthResetPreparationError, retire_and_reset_oauth_credentials
from mindroom.oauth.service import (
    OAuthConnectTarget,
    consume_oauth_connect_token,
    lookup_oauth_connect_token,
    oauth_connect_url,
    oauth_provider_service_account_configured,
    oauth_success_redirect_url,
)
from mindroom.origins import dashboard_origin
from mindroom.runtime_resolution import resolve_agent_execution
from mindroom.tool_system.plugins import config_plugins
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.settings import (
    ToolConfigOverrideError,
    ToolInitOverrideError,
    offered_functions,
    resolve_tool_settings,
)
from mindroom.tool_system.worker_routing import build_requester_execution_identity

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

    from mindroom.api.credentials_oauth_flows import PendingOAuthState
    from mindroom.api.credentials_target import RequestCredentialsTarget
    from mindroom.constants import RuntimePaths
    from mindroom.oauth.credential_lifecycle import OAuthGroupConnectResult, OAuthGroupSkipReason
    from mindroom.tool_system.worker_routing import WorkerScope

__all__ = [
    "ConnectionsOAuthConnectResponse",
    "ConnectionsOAuthResult",
    "OAuthClientSetupRequiredError",
    "OAuthConnectResponse",
    "OAuthStatusResponse",
    "PersonalConnectionView",
    "authorization_start_errors",
    "authorize",
    "callback",
    "client_metadata",
    "complete_connections_oauth",
    "confirm_reset",
    "connect",
    "connection_status",
    "dashboard_oauth_context",
    "disconnect",
    "personal_connection_view",
    "reset_and_authorize",
    "reset_connection",
    "router",
    "start_connect",
    "start_group_connect",
    "status",
    "success",
]

router = APIRouter(prefix="/api/oauth", tags=["oauth"])
logger = get_logger(__name__)
# What a popup's OAuth page posts to the page that opened it, which then stops waiting.
_OAUTH_OPENER_MESSAGE_TYPE = "mindroom-oauth"
_OAUTH_POPUP_CLOSE_DELAY_MS = 1500
_OAUTH_FLOW_ID_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,64}")
_OAUTH_CANCELLED_MESSAGE = "You cancelled. Nothing was connected."
_INVALID_ATLASSIAN_TOOL_SETTINGS = "The Atlassian tool settings are invalid."
_OAUTH_STALE_CONNECTION_MESSAGE = (
    "This OAuth connection changed before the request completed. Start the connection again from the dashboard "
    "or request a fresh connection link from the conversation."
)
_OAUTH_STALE_SHARED_RESET_MESSAGE = (
    "This shared OAuth connection changed before the reset completed, so nothing was deleted. "
    "Retry the original tool call; if it still fails, run reset_oauth_connection() again for a fresh reset link."
)
_OAUTH_BROWSER_SECURITY_HEADERS = {
    "Cache-Control": "no-store",
    "Referrer-Policy": "no-referrer",
}


class OAuthConnectResponse(BaseModel):
    """Authorization URL for an OAuth provider."""

    provider: str
    auth_url: str
    completion_origin: str
    flow_id: str | None = None


class ConnectionsOAuthConnectResponse(OAuthConnectResponse):
    """Chat's original dialog also receives an independent secret, never sent to the authorization browser."""

    completion_secret: str = Field(repr=False)


class _SkippedConnection(BaseModel):
    provider: str
    reason: str


class ConnectionsOAuthResult(BaseModel):
    """Public, provider-secret-free result of redeeming a Chat browser return code."""

    connected: list[str]
    skipped: list[_SkippedConnection] = Field(default_factory=list)
    missing_capabilities: list[str] = Field(default_factory=list)


class OAuthStatusResponse(BaseModel):
    """Credential status for an OAuth provider."""

    provider: str
    display_name: str
    credential_service: str
    tool_config_service: str | None = None
    client_config_service: str | None = None
    client_config_secret_required: bool = True
    client_config_redirect_uri_supported: bool = False
    default_redirect_uri: str
    connected: bool
    has_client_config: bool
    # Connect can attempt client setup even when no suitable client is stored.
    can_provision_client: bool = False
    has_custom_client_config: bool = False
    has_service_account_config: bool = False
    # A grant can still be removed even when refresh or destination verification says it cannot be used.
    has_saved_grant: bool = False
    reset_required: bool = False
    issue: OAuthConnectionIssue | None = None
    issue_detail: str | None = None
    email: str | None = None
    account_label: str | None = None
    hosted_domain: str | None = None
    capabilities: list[str] = Field(default_factory=list)
    # Capabilities the connected grant lacks until the account reconnects, from the provider's optional scopes.
    reconnect_to_enable: list[str] = Field(default_factory=list)


class _UnknownOAuthProviderError(HTTPException):
    """The provider in the URL is not registered; its detail repeats the URL text, which browser pages never show."""


class OAuthClientSetupRequiredError(HTTPException):
    """Connection needs a saved OAuth client; portal guidance omits dashboard-only details."""

    def __init__(self, public_detail: str, *, dashboard_detail: str | None = None) -> None:
        super().__init__(status_code=503, detail=dashboard_detail or public_detail)
        self.public_detail = public_detail


def _load_provider(
    request: Request,
    provider_id: str,
    credential_service: str | None = None,
) -> tuple[OAuthProvider, RuntimePaths]:
    """Return the registry's provider, storing its connection under `credential_service` when one is given.

    Agent Keys stores the own account of a user's service under a credential service of its own; no route takes one.
    """
    snapshot = config_lifecycle.bind_current_request_snapshot(request)
    providers = snapshot_oauth_providers(snapshot)
    provider = providers.get(provider_id)
    if provider is None:
        raise _UnknownOAuthProviderError(status_code=404, detail=f"Unknown OAuth provider: {provider_id}")
    if credential_service is not None:
        # That connection is another account than the tools' one, so Google asks which.
        provider = with_google_account_picker(replace(provider, credential_service=credential_service))
    return provider, snapshot.runtime_paths


async def _require_oauth_browser_user(request: Request, *, link: bool = False) -> RedirectResponse | None:
    """Require a signed-in browser; `link` marks a validated connect or reset link the caller binds to its requester."""
    try:
        if link:
            # The link grants access to this flow, not administrator routes. Its requester check lets a
            # Connections session redeem it only as that requester.
            allow_connections_session_for_oauth_flow(request)
            await authenticate_user(request, request.headers.get("authorization"))
        else:
            await verify_user(request, request.headers.get("authorization"))
    except HTTPException as exc:
        if exc.status_code == 401:
            login_redirect = login_redirect_for_request(request)
            if login_redirect is not None:
                return login_redirect
        raise
    return None


def _client_returns_to_request(
    request: Request,
    provider: OAuthProvider,
    runtime_paths: RuntimePaths,
    resolution: OAuthClientConfigResolution,
) -> bool:
    """Return whether an OAuth client can return to the requesting browser host."""
    if resolution.custom or is_oauth_loopback_hostname(request.url.hostname):
        return True
    hostname = oauth_callback_hostname(request)
    if resolution.platform_relayed:
        return is_valid_hosted_oauth_callback_for_request(provider.default_redirect_uri(runtime_paths), hostname)
    if not resolution.dynamically_registered:
        return False
    expected_redirect_uri = provider.default_redirect_uri(runtime_paths)
    return (
        is_valid_hosted_oauth_callback_for_request(expected_redirect_uri, hostname)
        and resolution.config.redirect_uri == expected_redirect_uri
        and resolution.registered_redirect_uri == expected_redirect_uri
    )


def _can_attempt_client_setup(request: Request, provider: OAuthProvider, runtime_paths: RuntimePaths) -> bool:
    """Offer offline setup only where a bootstrapped client can return to the browser."""
    bootstrapper = provider.runtime_bootstrapper
    if not provider.client_config_services or not isinstance(bootstrapper, OAuthRuntimeBootstrapper):
        return False
    on_loopback = is_oauth_loopback_hostname(request.url.hostname)
    if not on_loopback and not is_valid_hosted_oauth_callback_for_request(
        provider.default_redirect_uri(runtime_paths),
        oauth_callback_hostname(request),
    ):
        return False
    return bootstrapper.can_attempt_client_setup(runtime_paths, on_loopback)


async def _client_config_resolution_for_request(
    request: Request,
    provider: OAuthProvider,
    runtime_paths: RuntimePaths,
    *,
    reject_remote_provisioned: bool,
) -> OAuthClientConfigResolution | None:
    """Resolve an OAuth client that can return to the requesting browser host."""
    with authorization_start_errors(provider, resolving_client=True):
        resolution = await provider.client_config_resolution_async(runtime_paths)
    if resolution is None or _client_returns_to_request(request, provider, runtime_paths, resolution):
        return resolution
    if reject_remote_provisioned:
        detail = (
            "Open MindRoom at its configured MINDROOM_PUBLIC_URL to connect Google through the platform relay."
            if resolution.platform_relayed
            else "The provisioned OAuth client is available only when MindRoom is opened on localhost. "
            "Set MINDROOM_PUBLIC_URL and configure a custom OAuth client for remote access."
        )
        raise HTTPException(status_code=503, detail=detail)
    return None


def _resolve_oauth_credentials_target(
    request: Request,
    provider: OAuthProvider,
    *,
    agent_name: str | None,
    execution_scope_override_provided: bool | None = None,
    execution_scope_override: WorkerScope | None = None,
) -> RequestCredentialsTarget:
    if provider.requester_scoped_credentials:
        # Requester-scoped providers always bind to the user's store, so agent scope overrides cannot change it.
        target = resolve_requester_credentials_target(
            request,
            agent_name=agent_name,
            service_names=(provider.credential_service,),
        )
    else:
        target = resolve_request_credentials_target(
            request,
            agent_name=agent_name,
            service_names=(provider.credential_service,),
            execution_scope_override_provided=execution_scope_override_provided,
            execution_scope_override=execution_scope_override,
            allow_private_scopes=True,
        )
    context = resolve_oauth_credential_context(
        provider,
        target.runtime_paths,
        target.base_manager,
        worker_target_for_credentials_target(target),
        execution_identity=target.execution_identity,
        config=config_lifecycle.last_good_runtime_config(request),
    )
    worker_target = context.worker_target
    if worker_target is None or worker_target.worker_key is None:
        return target
    return replace(
        target,
        worker_scope=worker_target.worker_scope,
        agent_name=worker_target.routing_agent_name,
        execution_identity=worker_target.execution_identity,
    )


async def _issue_authorization_url(
    request: Request,
    provider: OAuthProvider,
    runtime_paths: RuntimePaths,
    *,
    agent_name: str | None,
    connect_target: OAuthConnectTarget | None = None,
    credential_service: str | None = None,
    egress_service: str | None = None,
    include_optional_scopes: bool = False,
    record_opener_origin: bool = False,
    egress_flow: bool = False,
) -> OAuthConnectResponse:
    conversation_context = None
    if connect_target is not None:
        conversation_context = _conversation_connect_context(request, provider, runtime_paths, connect_target)
        _verify_connect_target_query(connect_target.binding, agent_name, request.query_params.get("execution_scope"))
    context = await _connect_context(
        request,
        provider,
        runtime_paths,
        agent_name=agent_name,
        conversation_context=conversation_context,
    )
    with authorization_start_errors(provider):
        payload = (
            await _conversation_target_payload(context, connect_target)
            if connect_target is not None
            else await _credential_context_binding_payload(context)
        )
        return await _authorization_response(
            request,
            provider,
            runtime_paths,
            agent_name=agent_name,
            payload=payload,
            browser_user_required=connect_target is None or connect_target.binding.worker_scope != "shared",
            credential_service=credential_service,
            egress_service=egress_service,
            include_optional_scopes=include_optional_scopes,
            record_opener_origin=record_opener_origin,
            egress_flow=egress_flow,
        )


async def _connect_context(
    request: Request,
    provider: OAuthProvider,
    runtime_paths: RuntimePaths,
    *,
    agent_name: str | None,
    conversation_context: OAuthCredentialContext | None = None,
) -> OAuthCredentialContext:
    """Return the credential context a connect stores into, once the provider's OAuth client can return to this browser.

    Without a conversation link's context, it is the target the request's login may manage for `agent_name`.
    """
    resolution = await _client_config_resolution_for_request(
        request,
        provider,
        runtime_paths,
        reject_remote_provisioned=True,
    )
    if conversation_context is not None:
        context = conversation_context
    else:
        target = _resolve_oauth_credentials_target(request, provider, agent_name=agent_name)
        context = _credential_context(provider, target)
    if resolution is None:
        public_detail = "This service needs its OAuth client saved in the MindRoom dashboard before it can connect."
        dashboard_detail = (
            f"{provider.display_name} needs its OAuth client saved in the MindRoom dashboard before it can connect."
        )
        raise OAuthClientSetupRequiredError(public_detail, dashboard_detail=dashboard_detail)
    return context


@contextmanager
def authorization_start_errors(provider: OAuthProvider, *, resolving_client: bool = False) -> Iterator[None]:
    """Refuse a connect whose provider cannot start the authorization, naming only what the user can act on."""
    try:
        yield
    except OAuthClientSetupUnavailableError as exc:
        raise OAuthClientSetupRequiredError(exc.public_detail, dashboard_detail=str(exc)) from exc
    except OAuthUserFacingError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except OAuthProviderError as exc:
        event, detail = (
            ("oauth_client_config_resolution_failed", "OAuth client configuration could not be resolved")
            if resolving_client
            else ("oauth_authorization_start_failed", "OAuth authorization could not be started")
        )
        logger.warning(event, provider_id=provider.id, error_type=type(exc).__name__)
        raise HTTPException(status_code=503, detail=detail) from exc


async def _authorization_response(
    request: Request,
    provider: OAuthProvider,
    runtime_paths: RuntimePaths,
    *,
    agent_name: str | None,
    payload: dict[str, str] | None,
    browser_user_required: bool = True,
    credential_service: str | None = None,
    group_members: Sequence[Mapping[str, str]] = (),
    egress_service: str | None = None,
    include_optional_scopes: bool = False,
    record_opener_origin: bool = False,
    egress_flow: bool = False,
) -> OAuthConnectResponse:
    """Issue the pending state of one authorization request and return the provider URL that carries it."""
    endpoints = await provider.runtime_endpoints(runtime_paths)
    code_verifier = provider.issue_pkce_code_verifier()
    opener_origin = (
        _validated_opener_origin(request.headers.get("origin"), provider, runtime_paths)
        if record_opener_origin
        else None
    )
    flow_id = secrets.token_urlsafe(12) if record_opener_origin else None
    auth_user = request_auth_user(request)
    completion_secret = (
        secrets.token_urlsafe(32)
        if auth_user is not None and auth_user.source is AuthSource.CONNECTIONS_BEARER
        else None
    )
    state = issue_pending_oauth_state(
        request,
        provider.id,
        agent_name,
        payload=payload,
        code_verifier=code_verifier,
        token_url=endpoints.token_url,
        browser_user_required=browser_user_required,
        opener_origin=opener_origin,
        flow_id=flow_id,
        credential_service=credential_service,
        group_members=group_members,
        include_optional_scopes=include_optional_scopes,
        egress_flow=egress_flow,
        egress_service=egress_service,
        completion_secret=completion_secret,
    )
    auth_url = await provider.authorization_uri_async(
        runtime_paths,
        endpoints,
        state=state,
        code_verifier=code_verifier,
        include_optional_scopes=include_optional_scopes,
    )
    completion_origin = _oauth_success_origin(provider, runtime_paths)
    response = OAuthConnectResponse(
        provider=provider.id,
        auth_url=auth_url,
        completion_origin=completion_origin,
        flow_id=flow_id,
    )
    if completion_secret is not None:
        return ConnectionsOAuthConnectResponse(**response.model_dump(), completion_secret=completion_secret)
    return response


async def _credential_context_binding_payload(context: OAuthCredentialContext) -> dict[str, str]:
    snapshot = await load_oauth_credentials_snapshot(context)
    return _credential_binding_payload(context, snapshot.connection_generation)


def _credential_binding_payload(context: OAuthCredentialContext, connection_generation: str) -> dict[str, str]:
    """Return what pending state records of a credential target and the connection generation it had."""
    payload = oauth_credential_binding_payload(oauth_credential_binding(context.provider, context.worker_target))
    payload["connection_generation"] = connection_generation
    return payload


async def _conversation_target_payload(
    context: OAuthCredentialContext,
    target: OAuthConnectTarget,
) -> dict[str, str]:
    payload = await _credential_context_binding_payload(context)
    if payload["connection_generation"] != target.connection_generation:
        raise HTTPException(status_code=409, detail=_OAUTH_STALE_CONNECTION_MESSAGE)
    payload["conversation_requester_id"] = target.requester_id or ""
    return payload


def _conversation_connect_context(
    request: Request,
    provider: OAuthProvider,
    runtime_paths: RuntimePaths,
    target: OAuthConnectTarget,
) -> OAuthCredentialContext:
    binding = target.binding
    agent_name = binding.requested_agent_name
    requester_id = target.requester_id
    if not agent_name or not requester_id:
        raise HTTPException(status_code=400, detail="OAuth link target is invalid")
    # Prove the browser is the link's requester before judging that requester's authority, so a
    # requester-owned grant is only ever used by its owner and a link holder learns nothing about it.
    if binding.worker_scope != "shared":
        _verify_connect_target_authorized(request, requester_id, runtime_paths)
    config = config_lifecycle.last_good_runtime_config(request)
    if config is None or not is_sender_allowed_for_agent_oauth_connection(
        requester_id,
        agent_name,
        config,
        runtime_paths,
        app_state(request.app).runtime.agent_reply_memberships,
        requester_owned=binding.requester_owned,
    ):
        raise HTTPException(status_code=403, detail="The link requester cannot manage this agent's credentials")
    identity = build_requester_execution_identity(
        agent_name=agent_name,
        runtime_paths=runtime_paths,
        requester_id=requester_id,
    )
    worker_target = resolve_agent_execution(
        agent_name,
        config,
        runtime_paths,
        execution_identity=identity,
    ).worker_target
    context = resolve_oauth_credential_context(
        provider,
        runtime_paths,
        get_runtime_credentials_manager(runtime_paths),
        worker_target,
        execution_identity=identity,
        config=config,
    )
    if target.binding != oauth_credential_binding(provider, context.worker_target):
        raise HTTPException(status_code=409, detail=_OAUTH_STALE_CONNECTION_MESSAGE)
    return context


def _conversation_context_from_pending_payload(
    request: Request,
    provider: OAuthProvider,
    runtime_paths: RuntimePaths,
    payload: dict[str, str] | None,
) -> OAuthCredentialContext:
    if payload is None:
        raise HTTPException(status_code=409, detail=_OAUTH_STALE_CONNECTION_MESSAGE)
    try:
        binding = parse_oauth_credential_binding_payload(
            provider,
            payload,
            allowed_worker_scopes=frozenset({"shared", "user", "user_agent"}),
            require_agent_name=True,
            require_worker_key=True,
        )
    except OAuthCredentialBindingParseError as exc:
        raise HTTPException(status_code=409, detail=_OAUTH_STALE_CONNECTION_MESSAGE) from exc
    requester_id = payload.get("conversation_requester_id")
    if not requester_id:
        raise HTTPException(status_code=409, detail=_OAUTH_STALE_CONNECTION_MESSAGE)
    target = OAuthConnectTarget(
        binding=binding,
        requester_id=requester_id,
        connection_generation=_pending_connection_generation(payload),
    )
    return _conversation_connect_context(request, provider, runtime_paths, target)


def _verify_connect_target_authorized(request: Request, requester_id: str | None, runtime_paths: RuntimePaths) -> None:
    dashboard_identity = build_dashboard_execution_identity(
        request,
        "oauth",
        config=config_lifecycle.last_good_runtime_config(request),
        runtime_paths=runtime_paths,
    )
    if requester_id and requester_id != dashboard_identity.requester_id:
        raise HTTPException(status_code=403, detail="OAuth link does not belong to the current user")


def _verify_connect_target_query(
    binding: OAuthCredentialBinding,
    agent_name: str | None,
    execution_scope: str | None,
) -> None:
    expected_scope = "" if binding.worker_scope == "unscoped" else binding.worker_scope
    if (agent_name or "") != (binding.requested_agent_name or "") or (execution_scope or "") != expected_scope:
        raise HTTPException(status_code=400, detail="OAuth link target does not match this request")


def _verify_browser_reset_intent(
    request: Request,
    provider: OAuthProvider,
    intent: BrowserOAuthResetIntent,
    runtime_paths: RuntimePaths,
    *,
    agent_name: str | None,
    execution_scope: str | None,
) -> OAuthCredentialContext:
    """Reauthorize and resolve the exact browser reset target."""
    _verify_connect_target_query(intent.binding, agent_name, execution_scope)
    config = config_lifecycle.last_good_runtime_config(request)
    if config is None:
        raise HTTPException(status_code=503, detail="OAuth reset requires an active configuration")
    if not agent_name:
        raise HTTPException(status_code=403, detail="The current requester cannot manage this agent's credentials")
    # Deliberate split. A reset POST deletes a live credential before provider
    # authorization, so a leaked requester-scoped link must not let another room
    # member wipe the owner's connection and bind their own provider account into
    # that scope; only a browser sign-in as the token's requester proves the clicker
    # is that requester. Shared credentials have no single human owner to log in
    # as, so the one-time bearer link is the delegated authority for a configured
    # credential manager and is consumed on POST instead.
    if intent.binding.worker_scope == "shared":
        identity = build_requester_execution_identity(
            agent_name=agent_name,
            runtime_paths=runtime_paths,
            requester_id=intent.requester_id,
        )
    else:
        _verify_connect_target_authorized(request, intent.requester_id, runtime_paths)
        identity = require_agent_oauth_connection_authorized(
            request,
            config=config,
            runtime_paths=runtime_paths,
            agent_name=agent_name,
            requester_owned=intent.binding.requester_owned,
        )
    try:
        target = resolve_oauth_reset_target(
            provider.id,
            agent_name=agent_name,
            config=config,
            runtime_paths=runtime_paths,
            execution_identity=identity,
            membership_index=app_state(request.app).runtime.agent_reply_memberships,
        )
    except OAuthResetTargetError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if intent.binding != oauth_credential_binding(provider, target.worker_target):
        raise HTTPException(status_code=400, detail="OAuth link target does not match this request")
    return target.credential_context


async def _verify_pending_target_binding(
    pending_payload: dict[str, str] | None,
    context: OAuthCredentialContext,
) -> None:
    if pending_payload != await _credential_context_binding_payload(context):
        raise HTTPException(status_code=409, detail=_OAUTH_STALE_CONNECTION_MESSAGE)


def _pending_connection_generation(pending_payload: dict[str, str] | None) -> str:
    generation = pending_payload.get("connection_generation") if pending_payload is not None else None
    if not isinstance(generation, str) or not generation:
        raise HTTPException(status_code=409, detail=_OAUTH_STALE_CONNECTION_MESSAGE)
    return generation


def _pending_group_member(
    request: Request,
    pending_member: dict[str, str],
    *,
    agent_name: str | None,
    execution_scope_override_provided: bool,
    execution_scope_override: WorkerScope | None,
) -> OAuthGroupMember:
    """Resolve a consent group member's credential target as its flow did, refusing one that moved since.

    Its connection generation is left to the store, which skips a member whose connection changed meanwhile.
    """
    provider, _ = _load_provider(request, pending_member.get("provider", ""))
    target = _resolve_oauth_credentials_target(
        request,
        provider,
        agent_name=agent_name,
        execution_scope_override_provided=execution_scope_override_provided,
        execution_scope_override=execution_scope_override,
    )
    context = _credential_context(provider, target)
    generation = _pending_connection_generation(pending_member)
    if pending_member != _credential_binding_payload(context, generation):
        raise HTTPException(status_code=409, detail=_OAUTH_STALE_CONNECTION_MESSAGE)
    return OAuthGroupMember(context=context, expected_connection_generation=generation)


def _credential_context(provider: OAuthProvider, target: RequestCredentialsTarget) -> OAuthCredentialContext:
    return resolve_oauth_credential_context(
        provider,
        target.runtime_paths,
        target.base_manager,
        worker_target_for_credentials_target(target),
    )


def _script_json(value: object) -> str:
    return json.dumps(value).replace("</", "<\\/")


_OAUTH_PAGE_STYLE = """
      :root { color-scheme: light dark; }
      body {
        margin: 0;
        min-height: 100vh;
        display: flex;
        align-items: center;
        justify-content: center;
        background: #f4f5f7;
        color: #1b1f24;
        font: 16px/1.5 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
      }
      main {
        box-sizing: border-box;
        width: min(26rem, calc(100% - 2rem));
        padding: 1.5rem;
        border: 1px solid #d8dce1;
        border-top: 4px solid var(--accent);
        border-radius: 0.75rem;
        background: #fff;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.08);
      }
      main.success { --accent: #1a7f37; }
      main.error { --accent: #c62828; }
      h1 { margin: 0 0 0.5rem; font-size: 1.25rem; }
      p { margin: 0 0 1.25rem; overflow-wrap: anywhere; }
      button {
        padding: 0.5rem 1rem;
        border: 0;
        border-radius: 0.5rem;
        background: #1b1f24;
        color: #fff;
        font: inherit;
        cursor: pointer;
      }
      button:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
      #oauth-receipt {
        box-sizing: border-box;
        width: 100%;
        padding: 0.35rem;
        font: 0.875rem/1.45 ui-monospace, monospace;
        word-break: break-all;
        resize: vertical;
      }
      @media (prefers-color-scheme: dark) {
        body { background: #14171a; color: #e8eaed; }
        main { border-color: #333a42; background: #1e2227; box-shadow: none; }
        button { background: #e8eaed; color: #14171a; }
      }
"""


def _oauth_browser_page(
    title: str,
    message: str,
    *,
    tone: Literal["success", "error"],
    status_code: int = 200,
    script: str = "",
    receipt: str | None = None,
) -> HTMLResponse:
    """Render a browser-facing OAuth page, optionally with Chat's copyable return code."""
    return_code = ""
    headers = _OAUTH_BROWSER_SECURITY_HEADERS
    if receipt is not None:
        return_code = f"""
      <p><label for="oauth-receipt">Return code</label><br>
      <textarea id="oauth-receipt" readonly rows="2" wrap="soft"
        spellcheck="false" autocomplete="off">{escape(receipt)}</textarea></p>
      <button type="button" id="copy-code">Copy code</button>"""
        headers = {
            **headers,
            "Content-Security-Policy": "default-src 'none'; script-src 'unsafe-inline'; "
            "style-src 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'",
        }
        script = (
            """
      document.getElementById("copy-code").addEventListener("click", async (event) => {
        const button = event.currentTarget;
        const code = document.getElementById("oauth-receipt");
        code.select();
        try {
          await navigator.clipboard.writeText(code.value);
          button.textContent = "Copied";
        } catch (error) {
          code.focus();
          code.select();
        }
      });
      window.history.replaceState(null, "", window.location.pathname);"""
            + script
        )
    return HTMLResponse(
        f"""<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>{escape(title)}</title>
    <style>{_OAUTH_PAGE_STYLE}    </style>
  </head>
  <body>
    <main class="{tone}">
      <h1>{escape(title)}</h1>
      <p>{escape(message)}</p>{return_code}
      <button type="button" id="close-window">Close window</button>
    </main>
    <script>
      document.getElementById("close-window").addEventListener("click", () => window.close());{script}
    </script>
  </body>
</html>""",
        status_code=status_code,
        headers=headers,
    )


@dataclass(frozen=True)
class _OpenerNotice:
    """Whom a popup's last page tells how the flow ended: a registered provider's opener, at its origin if known.

    `opener_origin` is the validated origin of the page that started the flow (`_validated_opener_origin`).
    """

    provider_id: str
    opener_origin: str | None = None
    flow_id: str | None = None


def _opener_notice_script(
    notice: _OpenerNotice,
    status: Literal["connected", "cancelled", "error"],
    *,
    auto_close: bool = True,
) -> str:
    """Notify the opener at its recorded origin, or a same-origin opener if none was recorded, never `*`.

    When COOP severs the opener, a same-origin UI flow can still notify its page by broadcast. A successful UI popup
    can close even without notifying the opener, which can check its status. Otherwise, leave an unreported outcome
    or a result with details the opener cannot show (`auto_close=False`) open so the text can be read.
    """
    message = {"type": _OAUTH_OPENER_MESSAGE_TYPE, "status": status, "provider": notice.provider_id}
    if notice.flow_id is not None:
        message["flow_id"] = notice.flow_id
    has_ui_flow = notice.opener_origin is not None and notice.flow_id is not None
    broadcast = (
        """ else if (mindroomTarget === window.location.origin && typeof BroadcastChannel === "function") {
        try {
          const mindroomChannel = new BroadcastChannel("mindroom-oauth");
          mindroomChannel.postMessage(mindroomMessage);
          mindroomChannel.close();
          mindroomNotified = true;
        } catch (error) {}
      }"""
        if has_ui_flow
        else ""
    )
    close = ""
    if auto_close:
        schedule_close = f"window.setTimeout(() => window.close(), {_OAUTH_POPUP_CLOSE_DELAY_MS});"
        if status == "connected" and has_ui_flow:
            close = f"\n      {schedule_close}"
        else:
            close = f"\n      if (mindroomNotified) {{\n        {schedule_close}\n      }}"
    return f"""
      const mindroomTarget = {_script_json(notice.opener_origin)} || window.location.origin;
      const mindroomMessage = {_script_json(message)};
      let mindroomOpener = null;
      try {{
        if (
          window.opener &&
          !window.opener.closed &&
          (mindroomTarget !== window.location.origin || window.opener.location.origin === window.location.origin)
        ) {{
          mindroomOpener = window.opener;
        }}
      }} catch (error) {{
        // Another site opened this window; it can neither read the message nor show the outcome.
      }}
      let mindroomNotified = false;
      if (mindroomOpener) {{
        mindroomOpener.postMessage(mindroomMessage, mindroomTarget);
        mindroomNotified = true;
      }}{broadcast}{close}"""


def _oauth_browser_error_response(
    message: str,
    *,
    status_code: int,
    title: str | None = None,
    notice: _OpenerNotice | None = None,
    outcome: Literal["cancelled", "error"] = "error",
    auto_close: bool = True,
) -> HTMLResponse:
    """Render a browser-readable OAuth error without exposing a raw API payload.

    Without a `title`, the page is a reset or conflict page: 409 means the connection changed under the request.
    With a `notice`, the page also tells its MindRoom opener the `outcome` (`_opener_notice_script`).
    """
    if title is None:
        title = "OAuth connection changed" if status_code == 409 else "OAuth reset unavailable"
    script = "" if notice is None else _opener_notice_script(notice, outcome, auto_close=auto_close)
    return _oauth_browser_page(title, message, tone="error", status_code=status_code, script=script)


def _validated_opener_origin(origin: str | None, provider: OAuthProvider, runtime_paths: RuntimePaths) -> str | None:
    """Return `origin` when a popup's last page may post to it: its completion, dashboard, or dashboard CORS origin.

    The dashboard's CORS `*` allows every origin to call the API, never to receive this message, so it adds none.
    """
    allowed = {
        _oauth_success_origin(provider, runtime_paths),
        dashboard_origin(runtime_paths),
        *dashboard_cors_origins(runtime_paths),
    } - {"*", None}
    return origin if origin in allowed else None


def _opener_notice(request: Request, provider_id: str, *, from_state: bool = False) -> _OpenerNotice | None:
    """Return the notice for a page answering `request`: a registered provider, at a validated opener origin.

    Only a callback reads the origin and flow ID from pending state, without consuming it. A refused chat link is
    not a UI popup, even if the browser sent an Origin header.
    An unknown provider gets none, so a page names only a real provider, never other URL text.
    """
    try:
        provider, runtime_paths = _load_provider(request, provider_id)
    except _UnknownOAuthProviderError:
        return None
    if not from_state:
        return _OpenerNotice(provider.id)
    state = request.query_params.get("state")
    origin, flow_id = pending_oauth_opener_notice(request, provider.id, state)
    return _OpenerNotice(provider.id, _validated_opener_origin(origin, provider, runtime_paths), flow_id)


def _oauth_browser_error_message(exc: HTTPException) -> str:
    """Return a browser page's text for `exc`, a fixed one when its detail repeats a provider or agent from the URL."""
    if isinstance(exc, _UnknownOAuthProviderError):
        return "Unknown OAuth provider."
    if isinstance(exc, AgentNotConnectableError):
        return "This agent is unknown or you cannot connect accounts for it."
    return str(exc.detail)


def _oauth_flow_error_response(exc: HTTPException, *, notice: _OpenerNotice | None) -> HTMLResponse:
    """Show a refusal of the browser's own OAuth step (authorize or callback) as a page for the popup.

    `notice` says whose opener hears of the error, if anyone's.
    """
    title = "OAuth connection changed" if exc.status_code == 409 else "Account connection failed"
    message = _oauth_browser_error_message(exc)
    return _oauth_browser_error_response(message, status_code=exc.status_code, title=title, notice=notice)


_OAUTH_ERROR_CODE = re.compile(r"[a-z_]{1,64}")


def _oauth_provider_error_response(error: str, *, notice: _OpenerNotice | None) -> HTMLResponse:
    """Show the provider's own `error` for the callback; only a plain OAuth error code is repeated, never free text.

    `access_denied` means the user declined at the provider, so the page and its opener hear that they cancelled.
    """
    code = error if _OAUTH_ERROR_CODE.fullmatch(error) else None
    if code == "access_denied":
        return _oauth_browser_error_response(
            _OAUTH_CANCELLED_MESSAGE,
            status_code=400,
            title="Authorization cancelled",
            notice=notice,
            outcome="cancelled",
        )
    message = "OAuth provider returned an error" + (f": {code}" if code else "") + ". Nothing was connected."
    return _oauth_browser_error_response(message, status_code=400, title="Account connection failed", notice=notice)


def _oauth_success_origin(provider: OAuthProvider, runtime_paths: RuntimePaths) -> str:
    success_url = oauth_success_redirect_url(provider, runtime_paths)
    parsed = urlparse(success_url)
    return f"{parsed.scheme}://{parsed.netloc}"


@router.post("/{provider_id}/connect")
async def connect(
    provider_id: str,
    request: Request,
    _user: Annotated[AuthUser, Depends(verify_user)],
    agent_name: str | None = None,
    include_optional_scopes: bool = False,
) -> OAuthConnectResponse:
    """Start a provider OAuth flow and return the external authorization URL."""
    return await start_connect(
        request,
        provider_id,
        agent_name=agent_name,
        include_optional_scopes=include_optional_scopes,
    )


async def start_connect(
    request: Request,
    provider_id: str,
    *,
    agent_name: str | None,
    credential_service: str | None = None,
    egress_service: str | None = None,
    include_optional_scopes: bool = False,
    egress_flow: bool = False,
) -> OAuthConnectResponse:
    """Start the flow of the provider's connection for an authorized request, bound to its login.

    The connection is stored under `credential_service` when given (Agent Keys).
    An `egress_flow` does not apply toolkit settings even when it stores the grant under the provider's own name.
    """
    provider, runtime_paths = _load_provider(request, provider_id, credential_service)
    return await _issue_authorization_url(
        request,
        provider,
        runtime_paths,
        agent_name=agent_name,
        credential_service=credential_service,
        egress_service=egress_service,
        include_optional_scopes=include_optional_scopes,
        record_opener_origin=True,
        egress_flow=egress_flow,
    )


async def start_group_connect(
    request: Request,
    members: Sequence[OAuthProvider],
    *,
    agent_name: str,
) -> OAuthConnectResponse:
    """Start one sign-in for consent group members of an authorized request, bound to its login.

    The first member leads the request for every member's required scopes, and its callback stores the account for each member.
    """
    lead = oauth_consent_group_provider(members)
    runtime_paths = config_lifecycle.bind_current_request_snapshot(request).runtime_paths
    contexts = [await _connect_context(request, member, runtime_paths, agent_name=agent_name) for member in members]
    with authorization_start_errors(lead):
        group_members = [await _credential_context_binding_payload(context) for context in contexts]
        return await _authorization_response(
            request,
            lead,
            runtime_paths,
            agent_name=agent_name,
            payload=None,
            group_members=group_members,
            record_opener_origin=True,
        )


@router.get("/{provider_id}/authorize")
async def authorize(
    provider_id: str,
    request: Request,
    agent_name: str | None = None,
    connect_token: str | None = None,
    include_optional_scopes: bool = False,
) -> Response:
    """Start a provider OAuth flow from a browser-openable MindRoom URL.

    The browser opens this URL, so a refusal (an unknown, expired, or foreign connect link) is a page it can show,
    with the same status as the JSON error would have had.
    """
    try:
        return await _authorize(
            provider_id,
            request,
            agent_name=agent_name,
            connect_token=connect_token,
            include_optional_scopes=include_optional_scopes,
        )
    except HTTPException as exc:
        return _oauth_flow_error_response(exc, notice=_opener_notice(request, provider_id))


async def _authorize(
    provider_id: str,
    request: Request,
    *,
    agent_name: str | None,
    connect_token: str | None,
    include_optional_scopes: bool = False,
) -> Response:
    provider, runtime_paths = _load_provider(request, provider_id)
    connect_target = None
    if connect_token:
        try:
            connect_target = lookup_oauth_connect_token(provider, runtime_paths, connect_token)
        except OAuthProviderError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if include_optional_scopes != connect_target.include_optional_scopes:
            raise HTTPException(status_code=400, detail="OAuth link scope selection does not match this request")
    if connect_target is None or connect_target.binding.worker_scope != "shared":
        login_redirect = await _require_oauth_browser_user(request, link=connect_target is not None)
        if login_redirect is not None:
            return login_redirect
    response = await _issue_authorization_url(
        request,
        provider,
        runtime_paths,
        agent_name=agent_name,
        connect_target=connect_target,
        include_optional_scopes=include_optional_scopes,
        egress_flow=connect_target.egress_flow if connect_target is not None else False,
    )
    if connect_token and connect_target is not None:
        try:
            consume_oauth_connect_token(provider, runtime_paths, connect_token, expected_target=connect_target)
        except OAuthProviderError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    return RedirectResponse(url=response.auth_url)


def _browser_reset_intent(
    provider: OAuthProvider,
    runtime_paths: RuntimePaths,
    reset_token: str,
) -> BrowserOAuthResetIntent:
    try:
        return lookup_browser_oauth_reset_intent(provider, runtime_paths, reset_token)
    except (OAuthProviderError, OAuthResetTargetError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/{provider_id}/reset", response_class=HTMLResponse)
async def confirm_reset(
    provider_id: str,
    request: Request,
    reset_token: str,
    agent_name: str | None = None,
    execution_scope: str | None = None,
) -> Response:
    """Show human confirmation for one authenticated or shared-capability reset."""
    try:
        provider, runtime_paths = _load_provider(request, provider_id)
        intent = _browser_reset_intent(provider, runtime_paths, reset_token)
        if intent.binding.worker_scope != "shared":
            login_redirect = await _require_oauth_browser_user(request, link=True)
            if login_redirect is not None:
                return login_redirect
        _verify_browser_reset_intent(
            request,
            provider,
            intent,
            runtime_paths,
            agent_name=agent_name,
            execution_scope=execution_scope,
        )
    except HTTPException as exc:
        return _oauth_browser_error_response(_oauth_browser_error_message(exc), status_code=exc.status_code)
    display_name = escape(provider.display_name)
    target_agent = escape(intent.binding.requested_agent_name or "unknown")
    target_scope = escape(intent.binding.worker_scope)
    shared_warning = (
        "<p><strong>This one-time link can reset the shared connection for every requester using this agent. "
        "Do not share it.</strong></p>"
        if intent.binding.worker_scope == "shared"
        else ""
    )
    # Native form submissions need a non-opaque Origin for authenticated reset requests.
    referrer_policy = "no-referrer" if intent.binding.worker_scope == "shared" else "strict-origin"
    return HTMLResponse(
        f"""<!doctype html>
<html lang="en">
  <head><meta charset="utf-8"><meta name="referrer" content="{referrer_policy}"><title>Reset {display_name}</title></head>
  <body>
    <h1>Reset and reconnect {display_name}</h1>
    <p>This removes the current scoped credential, then opens the provider authorization page.</p>
    <p>Target agent: <strong>{target_agent}</strong>.</p>
    <p>Credential scope: <strong>{target_scope} scope</strong>.</p>
    {shared_warning}
    <form method="post"><button type="submit">Reset and reconnect</button></form>
  </body>
</html>""",
        headers={**_OAUTH_BROWSER_SECURITY_HEADERS, "Referrer-Policy": referrer_policy},
    )


@router.post("/{provider_id}/reset")
async def reset_and_authorize(
    provider_id: str,
    request: Request,
    reset_token: str,
    agent_name: str | None = None,
    execution_scope: str | None = None,
) -> Response:
    """Commit one browser-confirmed reset and continue into provider authorization."""
    provider, runtime_paths = _load_provider(request, provider_id)
    intent = _browser_reset_intent(provider, runtime_paths, reset_token)
    shared_capability = intent.binding.worker_scope == "shared"
    if not shared_capability:
        # `_verify_browser_reset_intent` then requires the signed-in user to be the link's requester.
        allow_connections_session_for_oauth_flow(request)
        await verify_user(request, request.headers.get("authorization"))
    try:
        context = _verify_browser_reset_intent(
            request,
            provider,
            intent,
            runtime_paths,
            agent_name=agent_name,
            execution_scope=execution_scope,
        )
        if shared_capability:
            consume_browser_oauth_reset_intent(runtime_paths, reset_token)
    except HTTPException as exc:
        if exc.status_code == 409:
            return _oauth_browser_error_response(str(exc.detail), status_code=409)
        raise
    except OAuthProviderError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    config = config_lifecycle.last_good_runtime_config(request)
    assert config is not None  # `_verify_browser_reset_intent` refused a missing one.
    try:
        deleted = await retire_and_reset_oauth_credentials(
            context,
            mcp_servers=config.mcp_servers,
            operation_id=intent.operation_id,
            expected_connection_generation=intent.connection_generation,
        )
        authorization_url = (
            oauth_connect_url(provider, runtime_paths, worker_target=context.worker_target)
            if shared_capability
            else (
                await _issue_authorization_url(
                    request,
                    provider,
                    runtime_paths,
                    agent_name=agent_name,
                )
            ).auth_url
        )
    except OAuthCredentialConflictError:
        stale_message = _OAUTH_STALE_SHARED_RESET_MESSAGE if shared_capability else _OAUTH_STALE_CONNECTION_MESSAGE
        return _oauth_browser_error_response(stale_message, status_code=409)
    except OAuthResetPreparationError as exc:
        logger.warning(
            "oauth_connection_reset_preparation_failed",
            provider_id=provider.id,
            error_type=type(exc).__name__,
        )
        raise HTTPException(status_code=503, detail="OAuth reset could not start safely") from exc
    logger.info(
        "oauth_connection_reset",
        provider_id=provider.id,
        agent_name=agent_name,
        credential_existed=deleted,
    )
    return RedirectResponse(url=authorization_url, status_code=303)


@router.get("/{provider_id}/success", response_class=HTMLResponse)
async def success(
    provider_id: str,
    request: Request,
    _user: Annotated[AuthUser, Depends(verify_user)],
    opener_origin: str | None = None,
    flow_id: str | None = None,
) -> HTMLResponse:
    """Signal OAuth completion to the dashboard popup opener, at `opener_origin` when it is an allowed origin."""
    provider, runtime_paths = _load_provider(request, provider_id)
    notice = _OpenerNotice(
        provider.id,
        _validated_opener_origin(opener_origin, provider, runtime_paths),
        flow_id if flow_id is not None and _OAUTH_FLOW_ID_PATTERN.fullmatch(flow_id) else None,
    )
    return _oauth_success_response(provider, notice)


def _oauth_success_response(
    provider: OAuthProvider,
    notice: _OpenerNotice,
    *,
    missing_capabilities: tuple[str, ...] = (),
) -> HTMLResponse:
    """Render the OAuth outcome, leaving the page open when optional capabilities are missing."""
    message = f"{provider.display_name} is connected. You can close this window."
    if missing_capabilities:
        message = (
            f"{provider.display_name} is connected, but {', '.join(missing_capabilities)} access was not granted. "
            "You can close this window and retry to grant it."
        )
    return _oauth_browser_page(
        f"{provider.display_name} connected",
        message,
        tone="success",
        script=_opener_notice_script(
            notice,
            "connected",
            auto_close=not missing_capabilities,
        ),
    )


@dataclass(frozen=True)
class _SingleCallbackOutcome:
    """What a single-provider sign-in stored and how it started."""

    dashboard_flow: bool
    missing_capabilities: tuple[str, ...] = ()


@dataclass(frozen=True)
class _GroupCallbackOutcome:
    """What a consent group sign-in stored, with the group's and each member's display name for its result page."""

    group_name: str
    service_names: Mapping[str, str]
    result: OAuthGroupConnectResult


_GROUP_SKIP_REASONS: dict[OAuthGroupSkipReason, str] = {
    "changed": "changed while you were signing in",
    "account_not_allowed": "this account is not allowed",
    "scopes_not_granted": "access was not granted",
    "access_not_verified": "could not verify access for this connection",
}


def _group_callback_response(outcome: _GroupCallbackOutcome, notice: _OpenerNotice) -> HTMLResponse:
    """Render what a consent group sign-in connected and why any member was not; connecting nothing is an error.

    A page that names a skipped member stays open, as the opener shows only which services connected, not why not.
    """
    names = outcome.service_names
    # Members skipped for one reason share it, as one account usually fails every member's domain rules alike.
    skipped_by_reason: dict[OAuthGroupSkipReason, list[str]] = {}
    for provider_id, reason in outcome.result.skipped:
        skipped_by_reason.setdefault(reason, []).append(names[provider_id])
    skipped = "; ".join(
        f"{', '.join(services)} ({_GROUP_SKIP_REASONS[reason]})" for reason, services in skipped_by_reason.items()
    )
    if not outcome.result.connected:
        return _oauth_browser_page(
            f"{outcome.group_name} not connected",
            f"Nothing was connected: {skipped}.",
            tone="error",
            status_code=400,
            script=_opener_notice_script(notice, "error", auto_close=False),
        )
    message = f"Connected {', '.join(names[provider_id] for provider_id in outcome.result.connected)}."
    if skipped:
        message += f" Not connected: {skipped}."
    return _oauth_browser_page(
        f"{outcome.group_name} connected",
        f"{message} You can close this window.",
        tone="success",
        script=_opener_notice_script(notice, "connected", auto_close=not skipped),
    )


def _success_redirect_url(provider: OAuthProvider, runtime_paths: RuntimePaths, notice: _OpenerNotice) -> str:
    """Return the success page URL, carrying the flow's notice details when available."""
    url = oauth_success_redirect_url(provider, runtime_paths)
    query = {
        key: value for key, value in {"opener_origin": notice.opener_origin, "flow_id": notice.flow_id}.items() if value
    }
    return f"{url}?{urlencode(query)}" if query else url


async def _store_callback_credentials(
    request: Request,
    provider: OAuthProvider,
    runtime_paths: RuntimePaths,
    *,
    code: str,
    pending: PendingOAuthState,
) -> _SingleCallbackOutcome | _GroupCallbackOutcome:
    """Resolve and store one callback's exact credential target, or each member's for a consent group sign-in."""
    if pending.credential_service is not None:
        provider = replace(provider, credential_service=pending.credential_service)
    token_url = pending.token_url
    # LEGACY_COMPAT: Pending OAuth connect state without a bound token endpoint.
    # Legacy format: pending `dashboard_oauth_state` records whose data has no `token_url`.
    # Last legacy release: v2026.9.361; the replacement, v2026.9.362, records the endpoint when building the auth URL.
    # Handling: reject the callback before any token request; the state lives 600 seconds, so only connects started
    # before an upgrade and completed after it must restart.
    # Coverage: tests/api/test_oauth_api.py::test_callback_exchanges_code_only_at_token_endpoint_bound_during_connect
    if token_url is None:
        msg = "OAuth state does not record the token endpoint bound at authorization"
        raise OAuthProviderError(msg)
    if pending.group_members:
        members = [
            _pending_group_member(
                request,
                pending_member,
                agent_name=pending.agent_name,
                execution_scope_override_provided=pending.execution_scope_override_provided,
                execution_scope_override=pending.execution_scope_override,
            )
            for pending_member in pending.group_members
        ]
        return await _store_group_credentials(members, code, pending.code_verifier, token_url=token_url)
    conversation_flow = pending.payload is not None and "conversation_requester_id" in pending.payload
    if not conversation_flow:
        target = _resolve_oauth_credentials_target(
            request,
            provider,
            agent_name=pending.agent_name,
            execution_scope_override_provided=pending.execution_scope_override_provided,
            execution_scope_override=pending.execution_scope_override,
        )
        context = _credential_context(provider, target)
    else:
        context = _conversation_context_from_pending_payload(
            request,
            provider,
            runtime_paths,
            pending.payload,
        )

    async def verify_and_store() -> dict[str, object]:
        if not conversation_flow:
            await _verify_pending_target_binding(pending.payload, context)
        egress_flow = pending.egress_flow or pending.credential_service is not None
        try:
            tool_settings = (
                None
                if egress_flow
                else await _atlassian_verification_tool_settings(request, context, pending.agent_name)
            )
        except (ToolConfigOverrideError, ToolInitOverrideError) as exc:
            raise OAuthUserFacingError(_INVALID_ATLASSIAN_TOOL_SETTINGS) from exc
        return await exchange_and_store_oauth_credentials(
            context,
            code,
            pending.code_verifier,
            token_url=token_url,
            expected_connection_generation=_pending_connection_generation(pending.payload),
            include_optional_scopes=pending.include_optional_scopes,
            tool_settings=tool_settings,
            egress_flow=egress_flow,
        )

    published = await run_coroutine_until_complete(verify_and_store())
    missing_capabilities: tuple[str, ...] = ()
    if pending.include_optional_scopes:
        missing_capabilities = tuple(
            capability
            for scope, capability in provider.optional_scopes.items()
            if not oauth_credentials_have_scopes(published, (scope,))
        )
    return _SingleCallbackOutcome(dashboard_flow=not conversation_flow, missing_capabilities=missing_capabilities)


async def _store_group_credentials(
    members: Sequence[OAuthGroupMember],
    code: str,
    code_verifier: str | None,
    *,
    token_url: str,
) -> _GroupCallbackOutcome:
    """Exchange a consent group sign-in's code once and store it for each member, finishing even if the request ends."""
    providers = [member.context.provider for member in members]
    lead = oauth_consent_group_provider(providers)
    assert lead.consent_group is not None  # `oauth_consent_group_provider` refuses ungrouped members.
    result = await run_coroutine_until_complete(
        exchange_and_store_oauth_group_credentials(lead, members, code, code_verifier, token_url=token_url),
    )
    return _GroupCallbackOutcome(
        group_name=lead.consent_group.display_name,
        service_names={provider.id: provider.display_name for provider in providers},
        result=result,
    )


async def _complete_oauth_callback(
    request: Request,
    provider: OAuthProvider,
    runtime_paths: RuntimePaths,
    *,
    code: str,
    state: str | PendingOAuthState,
) -> _SingleCallbackOutcome | _GroupCallbackOutcome:
    """Store callback credentials and map failures to the public OAuth boundary."""
    try:
        pending = consume_pending_oauth_request(request, provider.id, state) if isinstance(state, str) else state
        return await _store_callback_credentials(
            request,
            provider,
            runtime_paths,
            code=code,
            pending=pending,
        )
    except HTTPException as exc:
        if exc.status_code == 409:
            raise OAuthCredentialConflictError(str(exc.detail)) from exc
        raise
    except (OAuthCredentialConflictError, OAuthUserFacingError):
        raise
    except OAuthClaimValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except OAuthProviderError as exc:
        logger.warning(
            "oauth_callback_provider_failed",
            provider_id=provider.id,
            error_type=type(exc).__name__,
        )
        raise HTTPException(status_code=400, detail="OAuth callback could not be completed") from exc
    except Exception as exc:
        user = request_auth_user(request)
        log = logger.warning if user is not None and user.source is AuthSource.CONNECTIONS_BEARER else logger.exception
        log(
            "oauth_callback_failed",
            provider_id=provider.id,
            error_type=type(exc).__name__,
        )
        raise HTTPException(status_code=500, detail="OAuth callback failed") from exc


async def complete_connections_oauth(
    request: Request,
    provider_id: str,
    pending: PendingOAuthState,
    code: str,
) -> ConnectionsOAuthResult:
    """Publish an authorized Chat return using the same credential lifecycle as a standalone callback."""
    try:
        provider, paths = _load_provider(request, provider_id)
        outcome = await _complete_oauth_callback(request, provider, paths, code=code, state=pending)
    except OAuthCredentialConflictError as exc:
        raise HTTPException(
            409,
            "This connection changed. Start the connection again.",
            headers=CONNECTIONS_HEADERS,
        ) from exc
    except OAuthUserFacingError as exc:
        detail = exc.public_detail if isinstance(exc, OAuthClientSetupUnavailableError) else str(exc)
        raise HTTPException(422, detail, headers=CONNECTIONS_HEADERS) from exc
    except HTTPException as exc:
        detail = "Could not complete account connection"
        raise HTTPException(exc.status_code, detail, headers=CONNECTIONS_HEADERS) from exc
    if isinstance(outcome, _GroupCallbackOutcome):
        return ConnectionsOAuthResult(
            connected=list(outcome.result.connected),
            skipped=[
                _SkippedConnection(provider=provider_id, reason=_GROUP_SKIP_REASONS[reason])
                for provider_id, reason in outcome.result.skipped
            ],
        )
    return ConnectionsOAuthResult(connected=[provider.id], missing_capabilities=list(outcome.missing_capabilities))


def _connections_receipt_script(pending: Mapping[str, object]) -> str:
    """Offer only a receipt on the opaque flow's channel, never to another origin or an opener."""
    origin, flow_id = pending.get("client_origin"), pending.get("flow_id")
    if (
        not isinstance(origin, str)
        or origin != pending.get("deployment_origin")
        or not isinstance(flow_id, str)
        or re.fullmatch(r"[A-Za-z0-9_-]{16,64}", flow_id) is None
    ):
        return ""
    # Check the browser's actual origin too: the configured public URL alone is not proof of the callback origin.
    return f"""
      if (window.location.origin === {_script_json(origin)} && typeof BroadcastChannel === "function") {{
        try {{
          const flowId = {_script_json(flow_id)};
          const channel = new BroadcastChannel("mindroom-connections-oauth:" + flowId);
          channel.postMessage({{flow_id: flowId, receipt: document.getElementById("oauth-receipt").value}});
          channel.close();
        }} catch {{
          // The copyable code is always available if there is no matching browser context.
        }}
      }}"""


def _connections_oauth_browser_return(request: Request, provider_id: str) -> HTMLResponse | None:
    """Return Chat's receipt without browser authentication, credential exchange or opener notification."""
    params = request.query_params
    state = params.get("state")
    if not state:
        return None
    try:
        _, paths = _load_provider(request, provider_id)
        pending = consume_connections_oauth_callback(request, paths, provider_id, state)
    except _UnknownOAuthProviderError:
        pending = None
    except HTTPException as exc:
        return _oauth_flow_error_response(exc, notice=None)
    if pending is None:
        return None
    if params.get("error") == "access_denied":
        return _oauth_provider_error_response("access_denied", notice=None)
    code = params.get("code")
    if not code or "error" in params or any(len(params.getlist(key)) != 1 for key in ("code", "state")):
        return _oauth_provider_error_response("", notice=None)
    receipt = issue_connections_oauth_receipt(request, pending, code)
    delivery = _connections_receipt_script(pending)
    instructions = (
        "Return to your sign-in in MindRoom Chat. If Chat is still waiting, paste this one-time code into its dialog."
        if delivery
        else "Copy this one-time code into the sign-in dialog you opened in MindRoom Chat."
    )
    return _oauth_browser_page(
        "Return to MindRoom Chat",
        f"{instructions} Do not share it or paste it into a conversation.",
        tone="success",
        script=delivery,
        receipt=receipt,
    )


@router.get("/{provider_id}/callback")
async def callback(provider_id: str, request: Request) -> Response:
    """Handle a provider OAuth callback and store scoped credentials.

    The provider sends the browser here, so every refusal, a cancelled authorization included, is a page the popup
    can show, with the same status as the JSON error would have had.
    """
    chat_return = _connections_oauth_browser_return(request, provider_id)
    if chat_return is not None:
        return chat_return
    # Read before handling, which consumes the state that recorded the notice details.
    notice = _opener_notice(request, provider_id, from_state=True)
    error = request.query_params.get("error")
    if error:
        return _oauth_provider_error_response(error, notice=notice)
    try:
        return await _handle_callback(provider_id, request, notice)
    except OAuthUserFacingError as exc:
        return _oauth_browser_error_response(
            str(exc),
            status_code=400,
            title="Account connection failed",
            notice=notice,
            auto_close=False,
        )
    except HTTPException as exc:
        return _oauth_flow_error_response(exc, notice=notice)


async def _handle_callback(provider_id: str, request: Request, notice: _OpenerNotice | None) -> Response:
    code = request.query_params.get("code")
    if not code:
        raise HTTPException(status_code=400, detail="No authorization code received")

    state = request.query_params.get("state")
    if not state:
        raise HTTPException(status_code=400, detail="No OAuth state received")

    provider, runtime_paths = _load_provider(request, provider_id)
    issuing_auth_source = pending_oauth_state_browser_auth_source(request, provider.id, state)
    if issuing_auth_source is not None:
        # Finish under the identity that started the flow, even if the browser holds both a dashboard login
        # and a Connections session.
        if issuing_auth_source == AuthSource.MATRIX_OPENID:
            allow_connections_session_for_oauth_flow(request)
        await verify_user(request, request.headers.get("authorization"))
    try:
        completed = await _complete_oauth_callback(
            request,
            provider,
            runtime_paths,
            code=code,
            state=state,
        )
    except OAuthCredentialConflictError:
        return _oauth_browser_error_response(_OAUTH_STALE_CONNECTION_MESSAGE, status_code=409, notice=notice)

    notice = notice or _OpenerNotice(provider.id)
    if isinstance(completed, _GroupCallbackOutcome):
        return _group_callback_response(completed, notice)
    if not completed.dashboard_flow or completed.missing_capabilities:
        return _oauth_success_response(provider, notice, missing_capabilities=completed.missing_capabilities)
    return RedirectResponse(url=_success_redirect_url(provider, runtime_paths, notice))


@router.get("/{provider_id}/client-metadata.json")
async def client_metadata(provider_id: str, request: Request) -> JSONResponse:
    """Serve the client ID metadata document an authorization server fetches for a provider whose client it names."""
    provider, runtime_paths = _load_provider(request, provider_id)
    document = await asyncio.to_thread(client_id_metadata_document, provider, runtime_paths)
    if document is None:
        raise HTTPException(status_code=404, detail="No client ID metadata document for this OAuth provider")
    # Authorization servers cache the document by its HTTP cache headers; a short lifetime lets scope changes show soon.
    return JSONResponse(document, headers={"Cache-Control": "public, max-age=300"})


@router.get("/{provider_id}/status")
async def status(
    provider_id: str,
    request: Request,
    _user: Annotated[AuthUser, Depends(verify_user)],
    agent_name: str | None = None,
) -> OAuthStatusResponse:
    """Return scoped connection status for one provider."""
    context = dashboard_oauth_context(request, provider_id, agent_name=agent_name)
    return await connection_status(request, context, offer_client_setup=True, agent_name=agent_name)


def dashboard_oauth_context(
    request: Request,
    provider_id: str,
    *,
    agent_name: str | None,
    credential_service: str | None = None,
) -> OAuthCredentialContext:
    """Resolve the credential context an authorized dashboard request's login may manage for one provider.

    The connection is the one stored under `credential_service` when given (Agent Keys).
    """
    provider, _ = _load_provider(request, provider_id, credential_service)
    target = _resolve_oauth_credentials_target(request, provider, agent_name=agent_name)
    return _credential_context(provider, target)


async def _atlassian_verification_tool_settings(
    request: Request,
    context: OAuthCredentialContext,
    agent_name: str | None,
) -> Mapping[str, object] | None:
    """Resolve built-in and named Atlassian tools' settings in their actual execution scope, not the token's scope."""
    provider = context.provider
    tool_name = provider.id
    if (
        provider.access_verifier is None
        or provider.tool_config_service != tool_name
        or not (tool_name == "atlassian" or tool_name.endswith("_atlassian"))
    ):
        return None
    config = config_lifecycle.last_good_runtime_config(request)
    tools = config_plugins(config, context.runtime_paths).tools if config is not None else builtin_tool_registry()
    metadata = tools.entries.get(tool_name)
    if metadata is None:
        return None
    worker_target = None
    overrides = None
    shared_services = None
    if agent_name is not None:
        if config is None or agent_name not in config.agents:
            return None
        entry = next((entry for entry in authored_tool_entries(config, agent_name) if entry.name == tool_name), None)
        # Requester-scoped tokens can span agents. Resolve settings for this agent using the requester's identity.
        identity = context.worker_target.execution_identity if context.worker_target is not None else None
        worker_target = resolve_agent_execution(
            agent_name,
            config,
            context.runtime_paths,
            execution_identity=identity,
        ).worker_target
        # Dashboard Tools can save settings before the toolkit has an authored entry.
        overrides = entry.tool_config_overrides if entry is not None else None
        if worker_target.worker_scope is not None:
            shared_services = config.get_worker_grantable_credentials()
    settings = await asyncio.to_thread(
        resolve_tool_settings,
        tool_name,
        context.runtime_paths,
        tools=tools,
        worker_target=worker_target,
        credentials_manager=context.credentials_manager,
        allowed_shared_services=shared_services,
        tool_config_overrides=overrides,
    )
    # The toolkit's declared functions, write flag, and space limits predict its constructor's surface.
    try:
        functions, _ = offered_functions(metadata, settings.values, validate_filters=True)
    except (TypeError, ValueError) as exc:
        raise ToolConfigOverrideError(str(exc)) from exc
    return {
        "site_url": settings.values.get("site_url"),
        "cloud_id": settings.values.get("cloud_id"),
        "offered_functions": functions,
    }


@dataclass(frozen=True)
class PersonalConnectionView:
    """What one viewer may see and do with a provider's connection."""

    connected: bool
    can_connect: bool
    reset_required: bool
    account_label: str | None
    issue: OAuthConnectionIssue | None = None
    issue_detail: str | None = None
    has_saved_grant: bool = False


def personal_connection_view(result: OAuthStatusResponse, *, can_manage: bool) -> PersonalConnectionView:
    """Mask a provider status for a viewer; the Connections portal and the egress pages share this view.

    Shared service accounts are runtime configuration, never a personal account: managers see no connection to
    manage and users see the service as connected. Only managers may connect. Everyone who uses the agent sees the
    connected account, since they all act as it; a requester-scoped account is only ever read from the viewer's
    own connection, and the broker refuses it on shared agents.
    """
    personal = not result.has_service_account_config
    connected = result.connected and (personal or not can_manage)
    show_issue = personal and can_manage and not result.reset_required
    return PersonalConnectionView(
        connected=connected,
        can_connect=(result.has_client_config or result.can_provision_client) and personal and can_manage,
        reset_required=result.reset_required,
        account_label=result.account_label if personal and (can_manage or connected) else None,
        issue=result.issue if show_issue else None,
        issue_detail=result.issue_detail if show_issue else None,
        has_saved_grant=show_issue and result.has_saved_grant,
    )


async def _credentials_usable(
    provider: OAuthProvider,
    runtime_paths: RuntimePaths,
    credentials: dict[str, object],
) -> bool:
    """Check stored credentials against the OAuth client, whose credential file is read in a thread."""
    if not credentials:
        # Without credentials the check reads nothing, so it stays on the loop.
        return oauth_credentials_usable(provider, runtime_paths, credentials)
    return await asyncio.to_thread(oauth_credentials_usable, provider, runtime_paths, credentials)


async def _refresh_connection_status(
    context: OAuthCredentialContext,
    previous: OAuthCredentialsStatus,
) -> tuple[OAuthCredentialsStatus, OAuthAccessVerificationResult]:
    """Classify refresh health without verifying access or changing the refresh lifecycle's storage policy."""
    try:
        credentials = await refresh_oauth_credentials(context)
    except OAuthCredentialUnreadableError:
        return OAuthCredentialsStatus(None, reset_required=True), OAuthAccessVerificationResult("ok")
    except OAuthRefreshRejectedError:
        return OAuthCredentialsStatus(None, reset_required=False), OAuthAccessVerificationResult(
            "reauth_required",
            "The provider rejected the saved authorization. Reconnect to restore access.",
        )
    except OAuthProviderError:
        return previous, OAuthAccessVerificationResult(
            "temporarily_unavailable",
            "MindRoom could not refresh this connection. Try again shortly.",
        )
    return OAuthCredentialsStatus(credentials, reset_required=False), OAuthAccessVerificationResult("ok")


async def _verify_connection_access(
    request: Request,
    context: OAuthCredentialContext,
    credentials: Mapping[str, object],
    agent_name: str | None,
) -> OAuthAccessVerificationResult:
    """Verify live access, ignoring toolkit settings for separately stored Agent Keys accounts."""
    provider = context.provider
    snapshot = config_lifecycle.bind_current_request_snapshot(request)
    default_provider = snapshot_oauth_providers(snapshot).get(provider.id)
    egress_flow = default_provider is not None and provider.credential_service != default_provider.credential_service
    try:
        tool_settings = (
            None if egress_flow else await _atlassian_verification_tool_settings(request, context, agent_name)
        )
    except (ToolConfigOverrideError, ToolInitOverrideError):
        return OAuthAccessVerificationResult("destination_mismatch", _INVALID_ATLASSIAN_TOOL_SETTINGS)
    return await verify_oauth_access(provider, credentials, tool_settings, egress_flow=egress_flow)


async def connection_status(
    request: Request,
    context: OAuthCredentialContext,
    *,
    refresh: bool = True,
    bootstrap_client: bool = False,
    offer_client_setup: bool = False,
    agent_name: str | None = None,
) -> OAuthStatusResponse:
    """Load connection state after the caller has authorized the credential target.

    `refresh=False` skips token refresh and access verification and does not create a credential store.
    Only an explicit Connect may bootstrap a client, including consent-group Connect with `bootstrap_client=True`.
    `offer_client_setup` lets views offer Connect without provisioning a client during a status read.
    """
    provider, runtime_paths = context.provider, context.runtime_paths
    credential_status = await load_oauth_credentials_status(context, create_store=refresh)
    credentials = credential_status.credentials or {}
    has_service_account_config = oauth_provider_service_account_configured(provider, runtime_paths)
    if bootstrap_client and not has_service_account_config:
        client_config_resolution = await _client_config_resolution_for_request(
            request,
            provider,
            runtime_paths,
            reject_remote_provisioned=False,
        )
    else:
        client_config_resolution = await asyncio.to_thread(provider.client_config_resolution, runtime_paths)
        if (
            not has_service_account_config
            and client_config_resolution is not None
            and not _client_returns_to_request(request, provider, runtime_paths, client_config_resolution)
        ):
            client_config_resolution = None
    has_client_config = client_config_resolution is not None
    credentials_usable = await _credentials_usable(provider, runtime_paths, credentials)
    verification = OAuthAccessVerificationResult("ok")
    if refresh and credentials_usable and not has_service_account_config:
        credential_status, verification = await _refresh_connection_status(context, credential_status)
        credentials = credential_status.credentials or {}
        credentials_usable = await _credentials_usable(provider, runtime_paths, credentials)
        if verification.status == "ok" and credentials_usable and provider.access_verifier is not None:
            # Refresh has committed and released the write lock; verification cannot roll back token rotation.
            verification = await _verify_connection_access(request, context, credentials, agent_name)
    connected = has_service_account_config or (
        not credential_status.reset_required and verification.status == "ok" and credentials_usable
    )
    if client_config_resolution is None:
        client_config_service = next(iter(provider.all_client_config_services), None)
    elif client_config_resolution.platform_relayed:
        # This is the dashboard's write target, not the shared relay metadata used at runtime.
        client_config_service = next(iter(provider.client_config_services), None)
    else:
        client_config_service = client_config_resolution.service
    client_config_redirect_uri_supported = (
        client_config_service is not None and client_config_service in provider.client_config_services
    )
    return OAuthStatusResponse(
        provider=provider.id,
        display_name=provider.display_name,
        credential_service=provider.credential_service,
        tool_config_service=provider.tool_config_service,
        client_config_service=client_config_service,
        client_config_secret_required=provider.client_config_secret_required,
        client_config_redirect_uri_supported=client_config_redirect_uri_supported,
        default_redirect_uri=provider.default_redirect_uri(runtime_paths),
        connected=connected,
        has_client_config=has_client_config,
        can_provision_client=(
            offer_client_setup
            and not has_client_config
            and not has_service_account_config
            and await asyncio.to_thread(_can_attempt_client_setup, request, provider, runtime_paths)
        ),
        has_custom_client_config=(client_config_resolution is not None and client_config_resolution.custom),
        has_service_account_config=has_service_account_config,
        has_saved_grant=bool(credentials),
        reset_required=credential_status.reset_required,
        issue=None if verification.status == "ok" else verification.status,
        issue_detail=None if verification.status == "ok" else verification.detail,
        email=oauth_verified_claim(credentials, "email"),
        account_label=oauth_account_label(credentials),
        hosted_domain=oauth_verified_claim(credentials, "hd"),
        capabilities=list(provider.status_capabilities),
        reconnect_to_enable=[
            capability
            for scope, capability in provider.optional_scopes.items()
            if connected and not has_service_account_config and not oauth_credentials_have_scopes(credentials, (scope,))
        ],
    )


@router.post("/{provider_id}/disconnect")
async def disconnect(
    provider_id: str,
    request: Request,
    _user: Annotated[AuthUser, Depends(verify_user)],
    agent_name: str | None = None,
) -> dict[str, str]:
    """Remove scoped OAuth credentials for one provider while preserving tool settings."""
    return await reset_connection(request, provider_id, agent_name=agent_name)


async def reset_connection(
    request: Request,
    provider_id: str,
    *,
    agent_name: str | None,
    credential_service: str | None = None,
) -> dict[str, str]:
    """Remove the connection an authorized request's login manages for one provider, keeping the tool settings.

    The connection is the one stored under `credential_service` when given (Agent Keys).
    """
    context = dashboard_oauth_context(
        request,
        provider_id,
        agent_name=agent_name,
        credential_service=credential_service,
    )
    provider = context.provider
    config = config_lifecycle.last_good_runtime_config(request)
    try:
        await retire_and_reset_oauth_credentials(
            context,
            mcp_servers=config.mcp_servers if config is not None else {},
            operation_id=None,
        )
    except OAuthResetPreparationError as exc:
        logger.warning(
            "oauth_disconnect_preparation_failed",
            provider_id=provider.id,
            error_type=type(exc).__name__,
        )
        raise HTTPException(status_code=503, detail="OAuth disconnect could not start safely") from exc
    return {"status": "disconnected", "provider": provider.id}
