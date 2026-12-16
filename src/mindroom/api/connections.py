"""Assigned tools and service connections for eligible agents."""

from __future__ import annotations

import asyncio
from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING, Annotated

import nio
from aiohttp import ClientError
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field

from mindroom.api import config_lifecycle, oauth
from mindroom.api.app_state import app_state
from mindroom.api.auth import dashboard_link, is_administrator
from mindroom.api.auth_user import SignedMatrixUser  # noqa: TC001 - FastAPI resolves the dependency annotation.
from mindroom.api.config_lifecycle import snapshot_oauth_providers
from mindroom.api.connection_agents import (
    CONNECTIONS_HEADERS,
    AccountScope,
    ConnectionUserContext,
    EmptyMutation,
    masked_oauth_call,
    oauth_account_scope,
    require_current_account,
    resolve_connection_agent,
)
from mindroom.api.connections_api_session import (
    require_connections_api_mutation,
    require_connections_api_user,
    require_connections_bearer_user,
)
from mindroom.api.connections_session import SignInRoute, require_visible_connections_user
from mindroom.api.credentials_oauth_flows import consume_connections_oauth_receipt
from mindroom.api.egress_credentials import (
    EgressCredentialService,
    egress_services_for_agent,
    resolve_egress_oauth_start,
)
from mindroom.background_tasks import run_coroutine_until_complete
from mindroom.contacts.parties import owner_contact_agents
from mindroom.credentials.manager import get_runtime_credentials_manager
from mindroom.egress_broker.env import egress_broker_enabled
from mindroom.logging_config import get_logger
from mindroom.matrix.media import MatrixMediaUpstreamError, fetch_matrix_thumbnail, matrix_profile_avatar_uri
from mindroom.matrix.users import create_agent_http_client
from mindroom.oauth.credential_lifecycle import resolve_oauth_credential_context
from mindroom.oauth.providers import (
    OAuthConnectionIssue,  # noqa: TC001 - Pydantic resolves the response schema at runtime.
)
from mindroom.oauth.service import oauth_provider_service_account_configured
from mindroom.requester_identity import resolve_human_requester_alias
from mindroom.tool_system.plugins import config_plugins

if TYPE_CHECKING:
    from collections.abc import Mapping

    from fastapi import FastAPI

    from mindroom.api.credentials_oauth_flows import PendingOAuthState
    from mindroom.constants import RuntimePaths
    from mindroom.oauth.providers import OAuthProvider
    from mindroom.tool_system.declarations import ToolMetadata

__all__ = [
    "AgentConnections",
    "AgentState",
    "ConnectionConsentGroup",
    "ConnectionService",
    "ConnectionStatus",
    "ConnectionTool",
    "ConnectionsCatalog",
    "ConnectionsIdentity",
    "agent_state",
    "avatar",
    "catalog",
    "complete_oauth",
    "connect",
    "connect_consent_group",
    "disconnect",
    "me",
    "router",
    "status",
]

router = APIRouter(prefix="/api/connections", tags=["connections"])
logger = get_logger(__name__)


class ConnectionConsentGroup(BaseModel):
    """Services that one provider sign-in can connect together, such as an agent's Google services."""

    key: str
    display_name: str


class ConnectionService(BaseModel):
    """One available account connection, without credential storage details.

    `consent_group` names the service family; an agent's state lists the compatible members for a sign-in.
    """

    provider: str
    account_scope: AccountScope
    is_shared: bool
    can_manage: bool
    display_name: str
    description: str
    icon: str | None
    tools: list[str]
    consent_group: ConnectionConsentGroup | None


class ConnectionTool(BaseModel):
    """Assigned toolkit metadata, independent of browser authentication support."""

    name: str
    display_name: str
    description: str
    icon: str | None
    provider: str | None
    mcp_available: bool


class AgentConnections(BaseModel):
    """Allowed services for one personal or managed shared agent; what is connected loads per agent (`AgentState`).

    `managers` is a shared or unscoped agent's credential managers as Matrix IDs, as the egress listing reports them;
    it is empty for any other agent, and for an agent with none only administrators manage its credentials. While the
    egress broker is off, it is filled only for a user with a connection on the agent that they cannot change, whose
    row names who can.
    """

    agent_name: str
    agent_display_name: str
    is_shared: bool
    can_use: bool
    managers: list[str] = []
    mcp_available: bool
    services: list[ConnectionService]
    tools: list[ConnectionTool]


class ConnectionsCatalog(BaseModel):
    """Agents the authenticated user may use or manage connections for."""

    agents: list[AgentConnections]


class AgentState(BaseModel):
    """What one agent's connections are, loaded apart from the catalog so the portal can show the catalog at once.

    `connected` says, by provider, whether each of the agent's services is connected as the status route would report
    it to this viewer, read without refreshing the token, so the portal can count connected accounts before it loads
    each status; a service whose state cannot be read counts as not connected.
    `consent_groups` lists only the provider IDs of each group sign-in this viewer can be offered.
    `egress_services` is a list for an agent whose egress credentials the user may use, empty when it has no
    services, so the portal can link every such agent to the services page. It is null for any other agent, for
    every agent while the egress broker is off, and for an agent whose egress state cannot be read.
    """

    connected: dict[str, bool]
    consent_groups: dict[str, list[str]]
    egress_services: list[EgressCredentialService] | None


class ConnectionStatus(BaseModel):
    """User-facing account status for one independent service card.

    `service_account` says a shared service account serves the provider, so no personal account can be connected.
    """

    provider: str
    account_scope: AccountScope
    connected: bool
    can_connect: bool
    reset_required: bool
    issue: OAuthConnectionIssue | None = None
    issue_detail: str | None = None
    has_saved_grant: bool = False
    account_label: str | None
    service_account: bool


class ConnectionsIdentity(BaseModel):
    """Who the Connections pages are open for, and whether the administrator dashboard is open to them too.

    `egress_enabled` says whether the egress broker is on, so the pages link the Agent Keys page only then.
    `contacts_enabled` says whether the user owns a personal agent with contacts, so the pages link the Contacts page.
    `dashboard_url` is where administrators open the dashboard: `MINDROOM_DASHBOARD_URL` when set, else this origin's `/`.
    `display_name` is the user's Matrix display name, or their localpart when the homeserver has none to give.
    """

    matrix_user_id: str
    display_name: str
    email: str | None
    is_administrator: bool
    egress_enabled: bool
    contacts_enabled: bool
    dashboard_url: str


@dataclass(frozen=True)
class _Connections:
    user: ConnectionUserContext
    catalog: ConnectionsCatalog
    providers: Mapping[str, OAuthProvider]
    egress_enabled: bool


async def _connection_user(request: Request, response: Response) -> ConnectionUserContext:
    response.headers.update(CONNECTIONS_HEADERS)
    auth_user = await require_connections_api_user(request)
    if request.query_params:
        raise HTTPException(400, "Connection target overrides are not accepted", headers=CONNECTIONS_HEADERS)
    return require_visible_connections_user(request, auth_user.matrix_user_id)


_ConnectionUserContext = Annotated[ConnectionUserContext, Depends(_connection_user)]


async def _connections(request: Request, user: _ConnectionUserContext) -> _Connections:
    snapshot = config_lifecycle.bind_current_request_snapshot(request)
    providers = snapshot_oauth_providers(snapshot)
    metadata = config_plugins(user.config, snapshot.runtime_paths).tools.listable()
    egress_enabled = egress_broker_enabled(snapshot.runtime_paths)
    agents = [
        _agent_connections(name, user, providers, metadata, egress_enabled=egress_enabled)
        for name in user.visible_agent_names
    ]
    return _Connections(
        user=user,
        catalog=ConnectionsCatalog(agents=agents),
        providers=providers,
        egress_enabled=egress_enabled,
    )


def _agent_connections(
    agent_name: str,
    user: ConnectionUserContext,
    providers: Mapping[str, OAuthProvider],
    metadata: dict[str, ToolMetadata],
    *,
    egress_enabled: bool,
) -> AgentConnections:
    """List assigned toolkits and group their browser connections by provider."""
    services: dict[str, ConnectionService] = {}
    tools: list[ConnectionTool] = []
    config = user.config
    resolved = config.resolve_agent(agent_name)
    worker_scope = resolved.policy.effective_execution_scope
    shared_scope = worker_scope in {None, "shared"}
    for tool_name in resolved.tools.tool_names:
        tool = metadata.get(tool_name)
        if tool is None:
            continue
        provider = providers.get(tool.auth_provider) if tool.auth_provider is not None else None
        tools.append(
            ConnectionTool(
                name=tool_name,
                display_name=tool.display_name,
                description=tool.description,
                icon=tool.icon,
                provider=provider.id if provider is not None else None,
                mcp_available=tool.mcp_available,
            ),
        )
        if provider is None:
            continue
        account_scope = oauth_account_scope(worker_scope, requester_scoped=provider.requester_scoped_credentials)
        shared = account_scope in {"shared", "unscoped"}
        service = services.setdefault(
            provider.id,
            ConnectionService(
                provider=provider.id,
                account_scope=account_scope,
                is_shared=shared,
                can_manage=agent_name in user.credential_agent_names or not shared,
                display_name=provider.display_name,
                description=tool.description,
                icon=tool.icon,
                tools=[],
                consent_group=(
                    ConnectionConsentGroup(
                        key=provider.consent_group.key,
                        display_name=provider.consent_group.display_name,
                    )
                    if provider.consent_group is not None
                    else None
                ),
            ),
        )
        if tool_name not in service.tools:
            service.tools.append(tool_name)

    agent = config.agents[agent_name]
    # The Agent Keys section names the managers of every shared agent; without it, only a row the user cannot change.
    names_managers = egress_enabled or any(not service.can_manage for service in services.values())
    return AgentConnections(
        agent_name=agent_name,
        agent_display_name=agent.display_name,
        # An agent personal_agents generates belongs to one person, though it sets no `private`.
        is_shared=agent.private is None and config.personal_agent_instance(agent_name) is None,
        can_use=agent_name in user.agent_names,
        managers=list(agent.credential_managers) if names_managers and shared_scope else [],
        mcp_available=agent_name in user.gateway_agent_names,
        services=list(services.values()),
        tools=tools,
    )


_ConnectionsContext = Annotated[_Connections, Depends(_connections)]


def _agent(context: _Connections, agent_name: str) -> AgentConnections:
    """Resolve a listed agent before account operations."""
    for agent in context.catalog.agents:
        if agent.agent_name == agent_name:
            return agent
    raise HTTPException(404, "Agent is not available", headers=CONNECTIONS_HEADERS)


def _service(context: _Connections, agent_name: str, provider_id: str) -> ConnectionService:
    """Resolve the displayed service permissions before account operations."""
    for service in _agent(context, agent_name).services:
        if service.provider == provider_id:
            return service
    raise HTTPException(404, "Connection is not available", headers=CONNECTIONS_HEADERS)


def _require_management(context: _Connections, agent_name: str, provider_id: str) -> ConnectionService:
    service = _service(context, agent_name, provider_id)
    if not service.can_manage:
        raise HTTPException(403, "Credential management is required", headers=CONNECTIONS_HEADERS)
    return service


async def _connection_status(
    request: Request,
    context: _Connections,
    agent_name: str,
    service: ConnectionService,
    *,
    listing: bool = False,
) -> oauth.OAuthStatusResponse:
    """Read the connection a viewer sees: the managed scope for a manager, else the agent's scope for this user.

    `listing` skips token refresh and checks only whether the stored connection is usable.
    """
    if service.can_manage:
        credential_context = oauth.dashboard_oauth_context(request, service.provider, agent_name=agent_name)
    else:
        agent = resolve_connection_agent(context.user, agent_name)
        credential_context = resolve_oauth_credential_context(
            context.providers[service.provider],
            context.user.runtime_paths,
            get_runtime_credentials_manager(context.user.runtime_paths),
            agent.worker_target,
            execution_identity=agent.execution_identity,
            config=agent.config,
        )
    return await oauth.connection_status(
        request,
        credential_context,
        refresh=not listing,
        offer_client_setup=service.can_manage and (not listing or service.consent_group is not None),
        agent_name=agent_name,
    )


# Client IDs and endpoints are internal comparison keys, never part of the listing.
type _ConsentClient = tuple[str | tuple[str, ...], str, str, bool]
type _ConsentMember = tuple[OAuthProvider, _ConsentClient]


def _offered_consent_client(
    provider: OAuthProvider,
    paths: RuntimePaths,
    result: oauth.OAuthStatusResponse,
) -> _ConsentClient | None:
    group = provider.consent_group
    if group is None:
        return None
    resolution = provider.client_config_resolution(paths) if result.has_client_config else None
    if resolution is None and not (result.can_provision_client and provider.shared_client_config_services):
        return None
    if provider.runtime_bootstrapper is None:
        urls = provider.authorization_url, provider.token_url
    elif group.offline_endpoints is not None:
        urls = group.offline_endpoints(provider, paths, resolution)
    else:
        return None
    # Before the first Google sign-in only the shared client slot is known.
    client = resolution.config.client_id if resolution else provider.shared_client_config_services
    return client, *urls, bool(resolution and resolution.platform_relayed)


def _can_join_consent_group(view: oauth.PersonalConnectionView) -> bool:
    return view.can_connect and not view.connected and not view.reset_required


def _select_consent_members(candidates: list[_ConsentMember], *, prefer_multiple: bool) -> list[OAuthProvider]:
    """Use the first compatible multi-member bucket for reviewed offers, else the legacy lead's bucket."""
    buckets: dict[_ConsentClient, list[OAuthProvider]] = {}
    for provider, client in candidates:
        buckets.setdefault(client, []).append(provider)
    return next(
        (members for members in buckets.values() if prefer_multiple and len(members) > 1),
        next(iter(buckets.values()), []),
    )


async def _listed_service_state(
    request: Request,
    context: _Connections,
    agent_name: str,
    service: ConnectionService,
) -> tuple[bool, _ConsentClient | None]:
    """Read connection and group eligibility without refreshing tokens or provisioning clients."""
    try:
        result = await _connection_status(request, context, agent_name, service, listing=True)
        view = oauth.personal_connection_view(result, can_manage=service.can_manage)
        client = None
        if service.consent_group is not None and _can_join_consent_group(view):
            client = await asyncio.to_thread(
                _offered_consent_client,
                context.providers[service.provider],
                context.user.runtime_paths,
                result,
            )
    except Exception as exc:
        logger.warning(
            "connection_state_status_unavailable",
            provider_id=service.provider,
            error_type=type(exc).__name__,
        )
        return False, None
    return view.connected, client


async def _egress_services(
    request: Request,
    context: _Connections,
    agent_name: str,
) -> list[EgressCredentialService] | None:
    """List an agent's egress rows for its state, none while the broker is off; an unreadable store must not fail it."""
    if not context.egress_enabled:
        return None
    try:
        return await egress_services_for_agent(request, agent_name, context.user.owner.requester_id)
    except Exception as exc:
        logger.warning("connection_state_egress_unavailable", agent_name=agent_name, error_type=type(exc).__name__)
        return None


async def _matrix_display_name(app: FastAPI, user_id: str, runtime_paths: RuntimePaths) -> str:
    """Read the user's display name as any running bot, falling back to the localpart when it cannot be read.

    The lookup does not retry, so a homeserver that is down or rate limiting cannot hold up the rest of the identity.
    """
    fallback = user_id.removeprefix("@").split(":", 1)[0] or user_id
    bots = app_state(app).room_bots or {}
    reader = next((name for name, bot in bots.items() if bot.running), None)
    if reader is None:
        return fallback
    try:
        client = create_agent_http_client(reader, runtime_paths)
    except ValueError:
        return fallback
    client.config = replace(client.config, max_timeouts=0, max_limit_exceeded=0)
    try:
        async with asyncio.timeout(2):
            response = await client.get_displayname(user_id)
    except (ClientError, TimeoutError):
        return fallback
    finally:
        await client.close()
    return (isinstance(response, nio.ProfileGetDisplayNameResponse) and response.displayname) or fallback


@router.get("/me")
async def me(request: Request, response: Response) -> ConnectionsIdentity:
    """Return the signed-in identity and available sections for the Connections header.

    Browser users can have no visible agents; Chat bearer sessions require at least one.
    """
    response.headers.update(CONNECTIONS_HEADERS)
    auth_user = await require_connections_api_user(request)
    if request.query_params:
        raise HTTPException(400, "Query parameters are not accepted", headers=CONNECTIONS_HEADERS)
    snapshot = config_lifecycle.bind_current_request_snapshot(request)
    matrix_user_id = auth_user.matrix_user_id
    config = snapshot.runtime_config
    contacts_enabled = config is not None and bool(
        owner_contact_agents(config, resolve_human_requester_alias(matrix_user_id, config, snapshot.runtime_paths)),
    )
    return ConnectionsIdentity(
        matrix_user_id=matrix_user_id,
        display_name=await _matrix_display_name(request.app, matrix_user_id, snapshot.runtime_paths),
        email=auth_user.email,
        is_administrator=is_administrator(matrix_user_id, snapshot),
        egress_enabled=egress_broker_enabled(snapshot.runtime_paths),
        contacts_enabled=contacts_enabled,
        dashboard_url=dashboard_link(request),
    )


@router.get("")
async def catalog(context: _ConnectionsContext) -> ConnectionsCatalog:
    """List allowed agents, services, and tools from config alone, so the page shows before any stored state is read.

    What is connected loads per agent from the state route, and the full status of an account per card.
    """
    return context.catalog


@router.get("/agents/{agent_name}/state")
async def agent_state(agent_name: str, request: Request, context: _ConnectionsContext) -> AgentState:
    """Load whether each of a listed agent's services is connected, and its egress rows.

    `connected` is read like the status route reads it, without refreshing the token or bootstrapping an OAuth
    client, concurrently for the agent's services and with its egress rows; a scope that never stored a connection
    reads as not connected without creating its store.

    Egress rows exist only while the egress broker is on. They follow the personal egress API's eligibility rule,
    only agents the user may use, and carry the stored OAuth state of their services. That state is read only here,
    so status, connect and disconnect of other providers never depend on it, and one service whose state cannot be
    read is shown as not connectable. Like other listed connections, egress rows never refresh tokens or provision
    clients; they can offer a separate Connect action to provision a client when eligible.
    """
    agent = _agent(context, agent_name)
    egress_services, states = await asyncio.gather(
        _egress_services(request, context, agent_name),
        asyncio.gather(*(_listed_service_state(request, context, agent_name, service) for service in agent.services)),
    )
    connected = {}
    groups: dict[str, list[_ConsentMember]] = {}
    for service, (flag, client) in zip(agent.services, states, strict=True):
        connected[service.provider] = flag
        if service.consent_group is not None and client is not None:
            groups.setdefault(service.consent_group.key, []).append((context.providers[service.provider], client))
    return AgentState(
        connected=connected,
        consent_groups={
            group: [provider.id for provider in members]
            for group, candidates in groups.items()
            if len(members := _select_consent_members(candidates, prefer_multiple=True)) > 1
        },
        egress_services=egress_services,
    )


def _no_avatar() -> Response:
    """Answer 204 for an agent without a usable avatar, so the browser logs no failed image request."""
    return Response(status_code=204, headers=CONNECTIONS_HEADERS)


@router.get("/agents/{agent_name}/avatar")
async def avatar(agent_name: str, user: _ConnectionUserContext) -> Response:
    """Serve a visible agent's current Matrix thumbnail without exposing its token.

    An agent with no avatar to show gets 204: it has no Matrix account yet, no profile picture, or one that is
    not a usable raster image. Matrix failing to answer is a 502.
    """
    if agent_name not in user.visible_agent_names:
        raise HTTPException(404, "Agent is not available", headers=CONNECTIONS_HEADERS)
    try:
        client = create_agent_http_client(agent_name, user.runtime_paths)
    except ValueError:
        return _no_avatar()
    try:
        async with asyncio.timeout(5):
            profile = await client.get_profile(client.user_id)
            avatar_url = matrix_profile_avatar_uri(profile)
            if not avatar_url:
                return _no_avatar()
            thumbnail = await fetch_matrix_thumbnail(client, avatar_url)
            if thumbnail is None:
                return _no_avatar()
            body, content_type = thumbnail
            return Response(
                body,
                media_type=content_type,
                headers={**CONNECTIONS_HEADERS, "X-Content-Type-Options": "nosniff"},
            )
    except (ClientError, MatrixMediaUpstreamError, TimeoutError) as exc:
        raise HTTPException(502, "Avatar is temporarily unavailable", headers=CONNECTIONS_HEADERS) from exc
    except ValueError:
        return _no_avatar()
    finally:
        await client.close()


@router.get("/agents/{agent_name}/{provider_id}/status")
async def status(agent_name: str, provider_id: str, request: Request, context: _ConnectionsContext) -> ConnectionStatus:
    """Load status for one authorized agent and provider."""
    service = _service(context, agent_name, provider_id)
    result = await masked_oauth_call(
        _connection_status(request, context, agent_name, service),
        "Connection status is unavailable",
    )
    view = oauth.personal_connection_view(result, can_manage=service.can_manage)
    return ConnectionStatus(
        provider=provider_id,
        account_scope=service.account_scope,
        service_account=result.has_service_account_config,
        **asdict(view),
    )


class _AccountScopeMutation(EmptyMutation):
    expected_account_scope: AccountScope | None = None


@router.post("/agents/{agent_name}/{provider_id}/connect")
async def connect(
    agent_name: str,
    provider_id: str,
    request: Request,
    context: _ConnectionsContext,
    body: _AccountScopeMutation,
) -> oauth.ConnectionsOAuthConnectResponse | oauth.OAuthConnectResponse:
    """Start existing OAuth state handling with an authorized agent target."""
    require_connections_api_mutation(request)
    service = _require_connectable_service(context, agent_name, provider_id)
    require_current_account(body.expected_account_scope in (None, service.account_scope))
    try:
        return await oauth.start_connect(request, provider_id, agent_name=agent_name)
    except HTTPException as exc:
        detail = (
            exc.public_detail
            if isinstance(exc, oauth.OAuthClientSetupRequiredError)
            else "Could not start account connection"
        )
        raise HTTPException(exc.status_code, detail, headers=CONNECTIONS_HEADERS) from exc


def _require_connectable_service(context: _Connections, agent_name: str, provider_id: str) -> ConnectionService:
    service = _require_management(context, agent_name, provider_id)
    if oauth_provider_service_account_configured(context.providers[service.provider], context.user.runtime_paths):
        raise HTTPException(
            409,
            "Personal account linking is unavailable for this service",
            headers=CONNECTIONS_HEADERS,
        )

    return service


async def _consent_group_members(
    request: Request,
    context: _Connections,
    agent: AgentConnections,
    group: str,
    *,
    prefer_multiple: bool,
) -> list[OAuthProvider]:
    """Resolve the services that one sign-in may connect, in service order.

    A member is a service of the group that this user manages, that no service account serves, and that can connect but
    is neither connected nor awaiting a reset. The members must share the same runtime OAuth client and endpoints,
    since every member stores the token of that one sign-in.
    """
    runtime_paths = context.user.runtime_paths
    candidates: list[_ConsentMember] = []
    for service in agent.services:
        provider = context.providers[service.provider]
        if (
            provider.consent_group is None
            or provider.consent_group.key != group
            or not service.can_manage
            or oauth_provider_service_account_configured(provider, runtime_paths)
        ):
            continue
        status = await oauth.connection_status(
            request,
            oauth.dashboard_oauth_context(request, provider.id, agent_name=agent.agent_name),
            refresh=False,
            bootstrap_client=True,
        )
        view = oauth.personal_connection_view(status, can_manage=True)
        if not _can_join_consent_group(view):
            continue
        with oauth.authorization_start_errors(provider):
            endpoints = await provider.runtime_endpoints(runtime_paths)
        resolution = await asyncio.to_thread(provider.client_config_resolution, runtime_paths)
        if resolution is None:
            continue
        client = (
            resolution.config.client_id,
            endpoints.authorization_url,
            endpoints.token_url,
            resolution.platform_relayed,
        )
        candidates.append((provider, client))
    return _select_consent_members(candidates, prefer_multiple=prefer_multiple)


class _ConsentGroupStart(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expected_providers: list[str] | None = None
    expected_account_scopes: dict[str, AccountScope] | None = None


@router.post("/agents/{agent_name}/consent-groups/{group}/connect")
async def connect_consent_group(
    agent_name: str,
    group: str,
    request: Request,
    context: _ConnectionsContext,
    body: _ConsentGroupStart,
) -> oauth.ConnectionsOAuthConnectResponse | oauth.OAuthConnectResponse:
    """Start one sign-in that connects each service of a consent group this user may connect and has not connected.

    The response names the first of those services, whose callback finishes the sign-in, as a per-service connect does.
    Reviewed starts prefer the first compatible multi-member bucket, while legacy starts keep the first lead.
    Expected IDs must exactly match the selection, not select it; a scope map must match every selected member.
    """
    require_connections_api_mutation(request)
    agent = _agent(context, agent_name)
    members = await masked_oauth_call(
        _consent_group_members(request, context, agent, group, prefer_multiple=body.expected_providers is not None),
        "Could not start account connection",
    )
    if body.expected_providers is not None and set(body.expected_providers) != {provider.id for provider in members}:
        raise HTTPException(
            409,
            "The services available for this sign-in do not match. Connect each service individually.",
            headers=CONNECTIONS_HEADERS,
        )
    if not members:
        raise HTTPException(409, "Nothing in this group can be connected here", headers=CONNECTIONS_HEADERS)
    expected_scopes = body.expected_account_scopes
    if expected_scopes is not None:
        scopes = {service.provider: service.account_scope for service in agent.services}
        require_current_account(all(expected_scopes.get(member.id) == scopes[member.id] for member in members))
    return await masked_oauth_call(
        oauth.start_group_connect(request, members, agent_name=agent_name),
        "Could not start account connection",
    )


class _OAuthCompletionRoute(SignInRoute):
    """Redact the completion secret and receipt even when they arrive in malformed JSON."""

    validation_detail = "Invalid OAuth completion request"
    validation_status = 422


class _OAuthCompletion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: str = Field(min_length=1, max_length=256)
    flow_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    completion_secret: str = Field(pattern=r"^[A-Za-z0-9_-]{43}$", repr=False)
    receipt: str = Field(pattern=r"^[A-Za-z0-9_-]{43}$", repr=False)


async def _reauthorize_oauth_target(
    request: Request,
    matrix_user_id: str,
    provider_id: str,
    pending: PendingOAuthState,
) -> None:
    """Apply the current start policy, before the credential lifecycle rechecks binding and generation."""
    agent_name = pending.agent_name or ""
    try:
        if pending.egress_flow:
            provider, credential_service = await resolve_egress_oauth_start(
                request,
                matrix_user_id,
                agent_name,
                pending.egress_service or "",
            )
            target_matches = (provider.id, credential_service) == (provider_id, pending.credential_service)
        else:
            context = await _connections(request, require_visible_connections_user(request, matrix_user_id))
            for member_id in [member.get("provider", "") for member in pending.group_members] or [provider_id]:
                _require_connectable_service(context, agent_name, member_id)
            target_matches = True
    except HTTPException as exc:
        status = 409 if exc.status_code < 500 else exc.status_code
        raise HTTPException(status, "Connection target is no longer available", headers=CONNECTIONS_HEADERS) from exc
    if not target_matches:
        raise HTTPException(409, "Connection target changed", headers=CONNECTIONS_HEADERS)


async def complete_oauth(
    request: Request,
    response: Response,
    user: Annotated[SignedMatrixUser, Depends(require_connections_bearer_user)],
    body: _OAuthCompletion,
) -> oauth.ConnectionsOAuthResult:
    """Redeem the browser return code under the original Chat flow's authorization."""
    response.headers.update(CONNECTIONS_HEADERS)
    if request.query_params:
        raise HTTPException(400, "Query parameters are not accepted", headers=CONNECTIONS_HEADERS)
    # Once the one-use receipt is consumed, finish reauthorization and storage before unwinding the request.
    return await run_coroutine_until_complete(_redeem_oauth(request, user.matrix_user_id, body))


async def _redeem_oauth(request: Request, matrix_user_id: str, body: _OAuthCompletion) -> oauth.ConnectionsOAuthResult:
    pending, code = consume_connections_oauth_receipt(
        request,
        provider=body.provider,
        flow_id=body.flow_id,
        completion_secret=body.completion_secret,
        receipt=body.receipt,
    )
    await _reauthorize_oauth_target(request, matrix_user_id, body.provider, pending)
    return await oauth.complete_connections_oauth(request, body.provider, pending, code)


router.add_api_route("/oauth/complete", complete_oauth, methods=["POST"], route_class_override=_OAuthCompletionRoute)


@router.post("/agents/{agent_name}/{provider_id}/disconnect")
async def disconnect(
    agent_name: str,
    provider_id: str,
    request: Request,
    context: _ConnectionsContext,
    body: _AccountScopeMutation,
) -> dict[str, str]:
    """Reset the authorized agent's scoped provider credentials."""
    require_connections_api_mutation(request)
    service = _require_management(context, agent_name, provider_id)
    require_current_account(body.expected_account_scope in (None, service.account_scope))
    return await masked_oauth_call(
        oauth.reset_connection(request, provider_id, agent_name=agent_name),
        "Could not disconnect account",
    )
