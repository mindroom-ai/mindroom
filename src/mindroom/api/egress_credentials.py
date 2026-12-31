"""Personal egress credentials API for non-admin users, mounted under `/api/connections/egress`.

It lists every agent the user may use with its services and the preset catalog, sets or deletes a service's key,
reads, saves, and deletes the services a scope defines for itself, connects or disconnects a service's OAuth account
and allows or stops Agent Keys using it, and shows the caller's own brokered requests, or everyone's on a shared or
unscoped agent the caller manages.
"""

from __future__ import annotations

import asyncio
import functools
from contextlib import contextmanager
from dataclasses import asdict
from typing import TYPE_CHECKING, Annotated, Any

from fastapi import APIRouter, Body, Depends, Header, HTTPException, Query, Request, Response
from pydantic import BaseModel, StrictBool, ValidationError

from mindroom.api import config_lifecycle, oauth
from mindroom.api.app_state import app_state
from mindroom.api.config_lifecycle import snapshot_oauth_providers
from mindroom.api.connection_agents import (
    CONNECTIONS_HEADERS,
    AccountScope,
    EmptyMutation,
    build_connection_agent_target,
    masked_oauth_call,
    oauth_account_scope,
    require_current_account,
)
from mindroom.api.connections_api_session import require_connections_api_mutation, require_connections_api_user
from mindroom.api.egress_status import (
    ADMIN_KEY_REFUSAL,
    AgentKeysScope,
    AuditLogsResponse,
    EgressSourceStatus,
    GitHubAppRepositories,
    OAuthReuseRequest,
    PresetsResponse,
    PutSecretRequest,
    agent_services,
    audit_logs_response,
    effective_services,
    egress_oauth_status,
    egress_service_status,
    github_app_repositories,
    key_save_refusal,
    load_concurrently,
    oauth_provider_of_service,
    presets_response,
    require_access_offered,
    require_egress_broker_enabled,
    resolve_agent_keys_scope,
    service_oauth_provider,
)
from mindroom.config.egress_broker import EgressService
from mindroom.config.egress_presets import EGRESS_PRESETS
from mindroom.config.main import validation_issue_message
from mindroom.credentials.manager import get_runtime_credentials_manager
from mindroom.egress_broker.agent_scope import EgressAgentScope, egress_agent_scope
from mindroom.egress_broker.key_access import egress_key_access
from mindroom.egress_broker.oauth_reuse import set_oauth_reuse
from mindroom.egress_broker.oauth_source import broker_credential_context
from mindroom.egress_broker.rule_summaries import EgressRuleSummary, rule_summaries
from mindroom.egress_broker.secrets import UserServicesUnavailableError, delete_secret, save_secret
from mindroom.egress_broker.service import active_audit_log
from mindroom.egress_broker.user_services import (
    MAX_SERVICE_BYTES,
    InactiveUserService,
    ServiceSource,
    UserServiceConflictError,
    consistent_read,
    delete_user_service,
    inactive_user_services,
    load_authored_user_service,
    load_user_services,
    save_user_service,
    service_source,
    stored_user_service_names,
    user_service_hosts_error,
)
from mindroom.oauth.credential_lifecycle import reset_oauth_credentials_blocking, resolve_oauth_credential_context
from mindroom.requester_identity import resolve_human_requester_alias
from mindroom.tool_system.plugins import config_plugins

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Collection, Iterator

    from mindroom.config.agent import AgentConfig
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.egress_broker.secrets import OAuthAccess, OAuthStatus
    from mindroom.oauth.providers import OAuthProvider
    from mindroom.tool_system.worker_routing import ResolvedWorkerTarget

__all__ = [
    "EgressCredentialAgent",
    "EgressCredentialService",
    "EgressCredentialsResponse",
    "OAuthLogin",
    "allow_egress_account_reuse",
    "connect_egress_account",
    "delete_egress_secret",
    "delete_user_service_route",
    "disconnect_egress_account",
    "egress_services_for_agent",
    "get_personal_logs",
    "get_presets",
    "get_user_service",
    "list_egress_credentials",
    "put_egress_secret",
    "put_user_service",
    "put_user_service_enabled",
    "resolve_egress_oauth_start",
    "router",
    "stop_egress_account_reuse",
]

router = APIRouter(
    prefix="/api/connections/egress",
    tags=["egress-credentials"],
    dependencies=[Depends(require_egress_broker_enabled)],
)


# Request gates and agent resolution


def _egress_user_accepting(*query_names: str) -> Callable[[Request, Response], Awaitable[str]]:
    """Build the dependency that authenticates the requester and rejects every query parameter but `query_names`.

    It returns the requester ID.
    """

    async def dependency(request: Request, response: Response) -> str:
        response.headers.update(CONNECTIONS_HEADERS)
        auth_user = await require_connections_api_user(request)
        if set(request.query_params) - set(query_names):
            detail = (
                f"Only the query parameters {', '.join(query_names)} are accepted"
                if query_names
                else "Query parameters are not accepted"
            )
            raise HTTPException(400, detail, headers=CONNECTIONS_HEADERS)
        return auth_user.matrix_user_id

    return dependency


_EgressUser = Annotated[str, Depends(_egress_user_accepting())]


def _unprocessable(detail: str) -> HTTPException:
    """Build the 422 every refused service or key body ends in."""
    return HTTPException(422, detail, headers=CONNECTIONS_HEADERS)


def _require_egress_mutation(request: Request) -> None:
    """Require an authenticated bearer or a same-origin browser request before checking the target."""
    require_connections_api_mutation(request, detail="Egress credential changes require a same-origin request")


def _check_agent_eligibility(
    request: Request,
    agent_name: str,
    requester_id: str,
    config: Config,
    runtime_paths: RuntimePaths,
) -> tuple[bool, bool] | None:
    """Return ``(is_shared, can_manage)`` for an eligible agent, else ``None``; see `egress_key_access`."""
    return egress_key_access(
        requester_id,
        agent_name,
        config,
        runtime_paths,
        app_state(request.app).runtime.agent_reply_memberships,
    )


def _resolve_agent(request: Request, requester_id: str, agent_name: str) -> AgentKeysScope:
    """Resolve one agent for the requester, or 404 when it is unknown or the requester may not use it."""
    snapshot = config_lifecycle.bind_current_request_snapshot(request)
    config = snapshot.runtime_config
    memberships = app_state(request.app).runtime.agent_reply_memberships
    agent = (
        None
        if config is None
        else resolve_agent_keys_scope(config, snapshot.runtime_paths, memberships, requester_id, agent_name)
    )
    if agent is None:
        raise HTTPException(404, "Agent is not available", headers=CONNECTIONS_HEADERS)
    return agent


def _resolve_agent_and_service(
    request: Request,
    requester_id: str,
    agent_name: str,
    service_name: str,
    *,
    requester_owned_oauth: bool = False,
) -> tuple[AgentKeysScope, EgressService]:
    """Resolve one agent and one of its services for a mutation, which needs credential management (403).

    The service is one of the config's that serves the agent or one the requester's scope defines for itself, so a name
    that exists only in another requester's scope, or whose `agents` list leaves the agent out, is a 404.
    `requester_owned_oauth` is for connecting or disconnecting the service's OAuth account: a requester-scoped
    provider's connection belongs to the requester, so any user of the agent may manage it.
    """
    agent = _resolve_agent(request, requester_id, agent_name)
    service = agent_services(agent.config, agent.manager, agent.target).get(service_name)
    if service is None:
        raise HTTPException(404, "Service is not configured", headers=CONNECTIONS_HEADERS)

    requester_owned = False
    if requester_owned_oauth:
        snapshot = config_lifecycle.bind_current_request_snapshot(request)
        provider = service_oauth_provider(snapshot, service, service_name)
        requester_owned = provider is not None and provider.requester_scoped_credentials
    if not agent.can_manage and not requester_owned:
        raise HTTPException(403, "Credential management is required", headers=CONNECTIONS_HEADERS)

    return agent, service


def _resolve_service_editor(request: Request, requester_id: str, agent_name: str) -> AgentKeysScope:
    """Resolve an agent whose own services the requester may change: their private agent, or a shared one they manage."""
    agent = _resolve_agent(request, requester_id, agent_name)
    if not agent.can_manage:
        raise HTTPException(403, "Credential management is required", headers=CONNECTIONS_HEADERS)
    return agent


# Listing and presets


class EgressCredentialService(EgressSourceStatus):
    """One egress service with its management permissions and its key and OAuth sources.

    `source` is `config` for a service the administrator defines and `user` for one defined in the agent's own
    scope through the services routes. `rules` says where the service applies (host, port, path prefix), so a client
    can tell which services overlap, and how each rule sends the key (`auth_type` and `auth_name`, never the key).
    `placeholder_names` lists the variables the service sets in the sandbox (a preset's included), names only, so the
    editor can warn when a service of one's own sets the same one. `restrict_only` marks a service that only limits
    the paths of the other services on its hosts and never has a key or account of its own. `read_only_supported` says
    whether its account can be allowed read-only, and `separate_account` that the account is the service's own, not the
    one the agent's tools use. `admin_key` marks a service whose one key only an administrator sets, on the dashboard,
    so its `can_manage` is false. `github_app_repositories` maps each repository a `github_app` service's App covers to
    its access (null for any other service); such a service takes no key.
    """

    name: str
    display_name: str
    description: str
    is_shared: bool
    can_manage: bool
    source: ServiceSource
    rules: list[EgressRuleSummary]
    placeholder_names: list[str]
    restrict_only: bool
    read_only_supported: bool
    separate_account: bool
    account_scope: AccountScope | None
    admin_key: bool
    github_app_repositories: GitHubAppRepositories | None


class OAuthLogin(BaseModel):
    """A preset's login the caller connected for the agent's tools, or could connect, which a new service could use."""

    provider: str
    display_name: str
    connected: bool
    account_label: str | None


class EgressCredentialAgent(BaseModel):
    """One agent with its egress services.

    `shared` is true for a shared or unscoped agent, whose services and keys everyone using it shares, and
    `can_manage` says whether the caller may change them: their own agent, or a shared one they manage. Both are
    known even when the agent has no services yet. `inactive_services` lists the stored entries of the agent's
    scope that the broker ignores, so a user can still remove them: `shadowed` means an administrator's service has
    the same name now, `invalid` that the entry no longer validates, and `disabled` that a manager switched it
    off. They count toward the scope's limits.

    `scope` says whose store the services and keys live in: one `user_agent` agent's own, every `user` agent's
    of the caller, everyone's on a `shared` agent, or the global store of an `unscoped` one. `scope_agents` names
    the caller's agents that share a `user` store, this one included, and is empty for any other scope.
    `managers` is a shared or unscoped agent's credential managers, as Matrix IDs; it is empty for the rest, and
    for an agent with none only administrators manage it. `oauth_logins` are the presets' logins of the caller's
    own that a new service of a personal agent they manage could use; empty for any other agent.
    """

    agent_name: str
    agent_display_name: str
    shared: bool
    can_manage: bool
    scope: EgressAgentScope
    scope_agents: list[str]
    managers: list[str]
    services: list[EgressCredentialService]
    inactive_services: list[InactiveUserService]
    oauth_logins: list[OAuthLogin] = []


class EgressCredentialsResponse(BaseModel):
    """List of agents with their egress services."""

    agents: list[EgressCredentialAgent]


async def egress_services_for_agent(
    request: Request,
    agent_name: str,
    requester_id: str,
    *,
    eligibility: tuple[bool, bool] | None = None,
) -> list[EgressCredentialService] | None:
    """List the brokered services for one agent, or ``None`` when the requester may not use it.

    The services are the config's, then the ones the requester's scope defines for itself.
    ``requester_id`` must already be the resolved human requester alias. A caller that already ran the
    eligibility check passes its ``(is_shared, can_manage)`` result.
    """
    snapshot = config_lifecycle.bind_current_request_snapshot(request)
    config, runtime_paths = snapshot.runtime_config, snapshot.runtime_paths
    if config is None:
        return None
    if eligibility is None:
        eligibility = _check_agent_eligibility(request, agent_name, requester_id, config, runtime_paths)
    if eligibility is None:
        return None
    is_shared, can_manage = eligibility
    manager = get_runtime_credentials_manager(runtime_paths)
    target = build_connection_agent_target(config, runtime_paths, requester_id, agent_name)
    services = await asyncio.to_thread(agent_services, config, manager, target)
    providers = snapshot_oauth_providers(snapshot)

    async def row(name: str, service: EgressService) -> EgressCredentialService:
        oauth_part = await _listed_oauth_status(
            request,
            name,
            service,
            target,
            can_manage=can_manage,
            offer_client_setup=True,
        )
        sources = await egress_service_status(manager, target, service, name, oauth_part)
        provider = providers[oauth_part.provider] if oauth_part is not None else None
        return EgressCredentialService(
            name=name,
            display_name=service.display_name or name.replace("_", " ").title(),
            description=service.description,
            is_shared=is_shared,
            # Only an administrator changes an `admin_key` service's key, on the dashboard.
            can_manage=can_manage and not service.admin_key,
            source=service_source(config.egress_broker, name),
            rules=rule_summaries(service),
            placeholder_names=list(service.placeholder_env),
            restrict_only=service.restrict_only,
            read_only_supported=service.read_only is not None,
            separate_account=service.oauth_separate_account,
            account_scope=(
                oauth_account_scope(target.worker_scope, requester_scoped=provider.requester_scoped_credentials)
                if provider is not None
                else None
            ),
            admin_key=service.admin_key,
            github_app_repositories=github_app_repositories(service),
            **asdict(sources),
        )

    return await load_concurrently(
        (functools.partial(row, name, service) for name, service in services.items()),
        limited=True,
    )


async def _listed_oauth_status(
    request: Request,
    name: str,
    service: EgressService,
    target: ResolvedWorkerTarget,
    *,
    can_manage: bool,
    offer_client_setup: bool = False,
) -> OAuthStatus | None:
    """Return service `name`'s OAuth status as the personal listing shows it, read without a token refresh."""
    snapshot = config_lifecycle.bind_current_request_snapshot(request)
    config, runtime_paths = snapshot.runtime_config, snapshot.runtime_paths
    if config is None:
        return None
    manager = get_runtime_credentials_manager(runtime_paths)
    return await egress_oauth_status(
        request,
        name,
        service,
        target,
        config=config,
        runtime_paths=runtime_paths,
        manager=manager,
        can_manage=can_manage,
        connection_status=lambda provider: oauth.connection_status(
            request,
            resolve_oauth_credential_context(provider, runtime_paths, manager, target, config=config),
            refresh=False,
            offer_client_setup=offer_client_setup,
        ),
        reuse_target=lambda _provider: target,
    )


async def _oauth_logins(request: Request, target: ResolvedWorkerTarget) -> list[OAuthLogin]:
    """List the presets' logins the caller connected for a personal agent's tools, or could connect, by provider.

    It is the caller's own connection as a new preset service would show it, read like the rows, so a service
    account, a shared sandbox, a connection that needs a reset, or a client not provisioned yet never shows.
    """
    presets = {name: EgressService.model_validate({"preset": name}) for name in EGRESS_PRESETS}
    statuses = await load_concurrently(
        (
            functools.partial(_listed_oauth_status, request, name, service, target, can_manage=True)
            for name, service in presets.items()
        ),
        limited=True,
    )
    return [
        OAuthLogin(
            provider=status.provider,
            display_name=status.display_name,
            connected=status.connected,
            account_label=status.account_label if status.connected else None,
        )
        for status in statuses
        if status is not None
        and (status.connected or status.can_connect)
        and not (status.service_account or status.unavailable_reason or status.reset_required)
    ]


async def _load_egress_agents(request: Request, requester_id: str) -> list[EgressCredentialAgent]:
    """List every agent the requester may use, with its egress services, in config declaration order."""
    snapshot = config_lifecycle.bind_current_request_snapshot(request)
    config = snapshot.runtime_config
    if config is None:
        return []

    runtime_paths = snapshot.runtime_paths
    human_requester = resolve_human_requester_alias(requester_id, config, runtime_paths)
    manager = get_runtime_credentials_manager(runtime_paths)

    eligible: dict[str, tuple[bool, bool]] = {}
    for agent_name in config.agents:
        eligibility = _check_agent_eligibility(request, agent_name, human_requester, config, runtime_paths)
        if eligibility is not None:
            eligible[agent_name] = eligibility
    # Every `user` agent of the requester reads and writes one store, so each of them names all of them.
    user_store_agents = [
        agent.display_name
        for agent_name, agent in config.agents.items()
        if agent_name in eligible and egress_agent_scope(config, agent_name, runtime_paths) == "user"
    ]

    async def listed_agent(agent_name: str, agent: AgentConfig) -> EgressCredentialAgent | None:
        eligibility = eligible.get(agent_name)
        scope = egress_agent_scope(config, agent_name, runtime_paths)
        if eligibility is None or scope is None:
            return None
        is_shared, can_manage = eligibility
        services = await egress_services_for_agent(request, agent_name, human_requester, eligibility=eligibility)
        if services is None:
            return None
        target = build_connection_agent_target(config, runtime_paths, human_requester, agent_name)
        inactive = await asyncio.to_thread(inactive_user_services, config.egress_broker, manager, target)
        return EgressCredentialAgent(
            agent_name=agent_name,
            agent_display_name=agent.display_name,
            shared=is_shared,
            can_manage=can_manage,
            scope=scope,
            scope_agents=list(user_store_agents) if scope == "user" else [],
            managers=list(agent.credential_managers) if is_shared else [],
            services=services,
            inactive_services=inactive,
            # Only a personal agent's own manager can let commands use their own login.
            oauth_logins=await _oauth_logins(request, target) if can_manage and not is_shared else [],
        )

    # Agents load concurrently, like their rows, so the page waits for the slowest agent instead of all of them.
    # Only rows take the shared limit: an agent waits on its rows, so an agent holding a slot could starve them.
    listed = await load_concurrently(
        functools.partial(listed_agent, name, agent) for name, agent in config.agents.items()
    )
    return [agent for agent in listed if agent is not None]


@router.get("", response_model=EgressCredentialsResponse)
async def list_egress_credentials(request: Request, requester_id: _EgressUser) -> EgressCredentialsResponse:
    """List egress services for every agent the user may use."""
    agents = await _load_egress_agents(request, requester_id)
    return EgressCredentialsResponse(agents=agents)


@router.get("/presets", response_model=PresetsResponse)
async def get_presets(request: Request, _requester_id: _EgressUser) -> PresetsResponse:
    """List the built-in service presets with the rules, login, and placeholders each one sets, and the providers."""
    snapshot = config_lifecycle.bind_current_request_snapshot(request)
    return presets_response(snapshot_oauth_providers(snapshot))


# Keys


@router.put("/agents/{agent_name}/{service}", status_code=204)
def put_egress_secret(
    request: Request,
    agent_name: str,
    service: str,
    body: PutSecretRequest,
    requester_id: _EgressUser,
) -> None:
    """Set or replace an egress service secret for one agent; a service that takes no key (`key_refusal`) is a 422.

    An `admin_key` service's key is a 403 here for everyone (`key_save_refusal`).
    """
    _require_egress_mutation(request)

    agent, egress_service = _resolve_agent_and_service(request, requester_id, agent_name, service)
    if (refusal := key_save_refusal(egress_service)) is not None:
        status, detail = refusal
        raise HTTPException(status, detail, headers=CONNECTIONS_HEADERS)

    try:
        save_secret(agent.manager, agent.target, service, body.secret)
    except ValueError as exc:
        raise _unprocessable(str(exc)) from exc


@router.delete("/agents/{agent_name}/{service}", status_code=204)
def delete_egress_secret(
    request: Request,
    agent_name: str,
    service: str,
    requester_id: _EgressUser,
) -> None:
    """Delete an egress service secret for one agent; an `admin_key` service's key is a 403 (`_refuse_admin_key`)."""
    _require_egress_mutation(request)

    agent, egress_service = _resolve_agent_and_service(request, requester_id, agent_name, service)
    _refuse_admin_key(egress_service)
    delete_secret(agent.manager, agent.target, service)


def _refuse_admin_key(service: EgressService) -> None:
    """Refuse with 403 a change to an `admin_key` service's key, which only the dashboard makes, administrators' too."""
    if service.admin_key:
        raise HTTPException(403, ADMIN_KEY_REFUSAL, headers=CONNECTIONS_HEADERS)


# User services


async def _limit_service_body(request: Request) -> None:
    """Refuse a body over `MAX_SERVICE_BYTES` with 413 before its fields are validated, so a huge rules list never is.

    FastAPI has already read the body, so this reads Starlette's cached bytes.
    """
    if len(await request.body()) > MAX_SERVICE_BYTES:
        msg = f"A service can take at most {MAX_SERVICE_BYTES // 1024} KiB"
        raise HTTPException(413, msg, headers=CONNECTIONS_HEADERS)


def _parse_user_service(body: object) -> EgressService:
    """Validate a service body like a config service; the operator-only `oauth_on_shared_workers` is not accepted.

    Every refusal is a 422 with a string detail, a body that is not a JSON object included.
    """
    if not isinstance(body, dict):
        msg = "A service must be a JSON object"
        raise _unprocessable(msg)
    if "enabled" in body:
        msg = "Use the service's /enabled endpoint to enable or disable it"
        raise _unprocessable(msg)
    if "oauth_on_shared_workers" in body:
        msg = "oauth_on_shared_workers can only be set by an administrator in config.yaml"
        raise _unprocessable(msg)
    try:
        return EgressService.model_validate(body)
    except ValidationError as exc:
        messages = []
        for error in exc.errors(include_url=False, include_context=False, include_input=False):
            where = ".".join(str(part) for part in error["loc"])
            message = validation_issue_message(error)
            messages.append(f"{where}: {message}" if where else message)
        raise _unprocessable("; ".join(messages)) from exc


def _check_service_policy(agent: AgentKeysScope, service: EgressService) -> Collection[str]:
    """Check host and account policy before saving or re-enabling a service and return the known providers."""
    if error := user_service_hosts_error(agent.config.egress_broker, service):
        raise _unprocessable(error)
    providers = config_plugins(agent.config, agent.runtime_paths).oauth_providers
    provider = providers.get(service.oauth_provider or "")
    if service.oauth_separate_account and provider is not None and provider.requester_scoped_credentials:
        # One requester's account of such a provider serves all their agents, and so would a service's own.
        msg = (
            f"A service of your own cannot have its own {provider.display_name} account yet, because "
            f"{provider.display_name} accounts belong to each user, not to one agent; leave oauth_separate_account off"
        )
        raise _unprocessable(msg)
    return providers.keys()


@contextmanager
def _service_edit() -> Iterator[None]:
    """Keep editor checks and saves under the same lock and mask storage read failures."""
    try:
        with consistent_read():
            yield
    except UserServicesUnavailableError as exc:
        raise HTTPException(503, str(exc), headers=CONNECTIONS_HEADERS) from exc
    except ValueError as exc:
        raise _unprocessable(str(exc)) from exc


def _save_service(
    agent: AgentKeysScope,
    name: str,
    service: EgressService,
    providers: Collection[str],
    *,
    before_write: Callable[[], None] | None = None,
) -> None:
    save_user_service(
        agent.manager,
        agent.target,
        name,
        service,
        config_services=agent.config.egress_broker.services,
        oauth_providers=providers,
        before_write=before_write,
    )


@router.get("/agents/{agent_name}/services/{name}")
def get_user_service(
    request: Request,
    agent_name: str,
    name: str,
    requester_id: _EgressUser,
) -> dict[str, Any]:
    """Return one of the scope's own services as authored, so a preset stays a preset."""
    agent = _resolve_agent(request, requester_id, agent_name)
    operator = agent.config.egress_broker
    service = (
        None if name in operator.services else effective_services(agent.config, agent.manager, agent.target).get(name)
    )
    if service is None:
        raise HTTPException(404, "Service is not a service of your own", headers=CONNECTIONS_HEADERS)
    return service.authored_model_dump()


@router.put("/agents/{agent_name}/services/{name}", status_code=204)
def put_user_service(
    request: Request,
    agent_name: str,
    name: str,
    requester_id: _EgressUser,
    _size: Annotated[None, Depends(_limit_service_body)],
    body: Annotated[object, Body()] = None,
    if_none_match: Annotated[str | None, Header()] = None,
) -> None:
    """Create or replace one of the scope's own services; with `If-None-Match: *` (the page's Add) only create it.

    Returns 413 for a body over 16 KiB and 409 for a config service name or an edit to a disabled service.
    Use the `/enabled` route to switch a service on or off. Returns 422 with a string detail for `enabled` or
    `oauth_on_shared_workers` in the body, a body that is not a JSON object, an invalid service, a limit (count or
    size), a placeholder user services may not set, an unknown OAuth provider,
    one on a shared or unscoped agent, or one whose rules leave its provider's preset hosts, a service's own account of a
    requester-scoped provider (GitHub, built-in Atlassian), or rules on hosts that `unmatched_hosts: deny` keeps closed.
    An Add of a name the scope already has is a 412, so it never takes over that service's key.
    Returns 503 if the stored services cannot be read.
    """
    _require_egress_mutation(request)
    agent = _resolve_service_editor(request, requester_id, agent_name)
    if name in agent.config.egress_broker.services:
        raise HTTPException(409, str(UserServiceConflictError(name)), headers=CONNECTIONS_HEADERS)
    service = _parse_user_service(body)
    providers = _check_service_policy(agent, service)
    # No other service write lands between an Add's check of the name, the account cleanup, and the save.
    with _service_edit():
        if if_none_match == "*" and name in stored_user_service_names(agent.manager, agent.target):
            raise HTTPException(412, "You already have a service with this name", headers=CONNECTIONS_HEADERS)
        stored = load_user_services(agent.manager, agent.target, strict=True).get(name)
        if stored is not None and not stored.enabled:
            raise HTTPException(409, "Enable this service before editing it", headers=CONNECTIONS_HEADERS)
        cleanup = None
        if service.oauth_separate_account and not (
            stored is not None and stored.oauth_separate_account and stored.oauth_provider == service.oauth_provider
        ):
            # Clean up an account left by an earlier delete only after the overwrite guard has passed.
            cleanup = functools.partial(_remove_account, request, agent, name, service, by=requester_id)
        _save_service(agent, name, service, providers, before_write=cleanup)
    if (
        stored is not None
        and stored.oauth_separate_account
        and (not service.oauth_separate_account or service.oauth_provider != stored.oauth_provider)
    ):
        _remove_account(request, agent, name, stored, by=requester_id)


class _ServiceEnabled(EmptyMutation):
    enabled: StrictBool


@router.put("/agents/{agent_name}/services/{name}/enabled", status_code=204)
def put_user_service_enabled(
    request: Request,
    agent_name: str,
    name: str,
    body: _ServiceEnabled,
    requester_id: _EgressUser,
) -> None:
    """Switch a service of this scope on or off without replacing its settings, key, or account.

    Returns 409 for a config service name and 422 for an invalid body or stored service, a size limit, or an
    attempt to enable a service that no longer meets the host or credential policy.
    Returns 503 if the stored services cannot be read.
    """
    _require_egress_mutation(request)
    agent = _resolve_service_editor(request, requester_id, agent_name)
    if name in agent.config.egress_broker.services:
        raise HTTPException(409, str(UserServiceConflictError(name)), headers=CONNECTIONS_HEADERS)
    with _service_edit():
        try:
            stored = load_authored_user_service(agent.manager, agent.target, name, strict=True)
        except UserServicesUnavailableError:
            raise
        except ValueError as exc:
            msg = "The stored service is invalid"
            raise _unprocessable(msg) from exc
        if stored is None:
            raise HTTPException(404, "Service is not a service of your own", headers=CONNECTIONS_HEADERS)
        _, service = stored
        if service.enabled == body.enabled:
            return
        updated = service.model_copy(update={"enabled": body.enabled})
        providers = _check_service_policy(agent, updated) if body.enabled else ()
        _save_service(agent, name, updated, providers)


@router.delete("/agents/{agent_name}/services/{name}", status_code=204)
def delete_user_service_route(
    request: Request,
    agent_name: str,
    name: str,
    requester_id: _EgressUser,
) -> None:
    """Delete one of the scope's own services together with its stored key, its account's opt-in, and its own account.

    Returns 404 when the scope has no such service. A config service cannot be deleted, so its name is a 409. An
    inactive entry (see `InactiveUserService`) can still be removed: one stored under a name that a config service
    has since taken keeps the key, which the config service uses, and one that no longer validates takes its key
    with it.
    """
    _require_egress_mutation(request)
    agent = _resolve_service_editor(request, requester_id, agent_name)
    operator = agent.config.egress_broker
    own = None if name in operator.services else load_user_services(agent.manager, agent.target).get(name)
    if delete_user_service(agent.manager, agent.target, name, config_services=operator.services):
        if own is not None:
            _remove_account(request, agent, name, own, by=requester_id)
        return
    if name in operator.services:
        detail = f"Service '{name}' is configured by your administrator and cannot be deleted here"
        raise HTTPException(409, detail, headers=CONNECTIONS_HEADERS)
    raise HTTPException(404, "Service is not a service of your own", headers=CONNECTIONS_HEADERS)


# Accounts


class _EgressAccount(EmptyMutation):
    provider: str
    scope: AccountScope
    separate_account: StrictBool
    agent_scope: EgressAgentScope


class _EgressAccountMutation(EmptyMutation):
    expected_account: _EgressAccount | None = None


class _EgressOAuthReuseRequest(OAuthReuseRequest):
    expected_account: _EgressAccount | None = None


def _check_expected_account(
    expected: _EgressAccount | None,
    agent: AgentKeysScope,
    service: EgressService,
    provider: OAuthProvider,
) -> None:
    if expected is not None:
        scope = agent.target.worker_scope
        current = _EgressAccount(
            provider=provider.id,
            scope=oauth_account_scope(scope, requester_scoped=provider.requester_scoped_credentials),
            separate_account=service.oauth_separate_account,
            agent_scope=scope or "unscoped",
        )
        require_current_account(expected == current)


async def _account_provider(
    request: Request,
    requester_id: str,
    agent_name: str,
    service: str,
    *,
    connecting: bool,
) -> tuple[AgentKeysScope, EgressService, OAuthProvider]:
    """Run the account gates in order: same origin, agent and service access, then the provider."""
    _require_egress_mutation(request)
    agent, egress_service = await asyncio.to_thread(
        _resolve_agent_and_service,
        request,
        requester_id,
        agent_name,
        service,
        requester_owned_oauth=True,
    )
    provider = oauth_provider_of_service(
        request,
        service,
        egress_service,
        agent.target,
        connecting=connecting,
        headers=CONNECTIONS_HEADERS,
    )
    return agent, egress_service, provider


def _remove_account(request: Request, agent: AgentKeysScope, name: str, stored: EgressService, *, by: str) -> None:
    """Stop Agent Keys using the account service `name` used as `stored`, and remove it if it was the service's own.

    Only that service used its own account, so the account goes when the service does or stops having one.
    """
    provider = service_oauth_provider(config_lifecycle.bind_current_request_snapshot(request), stored, name)
    if provider is None:
        return
    _set_account_reuse(agent, provider, name, enabled=False, by=by)
    if stored.oauth_separate_account:
        context = broker_credential_context(provider, agent.config, agent.runtime_paths, agent.manager, agent.target)
        reset_oauth_credentials_blocking(context)


def _set_account_reuse(
    agent: AgentKeysScope,
    provider: OAuthProvider,
    service: str,
    *,
    enabled: bool,
    by: str,
    access: OAuthAccess = "read_write",
) -> None:
    """Allow or stop Agent Keys using the service's account, in the store the broker reads it from for this agent."""
    context = broker_credential_context(provider, agent.config, agent.runtime_paths, agent.manager, agent.target)
    set_oauth_reuse(context, service, provider.id, enabled=enabled, by=by, access=access)


async def resolve_egress_oauth_start(
    request: Request,
    requester_id: str,
    agent_name: str,
    service: str,
    *,
    expected_account: _EgressAccount | None = None,
) -> tuple[OAuthProvider, str | None]:
    """Resolve the provider and its exact credential service at start and again at Chat completion."""
    await require_egress_broker_enabled(request)
    agent, egress_service, provider = await _account_provider(
        request,
        requester_id,
        agent_name,
        service,
        connecting=True,
    )
    _check_expected_account(expected_account, agent, egress_service, provider)
    return provider, _account_credential_service(egress_service, provider)


@router.post("/agents/{agent_name}/{service}/connect")
async def connect_egress_account(
    request: Request,
    agent_name: str,
    service: str,
    requester_id: _EgressUser,
    body: _EgressAccountMutation,
) -> oauth.ConnectionsOAuthConnectResponse | oauth.OAuthConnectResponse:
    """Start the OAuth flow of a service's provider for one agent's credential scope."""
    provider, credential_service = await resolve_egress_oauth_start(
        request,
        requester_id,
        agent_name,
        service,
        expected_account=body.expected_account,
    )
    return await masked_oauth_call(
        oauth.start_connect(
            request,
            provider.id,
            agent_name=agent_name,
            credential_service=credential_service,
            egress_service=service,
            egress_flow=True,
        ),
        "Could not start account connection",
    )


@router.post("/agents/{agent_name}/{service}/disconnect")
async def disconnect_egress_account(
    request: Request,
    agent_name: str,
    service: str,
    requester_id: _EgressUser,
    body: _EgressAccountMutation,
) -> dict[str, str]:
    """Reset the OAuth connection of a service's provider for one agent's credential scope; its opt-in stays."""
    agent, egress_service, provider = await _account_provider(
        request,
        requester_id,
        agent_name,
        service,
        connecting=False,
    )
    _check_expected_account(body.expected_account, agent, egress_service, provider)
    return await masked_oauth_call(
        oauth.reset_connection(
            request,
            provider.id,
            agent_name=agent_name,
            credential_service=_account_credential_service(egress_service, provider),
        ),
        "Could not disconnect account",
    )


def _account_credential_service(egress_service: EgressService, provider: OAuthProvider) -> str | None:
    """A service's own account is stored under its own name; the tools' connection keeps the provider's."""
    return provider.credential_service if egress_service.oauth_separate_account else None


@router.put("/agents/{agent_name}/{service}/oauth-reuse", status_code=204)
async def allow_egress_account_reuse(
    request: Request,
    agent_name: str,
    service: str,
    requester_id: _EgressUser,
    body: _EgressOAuthReuseRequest,
) -> None:
    """Let Agent Keys use the service's connected account for this agent; the body must confirm the approval bypass.

    The account's own connection, connected now or later, is then injected for the agent's shell, for
    reads only when `access` is `read`; allowing it again changes the level. Who may do this, and the 403, 404, and
    409 answers, follow the connect route; a body without the confirmation is a 422, and `read` for a service that
    does not offer it a 409.
    """
    agent, egress_service, provider = await _account_provider(
        request,
        requester_id,
        agent_name,
        service,
        connecting=False,
    )
    require_access_offered(egress_service, body.access, CONNECTIONS_HEADERS)
    _check_expected_account(body.expected_account, agent, egress_service, provider)
    await asyncio.to_thread(
        _set_account_reuse,
        agent,
        provider,
        service,
        enabled=True,
        by=requester_id,
        access=body.access,
    )


@router.delete("/agents/{agent_name}/{service}/oauth-reuse", status_code=204)
async def stop_egress_account_reuse(
    request: Request,
    agent_name: str,
    service: str,
    requester_id: _EgressUser,
) -> None:
    """Stop Agent Keys using the service's connected account for this agent; the connection stays for its tools."""
    agent, _service, provider = await _account_provider(request, requester_id, agent_name, service, connecting=False)
    await asyncio.to_thread(_set_account_reuse, agent, provider, service, enabled=False, by=requester_id)


# Request log


_MAX_PERSONAL_LOG_ROWS = 200

_EgressLogUser = Annotated[str, Depends(_egress_user_accepting("agent_name", "limit"))]


@router.get("/logs", response_model=AuditLogsResponse)
def get_personal_logs(
    request: Request,
    requester_id: _EgressLogUser,
    agent_name: Annotated[str | None, Query()] = None,
    limit: Annotated[int, Query()] = _MAX_PERSONAL_LOG_ROWS,
) -> AuditLogsResponse:
    """Return recent brokered requests, newest first, optionally for one agent.

    The rows are filtered by the canonical requester, the identity the worker tokens carry, whatever else the query
    says, so no filter can show another user's rows, with one exception: `agent_name` naming a shared or unscoped
    agent the caller may manage, by the rule that gates its keys and services, returns every requester's rows that
    agent logged in its current scope. A personal agent, an unknown one, or one the caller may not use or manage
    answers exactly as without the exception. Returns 409 if the broker is not running.
    """
    audit = active_audit_log()
    if audit is None:
        raise HTTPException(409, "Egress broker is not running", headers=CONNECTIONS_HEADERS)
    snapshot = config_lifecycle.bind_current_request_snapshot(request)
    config = snapshot.runtime_config
    if config is None:
        raise HTTPException(503, "Egress logs are unavailable", headers=CONNECTIONS_HEADERS)
    requester = resolve_human_requester_alias(requester_id, config, snapshot.runtime_paths)
    log_requester: str | None = requester
    log_scope = None
    if agent_name and agent_name in config.agents:
        eligibility = _check_agent_eligibility(request, agent_name, requester, config, snapshot.runtime_paths)
        is_shared, can_manage = eligibility or (False, False)
        if is_shared and can_manage:
            # Rows the agent logged before it was shared were personal, so they stay with their requesters.
            log_requester, log_scope = None, egress_agent_scope(config, agent_name, snapshot.runtime_paths)
    records = audit.query(
        requester_id=log_requester,
        agent_name=agent_name or None,
        scope=log_scope,
        limit=max(1, min(limit, _MAX_PERSONAL_LOG_ROWS)),
    )
    return audit_logs_response(records)
