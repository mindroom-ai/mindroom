"""Egress broker admin API routes."""

from __future__ import annotations

import asyncio
import functools
from dataclasses import asdict
from typing import TYPE_CHECKING, Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel

from mindroom.api import config_lifecycle, oauth
from mindroom.api.config_lifecycle import snapshot_oauth_providers
from mindroom.api.credentials_target import (
    resolve_request_credentials_target,
    resolve_requester_credentials_target,
    worker_target_for_credentials_target,
)
from mindroom.api.dashboard_credential_scope import build_dashboard_execution_identity
from mindroom.api.egress_status import (
    AuditLogsResponse,
    EgressSourceStatus,
    GitHubAppRepositories,
    OAuthReuseRequest,
    PresetsResponse,
    PutSecretRequest,
    audit_logs_response,
    effective_services,
    egress_oauth_status,
    egress_service_status,
    github_app_repositories,
    key_refusal,
    load_concurrently,
    oauth_provider_of_service,
    presets_response,
    require_access_offered,
    require_egress_broker_enabled,
)
from mindroom.egress_broker.agent_scope import egress_agent_scope
from mindroom.egress_broker.env import personal_page_served
from mindroom.egress_broker.oauth_reuse import set_oauth_reuse
from mindroom.egress_broker.oauth_source import broker_credential_context
from mindroom.egress_broker.rule_summaries import EgressRuleSummary, rule_summaries
from mindroom.egress_broker.secrets import PERSONAL_WORKER_SCOPES, delete_secret, save_secret
from mindroom.egress_broker.service import active_audit_log, active_ca_pem
from mindroom.egress_broker.user_services import ServiceSource, service_source

if TYPE_CHECKING:
    from mindroom.api.credentials_target import RequestCredentialsTarget
    from mindroom.config.egress_broker import EgressService
    from mindroom.egress_broker.secrets import OAuthAccess
    from mindroom.oauth.providers import OAuthProvider
    from mindroom.tool_system.worker_routing import ResolvedWorkerTarget

__all__ = [
    "ServicesResponse",
    "allow_service_account_reuse",
    "connect_service_account",
    "delete_service_secret",
    "disconnect_service_account",
    "get_ca_pem",
    "get_logs",
    "get_presets",
    "get_services",
    "put_service_secret",
    "router",
    "stop_service_account_reuse",
]

router = APIRouter(
    prefix="/api/egress-broker",
    tags=["egress-broker"],
    dependencies=[Depends(require_egress_broker_enabled)],
)


class _ServiceStatus(EgressSourceStatus):
    """Status of one egress service.

    `source` is `config` for the administrator's services and `user` for services the selected scope defines for
    itself, which the panel shows read-only: they are edited on the personal egress page. `restrict_only` marks a
    service that only limits the paths of the other services on its hosts and never has a key or account.
    `read_only_supported` says whether its account can be allowed read-only. `admin_key` marks a service whose one key
    serves every scope, which this panel sets whichever scope is selected, and `agents` lists the agents the service
    serves (null for every agent); the panel lists it for the other agents too. `github_app_repositories` maps each
    repository a `github_app` service's App covers to its access (null for any other service), which config.yaml sets.
    """

    name: str
    display_name: str | None
    description: str
    source: ServiceSource
    rules: list[EgressRuleSummary]
    restrict_only: bool
    read_only_supported: bool
    admin_key: bool
    agents: list[str] | None
    github_app_repositories: GitHubAppRepositories | None


class ServicesResponse(BaseModel):
    """List of egress services with their status, and the agents whose keys the panel sets.

    `shared_agents` names the shared agents that reach the broker, in config order, each with keys of its own.
    `has_unscoped_agents` says whether an agent without a worker scope reaches it; all of those share the global keys.
    Agents whose keys belong to each requester (`user`, `user_agent`, and private agents) are never named: their
    users set keys on the personal egress page. `has_personal_agents` says whether one of them reaches the broker,
    and `personal_page_served` whether this deployment serves that page. All four fields are the same whichever scope
    is selected.
    """

    services: list[_ServiceStatus]
    shared_agents: list[str]
    has_unscoped_agents: bool
    has_personal_agents: bool
    personal_page_served: bool


async def _load_service_statuses_for_target(
    request: Request,
    target: RequestCredentialsTarget,
) -> list[_ServiceStatus]:
    """Build service status list for one target."""
    config = config_lifecycle.last_good_runtime_config(request)
    if config is None:
        return []

    worker_target = worker_target_for_credentials_target(target)

    scope_services = await asyncio.to_thread(effective_services, config, target.base_manager, worker_target)

    async def load_status(name: str, service_config: EgressService) -> _ServiceStatus:
        oauth_part = await egress_oauth_status(
            request,
            name,
            service_config,
            worker_target,
            config=config,
            runtime_paths=target.runtime_paths,
            manager=target.base_manager,
            can_manage=True,
            connection_status=lambda provider: oauth.connection_status(
                request,
                oauth.dashboard_oauth_context(request, provider.id, agent_name=target.agent_name),
                refresh=False,
                offer_client_setup=True,
            ),
            reuse_target=lambda provider: _oauth_reuse_target(request, target, worker_target, provider),
        )
        sources = await egress_service_status(target.base_manager, worker_target, service_config, name, oauth_part)
        return _ServiceStatus(
            name=name,
            display_name=service_config.display_name,
            description=service_config.description,
            source=service_source(config.egress_broker, name),
            rules=rule_summaries(service_config),
            restrict_only=service_config.restrict_only,
            read_only_supported=service_config.read_only is not None,
            admin_key=service_config.admin_key,
            agents=service_config.agents,
            github_app_repositories=github_app_repositories(service_config),
            **asdict(sources),
        )

    # Like the personal listing, the services load concurrently so the panel does not wait for each hop in turn.
    return await load_concurrently(
        (functools.partial(load_status, name, service) for name, service in scope_services.items()),
        limited=True,
    )


def _resolve_scope_and_service(
    request: Request,
    name: str,
    agent_name: str | None,
) -> tuple[RequestCredentialsTarget, ResolvedWorkerTarget | None, EgressService]:
    """Resolve the selected scope and the service, which must be one it uses: a config service or its own."""
    config = config_lifecycle.last_good_runtime_config(request)
    if config is None:
        raise HTTPException(status_code=404, detail=f"Service '{name}' is not configured")
    target = resolve_request_credentials_target(request, agent_name=agent_name)
    worker_target = worker_target_for_credentials_target(target)
    service = effective_services(config, target.base_manager, worker_target).get(name)
    if service is None:
        raise HTTPException(status_code=404, detail=f"Service '{name}' is not configured")
    return target, worker_target, service


def _config_service_provider(
    request: Request,
    name: str,
    agent_name: str | None,
    *,
    connecting: bool,
) -> tuple[RequestCredentialsTarget, ResolvedWorkerTarget | None, OAuthProvider]:
    """Return the selected scope, its worker target, and the OAuth provider of a config service for the account routes.

    A service the config does not define is a 404; `oauth_provider_of_service` judges the rest for the scope's worker
    target, the one the status listing uses for the same service.
    """
    target = resolve_request_credentials_target(request, agent_name=agent_name)
    worker_target = worker_target_for_credentials_target(target)
    config = config_lifecycle.last_good_runtime_config(request)
    service = config.egress_broker.services.get(name) if config is not None else None
    if service is None:
        raise HTTPException(404, "Service is not configured")
    provider = oauth_provider_of_service(request, name, service, worker_target, connecting=connecting)
    return target, worker_target, provider


def _oauth_reuse_target(
    request: Request,
    target: RequestCredentialsTarget,
    worker_target: ResolvedWorkerTarget | None,
    provider: OAuthProvider,
) -> ResolvedWorkerTarget | None:
    """Return the target whose connection the panel shows for the selected scope, where its opt-in lives.

    A requester-scoped connection (GitHub, built-in Atlassian) is the dashboard user's own whatever scope is selected, as the
    OAuth routes resolve it; any other is the scope's own.
    """
    if not provider.requester_scoped_credentials:
        return worker_target
    requester = resolve_requester_credentials_target(
        request,
        agent_name=target.agent_name,
        service_names=(provider.credential_service,),
    )
    return worker_target_for_credentials_target(requester)


async def _set_service_account_reuse(
    request: Request,
    name: str,
    agent_name: str | None,
    *,
    enabled: bool,
    access: OAuthAccess = "read_write",
) -> None:
    """Allow or stop Agent Keys using a config service's account for the selected scope, as the broker reads it.

    Allowing takes `access`, which a service must offer (`require_access_offered`).
    """
    target, worker_target, provider = _config_service_provider(request, name, agent_name, connecting=False)
    config = config_lifecycle.last_good_runtime_config(request)
    assert config is not None  # `_config_service_provider` found the service in it.
    if enabled:
        require_access_offered(config.egress_broker.services[name], access)
    reuse_target = _oauth_reuse_target(request, target, worker_target, provider)
    identity = build_dashboard_execution_identity(
        request,
        target.agent_name or "dashboard",
        config=config,
        runtime_paths=target.runtime_paths,
    )
    context = broker_credential_context(provider, config, target.runtime_paths, target.base_manager, reuse_target)
    await asyncio.to_thread(
        set_oauth_reuse,
        context,
        name,
        provider.id,
        enabled=enabled,
        by=identity.requester_id,
        access=access,
    )


@router.get("/services", response_model=ServicesResponse)
async def get_services(
    request: Request,
    agent_name: Annotated[str | None, Query()] = None,
) -> ServicesResponse:
    """List egress services with their configured status.

    Returns configured status and last-updated time, never secret values.
    """
    target = resolve_request_credentials_target(request, agent_name=agent_name)

    services = await _load_service_statuses_for_target(request, target)
    config = config_lifecycle.last_good_runtime_config(request)
    scopes = (
        {name: egress_agent_scope(config, name, target.runtime_paths) for name in config.agents}
        if config is not None
        else {}
    )
    return ServicesResponse(
        services=services,
        shared_agents=[name for name, scope in scopes.items() if scope == "shared"],
        has_unscoped_agents="unscoped" in scopes.values(),
        has_personal_agents=any(scope in PERSONAL_WORKER_SCOPES for scope in scopes.values()),
        personal_page_served=personal_page_served(target.runtime_paths),
    )


@router.get("/presets", response_model=PresetsResponse)
def get_presets(request: Request) -> PresetsResponse:
    """List the built-in service presets with the rules, login, and placeholders each one sets, and the providers."""
    return presets_response(snapshot_oauth_providers(config_lifecycle.bind_current_request_snapshot(request)))


@router.put("/services/{name}/secret", status_code=204)
def put_service_secret(
    request: Request,
    name: str,
    body: PutSecretRequest,
    agent_name: Annotated[str | None, Query()] = None,
) -> None:
    """Set an egress service secret: the selected scope's, or an `admin_key` service's one key whatever the scope.

    Raises 404 if the service is neither configured nor one of the selected scope's own services, 422 if the
    secret is invalid or the service takes no key (`key_refusal`).
    """
    target, worker_target, service = _resolve_scope_and_service(request, name, agent_name)
    if (refusal := key_refusal(service)) is not None:
        raise HTTPException(status_code=422, detail=refusal)

    try:
        save_secret(target.base_manager, worker_target, name, body.secret, admin_key=service.admin_key)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.delete("/services/{name}/secret", status_code=204)
def delete_service_secret(
    request: Request,
    name: str,
    agent_name: Annotated[str | None, Query()] = None,
) -> None:
    """Delete an egress service secret: the selected scope's, or an `admin_key` service's one key whatever the scope."""
    target, worker_target, service = _resolve_scope_and_service(request, name, agent_name)
    delete_secret(target.base_manager, worker_target, name, admin_key=service.admin_key)


@router.post("/services/{name}/connect")
async def connect_service_account(
    request: Request,
    name: str,
    agent_name: Annotated[str | None, Query()] = None,
) -> oauth.OAuthConnectResponse:
    """Start the OAuth flow of a service's provider for the selected scope.

    Raises 404 if the service is not configured or has no usable OAuth provider, 409 if a service account
    replaces personal accounts for that provider or the scope's sandbox is shared by several requesters, where the
    broker never uses a requester's own account unless the service opts in.
    """
    *_scope, provider = _config_service_provider(request, name, agent_name, connecting=True)
    return await oauth.start_connect(request, provider.id, agent_name=agent_name, egress_flow=True)


@router.post("/services/{name}/disconnect")
async def disconnect_service_account(
    request: Request,
    name: str,
    agent_name: Annotated[str | None, Query()] = None,
) -> dict[str, str]:
    """Reset the OAuth connection of a service's provider for the selected scope; its opt-in stays.

    Raises 404 like the connect route, and 409 where the scope's sandbox is shared by several requesters.
    """
    *_scope, provider = _config_service_provider(request, name, agent_name, connecting=False)
    return await oauth.reset_connection(request, provider.id, agent_name=agent_name)


@router.put("/services/{name}/oauth-reuse", status_code=204)
async def allow_service_account_reuse(
    request: Request,
    name: str,
    body: OAuthReuseRequest,
    agent_name: Annotated[str | None, Query()] = None,
) -> None:
    """Let Agent Keys use a config service's connected account for the selected scope, at the body's `access`.

    The body must confirm that the agent's shell then act as the account without approval prompts (422
    without it). Raises 404 and 409 like the disconnect route, and 409 for `read` on a service that does not offer
    it. Allowing it again changes the level. A requester-scoped account is the dashboard user's own.
    """
    await _set_service_account_reuse(request, name, agent_name, enabled=True, access=body.access)


@router.delete("/services/{name}/oauth-reuse", status_code=204)
async def stop_service_account_reuse(
    request: Request,
    name: str,
    agent_name: Annotated[str | None, Query()] = None,
) -> None:
    """Stop Agent Keys using a config service's connected account for the selected scope; the connection stays."""
    await _set_service_account_reuse(request, name, agent_name, enabled=False)


@router.get("/logs", response_model=AuditLogsResponse)
def get_logs(
    agent_name: Annotated[str | None, Query()] = None,
    requester: Annotated[str | None, Query()] = None,
    host: Annotated[str | None, Query()] = None,
    service: Annotated[str | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=1000)] = 200,
) -> AuditLogsResponse:
    """Query egress broker request audit logs.

    Every row carries `requester_id`, the requester the worker token named, and `requester` matches it exactly.
    Returns 409 if the broker is not running.
    """
    audit = active_audit_log()
    if audit is None:
        raise HTTPException(status_code=409, detail="Egress broker is not running")

    records = audit.query(
        agent_name=agent_name,
        requester_id=requester,
        host=host,
        service=service,
        limit=limit,
    )

    return audit_logs_response(records)


@router.get("/ca.pem", response_class=PlainTextResponse)
def get_ca_pem() -> str:
    """Download the broker's root CA certificate in PEM format.

    Returns 409 if the broker is not running.
    """
    ca_pem = active_ca_pem()
    if ca_pem is None:
        raise HTTPException(status_code=409, detail="Egress broker is not running")
    return ca_pem
