"""Connections portal endpoints for the signed-in user's Codex account."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field

from mindroom.api import config_lifecycle
from mindroom.api.app_state import app_state
from mindroom.api.connection_agents import CONNECTIONS_HEADERS, EmptyMutation
from mindroom.api.connections_api_session import require_connections_api_mutation, require_connections_api_user
from mindroom.config.models import valid_codex_connection
from mindroom.providers.openai.codex_login import CODEX_LOGINS, CodexLoginChallenge, CodexLoginUnavailableError
from mindroom.requester_identity import canonical_human_requester_id
from mindroom.usage.codex_connections import configured_codex_connections
from mindroom.usage.limit_store import PassiveWindow  # noqa: TC001 - FastAPI response model

if TYPE_CHECKING:
    from mindroom.api.auth_user import SignedMatrixUser
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths

__all__ = [
    "ModelAccountEntry",
    "ModelAccountUsage",
    "ModelAccountsResponse",
    "cancel",
    "connect",
    "disconnect",
    "model_account_usage",
    "model_accounts",
    "refresh",
    "router",
]

_CODEX_DISPLAY_NAME = "Codex (ChatGPT)"

router = APIRouter(prefix="/api/connections/model-accounts", tags=["connections"])


class ModelAccountEntry(BaseModel):
    """Configured models using this account and the owner's read-only login status."""

    provider: Literal["codex"] = "codex"
    display_name: str = _CODEX_DISPLAY_NAME
    models: list[str]
    connected: bool
    has_credentials: bool
    plan_type: str | None
    challenge: CodexLoginChallenge | None
    connection: str | None = Field(default=None, exclude_if=lambda value: value is None)


@dataclass(frozen=True, slots=True)
class _AllowanceWindow:
    label: str
    remaining_percent: float
    resets_at: str | None


@dataclass(frozen=True, slots=True)
class _Allowance:
    windows: tuple[_AllowanceWindow, ...]
    limits_observed_at: str | None
    stale: bool


class _PersonalModelAccount(ModelAccountEntry):
    allowance: _Allowance | None = Field(default=None, exclude_if=lambda value: value is None)


class _RefreshRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    force: bool = Field(default=False, strict=True)


class ModelAccountsResponse(BaseModel):
    """Model accounts the portal user can connect or has already connected or started connecting."""

    accounts: list[_PersonalModelAccount]


@dataclass(frozen=True, slots=True)
class _Owner:
    user_id: str
    authenticated_id: str
    paths: RuntimePaths
    config: Config


@dataclass(frozen=True, slots=True)
class ModelAccountUsage:
    """The portal's existing, narrow usage projection."""

    connection: str | None
    reported_tokens_7d: int | None
    windows: tuple[PassiveWindow, ...]
    limits_observed_at: str | None
    incomplete: bool
    stale: bool


async def _portal_user(request: Request) -> SignedMatrixUser:
    try:
        return await require_connections_api_user(request)
    except HTTPException as error:
        headers = {**(error.headers or {}), **CONNECTIONS_HEADERS}
        raise HTTPException(error.status_code, error.detail, headers=headers) from None


async def _owner(request: Request, response: Response) -> _Owner:
    response.headers.update(CONNECTIONS_HEADERS)
    auth_user = await _portal_user(request)
    if request.query_params:
        raise HTTPException(400, "Connection target overrides are not accepted", headers=CONNECTIONS_HEADERS)
    snapshot = config_lifecycle.bind_current_request_snapshot(request)
    config, paths = snapshot.runtime_config, snapshot.runtime_paths
    if config is None:
        raise HTTPException(503, "Model accounts are not available yet", headers=CONNECTIONS_HEADERS)
    user_id = canonical_human_requester_id(auth_user.matrix_user_id, config, paths)
    if user_id is None:
        raise HTTPException(403, "Model accounts require a human requester", headers=CONNECTIONS_HEADERS)
    return _Owner(user_id, auth_user.matrix_user_id, paths, config)


_CurrentOwner = Annotated[_Owner, Depends(_owner)]


async def _personal_account(owner: _Owner, connection: str | None, models: list[str]) -> _PersonalModelAccount | None:
    status, challenge = await CODEX_LOGINS.snapshot(owner.paths, owner.user_id, connection)
    if not (models or status.has_credentials or challenge is not None):
        return None
    return _PersonalModelAccount(
        models=models,
        display_name=_CODEX_DISPLAY_NAME if connection is None else f"{_CODEX_DISPLAY_NAME} · {connection}",
        connected=status.signed_in,
        has_credentials=status.has_credentials,
        plan_type=status.plan_type,
        challenge=challenge,
        connection=connection,
    )


async def _read_allowances(request: Request, owner: _Owner, entries: list[_PersonalModelAccount]) -> None:
    reader = app_state(request.app).codex_usage
    if reader is None:
        return
    slots = [entry.connection for entry in entries if entry.models and entry.connected]
    quotas = await reader.read_quotas(owner.paths, owner.user_id, slots, checkpoint=False)
    for entry in entries:
        if (quota := quotas.get(entry.connection)) is not None:
            entry.allowance = _Allowance(
                tuple(_AllowanceWindow(w.label, w.remaining_percent, w.resets_at) for w in quota.windows),
                quota.limits_observed_at,
                quota.stale,
            )


@router.get("")
async def model_accounts(request: Request, owner: _CurrentOwner) -> ModelAccountsResponse:
    """List configured and existing personal slots without borrowing or refreshing OAuth tokens."""
    models = configured_codex_connections(owner.config)
    known = await CODEX_LOGINS.known_connections(owner.paths, owner.user_id)
    named = sorted(slot for slot in models.keys() | known if slot is not None)
    entries = [
        entry
        for connection in (None, *named)
        if (entry := await _personal_account(owner, connection, models.get(connection, []))) is not None
    ]
    await _read_allowances(request, owner, entries)
    await _revalidate_owner(request, owner)
    return ModelAccountsResponse(accounts=entries)


def _owner_is_current(request: Request, owner: _Owner, authenticated_id: str) -> bool:
    current = config_lifecycle.require_api_state(request.app).snapshot
    return (
        current.runtime_paths == owner.paths
        and current.runtime_config is owner.config
        and canonical_human_requester_id(authenticated_id, owner.config, owner.paths) == owner.user_id
    )


async def _revalidate_owner(request: Request, owner: _Owner) -> None:
    auth_user = await _portal_user(request)
    if not _owner_is_current(request, owner, auth_user.matrix_user_id):
        raise HTTPException(409, "Codex account configuration changed", headers=CONNECTIONS_HEADERS)


@router.get("/codex/usage")
async def model_account_usage(request: Request, owner: _CurrentOwner) -> list[ModelAccountUsage]:
    """List private consumption for configured slots without probing the provider."""
    reader = app_state(request.app).codex_usage
    if reader is None:
        raise HTTPException(503, "Codex usage is unavailable", headers=CONNECTIONS_HEADERS)
    report = await reader.read(owner.config, owner.paths, owner.user_id, portal=True)
    await _revalidate_owner(request, owner)
    if report.pending:
        raise HTTPException(503, "Codex usage is busy", headers=CONNECTIONS_HEADERS)
    return [
        ModelAccountUsage(
            row.connection,
            row.spend.total.tokens,
            row.quota.windows,
            row.quota.limits_observed_at,
            report.incomplete,
            row.quota.stale,
        )
        for row in report.accounts
    ]


def _configured(request: Request, owner: _Owner, connection: str | None) -> bool:
    snapshot = config_lifecycle.require_api_state(request.app).snapshot
    config = snapshot.runtime_config
    return (
        snapshot.runtime_paths == owner.paths
        and config is not None
        and canonical_human_requester_id(owner.authenticated_id, config, owner.paths) == owner.user_id
        and connection in configured_codex_connections(config)
    )


def _check_slot(request: Request, connection: str | None) -> None:
    require_connections_api_mutation(request)
    if connection is not None and not valid_codex_connection(connection):
        raise HTTPException(404, "Unknown Codex connection", headers=CONNECTIONS_HEADERS)


@router.post("/codex/refresh", response_model=_PersonalModelAccount)
@router.post("/codex/{connection}/refresh", response_model=_PersonalModelAccount)
async def refresh(
    request: Request,
    owner: _CurrentOwner,
    body: _RefreshRequest,
    connection: str | None = None,
) -> _PersonalModelAccount | Response:
    """Refresh the slot's display allowance when eligible, then return its current status."""
    _check_slot(request, connection)
    models = configured_codex_connections(owner.config).get(connection, [])
    entry = await _personal_account(owner, connection, models)
    reader = app_state(request.app).codex_usage
    if reader is not None and entry is not None and entry.models and entry.connected:
        await _revalidate_owner(request, owner)
        await reader.probe_quota(
            owner.config,
            owner.paths,
            owner.user_id,
            connection,
            can_probe=partial(_owner_is_current, request, owner, owner.authenticated_id),
            force=body.force,
        )
        entry = await _personal_account(owner, connection, models)
    if entry is not None:
        await _read_allowances(request, owner, [entry])
    await _revalidate_owner(request, owner)
    if entry is None:
        return Response(status_code=204, headers=CONNECTIONS_HEADERS)
    return entry


@router.post("/codex/connect")
@router.post("/codex/{connection}/connect")
async def connect(
    request: Request,
    owner: _CurrentOwner,
    _body: EmptyMutation | None = None,
    connection: str | None = None,
) -> CodexLoginChallenge:
    """Start or reuse the owner's device sign-in, without changing their saved login yet."""
    _check_slot(request, connection)
    can_publish = partial(_configured, request, owner, connection)
    if not can_publish():
        raise HTTPException(404, "No user-scoped Codex models are configured", headers=CONNECTIONS_HEADERS)
    try:
        return await CODEX_LOGINS.start_login(
            owner.paths,
            owner.user_id,
            connection,
            can_publish=can_publish if connection is not None else None,
        )
    except CodexLoginUnavailableError as error:
        raise HTTPException(503, str(error), headers=CONNECTIONS_HEADERS) from None


@router.post("/codex/cancel", status_code=204)
@router.post("/codex/{connection}/cancel", status_code=204)
async def cancel(
    request: Request,
    owner: _CurrentOwner,
    _body: EmptyMutation | None = None,
    connection: str | None = None,
) -> Response:
    """Cancel this user's in-flight login, leaving previously saved credentials alone."""
    _check_slot(request, connection)
    await CODEX_LOGINS.cancel_login(owner.paths, owner.user_id, connection)
    return Response(status_code=204, headers=CONNECTIONS_HEADERS)


@router.post("/codex/disconnect", status_code=204)
@router.post("/codex/{connection}/disconnect", status_code=204)
async def disconnect(
    request: Request,
    owner: _CurrentOwner,
    _body: EmptyMutation | None = None,
    connection: str | None = None,
) -> Response:
    """Forget the signed-in account and allow a new disconnected notice on the next eligible turn."""
    _check_slot(request, connection)
    try:
        await CODEX_LOGINS.disconnect(owner.paths, owner.user_id, connection)
    except OSError:
        raise HTTPException(503, "Could not disconnect Codex.", headers=CONNECTIONS_HEADERS) from None
    return Response(status_code=204, headers=CONNECTIONS_HEADERS)
