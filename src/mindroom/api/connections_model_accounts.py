"""Connections portal endpoints for the signed-in user's Codex account."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field

from mindroom.api import config_lifecycle
from mindroom.api.auth import require_connections_user
from mindroom.api.connection_agents import CONNECTIONS_HEADERS, EmptyMutation, require_connections_same_origin
from mindroom.providers.login_notices import reset_disconnected_notice
from mindroom.providers.openai.codex_auth import codex_login_status, is_user_scoped_codex_model, user_codex_home
from mindroom.providers.openai.codex_login import CODEX_LOGINS, CodexLoginUnavailableError
from mindroom.requester_identity import canonical_human_requester_id

if TYPE_CHECKING:
    from mindroom.constants import RuntimePaths
    from mindroom.providers.openai.codex_login import CodexLoginChallenge

router = APIRouter(prefix="/api/connections/model-accounts", tags=["connections"])
_reset_codex_notice = partial(reset_disconnected_notice, provider="codex")


class ModelAccountChallenge(BaseModel):
    """A device sign-in challenge visible only to the authenticated account owner."""

    login_id: str
    verification_url: str
    user_code: str = Field(repr=False)
    expires_at: float
    status: Literal["pending", "completed", "failed", "expired", "canceled"]
    error: str | None


def _challenge(result: CodexLoginChallenge) -> ModelAccountChallenge:
    return ModelAccountChallenge(
        login_id=result.login_id,
        verification_url=result.verification_url,
        user_code=result.user_code,
        expires_at=result.expires_at,
        status=result.status,
        error=result.error,
    )


class ModelAccountEntry(BaseModel):
    """Configured models using this account and the owner's read-only login status."""

    provider: Literal["codex"] = "codex"
    display_name: str = "Codex (ChatGPT)"
    models: list[str]
    connected: bool
    plan_type: str | None
    cli_available: bool
    challenge: ModelAccountChallenge | None


class ModelAccountsResponse(BaseModel):
    """Model accounts the current configuration allows the portal user to connect."""

    accounts: list[ModelAccountEntry]


@dataclass(frozen=True, slots=True)
class _Owner:
    user_id: str
    paths: RuntimePaths
    models: list[str]


async def _owner(request: Request, response: Response) -> _Owner:
    response.headers.update(CONNECTIONS_HEADERS)
    try:
        auth_user = await require_connections_user(request)
    except HTTPException as error:
        headers = {**(error.headers or {}), **CONNECTIONS_HEADERS}
        raise HTTPException(error.status_code, error.detail, headers=headers) from None
    if request.query_params:
        raise HTTPException(400, "Connection target overrides are not accepted", headers=CONNECTIONS_HEADERS)
    snapshot = config_lifecycle.bind_current_request_snapshot(request)
    config, paths = snapshot.runtime_config, snapshot.runtime_paths
    if config is None:
        raise HTTPException(503, "Model accounts are not available yet", headers=CONNECTIONS_HEADERS)
    user_id = canonical_human_requester_id(auth_user.matrix_user_id, config, paths)
    if user_id is None:
        raise HTTPException(403, "Model accounts require a human requester", headers=CONNECTIONS_HEADERS)
    models = [model.display_name or name for name, model in config.models.items() if is_user_scoped_codex_model(model)]
    return _Owner(user_id, paths, models)


_CurrentOwner = Annotated[_Owner, Depends(_owner)]


@router.get("")
async def model_accounts(owner: _CurrentOwner) -> ModelAccountsResponse:
    """List accounts configured for per-user sign-in, without borrowing or refreshing the OAuth token."""
    if not owner.models:
        return ModelAccountsResponse(accounts=[])
    root = owner.paths.storage_root
    status = await asyncio.to_thread(codex_login_status, codex_home=user_codex_home(root, owner.user_id))
    active = CODEX_LOGINS.get_challenge(root, owner.user_id)
    return ModelAccountsResponse(
        accounts=[
            ModelAccountEntry(
                models=owner.models,
                connected=status.signed_in,
                plan_type=status.plan_type,
                cli_available=CODEX_LOGINS.cli_available(),
                challenge=_challenge(active) if active is not None else None,
            ),
        ],
    )


@router.post("/codex/connect")
async def connect(request: Request, owner: _CurrentOwner, _body: EmptyMutation | None = None) -> ModelAccountChallenge:
    """Start or reuse the owner's device sign-in, without changing their saved login yet."""
    require_connections_same_origin(request, owner.paths)
    if not owner.models:
        raise HTTPException(404, "No user-scoped Codex models are configured", headers=CONNECTIONS_HEADERS)
    try:
        result = await CODEX_LOGINS.start_login(
            owner.paths.storage_root,
            owner.user_id,
            on_credential_change=_reset_codex_notice,
        )
    except CodexLoginUnavailableError as error:
        raise HTTPException(503, str(error), headers=CONNECTIONS_HEADERS) from None
    return _challenge(result)


@router.post("/codex/cancel", status_code=204)
async def cancel(request: Request, owner: _CurrentOwner, _body: EmptyMutation | None = None) -> Response:
    """Cancel this user's in-flight login, leaving previously saved credentials alone."""
    require_connections_same_origin(request, owner.paths)
    await CODEX_LOGINS.cancel_login(owner.paths.storage_root, owner.user_id)
    return Response(status_code=204, headers=CONNECTIONS_HEADERS)


@router.post("/codex/disconnect", status_code=204)
async def disconnect(request: Request, owner: _CurrentOwner, _body: EmptyMutation | None = None) -> Response:
    """Forget the signed-in account and allow a new disconnected notice on the next eligible turn."""
    require_connections_same_origin(request, owner.paths)
    await CODEX_LOGINS.disconnect(owner.paths.storage_root, owner.user_id, on_credential_change=_reset_codex_notice)
    return Response(status_code=204, headers=CONNECTIONS_HEADERS)
