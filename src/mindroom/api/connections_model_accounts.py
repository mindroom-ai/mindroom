"""Connections portal endpoints for the signed-in user's Codex account."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel

from mindroom.api import config_lifecycle
from mindroom.api.auth import require_connections_user
from mindroom.api.connection_agents import CONNECTIONS_HEADERS, EmptyMutation, require_connections_same_origin
from mindroom.providers.openai.codex_auth import is_user_scoped_codex_model
from mindroom.providers.openai.codex_login import CODEX_LOGINS, CodexLoginChallenge, CodexLoginUnavailableError
from mindroom.requester_identity import canonical_human_requester_id

if TYPE_CHECKING:
    from mindroom.constants import RuntimePaths

__all__ = ["ModelAccountEntry", "ModelAccountsResponse", "cancel", "connect", "disconnect", "model_accounts", "router"]

router = APIRouter(prefix="/api/connections/model-accounts", tags=["connections"])


class ModelAccountEntry(BaseModel):
    """Configured models using this account and the owner's read-only login status."""

    provider: Literal["codex"] = "codex"
    display_name: str = "Codex (ChatGPT)"
    models: list[str]
    connected: bool
    has_credentials: bool
    plan_type: str | None
    challenge: CodexLoginChallenge | None


class ModelAccountsResponse(BaseModel):
    """Model accounts the portal user can connect or has already connected or started connecting."""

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
    """List configured and existing model accounts without borrowing or refreshing their OAuth tokens."""
    status, challenge = await CODEX_LOGINS.snapshot(owner.paths, owner.user_id)
    if not owner.models and not status.has_credentials and challenge is None:
        return ModelAccountsResponse(accounts=[])
    return ModelAccountsResponse(
        accounts=[
            ModelAccountEntry(
                models=owner.models,
                connected=status.signed_in,
                has_credentials=status.has_credentials,
                plan_type=status.plan_type,
                challenge=challenge,
            ),
        ],
    )


@router.post("/codex/connect")
async def connect(request: Request, owner: _CurrentOwner, _body: EmptyMutation | None = None) -> CodexLoginChallenge:
    """Start or reuse the owner's device sign-in, without changing their saved login yet."""
    require_connections_same_origin(request, owner.paths)
    if not owner.models:
        raise HTTPException(404, "No user-scoped Codex models are configured", headers=CONNECTIONS_HEADERS)
    try:
        return await CODEX_LOGINS.start_login(owner.paths, owner.user_id)
    except CodexLoginUnavailableError as error:
        raise HTTPException(503, str(error), headers=CONNECTIONS_HEADERS) from None


@router.post("/codex/cancel", status_code=204)
async def cancel(request: Request, owner: _CurrentOwner, _body: EmptyMutation | None = None) -> Response:
    """Cancel this user's in-flight login, leaving previously saved credentials alone."""
    require_connections_same_origin(request, owner.paths)
    await CODEX_LOGINS.cancel_login(owner.paths, owner.user_id)
    return Response(status_code=204, headers=CONNECTIONS_HEADERS)


@router.post("/codex/disconnect", status_code=204)
async def disconnect(request: Request, owner: _CurrentOwner, _body: EmptyMutation | None = None) -> Response:
    """Forget the signed-in account and allow a new disconnected notice on the next eligible turn."""
    require_connections_same_origin(request, owner.paths)
    try:
        await CODEX_LOGINS.disconnect(owner.paths, owner.user_id)
    except OSError:
        raise HTTPException(503, "Could not disconnect Codex.", headers=CONNECTIONS_HEADERS) from None
    return Response(status_code=204, headers=CONNECTIONS_HEADERS)
