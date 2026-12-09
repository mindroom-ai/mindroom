"""Dashboard-only management of shared model sign-ins."""

from __future__ import annotations

import asyncio
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Request

from mindroom.api import config_lifecycle
from mindroom.api.auth import is_administrator, verify_user
from mindroom.api.auth_user import AuthUser  # noqa: TC001 - FastAPI resolves route annotations.
from mindroom.api.connection_agents import EmptyMutation  # noqa: TC001 - FastAPI resolves route annotations.
from mindroom.api.connections_model_accounts import ModelAccountEntry
from mindroom.providers.openai.codex_auth import (
    codex_login_status,
    is_shared_codex_model,
    resolve_shared_codex_home,
    uses_official_codex_endpoint,
)
from mindroom.providers.openai.codex_login import CODEX_LOGINS, CodexLoginChallenge, CodexLoginUnavailableError

__all__ = ["SHARED_MODEL_ACCOUNTS_PATH", "cancel", "connect", "disconnect", "model_accounts", "router"]

SHARED_MODEL_ACCOUNTS_PATH = "/api/model-accounts"
router = APIRouter(prefix=SHARED_MODEL_ACCOUNTS_PATH, tags=["credentials"])


class _SharedCodexAccount(ModelAccountEntry):
    active_source: Literal["dashboard", "host", "none"]
    host_fallback_connected: bool
    host_fallback_plan_type: str | None


def _snapshot(request: Request, user: Annotated[AuthUser, Depends(verify_user)]) -> config_lifecycle.ApiSnapshot:
    if request.query_params:
        raise HTTPException(400, "Connection target overrides are not accepted")
    snapshot = config_lifecycle.bind_current_request_snapshot(request)
    if user.matrix_user_id is not None and not is_administrator(user.matrix_user_id, snapshot):
        raise HTTPException(403, "Administrator access required.")
    return snapshot


_CurrentSnapshot = Annotated[config_lifecycle.ApiSnapshot, Depends(_snapshot)]


@router.get("")
async def model_accounts(snapshot: _CurrentSnapshot) -> dict[str, list[_SharedCodexAccount]]:
    """Report dashboard and host status without refreshing either login."""
    paths = snapshot.runtime_paths
    try:
        status, challenge = await CODEX_LOGINS.shared_snapshot(paths)
        host_home = resolve_shared_codex_home(paths, allow_dashboard=False).codex_home
        host = await asyncio.to_thread(codex_login_status, codex_home=host_home)
    except (OSError, ValueError):
        raise HTTPException(503, "Could not read shared Codex status.") from None
    models = snapshot.runtime_config.models if snapshot.runtime_config is not None else {}
    return {
        "accounts": [
            _SharedCodexAccount(
                models=[
                    name
                    for name, model in models.items()
                    if is_shared_codex_model(model)
                    and not ((model.extra_kwargs or {}).get("codex_home") or "").strip()
                    and uses_official_codex_endpoint(model.extra_kwargs or {})
                ],
                connected=status.signed_in,
                has_credentials=status.has_credentials,
                plan_type=status.plan_type,
                active_source="dashboard" if status.has_credentials else "host" if host.signed_in else "none",
                host_fallback_connected=host.signed_in,
                host_fallback_plan_type=host.plan_type,
                challenge=challenge,
            ),
        ],
    }


@router.post("/codex/connect")
async def connect(snapshot: _CurrentSnapshot, _body: EmptyMutation | None = None) -> CodexLoginChallenge:
    """Start or reuse shared device sign-in without changing the saved login yet."""
    try:
        return await CODEX_LOGINS.start_shared_login(snapshot.runtime_paths)
    except CodexLoginUnavailableError as error:
        raise HTTPException(503, str(error)) from None


@router.post("/codex/cancel", status_code=204)
async def cancel(snapshot: _CurrentSnapshot, _body: EmptyMutation | None = None) -> None:
    """Cancel a pending shared sign-in without disconnecting."""
    await CODEX_LOGINS.cancel_shared_login(snapshot.runtime_paths)


@router.post("/codex/disconnect", status_code=204)
async def disconnect(snapshot: _CurrentSnapshot, _body: EmptyMutation | None = None) -> None:
    """Remove only the dashboard-managed shared login."""
    try:
        await CODEX_LOGINS.disconnect_shared(snapshot.runtime_paths)
    except OSError:
        raise HTTPException(503, "Could not remove the shared Codex login.") from None
