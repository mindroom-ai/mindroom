"""Dashboard-only management of shared model sign-ins."""

from __future__ import annotations

import asyncio
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Request

from mindroom.api import config_lifecycle
from mindroom.api.auth import is_administrator, verify_user
from mindroom.api.auth_user import AuthUser
from mindroom.api.connection_agents import (
    CONNECTIONS_HEADERS,
    EmptyMutation,
)
from mindroom.api.connections_model_accounts import ModelAccountEntry
from mindroom.providers.openai.codex_auth import (
    CodexLoginStatus,
    codex_login_status,
    resolve_shared_codex_home,
    uses_dashboard_shared_codex,
)
from mindroom.providers.openai.codex_login import CODEX_LOGINS, CodexLoginChallenge, CodexLoginUnavailableError

__all__ = [
    "SHARED_MODEL_ACCOUNTS_PATH",
    "SHARED_MODEL_ACCOUNTS_RESPONSE_HEADERS",
    "cancel",
    "connect",
    "disconnect",
    "model_accounts",
    "router",
]

SHARED_MODEL_ACCOUNTS_PATH = "/api/model-accounts"
SHARED_MODEL_ACCOUNTS_RESPONSE_HEADERS = tuple(
    (key.lower().encode("ascii"), value.encode("ascii")) for key, value in CONNECTIONS_HEADERS.items()
)
router = APIRouter(prefix=SHARED_MODEL_ACCOUNTS_PATH, tags=["credentials"])


class _SharedCodexAccount(ModelAccountEntry):
    active_source: Literal["dashboard", "host", "none"]
    host_fallback_connected: bool
    host_fallback_plan_type: str | None


_DashboardUser = Annotated[AuthUser, Depends(verify_user)]


def _snapshot(request: Request, user: _DashboardUser) -> config_lifecycle.ApiSnapshot:
    if request.query_params:
        raise HTTPException(400, "Connection target overrides are not accepted")
    snapshot = config_lifecycle.bind_current_request_snapshot(request)
    # A gateway-authenticated email-only operator can use the dashboard when verify_user allows it.
    # With MINDROOM_CONNECTIONS_AGENT, verify_user already requires a mapped administrator for trusted upstream auth.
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
    except (OSError, ValueError):
        raise HTTPException(503, "Could not read shared Codex status.") from None
    try:
        host_home = resolve_shared_codex_home(paths, allow_dashboard=False).codex_home
        host = await asyncio.to_thread(codex_login_status, codex_home=host_home)
    except (OSError, ValueError, RuntimeError):
        host = CodexLoginStatus(signed_in=False)
    models = snapshot.runtime_config.models if snapshot.runtime_config is not None else {}
    account = _SharedCodexAccount(
        models=[model.display_name or name for name, model in models.items() if uses_dashboard_shared_codex(model)],
        connected=status.signed_in,
        has_credentials=status.has_credentials,
        plan_type=status.plan_type,
        active_source="dashboard" if status.has_credentials else "host" if host.signed_in else "none",
        host_fallback_connected=host.signed_in,
        host_fallback_plan_type=host.plan_type,
        challenge=challenge,
    )
    return {"accounts": [account]}


@router.post("/codex/connect")
async def connect(
    request: Request,
    user: _DashboardUser,
    snapshot: _CurrentSnapshot,
    _body: EmptyMutation | None = None,
) -> CodexLoginChallenge:
    """Start or reuse shared device sign-in without changing the saved login yet."""
    state = config_lifecycle.require_api_state(request.app)
    uid = user.matrix_user_id

    try:
        return await CODEX_LOGINS.start_shared_login(
            snapshot.runtime_paths,
            can_publish=None if uid is None else lambda: is_administrator(uid, state.snapshot),
        )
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
