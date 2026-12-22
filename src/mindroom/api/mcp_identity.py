"""Verified browser ownership shared by gateway selection, consent and client controls."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastapi import HTTPException

from mindroom.api.auth import trusted_upstream_email_to_matrix_user_id
from mindroom.api.auth_user import AuthSource
from mindroom.api.config_lifecycle import rebind_current_request_snapshot
from mindroom.mcp_gateway.accounts import GatewayAccounts
from mindroom.mcp_gateway.types import GatewayOwner
from mindroom.requester_identity import resolve_human_requester_alias

if TYPE_CHECKING:
    from starlette.requests import Request

    from mindroom.api.auth_user import SignedMatrixUser
    from mindroom.mcp_gateway.oauth import GatewayOAuthProvider

__all__ = ["resolve_gateway_browser_owner", "resolve_gateway_connections_owner"]


class _GatewayAccountRequiredError(HTTPException):
    """A signed browser user does not have an active provisioned MCP account."""

    def __init__(self) -> None:
        super().__init__(403, "An active provisioned account is required")


async def resolve_gateway_browser_owner(
    request: Request,
    user: SignedMatrixUser,
    provider: GatewayOAuthProvider,
) -> GatewayOwner:
    """Bind signed login to its current provisioned account without requiring agent access."""
    account_id = None
    if provider.accounts_required:
        accounts = GatewayAccounts(provider.store)
        if user.email is not None:
            account_id = await accounts.resolve_active(user.email)
        elif user.source in {AuthSource.MATRIX_OPENID, AuthSource.CONNECTIONS_BEARER} and (
            email_to_matrix_user_id := trusted_upstream_email_to_matrix_user_id(request)
        ):
            # A portal opened from Chat proves only its Matrix user, so its account is the one whose email a signed
            # upstream login would map to that user.
            account_id = await accounts.resolve_active_for_matrix_user(user.matrix_user_id, email_to_matrix_user_id)
        if account_id is None:
            raise _GatewayAccountRequiredError
    snapshot = rebind_current_request_snapshot(request)
    if snapshot.runtime_config is None:
        raise HTTPException(503, "Client connections are unavailable")
    authenticated_user_id = user.matrix_user_id
    requester_id = resolve_human_requester_alias(authenticated_user_id, snapshot.runtime_config, snapshot.runtime_paths)
    return GatewayOwner(authenticated_user_id, requester_id, account_id)


async def resolve_gateway_connections_owner(
    request: Request,
    user: SignedMatrixUser,
    provider: GatewayOAuthProvider,
) -> GatewayOwner | None:
    """Return None only for Connections reads without an active provisioned account."""
    try:
        return await resolve_gateway_browser_owner(request, user, provider)
    except _GatewayAccountRequiredError:
        if request.method not in {"GET", "HEAD"}:
            raise
        return None
