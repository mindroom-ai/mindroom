"""Exercise the client API at the boundary where the Matrix carrier hands it an authenticated scope."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastapi.testclient import TestClient

from mindroom.matrix.authenticated_user import AUTHENTICATED_USER_SCOPE_KEY, AuthenticatedMatrixUser

if TYPE_CHECKING:
    from starlette.types import ASGIApp, Receive, Scope, Send


def matrix_identity(user_id: str) -> AuthenticatedMatrixUser:
    """Represent the user and device the carrier verified."""
    return AuthenticatedMatrixUser(user_id, "DEVICE", "curve25519")


def matrix_http_client(app: ASGIApp, identity: object) -> TestClient:
    """Build a client supplying the same scope entry as the carrier, or a forgery under test."""

    async def scoped(scope: Scope, receive: Receive, send: Send) -> None:
        scope[AUTHENTICATED_USER_SCOPE_KEY] = identity
        await app(scope, receive, send)

    return TestClient(scoped)
