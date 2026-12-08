"""Carry the authenticated Matrix identity into the internal ASGI scope."""

from dataclasses import dataclass
from typing import Literal

__all__ = ["AUTHENTICATED_USER_SCOPE_KEY", "AuthenticatedMatrixUser"]

AUTHENTICATED_USER_SCOPE_KEY = "mindroom.authenticated_user"


@dataclass(frozen=True, slots=True)
class AuthenticatedMatrixUser:
    """Internal identity supplied by authenticated Matrix Olm ingress, never by HTTP headers."""

    user_id: str
    device_id: str
    curve25519_key: str
    transport: Literal["matrix_olm"] = "matrix_olm"
