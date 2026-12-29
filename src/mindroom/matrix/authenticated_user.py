"""Carry the authenticated Matrix identity into the internal ASGI scope."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, Self

__all__ = ["AUTHENTICATED_USER_SCOPE_KEY", "AuthenticatedMatrixUser", "MatrixDeviceAddress"]

AUTHENTICATED_USER_SCOPE_KEY = "mindroom.authenticated_user"


@dataclass(frozen=True, slots=True)
class MatrixDeviceAddress:
    """The user and device IDs of a Matrix client, as a pair."""

    user_id: str
    device_id: str

    @classmethod
    def from_ids(cls, user_id: str | None, device_id: str | None) -> Self | None:
        """Return the address only when both IDs are known."""
        return cls(user_id, device_id) if user_id and device_id else None


@dataclass(frozen=True, slots=True)
class AuthenticatedMatrixUser:
    """Internal identity supplied by authenticated Matrix Olm ingress, never by HTTP headers."""

    user_id: str
    device_id: str
    curve25519_key: str
    transport: Literal["matrix_olm"] = "matrix_olm"
    recipient: MatrixDeviceAddress | None = None

    @classmethod
    def from_scope(cls, scope: Mapping[str, object]) -> Self | None:
        """Read the identity inserted by authenticated Matrix ingress, if any."""
        value = scope.get(AUTHENTICATED_USER_SCOPE_KEY)
        return value if isinstance(value, cls) else None
