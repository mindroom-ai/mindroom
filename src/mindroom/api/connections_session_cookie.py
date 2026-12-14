"""Signed, process-local sessions for the Connections portal."""

import hashlib
import hmac
import secrets
from typing import NamedTuple

__all__ = [
    "CONNECTIONS_SESSION_SECONDS",
    "ConnectionsSession",
    "connections_session_cookie",
    "issue_connections_session",
    "read_connections_session",
]

_HTTPS_SESSION_COOKIE = "__Host-mindroom_connections_session"
# Browsers keep a `__Host-` cookie only when it is Secure, which they refuse to store over plain HTTP.
_PLAIN_HTTP_SESSION_COOKIE = "mindroom_connections_session"
CONNECTIONS_SESSION_SECONDS = 3600
# A new key per process, so a restart signs every portal user out; reopening the portal from Chat signs them in again.
_SESSION_KEY = secrets.token_bytes(32)


class ConnectionsSession(NamedTuple):
    """A live portal session: who signed in, whether the sign-in may open the dashboard, and from which Chat."""

    matrix_user_id: str
    dashboard: bool
    chat_origin: str | None = None


def connections_session_cookie(origin: str | None) -> str:
    """Name the session cookie for the portal at `origin`, which is plain HTTP only on a local address."""
    return _PLAIN_HTTP_SESSION_COOKIE if origin is not None and origin.startswith("http://") else _HTTPS_SESSION_COOKIE


def _signature(payload: str) -> str:
    return hmac.new(_SESSION_KEY, payload.encode(), hashlib.sha256).hexdigest()


def issue_connections_session(
    matrix_user_id: str,
    *,
    now: float,
    dashboard: bool,
    chat_origin: str | None = None,
) -> str:
    """Return a cookie value naming `matrix_user_id`, and the Chat origin that signed them in, for a fixed lifetime."""
    expires_at = int(now) + CONNECTIONS_SESSION_SECONDS
    payload = f"{expires_at}|{int(dashboard)}|{chat_origin or ''}|{matrix_user_id}".encode().hex()
    return f"{payload}.{_signature(payload)}"


def read_connections_session(token: str, *, now: float) -> ConnectionsSession | None:
    """Return the session of a live cookie value this process issued, else `None`."""
    payload, _, signature = token.rpartition(".")
    if not hmac.compare_digest(signature.encode(), _signature(payload).encode()):
        return None
    expires_at, _, rest = bytes.fromhex(payload).decode().partition("|")
    dashboard, _, rest = rest.partition("|")
    chat_origin, _, matrix_user_id = rest.partition("|")
    if dashboard not in {"0", "1"} or not matrix_user_id or now >= int(expires_at):
        return None
    return ConnectionsSession(matrix_user_id, dashboard=dashboard == "1", chat_origin=chat_origin or None)
