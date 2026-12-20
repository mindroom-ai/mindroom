"""Matrix web clients trade an OpenID token for a short-lived in-memory session that plugin routes accept."""

from __future__ import annotations

import asyncio
import secrets
import time
from dataclasses import dataclass, field
from threading import Event
from typing import TYPE_CHECKING

from fastapi import APIRouter, FastAPI, HTTPException, Request, WebSocket
from pydantic import BaseModel, ConfigDict

from mindroom.api import config_lifecycle
from mindroom.api.app_state import ensure_app_state
from mindroom.matrix.authenticated_user import AUTHENTICATED_USER_SCOPE_KEY, AuthenticatedMatrixUser
from mindroom.matrix_openid import MatrixOpenIDError, MatrixOpenIDToken, verify_bound_matrix_openid
from mindroom.origins import allowed_client_origins
from mindroom.runtime_env_policy import COMPUTER_ALLOWED_ORIGINS_ENV

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = [
    "AUTHENTICATED_USER_SCOPE_KEY",
    "CLIENT_SESSION_TTL_SECONDS",
    "SESSION_PROTOCOL",
    "AuthenticatedMatrixUser",
    "ClientSession",
    "ClientSessionStore",
    "allowed_client_origin",
    "authenticated_client_user_id",
    "client_session_guard",
    "client_session_store",
    "client_sessions_health",
    "exchange_openid_token",
    "has_any_session_subprotocol",
    "offered_credential",
    "offered_session",
    "presented_session",
    "presented_ws_session",
    "revoke_client_session",
    "router",
]

CLIENT_SESSION_TTL_SECONDS = 3600
# High enough that sign-ins evict only their own user's sessions in practice.
_CLIENT_SESSION_CAPACITY = 10_000
_CLIENT_SESSIONS_PER_USER = 8
_BEARER_PREFIX = "bearer "
# A browser cannot set a websocket's headers, so a websocket offers this subprotocol, which the server accepts with,
# beside this one followed by `.<session_token>`, which the server never echoes.
SESSION_PROTOCOL = "mindroom-session"
_SESSION_TOKEN_PREFIX = f"{SESSION_PROTOCOL}."

router = APIRouter(prefix="/api/client-sessions")


@dataclass(frozen=True)
class ClientSession:
    """One signed-in Matrix user's bearer token, its Unix-seconds expiry, and the event its revocation sets."""

    token: str = field(repr=False)
    user_id: str
    expires_at: float
    revoked: asyncio.Event = field(default_factory=asyncio.Event, repr=False, compare=False)
    # Some users of this store bind sessions to their client and deployment origins.
    origins: tuple[str, str] | None = None
    _invalidated: Event = field(default_factory=Event, init=False, repr=False, compare=False)


class ClientSessionStore:
    """Hold client sessions in memory only; a restart signs everyone out.

    Memory is bounded without refusing anyone: past the per-user cap that user's oldest session goes, and past the
    global cap the oldest of anyone's, so below the global cap one user's sign-ins never sign another user out.
    The TTL is constant, so insertion order is expiry order and pruning stops at the first live session.
    """

    def __init__(
        self,
        *,
        clock: Callable[[], float] = time.time,
        capacity: int = _CLIENT_SESSION_CAPACITY,
        per_user_capacity: int = _CLIENT_SESSIONS_PER_USER,
    ) -> None:
        self.clock = clock
        self.capacity = capacity
        self.per_user_capacity = per_user_capacity
        self._sessions: dict[str, ClientSession] = {}
        self._tokens_by_user: dict[str, list[str]] = {}

    def revoke(self, token: str) -> None:
        """End ``token``'s session at once; the token must name a stored session."""
        session = self._sessions[token]
        session._invalidated.set()
        del self._sessions[token]
        tokens = self._tokens_by_user[session.user_id]
        tokens.remove(token)
        if not tokens:
            del self._tokens_by_user[session.user_id]
        session.revoked.set()

    def create(self, user_id: str, *, origins: tuple[str, str] | None = None) -> ClientSession:
        """Start a session for ``user_id`` that lasts :data:`CLIENT_SESSION_TTL_SECONDS`."""
        now = self.clock()
        while self._sessions and (oldest := next(iter(self._sessions.values()))).expires_at <= now:
            self.revoke(oldest.token)
        while len(self._tokens_by_user.get(user_id, ())) >= self.per_user_capacity:
            self.revoke(self._tokens_by_user[user_id][0])
        while len(self._sessions) >= self.capacity:
            self.revoke(next(iter(self._sessions)))
        session = ClientSession(secrets.token_urlsafe(32), user_id, now + CLIENT_SESSION_TTL_SECONDS, origins=origins)
        self._sessions[session.token] = session
        self._tokens_by_user.setdefault(user_id, []).append(session.token)
        return session

    def lookup(self, token: str) -> ClientSession | None:
        """Return the live session for ``token``, or ``None`` when it is unknown or expired."""
        session = self._sessions.get(token)
        if session is None:
            return None
        if session.expires_at <= self.clock():
            self.revoke(token)
            return None
        return session


class _ExchangeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    openid_token: MatrixOpenIDToken


def client_session_store(app: FastAPI) -> ClientSessionStore:
    """Return the app's session store, creating it on first use."""
    state = ensure_app_state(app)
    if state.client_sessions is None:
        state.client_sessions = ClientSessionStore()
    return state.client_sessions


def authenticated_client_user_id(request: Request) -> str:
    """Resolve the internal Olm identity, or require a live direct HTTP session."""
    internal = request.scope.get(AUTHENTICATED_USER_SCOPE_KEY)
    return internal.user_id if isinstance(internal, AuthenticatedMatrixUser) else presented_session(request).user_id


def presented_session(request: Request) -> ClientSession:
    """Return the live session ``Authorization: Bearer <session_token>`` presents, or answer 401."""
    return _bearer_session(request)


def client_session_guard(request: Request, *, user_id: str) -> Callable[[], bool]:
    """Capture a worker-safe veto for the exact direct bearer session on the HTTP loop, or answer 401."""
    if AUTHENTICATED_USER_SCOPE_KEY in request.scope:
        raise _client_session_required()
    session = presented_session(request)
    if session.user_id != user_id:
        raise _client_session_required()
    clock = client_session_store(request.app).clock
    expires_at, invalidated = session.expires_at, session._invalidated

    def current() -> bool:
        return clock() < expires_at and not invalidated.is_set()

    return current


def presented_ws_session(websocket: WebSocket) -> ClientSession:
    """Return the native websocket's live bearer session after the route checks its transport policy."""
    return _bearer_session(websocket)


def _bearer_session(connection: Request | WebSocket) -> ClientSession:
    header = connection.headers.get("Authorization", "")
    return _live_session(
        connection.app,
        header[len(_BEARER_PREFIX) :].strip() if header.lower().startswith(_BEARER_PREFIX) else "",
    )


def offered_credential(websocket: WebSocket, protocol: str, prefix: str) -> str | None:
    """Return the one ``<prefix><credential>`` subprotocol a websocket offers beside ``protocol``, else None."""
    offered = _offered_protocols(websocket)
    credentials = [offer.removeprefix(prefix) for offer in offered if offer.startswith(prefix)]
    return credentials[0] if protocol in offered and len(credentials) == 1 else None


def _offered_protocols(websocket: WebSocket) -> list[str]:
    # Uvicorn SansIO can expose comma-separated header values instead of tokens.
    return [offer.strip() for value in websocket.scope.get("subprotocols", []) for offer in value.split(",")]


def has_any_session_subprotocol(websocket: WebSocket) -> bool:
    """Detect even a partial browser credential offer on a native handshake."""
    return any(offer.startswith(_SESSION_TOKEN_PREFIX) for offer in _offered_protocols(websocket))


def offered_session(websocket: WebSocket) -> ClientSession:
    """Return the live session a websocket offers as ``mindroom-session.<session_token>``, or answer 401.

    The client offers ``mindroom-session`` beside it, which the server accepts with, and no other token.
    """
    return _live_session(websocket.app, offered_credential(websocket, SESSION_PROTOCOL, _SESSION_TOKEN_PREFIX) or "")


def _live_session(app: FastAPI, token: str) -> ClientSession:
    store = ensure_app_state(app).client_sessions
    session = store.lookup(token) if store is not None else None
    if session is None:
        raise _client_session_required()
    return session


def _client_session_required() -> HTTPException:
    return HTTPException(401, "Missing, invalid or expired client session.", headers={"WWW-Authenticate": "Bearer"})


def allowed_client_origin(websocket: WebSocket) -> bool:
    """Return whether a websocket comes from an origin ``MINDROOM_COMPUTER_ALLOWED_ORIGINS`` lists.

    CORS lets the same origins call the client API routes, but browsers do not apply it to websockets.
    """
    paths = config_lifecycle.require_api_state(websocket.app).snapshot.runtime_paths
    return websocket.headers.get("origin") in allowed_client_origins(paths, COMPUTER_ALLOWED_ORIGINS_ENV)


@router.get("/health")
async def client_sessions_health() -> dict[str, str]:
    """Report direct HTTP reachability without checking Matrix or other runtime services."""
    return {"status": "ok", "service": "mindroom"}


@router.post("")
async def exchange_openid_token(payload: _ExchangeRequest, request: Request) -> dict[str, str | int]:
    """Exchange a deployment-bound Matrix OpenID token for a client session token."""
    paths = config_lifecycle.require_api_state(request.app).snapshot.runtime_paths
    try:
        user_id = await verify_bound_matrix_openid(
            payload.openid_token,
            paths,
            binding_required_detail="Client sessions need a homeserver that binds OpenID tokens to this deployment.",
            request_origin=str(request.base_url),
        )
    except MatrixOpenIDError as error:
        raise HTTPException(error.status_code, error.detail) from None
    session = client_session_store(request.app).create(user_id)
    return {"session_token": session.token, "user_id": session.user_id, "expires_at": int(session.expires_at)}


@router.delete("", status_code=204)
async def revoke_client_session(request: Request) -> None:
    """End the presented session at once, as a client does at sign-out; its token then answers 401 everywhere."""
    session = presented_session(request)
    client_session_store(request.app).revoke(session.token)
