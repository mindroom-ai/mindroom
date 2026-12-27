"""The direct HTTP bearer used only by personal Connections data handlers."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING
from urllib.request import parse_http_list

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict

from mindroom.api import config_lifecycle
from mindroom.api.app_state import app_state
from mindroom.api.auth import (
    CONNECTIONS_USER_HEADER,
    connections_session_owner_current,
    require_connections_user,
    require_same_origin,
)
from mindroom.api.auth_user import AuthSource, SignedMatrixUser, bind_request_auth_user, request_auth_user
from mindroom.api.client_sessions import CLIENT_SESSION_TTL_SECONDS, ClientSession, ClientSessionStore
from mindroom.api.connection_agents import (
    CONNECTIONS_HEADERS,
    require_connections_public_origin,
    require_connections_same_origin,
)
from mindroom.api.connections_session import (
    SIGN_IN_NOT_ALLOWED,
    SignInRoute,
    require_connections_portal_user,
    require_visible_connections_user,
)
from mindroom.matrix_openid import (
    MatrixOpenIDError,
    MatrixOpenIDToken,
    is_eligible_local_matrix_user,
    verify_bound_matrix_openid,
)
from mindroom.origins import (
    BUNDLED_CONNECTIONS_ORIGIN,
    connections_client_origin_allowed,
    connections_sign_in_enabled,
    normalized_origin,
)

if TYPE_CHECKING:
    from mindroom.constants import RuntimePaths

__all__ = [
    "connections_account_owner_current",
    "connections_account_user",
    "connections_api_cors_origins",
    "exchange",
    "is_connections_data_path",
    "require_connections_api_mutation",
    "require_connections_api_user",
    "require_connections_bearer_user",
    "revoke",
    "router",
]

_DATA_PATH = "/api/connections"
_SESSION_PATH = f"{_DATA_PATH}/session"
_TOKEN_PATH = f"{_SESSION_PATH}/token"
_SCHEME = "MindRoom-Connections"
_SCHEME_ATTEMPT = re.compile(rf"{_SCHEME}(?![!#$%&'*+.^_`|~0-9A-Za-z-])", re.ASCII | re.IGNORECASE)

router = APIRouter(prefix=_TOKEN_PATH, tags=["connections"], route_class=SignInRoute)


class _Exchange(BaseModel):
    model_config = ConfigDict(extra="forbid")
    openid_token: MatrixOpenIDToken


class _Exchanged(BaseModel):
    token: str
    matrix_user_id: str
    expires_in: int


def is_connections_data_path(path: str) -> bool:
    """Identify the CORS policy boundary, not the routes that opt into bearer authentication."""
    return path == _TOKEN_PATH or (
        (path == _DATA_PATH or path.startswith(f"{_DATA_PATH}/"))
        and path != _SESSION_PATH
        and not path.startswith(f"{_SESSION_PATH}/")
    )


def _origin_allowed(paths: RuntimePaths, origin: str, public: str) -> bool:
    # iOS and Electron share the one bundled app origin. Android's WebView uses https://localhost, an ordinary
    # HTTP(S) origin: don't implicitly allow it on remote deployments.
    return connections_sign_in_enabled(paths) and (
        origin == BUNDLED_CONNECTIONS_ORIGIN or connections_client_origin_allowed(paths, origin, public)
    )


def connections_api_cors_origins(request: Request, paths: RuntimePaths) -> tuple[str, ...]:
    """Return at most this request's exact approved Origin; never inherit dashboard credentialed CORS."""
    origins = request.headers.getlist("origin")
    if len(origins) != 1:
        return ()
    try:
        public = require_connections_public_origin(request, paths)
    except HTTPException:
        return ()
    origin = origins[0]
    return (origin,) if _origin_allowed(paths, origin, public) else ()


def _request_origins(request: Request, paths: RuntimePaths) -> tuple[str, str]:
    public = require_connections_public_origin(request, paths)
    origins = request.headers.getlist("origin")
    fetch_sites = request.headers.getlist("sec-fetch-site")
    if len(origins) == 1:
        origin = origins[0]
    elif (
        not origins
        and request.method in {"GET", "HEAD"}
        and (fetch_sites == ["same-origin"] or (not fetch_sites and normalized_origin(str(request.base_url)) == public))
    ):
        # Same-origin fetches may omit Origin even when a TLS proxy gives us a different internal URL.
        # The bearer still has to match both origins below.
        origin = public
    else:
        raise HTTPException(403, SIGN_IN_NOT_ALLOWED, headers=CONNECTIONS_HEADERS)
    if not _origin_allowed(paths, origin, public):
        raise HTTPException(403, SIGN_IN_NOT_ALLOWED, headers=CONNECTIONS_HEADERS)
    return origin, public


def _require_bearer(request: Request, paths: RuntimePaths | None = None) -> tuple[ClientSessionStore, ClientSession]:
    headers = request.headers.getlist("authorization")
    scheme, _, token = headers[0].partition(" ") if len(headers) == 1 else ("", "", "")
    store = app_state(request.app).connections_sessions
    if store is not None and scheme.lower() == _SCHEME.lower() and "," not in token:
        session = store.lookup(token.strip())
    else:
        session = None
    if store is None or session is None:
        raise HTTPException(
            401,
            "Missing, invalid or expired Connections session",
            headers={**CONNECTIONS_HEADERS, "WWW-Authenticate": _SCHEME},
        )
    paths = paths or config_lifecycle.bind_current_request_snapshot(request).runtime_paths
    if _request_origins(request, paths) != session.origins:
        raise HTTPException(403, SIGN_IN_NOT_ALLOWED, headers=CONNECTIONS_HEADERS)
    if request.headers.getlist(CONNECTIONS_USER_HEADER) != [session.user_id] or not is_eligible_local_matrix_user(
        session.user_id,
        paths,
    ):
        raise HTTPException(401, "Connections session does not match this account", headers=CONNECTIONS_HEADERS)
    return store, session


async def require_connections_api_user(request: Request, *, require_visible: bool = True) -> SignedMatrixUser:
    """Dispatch only the dedicated scheme to personal token authentication."""
    # Other schemes may belong to a browser's proxy. A Connections attempt in any field or
    # merged credential must instead authenticate here or fail, never borrow browser identity.
    if any(
        _SCHEME_ATTEMPT.match(credential)
        for value in request.headers.getlist("authorization")
        for credential in parse_http_list(value)
    ):
        if require_visible:
            return await require_connections_bearer_user(request)
        return _bearer_user(request)
    return await require_connections_user(request)


async def require_connections_bearer_user(request: Request) -> SignedMatrixUser:
    """Authenticate a bearer-only operation on the event loop that owns the session store."""
    user = _bearer_user(request)
    require_visible_connections_user(request, user.matrix_user_id)
    return user


def _bearer_user(request: Request) -> SignedMatrixUser:
    _, session = _require_bearer(request)
    return bind_request_auth_user(
        request,
        SignedMatrixUser(session.user_id, None, AuthSource.CONNECTIONS_BEARER, session.user_id),
    )


def connections_account_owner_current(request: Request, user_id: str, paths: RuntimePaths) -> bool:
    """Revalidate the already authenticated owner against the current Connections session policy."""
    user = request_auth_user(request)
    if user is None or user.matrix_user_id != user_id:
        return False
    try:
        if user.source is AuthSource.CONNECTIONS_BEARER:
            return _require_bearer(request, paths)[1].user_id == user_id
        if request.method not in {"GET", "HEAD"}:
            require_connections_same_origin(request, paths)
    except HTTPException:
        return False
    return user.source is not AuthSource.MATRIX_OPENID or connections_session_owner_current(request, user_id, paths)


async def connections_account_user(
    request: Request,
    *,
    require_visible: bool = True,
) -> SignedMatrixUser:
    """Authenticate an account request without caching or accepting a target override."""
    try:
        user = await require_connections_api_user(request, require_visible=require_visible)
    except HTTPException as error:
        raise HTTPException(
            error.status_code,
            error.detail,
            headers={**(error.headers or {}), **CONNECTIONS_HEADERS},
        ) from None
    if request.query_params:
        raise HTTPException(400, "Connection target overrides are not accepted", headers=CONNECTIONS_HEADERS)
    return user


def require_connections_api_mutation(
    request: Request,
    *,
    origin: str | None = None,
    detail: str = "Connection changes require a same-origin request",
) -> None:
    """Require same-origin cookie/upstream mutations; a verified bearer already checked its exact Origin."""
    user = request_auth_user(request)
    if user is not None and user.source is AuthSource.CONNECTIONS_BEARER:
        return
    if origin is not None:
        require_same_origin(request, origin, detail=detail)
    else:
        paths = config_lifecycle.bind_current_request_snapshot(request).runtime_paths
        require_connections_same_origin(request, paths, detail=detail)


@router.post("")
async def exchange(body: _Exchange, request: Request, response: Response) -> _Exchanged:
    """Exchange deployment-bound Matrix proof for a separate, origin-bound Connections bearer."""
    paths = config_lifecycle.bind_current_request_snapshot(request).runtime_paths
    origins = _request_origins(request, paths)
    try:
        user = await verify_bound_matrix_openid(
            body.openid_token,
            paths,
            binding_required_detail="Connections API sessions need a homeserver that binds OpenID tokens to this deployment.",
            request_origin=str(request.base_url),
        )
    except MatrixOpenIDError as exc:
        raise HTTPException(exc.status_code, exc.detail, headers=CONNECTIONS_HEADERS) from None
    await require_connections_portal_user(request, user)
    state = app_state(request.app)
    if state.connections_sessions is None:
        state.connections_sessions = ClientSessionStore()
    session = state.connections_sessions.create(user, origins=origins)
    response.headers.update(CONNECTIONS_HEADERS)
    return _Exchanged(token=session.token, matrix_user_id=user, expires_in=CLIENT_SESSION_TTL_SECONDS)


@router.delete("", status_code=204, response_class=Response)
async def revoke(request: Request) -> Response:
    """Revoke the authenticated Connections token without touching any other login."""
    store, session = _require_bearer(request)
    store.revoke(session.token)
    return Response(status_code=204, headers=CONNECTIONS_HEADERS)
