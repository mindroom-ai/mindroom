"""Connections portal sign-in: exchange a Matrix OpenID token for a portal session cookie."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Annotated, Any

from fastapi import APIRouter, Depends, Form, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.routing import APIRoute
from pydantic import BaseModel, ConfigDict, ValidationError

from mindroom.api import config_lifecycle
from mindroom.api.app_state import app_state as get_app_state
from mindroom.api.auth import CONNECTIONS_SIGN_IN_REQUIRED, is_administrator, require_connections_user
from mindroom.api.connection_agents import (
    CONNECTIONS_HEADERS,
    require_connections_public_origin,
    require_connections_same_origin,
    resolve_connection_user,
)
from mindroom.api.connections_session_cookie import (
    CONNECTIONS_SESSION_SECONDS,
    connections_session_cookie,
    issue_connections_session,
)
from mindroom.api.report_publishing import sign_in_landing
from mindroom.constants import RuntimePaths
from mindroom.logging_config import get_logger
from mindroom.matrix.account_login import MATRIX_LOGINS
from mindroom.matrix_identifiers import split_matrix_user_id
from mindroom.matrix_openid import (
    MatrixOpenIDError,
    MatrixOpenIDToken,
    homeserver_binds_openid_audience,
    verify_matrix_openid,
)
from mindroom.origins import (
    connections_client_origin_allowed,
    connections_origins_configured,
    connections_sign_in_page,
    deployment_origin,
)
from mindroom.requester_identity import canonical_human_requester_id, runtime_matrix_domain

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine

    from mindroom.api.connection_agents import ConnectionUserContext

__all__ = [
    "SIGN_IN_NOT_ALLOWED",
    "SignInRoute",
    "current_session",
    "hand_off",
    "is_local_connections_owner",
    "require_connections_portal_user",
    "require_visible_connections_user",
    "router",
    "sign_in",
]

logger = get_logger(__name__)

SIGN_IN_NOT_ALLOWED = "Connections sign-in is not allowed from this client"


class SignInRoute(APIRoute):
    """A secret-bearing Connections route that never echoes invalid request bodies."""

    validation_detail = "Invalid sign-in request"
    validation_status = 401

    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        """Wrap the default handler to redact validation failures."""
        original = super().get_route_handler()

        async def handler(request: Request) -> Response:
            try:
                return await original(request)
            except RequestValidationError:
                # FastAPI's default validation response echoes the submitted input, including the token.
                return JSONResponse(
                    {"detail": self.validation_detail},
                    status_code=self.validation_status,
                    headers=CONNECTIONS_HEADERS,
                )

        return handler


router = APIRouter(prefix="/api/connections/session", tags=["connections"], route_class=SignInRoute)


class _SignIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    openid_token: MatrixOpenIDToken
    client_origin: str


class _SignedIn(BaseModel):
    matrix_user_id: str
    # MindRoom Chat's page that signs the browser in, when the operator lists one (`connections_sign_in_page`).
    sign_in_url: str | None = None


def _portal_paths(request: Request) -> RuntimePaths:
    """Gate the request before its body is validated, so a refused request never has its token validated or verified.

    FastAPI has already read and JSON-parsed the body by the time dependencies run.
    """
    paths = config_lifecycle.bind_current_request_snapshot(request).runtime_paths
    require_connections_same_origin(request, paths)
    return paths


_PortalPaths = Annotated[RuntimePaths, Depends(_portal_paths)]


async def _dashboard_allowed(
    openid_token: MatrixOpenIDToken,
    matrix_user_id: str,
    snapshot: config_lifecycle.ApiSnapshot,
) -> bool:
    """Return whether this sign-in may open the dashboard: an administrator whose token is bound to this deployment.

    The dashboard is full control, and an unbound token could have been replayed from another deployment on the same
    homeserver. `/versions` shows only that binding was on after the first verification, so the token is verified
    again afterwards: a binding switch between the requests cannot then pass an unbound token in either direction.
    """
    if not is_administrator(matrix_user_id, snapshot):
        return False
    if not await homeserver_binds_openid_audience(snapshot.runtime_paths):
        return False
    try:
        return await verify_matrix_openid(openid_token, snapshot.runtime_paths) == matrix_user_id
    except MatrixOpenIDError as error:
        logger.warning("Dashboard access check failed after the binding probe", detail=error.detail)
        return False


async def _verified_connections_user(openid_token: MatrixOpenIDToken, request: Request, paths: RuntimePaths) -> str:
    """Return the Matrix user a token names when it verifies for this deployment and the user has portal access."""
    try:
        matrix_user_id = await verify_matrix_openid(openid_token, paths, request_origin=str(request.base_url))
    except MatrixOpenIDError as error:
        raise HTTPException(error.status_code, error.detail, headers=CONNECTIONS_HEADERS) from error
    await require_connections_portal_user(request, matrix_user_id)
    return matrix_user_id


async def require_connections_portal_user(request: Request, user_id: str) -> None:
    """Open the portal for a visible agent or the user's own saved Matrix login."""
    snapshot = config_lifecycle.bind_current_request_snapshot(request)
    local = is_local_connections_owner(user_id, snapshot)
    if local and await MATRIX_LOGINS.has_saved(snapshot.runtime_paths, user_id):
        return
    require_visible_connections_user(request, user_id, include_current_rooms=local)


def is_local_connections_owner(user_id: str, snapshot: config_lifecycle.ApiSnapshot) -> bool:
    """Only the exact local human identity, never a bridged alias, may manage a Matrix login."""
    config, paths = snapshot.runtime_config, snapshot.runtime_paths
    return (
        config is not None
        and canonical_human_requester_id(user_id, config, paths) == user_id
        and split_matrix_user_id(user_id)[1] == runtime_matrix_domain(paths)
    )


def require_visible_connections_user(
    request: Request,
    matrix_user_id: str,
    *,
    include_current_rooms: bool = False,
) -> ConnectionUserContext:
    """Resolve the current Connections user and require at least one visible agent."""
    app_state = get_app_state(request.app)
    snapshot = config_lifecycle.bind_current_request_snapshot(request)
    user = resolve_connection_user(
        snapshot,
        matrix_user_id,
        membership_index=app_state.runtime.agent_reply_memberships,
        include_current_rooms=include_current_rooms,
    )
    if not user.visible_agent_names:
        raise HTTPException(403, "No connections are available for this account", headers=CONNECTIONS_HEADERS)
    return user


def _set_portal_cookie(response: Response, name: str, value: str, *, max_age: int) -> None:
    """Set one Connections portal cookie, `Secure` under the `__Host-` name an HTTPS portal uses."""
    response.set_cookie(
        name,
        value,
        max_age=max_age,
        path="/",
        secure=name.startswith("__Host-"),
        httponly=True,
        samesite="lax",
    )


async def _start_session(
    openid_token: MatrixOpenIDToken,
    client_origin: str,
    request: Request,
    response: Response,
    paths: RuntimePaths,
) -> str:
    """Trust a Matrix OpenID token only from an allowlisted Chat origin, then set the portal session cookie."""
    # Without this allowlist a page the victim visits could hand the portal an attacker's token.
    origin = deployment_origin(paths.env_value("MINDROOM_PUBLIC_URL"), str(request.base_url))
    if not connections_client_origin_allowed(paths, client_origin, origin):
        raise HTTPException(403, SIGN_IN_NOT_ALLOWED, headers=CONNECTIONS_HEADERS)
    # Without binding, any backend a user opens from Chat could replay their token here. Request headers cannot show
    # that a portal is out of such a backend's reach, so only an operator's explicit list accepts that risk.
    if not connections_origins_configured(paths) and not await homeserver_binds_openid_audience(paths):
        raise HTTPException(
            403,
            "Connections sign-in from MindRoom Chat needs a homeserver that binds tokens, "
            "or MINDROOM_CONNECTIONS_ALLOWED_ORIGINS",
            headers=CONNECTIONS_HEADERS,
        )
    matrix_user_id = await _verified_connections_user(openid_token, request, paths)
    snapshot = config_lifecycle.bind_current_request_snapshot(request)
    token = issue_connections_session(
        matrix_user_id,
        now=time.time(),
        dashboard=await _dashboard_allowed(openid_token, matrix_user_id, snapshot),
        chat_origin=client_origin,
    )
    response.headers.update(CONNECTIONS_HEADERS)
    _set_portal_cookie(response, connections_session_cookie(origin), token, max_age=CONNECTIONS_SESSION_SECONDS)
    return matrix_user_id


@router.post("", response_model_exclude_none=True)
async def sign_in(body: _SignIn, request: Request, response: Response, paths: _PortalPaths) -> _SignedIn:
    """Start a portal session from the token MindRoom Chat posted to the portal page."""
    # The portal page reports the postMessage origin it received the token from.
    matrix_user_id = await _start_session(body.openid_token, body.client_origin, request, response, paths)
    return _SignedIn(matrix_user_id=matrix_user_id)


@router.post("/handoff")
async def hand_off(request: Request, openid_token: Annotated[str, Form()]) -> RedirectResponse:
    """Start a portal session from the form MindRoom Chat's /connections page submits, then open the portal.

    A published report that sent the browser to sign in is opened instead.

    The browser sets Origin on this cross-origin post, so the Chat allowlist decides which page may submit it.
    """
    paths = config_lifecycle.bind_current_request_snapshot(request).runtime_paths
    require_connections_public_origin(request, paths)
    try:
        token = MatrixOpenIDToken.model_validate_json(openid_token)
    except ValidationError:
        # The validation error would carry the submitted token.
        raise HTTPException(401, "Invalid sign-in request", headers=CONNECTIONS_HEADERS) from None
    redirect = sign_in_landing(request)
    await _start_session(token, request.headers.get("origin", ""), request, redirect, paths)
    return redirect


@router.get("", response_model=_SignedIn, response_model_exclude_none=True)
async def current_session(request: Request, response: Response) -> _SignedIn | JSONResponse:
    """Tell the portal page which Matrix user is signed in, or 401 so it signs in.

    Both name the MindRoom Chat page that signs the browser in (`sign_in_url`) when the operator lists one: a portal
    that Chat opened but that got no answer from Chat signs in there rather than trusting an existing session.
    """
    paths = config_lifecycle.bind_current_request_snapshot(request).runtime_paths
    sign_in_url = connections_sign_in_page(paths, str(request.base_url))
    try:
        auth_user = await require_connections_user(request)
    except HTTPException as error:
        # The sign-in probe answer depends on the browser's cookies, so no cache may keep it.
        headers = {**(error.headers or {}), **CONNECTIONS_HEADERS}
        # Only a browser without a session goes to Chat; a page showing another account just reloads.
        if sign_in_url is None or error.detail != CONNECTIONS_SIGN_IN_REQUIRED:
            raise HTTPException(error.status_code, error.detail, headers=headers) from error
        return JSONResponse({"detail": error.detail, "sign_in_url": sign_in_url}, status_code=401, headers=headers)
    response.headers.update(CONNECTIONS_HEADERS)
    return _SignedIn(matrix_user_id=auth_user.matrix_user_id, sign_in_url=sign_in_url)
