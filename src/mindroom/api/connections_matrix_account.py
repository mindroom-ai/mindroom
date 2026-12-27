"""Connections portal controls for the signed-in person's own Matrix login."""

from __future__ import annotations

from dataclasses import replace
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, Response

from mindroom.api.connection_agents import CONNECTIONS_HEADERS, ConnectionUserContext, EmptyMutation
from mindroom.api.connections_api_session import connections_account_user, require_connections_api_mutation
from mindroom.api.connections_session import require_visible_connections_user
from mindroom.matrix.account_login import MATRIX_LOGINS, MatrixAccountStatus
from mindroom.matrix_identifiers import split_matrix_user_id
from mindroom.requester_identity import canonical_human_requester_id, runtime_matrix_domain

__all__ = ["cancel_pending", "connect", "disconnect", "matrix_account", "router"]

router = APIRouter(prefix="/api/connections/matrix-account", tags=["connections"])


def _can_connect(user: ConnectionUserContext) -> bool:
    return any(
        (instance is None or instance.user_id == user.owner.authenticated_user_id)
        and "matrix_user" in user.config.resolve_agent(name).tools.tool_names
        for name in user.agent_names
        for instance in (user.config.personal_agent_instance(name),)
    )


async def _owner(request: Request, response: Response) -> ConnectionUserContext:
    response.headers.update(CONNECTIONS_HEADERS)
    auth = await connections_account_user(request)
    user_id = auth.matrix_user_id
    user = require_visible_connections_user(request, user_id)
    paths = user.runtime_paths
    _, domain = split_matrix_user_id(user_id)
    if canonical_human_requester_id(user_id, user.config, paths) != user_id or domain != runtime_matrix_domain(paths):
        raise HTTPException(
            403,
            "Matrix login requires a human account on the configured homeserver",
            headers=CONNECTIONS_HEADERS,
        )
    return user


_CurrentOwner = Annotated[ConnectionUserContext, Depends(_owner)]


def _no_connection() -> HTTPException:
    return HTTPException(404, "No Matrix account connection is available", headers=CONNECTIONS_HEADERS)


def _project_availability(status: MatrixAccountStatus, can_connect: bool) -> MatrixAccountStatus:
    return status if can_connect else replace(status, available=False)


@router.get("")
async def matrix_account(owner: _CurrentOwner) -> MatrixAccountStatus:
    """Read this person's login status and any pending device code."""
    paths, user_id = owner.runtime_paths, owner.owner.authenticated_user_id
    can_connect = _can_connect(owner)
    if not can_connect and not await MATRIX_LOGINS.has_login(paths, user_id):
        raise _no_connection()
    return _project_availability(await MATRIX_LOGINS.snapshot(paths, user_id), can_connect)


@router.post("")
async def connect(request: Request, owner: _CurrentOwner, _body: EmptyMutation) -> MatrixAccountStatus:
    """Start a fresh device login for this person."""
    require_connections_api_mutation(request)
    if not _can_connect(owner):
        raise _no_connection()
    return await MATRIX_LOGINS.start_login(owner.runtime_paths, owner.owner.authenticated_user_id)


@router.delete("/pending")
async def cancel_pending(
    request: Request,
    owner: _CurrentOwner,
    _body: EmptyMutation | None = None,
) -> MatrixAccountStatus:
    """Cancel this person's pending login without touching any saved grant."""
    require_connections_api_mutation(request)
    status = await MATRIX_LOGINS.cancel_pending(owner.runtime_paths, owner.owner.authenticated_user_id)
    return _project_availability(status, _can_connect(owner))


@router.delete("")
async def disconnect(request: Request, owner: _CurrentOwner, _body: EmptyMutation | None = None) -> MatrixAccountStatus:
    """Cancel any pending login and disconnect this person's saved grant."""
    require_connections_api_mutation(request)
    try:
        status = await MATRIX_LOGINS.disconnect(owner.runtime_paths, owner.owner.authenticated_user_id)
    except OSError:
        raise HTTPException(503, "Could not delete the saved Matrix login.", headers=CONNECTIONS_HEADERS) from None
    return _project_availability(status, _can_connect(owner))
