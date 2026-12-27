"""Connections portal controls for the signed-in person's own Matrix login."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, Response

from mindroom.api import config_lifecycle
from mindroom.api.app_state import app_state
from mindroom.api.connection_agents import CONNECTIONS_HEADERS, EmptyMutation, resolve_connection_user
from mindroom.api.connections_api_session import (
    connections_account_owner_current,
    connections_account_user,
    require_connections_api_mutation,
)
from mindroom.api.connections_session import is_local_connections_owner
from mindroom.constants import runtime_matrix_homeserver
from mindroom.matrix.account_login import MATRIX_LOGINS, MatrixAccountStatus

if TYPE_CHECKING:
    from mindroom.api.config_lifecycle import ApiSnapshot
    from mindroom.constants import RuntimePaths

__all__ = ["connect", "disconnect", "matrix_account", "router"]

router = APIRouter(prefix="/api/connections/matrix-account", tags=["connections"])


def _can_connect(request: Request, user_id: str, snapshot: ApiSnapshot) -> bool:
    user = resolve_connection_user(
        snapshot,
        user_id,
        membership_index=app_state(request.app).runtime.agent_reply_memberships,
        include_current_rooms=True,
    )
    return any(
        (instance is None or instance.user_id == user_id)
        and "matrix_user" in user.config.resolve_agent(name).tools.tool_names
        for name in user.agent_names
        for instance in (user.config.personal_agent_instance(name),)
    )


async def _owner(request: Request, response: Response) -> str:
    response.headers.update(CONNECTIONS_HEADERS)
    user = await connections_account_user(request, require_visible=False)
    snapshot = config_lifecycle.bind_current_request_snapshot(request)
    if snapshot.runtime_config is None:
        raise HTTPException(503, "Matrix accounts are not available yet", headers=CONNECTIONS_HEADERS)
    if not is_local_connections_owner(user.matrix_user_id, snapshot):
        raise HTTPException(
            403,
            "Matrix login requires a human account on the configured homeserver",
            headers=CONNECTIONS_HEADERS,
        )
    return user.matrix_user_id


_CurrentOwner = Annotated[str, Depends(_owner)]


def _live(request: Request, owner: str, paths: RuntimePaths, *, connecting: bool = False) -> bool:
    current = config_lifecycle.require_api_state(request.app).snapshot
    active = current.runtime_paths
    return (
        paths.storage_root == active.storage_root
        and runtime_matrix_homeserver(paths).rstrip("/") == runtime_matrix_homeserver(active).rstrip("/")
        and connections_account_owner_current(request, owner, active)
        and is_local_connections_owner(owner, current)
        and (not connecting or _can_connect(request, owner, current))
    )


def _check_current(current: bool) -> None:
    if not current:
        raise HTTPException(409, "Matrix account configuration changed", headers=CONNECTIONS_HEADERS)


async def _entry(request: Request, owner: str, *, connecting: bool = False) -> RuntimePaths:
    snapshot = config_lifecycle.bind_current_request_snapshot(request)
    paths = snapshot.runtime_paths
    _check_current(_live(request, owner, paths))
    if not connecting and await MATRIX_LOGINS.has_saved(paths, owner):
        return paths
    if not _can_connect(request, owner, config_lifecycle.require_api_state(request.app).snapshot):
        raise HTTPException(404, "No Matrix account connection is available", headers=CONNECTIONS_HEADERS)
    return paths


@router.get("")
async def matrix_account(request: Request, owner: _CurrentOwner) -> MatrixAccountStatus:
    """Read this person's login status and any pending device code."""
    paths = await _entry(request, owner)
    status = await MATRIX_LOGINS.snapshot(paths, owner)
    _check_current(_live(request, owner, paths))
    return status


@router.post("")
async def connect(request: Request, owner: _CurrentOwner, _body: EmptyMutation) -> MatrixAccountStatus:
    """Start a fresh device login for this person."""
    require_connections_api_mutation(request)
    paths = await _entry(request, owner, connecting=True)
    valid = partial(_live, request, owner, paths, connecting=True)
    status = await MATRIX_LOGINS.start_login(paths, owner, can_publish=valid)
    _check_current(valid())
    return status


@router.delete("")
async def disconnect(request: Request, owner: _CurrentOwner, _body: EmptyMutation | None = None) -> MatrixAccountStatus:
    """Cancel this person's pending login, or disconnect their saved grant."""
    require_connections_api_mutation(request)
    paths = await _entry(request, owner)
    try:
        status = await MATRIX_LOGINS.disconnect(paths, owner, is_current=partial(_live, request, owner, paths))
    except OSError:
        raise HTTPException(503, "Could not delete the saved Matrix login.", headers=CONNECTIONS_HEADERS) from None
    if status is None:
        raise HTTPException(409, "Matrix account configuration changed", headers=CONNECTIONS_HEADERS)
    return status
