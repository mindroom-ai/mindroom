"""Connections portal controls for the signed-in person's own Matrix login."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, Response

from mindroom.api import config_lifecycle
from mindroom.api.app_state import app_state
from mindroom.api.connection_agents import CONNECTIONS_HEADERS, EmptyMutation, resolve_connection_user
from mindroom.api.connections_api_session import require_connections_api_mutation, require_connections_api_user
from mindroom.matrix.account_login import MATRIX_LOGINS, MatrixAccountStatus
from mindroom.matrix_identifiers import split_matrix_user_id
from mindroom.requester_identity import canonical_human_requester_id, runtime_matrix_domain

if TYPE_CHECKING:
    from mindroom.api.config_lifecycle import ApiSnapshot

__all__ = ["connect", "disconnect", "matrix_account", "router"]

router = APIRouter(prefix="/api/connections/matrix-account", tags=["connections"])


@dataclass(frozen=True, slots=True)
class _Owner:
    authenticated_id: str
    user_id: str
    snapshot: ApiSnapshot


def _can_connect(request: Request, owner: _Owner) -> bool:
    user = resolve_connection_user(
        owner.snapshot,
        owner.authenticated_id,
        membership_index=app_state(request.app).runtime.agent_reply_memberships,
    )
    for name in user.agent_names:
        instance = user.config.personal_agent_instance(name)
        if (instance is None or instance.user_id == owner.user_id) and (
            "matrix_user" in user.config.resolve_agent(name).tools.tool_names
        ):
            return True
    return False


def _is_current(request: Request, owner: _Owner) -> bool:
    return config_lifecycle.require_api_state(request.app).snapshot is owner.snapshot


async def _owner(request: Request, response: Response) -> _Owner:
    response.headers.update(CONNECTIONS_HEADERS)
    try:
        user = await require_connections_api_user(request)
    except HTTPException as error:
        raise HTTPException(
            error.status_code,
            error.detail,
            headers={**(error.headers or {}), **CONNECTIONS_HEADERS},
        ) from None
    if request.query_params:
        raise HTTPException(400, "Connection target overrides are not accepted", headers=CONNECTIONS_HEADERS)
    snapshot = config_lifecycle.bind_current_request_snapshot(request)
    config, paths = snapshot.runtime_config, snapshot.runtime_paths
    if config is None:
        raise HTTPException(503, "Matrix accounts are not available yet", headers=CONNECTIONS_HEADERS)
    user_id = canonical_human_requester_id(user.matrix_user_id, config, paths)
    # A bridged alias can act as its canonical requester in a turn, but cannot authorize a different login.
    if user_id != user.matrix_user_id or split_matrix_user_id(user_id)[1] != runtime_matrix_domain(paths):
        raise HTTPException(
            403,
            "Matrix login requires a human account on the configured homeserver",
            headers=CONNECTIONS_HEADERS,
        )
    return _Owner(user.matrix_user_id, user_id, snapshot)


_CurrentOwner = Annotated[_Owner, Depends(_owner)]


async def _require_entry(request: Request, owner: _Owner) -> None:
    if not _can_connect(request, owner) and not await MATRIX_LOGINS.has_saved(
        owner.snapshot.runtime_paths,
        owner.user_id,
    ):
        raise HTTPException(404, "No Matrix account connection is available", headers=CONNECTIONS_HEADERS)


def _check_current(request: Request, owner: _Owner) -> None:
    if not _is_current(request, owner):
        raise HTTPException(409, "Matrix account configuration changed", headers=CONNECTIONS_HEADERS)


@router.get("")
async def matrix_account(request: Request, owner: _CurrentOwner) -> MatrixAccountStatus:
    """Read this person's login status and any pending device code."""
    await _require_entry(request, owner)
    status = await MATRIX_LOGINS.snapshot(owner.snapshot.runtime_paths, owner.user_id)
    await require_connections_api_user(request)
    _check_current(request, owner)
    return status


@router.post("")
async def connect(request: Request, owner: _CurrentOwner, _body: EmptyMutation) -> MatrixAccountStatus:
    """Start a fresh device login for this person."""
    require_connections_api_mutation(request)
    await _require_entry(request, owner)
    _check_current(request, owner)
    status = await MATRIX_LOGINS.start_login(
        owner.snapshot.runtime_paths,
        owner.user_id,
        can_publish=partial(_is_current, request, owner),
    )
    _check_current(request, owner)
    return status


@router.delete("")
async def disconnect(request: Request, owner: _CurrentOwner, _body: EmptyMutation | None = None) -> MatrixAccountStatus:
    """Cancel this person's pending login, or disconnect their saved grant."""
    require_connections_api_mutation(request)
    await _require_entry(request, owner)
    _check_current(request, owner)
    try:
        return await MATRIX_LOGINS.disconnect(
            owner.snapshot.runtime_paths,
            owner.user_id,
            is_current=partial(_is_current, request, owner),
        )
    except OSError:
        raise HTTPException(503, "Could not delete the saved Matrix login.", headers=CONNECTIONS_HEADERS) from None
