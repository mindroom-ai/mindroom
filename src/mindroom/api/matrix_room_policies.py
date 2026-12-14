"""Operator-only readback of live Matrix room policies."""

from __future__ import annotations

import re
from http import HTTPStatus
from typing import Annotated

import aiohttp
import nio
from fastapi import APIRouter, Header, HTTPException, Query, Request
from fastapi.responses import JSONResponse

from mindroom.api import config_lifecycle
from mindroom.api.app_state import app_state as get_app_state
from mindroom.api.auth import require_operator_key
from mindroom.logging_config import get_logger
from mindroom.matrix.room_reconciliation import read_room_state
from mindroom.matrix.state import matrix_state_for_runtime
from mindroom.matrix_identifiers import managed_room_alias
from mindroom.runtime_state import get_runtime_state

__all__ = ["matrix_room_policies", "router"]

router = APIRouter(prefix="/api/matrix", tags=["matrix"])
logger = get_logger(__name__)
_ROOM_KEY = re.compile(r"[a-zA-Z0-9._=-]+")
_NO_STORE = {"Cache-Control": "no-store"}
_POLICY_STATE_TYPES = ("m.room.join_rules", "m.room.history_visibility")


def _policies_unavailable() -> HTTPException:
    return HTTPException(503, detail="Matrix room policies are unavailable", headers=_NO_STORE)


async def _resolve_room_alias(client: nio.AsyncClient, alias: str) -> str | None:
    try:
        response = await client.room_resolve_alias(alias)
    except (aiohttp.ClientError, TimeoutError, ValueError) as exc:
        logger.warning("matrix_room_policy_alias_lookup_failed", alias=alias, exc_info=True)
        raise _policies_unavailable() from exc
    if isinstance(response, nio.RoomResolveAliasError) and (
        response.http_status == HTTPStatus.NOT_FOUND
        or (response.http_status is None and response.status_code == "M_NOT_FOUND")
    ):
        return None
    if isinstance(response, nio.RoomResolveAliasResponse) and response.room_id:
        return response.room_id
    logger.warning("matrix_room_policy_alias_unavailable", alias=alias, response_type=type(response).__name__)
    raise _policies_unavailable()


@router.get("/room-policies")
async def matrix_room_policies(
    request: Request,
    authorization: Annotated[str | None, Header()] = None,
    key: Annotated[list[str] | None, Query()] = None,
) -> JSONResponse:
    """Read the owner account's current Matrix state for the requested room keys."""
    require_operator_key(request, authorization)
    if key and any(_ROOM_KEY.fullmatch(value) is None for value in key):
        raise HTTPException(400, detail="Invalid room key", headers=_NO_STORE)

    app_state = get_app_state(request.app)
    if get_runtime_state().phase != "ready" or app_state.embedded is None:
        raise _policies_unavailable()
    owner_client = app_state.runtime.owner_client
    if owner_client is None or (client := owner_client()) is None:
        raise _policies_unavailable()

    config, runtime_paths = config_lifecycle.read_committed_runtime_config(request)
    configured = config.managed_room_keys()
    target_keys = list(dict.fromkeys(key)) if key else sorted(configured)
    recorded_rooms = matrix_state_for_runtime(runtime_paths).rooms
    domain = config.get_domain(runtime_paths)
    rooms = {}
    for room_key in target_keys:
        recorded = recorded_rooms.get(room_key)
        room_id = recorded.room_id if recorded is not None else None
        if not room_id:
            room_id = await _resolve_room_alias(client, managed_room_alias(room_key, domain, runtime_paths))
        # Only a confirmed alias miss yields None. A failed state read is not absence.
        events = {}
        if room_id is not None:
            snapshot = await read_room_state(client, room_id, event_types=_POLICY_STATE_TYPES)
            if snapshot is None:
                raise _policies_unavailable()
            snapshot.require_fetched(*_POLICY_STATE_TYPES)
            events = snapshot.events
        rooms[room_key] = {
            "configured": room_key in configured,
            "exists": room_id is not None,
            "room_id": room_id,
            "join_rule": events.get(("m.room.join_rules", ""), {}).get("join_rule"),
            "history_visibility": events.get(("m.room.history_visibility", ""), {}).get("history_visibility"),
        }
    return JSONResponse({"rooms": rooms}, headers=_NO_STORE)
