"""Each entity's MindRoom server and role, published as room state so MindRoom Chat can open it without a typed URL."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import nio

from mindroom.logging_config import get_logger
from mindroom.matrix.event_types import MINDROOM_SERVER_EVENT_TYPE
from mindroom.matrix.http_protocol import HTTP_PROTOCOL_VERSION, matrix_http_enabled
from mindroom.matrix.state_failures import StateFailure, state_failure
from mindroom.matrix_openid import openid_audience
from mindroom.worker_computer.provider import worker_computer_provider

if TYPE_CHECKING:
    from collections.abc import Callable

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths

__all__ = ["publish_server_state", "server_state_content"]

logger = get_logger(__name__)

# nio retries a homeserver it cannot reach without limit, and the join or reload that triggers a write waits for it.
_PUBLISH_TIMEOUT_SECONDS = 10


def server_state_content(
    entity_name: str,
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    api_enabled: bool,
    matrix_http_device_id: str | None = None,
) -> dict[str, object]:
    """Return the origin Chat must open (the OpenID audience), whether the entity has a worker computer, and its role.

    Without a usable origin, or with the API off (`mindroom run --no-api`), the content has no origin, which also clears
    what an earlier process published.
    An active Olm device provides an independent, untrusted discovery hint even without an origin, but the hint is
    omitted when the API or `MINDROOM_MATRIX_HTTP_ENABLED` is off.
    The untrusted recall hint is only included with an API origin and does not grant access to the direct recall API.
    The configured role of an agent or team, which Chat shows under its name, is there whenever it is set.
    """
    content: dict[str, object] = {}
    origin = openid_audience(runtime_paths)
    if origin is not None and api_enabled:
        content = {
            "api_origin": origin,
            "computer": worker_computer_provider(entity_name, config, runtime_paths) is not None,
        }
        if config.recall.enabled:
            content["recall"] = {"v": 1}
    if (
        api_enabled
        and matrix_http_device_id
        and len(matrix_http_device_id) <= 255
        and matrix_http_enabled(runtime_paths)
    ):
        content["matrix_http"] = {"v": HTTP_PROTOCOL_VERSION, "device_id": matrix_http_device_id}
    entity = config.agents.get(entity_name) or config.teams.get(entity_name)
    role = entity.role.strip() if entity is not None else ""
    if role:
        content["role"] = role
    return content


async def publish_server_state(
    client: nio.AsyncClient,
    room_id: str,
    get_content: Callable[[], dict[str, object]],
) -> None:
    """Write the entity's current server state in one room unless the room already holds it.

    The caller serializes publications; the content is read after the GET so it reflects any reload during the read.
    Room state is not encrypted, so every room member and the homeserver can read the origin and the role.
    A failure only leaves Chat without the address or role, so it is logged and never stops or long delays the join or reload.
    """
    user_id = client.user_id
    try:
        async with asyncio.timeout(_PUBLISH_TIMEOUT_SECONDS):
            current = await client.room_get_state_event(room_id, MINDROOM_SERVER_EVENT_TYPE, user_id)
            content = get_content()
            published = current.content if isinstance(current, nio.RoomGetStateEventResponse) else None
            absent = isinstance(current, nio.RoomGetStateEventError) and state_failure(current) is StateFailure.MISSING
            # Only a confirmed state skips the write; after a failed read the write still clears a stale address.
            if published == content or (absent and not content):
                return
            response = await client.room_put_state(room_id, MINDROOM_SERVER_EVENT_TYPE, content, state_key=user_id)
    except Exception:
        logger.warning("Publishing the MindRoom server state failed", room_id=room_id, exc_info=True)
        return
    if isinstance(response, nio.RoomPutStateResponse):
        return
    if isinstance(response, nio.RoomPutStateError) and state_failure(response) is StateFailure.REFUSED:
        # Rooms MindRoom does not manage, such as rooms people create and invite agents to, keep the default state
        # power level for this type, so an entity without state rights is refused on every join and restart.
        logger.debug("MindRoom server state is not permitted in this room", room_id=room_id)
        return
    logger.warning("MindRoom server state was refused", room_id=room_id, response=str(response))
