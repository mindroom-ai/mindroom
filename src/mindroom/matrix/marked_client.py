"""Matrix clients whose sends must always identify the agent that wrote them."""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Any

import nio
from yarl import URL

from mindroom.matrix.agent_authored import stamp_agent_authored
from mindroom.matrix.client_session import MindRoomAsyncClient

if TYPE_CHECKING:
    from aiohttp import ClientResponse
    from nio.client.async_client import AsyncDataT

__all__ = ["MarkedMatrixClient"]

# The event creation endpoints; membership and new rooms intentionally are not marked.
_EVENT_PATH = re.compile(r"/_matrix/client/[^/]*/rooms/[^/]*/(?P<op>send|redact|state)/(?P<type>[^/]*)(?:/[^/]*)?\Z")


class MarkedMatrixClient(MindRoomAsyncClient):
    """Stamp agent-authored room events, before encryption when using a device."""

    def __init__(self, homeserver: str, user: str, *, agent_user_id: str, **kwargs: Any) -> None:  # noqa: ANN401
        super().__init__(homeserver, user, **kwargs)
        self._agent_author = agent_user_id

    def encrypt(self, room_id: str, message_type: str, content: dict[Any, Any]) -> tuple[str, dict[str, Any]]:
        """Put the mark inside ciphertext, including on the new content of edits."""
        return super().encrypt(room_id, message_type, stamp_agent_authored(content, self._agent_author))

    async def send(
        self,
        method: str,
        path: str,
        data: None | str | AsyncDataT = None,
        headers: dict[str, str] | None = None,
        trace_context: object = None,
        timeout: float | None = None,  # noqa: ASYNC109 - nio's request timeout parameter
    ) -> ClientResponse:
        """Stamp clear event bodies without adding an outer mark to ciphertext."""
        event = _EVENT_PATH.search(URL(self.homeserver + path).raw_path)
        if method.upper() != "GET" and event and not (self.olm and event.group("type") == "m.room.encrypted"):
            content = json.loads(data) if isinstance(data, str | bytes) else None
            if not isinstance(content, dict):
                msg = "A Matrix event body must be a JSON object"
                raise ValueError(msg)
            data = nio.Api.to_json(stamp_agent_authored(content, self._agent_author))
        return await super().send(method, path, data, headers, trace_context, timeout)
