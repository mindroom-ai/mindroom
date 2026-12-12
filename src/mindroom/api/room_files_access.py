"""Live room-file authorization and structured errors shared by HTTP routes."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated

from fastapi import Depends, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute

from mindroom.api.config_lifecycle import bind_current_request_snapshot
from mindroom.api.room_reads import read_in_room
from mindroom.plugin_http import RoomReader, require_room_reader, stream_room_reader
from mindroom.room_files.access import authorize_room_access, encryption_state_unavailable, require_write_permission
from mindroom.room_files.models import RoomAccessForbiddenError, RoomAccessUnavailableError, RoomFilesError

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine
    from pathlib import Path
    from typing import Any

    from fastapi import Response

    from mindroom.plugin_http import ClientUser
    from mindroom.room_files.models import RoomAccess

__all__ = [
    "AuthorizedRoom",
    "ReadAccess",
    "RoomFileRoute",
    "RoomMembership",
    "WriteAccess",
    "authorize",
    "refresh_access",
]


class RoomFileRoute(APIRoute):
    """Give callers stable room-file error codes on both routers."""

    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        """Translate room-file and membership failures from the route handler."""
        handler = super().get_route_handler()

        async def handle(request: Request) -> Response:
            try:
                return await handler(request)
            except RoomFilesError as error:
                return _error_response(error)
            except HTTPException as error:
                if not self.path.endswith("/raw") and (failure := _membership_error(error)) is not None:
                    return _error_response(failure)
                raise

        return handle


def _error_response(error: RoomFilesError) -> JSONResponse:
    return JSONResponse({"detail": error.message, "code": error.code, **error.extra}, error.status_code)


def _membership_error(error: HTTPException) -> RoomFilesError | None:
    if error.status_code == 403:
        return RoomAccessForbiddenError("not_joined", "You are not joined to this room.")
    if error.status_code == 503:
        return RoomAccessUnavailableError("room_access_unavailable", "Room membership is unavailable.")
    return None


RoomMembership = Annotated[RoomReader, Depends(require_room_reader)]


@dataclass(frozen=True, slots=True)
class AuthorizedRoom:
    """One live access grant bound to a runtime storage root."""

    root: Path
    access: RoomAccess

    async def read[T](self, func: Callable[..., T], *args: object, **kwargs: object) -> T:
        """Read room metadata or bytes off the event loop."""
        return await asyncio.to_thread(func, self.root, self.access.room_id, *args, **kwargs)

    async def change[T](self, func: Callable[..., T], **kwargs: object) -> T:
        """Run an operation that needs the actor's access grant off the event loop."""
        return await asyncio.to_thread(func, self.root, self.access, **kwargs)


async def authorize(request: Request, room_id: str, room: RoomMembership) -> AuthorizedRoom:
    """Check live plaintext state and derive the actor's permissions."""
    root = bind_current_request_snapshot(request).runtime_paths.storage_root
    try:
        state = await read_in_room(
            request.app,
            room_id,
            lambda client: client.room_get_state(room_id),
            "Room encryption state is unavailable.",
        )
    except HTTPException:
        raise encryption_state_unavailable() from None
    return AuthorizedRoom(root, authorize_room_access(room_id, room.user.user_id, room.members, state))


ReadAccess = Annotated[AuthorizedRoom, Depends(authorize)]


def _require_write(context: ReadAccess) -> AuthorizedRoom:
    require_write_permission(context.access)
    return context


WriteAccess = Annotated[AuthorizedRoom, Depends(_require_write)]


async def refresh_access(request: Request, user: ClientUser, room_id: str) -> AuthorizedRoom:
    """Recheck live membership and encryption for an in-flight transfer."""
    try:
        # Rebinds the request snapshot, rejecting runtime changes, before reading live membership.
        room = await stream_room_reader(request, user, room_id)
    except HTTPException as error:
        if (failure := _membership_error(error)) is not None:
            raise failure from None
        raise
    return await authorize(request, room_id, room)
