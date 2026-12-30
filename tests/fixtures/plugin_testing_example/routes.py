"""The example plugin's routes, which serve members of the room they name."""

from typing import Annotated

from fastapi import APIRouter, Depends, WebSocket

from mindroom.plugin_http import (
    ClientUser,
    RoomMessenger,
    RoomReader,
    client_stream,
    require_room_member,
    require_room_messenger,
    require_room_reader,
)

router = APIRouter()


@router.get("/rooms/{room_id}/hello")
async def hello(user: Annotated[ClientUser, Depends(require_room_member)]) -> dict[str, str]:
    """Greet the signed-in member of the room."""
    return {"hello": user.user_id}


@router.get("/rooms/{room_id}/about")
async def about(room: Annotated[RoomReader, Depends(require_room_reader)]) -> dict[str, object]:
    """Tell the member about the room, including its joined people and agents."""
    power = await room.power()
    history = await room.history()
    return {
        "direct": await room.is_direct(),
        "admin": power.is_admin(room.user.user_id),
        "history": history.visibility,
        "human_members": dict(room.human_members()),
        "agents": [agent.name for agent in await room.agents()],
        "thread_mode": room.modes().thread,
    }


@router.get("/rooms/{room_id}/plaintext-power")
async def plaintext_power(room: Annotated[RoomReader, Depends(require_room_reader)]) -> bool | None:
    """Report whether the member is an admin in this verified plaintext room."""
    power = await room.plaintext_power()
    return None if power is None else power.is_admin(room.user.user_id)


@router.post("/rooms/{room_id}/thread-mode")
async def use_room_mode(room: Annotated[RoomReader, Depends(require_room_reader)]) -> None:
    """Have the room's agents answer in the room, not in threads."""
    await room.set_modes(thread="room")


@router.post("/rooms/{room_id}/notice")
async def notice(messenger: Annotated[RoomMessenger, Depends(require_room_messenger)]) -> dict[str, str]:
    """Post a notice to the room as the router."""
    return {"event_id": await messenger.notice(f"{messenger.user.user_id} says hello")}


@router.post("/rooms/{room_id}/relay")
async def relay(mention: str, messenger: Annotated[RoomMessenger, Depends(require_room_messenger)]) -> dict[str, str]:
    """Relay a greeting to the agent or team ``mention`` names, as the router for the caller."""
    return {"event_id": await messenger.relay("hello", mentions=[mention])}


@router.websocket("/rooms/{room_id}/stream")
async def stream(websocket: WebSocket, room_id: str) -> None:
    """Greet the signed-in member over a websocket, then echo what they send while they stay signed in."""
    async with client_stream(websocket, room_id) as user:
        await websocket.send_text(f"hello {user.user_id}")
        async for text in websocket.iter_text():
            await websocket.send_text(text)
