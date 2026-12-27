"""Read a room's joined members, with or without refreshing encryption recipients."""

from __future__ import annotations

import asyncio
import json

import nio
from nio.durable import DurableSyncConfig
from nio.durable.transport import HttpError, Transport

__all__ = ["read_joined_members", "read_joined_room", "read_plain_joined_members", "require_joined_member_ids"]

# The bots' client refuses a member list with this when its sync applied a change of the room's members during the
# read, as the join of someone who calls right after joining does; a read after that change answers.
_MEMBERSHIP_CHANGED = "room membership changed during lookup"
_RETRY_DELAYS_SECONDS: tuple[float, ...] = (0.05, 0.1, 0.2)


async def read_joined_members(
    client: nio.AsyncClient,
    room_id: str,
) -> nio.JoinedMembersResponse | nio.JoinedMembersError:
    """Return the room's joined members, retrying with brief backoff while the client refuses for a member change.

    Retries up to ``len(_RETRY_DELAYS_SECONDS)`` times (4 reads at most) with increasing async sleeps so concurrent
    membership changes can settle. The last refusal raises, as any other exception does; the homeserver's error
    response is returned.
    """
    for delay in _RETRY_DELAYS_SECONDS:
        try:
            return await client.joined_members(room_id)
        except nio.LocalProtocolError as error:
            if str(error) != _MEMBERSHIP_CHANGED:
                raise
        await asyncio.sleep(delay)
    return await client.joined_members(room_id)


async def require_joined_member_ids(client: nio.AsyncClient, room_id: str, *, error_message: str) -> set[str]:
    """Read live joined user IDs or raise the caller's error message with the lookup failure attached."""
    try:
        response = await read_joined_members(client, room_id)
    except Exception as exc:
        raise RuntimeError(error_message) from exc
    if isinstance(response, nio.JoinedMembersResponse):
        return {member.user_id for member in response.members}
    raise RuntimeError(error_message) from nio.RemoteProtocolError(str(response))


async def read_plain_joined_members(client: nio.AsyncClient, room_id: str) -> nio.JoinedMembersResponse | None:
    """Read for HTTP or to-device replies only, never for a flow that posts to a room.

    A member who leaves while this request is in flight can still appear in its answer.
    """
    client._assert_logged_in()
    session = client._durable_session
    if session is None:
        transport = Transport(client, DurableSyncConfig().max_response_bytes)
    else:
        session._assert_active()
        transport = session._transport
    try:
        body = await transport.request(*nio.Api.joined_members("", room_id))
    except (HttpError, RecursionError):
        return None  # Never surface server-supplied error text.
    if session is None:
        client._assert_logged_in()
    else:
        session._assert_active()
    try:
        response = nio.JoinedMembersResponse.from_dict(json.loads(body), room_id)
    except (ValueError, RecursionError):
        return None
    return response if isinstance(response, nio.JoinedMembersResponse) else None


async def read_joined_room(client: nio.AsyncClient, room_id: str, *, plain: bool = False) -> nio.MatrixRoom | None:
    """Build a fresh joined-only view, refreshing nio's encryption recipients unless ``plain``."""
    current = client.rooms.get(room_id)
    if current is None:
        return None
    try:
        read = read_plain_joined_members if plain else read_joined_members
        response = await read(client, room_id)
    except nio.RoomRecipientsChangedError:
        # Retries can run out; scope checks must fail closed rather than trust an earlier member list.
        return None
    if not isinstance(response, nio.JoinedMembersResponse) or response.room_id != room_id:
        return None
    room = nio.MatrixRoom(room_id, client.user_id)
    room.canonical_alias = current.canonical_alias
    for member in response.members:
        room.add_member(member.user_id, member.display_name, member.avatar_url)
    room.members_synced = True
    return room
