"""Read a room's joined members through a client whose member store can refuse a read that a membership change raced."""

from __future__ import annotations

import asyncio

import nio

__all__ = ["read_joined_members"]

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
