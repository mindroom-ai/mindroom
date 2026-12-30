"""Which MindRoom account acts for a room: the steward for shared invisible work, the poster where no agent answers.

The steward rule also picks the account that observes a room's members for reply access.

These answers come from live bots and their room caches (or a full state read during restore); nothing is saved.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.constants import ROUTER_AGENT_NAME
from mindroom.matrix.client_session import MindRoomAsyncClient
from mindroom.matrix_identifiers import has_agent_username
from mindroom.matrix_openid import is_eligible_local_matrix_user

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence

    import nio

    from mindroom.bot import AgentBot
    from mindroom.constants import RuntimePaths

__all__ = [
    "can_answer_room_hello",
    "http_room_steward",
    "joined_bot",
    "matrix_http_bot_client",
    "membership_observers",
    "pending_higher_priority_posters",
    "room_poster",
    "room_steward",
    "room_steward_from_state",
]


def _pick_steward(candidates: Iterable[tuple[str, float]]) -> str | None:
    """Return the Matrix ID with the highest power among ``(matrix_user_id, power)`` pairs, ties to the lowest ID."""
    steward = min(candidates, key=lambda candidate: (-candidate[1], candidate[0]), default=None)
    return None if steward is None else steward[0]


def _joined(bots: Mapping[str, AgentBot], room_id: str) -> Iterator[tuple[str, AgentBot, nio.MatrixRoom]]:
    """Yield each running bot whose own client lists the room, with its Matrix ID and its own cache of the room."""
    for bot in bots.values():
        client = bot.client
        if bot.running and client is not None and room_id in client.rooms:
            yield client.user_id, bot, client.rooms[room_id]


def joined_bot(bots: Mapping[str, AgentBot], room_id: str, user_id: str) -> AgentBot | None:
    """Return the running bot of that Matrix ID whose own client lists the room, None when there is none."""
    return next((bot for bot_id, bot, _room in _joined(bots, room_id) if bot_id == user_id), None)


def room_steward(bots: Mapping[str, AgentBot], room_id: str) -> AgentBot | None:
    """Return the room's steward: the running, joined bot with the highest power there, None when there is none.

    Every entity counts, the owner account too, and each bot's power is the one its own cache of the room gives it,
    which is above every power level for a creator of a room whose version gives creators unlimited power.
    """
    return _steward(_joined(bots, room_id))


def room_steward_from_state(bots: Mapping[str, AgentBot], room: nio.MatrixRoom) -> AgentBot | None:
    """Elect the same steward from a full state read, before Sliding has populated the room caches."""
    return _steward(
        (client.user_id, bot, room)
        for bot in bots.values()
        if bot.running
        and (client := bot.client) is not None
        and client.user_id in room.users
        and client.user_id not in room.invited_users
    )


def http_room_steward(bots: Mapping[str, AgentBot], room_id: str, runtime_paths: RuntimePaths) -> AgentBot | None:
    """Elect a trusted discovery peer whose hello budget is independent of fallback replies."""
    return _steward(
        (user_id, bot, room)
        for user_id, bot, room in _joined(bots, room_id)
        if can_answer_room_hello(bot, room_id, runtime_paths)
    )


def can_answer_room_hello(bot: AgentBot, room_id: str, runtime_paths: RuntimePaths) -> bool:
    """Return whether Chat can discover this joined bot as a Matrix HTTP peer.

    Keep the username prefix requirement in sync with mindroom-chat's trust checks for ``io.mindroom.server`` and
    Matrix HTTP peers. Being listed in the room's accounts roster does not confer that trust.
    """
    client = matrix_http_bot_client(bot, runtime_paths)
    return client is not None and room_id in client.rooms and has_agent_username(client.user_id)


def matrix_http_bot_client(bot: AgentBot, runtime_paths: RuntimePaths) -> MindRoomAsyncClient | None:
    """Return the live cross-signed device eligible to act as an Olm HTTP peer."""
    client = bot.client
    if (
        bot.running
        and isinstance(client, MindRoomAsyncClient)
        and bot.can_receive_matrix_http
        and is_eligible_local_matrix_user(client.user_id, runtime_paths)
        and client.olm is not None
        and client.device_id
        and client.device_id == client.cross_signed_device_id
    ):
        return client
    return None


def _steward(candidates: Iterable[tuple[str, AgentBot, nio.MatrixRoom]]) -> AgentBot | None:
    joined = list(candidates)
    steward_id = _pick_steward((user_id, room.power_levels.get_user_level(user_id)) for user_id, _bot, room in joined)
    return next((bot for user_id, bot, _room in joined if user_id == steward_id), None)


def membership_observers(
    bots: Mapping[str, AgentBot],
) -> tuple[list[nio.AsyncClient], Callable[[str, Sequence[str]], str | None], bool]:
    """Return the clients that may observe room members for reply access, and the steward rule among their accounts.

    A bot observes only while its own sync is live: from the first settled frame of a receive loop until that loop
    ends, however it ends.
    The rule ranks the accounts it is given for one room by the power each one's own cache of that room gives it.
    The last value says whether every running bot observes: only then do the clients' room lists name every room.
    """
    clients = {
        bot.client.user_id: bot.client for bot in bots.values() if bot.client is not None and bot.observes_room_members
    }

    def pick_observer(room_id: str, user_ids: Sequence[str]) -> str | None:
        return _pick_steward((user_id, _own_power(clients[user_id], room_id)) for user_id in user_ids)

    return list(clients.values()), pick_observer, all(bot.observes_room_members for bot in bots.values() if bot.running)


def _own_power(client: nio.AsyncClient, room_id: str) -> float:
    """Return the power the client's own cache of a room gives its account, 0 before that cache holds the room."""
    room = client.rooms.get(room_id)
    return 0 if room is None else room.power_levels.get_user_level(client.user_id)


def _poster_priority(user_id: str, *, is_owner: bool) -> tuple[bool, str]:
    return not is_owner, user_id


def pending_higher_priority_posters(
    bots: Mapping[str, AgentBot],
    poster_id: str,
    *,
    is_disabled: Callable[[str], bool],
) -> Iterator[str]:
    """Yield potential posters still awaiting sync or retry, never bots the fleet won't retry."""
    owner = bots.get(ROUTER_AGENT_NAME)
    priority = _poster_priority(poster_id, is_owner=owner is not None and owner.agent_user.user_id == poster_id)
    for name, bot in bots.items():
        if not bot.first_sync_complete and not is_disabled(name):
            user_id = bot.agent_user.user_id
            if _poster_priority(user_id, is_owner=bot is owner) < priority:
                yield user_id


def room_poster(
    bots: Mapping[str, AgentBot],
    room_id: str,
    sender: tuple[str | None, str] | None = None,
) -> AgentBot | None:
    """Return the bot for the few posts that have no answering agent, None when no running bot is in the room.

    It is the owner account where that is running and joined, which reads as a neutral voice in the rooms it
    administers, else the lowest Matrix ID among the running, joined agents and teams.
    A retry names the Matrix ID and device of its first attempt and gets that account or none.
    A retry saved before the Matrix ID was pinned names only a device, which is the owner's.
    """
    owner = bots.get(ROUTER_AGENT_NAME)

    joined = (
        (_poster_priority(user_id, is_owner=bot is owner), bot)
        for user_id, bot, _room in _joined(bots, room_id)
        if sender is None
        or (
            (bot is owner if sender[0] is None else user_id == sender[0])
            and bot.client is not None
            and bot.client.device_id == sender[1]
        )
    )
    poster = min(joined, key=lambda candidate: candidate[0], default=None)
    return None if poster is None else poster[1]
