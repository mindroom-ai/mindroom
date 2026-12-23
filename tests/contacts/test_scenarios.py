"""Contact flows run to their end state on a homeserver that keeps rooms, members, invitations, and timelines.

Each flow drives the contacts flow functions and the matrix_message contact gate step by step, then checks the
invariants every flow must leave behind, whatever happened on the way.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field, replace
from functools import partial
from itertools import count
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock

import nio
import pytest

from mindroom.bot_room_lifecycle import BotRoomLifecycle
from mindroom.constants import ACTING_REQUESTER_KEY, SKIP_MENTIONS_KEY, TURN_RESTRICTIONS_KEY
from mindroom.contacts import flow
from mindroom.contacts.store import contact_room_ids
from mindroom.hooks.sender import send_hook_message
from mindroom.matrix.provenance import TurnOutput
from mindroom.matrix.source_provenance import SYSTEM_OUTPUT, TurnSource
from mindroom.message_target import MessageTarget
from mindroom.turn_restrictions import (
    AUTOMATION_WRITE_CAPABILITY,
    SLACK_WRITE_CAPABILITY,
    GitHubPRScope,
    TurnRestrictions,
)
from tests.authorization_helpers import make_test_tool_runtime_context
from tests.contacts.test_accept import NOT_PENDING, _accept, _account, _portal, _room_lifecycle
from tests.contacts.test_matrix_message_policy import (  # noqa: F401 - _reset_rate_limit is an autouse pytest fixture
    _call,
    _reset_rate_limit,
)
from tests.contacts.test_tools import (
    _ORIGIN,
    BOB_ROOM,
    CAROL,
    CAROL_ROOM,
    _context,
    _data,
    _request,
    _Runtime,
    _runtime,
    _setup,
    _stored,
)
from tests.contacts.test_turns import _corrupt_store
from tests.runtime_fixture_helpers import make_conversation_reader_mock, make_matrix_client_mock, make_relation_lookup
from tests.test_generated_agents import CO_OWNER, OWNER, _load, _personal

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.contacts.store import ContactRecord

pytestmark = [pytest.mark.asyncio, pytest.mark.usefixtures("enforce_turn_authorization")]

RETRY_ROOM = "!retry:example.org"
SECOND_THREAD = MessageTarget.resolve(room_id=_ORIGIN.room_id, thread_id="$second", reply_to_event_id="$again")
RETRY_ORIGIN = MessageTarget.resolve(room_id=RETRY_ROOM, thread_id="$retry", reply_to_event_id="$again")
OWNERS = {"mind_alice": OWNER, "mind_bob": CO_OWNER, "mind_carol": CAROL}
# Where each agent's owner talks to it: Alice asks hers in two rooms, and Bob and Carol have their personal rooms.
HOME_ROOMS = {"mind_alice": {_ORIGIN.room_id, RETRY_ROOM}, "mind_bob": {BOB_ROOM}, "mind_carol": {CAROL_ROOM}}


@dataclass
class _Event:
    """One event on a room's timeline, as every member's client reads it."""

    sender: str
    content: dict[str, Any]

    @property
    def thread_id(self) -> str | None:
        """Return the thread its ``m.thread`` relation files it under; a client shows any other event on the timeline."""
        relation = self.content.get("m.relates_to") or {}
        return relation.get("event_id") if relation.get("rel_type") == "m.thread" else None


@dataclass
class _Room:
    """What the server holds for one room."""

    creator: str
    # Joined users, who read every new event and may send; the creator joins on creation.
    members: set[str] = field(default_factory=set)
    # Pending invitations, each shown in the invitee's client until they join or reject it, or it is withdrawn.
    invited: set[str] = field(default_factory=set)
    timeline: list[_Event] = field(default_factory=list)


@dataclass
class _Homeserver:
    """A Matrix server that keeps rooms, members, invitations, and timelines like a real one.

    Like a real one means: only a member invites or sends, every room is invite-only as contact and personal rooms are,
    so a join needs a pending invitation and uses it up, leaving with a pending invitation rejects it, and only the
    room's creator, the only member with power in a room MindRoom creates, kicks, which also withdraws an invitation.
    A fake that let any member kick, or forgot invitations, would pass a flow that leaves an owner invited to a dead room.
    """

    rooms: dict[str, _Room] = field(default_factory=dict)
    # Users whose next join fails, as when the server has not processed their invitation yet.
    refused_joins: set[str] = field(default_factory=set)
    # Rooms whose next message the server rejects with M_FORBIDDEN, as when a power-level change took the sender's right
    # to post away.
    refused_sends: set[str] = field(default_factory=set)
    _ids: count[int] = field(default_factory=lambda: count(1))

    def joined(self, user_id: str) -> frozenset[str]:
        return frozenset(room_id for room_id, room in self.rooms.items() if user_id in room.members)

    def client(self, user_id: str) -> AsyncMock:
        """Return a client of ``user_id``, whose room calls go to this server."""
        client = make_matrix_client_mock(user_id=user_id)
        # Without a token the client reads no capabilities, so the server picks the room version.
        client.access_token = None
        client.room_create = AsyncMock(side_effect=partial(self._create, user_id))
        client.room_invite = AsyncMock(side_effect=partial(self._invite, user_id))
        client.room_kick = AsyncMock(side_effect=partial(self._kick, user_id))
        client.room_send = AsyncMock(side_effect=partial(self._send, user_id))
        client.joined_rooms = AsyncMock(side_effect=lambda: nio.JoinedRoomsResponse(rooms=sorted(self.joined(user_id))))
        client.joined_members = AsyncMock(side_effect=self._joined_members)
        client.room_get_state = AsyncMock(side_effect=partial(self._state, user_id))
        return client

    async def membership(self, user_id: str, room_id: str, membership: str) -> bool:
        """Join or leave for a user, as an agent bot's local membership change asks the server to."""
        room = self.rooms[room_id]
        if user_id not in room.members | room.invited:
            return False
        if membership == "join" and user_id in self.refused_joins:
            self.refused_joins.remove(user_id)
            return False
        room.invited.discard(user_id)
        if membership == "join":
            room.members.add(user_id)
        else:
            room.members.discard(user_id)
        return True

    async def _create(self, user_id: str, **_room_config: object) -> nio.RoomCreateResponse:
        room_id = f"!created{next(self._ids)}:localhost"
        self.rooms[room_id] = _Room(creator=user_id, members={user_id})
        return nio.RoomCreateResponse(room_id)

    async def _invite(
        self,
        inviter: str,
        room_id: str,
        user_id: str,
        *,
        reason: str | None = None,
    ) -> nio.RoomInviteResponse | nio.RoomInviteError:
        del reason
        room = self.rooms[room_id]
        if inviter not in room.members or user_id in room.members:
            return nio.RoomInviteError("not allowed", "M_FORBIDDEN")
        room.invited.add(user_id)
        return nio.RoomInviteResponse()

    async def _kick(self, kicker: str, room_id: str, user_id: str, **_kick: object) -> object:
        room = self.rooms[room_id]
        if kicker != room.creator or kicker not in room.members:
            return nio.RoomKickError("not allowed", "M_FORBIDDEN")
        room.members.discard(user_id)
        room.invited.discard(user_id)
        return nio.RoomKickResponse()

    async def _send(self, sender: str, *, room_id: str, content: dict[str, Any], **_send: object) -> object:
        room = self.rooms[room_id]
        if sender not in room.members:
            return nio.RoomSendError("not sent", "M_FORBIDDEN", room_id=room_id)
        if room_id in self.refused_sends:
            self.refused_sends.discard(room_id)
            return nio.RoomSendError("not sent", "M_FORBIDDEN", room_id=room_id)
        room.timeline.append(_Event(sender, content))
        return nio.RoomSendResponse(f"$event{next(self._ids)}", room_id)

    async def _joined_members(self, room_id: str) -> nio.JoinedMembersResponse:
        members = [nio.RoomMember(user_id, "", "") for user_id in sorted(self.rooms[room_id].members)]
        return nio.JoinedMembersResponse(members, room_id)

    async def _state(self, reader: str, room_id: str) -> nio.RoomGetStateResponse | nio.RoomGetStateError:
        room = self.rooms.get(room_id)
        if room is None or reader not in room.members:
            return nio.RoomGetStateError("not a member", "M_FORBIDDEN")
        memberships = {**dict.fromkeys(room.invited, "invite"), **dict.fromkeys(room.members, "join")}
        events = [
            {"type": "m.room.member", "state_key": user_id, "content": {"membership": membership}}
            for user_id, membership in memberships.items()
        ]
        return nio.RoomGetStateResponse(events, room_id)


@dataclass
class _World:
    """Alice, Bob, and Carol with their personal agents on one homeserver, and the contacts store they share."""

    config: Config
    paths: RuntimePaths
    server: _Homeserver
    runtime: _Runtime
    # Where Alice last asked her agent for a contact.
    latest_ask: MessageTarget | None = None


def _world(tmp_path: Path) -> _World:
    """Seat each agent and its owner in their home rooms, and run each agent's bot on the server."""
    config, paths = _setup(tmp_path)
    world = _World(config, paths, _Homeserver(), _runtime())
    for name, rooms in HOME_ROOMS.items():
        account = _account(world.paths, name)
        world.server.rooms |= {room_id: _Room(creator=account, members={account, OWNERS[name]}) for room_id in rooms}
        client = world.server.client(account)
        world.runtime.clients[name] = client
        bot = world.runtime.bots[name]
        bot.client = client
        bot.change_local_membership = AsyncMock(side_effect=partial(world.server.membership, account))
        bot.hook_context.send_message = partial(
            send_hook_message,
            client,
            config,
            paths,
            conversation_reader=bot.conversation_reader,
        )
    return world


async def _ask(world: _World, origin: MessageTarget = _ORIGIN) -> ContactRecord:
    """Alice asks her agent at ``origin`` to get in touch with Bob's agent, which posts the request in Bob's room."""
    world.latest_ask = origin
    return await _request(world.config, world.paths, world.runtime, origin=origin)


async def _bob_accepts(world: _World, contact_id: str) -> str:
    """Bob's agent accepts the request for him; return the room the acceptance made active."""
    accepted = await _accept(world.config, world.paths, world.runtime, contact_id)
    assert accepted.room_id is not None
    return accepted.room_id


async def _ask_unseen(world: _World) -> None:
    """Alice asks at the original thread, and the request never reaches Bob's room, so her agent says to ask again."""
    world.server.refused_sends.add(BOB_ROOM)
    with pytest.raises(ValueError, match=r"could not be posted"):
        await _ask(world)


async def _matrix_message(world: _World, agent_name: str, room_id: str, **call: object) -> dict[str, Any]:
    """Call matrix_message in a turn of ``agent_name`` in ``room_id``, run as its owner as every contact turn is."""
    context = make_test_tool_runtime_context(
        agent_name=agent_name,
        target=MessageTarget.resolve(room_id=room_id, thread_id=None, reply_to_event_id=None),
        requester_id=OWNERS[agent_name],
        client=world.runtime.clients[agent_name],
        config=world.config,
        runtime_paths=world.paths,
        relations=make_relation_lookup(),
        conversation_reader=make_conversation_reader_mock(),
    )
    return await _call(context, **call)


def _answers(world: _World) -> list[tuple[str, _Event]]:
    """Return what Alice's agent posted outside contact rooms, which only ever answers her request."""
    contact_rooms = {record.room_id for record in _stored(world.paths)}
    return [
        (room_id, event)
        for room_id, room in world.server.rooms.items()
        if room_id not in contact_rooms
        for event in room.timeline
        if event.sender == _account(world.paths, "mind_alice")
    ]


def _assert_world_invariants(world: _World, stranded: frozenset[str] = frozenset()) -> None:
    """Check what every flow leaves behind: no stranded invitation or membership, answers in place, and quiet notices.

    ``stranded`` names the invitations a flow knowingly leaves in a dead room, as when its member list cannot be read.
    """
    active = {record.room_id for record in _stored(world.paths) if record.status == "active"}
    for room_id, room in world.server.rooms.items():
        if room_id not in active:
            # Only an active contact's room keeps invitations: one never activated, or whose contact ended, has none.
            assert room.invited <= stranded, f"{sorted(room.invited - stranded)} stay invited to dead {room_id}"
    for name, home in HOME_ROOMS.items():
        kept = home | contact_room_ids(world.config, world.paths, name)
        stray = world.server.joined(_account(world.paths, name)) - kept
        assert not stray, f"{name} stays in rooms nothing keeps it in: {sorted(stray)}"
    latest = world.latest_ask
    asked = None if latest is None else (latest.room_id, latest.resolved_thread_id)
    for room_id, event in _answers(world):
        assert (room_id, event.thread_id) == asked, event.content["body"]
    for room in world.server.rooms.values():
        for event in room.timeline:
            if event.content.get(SKIP_MENTIONS_KEY):
                # A notice that skips mentions pings nobody: no mentioned user and no mention pill.
                assert not event.content.get("m.mentions", {}).get("user_ids"), event.content
                assert "matrix.to" not in event.content.get("formatted_body", ""), event.content


async def test_a_declined_retry_is_answered_in_the_thread_that_retried(tmp_path: Path) -> None:
    """A request whose notice failed and was asked again from another thread tells its decline in that thread.

    The notice names the owner who declined by Matrix ID as plain text, so it pings nobody though it reads like one.
    """
    world = _world(tmp_path)
    await _ask_unseen(world)
    record = await _ask(world, SECOND_THREAD)

    bob = _context(world.config, world.paths, "mind_bob", CO_OWNER, world.runtime)
    await flow.decline_contact(flow.tool_actor(bob, "mind_bob"), record.id, provenance=SYSTEM_OUTPUT)

    [(_room_id, notice)] = _answers(world)
    assert notice.content["body"].startswith(f"{CO_OWNER} declined contact {record.id}")
    assert notice.content[SKIP_MENTIONS_KEY] is True
    assert [stored.status for stored in _stored(world.paths)] == ["declined"]
    _assert_world_invariants(world)


async def test_an_accepted_retry_kicks_off_in_the_thread_that_retried(tmp_path: Path) -> None:
    """A request asked again from another room starts the requesting agent's task in the room and thread that retried."""
    world = _world(tmp_path)
    await _ask_unseen(world)
    record = await _ask(world, RETRY_ORIGIN)

    room_id = await _bob_accepts(world, record.id)

    room = world.server.rooms[room_id]
    assert (room.members, room.invited) == (
        {_account(world.paths, "mind_alice"), _account(world.paths, "mind_bob")},
        {OWNER, CO_OWNER},
    )
    [(_room_id, kickoff)] = _answers(world)
    # Only a mentioned agent answers a message in a room with other responders.
    assert kickoff.content["m.mentions"] == {"user_ids": [_account(world.paths, "mind_alice")]}
    _assert_world_invariants(world)


async def test_contact_request_policy_survives_until_acceptance(tmp_path: Path) -> None:
    """The request, acceptance kickoff, and personal-room notice carry durable derived denials."""
    world = _world(tmp_path)
    alice = _context(world.config, world.paths, "mind_alice", OWNER, world.runtime)
    scope = GitHubPRScope("github", OWNER, "mind_alice", _ORIGIN.room_id, _ORIGIN.resolved_thread_id, "a" * 64)
    asked = TurnRestrictions(frozenset({AUTOMATION_WRITE_CAPABILITY}), scope)
    _, record, _ = await flow.request_contact(
        alice,
        "mind_alice",
        provenance=TurnSource(asked),
        target="mind_bob",
        reason="Find a date",
        rules=None,
        tools=None,
        party="agent",
    )
    [pending] = _stored(world.paths)
    assert pending.turn_restrictions == asked.derived()
    [notice] = world.server.rooms[BOB_ROOM].timeline
    assert notice.content[TURN_RESTRICTIONS_KEY] == asked.derived().to_dict()

    settled = TurnRestrictions(frozenset({SLACK_WRITE_CAPABILITY}))
    accepted = await flow.accept_contact(
        _portal(world.config, world.paths, world.runtime),
        record.id,
        provenance=TurnOutput(settled, acting_requester=CO_OWNER),
        rules=None,
        tools=None,
    )
    assert accepted.status == "active"
    [kickoff] = world.server.rooms[_ORIGIN.room_id].timeline
    [_, reply] = world.server.rooms[BOB_ROOM].timeline
    for outgoing in (kickoff, reply):
        assert outgoing.content[TURN_RESTRICTIONS_KEY] == {
            "denied": [AUTOMATION_WRITE_CAPABILITY, SLACK_WRITE_CAPABILITY],
        }
        assert outgoing.content[ACTING_REQUESTER_KEY] == CO_OWNER


async def test_a_seating_that_fails_after_the_invitations_strands_no_owner(tmp_path: Path) -> None:
    """An agent that cannot join leaves its owners no invitation to the abandoned room, and the next acceptance works."""
    world = _world(tmp_path)
    record = await _ask(world)
    world.server.refused_joins.add(_account(world.paths, "mind_alice"))

    with pytest.raises(ValueError, match=r"^mind_alice could not join the contact room"):
        await _bob_accepts(world, record.id)

    [pending] = _stored(world.paths)
    assert pending.status == "pending"
    assert pending.room_id is not None
    abandoned = world.server.rooms[pending.room_id]
    assert (abandoned.members, abandoned.invited) == (set(), set())
    _assert_world_invariants(world)

    room_id = await _bob_accepts(world, record.id)

    assert [stored.status for stored in _stored(world.paths)] == ["active", "removed"]
    assert world.server.rooms[room_id].invited == {OWNER, CO_OWNER}
    _assert_world_invariants(world)


async def test_the_acceptance_that_loses_a_race_strands_no_owner(tmp_path: Path) -> None:
    """Of two acceptances at once, the one whose room the store no longer names withdraws its owners' invitations."""
    world = _world(tmp_path)
    record = await _ask(world)
    paused, resume = asyncio.Event(), asyncio.Event()
    join = world.runtime.bots["mind_alice"].change_local_membership.side_effect

    async def join_after_the_other_acceptance(room_id: str, membership: str) -> bool:
        if not paused.is_set():
            paused.set()
            await resume.wait()
        return await join(room_id, membership)

    world.runtime.bots["mind_alice"].change_local_membership.side_effect = join_after_the_other_acceptance
    first = asyncio.create_task(_bob_accepts(world, record.id))
    await paused.wait()
    second = await _bob_accepts(world, record.id)
    resume.set()
    with pytest.raises(ValueError, match=NOT_PENDING):
        await first

    assert [stored.status for stored in _stored(world.paths)] == ["active", "removed"]
    assert world.server.rooms[second].members == {
        _account(world.paths, "mind_alice"),
        _account(world.paths, "mind_bob"),
    }
    assert len(_answers(world)) == 1
    _assert_world_invariants(world)


async def _accepted_and_relayed(world: _World) -> str:
    """Return the room of a contact Bob accepted, where Alice's agent already wrote to Bob's."""
    record = await _ask(world)
    room_id = await _bob_accepts(world, record.id)
    # Bob's agent never admits Alice by access, yet her agent can name it as recipient there and so wake it.
    sent = await _matrix_message(
        world,
        "mind_alice",
        room_id,
        action="send",
        message="Free Friday?",
        recipient="mind_bob",
    )
    assert sent["status"] == "ok", sent
    [relay] = world.server.rooms[room_id].timeline
    assert relay.content["m.mentions"] == {"user_ids": [_account(world.paths, "mind_bob")]}
    return room_id


@pytest.mark.parametrize("via", ["tool", "page"])
@pytest.mark.parametrize(
    ("joining", "members_unreadable", "left"),
    [
        # Neither owner joined, so neither keeps an invitation to the room its agents left.
        (set(), False, (set(), set())),
        # Alice, who joined, keeps the room and its history, and Bob, who never joined, holds no invitation to it.
        ({OWNER}, False, ({OWNER}, set())),
        # Bob's agent, which created the room, cannot read who joined, so it withdraws nothing and removes no member.
        ({OWNER}, True, ({OWNER}, {CO_OWNER})),
    ],
)
async def test_a_removed_contact_takes_nothing_more_and_its_agents_leave(
    tmp_path: Path,
    joining: set[str],
    members_unreadable: bool,
    left: tuple[set[str], set[str]],
    via: str,
) -> None:
    """After Alice removes the contact, its agents are gone from the room and her agent's matrix_message sends nothing there.

    She removes it through her agent's tool or on the Connections page, with the same outcome.
    An owner who joined keeps the room and its history, and an owner who never joined no longer holds an invitation to it.
    """
    world = _world(tmp_path)
    room_id = await _accepted_and_relayed(world)
    for owner in joining:
        assert await world.server.membership(owner, room_id, "join")
    if members_unreadable:
        world.runtime.clients["mind_bob"].joined_members = AsyncMock(return_value=nio.JoinedMembersError("unavailable"))
    alice = (
        flow.tool_actor(_context(world.config, world.paths, "mind_alice", OWNER, world.runtime), "mind_alice")
        if via == "tool"
        else _portal(world.config, world.paths, world.runtime, OWNER)
    )

    await flow.remove_contact(alice, _stored(world.paths)[0].id)
    refused = await _matrix_message(world, "mind_alice", room_id, action="send", message="Still there?")

    assert refused["message"].endswith("was removed, so nothing more can be sent into its room")
    room = world.server.rooms[room_id]
    assert (room.members, room.invited) == left
    assert len(room.timeline) == 1
    _assert_world_invariants(world, stranded=frozenset(left[1]))


async def test_an_owner_accepts_and_removes_a_contact_on_the_connections_page(tmp_path: Path) -> None:
    """Bob accepts Alice's request and later removes the contact on the Connections page, never through his agent.

    The acceptance opens a room both agents join and tells Alice's agent in the thread she asked from; after the
    removal both agents are gone, Bob, who joined, keeps the room, and Alice, who never joined, holds no invitation.
    """
    world = _world(tmp_path)
    record = await _ask(world)
    bob = _portal(world.config, world.paths, world.runtime, CO_OWNER)

    accepted = await flow.accept_contact(bob, record.id, rules=None, tools=None, provenance=SYSTEM_OUTPUT)
    assert accepted.room_id is not None
    room = world.server.rooms[accepted.room_id]
    assert room.members == {_account(world.paths, "mind_alice"), _account(world.paths, "mind_bob")}
    assert len(_answers(world)) == 1
    _assert_world_invariants(world)
    assert await world.server.membership(CO_OWNER, accepted.room_id, "join")

    await flow.remove_contact(bob, record.id)

    assert [stored.status for stored in _stored(world.paths)] == ["removed"]
    assert (room.members, room.invited) == ({CO_OWNER}, set())
    _assert_world_invariants(world)


async def test_an_owner_who_joins_while_another_invitation_is_withdrawn_keeps_the_room(tmp_path: Path) -> None:
    """Bob joins while Alice's invitation to a removed contact's room is withdrawn, and his agent does not remove him."""
    world = _world(tmp_path)
    room_id = await _accepted_and_relayed(world)
    client = world.runtime.clients["mind_bob"]
    kick = client.room_kick.side_effect

    async def bob_joins_during_alices_withdrawal(kicked_room_id: str, user_id: str, **kick_args: object) -> object:
        if user_id == OWNER:
            assert await world.server.membership(CO_OWNER, kicked_room_id, "join")
        return await kick(kicked_room_id, user_id, **kick_args)

    client.room_kick.side_effect = bob_joins_during_alices_withdrawal
    alice = _context(world.config, world.paths, "mind_alice", OWNER, world.runtime)

    await flow.remove_contact(flow.tool_actor(alice, "mind_alice"), _stored(world.paths)[0].id)

    room = world.server.rooms[room_id]
    assert (room.members, room.invited) == ({CO_OWNER}, set())
    _assert_world_invariants(world)


@pytest.mark.parametrize(
    ("losing", "invited_meanwhile"),
    [
        # Bob's agent, which created the room, stays in it, so Bob's invitation stands until that agent leaves.
        ("mind_alice", {CO_OWNER}),
        # Bob's agent created the room, so it withdraws Bob's invitation before it leaves.
        ("mind_bob", set()),
    ],
)
async def test_removing_contacts_from_an_agent_ends_its_contact_for_both_sides(
    tmp_path: Path,
    losing: str,
    invited_meanwhile: set[str],
) -> None:
    """The agent that loses contacts leaves its contact's room, and neither agent sends anything more there.

    Once both agents have left, Alice, who joined, keeps the room, and Bob, who never joined, holds no invitation.
    """
    world = _world(tmp_path)
    room_id = await _accepted_and_relayed(world)
    assert await world.server.membership(OWNER, room_id, "join")
    data = _data()
    data["personal_agents"]["mind"]["users"] = {OWNERS[losing]: {"contacts": None}}
    world.config = _load(tmp_path, data, entries=[_personal(), _personal(CO_OWNER), _personal(CAROL)])

    # The reload reconciles the rooms of only the agent whose contacts changed.
    await _reconcile_rooms(world, losing)

    for name in ("mind_alice", "mind_bob"):
        refused = await _matrix_message(world, name, room_id, action="send", message="Still there?")
        assert refused["message"].endswith("was removed, so nothing more can be sent into its room"), name
    assert [stored.status for stored in _stored(world.paths)] == ["removed"]
    room = world.server.rooms[room_id]
    [staying] = {"mind_alice", "mind_bob"} - {losing}
    # The other agent stays in the removed contact's room, where it starts and sends nothing, until its own restart: an
    # accepted limitation in docs/dev/2026-11-01-agent-contacts-design.md.
    assert (room.members, room.invited) == ({_account(world.paths, staying), OWNER}, invited_meanwhile)

    # Its restart reconciles its rooms, and it leaves.
    await _reconcile_rooms(world, staying)
    assert (room.members, room.invited) == ({OWNER}, set())
    assert len(room.timeline) == 1
    _assert_world_invariants(world)


@pytest.mark.parametrize(
    ("removed", "invited_meanwhile"),
    [
        # Bob's agent created the room, so it withdraws Bob's invitation before it leaves.
        ("mind_bob", set()),
        # Bob's agent, which created the room, stays in it, so Bob's invitation stands until that agent leaves.
        ("mind_alice", {CO_OWNER}),
    ],
)
async def test_removing_an_agent_ends_its_contact_for_both_sides(
    tmp_path: Path,
    removed: str,
    invited_meanwhile: set[str],
) -> None:
    """A reload that removes an agent of a contact ends the contact as that agent leaves its rooms.

    The other agent sends nothing more there and leaves at its next reconcile, and adding the removed agent back would
    find no active contact. Alice, who joined, keeps the room, and Bob, who never joined, holds no invitation to it.
    """
    world = _world(tmp_path)
    room_id = await _accepted_and_relayed(world)
    assert await world.server.membership(OWNER, room_id, "join")

    # A reload removes an agent before it publishes the config without it, which here drops its roster entry.
    await _lifecycle(world, removed).leave_all_rooms(timeout_seconds=5)
    entries = [_personal(owner) for name, owner in OWNERS.items() if name != removed]
    world.config = _load(tmp_path, _data(), entries=entries)

    assert [stored.status for stored in _stored(world.paths)] == ["removed"]
    [staying] = {"mind_alice", "mind_bob"} - {removed}
    refused = await _matrix_message(world, staying, room_id, action="send", message="Still there?")
    assert refused["message"].endswith("was removed, so nothing more can be sent into its room")
    room = world.server.rooms[room_id]
    assert (room.members, room.invited) == ({_account(world.paths, staying), OWNER}, invited_meanwhile)

    # The other agent stays in the removed contact's room until its own restart reconciles its rooms, and it leaves.
    await _reconcile_rooms(world, staying)
    assert (room.members, room.invited) == ({OWNER}, set())
    assert len(room.timeline) == 1
    _assert_world_invariants(world)

    # Bringing the removed agent back keeps no room for the contact it left.
    restored = _load(tmp_path, _data(), entries=[_personal(owner) for owner in OWNERS.values()])
    assert contact_room_ids(restored, world.paths, removed) == frozenset()


async def test_a_slow_invitation_withdrawal_leaves_a_removed_agent_its_whole_leave_budget(tmp_path: Path) -> None:
    """The creator's withdrawals outlast the leave budget, and it still leaves its contact room."""
    world = _world(tmp_path)
    room_id = await _accepted_and_relayed(world)
    client = world.runtime.clients["mind_bob"]
    kick = client.room_kick.side_effect

    async def slow_kick(kicked_room_id: str, user_id: str, **kick_args: object) -> object:
        await asyncio.sleep(0.3)
        return await kick(kicked_room_id, user_id, **kick_args)

    client.room_kick.side_effect = slow_kick
    bot = world.runtime.bots["mind_bob"]
    change = bot.change_local_membership.side_effect

    async def yielding_change(changed_room_id: str, membership: str) -> bool:
        # A real membership command waits on the server, which is where an exhausted budget would cut it off.
        await asyncio.sleep(0)
        return await change(changed_room_id, membership)

    bot.change_local_membership.side_effect = yielding_change

    await _lifecycle(world, "mind_bob").leave_all_rooms(timeout_seconds=0.2)

    room = world.server.rooms[room_id]
    assert (room.members, room.invited) == ({_account(world.paths, "mind_alice")}, set())


async def test_an_unreadable_contacts_store_still_lets_a_removed_agent_leave_its_rooms(tmp_path: Path) -> None:
    """A removed agent that can neither end its contacts nor read them for invitations still leaves its contact room."""
    world = _world(tmp_path)
    room_id = await _accepted_and_relayed(world)
    room = world.server.rooms[room_id]
    invited = set(room.invited)
    _corrupt_store(world.paths)

    await _lifecycle(world, "mind_bob").leave_all_rooms(timeout_seconds=5)

    assert (room.members, room.invited) == ({_account(world.paths, "mind_alice")}, invited)


def _lifecycle(world: _World, name: str) -> BotRoomLifecycle:
    """Return the room lifecycle of an agent's bot on the world's server, configured for its home rooms."""
    deps = _room_lifecycle(world.config, world.paths, name).deps
    return BotRoomLifecycle(
        replace(
            deps,
            runtime=SimpleNamespace(client=world.runtime.clients[name], config=world.config),
            change_membership=world.runtime.bots[name].change_local_membership,
            get_configured_rooms=partial(sorted, HOME_ROOMS[name]),
        ),
    )


async def _reconcile_rooms(world: _World, name: str) -> None:
    """Leave the rooms nothing keeps an agent in, as a reload or restart does for each agent it reconciles."""
    await _lifecycle(world, name).leave_unconfigured_rooms()
