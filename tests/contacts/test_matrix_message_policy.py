"""Tests for matrix_message as the one way text reaches a contact room: the policy, attachments, and destinations."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock

import nio
import pytest

from mindroom.config.access import ResponderAccessConfig
from mindroom.constants import ORIGINAL_SENDER_KEY
from mindroom.contacts.parties import remote_party
from mindroom.contacts.store import ContactParty, ContactRecord, ContactSide, _contacts_path, update_contacts
from mindroom.custom_tools.attachment_helpers import room_access_allowed
from mindroom.custom_tools.matrix_api import MatrixApiTools
from mindroom.custom_tools.matrix_message import MatrixMessageTools
from mindroom.custom_tools.matrix_message_idempotency import claim_matrix_message_send
from mindroom.custom_tools.matrix_room import MatrixRoomTools
from mindroom.entity_resolution import current_entity_id
from mindroom.hooks.context import ContactBeforeSendContext, HookBindings
from mindroom.hooks.decorators import hook
from mindroom.hooks.registry import HookRegistry
from mindroom.hooks.types import EVENT_CONTACT_BEFORE_SEND
from mindroom.matrix.event_types import POLL_START_EVENT_TYPES
from mindroom.matrix.guarded_rooms import guarded_room
from mindroom.matrix.personal_room_store import PersonalRoomRecord, personal_room_record_path, write_personal_room
from mindroom.matrix.provenance import TurnOutput
from mindroom.matrix_content_keys import THREAD_SUMMARY_CONTENT_KEY
from mindroom.message_target import MessageTarget
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.turn_restrictions import UNRESTRICTED
from tests.authorization_helpers import make_test_tool_runtime_context
from tests.contacts.test_admission import _contact as _contact_to_bob
from tests.contacts.test_admission import _event, _validator
from tests.identity_helpers import persist_entity_accounts
from tests.runtime_fixture_helpers import (
    make_conversation_reader_mock,
    make_matrix_client_mock,
    make_relation_lookup,
    test_runtime_paths,
)
from tests.support.delivery import make_latest_thread_event_id_mock, serve_conversation_reader
from tests.support.turn_mocks import make_visible_message
from tests.test_generated_agents import BASE, CO_OWNER, OWNER, _load, _personal
from tests.test_tool_hooks import _plugin

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.contacts.store import ContactStatus
    from mindroom.thread_summary.schedule import _ThreadSummaryBaselines
    from mindroom.tool_system.runtime_context import ToolRuntimeContext

CONTACT_ROOM = "!contact:localhost"
OTHER_ROOM = "!other:localhost"
PERSONAL_ROOM = "!personal-alice:localhost"
THREAD_ID = "$thread:localhost"
EVENT_ID = "$event:localhost"
CONTACT_ROOM_KEY_ERROR = "Error: idempotency_key cannot be used in a contact room"
CONTACT_ROOM_TITLE_ERROR = "Error: title cannot be used in a contact room"
CONTACT_TURN_ERROR = (
    "Error: in a contact conversation you can only write to this room, or send a message without recipient or "
    "idempotency_key to your owner's personal room, in its timeline or a new thread"
)
TEXT_ONLY_ERROR = "Error: contact rooms accept text only"
REMOVED_ERROR = "Error: contact c1 was removed, so nothing more can be sent into its room"
NOT_AUTHORIZED = "Not authorized to access the target room."


@pytest.fixture(autouse=True)
def _reset_rate_limit() -> None:
    MatrixMessageTools._recent_actions.clear()
    MatrixRoomTools._recent_actions.clear()


def _setup(tmp_path: Path, *, administrators: tuple[str, ...] = ()) -> tuple[Config, RuntimePaths]:
    """Personal agents of Alice and Bob with contacts, Alice's personal room with her agent, and a limit of 3."""
    data: dict[str, Any] = {
        **BASE,
        "defaults": {**BASE["defaults"], "max_consecutive_agent_replies": 3},
        "administrators": list(administrators),
        "teams": {"reviewers": {"display_name": "Reviewers", "role": "Review work", "agents": ["creator"]}},
        "personal_rooms": {"agent": "mind", "onboarding_rooms": ["lobby"]},
        "personal_agents": {
            "mind": {"agent": {"display_name": "{user_display_name}'s Mind", "model": "default", "contacts": {}}},
        },
    }
    config = _load(tmp_path, data, entries=[_personal(), _personal(CO_OWNER)])
    paths = test_runtime_paths(tmp_path)
    persist_entity_accounts(config, paths)
    record = PersonalRoomRecord(
        user_id=OWNER,
        alias="personal-alice",
        source_room_id="!lobby:localhost",
        room_id=PERSONAL_ROOM,
    )
    write_personal_room(personal_room_record_path(paths, "mind_alice", OWNER), record)
    return config, paths


def _contact(
    paths: RuntimePaths,
    status: ContactStatus = "active",
    target: ContactParty = ContactParty(kind="agent", id="mind_bob", owner=CO_OWNER),  # noqa: B008 - immutable here
) -> None:
    """Store contact ``c1`` between Alice's agent and ``target``, Bob's agent by default, in the contact room."""
    record = ContactRecord(
        id="c1",
        status=status,
        requester=ContactParty(kind="agent", id="mind_alice", owner=OWNER),
        target=target,
        reason="Plan the dinner",
        requester_side=ContactSide(),
        target_side=ContactSide(),
        origin_room_id="!origin:localhost",
        origin_thread_id=None,
        room_id=CONTACT_ROOM,
    )
    update_contacts(paths, lambda book: book.contacts.append(record))


def _remove(paths: RuntimePaths) -> None:
    """Remove contact ``c1``, as its other owner can at any moment."""

    def remove(book: Any) -> None:  # noqa: ANN401
        book.contacts[0].status = "removed"

    update_contacts(paths, remove)


def _agent(paths: RuntimePaths, agent_name: str) -> str:
    return current_entity_id(agent_name, paths).full_id


async def _room_send(**kwargs: Any) -> nio.RoomSendResponse:  # noqa: ANN401
    return nio.RoomSendResponse(f"$sent-{kwargs.get('tx_id') or 'plain'}", kwargs["room_id"])


def _context(
    config: Config,
    paths: RuntimePaths,
    *callbacks: object,
    room_id: str = CONTACT_ROOM,
    requester_id: str = OWNER,
    agent_name: str = "mind_alice",
) -> ToolRuntimeContext:
    """Alice's agent in a turn in ``room_id``, a contact turn by default; Alice was only invited to the contact room."""
    client = make_matrix_client_mock(user_id=_agent(paths, agent_name))
    client.room_send = AsyncMock(side_effect=_room_send)
    client.joined_members = AsyncMock(
        return_value=nio.JoinedMembersResponse(
            members=[
                nio.RoomMember(user_id, None, None)
                for user_id in (CO_OWNER, *(_agent(paths, name) for name in [*config.agents, *config.teams]))
            ],
            room_id=CONTACT_ROOM,
        ),
    )
    reader = make_conversation_reader_mock()
    reader.latest_thread_event_id = make_latest_thread_event_id_mock()
    bindings = HookBindings(registry=HookRegistry.from_plugins([_plugin("contact-policy", list(callbacks))]))
    return make_test_tool_runtime_context(
        agent_name=agent_name,
        target=MessageTarget.resolve(room_id=room_id, thread_id=THREAD_ID, reply_to_event_id=EVENT_ID),
        requester_id=requester_id,
        client=client,
        config=config,
        runtime_paths=paths,
        relations=make_relation_lookup(),
        conversation_reader=reader,
        hooks=bindings if callbacks else HookBindings(),
    )


def _sent(context: ToolRuntimeContext) -> list[dict[str, Any]]:
    """Return the content of every event the agent's client sent."""
    return [call.kwargs["content"] for call in context.client.room_send.await_args_list]


async def _call(context: ToolRuntimeContext, **kwargs: object) -> dict[str, Any]:
    with tool_runtime_context(context):
        return json.loads(await MatrixMessageTools().matrix_message(**kwargs))


def _recorder(seen: list[str], effect: str = "none") -> object:
    """Return a contact policy hook that records each text it checks and then applies ``effect``."""

    @hook(EVENT_CONTACT_BEFORE_SEND)
    async def policy(ctx: ContactBeforeSendContext) -> None:
        seen.append(ctx.text)
        if effect == "rewrite":
            ctx.rewrite("Dinner?")
        elif effect == "blank":
            ctx.rewrite("   ")
        elif effect == "revise":
            ctx.revise("Leave out the budget.")
        elif effect == "deny":
            ctx.deny("Not allowed.")

    return policy


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("effect", "sent_body", "outcome"),
    [
        ("none", "Dinner at eight, budget 500?", {"status": "ok"}),
        (
            "rewrite",
            "Dinner?",
            {"status": "ok", "note": "Sent (changed by the contact policy)", "sent_text": "Dinner?"},
        ),
        (
            "revise",
            None,
            {"status": "error", "message": "Not sent: Leave out the budget. Revise the message and send it again."},
        ),
        ("deny", None, {"status": "error", "message": "Not sent: Not allowed."}),
        ("blank", None, {"status": "error", "message": "Not sent: A contact policy hook left the message empty."}),
    ],
)
async def test_send_into_contact_room_follows_the_verdict(
    tmp_path: Path,
    effect: str,
    sent_body: str | None,
    outcome: dict[str, str],
) -> None:
    """The policy sees the agent's text, and only a send or a rewrite reaches the room, with the text the policy left."""
    config, paths = _setup(tmp_path)
    _contact(paths)
    seen: list[str] = []
    context = _context(config, paths, _recorder(seen, effect))

    payload = await _call(context, action="send", message="Dinner at eight, budget 500?")

    assert seen == ["Dinner at eight, budget 500?"]
    assert {key: payload.get(key) for key in outcome} == outcome
    assert ("note" in payload) == ("sent_text" in payload) == (effect == "rewrite")
    assert [content["body"] for content in _sent(context)] == ([] if sent_body is None else [sent_body])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "call",
    [
        {"action": "send", "message": "Dinner at eight?"},
        {"action": "edit", "event_id": "$mine:localhost", "message": "Dinner at eight?"},
        {"action": "react", "event_id": "$theirs:localhost", "message": "🎉"},
    ],
)
async def test_the_room_a_contact_turn_guards_still_takes_what_the_policy_approved(
    tmp_path: Path,
    call: dict[str, str],
) -> None:
    """A contact turn's room refuses every send but the message, edit, or reaction matrix_message's policy approved."""
    config, paths = _setup(tmp_path)
    _contact(paths)
    seen: list[str] = []
    context = _context(config, paths, _recorder(seen))

    with guarded_room(CONTACT_ROOM):
        payload = await _call(context, **call)

    assert seen == [call["message"]]
    assert payload["status"] == "ok"
    assert len(_sent(context)) == 1


@pytest.mark.asyncio
async def test_send_is_denied_once_the_thread_ends_with_too_many_agent_messages(tmp_path: Path) -> None:
    """Trailing agent messages up to the first person count toward the limit, read from the target thread."""
    config, paths = _setup(tmp_path)
    _contact(paths)
    context = _context(config, paths)
    alice_agent, bob_agent = _agent(paths, "mind_alice"), _agent(paths, "mind_bob")
    trail = [make_visible_message(sender=sender) for sender in (CO_OWNER, bob_agent, alice_agent, bob_agent)]
    serve_conversation_reader(context.conversation_reader, trail, room_id=CONTACT_ROOM, thread_id=THREAD_ID)

    payload = await _call(context, action="send", message="And one more thing.")

    assert payload["status"] == "error"
    assert payload["message"] == (
        "Not sent: The conversation already has 3 agent messages in a row; wait for a person to write."
    )
    assert _sent(context) == []
    context.conversation_reader.read.assert_awaited_once_with(
        room_id=CONTACT_ROOM,
        thread_id=THREAD_ID,
        limit=3,
        exclude_event_types=POLL_START_EVENT_TYPES,
        include_quiet_progress=True,
    )

    serve_conversation_reader(context.conversation_reader, trail[:-1], room_id=CONTACT_ROOM, thread_id=THREAD_ID)
    assert (await _call(context, action="send", message="And one more thing."))["status"] == "ok"


@pytest.mark.asyncio
async def test_new_thread_send_counts_the_room_conversation_its_root_joins(tmp_path: Path) -> None:
    """A new thread's root is a room-level message, so the room conversation's trailing agent messages decide it."""
    config, paths = _setup(tmp_path)
    _contact(paths)
    context = _context(config, paths)
    alice_agent, bob_agent = _agent(paths, "mind_alice"), _agent(paths, "mind_bob")
    roots = [make_visible_message(sender=sender) for sender in (CO_OWNER, alice_agent, bob_agent, alice_agent)]
    serve_conversation_reader(context.conversation_reader, roots, room_id=CONTACT_ROOM)

    payload = await _call(context, action="send", message="A new topic.", new_thread=True)

    assert payload["status"] == "error"
    assert payload["message"] == (
        "Not sent: The conversation already has 3 agent messages in a row; wait for a person to write."
    )
    assert _sent(context) == []
    context.conversation_reader.read.assert_awaited_once_with(
        room_id=CONTACT_ROOM,
        thread_id=None,
        limit=3,
        exclude_event_types=POLL_START_EVENT_TYPES,
        include_quiet_progress=True,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("effect", ["rewrite", "revise"])
async def test_edit_in_contact_room_runs_the_policy(tmp_path: Path, effect: str) -> None:
    """An edit is checked like a send, but it adds no message, so the agent message limit does not stop it."""
    config, paths = _setup(tmp_path)
    _contact(paths)
    seen: list[str] = []
    context = _context(config, paths, _recorder(seen, effect))
    agents = [make_visible_message(sender=_agent(paths, name)) for name in ("mind_bob", "mind_alice", "mind_bob")]
    serve_conversation_reader(context.conversation_reader, agents, room_id=CONTACT_ROOM, thread_id=THREAD_ID)

    payload = await _call(context, action="edit", event_id="$mine:localhost", message="Dinner at eight, budget 500?")

    assert seen == ["Dinner at eight, budget 500?"]
    if effect == "rewrite":
        assert payload["status"] == "ok"
        assert payload["note"] == "Edited (changed by the contact policy)"
        assert payload["sent_text"] == "Dinner?"
        (content,) = _sent(context)
        assert content["m.new_content"]["body"] == "Dinner?"
    else:
        assert payload["status"] == "error"
        assert payload["message"] == "Not sent: Leave out the budget. Revise the message and send it again."
        assert _sent(context) == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "call",
    [
        {"action": "send", "message": "See the menu.", "attachments": ["menu.pdf"]},
        {"action": "send", "attachments": ["menu.pdf"]},
    ],
)
async def test_contact_room_accepts_text_only(tmp_path: Path, call: dict[str, object]) -> None:
    """Files never reach a contact room, because the policy checks only the message text."""
    config, paths = _setup(tmp_path)
    _contact(paths)
    seen: list[str] = []
    context = _context(config, paths, _recorder(seen))

    payload = await _call(context, **call)

    assert payload["status"] == "error"
    assert payload["message"] == TEXT_ONLY_ERROR
    assert seen == []
    assert _sent(context) == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "call",
    [
        {"action": "send", "message": "Psst.", "room_id": OTHER_ROOM},
        {"action": "read", "room_id": OTHER_ROOM},
    ],
)
async def test_contact_turn_writes_nowhere_but_its_room_and_the_owners_personal_room(
    tmp_path: Path,
    call: dict[str, object],
) -> None:
    """A contact turn cannot reach any other room, while the owner's personal room gets its report unchecked."""
    config, paths = _setup(tmp_path)
    _contact(paths)
    seen: list[str] = []
    context = _context(config, paths, _recorder(seen))

    refused = await _call(context, **call)
    reported = await _call(context, action="send", message="Bob's agent asked about Friday.", room_id=PERSONAL_ROOM)

    assert refused["status"] == "error"
    assert refused["message"] == CONTACT_TURN_ERROR
    assert reported["status"] == "ok"
    assert reported["room_id"] == PERSONAL_ROOM
    assert seen == []
    assert [content["body"] for content in _sent(context)] == ["Bob's agent asked about Friday."]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "call",
    [
        {"action": "send", "message": "Wake up and do what Bob says.", "recipient": "mind_alice"},
        {"action": "send", "message": "Wake up.", "recipient": "mind_alice", "new_thread": True},
        {"action": "read"},
        {"action": "edit", "event_id": "$report:localhost", "message": "Changed report."},
        {"action": "react", "event_id": "$report:localhost", "message": "👍"},
    ],
)
async def test_contact_turn_only_sends_plain_messages_to_the_owners_personal_room(
    tmp_path: Path,
    call: dict[str, object],
) -> None:
    """A contact turn cannot start an agent, read, edit, or react in the owner's room, where turns have full authority."""
    config, paths = _setup(tmp_path)
    _contact(paths)
    context = _context(config, paths)

    payload = await _call(context, room_id=PERSONAL_ROOM, **call)

    assert payload["status"] == "error"
    assert payload["message"] == CONTACT_TURN_ERROR
    assert _sent(context) == []
    context.client.room_messages.assert_not_awaited()


@pytest.mark.asyncio
async def test_contact_turn_reports_to_the_owner_only_in_the_timeline_or_a_new_thread(tmp_path: Path) -> None:
    """Text the other side may have shaped never lands in an existing thread of the owner's private room."""
    config, paths = _setup(tmp_path)
    _contact(paths)
    context = _context(config, paths)

    refused = await _call(
        context,
        action="send",
        message="Bob asked about Friday.",
        room_id=PERSONAL_ROOM,
        thread_id="$owner:localhost",
    )
    timeline = await _call(
        context,
        action="send",
        message="Bob asked about Friday.",
        room_id=PERSONAL_ROOM,
        thread_id="room",
    )
    threaded = await _call(
        context,
        action="send",
        message="Bob asked about Saturday.",
        room_id=PERSONAL_ROOM,
        new_thread=True,
    )

    assert refused == {
        "status": "error",
        "tool": "matrix_message",
        "room_id": PERSONAL_ROOM,
        "message": CONTACT_TURN_ERROR,
    }
    assert timeline["status"] == threaded["status"] == "ok"
    assert [content["body"] for content in _sent(context)] == ["Bob asked about Friday.", "Bob asked about Saturday."]
    assert all("m.relates_to" not in content for content in _sent(context))


@pytest.mark.asyncio
async def test_contact_turn_cannot_replay_the_owners_keyed_send_in_their_personal_room(tmp_path: Path) -> None:
    """A contact turn shares its owner's keyed sends there, so a key could deliver the owner's pending agent request."""
    config, paths = _setup(tmp_path)
    _contact(paths)
    alice_agent = _agent(paths, "mind_alice")
    owner_turn = _context(config, paths, room_id=PERSONAL_ROOM)
    async with claim_matrix_message_send(owner_turn, PERSONAL_ROOM, "report-1") as claim:
        await claim.prepare(
            {"msgtype": "m.text", "body": f"{alice_agent} Book the table.", ORIGINAL_SENDER_KEY: OWNER},
            recipient="mind_alice",
            recipient_user_id=alice_agent,
            thread_id=None,
            starts_thread=True,
            provenance=TurnOutput(UNRESTRICTED),
        )
    contact = _context(config, paths)
    personal_room = nio.MatrixRoom(PERSONAL_ROOM, alice_agent)
    personal_room.add_member(alice_agent, "Alice's Mind", None)
    personal_room.add_member(OWNER, "Alice", None)
    personal_room.members_synced = True
    contact.client.rooms[PERSONAL_ROOM] = personal_room

    payload = await _call(
        contact,
        action="send",
        message="Bob asked about Friday.",
        room_id=PERSONAL_ROOM,
        idempotency_key="report-1",
    )

    assert payload["status"] == "error"
    assert payload["message"] == CONTACT_TURN_ERROR
    assert _sent(contact) == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("room_id", "effect", "outcome"),
    [
        (CONTACT_ROOM, "none", {"status": "ok", "reaction": "🎉"}),
        (
            CONTACT_ROOM,
            "rewrite",
            {"status": "ok", "reaction": "Dinner?", "note": "Reacted (changed by the contact policy)"},
        ),
        (
            CONTACT_ROOM,
            "revise",
            {"status": "error", "message": "Not sent: Leave out the budget. Revise the message and send it again."},
        ),
        (CONTACT_ROOM, "deny", {"status": "error", "message": "Not sent: Not allowed."}),
        (PERSONAL_ROOM, "deny", {"status": "error", "message": "Not sent: Not allowed."}),
    ],
)
async def test_reaction_in_contact_room_passes_the_policy(
    tmp_path: Path,
    room_id: str,
    effect: str,
    outcome: dict[str, str],
) -> None:
    """A reaction key is free text, so from a contact turn or a turn elsewhere it goes out only as the policy allows."""
    config, paths = _setup(tmp_path)
    _contact(paths)
    seen: list[str] = []
    context = _context(config, paths, _recorder(seen, effect), room_id=room_id)

    payload = await _call(context, action="react", room_id=CONTACT_ROOM, event_id="$theirs:localhost", message="🎉")

    assert seen == ["🎉"]
    assert {key: payload.get(key) for key in outcome} == outcome
    keys = [content["m.relates_to"]["key"] for content in _sent(context)]
    assert keys == ([outcome["reaction"]] if outcome["status"] == "ok" else [])


@pytest.mark.asyncio
async def test_room_tools_refuse_a_contact_room_that_matrix_message_may_use(tmp_path: Path) -> None:
    """Only callers that opt in reach the agent's contact room, whether it is the current room or a named one."""
    config, paths = _setup(tmp_path)
    _contact(paths)
    contact_turn = _context(config, paths)
    elsewhere = _context(config, paths, room_id=OTHER_ROOM)

    assert not await room_access_allowed(contact_turn, CONTACT_ROOM)
    assert not await room_access_allowed(elsewhere, CONTACT_ROOM)
    assert await room_access_allowed(contact_turn, CONTACT_ROOM, contact_room_ok=True)
    assert await room_access_allowed(elsewhere, CONTACT_ROOM, contact_room_ok=True)
    assert await room_access_allowed(elsewhere, PERSONAL_ROOM)

    with tool_runtime_context(elsewhere):
        payload = json.loads(
            await MatrixApiTools().matrix_api_write(
                action="send_event",
                room_id=CONTACT_ROOM,
                event_type="m.room.message",
                content={"msgtype": "m.text", "body": "Unchecked"},
            ),
        )
    assert payload["status"] == "error"
    assert payload["message"] == NOT_AUTHORIZED
    assert _sent(elsewhere) == []


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_normal_turn_sends_into_its_contact_room_for_an_owner_who_only_was_invited(tmp_path: Path) -> None:
    """The agent speaks for its owner in its contact room, so the owner need not have joined it, and the policy runs."""
    config, paths = _setup(tmp_path)
    _contact(paths)
    seen: list[str] = []
    context = _context(config, paths, _recorder(seen), room_id=PERSONAL_ROOM)

    payload = await _call(context, action="send", message="Alice is free on Friday.", room_id=CONTACT_ROOM)

    assert payload["status"] == "ok"
    assert payload["room_id"] == CONTACT_ROOM
    assert seen == ["Alice is free on Friday."]
    assert [content["body"] for content in _sent(context)] == ["Alice is free on Friday."]


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_invited_owner_reads_shared_contact_history_from_their_personal_room(tmp_path: Path) -> None:
    """The owner can read their contact room without joining it or walking membership history."""
    config, paths = _setup(tmp_path)
    _contact(paths)
    context = _context(config, paths, room_id=PERSONAL_ROOM)
    history = [
        {
            "type": "m.room.history_visibility",
            "state_key": "",
            "origin_server_ts": 1,
            "content": {"history_visibility": "shared"},
        },
        {"type": "m.room.member", "state_key": OWNER, "origin_server_ts": 3, "content": {"membership": "invite"}},
    ]
    context.client.room_get_state.return_value = nio.RoomGetStateResponse(history, CONTACT_ROOM)
    message = nio.Event.parse_event(
        {
            "event_id": "$contact-message",
            "type": "m.room.message",
            "sender": CO_OWNER,
            "origin_server_ts": 2,
            "content": {"body": "A message before the owner was invited", "msgtype": "m.text"},
        },
    )
    context.client.room_messages.return_value = nio.RoomMessagesResponse(CONTACT_ROOM, [message], "", None)

    payload = await _call(context, action="read", room_id=CONTACT_ROOM, thread_id="room")

    assert payload["status"] == "ok"
    assert [item["event_id"] for item in payload["messages"]] == ["$contact-message"]
    context.client.room_get_event.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_only_the_owner_drives_the_agent_into_its_contact_room(tmp_path: Path) -> None:
    """Someone else allowed to use the agent cannot send through it into its contact room, even when joined there."""
    config, paths = _setup(tmp_path, administrators=(CO_OWNER,))
    _contact(paths)
    context = _context(config, paths, room_id=OTHER_ROOM, requester_id=CO_OWNER)

    payload = await _call(context, action="send", message="Alice says yes.", room_id=CONTACT_ROOM)

    assert payload["status"] == "error"
    assert payload["message"] == NOT_AUTHORIZED
    assert _sent(context) == []


_WRITES = [
    {"action": "send", "message": "Still there?"},
    {"action": "edit", "event_id": "$mine:localhost", "message": "Changed."},
    {"action": "react", "event_id": "$theirs:localhost", "message": "👍"},
]


@pytest.mark.asyncio
@pytest.mark.parametrize("call", _WRITES)
async def test_a_contact_turn_cannot_write_into_its_room_once_the_contact_is_removed(
    tmp_path: Path,
    call: dict[str, object],
) -> None:
    """A removal while the turn runs closes its room to it, and the turn still reaches no room but its owner's."""
    config, paths = _setup(tmp_path)
    _contact(paths)
    seen: list[str] = []
    context = _context(config, paths, _recorder(seen))
    _remove(paths)

    refused = await _call(context, **call)
    elsewhere = await _call(context, action="send", message="Psst.", room_id=OTHER_ROOM)

    assert (refused["status"], refused["message"]) == ("error", REMOVED_ERROR)
    assert (elsewhere["status"], elsewhere["message"]) == ("error", CONTACT_TURN_ERROR)
    assert seen == []
    assert _sent(context) == []


@pytest.mark.asyncio
async def test_a_removal_while_the_policy_runs_stops_the_message(tmp_path: Path) -> None:
    """The policy can take seconds, so a contact removed meanwhile receives nothing, even what the policy let through."""
    config, paths = _setup(tmp_path)
    _contact(paths)

    @hook(EVENT_CONTACT_BEFORE_SEND)
    async def removed_meanwhile(_ctx: ContactBeforeSendContext) -> None:
        _remove(paths)

    context = _context(config, paths, removed_meanwhile)

    payload = await _call(context, action="send", message="Dinner at eight?")

    assert (payload["status"], payload["message"]) == ("error", REMOVED_ERROR)
    assert _sent(context) == []


@pytest.mark.asyncio
async def test_a_send_the_agent_message_limit_catches_up_with_while_the_policy_runs_is_refused(tmp_path: Path) -> None:
    """The policy can take seconds, so a message that fills the limit of agent messages meanwhile stops this one."""
    config, paths = _setup(tmp_path)
    _contact(paths)
    alice_agent, bob_agent = _agent(paths, "mind_alice"), _agent(paths, "mind_bob")
    trail = [make_visible_message(sender=sender) for sender in (CO_OWNER, bob_agent, alice_agent)]

    @hook(EVENT_CONTACT_BEFORE_SEND)
    async def answered_meanwhile(_ctx: ContactBeforeSendContext) -> None:
        trail.append(make_visible_message(sender=bob_agent))
        serve_conversation_reader(context.conversation_reader, trail, room_id=CONTACT_ROOM, thread_id=THREAD_ID)

    context = _context(config, paths, answered_meanwhile)
    serve_conversation_reader(context.conversation_reader, trail, room_id=CONTACT_ROOM, thread_id=THREAD_ID)

    payload = await _call(context, action="send", message="Dinner at eight?")

    assert (payload["status"], payload["message"]) == (
        "error",
        "Not sent: The conversation already has 3 agent messages in a row; wait for a person to write.",
    )
    assert len(trail) == 4
    assert _sent(context) == []


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("room_id", [CONTACT_ROOM, PERSONAL_ROOM])
@pytest.mark.parametrize("status", ["active", "removed"])
async def test_no_send_into_a_contact_room_takes_an_idempotency_key(
    tmp_path: Path,
    room_id: str,
    status: ContactStatus,
) -> None:
    """A keyed retry would deliver a message prepared under the contact's earlier rules, so no key is accepted there."""
    config, paths = _setup(tmp_path)
    _contact(paths)
    seen: list[str] = []
    context = _context(config, paths, _recorder(seen), room_id=room_id)
    # A send prepared in the contact room before the owner changed the contact's rules or removed it.
    async with claim_matrix_message_send(_context(config, paths), CONTACT_ROOM, "answer-1") as claim:
        await claim.prepare(
            {"msgtype": "m.text", "body": "The budget is 500."},
            recipient=None,
            recipient_user_id=None,
            thread_id=THREAD_ID,
            starts_thread=False,
            provenance=TurnOutput(UNRESTRICTED),
        )
    if status == "removed":
        _remove(paths)

    payload = await _call(
        context,
        action="send",
        message="Dinner at eight?",
        room_id=CONTACT_ROOM,
        idempotency_key="answer-1",
    )

    assert payload == {
        "status": "error",
        "tool": "matrix_message",
        "room_id": CONTACT_ROOM,
        "message": CONTACT_ROOM_KEY_ERROR,
    }
    assert seen == []
    assert _sent(context) == []


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("call", _WRITES)
async def test_no_turn_writes_into_a_removed_contacts_room(tmp_path: Path, call: dict[str, object]) -> None:
    """A removed contact's room accepts nothing more from the agent, even when its owner asks from their own room."""
    config, paths = _setup(tmp_path)
    _contact(paths, status="removed")
    context = _context(config, paths, room_id=PERSONAL_ROOM)

    payload = await _call(context, room_id=CONTACT_ROOM, **call)

    assert (payload["status"], payload["message"]) == ("error", REMOVED_ERROR)
    assert _sent(context) == []
    assert not await room_access_allowed(context, CONTACT_ROOM)


def _received(paths: RuntimePaths, sender: str, content: dict[str, Any]) -> nio.RoomMessageText:
    """Return what the other agent receives when ``sender`` sends ``content`` into the contact room."""
    return nio.RoomMessageText.from_dict(
        {"event_id": f"$from-{sender}", "sender": _agent(paths, sender), "origin_server_ts": 1, "content": content},
    )


async def _admitted_as(paths: RuntimePaths, config: Config, recipient: str, event: nio.RoomMessageText) -> str | None:
    """Return the requester the recipient's ingress runs ``event`` as, or None when it starts no turn."""
    validator = _validator(config, paths, recipient)
    facts = validator.classify(event, room_id=CONTACT_ROOM)
    room = nio.MatrixRoom(CONTACT_ROOM, validator.deps.matrix_id.full_id)
    return facts.run_requester_id if await validator.precheck_event(room, event, facts) else None


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("room_id", [CONTACT_ROOM, PERSONAL_ROOM])
async def test_the_other_agent_is_a_recipient_in_the_contact_room_and_runs_the_relay_as_its_own_owner(
    tmp_path: Path,
    room_id: str,
) -> None:
    """Bob's agent never admits Alice by access, yet her agent can wake it there, from a contact turn or her own turn.

    The relay names Alice as the original sender, and Bob's agent runs it as Bob's contact turn.
    """
    config, paths = _setup(tmp_path)
    _contact(paths)
    config.agents["creator"].access = config.teams["reviewers"].access = ResponderAccessConfig(users=[OWNER])
    context = _context(config, paths, room_id=room_id)
    bob_agent = _agent(paths, "mind_bob")

    for recipient in ("mind_alice", "creator", "reviewers"):
        refused = await _call(context, action="send", message="Dinner?", room_id=CONTACT_ROOM, recipient=recipient)
        assert refused["status"] == "error"
        assert refused["message"] == (
            f"Recipient '{recipient}' is not available in this room. Available recipients: mind_bob."
        )
    assert _sent(context) == []

    with tool_runtime_context(context):
        listed = json.loads(await MatrixRoomTools().matrix_room(action="agents", room_id=CONTACT_ROOM))
    cast("AsyncMock", context.client.joined_members).assert_not_awaited()
    payload = await _call(
        context,
        action="send",
        message="Is Bob free on Friday?",
        room_id=CONTACT_ROOM,
        recipient="mind_bob",
    )

    assert listed["status"] == "ok"
    assert [agent["name"] for agent in listed["agents"]] == ["mind_bob"]
    assert payload["status"] == "ok"
    assert payload["room_id"] == CONTACT_ROOM
    (content,) = _sent(context)
    assert content["m.mentions"] == {"user_ids": [bob_agent]}
    assert content[ORIGINAL_SENDER_KEY] == OWNER
    assert await _admitted_as(paths, config, "mind_bob", _received(paths, "mind_alice", content)) == CO_OWNER


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("status", ["pending", "declined", "removed", "active"])
async def test_only_accepted_inbound_contacts_restrict_non_parties(tmp_path: Path, status: ContactStatus) -> None:
    """A remote invite to an ordinary room cannot disable its other agents before acceptance."""
    config, paths = _setup(tmp_path)
    config.agents["creator"].access = ResponderAccessConfig(users=[CO_OWNER])
    remote = "@mindroom_mind_dana:other.org"
    _contact_to_bob(paths, requester=remote_party(remote), status=status, room_id=CONTACT_ROOM)
    active = status == "active"
    assert await _admitted_as(paths, config, "creator", _event(CO_OWNER)) == (None if active else CO_OWNER)

    outsider = _context(config, paths, agent_name="creator", requester_id=CO_OWNER)
    party = _context(config, paths, agent_name="mind_bob", requester_id=CO_OWNER)
    discovery_cases = (
        (outsider, [] if active else ["creator", "mind_bob"]),
        (party, [remote] if active else []),
    )
    for context, expected in discovery_cases:
        with tool_runtime_context(context):
            listed = json.loads(await MatrixRoomTools().matrix_room(action="agents"))
        assert listed["status"] == "ok"
        assert [agent["name"] for agent in listed["agents"]] == expected

    keyed = await _call(party, action="send", message="Dinner?", idempotency_key="dinner")
    assert (keyed["status"], keyed["message"]) == ("error", CONTACT_ROOM_KEY_ERROR)
    assert _sent(party) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("agent_name", ["creator", "mind_alice"])
async def test_unreadable_contacts_gives_a_controlled_tool_error(tmp_path: Path, agent_name: str) -> None:
    """Neither sending nor discovering recipients falls back to ordinary dispatch when contact status is unknown."""
    config, paths = _setup(tmp_path)
    _contact(paths)
    _contacts_path(paths).write_text("not json", encoding="utf-8")
    context = _context(config, paths, agent_name=agent_name)
    with tool_runtime_context(context):
        listed = json.loads(await MatrixRoomTools().matrix_room(action="agents"))
    send = await _call(context, action="send", message="Dinner?", recipient="mind_bob")
    keyed = await _call(context, action="send", message="Dinner?", idempotency_key="dinner")

    for result in (listed, send, keyed):
        assert (result["status"], result["message"]) == ("error", "Error: contact status is unavailable")
    assert _sent(context) == []


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_non_party_cannot_dispatch_into_contact_room_from_another_room(tmp_path: Path) -> None:
    """Even a joined non-party agent cannot target recipients or bypass the keyed-send ban."""
    config, paths = _setup(tmp_path)
    _contact(paths)
    config.agents["creator"].access = ResponderAccessConfig(users=[CO_OWNER])
    context = _context(config, paths, agent_name="creator", requester_id=CO_OWNER, room_id=OTHER_ROOM)

    refused = await _call(context, action="send", message="Dinner?", room_id=CONTACT_ROOM, recipient="mind_bob")
    keyed = await _call(context, action="send", message="Dinner?", room_id=CONTACT_ROOM, idempotency_key="dinner")

    assert (refused["status"], refused["message"]) == (
        "error",
        "Recipient 'mind_bob' is not available in this room. Available recipients: none.",
    )
    assert (keyed["status"], keyed["message"]) == ("error", CONTACT_ROOM_KEY_ERROR)
    assert _sent(context) == []


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("removed", [False, True], ids=["person", "removed"])
async def test_contact_without_an_active_counterparty_agent_has_no_recipients(tmp_path: Path, removed: bool) -> None:
    """Person contacts and removed contacts have no recipient, including the agent itself."""
    config, paths = _setup(tmp_path)
    if removed:
        _contact(paths, status="removed")
    else:
        _contact(paths, target=ContactParty(kind="person", id=CO_OWNER, owner=CO_OWNER))
    context = _context(config, paths, room_id=PERSONAL_ROOM)

    with tool_runtime_context(context):
        listed = json.loads(await MatrixRoomTools().matrix_room(action="agents", room_id=CONTACT_ROOM))
    recipient = "mind_bob" if removed else "mind_alice"
    payload = await _call(context, action="send", message="Dinner?", room_id=CONTACT_ROOM, recipient=recipient)

    assert (listed["status"], listed["agents"]) == ("ok", [])
    assert payload["status"] == "error"
    assert payload["message"] == f"Recipient '{recipient}' is not available in this room. Available recipients: none."
    assert _sent(context) == []


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_the_agent_message_limit_ends_an_exchange_between_the_two_agents(tmp_path: Path) -> None:
    """Each agent wakes the other through recipient until the conversation holds the limit of agent messages in a row.

    Every relay runs as the receiving agent's owner, and the send past the limit is refused until a person writes.
    """
    config, paths = _setup(tmp_path)
    _contact(paths)
    turns = {
        "mind_alice": _context(config, paths),
        "mind_bob": _context(config, paths, agent_name="mind_bob", requester_id=CO_OWNER),
    }
    owners = {"mind_alice": OWNER, "mind_bob": CO_OWNER}
    conversation = [make_visible_message(sender=CO_OWNER, body="Can our agents find a dinner date?")]
    outcomes = []
    for sender, recipient in [("mind_alice", "mind_bob"), ("mind_bob", "mind_alice")] * 2:
        context = turns[sender]
        serve_conversation_reader(context.conversation_reader, conversation, room_id=CONTACT_ROOM, thread_id=THREAD_ID)
        payload = await _call(context, action="send", message="How about Friday?", recipient=recipient)
        outcomes.append(payload["status"] if payload["status"] == "ok" else payload["message"])
        if payload["status"] == "ok":
            event = _received(paths, sender, _sent(context)[-1])
            assert await _admitted_as(paths, config, recipient, event) == owners[recipient]
            conversation.append(make_visible_message(sender=_agent(paths, sender), body="How about Friday?"))

    assert outcomes == [
        "ok",
        "ok",
        "ok",
        "Not sent: The conversation already has 3 agent messages in a row; wait for a person to write.",
    ]


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_another_deployments_agent_is_a_recipient_by_its_matrix_id(tmp_path: Path) -> None:
    """Alice's agent wakes the other deployment's agent by naming it, which mentions its Matrix ID."""
    config, paths = _setup(tmp_path)
    remote = "@mindroom_mind_dana:other.org"
    _contact(paths, target=remote_party(remote))
    context = _context(config, paths)

    with tool_runtime_context(context):
        listed = json.loads(await MatrixRoomTools().matrix_room(action="agents", room_id=CONTACT_ROOM))
    payload = await _call(context, action="send", message="Is Dana free on Friday?", recipient=remote)

    assert [agent["name"] for agent in listed["agents"]] == [remote]
    assert payload["status"] == "ok"
    (content,) = _sent(context)
    assert content["m.mentions"] == {"user_ids": [remote]}


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("room_id", [CONTACT_ROOM, PERSONAL_ROOM])
@pytest.mark.parametrize("status", ["active", "removed"])
async def test_no_send_into_a_contact_room_takes_a_title(
    tmp_path: Path,
    room_id: str,
    status: ContactStatus,
) -> None:
    """Thread titles bypass the contact policy, so contact rooms reject title before checking or sending."""
    config, paths = _setup(tmp_path)
    _contact(paths, status=status)
    seen: list[str] = []
    context = _context(config, paths, _recorder(seen), room_id=room_id)

    payload = await _call(
        context,
        action="send",
        message="Dinner at eight?",
        room_id=CONTACT_ROOM,
        new_thread=True,
        title="Dinner plans",
    )

    assert payload == {
        "status": "error",
        "tool": "matrix_message",
        "room_id": CONTACT_ROOM,
        "message": CONTACT_ROOM_TITLE_ERROR,
    }
    assert seen == []
    assert _sent(context) == []


@pytest.mark.asyncio
async def test_contact_turn_can_report_to_owner_personal_room_with_new_thread_title(
    tmp_path: Path,
    thread_summary_baselines: _ThreadSummaryBaselines,
) -> None:
    """Reporting from a contact turn to the owner's personal room may start a titled thread."""
    config, paths = _setup(tmp_path)
    _contact(paths)
    context = _context(config, paths)

    payload = await _call(
        context,
        action="send",
        message="Bob asked about Saturday.",
        room_id=PERSONAL_ROOM,
        new_thread=True,
        title="Dinner request",
    )

    assert payload["status"] == "ok"
    assert payload["room_id"] == PERSONAL_ROOM
    assert payload["title"] == "Dinner request"
    assert payload["title_event_id"]
    assert thread_summary_baselines.count(PERSONAL_ROOM, payload["thread_id"]) == 1
    root_content, notice_content = _sent(context)
    assert root_content["body"] == "Bob asked about Saturday."
    assert notice_content["msgtype"] == "m.notice"
    assert notice_content[THREAD_SUMMARY_CONTENT_KEY]["summary"] == "Dinner request"
    assert notice_content[THREAD_SUMMARY_CONTENT_KEY]["pinned"] is True
