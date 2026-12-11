"""Plugin routes post notices, member notifications, or relays without using the caller's Matrix account.

A relay names its user as the original sender, so each agent it mentions answers that user under its access rules.
Relays and member notifications re-check the caller before sending. Nothing is posted from the caller's account.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from threading import Lock
from types import MappingProxyType, SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock, patch

import nio
import pytest
from fastapi import FastAPI, HTTPException, Request

from mindroom.api.app_state import ensure_app_state
from mindroom.api.client_sessions import client_session_store
from mindroom.api.config_lifecycle import ApiSnapshot, ApiState
from mindroom.config.access import ResponderAccessConfig
from mindroom.config.agent import AgentConfig, TeamConfig
from mindroom.config.main import Config
from mindroom.config.matrix import MindRoomUserConfig
from mindroom.config.models import ModelConfig
from mindroom.constants import (
    EXACT_MENTIONS_KEY,
    HOOK_MESSAGE_RECEIVED_DEPTH_KEY,
    HOOK_SOURCE_KEY,
    ORIGINAL_SENDER_KEY,
    ROUTER_AGENT_NAME,
    SOURCE_KIND_KEY,
    WAKE_MENTIONED_KEY,
)
from mindroom.contacts.parties import remote_party
from mindroom.event_journal.models import EventClass
from mindroom.hooks.context import HookContextSupport
from mindroom.hooks.registry import HookRegistry, HookRegistryState
from mindroom.logging_config import get_logger
from mindroom.matrix.journal_ingress import ingestion_timeline_views
from mindroom.matrix.state import update_matrix_state
from mindroom.matrix.users import AgentMatrixUser
from mindroom.matrix_content_keys import MEMBER_NOTIFICATION_CONTENT_KEY
from mindroom.orchestration.plugin_http_runtime import bind_room_members
from mindroom.plugin_http import (
    ClientUser,
    RoomMessenger,
    require_room_messenger,
    require_room_reader,
    stream_room_reader,
)
from mindroom.reactive_triggers.matching import is_reactive_trigger_event_content
from mindroom.response_admission import ResponseAdmissionGate, admitted_response_decision
from mindroom.thread_auto_reopen import extract_auto_reopen_reply
from mindroom.thread_utils import analyze_message_mentions
from mindroom.tool_system.plugins import PLUGIN_NAME_SCOPE_KEY
from tests.api.test_plugin_room_readers import ALICE, BOB, CAROL, OTHER_ROOM, ROOM, _joined, _state
from tests.bot_helpers import make_test_agent_bot
from tests.contacts.test_admission import DAVE_BRIDGE, _contact
from tests.contacts.test_admission import _setup as _contact_setup
from tests.identity_helpers import persist_entity_accounts
from tests.runtime_fixture_helpers import (
    bind_runtime_paths,
    make_conversation_reader_mock,
    runtime_paths_for,
    test_runtime_paths,
)
from tests.support.common import TEST_PASSWORD
from tests.support.delivery import delivered_matrix_side_effect
from tests.support.plugins import publish_test_plugins

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
    from pathlib import Path

    from mindroom.bot import AgentBot

PLUGIN = "asker"
ROUTER = "@mindroom_router:localhost"
OPEN = "@mindroom_open:localhost"
ALICES = "@mindroom_alices:localhost"
ELSEWHERE = "@mindroom_elsewhere:localhost"
CREW = "@mindroom_crew:localhost"
DAVE = "@dave:example.org"
BRIDGE_BOT = "@bridgebot:example.org"
INTERNAL_USER = "@internal_account:localhost"
RETIRED = "@old_responder:localhost"
REMOTE = "@remote:other.org"
MEMBERS = (ALICE, CAROL, BOB, ROUTER, OPEN, ALICES, CREW)
# Alice administers the room; posting a message takes level 50, which Carol has and Bob lacks.
POWER = {"users": {ALICE: 100, CAROL: 50, ROUTER: 100}, "events": {"m.room.message": 50}}


def _config(tmp_path: Path, reserved: Mapping[str, list[str]] | None = None) -> Config:
    """Return the room's agents and team, an agent outside it, and the loaded plugins ``reserved`` names.

    ``reserved`` maps each plugin to its reserved namespaces; by default ``asker`` and ``cards`` each reserve their own.
    Agent ``open`` answers anyone, ``alices`` only Alice, and the team ``crew`` holds both; ``asker`` serves the routes.
    """
    if reserved is None:
        reserved = {name: [f"com.example.{name}."] for name in (PLUGIN, "cards")}
    for name, namespaces in reserved.items():
        root = tmp_path / "plugins" / name
        root.mkdir(parents=True)
        manifest = {"name": name, "reserved_namespaces": namespaces}
        (root / "mindroom.plugin.json").write_text(json.dumps(manifest), encoding="utf-8")
    config = bind_runtime_paths(
        Config(
            agents={
                "open": AgentConfig(
                    display_name="Open",
                    rooms=[ROOM],
                    access=ResponderAccessConfig(users=["*"]),
                ),
                "alices": AgentConfig(
                    display_name="Alices",
                    rooms=[ROOM],
                    access=ResponderAccessConfig(current_room_members=False, members_of_rooms=[], users=[ALICE]),
                ),
                "elsewhere": AgentConfig(display_name="Elsewhere", rooms=["!other:example.org"]),
            },
            teams={"crew": TeamConfig(display_name="Crew", role="Both", agents=["open", "alices"], rooms=[ROOM])},
            models={"default": ModelConfig(provider="openai", id="test-model")},
            bot_accounts=[BRIDGE_BOT],
            mindroom_user=MindRoomUserConfig(username="internal_account"),
            plugins=[f"./plugins/{name}" for name in reserved],
        ),
        test_runtime_paths(tmp_path),
    )
    persist_entity_accounts(config, runtime_paths_for(config))
    publish_test_plugins(config, runtime_paths_for(config))
    return config


def _reader_client(user_id: str = ROUTER, *, joined: bool = True) -> SimpleNamespace:
    """A bot's client, the router's unless named, as room reads see it: joined to the room with ``MEMBERS`` and ``POWER``."""
    room = nio.MatrixRoom(ROOM, user_id)
    for member in MEMBERS:
        room.add_member(member, None, None)
    # The router holds the room's highest power, so it is the steward that reads the room while it runs.
    room.power_levels.users[ROUTER] = 100
    return SimpleNamespace(
        user_id=user_id,
        rooms={ROOM: room} if joined else {},
        joined_members=AsyncMock(return_value=_joined(ROOM, dict.fromkeys(MEMBERS))),
        room_get_state=AsyncMock(return_value=_state(power_levels=POWER)),
    )


def _router(config: Config, client: SimpleNamespace, name: str = ROUTER_AGENT_NAME) -> SimpleNamespace:
    """A running bot, the router's unless named, whose hook sender sends through ``client``."""
    runtime_paths = runtime_paths_for(config)
    support = HookContextSupport(
        runtime=SimpleNamespace(client=client, config=config),
        runtime_paths=runtime_paths,
        agent_name=name,
        hook_registry_state=HookRegistryState(HookRegistry.empty()),
        conversation_reader=make_conversation_reader_mock(),
        logger=get_logger("tests.plugin_room_messenger"),
    )
    gate = ResponseAdmissionGate()
    return SimpleNamespace(
        client=client,
        running=True,
        config=config,
        runtime_paths=runtime_paths,
        hook_context=support,
        admission_gate=gate,
        # A bot whose admission closed is stopping: nothing waits for it to reopen.
        new_work_admission_fence=partial(admitted_response_decision, gate, AsyncMock(return_value=False)),
    )


@dataclass
class _World:
    """A room with Alice, Carol and Bob, the router, and agents ``open`` and ``alices``, served by one API app."""

    config: Config
    app: FastAPI
    client: SimpleNamespace
    bots: dict[str, SimpleNamespace]
    tokens: list[str]

    def request(self, user_id: str | None, plugin: str = PLUGIN) -> Request:
        """A request to a route of ``plugin`` with the chosen session, or no credentials."""
        headers = []
        if user_id is not None:
            token = client_session_store(self.app).create(user_id).token
            self.tokens.append(token)
            headers = [(b"authorization", f"Bearer {token}".encode())]
        return Request(
            {
                "type": "http",
                "app": self.app,
                "headers": headers,
                PLUGIN_NAME_SCOPE_KEY: plugin,
            },
        )

    async def messenger(self, user_id: str | None, plugin: str = PLUGIN) -> RoomMessenger:
        """The messenger a route of ``plugin`` gets with the chosen session, or no credentials."""
        return await require_room_messenger(self.request(user_id, plugin), ROOM)


def _world(config: Config) -> _World:
    """The room, its router and agents, and the API app whose routes post there."""
    client = _reader_client()
    bots = {ROUTER_AGENT_NAME: _router(config, client)}
    for user_id in (OPEN, ALICES, CREW):
        name = user_id.removeprefix("@mindroom_").split(":")[0]
        bots[name] = _router(config, _reader_client(user_id), name)
    app = FastAPI()
    bind_room_members(app, bots)  # type: ignore[arg-type]
    ensure_app_state(app).embedded = SimpleNamespace(agent_bot=bots.get)  # type: ignore[assignment]
    return _World(config, app, client, bots, [])


@pytest.fixture
def world(tmp_path: Path) -> _World:
    """The room as ``_world`` serves it, with the default plugins of ``_config``."""
    return _world(_config(tmp_path))


@contextmanager
def _transport(event_id: str | None = "$sent") -> Iterator[AsyncMock]:
    """Capture what the router's hook sender sends; it delivers as ``event_id``, or fails when that is None."""
    transport = AsyncMock(side_effect=delivered_matrix_side_effect(event_id) if event_id else None, return_value=None)
    with patch("mindroom.hooks.sender.send_matrix_message", new=transport):
        yield transport


def _sent(transport: AsyncMock, client: object) -> dict[str, Any]:
    """The content of the one message the router sent, through ``client`` into the room."""
    transport.assert_awaited_once()
    sent_client, room_id, content = transport.await_args.args
    assert (sent_client, room_id) == (client, ROOM)
    return content


def _agent(config: Config, user_id: str) -> AgentBot:
    """The bot of the agent with ``user_id``, as it reads the room's messages."""
    name = user_id.removeprefix("@mindroom_").split(":")[0]
    bot = make_test_agent_bot(
        AgentMatrixUser(agent_name=name, user_id=user_id, display_name=name.title(), password=TEST_PASSWORD),
        config=config,
        runtime_paths=runtime_paths_for(config),
    )
    bot.client = AsyncMock(spec=nio.AsyncClient)
    bot.client.user_id = user_id
    bot.client.rooms = {}
    return bot


def _event(content: dict[str, Any], sender: str = ROUTER) -> nio.RoomMessageText:
    return nio.Event.parse_event(
        {
            "type": "m.room.message",
            "content": content,
            "sender": sender,
            "event_id": "$sent",
            "room_id": ROOM,
            "origin_server_ts": 1,
        },
    )


def _room() -> nio.MatrixRoom:
    room = nio.MatrixRoom(ROOM, ROUTER)
    for user_id in (ALICE, CAROL, BOB, ROUTER, OPEN, ALICES):
        room.add_member(user_id, None, None)
    room.members_synced = True
    return room


def _event_class(agent_id: str, content: dict[str, Any], sender: str = ROUTER) -> EventClass:
    """Whether an agent takes the message ``sender`` posted as work, or only as context, as it arrives live."""
    views = ingestion_timeline_views(
        room_id=ROOM,
        source=_event(content, sender).source,
        self_sender=agent_id,
        provenance=nio.TimelineEventProvenance.LIVE,
    )
    assert views is not None
    return views[0].event_class


def _answers(config: Config, agent_id: str, content: dict[str, Any], sender: str = ROUTER) -> tuple[str, bool]:
    """Who the agent's turn for the message runs as, and whether the agent's access rules let it answer them here."""
    bot = _agent(config, agent_id)
    facts = bot._ingress_validator.classify(_event(content, sender), room_id=ROOM)
    # A turn whose requester is the agent itself never starts, so its own post must run as someone else to be answered.
    assert facts.lane_requester_id != agent_id
    requester = facts.run_requester_id
    return requester, bot._turn_policy.can_reply_to_sender_in_room(requester, ROOM)


@pytest.mark.asyncio
async def test_notice_is_the_routers_and_wakes_no_agent(world: _World) -> None:
    """A notice is the router's own `m.notice`: it mentions no one, claims no requester, and no agent takes it as work.

    The room has the default `auto` reply mode, where a person's message with no mention reaches an agent.
    """
    messenger = await world.messenger(CAROL)

    with _transport() as transport:
        event_id = await messenger.notice("Build 12 finished", content={"com.example.asker.card": {"build": 12}})

    assert event_id == "$sent"
    content = _sent(transport, world.client)
    assert content["msgtype"] == "m.notice"
    assert content["body"] == "Build 12 finished"
    assert content["m.mentions"] == {"user_ids": []}
    assert content[EXACT_MENTIONS_KEY] is True
    assert content[SOURCE_KIND_KEY] == "hook"
    assert content[HOOK_SOURCE_KEY] == f"{PLUGIN}:http"
    assert content[HOOK_MESSAGE_RECEIVED_DEPTH_KEY] == 1
    assert ORIGINAL_SENDER_KEY not in content
    assert content["com.example.asker.card"] == {"build": 12}
    assert world.config.get_room_reply_mode(runtime_paths_for(world.config), ROOM) == "auto"
    assert _event_class(OPEN, content) is EventClass.CONTEXT_ONLY
    assert _answers(world.config, OPEN, content)[0] == ROUTER


@pytest.mark.asyncio
async def test_notify_members_sends_exact_human_mentions_without_claiming_the_caller(world: _World) -> None:
    """Duplicates do not count against the cap; the caller can be notified too, but names in the body do not count."""
    messenger = await world.messenger(CAROL)
    world.bots[ROUTER_AGENT_NAME].hook_context.conversation_reader.latest_thread_event_id.return_value = "$root"

    with _transport() as transport:
        event_id = await messenger.notify_members(
            f"Build 12 finished @room {OPEN}",
            mentions=iter([CAROL, ALICE] * 32),
            thread_id="$root",
            content={"com.example.asker.card": {"build": 12}},
        )

    assert event_id == "$sent"
    content = _sent(transport, world.client)
    assert content["msgtype"] == "m.text"
    assert content["body"] == f"Build 12 finished @room {OPEN}"
    assert content["m.mentions"] == {"user_ids": [CAROL, ALICE]}
    assert content[EXACT_MENTIONS_KEY] is True
    assert content[WAKE_MENTIONED_KEY] is False
    assert content[MEMBER_NOTIFICATION_CONTENT_KEY] is True
    assert ORIGINAL_SENDER_KEY not in content
    assert content["com.example.asker.card"] == {"build": 12}
    assert content["m.relates_to"]["rel_type"] == "m.thread"
    assert content["m.relates_to"]["event_id"] == "$root"
    assert is_reactive_trigger_event_content(content)
    assert extract_auto_reopen_reply(_event(content).source, sender_is_managed=lambda sender: sender == ROUTER) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["router", "single-responder", "thread-continuation"])
async def test_notify_members_projects_but_never_dispatches(world: _World, scenario: str) -> None:
    """Send through the plugin API, then admit and drain the actual wire event on each kind of listener."""
    room = _room()
    receiver = ROUTER if scenario == "router" else OPEN
    if scenario == "single-responder":
        room.remove_member(ALICES)
    bot = _agent(world.config, receiver)
    assert bot.client is not None
    bot.client.rooms[ROOM] = room
    store = bot.journal_principal()
    dispatcher = bot._journal_dispatcher

    thread_id = "$root" if scenario == "thread-continuation" else None
    if thread_id is not None:
        world.bots[ROUTER_AGENT_NAME].hook_context.conversation_reader.latest_thread_event_id.return_value = thread_id
        root = _event({"msgtype": "m.text", "body": "Earlier answer"}, OPEN).source | {
            "event_id": thread_id,
            "origin_server_ts": 0,
        }
        history = ingestion_timeline_views(
            room_id=ROOM,
            source=root,
            self_sender=receiver,
            provenance=nio.TimelineEventProvenance.HISTORY,
        )
        assert history is not None
        await store.admit(*history)

    messenger = await world.messenger(CAROL)
    with _transport() as transport:
        event_id = await messenger.notify_members("Build 12 finished", mentions=[ALICE], thread_id=thread_id)
    views = ingestion_timeline_views(
        room_id=ROOM,
        source=_event(_sent(transport, world.client)).source,
        self_sender=receiver,
        provenance=nio.TimelineEventProvenance.LIVE,
        sender_is_managed=dispatcher.sender_is_managed,
    )
    assert views is not None
    assert views[0].event_class is EventClass.CONTEXT_ONLY
    await store.admit(*views)
    assert not await store.is_pending(event_id)
    assert await dispatcher.drain_once() == 0
    page = await store.read_conversation(room_id=ROOM, thread_id=thread_id, limit=10)
    assert page.messages[-1].content["body"] == "Build 12 finished"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mentions",
    [[], ALICE, ALICE.encode(), [ALICE, 1], [f"@user{i}:example.org" for i in range(33)]],
    ids=["empty", "str", "bytes", "non-str-item", "too-many"],
)
async def test_notify_members_rejects_invalid_mention_lists(world: _World, mentions: Sequence[object]) -> None:
    """Reject malformed mention arguments and lists with too many distinct targets."""
    messenger = await world.messenger(CAROL)
    # Make all 33 users joined so the cap, not absence from the room, rejects the long list.
    if isinstance(mentions, list) and len(mentions) == 33:
        world.client.joined_members.return_value = _joined(ROOM, dict.fromkeys((*MEMBERS, *mentions)))
    with _transport() as transport, pytest.raises(HTTPException) as refused:
        await messenger.notify_members("hello", mentions=cast("Sequence[str]", mentions))
    assert refused.value.status_code == 400
    transport.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "target",
    [DAVE, "bad-id", "@room", OPEN, CREW, ROUTER, BRIDGE_BOT, INTERNAL_USER, RETIRED, REMOTE],
)
async def test_notify_members_mentions_only_joined_humans(tmp_path: Path, target: str) -> None:
    """A list with even one ineligible target is rejected, including known bots that are joined."""
    if target == REMOTE:
        config, paths = _contact_setup(tmp_path)
        config = bind_runtime_paths(config, paths)
        _contact(paths, requester=remote_party(REMOTE), room_id=ROOM)
    else:
        config = _config(tmp_path)
        paths = runtime_paths_for(config)
        update_matrix_state(
            paths,
            lambda state: state.add_account("agent_retired", "old_responder", None, domain="localhost"),
        )
    world = _world(config)
    joined = (*MEMBERS, BRIDGE_BOT, INTERNAL_USER, RETIRED, REMOTE)
    world.client.joined_members.return_value = _joined(ROOM, dict.fromkeys(joined))
    messenger = await world.messenger(CAROL)
    with _transport() as transport, pytest.raises(HTTPException) as refused:
        await messenger.notify_members("hello", mentions=[ALICE, target])
    assert refused.value.status_code == 400
    assert str(refused.value.detail).endswith(f"not {target}.")
    transport.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("remote_room", [ROOM, OTHER_ROOM])
async def test_human_members_matches_notification_targets(world: _World, tmp_path: Path, remote_room: str) -> None:
    """Include joined humans and their display names, excluding a remote agent only in its admitted room."""
    contacts_config, paths = _contact_setup(tmp_path)
    config = bind_runtime_paths(
        Config.model_validate(contacts_config.authored_model_dump() | world.config.authored_model_dump()),
        paths,
    )
    publish_test_plugins(config, paths)
    _contact(paths, requester=remote_party(REMOTE), room_id=remote_room)
    update_matrix_state(
        paths,
        lambda state: state.add_account("agent_retired", "old_responder", None, domain="localhost"),
    )
    world = _world(config)
    joined = dict.fromkeys((*MEMBERS, BRIDGE_BOT, INTERNAL_USER, RETIRED, REMOTE, DAVE_BRIDGE)) | {
        CAROL: "Carol",
        ALICE: "Alice in this room",
        DAVE_BRIDGE: "Dave (bridged)",
    }
    world.client.joined_members.return_value = _joined(ROOM, joined)
    request = world.request(CAROL)
    reader = await require_room_reader(request, ROOM)
    messenger = await require_room_messenger(request, ROOM)

    humans = reader.human_members()
    expected = {ALICE: "Alice in this room", CAROL: "Carol", BOB: None}
    if remote_room != ROOM:
        expected[REMOTE] = None
    expected[DAVE_BRIDGE] = "Dave (bridged)"
    assert isinstance(humans, MappingProxyType)
    assert list(humans.items()) == list(expected.items())
    with pytest.raises(TypeError):
        humans[ALICE] = "Another name"  # type: ignore[index]

    with _transport() as transport:
        await messenger.notify_members("hello", mentions=humans)
    assert _sent(transport, world.client)["m.mentions"] == {"user_ids": list(humans)}
    with _transport() as transport:
        for target in joined.keys() - humans.keys():
            with pytest.raises(HTTPException) as refused:
                await messenger.notify_members("hello", mentions=[target])
            assert (refused.value.status_code, refused.value.detail) == (
                400,
                f"A notification mentions only people in this room, not {target}.",
            )
        transport.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("running", "detail"),
    [(True, "No MindRoom agent is in this room."), (False, "No MindRoom agent is running; try again.")],
)
async def test_human_members_503_without_agent(world: _World, *, running: bool, detail: str) -> None:
    """Even with a joined roster, filtering needs a running steward in the room."""
    reader = await require_room_reader(world.request(CAROL), ROOM)
    for bot in world.bots.values():
        bot.running = running
        bot.client.rooms.clear()

    with pytest.raises(HTTPException) as refused:
        reader.human_members()
    assert (refused.value.status_code, refused.value.detail) == (503, detail)


@pytest.mark.asyncio
async def test_human_members_rechecks_bot_config_and_new_stream_roster(world: _World) -> None:
    """A reload changes eligibility on the next call; a new stream reader also rereads the joined roster."""
    paths = runtime_paths_for(world.config)
    state = ApiState(Lock(), ApiSnapshot(1, paths, runtime_config=world.config))
    ensure_app_state(world.app).api_state = state
    request = world.request(CAROL)
    world.client.joined_members.return_value = _joined(ROOM, {CAROL: "Carol", ALICE: "Alice", BRIDGE_BOT: "Bridge"})
    reader = await stream_room_reader(request, ClientUser(CAROL), ROOM)
    original = reader.human_members()
    assert original == {CAROL: "Carol", ALICE: "Alice"}

    reloaded = world.config.model_copy(update={"bot_accounts": [ALICE]})
    state.snapshot = ApiSnapshot(2, paths, runtime_config=reloaded)
    for bot in world.bots.values():
        bot.config = reloaded
    assert reader.human_members() == {CAROL: "Carol", BRIDGE_BOT: "Bridge"}

    world.client.joined_members.return_value = _joined(
        ROOM,
        {CAROL: "Carol again", ALICE: "Alice", BOB: None, BRIDGE_BOT: "Bridge"},
    )
    refreshed = await stream_room_reader(request, ClientUser(CAROL), ROOM)
    assert refreshed.human_members() == {CAROL: "Carol again", BOB: None, BRIDGE_BOT: "Bridge"}
    assert original == {CAROL: "Carol", ALICE: "Alice"}


@pytest.mark.asyncio
async def test_notify_members_needs_a_room_poster(world: _World) -> None:
    """Reading membership and power is not enough when no bot can post."""
    messenger = await world.messenger(CAROL)
    with (
        patch("mindroom.plugin_http.room_poster", return_value=None),
        _transport() as transport,
        pytest.raises(HTTPException) as refused,
    ):
        await messenger.notify_members("hello", mentions=[ALICE])
    assert (refused.value.status_code, refused.value.detail) == (503, "No MindRoom agent is in this room.")
    transport.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_relay_runs_as_its_user_for_exactly_the_agent_it_mentions(world: _World) -> None:
    """Carol's relay names her and wakes ``open`` for her; ``alices`` refuses her, and answers Alice's own relay."""
    messenger = await world.messenger(CAROL)

    with _transport() as transport:
        event_id = await messenger.relay(
            "@open what changed?",
            mentions=[OPEN],
            content={"com.example.asker.ask": {"n": 1}},
        )

    assert event_id == "$sent"
    content = _sent(transport, world.bots["open"].client)
    assert content["msgtype"] == "m.text"
    assert content["body"] == f"Sent for {CAROL}:\n\n{OPEN} what changed?"
    assert content[ORIGINAL_SENDER_KEY] == CAROL
    assert content["m.mentions"] == {"user_ids": [OPEN]}
    assert content[EXACT_MENTIONS_KEY] is True
    assert content[SOURCE_KIND_KEY] == "hook"
    assert content[HOOK_SOURCE_KEY] == f"{PLUGIN}:http"
    assert content[HOOK_MESSAGE_RECEIVED_DEPTH_KEY] == 1
    assert content["com.example.asker.ask"] == {"n": 1}
    assert _event_class(OPEN, content, OPEN) is EventClass.ACTIONABLE
    mentions = analyze_message_mentions(
        {"content": content},
        None,
        world.config,
        runtime_paths_for(world.config),
        room=_room(),
    )
    assert [agent.full_id for agent in mentions.mentioned_agents] == [OPEN]
    assert _answers(world.config, OPEN, content, OPEN) == (CAROL, True)
    assert _answers(world.config, ALICES, content, OPEN) == (CAROL, False)

    alices_messenger = await world.messenger(ALICE)
    with _transport() as transport:
        await alices_messenger.relay("@alices what changed?", mentions=[ALICES])
    assert _answers(world.config, ALICES, _sent(transport, world.bots["alices"].client), ALICES) == (ALICE, True)


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_relay_posted_by_first_mentioned_entity(world: _World) -> None:
    """With no owner account in the room, the first entity a relay mentions posts it, and each one mentioned answers."""
    del world.bots[ROUTER_AGENT_NAME]
    messenger = await world.messenger(ALICE)

    with _transport() as transport:
        await messenger.relay("@alices @open what changed?", mentions=[ALICES, OPEN])

    content = _sent(transport, world.bots["alices"].client)
    assert content["body"].startswith(f"Sent for {ALICE}:")
    assert content["m.mentions"] == {"user_ids": [ALICES, OPEN]}
    for agent_id in (ALICES, OPEN):
        assert _event_class(agent_id, content, ALICES) is EventClass.ACTIONABLE
        assert _answers(world.config, agent_id, content, ALICES) == (ALICE, True)


@pytest.mark.asyncio
async def test_notice_posted_by_room_poster(world: _World) -> None:
    """With one person, agents and no owner account in the room, the room's poster sends the notice."""
    del world.bots[ROUTER_AGENT_NAME]
    messenger = await world.messenger(CAROL)

    with _transport() as transport:
        await messenger.notice("Build 12 finished")

    # The poster is the joined agent or team with the lowest Matrix ID.
    assert _sent(transport, world.bots["alices"].client)["msgtype"] == "m.notice"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("running", "detail"),
    [(True, "No MindRoom agent is in this room."), (False, "No MindRoom agent is running; try again.")],
)
async def test_notice_503_without_agent(world: _World, *, running: bool, detail: str) -> None:
    """A notice in a room no running bot is in answers 503, and says whether any agent runs at all."""
    messenger = await world.messenger(CAROL)
    for bot in world.bots.values():
        bot.running = running
        bot.client.rooms = {}

    with _transport() as transport, pytest.raises(HTTPException) as refused:
        await messenger.notice("hello")

    assert (refused.value.status_code, refused.value.detail) == (503, detail)
    transport.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mentions",
    [[], [ALICE], [ELSEWHERE], [ROUTER], [OPEN, DAVE]],
    ids=["nobody", "a-person", "an-agent-outside-the-room", "the-router", "an-agent-and-a-stranger"],
)
async def test_relay_mentions_only_agents_and_teams_in_the_room(world: _World, mentions: list[str]) -> None:
    """A relay that would mention a person, an agent outside the room or the router, or no one, sends nothing."""
    messenger = await world.messenger(CAROL)

    with _transport() as transport, pytest.raises(HTTPException) as refused:
        await messenger.relay("hello", mentions=mentions)

    assert refused.value.status_code == 400
    transport.assert_not_awaited()


@pytest.mark.asyncio
async def test_relay_keeps_the_text_as_written_below_whom_it_is_sent_for(world: _World) -> None:
    """Text that opens with a Markdown block still renders as that block, in the thread the route names."""
    messenger = await world.messenger(CAROL)
    # The poster's conversation knows the thread by its root alone.
    world.bots["open"].hook_context.conversation_reader.latest_thread_event_id.return_value = "$root"

    with _transport() as transport:
        await messenger.relay("```python\nprint(1)\n```\nWhy?", mentions=[OPEN], thread_id="$root")

    content = _sent(transport, world.bots["open"].client)
    first, code, rest = content["formatted_body"].partition('</p>\n<pre><code class="language-python">')
    assert first.startswith("<p>Sent for ")
    assert code
    assert rest.endswith("</code></pre>\n<p>Why?</p>\n")
    assert content["m.relates_to"]["rel_type"] == "m.thread"
    assert content["m.relates_to"]["event_id"] == "$root"


@pytest.mark.asyncio
async def test_relay_may_wake_a_team_in_the_room_once(world: _World) -> None:
    """A team joined to the room is mentioned like an agent, and an entity named twice is mentioned once."""
    messenger = await world.messenger(CAROL)

    with _transport() as transport:
        await messenger.relay("@crew what changed?", mentions=[CREW, OPEN, CREW])

    assert _sent(transport, world.bots["crew"].client)["m.mentions"] == {"user_ids": [CREW, OPEN]}


def _expire(world: _World) -> None:
    client_session_store(world.app).clock = lambda: float("inf")


def _revoke(world: _World) -> None:
    for token in world.tokens:
        client_session_store(world.app).revoke(token)


def _revoke_while_the_room_is_read(world: _World) -> None:
    state = world.client.room_get_state.return_value

    async def read_and_revoke(*_args: object) -> nio.RoomGetStateResponse:
        _revoke(world)
        return state

    world.client.room_get_state.side_effect = read_and_revoke


def _leave(world: _World) -> None:
    world.client.joined_members.return_value = _joined(ROOM, dict.fromkeys((ALICE, BOB, ROUTER, OPEN)))


def _demote(world: _World) -> None:
    world.client.room_get_state.return_value = _state(power_levels={**POWER, "users": {ALICE: 100, ROUTER: 100}})


def _lose_membership_read(world: _World) -> None:
    world.client.joined_members.side_effect = RuntimeError("homeserver down")


def _lose_power_read(world: _World) -> None:
    world.client.room_get_state.side_effect = RuntimeError("homeserver down")


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["relay", "notify_members"])
@pytest.mark.parametrize(
    ("change", "status"),
    [
        (_expire, 401),
        (_revoke, 401),
        (_revoke_while_the_room_is_read, 401),
        (_leave, 403),
        (_demote, 403),
        (_lose_membership_read, 503),
        (_lose_power_read, 503),
    ],
    ids=[
        "session-expired",
        "session-revoked",
        "session-revoked-during-the-reads",
        "left-the-room",
        "lost-power-to-post",
        "membership-unreadable",
        "power-unreadable",
    ],
)
async def test_post_checks_its_user_again_before_it_sends(
    world: _World,
    kind: str,
    change: Callable[[_World], None],
    status: int,
) -> None:
    """An ended session, departure or lost power stops a send before revealing who else is joined."""
    messenger = await world.messenger(CAROL)
    change(world)

    # DAVE is not joined, so testing the target first would leak membership with a 400.
    pending = messenger.notify_members("hello", mentions=[DAVE]) if kind == "notify_members" else _post(messenger, kind)
    with _transport() as transport, pytest.raises(HTTPException) as refused:
        await pending

    assert refused.value.status_code == status
    transport.assert_not_awaited()


def _post(messenger: RoomMessenger, kind: str, content: dict[str, Any] | None = None) -> Awaitable[str]:
    """Post using the named method and supplied plugin content."""
    if kind == "notice":
        return messenger.notice("hello", content=content)
    if kind == "notify_members":
        return messenger.notify_members("hello", mentions=[ALICE], content=content)
    return messenger.relay("@open hello", mentions=[OPEN], content=content)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["notice", "relay", "notify_members"])
@pytest.mark.parametrize(
    "content",
    [
        {ORIGINAL_SENDER_KEY: ALICE},
        {MEMBER_NOTIFICATION_CONTENT_KEY: False},
        {"io.mindroom.exact_mentions": False},
        {"com.example.card": {"m.new_content": {ORIGINAL_SENDER_KEY: ALICE}}},
        {"com.example.cards": [{"io.mindroom.wake_mentioned": False}]},
        {"body": f"Sent for {ALICE}: hello"},
        {"msgtype": "m.text"},
        {"m.relates_to": {"rel_type": "m.replace", "event_id": "$alices_relay"}},
        {"m.new_content": {"msgtype": "m.text", "body": "forged"}},
        {"org.matrix.msc1767.text": "forged"},
        {"com.example.cards.card": {"approved": True}},
        {"com.example.asker.card": {"com.example.cards.card": {"approved": True}}},
        {"com.example.asker.card": {"chat.mindroom.call_failure": {"version": 1}}},
    ],
    ids=[
        "original-sender",
        "member-notification",
        "io-key",
        "nested",
        "in-a-list",
        "body",
        "msgtype",
        "edit",
        "new-content",
        "unstable",
        "another-plugins-key",
        "another-plugins-key-nested",
        "chat-client-key-nested",
    ],
)
async def test_content_holds_only_the_plugins_own_keys(world: _World, kind: str, content: dict[str, Any]) -> None:
    """A Matrix key, or a key MindRoom or another plugin reserves at any depth, is refused before anything is sent.

    So content a client passes through cannot say the message is someone else's, turn it into an edit of another, or
    forge another plugin's card.
    """
    messenger = await world.messenger(CAROL)

    with _transport() as transport, pytest.raises(HTTPException) as refused:
        await _post(messenger, kind, content)

    assert refused.value.status_code == 400
    transport.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("content", "detail"),
    [
        ({"m.relates_to": {}, "body": "different"}, "content must not set Matrix's own keys (body, m.relates_to)."),
        (
            {"com.example.asker.card": {"com.example.cards.card": True}},
            "content must not set keys MindRoom or another plugin reserves (com.example.cards.card).",
        ),
        ({"com.example.asker.card": {1: "not a string key"}}, "content keys must be strings."),
    ],
)
async def test_notice_content_error_detail(world: _World, content: dict[str, Any], detail: str) -> None:
    """Shared validation preserves the HTTP error contract for Matrix and plugin keys."""
    messenger = await world.messenger(CAROL)
    with _transport() as transport, pytest.raises(HTTPException) as refused:
        await messenger.notice("hello", content=content)
    assert (refused.value.status_code, refused.value.detail) == (400, detail)
    transport.assert_not_awaited()


# Plugins ``asker`` and ``twin`` share a namespace, ``twin`` reserves one more, and ``narrow`` a narrower one inside it.
_SHARED = {
    PLUGIN: ["com.example.shared."],
    "twin": ["com.example.shared.", "com.example.twin."],
    "narrow": ["com.example.shared.narrow."],
}


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["notice", "relay"])
@pytest.mark.parametrize("plugin", [PLUGIN, "twin"])
async def test_plugins_sharing_a_namespace_each_post_their_keys_in_it(tmp_path: Path, kind: str, plugin: str) -> None:
    """A namespace the posting plugin reserves is its own, though another loaded plugin reserves it as well."""
    world = _world(_config(tmp_path, _SHARED))
    messenger = await world.messenger(CAROL, plugin)

    with _transport() as transport:
        await _post(messenger, kind, {"com.example.shared.card": {"plugin": plugin}})

    poster = world.client if kind == "notice" else world.bots["open"].client
    assert _sent(transport, poster)["com.example.shared.card"] == {"plugin": plugin}


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["notice", "relay"])
@pytest.mark.parametrize(
    ("plugin", "key"),
    [
        (PLUGIN, "com.example.twin.card"),
        (PLUGIN, "com.example.shared.narrow.card"),
        ("narrow", "com.example.shared.narrow.card"),
    ],
    ids=["only-another-plugins", "narrower-inside-own", "own-inside-broader"],
)
async def test_sharing_a_namespace_leaves_the_others_refused(tmp_path: Path, kind: str, plugin: str, key: str) -> None:
    """A namespace only another plugin reserves stays refused, whether inside the poster's own or around it."""
    world = _world(_config(tmp_path, _SHARED))
    messenger = await world.messenger(CAROL, plugin)

    with _transport() as transport, pytest.raises(HTTPException) as refused:
        await _post(messenger, kind, {key: {}})

    assert refused.value.status_code == 400
    assert refused.value.detail == f"content must not set keys MindRoom or another plugin reserves ({key})."
    transport.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(("user_id", "status"), [(None, 401), (DAVE, 403)])
async def test_messenger_requires_a_joined_client_session(world: _World, user_id: str | None, status: int) -> None:
    """The route's dependency refuses a caller without a session or joined membership."""
    with pytest.raises(HTTPException) as refused:
        await world.messenger(user_id)

    assert refused.value.status_code == status


def _stop_open(world: _World) -> None:
    world.bots["open"].running = False


def _remove_open(world: _World) -> None:
    del world.bots["open"]


def _open_not_synced_into_the_room(world: _World) -> None:
    world.bots["open"] = _router(world.config, _reader_client(OPEN, joined=False), "open")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change",
    [_stop_open, _remove_open, _open_not_synced_into_the_room],
    ids=["stopped", "gone", "not-in-the-room"],
)
async def test_a_relay_needs_its_first_mentioned_entity_running(
    world: _World,
    change: Callable[[_World], None],
) -> None:
    """A relay whose first mentioned entity has no running bot in the room answers 503 and sends nothing."""
    messenger = await world.messenger(CAROL)
    change(world)

    with _transport() as transport, pytest.raises(HTTPException) as refused:
        await _post(messenger, "relay")

    assert refused.value.status_code == 503
    transport.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["notice", "relay"])
async def test_failed_send_answers_503(world: _World, kind: str) -> None:
    """A send Matrix does not deliver answers 503 rather than an event ID."""
    messenger = await world.messenger(CAROL)

    with _transport(None) as transport, pytest.raises(HTTPException) as refused:
        await _post(messenger, kind)

    assert refused.value.status_code == 503
    transport.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["notice", "relay"])
async def test_the_poster_is_held_while_it_posts_and_one_withdrawn_answers_503(world: _World, kind: str) -> None:
    """A reload cannot take the posting bot during the thread lookup; a closed client or a stopping bot answers 503."""
    messenger = await world.messenger(CAROL)
    poster = world.bots[ROUTER_AGENT_NAME if kind == "notice" else "open"]
    withdrawn_during_lookup: list[bool] = []

    async def look_up(**_: object) -> None:
        withdrawn_during_lookup.append(poster.admission_gate.close_if_idle())

    poster.hook_context.conversation_reader.latest_thread_event_id = AsyncMock(side_effect=look_up)
    with _transport() as transport:
        transport.side_effect = nio.LocalProtocolError("client closed")
        with pytest.raises(HTTPException) as closed:
            await _post(messenger, kind)
        poster.admission_gate.close()
        with pytest.raises(HTTPException) as stopping:
            await _post(messenger, kind)

    assert withdrawn_during_lookup == [False]
    assert (closed.value.status_code, stopping.value.status_code) == (503, 503)
    transport.assert_awaited_once()


@pytest.mark.asyncio
async def test_messages_go_through_the_router_running_when_they_are_sent(world: _World) -> None:
    """A router restarted after the route's check, as by a reload, sends with its new client; nothing keeps the old."""
    messenger = await world.messenger(CAROL)
    new_client = _reader_client()
    world.bots[ROUTER_AGENT_NAME] = _router(world.config, new_client)

    with _transport() as transport:
        await messenger.notice("hello")

    _sent(transport, new_client)
