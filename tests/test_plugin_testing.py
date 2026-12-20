"""A plugin's own tests load it with `mindroom.plugin_testing` and drive its routes, tools and hooks as MindRoom does.

These tests import only the kit, the plugin API, pytest and the example plugin, as a plugin's tests would.
"""

from __future__ import annotations

import json
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest

from mindroom.plugin_api import (
    ROUTER_AGENT_NAME,
    AuthoredReply,
    IsolatedModelRoute,
    MessageReceivedContext,
    config_plugins,
    entity_directory,
)
from mindroom.plugin_testing import LoadedPlugin, TurnRefused, load_plugin

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Sequence

# Turn authorization stays as a deployment has it, without MindRoom's own test bypass.
pytestmark = pytest.mark.usefixtures("enforce_turn_authorization")

EXAMPLE = Path(__file__).parent / "fixtures" / "plugin_testing_example"
ROOM = "!lobby:example.org"
ALICE = "@alice:example.org"
BOB = "@bob:example.org"
CAROL = "@carol:example.org"
CONFIG = {"agents": {"helper": {"display_name": "Helper", "tools": ["greeter"], "access": {"users": [ALICE]}}}}
# An agent that admits the members of the room its config names by the key `lobby`.
HOST_CONFIG = {"agents": {"host": {"display_name": "Host", "tools": ["greeter"], "rooms": ["lobby"]}}}
SETTINGS = {"greeting": "Howdy"}
ROUTES = f"/api/plugins/greeter/rooms/{ROOM}"


_AUTHORED_ROUTE = IsolatedModelRoute(
    model_name="default",
    provider="openai",
    model_id="fixture",
    api="chat_completions",
    endpoint="http://127.0.0.1:1/v1/chat/completions",
)


def _recording_completion() -> tuple[list[str], Callable[[IsolatedModelRoute, str, Sequence[str]], Awaitable[str]]]:
    prompts: list[str] = []

    async def complete(_route: IsolatedModelRoute, prompt: str, _instructions: Sequence[str]) -> str:
        prompts.append(prompt)
        return "fake answer"

    return prompts, complete


def _entity_user_id(plugin: LoadedPlugin, name: str) -> str:
    (user_id,) = (
        user for user, entity in entity_directory(plugin.config, plugin.runtime_paths).items() if entity.name == name
    )
    return user_id


@pytest.fixture
def plugin(tmp_path: Path) -> Iterator[LoadedPlugin]:
    """The example plugin, loaded for the test, with no rooms yet."""
    with load_plugin(EXAMPLE, tmp_path, config=CONFIG, settings=SETTINGS) as loaded:
        yield loaded


def test_route_answers_a_signed_in_member_only(plugin: LoadedPlugin) -> None:
    """A member gets 200, no session 401, a non-member 403, a signed-out session 401, and a room no bot is in 503."""
    plugin.add_room(ROOM, members={ALICE: "Alice", BOB: "Bob"})
    alice = plugin.client(ALICE)

    assert alice.get(f"{ROUTES}/hello").json() == {"hello": ALICE}
    assert plugin.client().get(f"{ROUTES}/hello").status_code == 401
    assert plugin.client(CAROL).get(f"{ROUTES}/hello").status_code == 403
    assert alice.get("/api/plugins/greeter/rooms/!unknown:example.org/hello").status_code == 503
    plugin.sign_out(ALICE)
    assert alice.get(f"{ROUTES}/hello").status_code == 401


def test_a_route_posts_as_the_rooms_poster_and_streams_to_a_member(plugin: LoadedPlugin) -> None:
    """`RoomMessenger` posts land in the room's `sent`, a relay to a person is refused, and a stream ends at sign-out.

    A client keeps working after a `with` block of its own, and its streams still end when its user signs out.
    """
    helper = _entity_user_id(plugin, "helper")
    room = plugin.add_room(ROOM, members={ALICE: "Alice", helper: "Helper"})

    with plugin.client(ALICE) as alice:
        posted = alice.post(f"{ROUTES}/notice")
        relayed = alice.post(f"{ROUTES}/relay", params={"mention": helper})
        relayed_to_a_person = alice.post(f"{ROUTES}/relay", params={"mention": ALICE})
        with alice.websocket_connect(f"{ROUTES}/stream") as stream:
            greeting = stream.receive_text()
    with alice.websocket_connect(f"{ROUTES}/stream") as stream:
        stream.receive_text()
        plugin.sign_out(ALICE)
        ended = stream.receive()

    assert (posted.status_code, relayed.status_code, relayed_to_a_person.status_code) == (200, 200, 400)
    assert [(sent.text, sent.source, sent.mentions) for sent in room.sent] == [
        (f"{ALICE} says hello", "greeter:http", []),
        (f"Sent for {ALICE}:\n\nhello", "greeter:http", [helper]),
    ]
    assert greeting == f"hello {ALICE}"
    assert (ended["type"], ended["code"]) == ("websocket.close", 4401)


def test_a_route_reads_the_room_as_set_up(plugin: LoadedPlugin) -> None:
    """A route reads the room as set up; the kit's rooms take no state writes, so a thread mode its admin sets is 503."""
    helper = _entity_user_id(plugin, "helper")
    plugin.add_room(
        ROOM,
        members={ALICE: "Alice", BOB: "Bob", helper: "Helper"},
        power_levels={"users": {ALICE: 100}},
        history_visibility="joined",
    )

    about = {user: plugin.client(user).get(f"{ROUTES}/about").json() for user in (ALICE, BOB)}
    set_mode = plugin.client(ALICE).post(f"{ROUTES}/thread-mode")

    assert about[ALICE] == {
        "direct": False,
        "admin": True,
        "history": "joined",
        "human_members": {ALICE: "Alice", BOB: "Bob"},
        "agents": ["helper"],
        "thread_mode": None,
    }
    assert (about[BOB]["admin"], about[BOB]["agents"]) == (False, [])
    assert (set_mode.status_code, set_mode.json()) == (
        503,
        {"detail": "The room did not take its thread mode; try again."},
    )
    assert plugin.client(ALICE).get(f"{ROUTES}/about").json()["thread_mode"] is None


def test_route_reads_verified_plaintext_power(plugin: LoadedPlugin) -> None:
    """A room added with the public test kit supplies the state needed to verify its power."""
    plugin.add_room(ROOM, members={ALICE: "Alice", BOB: "Bob"}, power_levels={"users": {ALICE: 100}})
    for user, admin in ((ALICE, True), (BOB, False)):
        response = plugin.client(user).get(f"{ROUTES}/plaintext-power")
        assert (response.status_code, response.json()) == (200, admin)


def test_a_room_is_direct_as_running_agents_tell_and_no_load_sees_another_ones_answer(tmp_path: Path) -> None:
    """A room its members joined as a direct message is one, as is one person alone with an agent; loads never share."""
    cases = [
        ({ALICE: "Alice", BOB: "Bob"}, True, True),
        ({ALICE: "Alice", BOB: "Bob"}, False, False),
        ({ALICE: "Alice"}, False, True),
    ]
    for index, (people, direct, expected) in enumerate(cases):
        with load_plugin(EXAMPLE, tmp_path / str(index), config=CONFIG, settings=SETTINGS) as plugin:
            helper = _entity_user_id(plugin, "helper")
            plugin.add_room(ROOM, members={**people, helper: "Helper"}, direct=direct)

            assert plugin.client(ALICE).get(f"{ROUTES}/about").json()["direct"] is expected


def test_a_rooms_bots_are_the_entities_among_its_members_and_no_owner_runs_unasked(plugin: LoadedPlugin) -> None:
    """Beside the kit's own reader, the bots are the agents rooms list as members, and the owner only once one lists it."""
    ids = {entity.name: user for user, entity in entity_directory(plugin.config, plugin.runtime_paths).items()}

    plugin.add_room(ROOM, members={ALICE: "Alice", ids["helper"]: "Helper"})
    without_owner = set(plugin._bots)
    plugin.add_room("!owned:example.org", members={ALICE: "Alice", ids[ROUTER_AGENT_NAME]: "MindRoom"})

    assert without_owner == {"", "helper"}
    assert set(plugin._bots) == {"", "helper", ROUTER_AGENT_NAME}
    assert list(plugin._bots[ROUTER_AGENT_NAME].client.rooms) == ["!owned:example.org"]

    plugin.add_room(ROOM, members={ALICE: "Alice"})
    assert ROOM not in plugin._bots["helper"].client.rooms


@pytest.mark.asyncio
async def test_tool_call_answers_with_the_plugin_settings_and_the_gate_declines(plugin: LoadedPlugin) -> None:
    """An admitted sender's call returns the tool's value, which reads the settings; the gate hook declines a call."""
    plugin.add_room(ROOM, members={ALICE: "Alice", BOB: "Bob"})
    greeted = await plugin.call_tool("greeter", "greet", {"name": "Ann"}, agent="helper", sender=ALICE, room=ROOM)
    declined = await plugin.call_tool("greeter", "greet", {"name": "Stranger"}, agent="helper", sender=ALICE, room=ROOM)

    assert (greeted.status, greeted.value) == ("ok", "Howdy, Ann! (greeting 1)")
    assert declined.status == "declined"
    assert "Strangers are not greeted." in declined.failure_text


@pytest.mark.asyncio
async def test_a_tool_the_agent_lacks_or_one_that_needs_approval_is_refused(tmp_path: Path) -> None:
    """A tool or function the agent lacks raises `LookupError`, and a function that may need approval never runs."""
    config = {
        "agents": {
            **CONFIG["agents"],
            "quiet": {"display_name": "Quiet", "access": {"users": [ALICE]}},
        },
        "tool_approval": {"rules": [{"match": "greet", "action": "require_approval"}]},
    }
    with load_plugin(EXAMPLE, tmp_path, config=config, settings=SETTINGS) as plugin:
        plugin.add_room(ROOM, members={ALICE: "Alice"})

        with pytest.raises(LookupError, match="has no tool 'greeter'"):
            await plugin.call_tool("greeter", "greet", {"name": "Ann"}, agent="quiet", sender=ALICE, room=ROOM)
        with pytest.raises(LookupError, match="has no function 'wave'"):
            await plugin.call_tool("greeter", "wave", {}, agent="helper", sender=ALICE, room=ROOM)
        with pytest.raises(PermissionError, match="may need approval"):
            await plugin.call_tool("greeter", "greet", {"name": "Ann"}, agent="helper", sender=ALICE, room=ROOM)


@pytest.mark.asyncio
@pytest.mark.parametrize("asked", ["file", "coding", "filesystem"])
async def test_a_tool_is_called_by_any_name_its_toolkit_goes_by(tmp_path: Path, asked: str) -> None:
    """A plugin's test written before `file` and `coding` became `filesystem` still calls the agent's toolkit."""
    helper = {**CONFIG["agents"]["helper"], "tools": ["greeter", "coding"]}
    with load_plugin(EXAMPLE, tmp_path, config={"agents": {"helper": helper}}, settings=SETTINGS) as plugin:
        plugin.add_room(ROOM, members={ALICE: "Alice"})
        arguments = {"path": "note.txt", "content": "kept\n"}

        written = await plugin.call_tool(asked, "write_file", arguments, agent="helper", sender=ALICE, room=ROOM)
        read = await plugin.call_tool(asked, "read_file", {"path": "note.txt"}, agent="helper", sender=ALICE, room=ROOM)

    assert written.status == "ok"
    assert (read.status, read.value) == ("ok", "1| kept")


@pytest.mark.asyncio
async def test_a_member_of_a_room_the_agent_serves_is_admitted_by_its_room_key(tmp_path: Path) -> None:
    """An agent admits the members of the rooms its config names, found by the key the test gives a room."""
    with load_plugin(EXAMPLE, tmp_path, config=HOST_CONFIG, settings=SETTINGS) as plugin:
        plugin.add_room(ROOM, members={BOB: "Bob"}, key="lobby")

        greeted = await plugin.call_tool("greeter", "greet", {"name": "Ann"}, agent="host", sender=BOB, room=ROOM)

    assert greeted.status == "ok"


def test_a_route_lists_the_agents_a_room_grant_admits_before_any_turn(tmp_path: Path) -> None:
    """A route's agent list reads the room grants as running agents do for it, with no turn having read them first."""
    with load_plugin(EXAMPLE, tmp_path, config=HOST_CONFIG, settings=SETTINGS) as plugin:
        host = _entity_user_id(plugin, "host")
        plugin.add_room(ROOM, members={BOB: "Bob", host: "Host"}, key="lobby")

        about = plugin.client(BOB).get(f"{ROUTES}/about")

    assert (about.status_code, about.json()["agents"]) == (200, ["host"])


@pytest.mark.asyncio
async def test_a_member_of_a_room_never_added_with_its_key_is_refused(tmp_path: Path) -> None:
    """Without the room key, the agent's room grant admits no one, so the call is refused."""
    with load_plugin(EXAMPLE, tmp_path, config=HOST_CONFIG, settings=SETTINGS) as plugin:
        plugin.add_room(ROOM, members={BOB: "Bob"})

        with pytest.raises(TurnRefused):
            await plugin.call_tool("greeter", "greet", {"name": "Ann"}, agent="host", sender=BOB, room=ROOM)


@pytest.mark.asyncio
async def test_adding_a_grant_room_again_changes_whom_it_admits(tmp_path: Path) -> None:
    """Who joined or left a room the agent's grant names counts from the next decision, whatever other rooms exist."""
    # Another agent's room the test never adds keeps the grants unresolved, as a room no bot has joined does.
    config = {"agents": {**HOST_CONFIG["agents"], "other": {"display_name": "Other", "rooms": ["dev"]}}}
    public = "!public:example.org"
    with load_plugin(EXAMPLE, tmp_path, config=config, settings=SETTINGS) as plugin:
        plugin.add_room(ROOM, members={ALICE: "Alice"}, key="lobby")
        plugin.add_room(public, members={ALICE: "Alice", BOB: "Bob"})
        await plugin.fire("message:received", agent="host", sender=ALICE, room=public, body="hi")

        plugin.add_room(ROOM, members={BOB: "Bob"}, key="lobby")

        await plugin.fire("message:received", agent="host", sender=BOB, room=public, body="hi")
        with pytest.raises(TurnRefused):
            await plugin.fire("message:received", agent="host", sender=ALICE, room=public, body="hi")


@pytest.mark.asyncio
async def test_message_fires_the_hook_whose_send_lands_in_the_room(tmp_path: Path) -> None:
    """An admitted sender's message runs the `message:received` hook, which reads the room's state and answers there.

    In the agent's default thread mode the message roots a thread, which the answer joins; in room mode it stays at
    the room's level.
    """
    rooms, messages = [], []
    for thread_mode in ("thread", "room"):
        config = {"agents": {"helper": {**CONFIG["agents"]["helper"], "thread_mode": thread_mode}}}
        with load_plugin(EXAMPLE, tmp_path / thread_mode, config=config, settings=SETTINGS) as plugin:
            rooms.append(plugin.add_room(ROOM, members={ALICE: "Alice"}))
            message = await plugin.fire("message:received", agent="helper", sender=ALICE, room=ROOM, body="hi")
            assert isinstance(message, MessageReceivedContext)
            messages.append(message)

    threaded, room_level = (room.sent for room in rooms)
    assert [(sent.text, sent.source) for sent in threaded] == [("Got: hi (shared)", "greeter:message:received")]
    assert threaded[0].thread_id == messages[0].envelope.source_event_id
    assert [sent.thread_id for sent in room_level] == [None]


@pytest.mark.asyncio
async def test_hook_reads_room_state_event_senders(plugin: LoadedPlugin) -> None:
    """Membership keeps the member as sender; other state has a valid synthetic Matrix sender."""
    plugin.add_room(ROOM, members={ALICE: "Alice"}, power_levels={"users": {ALICE: 100}})
    ctx = await plugin.fire("message:received", agent="helper", sender=ALICE, room=ROOM, body="hi")
    assert isinstance(ctx, MessageReceivedContext)
    members = await ctx.query_room_state_events(ROOM, "m.room.member")
    assert members is not None
    assert set(members) == {ALICE}
    assert members[ALICE].sender == ALICE
    snapshot = await ctx.query_room_state_snapshot(
        ROOM,
        ["m.room.member", "m.room.power_levels", "m.room.history_visibility"],
    )
    assert snapshot is not None
    assert snapshot["m.room.member"] == members
    for event_type in ("m.room.power_levels", "m.room.history_visibility"):
        events = await ctx.query_room_state_events(ROOM, event_type)
        assert events is not None
        assert events[""].sender == "@plugin-testing-state:localhost"
        assert snapshot[event_type] == events


@pytest.mark.asyncio
async def test_each_event_returns_what_its_hooks_give_mindroom(plugin: LoadedPlugin) -> None:
    """Enrichment returns its items, a transform the changed draft, and observers and chained custom events run."""
    room = plugin.add_room(ROOM, members={ALICE: "Alice"})
    fire = {"agent": "helper", "sender": ALICE, "room": ROOM, "body": "hi"}
    items = await plugin.fire("message:enrich", **fire, target_entity_name="helper", target_member_names=None)
    draft = await plugin.fire(
        "message:before_response",
        **fire,
        response_text="Hello",
        response_kind="ai",
        tool_trace=None,
        extra_content=None,
    )
    final = await plugin.fire("message:final_response_transform", **fire, response_text="Hello", response_kind="ai")
    instructions = await plugin.fire("system:enrich", **fire, target_entity_name="helper", target_member_names=None)
    await plugin.fire(
        "message:after_response",
        **fire,
        response_text="Hello",
        response_event_id="$reply",
        delivery_kind="sent",
        response_kind="ai",
    )
    await plugin.fire("message:cancelled", **fire, failure_reason="stopped")
    waved = await plugin.fire(" greeter:waved ", **fire, payload={"times": 2}, source_plugin="greeter")

    assert [(item.key, item.text) for item in items] == [("greeting", f"Greet {ALICE} with Howdy.")]
    assert [(item.key, item.text) for item in instructions] == [("tone", "Be friendly.")]
    assert draft.response_text == final.response_text == "Hello -- the greeter"
    assert waved is None
    assert [sent.text for sent in room.sent] == [
        "Replied: Hello",
        "Cancelled: stopped",
        f"Waving back at {ALICE} for 2 waves",
    ]
    with pytest.raises(ValueError, match=r"not reaction:received"):
        await plugin.fire("reaction:received", **{**fire, "sender": BOB})


@pytest.mark.asyncio
async def test_authored_harness_refreshes_and_preserves_both_vetoes(plugin: LoadedPlugin) -> None:
    """The fake completion is called once only when both authorizer results still allow it."""
    plugin.add_room(ROOM, members={ALICE: "Alice"})
    prompts, complete = _recording_completion()

    helper = _entity_user_id(plugin, "helper")

    async def fire(body: str, mentioned: str) -> object:
        return await plugin.fire(
            "turn:authored",
            agent="helper",
            sender=ALICE,
            room=ROOM,
            body=body,
            mention_user_ids=(mentioned,),
            model_route=_AUTHORED_ROUTE,
            complete=complete,
        )

    assert await fire("allow", BOB) is None
    assert await fire("allow", helper) == AuthoredReply("2: fake answer")
    assert await fire("revoke", helper) == AuthoredReply("2: refused")
    assert prompts == ["allow"]


@pytest.mark.asyncio
async def test_authored_harness_never_offers_a_team(tmp_path: Path) -> None:
    """An explicitly granted team can answer normally but cannot receive an authored offer."""
    config = {
        **CONFIG,
        "teams": {
            "helpers": {"display_name": "Helpers", "role": "Help", "agents": ["helper"], "access": {"users": [ALICE]}},
        },
    }
    with load_plugin(EXAMPLE, tmp_path, config=config, settings=SETTINGS) as plugin:
        plugin.add_room(ROOM, members={ALICE: "Alice", BOB: "Bob"})
        assert await plugin.fire("turn:authored", agent="helpers", sender=ALICE, room=ROOM, body="hello") is None
        await plugin.fire("message:received", agent="helpers", sender=ALICE, room=ROOM, body="hello")
        with pytest.raises(TurnRefused):
            await plugin.fire("turn:authored", agent="helpers", sender=BOB, room=ROOM, body="hello")


@pytest.mark.asyncio
@pytest.mark.parametrize("grant", ["current", "cross", "static", "glob", "alias", "admin", "denied"])
async def test_authored_harness_requires_explicit_reply_access(tmp_path: Path, grant: str) -> None:
    """Only explicit grants offer the hook; room grants still admit ordinary calls and ordinary denial still raises."""
    access: dict[str, object] = {
        "current_room_members": grant == "current",
        "members_of_rooms": ["grant"] if grant == "cross" else [],
        "users": ["@al*:example.org"] if grant == "glob" else [ALICE] if grant in {"static", "alias"} else [],
    }
    sender = "@bridge:example.org" if grant == "alias" else ALICE
    agent = {**CONFIG["agents"]["helper"], "access": access, "rooms": ["grant"] if grant == "cross" else []}
    config = {
        "agents": {"helper": agent},
        "administrators": [ALICE] if grant == "admin" else [],
        "authorization": {"aliases": {ALICE: [sender]} if grant == "alias" else {}},
    }
    prompts, complete = _recording_completion()

    with load_plugin(EXAMPLE, tmp_path, config=config, settings=SETTINGS) as plugin:
        helper = _entity_user_id(plugin, "helper")
        plugin.add_room(ROOM, members={sender: "Alice", helper: "Helper"})
        if grant == "cross":
            plugin.add_room("!grant:example.org", key="grant", members={ALICE: "Alice", helper: "Helper"})
        fire = {"agent": "helper", "sender": sender, "room": ROOM, "body": "hello"}

        async def authored() -> object:
            return await plugin.fire(
                "turn:authored",
                **fire,
                mention_user_ids=(helper,),
                model_route=_AUTHORED_ROUTE,
                complete=complete,
            )

        if grant == "denied":
            with pytest.raises(TurnRefused):
                await authored()
        else:
            items = await plugin.fire("message:enrich", **fire, target_entity_name="helper", target_member_names=None)
            assert [item.text for item in items] == [f"Greet {ALICE} with Howdy."]
            if grant in {"current", "cross"}:
                assert await authored() is None
            else:
                assert await authored() == AuthoredReply("2: fake answer")

    assert prompts == (["hello"] if grant in {"static", "glob", "alias", "admin"} else [])


@pytest.mark.asyncio
async def test_a_sender_the_agent_does_not_admit_is_refused_and_nothing_runs(plugin: LoadedPlugin) -> None:
    """Bob, whom the agent's access does not admit, and Alice outside the room are refused a call and a message."""
    room = plugin.add_room(ROOM, members={ALICE: "Alice", BOB: "Bob"})
    plugin.add_room("!elsewhere:example.org", members={BOB: "Bob"})

    for sender, room_id in ((BOB, ROOM), (ALICE, "!elsewhere:example.org"), (ALICE, "!unknown:example.org")):
        with pytest.raises(TurnRefused):
            await plugin.call_tool("greeter", "greet", {"name": "Ann"}, agent="helper", sender=sender, room=room_id)
        with pytest.raises(TurnRefused):
            await plugin.fire("message:received", agent="helper", sender=sender, room=room_id, body="hi")
    greeted = await plugin.call_tool("greeter", "greet", {"name": "Ann"}, agent="helper", sender=ALICE, room=ROOM)

    assert room.sent == []
    assert greeted.value == "Howdy, Ann! (greeting 1)"


@pytest.mark.asyncio
async def test_a_bridge_alias_is_its_person_and_an_agent_sends_nothing(tmp_path: Path) -> None:
    """A sender's bridge alias reaches hooks as the person it stands for, and an agent's account cannot be a sender."""
    telegram = "@telegram_42:example.org"
    config = {**CONFIG, "authorization": {"aliases": {ALICE: [telegram]}}}
    with load_plugin(EXAMPLE, tmp_path, config=config, settings=SETTINGS) as plugin:
        helper = _entity_user_id(plugin, "helper")
        plugin.add_room(ROOM, members={telegram: "Alice on Telegram", helper: "Helper"})
        fire = {"agent": "helper", "room": ROOM, "body": "hi"}

        items = await plugin.fire(
            "message:enrich",
            sender=telegram,
            **fire,
            target_entity_name="helper",
            target_member_names=None,
        )
        with pytest.raises(ValueError, match="from people"):
            await plugin.fire("message:received", sender=helper, **fire)

    assert [item.text for item in items] == [f"Greet {ALICE} with Howdy."]


def test_the_block_restores_the_published_plugins_and_their_modules(tmp_path: Path) -> None:
    """Once the block ends, the plugin modules in `sys.modules` are those before it, and the plugin is not loaded."""

    def plugin_modules() -> dict[str, object]:
        return {name: module for name, module in sys.modules.items() if name.startswith("mindroom_plugin_")}

    before = plugin_modules()
    with load_plugin(EXAMPLE, tmp_path, config=CONFIG, settings=SETTINGS) as plugin:
        loaded = [entry.name for entry in config_plugins(plugin.config, plugin.runtime_paths).loaded_plugins]
        assert plugin_modules() != before

    assert loaded == ["greeter"]
    assert plugin_modules() == before
    assert config_plugins(plugin.config, plugin.runtime_paths).loaded_plugins == ()


def test_a_plugin_that_fails_to_load_raises_its_error(tmp_path: Path) -> None:
    """A plugin whose tools, routes or lifecycle module raises fails the load, naming that error."""
    for module in ("tools", "routes", "lifecycle"):
        broken = tmp_path / module
        broken.mkdir()
        manifest = f'{{"name": "broken", "{module}_module": "{module}.py"}}'
        (broken / "mindroom.plugin.json").write_text(manifest, encoding="utf-8")
        (broken / f"{module}.py").write_text(f"raise RuntimeError('broken {module}')\n", encoding="utf-8")

        with pytest.raises(Exception, match=f"broken {module}"), load_plugin(broken, tmp_path / f"{module}-runtime"):
            pass


@pytest.mark.asyncio
async def test_call_tool_scopes_client_rooms_to_the_invoking_agent(tmp_path: Path) -> None:
    """`call_tool` exposes only the invoking agent's joined rooms to `shared_room_ids`."""
    plugin_dir = tmp_path / "rooms-plugin"
    plugin_dir.mkdir()
    (plugin_dir / "mindroom.plugin.json").write_text(
        '{"name": "rooms_probe", "mindroom_plugin_api": "1.35", "tools_module": "tools.py"}',
        encoding="utf-8",
    )
    (plugin_dir / "tools.py").write_text(
        """
import json

from mindroom.plugin_api import (
    ToolCategory,
    ToolFileAccess,
    Toolkit,
    get_tool_runtime_context,
    register_tool_with_metadata,
    resolve_accessible_room_id,
    shared_room_ids,
    tool,
)


class RoomsProbeTools(Toolkit):
    name = "rooms_probe"

    @tool
    async def inspect_rooms(self, target_room: str) -> str:
        context = get_tool_runtime_context()
        assert context is not None
        shared = await shared_room_ids(context)
        resolved, error = await resolve_accessible_room_id(context, target_room)
        return json.dumps({"shared": shared, "resolved": resolved, "error": error})


@register_tool_with_metadata(
    name="rooms_probe",
    display_name="Rooms Probe",
    description="Inspect shared rooms",
    file_access=ToolFileAccess.NONE,
    category=ToolCategory.DEVELOPMENT,
)
def rooms_probe_tools() -> type[RoomsProbeTools]:
    return RoomsProbeTools
""".lstrip(),
        encoding="utf-8",
    )
    room_a = "!room-a:example.org"
    room_b = "!room-b:example.org"
    config = {
        "agents": {
            "helper": {
                "display_name": "Helper",
                "tools": ["rooms_probe"],
                "access": {"users": [ALICE]},
            },
        },
    }
    with load_plugin(plugin_dir, tmp_path / "runtime", config=config) as plugin:
        helper = _entity_user_id(plugin, "helper")
        plugin.add_room(room_a, members={ALICE: "Alice", helper: "Helper"})
        plugin.add_room(room_b, members={ALICE: "Alice"})

        result = await plugin.call_tool(
            "rooms_probe",
            "inspect_rooms",
            {"target_room": room_b},
            agent="helper",
            sender=ALICE,
            room=room_a,
        )
        unknown_alias = await plugin.call_tool(
            "rooms_probe",
            "inspect_rooms",
            {"target_room": "#unknown:localhost"},
            agent="helper",
            sender=ALICE,
            room=room_a,
        )

    assert result.status == "ok"
    assert json.loads(result.value) == {
        "shared": [room_a],
        "resolved": None,
        "error": "Not authorized to access the target room.",
    }
    assert unknown_alias.status == "ok"
    assert json.loads(unknown_alias.value) == {
        "shared": [room_a],
        "resolved": None,
        "error": "Unknown room '#unknown:localhost'; pass a room ID, alias, or configured room name.",
    }


@pytest.fixture
def notes_plugin(tmp_path: Path) -> Path:
    """A provider bound to the event loop that opened it."""
    root = tmp_path / "notes"
    root.mkdir()
    (root / "mindroom.plugin.json").write_text(
        '{"name": "notes", "memory_module": "memory.py", "hooks_module": "memory.py"}',
    )
    (root / "memory.py").write_text("""\
import asyncio
import pickle
from dataclasses import dataclass
from pathlib import Path

import pytest
from mindroom.plugin_api import MemoryAddResult, MemoryCapabilities, MemoryProvider, MemorySearchOutcome, hook

hook_loops = {}

@dataclass
class Note:
    content: str

@hook("message:received")
async def received(ctx):
    pytest.skip("skip from hook")

@hook("notes:added")
async def added(ctx):
    hook_loops[ctx.event_name] = asyncio.get_running_loop()

@hook("message:enrich")
async def enrich(ctx):
    hook_loops[ctx.event_name] = asyncio.get_running_loop()

async def create_memory_backend(settings, paths):
    loop = asyncio.get_running_loop()
    class Backend(MemoryProvider):
        context_label = "notes"
        capabilities = MemoryCapabilities()

        async def _unexpected(self, *args, **kwargs):
            raise AssertionError("Lifecycle test should not access memory")

        async def add(self, ctx, content, *, metadata=None):
            assert asyncio.get_running_loop() is loop
            self.note = content
            return MemoryAddResult("created")

        async def search(self, ctx, query, **kwargs):
            assert asyncio.get_running_loop() is loop
            return MemorySearchOutcome([{"memory": self.note}])

        list_all = get = update = delete = _unexpected
        store_conversation = load_entrypoint_context = _unexpected

        async def aclose(self):
            assert asyncio.get_running_loop() is loop
            if settings.get("pickle"):
                Path(__file__).with_name("note.pkl").write_bytes(pickle.dumps(Note("tea")))
            on_loop = [event for event, observed in hook_loops.items() if observed is loop]
            Path(__file__).with_name(settings['name']).write_text(' '.join(on_loop))
    return Backend()
""")
    return root


@asynccontextmanager
async def _with_note(tmp_path: Path, notes_plugin: Path) -> AsyncIterator[tuple[LoadedPlugin, dict[str, str]]]:
    config = {
        "agents": {"helper": {"display_name": "Helper", "tools": ["memory"], "access": {"users": [ALICE]}}},
        "memory": {"backend": "plugin:notes"},
    }
    with load_plugin(notes_plugin, tmp_path / "runtime", config=config, settings={"name": "closed"}) as plugin:
        plugin.add_room(ROOM, members={ALICE: "Alice"})
        call = {"agent": "helper", "sender": ALICE, "room": ROOM}
        added = await plugin.call_tool("memory", "memory", {"action": "add", "content": "tea"}, **call)
        assert added.value == "Memorized: tea"
        yield plugin, call


@pytest.mark.asyncio
async def test_memory_tool_runs_on_provider_loop(tmp_path: Path, notes_plugin: Path) -> None:
    """Tool calls share loop-bound resources with the factory and closer."""
    async with _with_note(tmp_path, notes_plugin) as (plugin, call):
        found = await plugin.call_tool("memory", "memory", {"action": "search", "query": "tea"}, **call)
        assert "tea" in found.value
    assert (notes_plugin / "closed").exists()


@pytest.mark.asyncio
async def test_custom_and_turn_hooks_run_on_provider_loop(tmp_path: Path, notes_plugin: Path) -> None:
    """Custom events and turn hooks share the loop that opens, uses and closes the memory provider."""
    async with _with_note(tmp_path, notes_plugin) as (plugin, call):
        await plugin.fire("notes:added", **call, source_plugin="notes", payload={})
        await plugin.fire("message:enrich", **call, target_entity_name="helper", target_member_names=None)
    assert (notes_plugin / "closed").read_text() == "notes:added message:enrich"


def test_memory_close_can_pickle_plugin_types(tmp_path: Path, notes_plugin: Path) -> None:
    """The provider's module remains published until its close finishes."""
    config = {"memory": {"backend": "plugin:notes"}}
    settings = {"name": "closed", "pickle": True}
    with load_plugin(notes_plugin, tmp_path / "runtime", config=config, settings=settings):
        assert not (notes_plugin / "note.pkl").exists()
    assert (notes_plugin / "note.pkl").read_bytes()


@pytest.mark.asyncio
@pytest.mark.parametrize("with_memory", [False, True])
async def test_hook_skip_survives_portal_teardown(tmp_path: Path, notes_plugin: Path, with_memory: bool) -> None:
    """A pytest skip reaches the caller without stopping the portal needed for cleanup."""
    config: dict[str, object] = {"agents": {"helper": {"display_name": "Helper", "access": {"users": [ALICE]}}}}
    if with_memory:
        config["memory"] = {"backend": "plugin:notes"}

    async def fire_hook() -> None:
        with load_plugin(notes_plugin, tmp_path / "runtime", config=config, settings={"name": "closed"}) as plugin:
            plugin.add_room(ROOM, members={ALICE: "Alice"})
            await plugin.fire("message:received", agent="helper", sender=ALICE, room=ROOM, body="hi")

    with pytest.raises(pytest.skip.Exception, match="skip from hook"):
        await fire_hook()
    assert (notes_plugin / "closed").exists() is with_memory


def test_memory_runs_on_portal_and_restores_previous_publisher(tmp_path: Path, notes_plugin: Path) -> None:
    """Nested loads own independent portal loops, even when the inner load fails."""
    root = notes_plugin
    config = {"memory": {"backend": "plugin:notes"}}
    with load_plugin(root, tmp_path / "outer", config=config, settings={"name": "outer"}) as outer:
        previous = config_plugins(outer.config, outer.runtime_paths).generation
        assert previous.memory is not None
        with (
            patch("mindroom.plugin_testing.LoadedPlugin", side_effect=RuntimeError("setup")),
            pytest.raises(RuntimeError, match="setup"),
            load_plugin(root, tmp_path / "inner", config=config, settings={"name": "inner"}),
        ):
            pytest.fail("unreachable")
        assert (root / "inner").exists()
        assert not (root / "outer").exists()
        assert config_plugins(outer.config, outer.runtime_paths).generation is previous
        assert not previous.memory.retired
        with (
            patch("mindroom.plugin_testing.start_blocking_portal", side_effect=RuntimeError("portal")),
            patch("mindroom.plugin_testing.dispose_plugins") as dispose,
            pytest.raises(RuntimeError, match="portal"),
            load_plugin(root, tmp_path / "failed", config=config),
        ):
            pytest.fail("unreachable")
        dispose.assert_called_once()
        assert config_plugins(outer.config, outer.runtime_paths).generation is previous
    assert (root / "outer").exists()
    assert previous.memory.retired
