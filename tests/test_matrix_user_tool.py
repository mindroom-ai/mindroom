"""The `matrix_user` toolkit: a personal agent uses Matrix as its owner, and only as its owner."""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING

import aiohttp
import pytest
from aiohttp.client_reqrep import ConnectionKey
from structlog.testing import capture_logs

from mindroom.api.config_lifecycle import ApiSnapshot
from mindroom.api.connection_agents import AgentToolContext, resolve_connection_agent, resolve_connection_user
from mindroom.attachments.storage import load_attachment
from mindroom.config.agent import AgentConfig
from mindroom.config.approval import ToolApprovalConfig
from mindroom.entity_resolution import entity_identity_registry
from mindroom.mcp_gateway import tools as gateway
from mindroom.teams.members import resolve_exact_team_members
from mindroom.tool_system.context_scope import get_tool_runtime_context
from mindroom.tool_system.events import tool_markers_out_of_text
from mindroom.tool_system.runtime_context import current_execution_identity, member_tool_scope
from mindroom.tool_system.tool_function import ToolGate
from tests.agent_tool_helpers import call_entrypoint, toolkit_offers
from tests.identity_helpers import persist_entity_accounts
from tests.matrix_user_helpers import (
    AGENT,
    OWNER,
    ROOM,
    ROOM_NEEDED,
    SYNC_PATH,
    TOKEN,
    WRITES_NEED_APPROVAL,
    Answer,
    FakeHomeserver,
    error_result,
    joined_room,
    matrix_error,
    ok_result,
    owner_config,
    owner_runtime_paths,
    owner_toolkit,
    owner_turn,
    room_event,
    search_answer,
    sync_answer,
    text_message,
)
from tests.tool_approval_helpers import gated_functions
from tests.tool_position_helpers import _SHELL, _marked

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from pathlib import Path

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.custom_tools.matrix_user import MatrixUserTools

STRANGER = "@bob:example.com"
NOT_SET_UP = "matrix_user is not set up: the runtime has no MATRIX_USER_APPSERVICE_TOKEN."
TURN_NEEDED = "download needs a chat turn: the file is handed to the conversation it was asked in."
WRITE_TURN_NEEDED = (
    "matrix_user_write needs a conversation with the agent, so it does not work through the MCP gateway."
)

# An alias, and the room the homeserver's directory says it names.
ALIAS = "#general:example.com"
ALIASED_ROOM = "!general:example.com"
DIRECTORY_PATH = f"/_matrix/client/v3/directory/room/{ALIAS}"


@pytest.fixture
def paths(tmp_path: Path) -> RuntimePaths:
    """The primary runtime, with the token in its environment."""
    return owner_runtime_paths(tmp_path, MATRIX_USER_APPSERVICE_TOKEN=TOKEN)


@pytest.fixture
def config(paths: RuntimePaths) -> Config:
    """The config with Alice's personal agent."""
    return owner_config(paths)


@pytest.fixture
def gateway_agent(config: Config, paths: RuntimePaths) -> AgentToolContext:
    """Alice's personal agent as the MCP gateway resolves it for her call."""
    owner = resolve_connection_user(ApiSnapshot(generation=1, runtime_paths=paths, runtime_config=config), OWNER)
    return resolve_connection_agent(owner, AGENT)


@pytest.fixture
def homeserver() -> FakeHomeserver:
    """The homeserver, listing one room for Alice."""
    return FakeHomeserver({SYNC_PATH: sync_answer(join={ROOM: joined_room("Planning", unread=2)})})


@pytest.mark.asyncio
async def test_the_owner_reads_their_rooms(config: Config, paths: RuntimePaths, homeserver: FakeHomeserver) -> None:
    """The owner's turn reads the owner's rooms, as the owner, with the service's token, on a client closed after."""
    with owner_turn(config, paths), homeserver.serving_the_toolkit():
        result = await owner_toolkit(config, paths).matrix_user_read(action="rooms")

    assert json.loads(result) == ok_result("rooms", rooms=[f"{ROOM} | Planning | unread 2"], left_out=0)
    [request] = homeserver.requests
    assert request.query["user_id"] == [OWNER]
    assert request.headers["Authorization"] == f"Bearer {TOKEN}"
    assert homeserver.closed


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("call", "action"),
    [
        pytest.param(lambda toolkit: toolkit.matrix_user_read(action="rooms"), "rooms", id="read"),
        pytest.param(
            lambda toolkit: toolkit.matrix_user_write(action="send", room_id=ROOM, message="Hi"),
            "send",
            id="write",
        ),
    ],
)
@pytest.mark.parametrize(
    ("requester_id", "agent_name", "message"),
    [
        (STRANGER, AGENT, "Only the agent's owner may use matrix_user."),
        (OWNER, "mind_bob", "matrix_user acts only for the agent it was built for."),
    ],
    ids=["another-person", "another-agents-toolkit"],
)
async def test_a_refused_caller_gets_the_refusal_and_no_request_is_made(
    config: Config,
    paths: RuntimePaths,
    homeserver: FakeHomeserver,
    call: Callable[[MatrixUserTools], Awaitable[str]],
    action: str,
    requester_id: str,
    agent_name: str,
    message: str,
) -> None:
    """Anyone but the owner, or a toolkit built for another agent, is refused before any request, to read or write."""
    with owner_turn(config, paths, requester_id), homeserver.serving_the_toolkit():
        result = await call(owner_toolkit(config, paths, agent_name))

    assert json.loads(result) == error_result(action, message)
    assert homeserver.requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("env", "message"),
    [
        ({}, NOT_SET_UP),
        (
            {"MATRIX_USER_APPSERVICE_TOKEN": TOKEN, "MATRIX_USER_APPSERVICE_TOKEN_FILE": "token"},
            "matrix_user is not set up: Set only one of MATRIX_USER_APPSERVICE_TOKEN or "
            "MATRIX_USER_APPSERVICE_TOKEN_FILE.",
        ),
    ],
    ids=["neither-variable", "both-variables"],
)
async def test_without_a_token_the_tool_says_it_is_not_set_up(
    tmp_path: Path,
    homeserver: FakeHomeserver,
    env: dict[str, str],
    message: str,
) -> None:
    """A runtime without one usable token says so, never showing a token, and asks nothing of the homeserver."""
    paths = owner_runtime_paths(tmp_path, **env)
    config = owner_config(paths)

    with owner_turn(config, paths), homeserver.serving_the_toolkit():
        result = await owner_toolkit(config, paths).matrix_user_read(action="rooms")

    assert json.loads(result) == error_result("rooms", message)
    assert homeserver.requests == []


@pytest.mark.asyncio
async def test_the_token_never_appears_in_a_result_or_an_error(
    config: Config,
    paths: RuntimePaths,
    homeserver: FakeHomeserver,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A refused connection says only that Matrix was unreachable, and no result or log line holds the token."""
    refused = aiohttp.ClientConnectorError(
        ConnectionKey("matrix.example.com", 443, True, True, None, None, None),
        ConnectionRefusedError(111, "Connection refused"),
    )
    caplog.set_level(logging.DEBUG)

    with owner_turn(config, paths), homeserver.serving_the_toolkit(), capture_logs() as logs:
        found = await owner_toolkit(config, paths).matrix_user_read(action="rooms")
        homeserver.answers[SYNC_PATH] = refused
        failed = await owner_toolkit(config, paths).matrix_user_read(action="rooms")

    assert json.loads(failed) == error_result("rooms", "The Matrix homeserver could not be reached.")
    assert str(refused) not in failed
    # The client logs the failure with its cause; that line too must not hold the token.
    assert [entry["error_type"] for entry in logs if entry["event"] == "matrix_request_transport_failed"] == [
        "ClientConnectorError",
    ]
    for text in (found, failed, caplog.text, *(str(entry) for entry in logs)):
        assert TOKEN not in text
    assert homeserver.closed


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "timed_out",
    [TimeoutError(), aiohttp.ConnectionTimeoutError("Connection timeout to host https://matrix.example.com")],
    ids=["total", "connect"],
)
async def test_a_timeout_says_the_homeserver_took_too_long(
    config: Config,
    paths: RuntimePaths,
    homeserver: FakeHomeserver,
    timed_out: Exception,
) -> None:
    """A homeserver that does not answer in time is reported as slow, not as unreachable."""
    homeserver.answers[SYNC_PATH] = timed_out

    with owner_turn(config, paths), homeserver.serving_the_toolkit():
        result = await owner_toolkit(config, paths).matrix_user_read(action="rooms")

    assert json.loads(result) == error_result("rooms", "The homeserver took too long to answer.")
    assert homeserver.closed


@pytest.mark.asyncio
async def test_results_keep_non_ascii_text_as_is(config: Config, paths: RuntimePaths) -> None:
    """Names reach the model as written, not as escapes that cost several tokens each."""
    homeserver = FakeHomeserver({SYNC_PATH: sync_answer(join={ROOM: joined_room("Café ☕")})})

    with owner_turn(config, paths), homeserver.serving_the_toolkit():
        result = await owner_toolkit(config, paths).matrix_user_read(action="rooms")

    assert f"{ROOM} | Café ☕" in result
    assert json.loads(result)["rooms"] == [f"{ROOM} | Café ☕"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"action": "room"}, f"room {ROOM_NEEDED}"),
        ({"action": "room", "room_id": " "}, f"room {ROOM_NEEDED}"),
        ({"action": "people"}, "people needs query: a name, or a full Matrix ID such as @alice:example.com."),
        ({"action": "messages"}, f"messages {ROOM_NEEDED}"),
        ({"action": "search"}, "search needs query: the words to look for."),
        ({"action": "search", "query": " "}, "search needs query: the words to look for."),
        ({"action": "download", "room_id": ROOM}, "download needs event_id: the ID of the message with the file."),
        ({"action": "download"}, f"download {ROOM_NEEDED}"),
    ],
)
async def test_each_action_names_the_arguments_it_is_missing(
    config: Config,
    paths: RuntimePaths,
    homeserver: FakeHomeserver,
    arguments: dict[str, str],
    message: str,
) -> None:
    """An action without what it needs says what is missing and asks nothing of the homeserver."""
    with owner_turn(config, paths), homeserver.serving_the_toolkit():
        result = await owner_toolkit(config, paths).matrix_user_read(**arguments)

    assert json.loads(result) == error_result(arguments["action"], message)
    assert homeserver.requests == []


@pytest.mark.asyncio
async def test_a_missing_argument_is_named_before_the_caller_or_the_token_is_checked(
    tmp_path: Path,
    homeserver: FakeHomeserver,
) -> None:
    """A call that lacks an argument says so first, whoever makes it and whether or not the runtime has a token."""
    paths = owner_runtime_paths(tmp_path)
    config = owner_config(paths)

    with owner_turn(config, paths, STRANGER), homeserver.serving_the_toolkit():
        result = await owner_toolkit(config, paths).matrix_user_read(action="room")

    assert json.loads(result) == error_result("room", f"room {ROOM_NEEDED}")
    assert homeserver.requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("arguments", "blank"),
    [
        ({"action": "messages", "room_id": ROOM}, {"thread_id": ""}),
        ({"action": "messages", "room_id": ROOM}, {"event_id": " "}),
        ({"action": "messages", "room_id": ROOM}, {"page_token": " "}),
        ({"action": "search", "query": "budget"}, {"room_id": ""}),
    ],
    ids=["thread_id", "event_id", "page_token", "room_id"],
)
async def test_a_blank_read_argument_is_left_out(
    config: Config,
    paths: RuntimePaths,
    arguments: dict[str, str],
    blank: dict[str, str],
) -> None:
    """A blank argument, as a model may send for one it means to leave out, asks the homeserver what leaving it out does."""
    homeserver = FakeHomeserver(
        {
            f"/_matrix/client/v3/rooms/{ROOM}/messages": {"chunk": []},
            "/_matrix/client/v3/search": search_answer(),
        },
    )
    toolkit = owner_toolkit(config, paths)

    with owner_turn(config, paths), homeserver.serving_the_toolkit():
        without = await toolkit.matrix_user_read(**arguments)
        with_blank = await toolkit.matrix_user_read(**arguments, **blank)

    assert json.loads(without)["status"] == "ok"
    assert with_blank == without
    first, second = homeserver.requests
    assert (second.method, second.url, second.body) == (first.method, first.url, first.body)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("action", "first_request"),
    [("messages", "messages"), ("room", "joined_members")],
)
async def test_a_room_named_by_alias_is_resolved_for_reads(
    config: Config,
    paths: RuntimePaths,
    action: str,
    first_request: str,
) -> None:
    """The owner's client looks the alias up, and the read then asks about the room it names."""
    room_path = f"/_matrix/client/v3/rooms/{ALIASED_ROOM}"
    homeserver = FakeHomeserver(
        {
            DIRECTORY_PATH: {"room_id": ALIASED_ROOM, "servers": ["example.com"]},
            f"{room_path}/messages": {"chunk": [room_event("$newest", "m.room.message", {"body": "Hi"})]},
            f"{room_path}/joined_members": {"joined": {}},
        },
    )

    with owner_turn(config, paths), homeserver.serving_the_toolkit():
        result = await owner_toolkit(config, paths).matrix_user_read(action=action, room_id=ALIAS)

    assert json.loads(result)["status"] == "ok"
    lookup, first, *_ = homeserver.requests
    assert (lookup.method, lookup.path, lookup.query["user_id"]) == ("GET", DIRECTORY_PATH, [OWNER])
    assert first.path == f"{room_path}/{first_request}"
    assert all(ALIAS not in request.path for request in homeserver.requests[1:])


@pytest.mark.asyncio
async def test_a_search_in_a_room_named_by_alias_searches_the_room_it_names(
    config: Config,
    paths: RuntimePaths,
) -> None:
    """The owner's client looks the alias up first, and the search is then of the room it names."""
    search_path = "/_matrix/client/v3/search"
    homeserver = FakeHomeserver(
        {
            DIRECTORY_PATH: {"room_id": ALIASED_ROOM, "servers": ["example.com"]},
            search_path: search_answer(),
        },
    )

    with owner_turn(config, paths), homeserver.serving_the_toolkit():
        result = await owner_toolkit(config, paths).matrix_user_read(action="search", query="budget", room_id=ALIAS)

    assert json.loads(result)["status"] == "ok"
    lookup, search = homeserver.requests
    assert (lookup.method, lookup.path) == ("GET", DIRECTORY_PATH)
    assert (search.method, search.path) == ("POST", search_path)
    assert search.body["search_categories"]["room_events"]["filter"]["rooms"] == [ALIASED_ROOM]


@pytest.mark.asyncio
async def test_a_space_named_by_alias_lists_its_rooms_and_continues(config: Config, paths: RuntimePaths) -> None:
    """A space can show rooms the owner hasn't joined, and a filtered page can be continued by token."""
    hierarchy = f"/_matrix/client/v1/rooms/{ALIASED_ROOM}/hierarchy"
    joined = "/_matrix/client/v3/joined_rooms"
    cursor = "after+/="
    root = {"room_id": ALIASED_ROOM, "name": "Garden", "room_type": "m.space", "num_joined_members": 10}
    shed = {"room_id": "!shed:example.com", "name": "Garden shed", "room_type": "m.space", "num_joined_members": 5}
    seeds = {"room_id": "!seeds:example.com", "canonical_alias": "#garden-seeds:example.com", "num_joined_members": 8}
    homeserver = FakeHomeserver(
        {
            DIRECTORY_PATH: {"room_id": ALIASED_ROOM, "servers": ["example.com"]},
            joined: {"joined_rooms": [ALIASED_ROOM, ROOM]},
            hierarchy: [
                {
                    "rooms": [
                        root,
                        {"room_id": ROOM, "name": "Garden\n| plans", "num_joined_members": 3},
                        shed,
                        {"room_id": "!other:example.com", "name": "Rainy days", "num_joined_members": 2},
                    ],
                    "next_batch": cursor,
                },
                {"rooms": [seeds]},
            ],
        },
    )

    with owner_turn(config, paths), homeserver.serving_the_toolkit():
        read = owner_toolkit(config, paths).matrix_user_read
        first = json.loads(await read(action="rooms", room_id=ALIAS, query="GaRdEn", limit=4))
        assert first == ok_result(
            "rooms",
            rooms=[
                f"{ROOM} | Garden ¦ plans | 3 members | joined",
                "!shed:example.com | Garden shed | space | 5 members | not joined",
            ],
            next_page_token=cursor,
        )
        second = await read(
            action="rooms",
            room_id=ALIASED_ROOM,
            query="GaRdEn",
            limit=4,
            page_token=first["next_page_token"],
        )

    assert json.loads(second) == ok_result(
        "rooms",
        rooms=["!seeds:example.com | #garden-seeds:example.com | 8 members | not joined"],
    )
    assert homeserver.paths() == [DIRECTORY_PATH, hierarchy, joined, hierarchy, joined]
    first_request, second_request = homeserver.requests_to(hierarchy)
    # The first page also holds the space itself.
    assert first_request.query == {"limit": ["5"], "max_depth": ["1"], "user_id": [OWNER]}
    assert second_request.query == {**first_request.query, "limit": ["4"], "from": [cursor]}


@pytest.mark.asyncio
async def test_an_ordinary_room_is_not_a_space(config: Config, paths: RuntimePaths) -> None:
    """A hierarchy for an ordinary room does not look like an empty space."""
    hierarchy = f"/_matrix/client/v1/rooms/{ROOM}/hierarchy"
    homeserver = FakeHomeserver({hierarchy: {"rooms": [{"room_id": ROOM, "name": "Garden plans"}]}})

    with owner_turn(config, paths), homeserver.serving_the_toolkit():
        result = await owner_toolkit(config, paths).matrix_user_read(action="rooms", room_id=ROOM)

    assert json.loads(result) == error_result("rooms", "That room is not a space.")
    assert homeserver.paths() == [hierarchy]


@pytest.mark.asyncio
async def test_people_does_not_look_up_a_room(config: Config, paths: RuntimePaths, homeserver: FakeHomeserver) -> None:
    """`people` doesn't need a room, so it doesn't look up a stray `room_id`."""
    profile = f"/_matrix/client/v3/profile/{STRANGER}"
    homeserver.answers[profile] = {"displayname": "Bob"}

    with owner_turn(config, paths), homeserver.serving_the_toolkit():
        read = owner_toolkit(config, paths).matrix_user_read
        result = await read(action="people", query=STRANGER, room_id="#gone:example.com")

    assert json.loads(result)["status"] == "ok"
    assert homeserver.paths() == [profile]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "call",
    [
        pytest.param(lambda toolkit, room: toolkit.matrix_user_read(action="messages", room_id=room), id="read"),
        pytest.param(
            lambda toolkit, room: toolkit.matrix_user_write(action="send", room_id=room, message="Hi"),
            id="write",
        ),
    ],
)
@pytest.mark.parametrize(
    ("room_id", "message", "requested"),
    [
        ("planning", "No room is known as planning.", []),
        (
            "#gone:example.com",
            "Matrix answered M_NOT_FOUND: Not found",
            ["/_matrix/client/v3/directory/room/#gone:example.com"],
        ),
    ],
    ids=["no-such-name", "unknown-alias"],
)
async def test_an_unknown_room_reference_is_refused_before_anything_else(
    config: Config,
    paths: RuntimePaths,
    homeserver: FakeHomeserver,
    call: Callable[[MatrixUserTools, str], Awaitable[str]],
    room_id: str,
    message: str,
    requested: list[str],
) -> None:
    """A name MindRoom does not know, or an alias the homeserver cannot resolve, stops the call before its action."""
    with owner_turn(config, paths), homeserver.serving_the_toolkit():
        result = json.loads(await call(owner_toolkit(config, paths), room_id))

    assert (result["status"], result["message"]) == ("error", message)
    assert homeserver.paths() == requested


def test_the_read_function_takes_no_user_to_act_as(config: Config, paths: RuntimePaths) -> None:
    """The model can name a room, an event, a thread, a query, a page and a limit, never a person to act as."""
    function = toolkit_offers(owner_toolkit(config, paths), "matrix_user_read")

    assert list(function.parameters["properties"]) == [
        "action",
        "room_id",
        "event_id",
        "thread_id",
        "query",
        "page_token",
        "limit",
    ]
    assert "mark_read" not in function.parameters["properties"]["action"]["enum"]
    write = toolkit_offers(owner_toolkit(config, paths), "matrix_user_write")
    assert "mark_read" in write.parameters["properties"]["action"]["enum"]


@pytest.mark.asyncio
async def test_mark_read_is_rejected_by_matrix_user_read_and_requires_a_turn_on_write(
    config: Config,
    paths: RuntimePaths,
    homeserver: FakeHomeserver,
) -> None:
    """mark_read is rejected by matrix_user_read validation and requires a conversation turn on matrix_user_write."""
    toolkit = owner_toolkit(config, paths)
    with owner_turn(config, paths), homeserver.serving_the_toolkit():
        read_result = json.loads(
            await toolkit.matrix_user_read(action="mark_read", room_id=ROOM, query="stray"),  # type: ignore[arg-type]
        )
    with homeserver.serving_the_toolkit():
        no_turn = json.loads(await toolkit.matrix_user_write(action="mark_read", room_id=ROOM))

    assert read_result["status"] == "error"
    assert "Unsupported action" in read_result["message"]
    assert no_turn == error_result("mark_read", WRITE_TURN_NEEDED)
    assert homeserver.requests == []


def test_a_rule_that_requires_approval_gates_the_write_function(config: Config, paths: RuntimePaths) -> None:
    """A write asks the owner first when a `tool_approval` rule says so; a caller that cannot resume is not offered it.

    With background tool jobs, which are on by default, the approval is the first phase of the write's job.
    """
    config.tool_approval = ToolApprovalConfig(rules=[WRITES_NEED_APPROVAL])

    functions = gated_functions(owner_toolkit(config, paths), config)
    as_jobs = gated_functions(owner_toolkit(config, paths), config, approvals_as_jobs=True)
    unresumable = gated_functions(owner_toolkit(config, paths), config, resumable=False)

    assert {name: function.gate for name, function in functions.items()} == {
        "matrix_user_read": None,
        "matrix_user_write": ToolGate.POLICY,
    }
    assert {name: function.gate for name, function in as_jobs.items()} == {
        "matrix_user_read": None,
        "matrix_user_write": ToolGate.JOB,
    }
    assert list(unresumable) == ["matrix_user_read"]


@pytest.mark.asyncio
async def test_without_a_rule_that_requires_approval_a_write_runs_at_once(
    config: Config,
    paths: RuntimePaths,
    homeserver: FakeHomeserver,
) -> None:
    """With no rule that requires approval and the default `auto_approve`, the toolkit itself asks nobody first."""
    assert config.tool_approval.default == "auto_approve"
    homeserver.answers[f"/_matrix/client/v3/rooms/{ROOM}/leave"] = {}
    functions = gated_functions(owner_toolkit(config, paths), config)

    with owner_turn(config, paths), homeserver.serving_the_toolkit():
        result = await call_entrypoint(functions["matrix_user_write"], action="leave", room_id=ROOM)

    assert [function.gate for function in functions.values()] == [None, None]
    assert json.loads(str(result)) == ok_result("leave", room_id=ROOM)
    assert [request.path for request in homeserver.requests if request.method == "POST"] == [
        f"/_matrix/client/v3/rooms/{ROOM}/leave",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("roster", ["joined", "forbidden", "malformed"])
async def test_owner_only_room_mentions_use_the_owners_roster(config: Config, paths: RuntimePaths, roster: str) -> None:
    """A send and edit expand only joined aliases, and a failed roster read must not stop the write."""
    config.agents["research"] = AgentConfig(display_name="Research Agent")
    config.agents["hidden"] = AgentConfig(display_name="Hidden Agent")
    persist_entity_accounts(config, paths, usernames={AGENT: AGENT})
    ids = entity_identity_registry(config, paths)
    research = ids.current_id("research").full_id
    room_id = "!owner-only:example.com"
    destination = f"/_matrix/client/v3/rooms/{room_id}"
    roster_path = f"{destination}/joined_members"
    homeserver = FakeHomeserver(
        {
            roster_path: {
                "joined": Answer({"joined": {OWNER: {}, research: {"display_name": "Research Agent"}}}),
                "forbidden": matrix_error(403, "M_FORBIDDEN", "Owner cannot list the members"),
                "malformed": Answer({"joined": {research: []}}),
            }[roster],
            f"{destination}/event/$own": text_message("$own", "Before", sender=OWNER),
            f"{destination}/send/m.room.message/*": Answer({"event_id": "$sent"}),
        },
    )
    text = "Ask @research, not @hidden"
    with owner_turn(config, paths), homeserver.serving_the_toolkit():
        turn = get_tool_runtime_context()
        assert turn is not None
        turn.client.rooms = {}
        tool = owner_toolkit(config, paths)
        sent = await tool.matrix_user_write(action="send", room_id=room_id, message=text)
        edited = await tool.matrix_user_write(action="edit", room_id=room_id, event_id="$own", message=text)

    assert json.loads(sent) == ok_result("send", room_id=room_id, event_id="$sent")
    assert json.loads(edited) == ok_result("edit", room_id=room_id, event_id="$own")
    assert [request.query["user_id"] for request in homeserver.requests if request.path == roster_path] == [
        [OWNER],
        [OWNER],
    ]
    sent_event, edit_event = [request.body for request in homeserver.requests if request.method == "PUT"]
    for content in (sent_event, edit_event["m.new_content"]):
        assert "@hidden" in content["body"]
        assert ids.current_id("hidden").full_id not in content["formatted_body"]
        assert "Hidden Agent" not in content["formatted_body"]
        assert content.get("m.mentions", {}).get("user_ids", []) == ([research] if roster == "joined" else [])
        if roster == "joined":
            assert f"https://matrix.to/#/{research}" in content["formatted_body"]
        else:
            assert content["body"] == text
            assert research not in content["formatted_body"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "arguments",
    [
        {"action": "send", "message": "Hi"},
        {"action": "invite", "room_id": ROOM},
    ],
    ids=["send", "invite"],
)
async def test_the_write_function_takes_no_user_to_act_as(
    config: Config,
    paths: RuntimePaths,
    homeserver: FakeHomeserver,
    arguments: dict[str, str],
) -> None:
    """``user_id`` is only whom to message or invite: naming the owner, as if to act as them, is an error."""
    function = toolkit_offers(owner_toolkit(config, paths), "matrix_user_write")

    with owner_turn(config, paths), homeserver.serving_the_toolkit():
        result = await owner_toolkit(config, paths).matrix_user_write(user_id=OWNER, **arguments)

    assert list(function.parameters["properties"]) == [
        "action",
        "room_id",
        "user_id",
        "message",
        "event_id",
        "thread_id",
        "emoji",
        "attachment",
        "name",
    ]
    assert json.loads(result) == error_result(
        arguments["action"],
        "user_id is whom to message or invite, never your owner.",
    )
    assert homeserver.requests == []


@pytest.mark.asyncio
async def test_the_gateway_write_needs_a_conversation(
    gateway_agent: AgentToolContext,
    homeserver: FakeHomeserver,
) -> None:
    """Without a rule that requires approval the gateway offers the write, which answers that it needs a conversation."""
    with homeserver.serving_the_toolkit():
        found = await gateway.search_tools(gateway_agent, toolkit="matrix_user")
        refused = await gateway.invoke_tool(
            gateway_agent,
            toolkit="matrix_user",
            function="matrix_user_write",
            arguments={"action": "leave", "room_id": ROOM},
        )

    assert "error" not in found
    assert [result["function"] for result in found["results"]] == ["matrix_user_read", "matrix_user_write"]
    assert "error" not in refused
    assert json.loads(refused["result"]) == error_result("leave", WRITE_TURN_NEEDED)
    assert homeserver.requests == []


@pytest.mark.asyncio
async def test_the_gateway_offers_no_write_a_rule_asks_approval_for(
    config: Config,
    paths: RuntimePaths,
    homeserver: FakeHomeserver,
) -> None:
    """A write that a rule asks the owner to approve on a card, which an MCP client cannot show, is not run there."""
    config.tool_approval = ToolApprovalConfig(rules=[WRITES_NEED_APPROVAL])
    owner = resolve_connection_user(ApiSnapshot(generation=1, runtime_paths=paths, runtime_config=config), OWNER)
    gateway_agent = resolve_connection_agent(owner, AGENT)

    with homeserver.serving_the_toolkit():
        found = await gateway.search_tools(gateway_agent, toolkit="matrix_user")
        refused = await gateway.invoke_tool(
            gateway_agent,
            toolkit="matrix_user",
            function="matrix_user_write",
            arguments={"action": "leave", "room_id": ROOM},
        )

    assert "error" not in found
    assert [result["function"] for result in found["results"]] == ["matrix_user_read"]
    assert refused == {
        "error": {
            "code": "approval_required",
            "message": "This tool requires approval and cannot run through this gateway.",
        },
    }
    assert homeserver.requests == []


@pytest.mark.asyncio
async def test_a_write_without_a_turn_is_refused(
    config: Config,
    paths: RuntimePaths,
    homeserver: FakeHomeserver,
) -> None:
    """A write belongs to a conversation with the agent, which a call without a turn does not have."""
    with homeserver.serving_the_toolkit():
        result = await owner_toolkit(config, paths).matrix_user_write(action="leave", room_id=ROOM)

    assert json.loads(result) == error_result("leave", WRITE_TURN_NEEDED)
    assert homeserver.requests == []


@pytest.mark.asyncio
async def test_a_downloaded_file_is_an_attachment_of_the_turn(
    config: Config,
    paths: RuntimePaths,
    homeserver: FakeHomeserver,
) -> None:
    """A file fetched from any of the owner's rooms is kept for the turn's conversation and offered to its tools."""
    files = "!files:example.com"
    content = {
        "msgtype": "m.file",
        "body": "notes.txt",
        "url": "mxc://example.com/abc",
        "info": {"mimetype": "text/plain"},
    }
    homeserver.answers.update(
        {
            f"/_matrix/client/v3/rooms/{files}/event/$file": room_event("$file", "m.room.message", content),
            "/_matrix/client/v1/media/download/example.com/abc": Answer(b"Remember the milk"),
        },
    )

    with owner_turn(config, paths), homeserver.serving_the_toolkit():
        result = await owner_toolkit(config, paths).matrix_user_read(action="download", room_id=files, event_id="$file")
        context = get_tool_runtime_context()

    fields = json.loads(result)
    assert fields == ok_result(
        "download",
        attachment_id=fields["attachment_id"],
        name="notes.txt",
        mime_type="text/plain",
        size_bytes=17,
    )
    assert context is not None
    assert context.runtime_attachment_ids == [fields["attachment_id"]]
    record = load_attachment(paths.storage_root, fields["attachment_id"])
    assert record is not None
    assert (record.room_id, record.thread_id) == (ROOM, context.resolved_thread_id)
    assert homeserver.closed


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"room_id": ROOM, "event_id": "$file"}, TURN_NEEDED),
        ({"room_id": ROOM}, TURN_NEEDED),
        ({"event_id": "$file"}, f"download {ROOM_NEEDED}"),
    ],
    ids=["nothing-missing", "no-event", "no-room"],
)
async def test_download_without_a_turn_is_refused_before_any_request(
    gateway_agent: AgentToolContext,
    homeserver: FakeHomeserver,
    arguments: dict[str, str],
    message: str,
) -> None:
    """A call without a chat turn, such as the MCP gateway's, has no conversation to hand a file to, so fetches none.

    It says so before it names a missing event, and only after a missing room.
    """
    with homeserver.serving_the_toolkit():
        result = await gateway.invoke_tool(
            gateway_agent,
            toolkit="matrix_user",
            function="matrix_user_read",
            arguments={"action": "download", **arguments},
        )

    assert "error" not in result
    assert json.loads(result["result"]) == error_result("download", message)
    assert homeserver.requests == []


@pytest.mark.asyncio
async def test_the_owners_mcp_gateway_call_reads_as_the_owner(
    gateway_agent: AgentToolContext,
    homeserver: FakeHomeserver,
) -> None:
    """The MCP gateway builds the toolkit for the agent its call runs as, and the owner's call reads as the owner.

    The build gives it the primary's paths, whose environment holds the token, and its config, which decides, as the
    call has no chat turn.
    """
    with homeserver.serving_the_toolkit():
        result = await gateway.invoke_tool(
            gateway_agent,
            toolkit="matrix_user",
            function="matrix_user_read",
            arguments={"action": "rooms"},
        )

    assert "error" not in result
    assert json.loads(result["result"])["rooms"] == [f"{ROOM} | Planning | unread 2"]
    [request] = homeserver.requests
    assert request.headers["Authorization"] == f"Bearer {TOKEN}"
    assert request.query["user_id"] == [OWNER]


# An agent's reply as it built it; Matrix holds it without the marker line.
_REPLY_WITH_A_CALL = _marked("Needle.\n\n🔧 `shell` [1]", [_SHELL])


@pytest.mark.asyncio
async def test_the_owners_mcp_gateway_call_reads_an_agents_reply_with_its_tool_calls(
    paths: RuntimePaths,
    homeserver: FakeHomeserver,
) -> None:
    """Matrix holds an agent's reply without its tool marker lines, and every read of messages shows them.

    The username says whose reply had them, on any homeserver. Alice's agent has a username of its own, so it sends
    its replies as it built them, and positions in a trace of its message are its own writing.
    """
    config = owner_config(paths)
    owner = resolve_connection_user(ApiSnapshot(generation=1, runtime_paths=paths, runtime_config=config), OWNER)
    gateway_agent = resolve_connection_agent(owner, AGENT)
    agent = entity_identity_registry(config, paths).current_ids[AGENT].full_id
    built = _REPLY_WITH_A_CALL
    held = tool_markers_out_of_text(built)
    assert held["body"] == "Needle."
    reads = [
        {"action": "messages", "room_id": ROOM},
        {"action": "messages", "room_id": ROOM, "thread_id": "$m"},
        {"action": "messages", "room_id": ROOM, "event_id": "$m"},
        {"action": "search", "query": "needle"},
    ]

    async def texts(content: dict[str, object], sender: str) -> list[str]:
        """Return the text of the one message that each read shows."""
        message = room_event("$m", "m.room.message", content, sender=sender)
        room = f"/_matrix/client/v3/rooms/{ROOM}"
        homeserver.answers = {
            f"{room}/messages": {"chunk": [message]},
            f"{room}/event/$m": message,
            f"/_matrix/client/v1/rooms/{ROOM}/relations/$m/m.thread": {"chunk": []},
            f"{room}/context/$m": {"event": message, "events_before": [], "events_after": []},
            "/_matrix/client/v3/search": search_answer({**message, "room_id": ROOM}),
        }
        shown = []
        with homeserver.serving_the_toolkit():
            for arguments in reads:
                result = await gateway.invoke_tool(
                    gateway_agent,
                    toolkit="matrix_user",
                    function="matrix_user_read",
                    arguments=arguments,
                )
                assert "result" in result
                (line,) = json.loads(result["result"])["messages"]
                shown.append(line.rsplit(" | ", 1)[1])
        return shown

    with_calls = ["Needle. 🔧 `shell` [1]"] * len(reads)
    assert await texts(built, agent) == with_calls
    for sender in ("@mindroom_code:example.com", "@mindroom_code:elsewhere.example"):
        assert await texts(held, sender) == with_calls
    assert agent.startswith("@mind_alice:")
    for sender in (agent, STRANGER):
        assert await texts(held, sender) == ["Needle."] * len(reads)


@pytest.mark.asyncio
async def test_a_team_runs_its_members_toolkit_as_that_member(
    config: Config,
    paths: RuntimePaths,
    homeserver: FakeHomeserver,
) -> None:
    """A team builds its member's toolkit for the member and runs the member's calls as the member.

    The team's turn answers through another account; without the member's own name the call would be refused.
    """
    with owner_turn(config, paths, agent_name="team"), homeserver.serving_the_toolkit():
        members = await resolve_exact_team_members(
            [AGENT],
            config=config,
            runtime_paths=paths,
            execution_identity=current_execution_identity(),
            refresh_scheduler=None,
            active_model_names={AGENT: "default"},
        )
        build = members.build(AGENT, "default")
        toolkit = next(toolkit for toolkit in build.spec.toolkits if toolkit.name == "matrix_user")
        read = next(function for function in toolkit.functions if function.name == "matrix_user_read")
        with member_tool_scope(AGENT, "default"):
            result = await read.entrypoint(action="rooms")

    assert json.loads(result)["rooms"] == [f"{ROOM} | Planning | unread 2"]
    [request] = homeserver.requests
    assert request.query["user_id"] == [OWNER]
