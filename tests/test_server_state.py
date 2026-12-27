"""Tests for the MindRoom server state that lets MindRoom Chat find its server."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock, call

import nio
import pytest
from structlog.testing import capture_logs

from mindroom import bot as bot_module
from mindroom.api import main as api_main
from mindroom.bot import AgentBot
from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.config.models import ModelConfig
from mindroom.config.recall import RecallConfig
from mindroom.constants import ROUTER_AGENT_NAME, RuntimePaths, resolve_runtime_paths
from mindroom.matrix import client_room_admin
from mindroom.matrix.event_types import MINDROOM_SERVER_EVENT_TYPE
from mindroom.matrix.users import AgentMatrixUser
from mindroom.orchestration import server_state
from mindroom.orchestration.server_state import publish_server_state, server_state_content
from mindroom.orchestrator import _MultiAgentOrchestrator
from mindroom.worker_computer import provider as worker_computer_provider_mod
from mindroom.worker_computer.sessions import ComputerError
from tests.identity_helpers import entity_ids
from tests.runtime_fixture_helpers import bind_runtime_paths, make_matrix_client_mock
from tests.support.common import TEST_PASSWORD
from tests.support.config_reload import orchestrator_runtime_paths
from tests.support.plugins import write_config_yaml
from tests.test_bot_ready_hook import _agent_bot

if TYPE_CHECKING:
    from pathlib import Path

ROOM = "!room:example.org"
AGENT = "@mindroom_helper:example.org"
CONFIG = Config(agents={"helper": {"display_name": "Helper"}})
ROLE = "Answers questions about the codebase"


def _paths(tmp_path: Path, **env: str) -> RuntimePaths:
    return resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path, process_env=env)


def _client(current: nio.Response, *, user_id: str = AGENT) -> MagicMock:
    client = MagicMock(spec=nio.AsyncClient)
    client.user_id = user_id
    client.olm = None
    client.room_get_state_event = AsyncMock(return_value=current)
    client.room_put_state = AsyncMock(return_value=nio.RoomPutStateResponse(event_id="$state", room_id=ROOM))
    return client


def _state(content: dict[str, object]) -> nio.RoomGetStateEventResponse:
    return nio.RoomGetStateEventResponse(content, MINDROOM_SERVER_EVENT_TYPE, AGENT, ROOM)


_NOT_FOUND = nio.RoomGetStateEventError("Event not found.", status_code="M_NOT_FOUND")
# A read that failed cannot prove the room holds no address, so the write still runs.
_UNREADABLE = nio.RoomGetStateEventError("Too many requests.", status_code="M_LIMIT_EXCEEDED")


@pytest.mark.parametrize(
    ("env", "content"),
    [
        ({}, {"api_origin": "http://localhost:8765", "computer": False}),
        ({"MINDROOM_PORT": "9000"}, {"api_origin": "http://localhost:9000", "computer": False}),
        (
            {"MINDROOM_PUBLIC_URL": "https://Mind.Example.org/app"},
            {"api_origin": "https://mind.example.org", "computer": False},
        ),
        ({"MINDROOM_PORT": "tcp://10.0.0.1:8765"}, {}),
    ],
    ids=["local-default", "local-port", "public-url", "no-usable-origin"],
)
def test_content_names_the_origin_chat_binds_tokens_to(
    tmp_path: Path,
    env: dict[str, str],
    content: dict[str, object],
) -> None:
    """The published origin is the OpenID audience, so a Chat token bound to it verifies here."""
    assert server_state_content("helper", CONFIG, _paths(tmp_path, **env), api_enabled=True) == content


def test_no_origin_is_published_without_the_api(tmp_path: Path) -> None:
    """`mindroom run --no-api` serves no Connections or Computers, so Chat must not be pointed at it."""
    assert server_state_content("helper", CONFIG, _paths(tmp_path), api_enabled=False) == {}


@pytest.mark.parametrize(
    ("entity", "api_enabled", "content"),
    [
        ("helper", True, {"api_origin": "http://localhost:8765", "computer": False, "role": ROLE}),
        ("crew", True, {"api_origin": "http://localhost:8765", "computer": False, "role": "Plans releases"}),
        ("helper", False, {"role": ROLE}),
        ("quiet", True, {"api_origin": "http://localhost:8765", "computer": False}),
        ("router", True, {"api_origin": "http://localhost:8765", "computer": False}),
    ],
    ids=["agent", "team", "agent-without-the-api", "blank-role", "router"],
)
def test_content_says_what_the_entity_does(
    tmp_path: Path,
    entity: str,
    api_enabled: bool,
    content: dict[str, object],
) -> None:
    """Chat shows an agent's or team's role under its name, also without the API; the router and a blank role show none."""
    config = Config(
        agents={"helper": {"display_name": "Helper", "role": ROLE}, "quiet": {"display_name": "Quiet", "role": " \n"}},
        teams={"crew": {"display_name": "Crew", "role": "Plans releases", "agents": ["helper"]}},
    )
    assert server_state_content(entity, config, _paths(tmp_path), api_enabled=api_enabled) == content


@pytest.mark.parametrize(
    ("entity", "computers_on", "provider_error", "computer"),
    [
        ("helper", True, None, True),
        ("helper", False, None, False),
        ("helper", True, ComputerError(409, "Computer requires exactly one browser provider."), False),
        ("router", True, None, False),
    ],
    ids=["agent-with-computer", "computers-off", "agent-without-browser-worker", "not-an-agent"],
)
def test_content_says_whether_the_entity_has_a_worker_computer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    entity: str,
    computers_on: bool,
    provider_error: ComputerError | None,
    computer: bool,
) -> None:
    """Chat shows the Computer button only for an agent the Computers API would serve."""
    provider = MagicMock(return_value="browser", side_effect=provider_error)
    monkeypatch.setattr(worker_computer_provider_mod, "computer_browser_provider", provider)
    env = {"MINDROOM_WORKER_COMPUTER_ENABLED": "true"} if computers_on else {}
    assert server_state_content(entity, CONFIG, _paths(tmp_path, **env), api_enabled=True)["computer"] is computer


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("current", "content", "written"),
    [
        (_NOT_FOUND, {"api_origin": "http://localhost:8765", "computer": False}, True),
        (
            _state({"api_origin": "http://localhost:9000", "computer": False}),
            {"api_origin": "http://localhost:8765", "computer": False},
            True,
        ),
        (
            _state({"api_origin": "http://localhost:8765", "computer": False}),
            {"api_origin": "http://localhost:8765", "computer": False},
            False,
        ),
        (_state({"api_origin": "http://localhost:8765", "computer": False}), {}, True),
        (_NOT_FOUND, {}, False),
        (_UNREADABLE, {}, True),
        (_UNREADABLE, {"api_origin": "http://localhost:8765", "computer": False}, True),
    ],
    ids=[
        "first-write",
        "changed",
        "unchanged",
        "cleared",
        "nothing-to-clear",
        "clear-after-failed-read",
        "write-after-failed-read",
    ],
)
async def test_publish_writes_only_what_the_room_does_not_hold(
    current: nio.Response,
    content: dict[str, object],
    written: bool,
) -> None:
    """Restarts do not add a state event to every room when nothing changed."""
    client = _client(current)
    await publish_server_state(client, ROOM, lambda: content)
    client.room_get_state_event.assert_awaited_once_with(ROOM, MINDROOM_SERVER_EVENT_TYPE, AGENT)
    if written:
        client.room_put_state.assert_awaited_once_with(ROOM, MINDROOM_SERVER_EVENT_TYPE, content, state_key=AGENT)
    else:
        client.room_put_state.assert_not_awaited()


@pytest.mark.asyncio
async def test_publish_uses_the_role_current_when_the_read_returns() -> None:
    """A role edit during the room-state read is reflected in the first write."""
    role = "Old role"
    client = _client(_NOT_FOUND)

    async def read(*_args: object) -> nio.RoomGetStateEventError:
        nonlocal role
        role = ROLE
        return _NOT_FOUND

    client.room_get_state_event.side_effect = read
    await publish_server_state(client, ROOM, lambda: {"role": role})

    client.room_put_state.assert_awaited_once_with(ROOM, MINDROOM_SERVER_EVENT_TYPE, {"role": ROLE}, state_key=AGENT)


@pytest.mark.asyncio
async def test_publish_failures_never_stop_room_setup(monkeypatch: pytest.MonkeyPatch) -> None:
    """A homeserver that refuses, fails, or never answers the write only leaves Chat without the address."""
    content = {"api_origin": "http://localhost:8765", "computer": False}
    refused = _client(_NOT_FOUND)
    refused.room_put_state.return_value = nio.RoomPutStateError("Too many requests", status_code="M_LIMIT_EXCEEDED")
    failing = _client(_NOT_FOUND)
    failing.room_get_state_event.side_effect = ConnectionError
    # nio retries an unreachable homeserver without limit, so the write gives up instead of holding the join.
    hanging = _client(_NOT_FOUND)

    async def never_answers(*_args: object) -> None:
        await asyncio.Event().wait()

    hanging.room_get_state_event.side_effect = never_answers
    monkeypatch.setattr(server_state, "_PUBLISH_TIMEOUT_SECONDS", 0.05)
    with capture_logs() as logs:
        await publish_server_state(refused, ROOM, lambda: content)
        await publish_server_state(failing, ROOM, lambda: content)
        await publish_server_state(hanging, ROOM, lambda: content)
    assert [log["event"] for log in logs] == [
        "MindRoom server state was refused",
        "Publishing the MindRoom server state failed",
        "Publishing the MindRoom server state failed",
    ]


@pytest.mark.asyncio
async def test_a_room_without_state_rights_is_not_a_warning() -> None:
    """A room a person created gives an invited agent no state rights, so every restart is refused the same way."""
    client = _client(_NOT_FOUND)
    client.room_put_state.return_value = nio.RoomPutStateError(
        "Auth check failed: sender does not have enough power",
        status_code="M_FORBIDDEN",
    )
    with capture_logs() as logs:
        await publish_server_state(client, ROOM, lambda: {"api_origin": "http://localhost:8765", "computer": False})
    assert [(log["event"], log["log_level"]) for log in logs] == [
        ("MindRoom server state is not permitted in this room", "debug"),
    ]


@pytest.mark.asyncio
async def test_503_with_m_forbidden_or_m_not_found_is_transient() -> None:
    """A 503 GET M_NOT_FOUND does not skip clearing, and a 503 PUT M_FORBIDDEN logs a warning, not debug."""
    client = _client(
        nio.RoomGetStateEventError("unavailable", status_code="M_NOT_FOUND", room_id=ROOM, http_status=503),
    )
    client.room_put_state.return_value = nio.RoomPutStateError(
        "unavailable",
        status_code="M_FORBIDDEN",
        room_id=ROOM,
        http_status=503,
    )
    with capture_logs() as logs:
        await publish_server_state(client, ROOM, dict)
    client.room_put_state.assert_awaited_once_with(ROOM, MINDROOM_SERVER_EVENT_TYPE, {}, state_key=AGENT)
    assert [(log["event"], log["log_level"]) for log in logs] == [
        ("MindRoom server state was refused", "warning"),
    ]


def test_managed_rooms_let_every_entity_publish_its_server() -> None:
    """Matrix accepts a state key starting with @ only from that user, so level 0 lets each entity write only its own."""
    client = MagicMock(spec=nio.AsyncClient)
    client.user_id = "@mindroom_router:example.org"
    power_levels = client_room_admin._create_room_initial_state(client, [], [], encrypted=False, creators=frozenset())[
        0
    ]
    assert power_levels["content"]["events"][MINDROOM_SERVER_EVENT_TYPE] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("target", "changed", "published"),
    [("join", True, True), ("join", False, False), ("leave", True, False)],
    ids=["joined", "join-failed", "left"],
)
async def test_every_successful_join_publishes_the_entitys_server(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    target: str,
    changed: bool,
    published: bool,
) -> None:
    """Configured, invited, and personal rooms all join through one command, which publishes for every entity."""
    bot = _agent_bot(tmp_path)
    client = _client(_NOT_FOUND, user_id=bot.agent_user.user_id)
    bot.client = client
    # Lightweight test bots swap this command for a mock transport, so call the real one with a stand-in session.
    monkeypatch.setattr(bot, "_ingestion_session", MagicMock())
    monkeypatch.setattr(bot_module, "change_local_membership", AsyncMock(return_value=changed))
    assert await bot_module.AgentBot.change_local_membership(bot, "!room:localhost", target) is changed
    if published:
        client.room_put_state.assert_awaited_once_with(
            "!room:localhost",
            MINDROOM_SERVER_EVENT_TYPE,
            server_state_content("code", bot.config, bot.runtime_paths, api_enabled=True),
            state_key=client.user_id,
        )
    else:
        client.room_get_state_event.assert_not_awaited()
        client.room_put_state.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_join_without_the_api_publishes_no_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`mindroom run --no-api` reaches the join through the orchestrator, so Chat is not pointed at a dead address."""
    bot = _agent_bot(tmp_path)
    client = _client(_state({"api_origin": "http://localhost:8765"}), user_id=bot.agent_user.user_id)
    bot.client = client
    monkeypatch.setattr(bot, "_ingestion_session", MagicMock())
    monkeypatch.setattr(bot.orchestrator, "api_enabled", False)
    monkeypatch.setattr(bot_module, "change_local_membership", AsyncMock(return_value=True))
    await bot_module.AgentBot.change_local_membership(bot, "!room:localhost", "join")
    client.room_put_state.assert_awaited_once_with(
        "!room:localhost",
        MINDROOM_SERVER_EVENT_TYPE,
        {},
        state_key=client.user_id,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("edit", "published"),
    [({"role": ROLE}, True), ({"instructions": ["Answer briefly."]}, False)],
    ids=["role", "instructions"],
)
async def test_a_reload_that_changes_the_role_publishes_it_where_the_entity_is(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    edit: dict[str, object],
    published: bool,
) -> None:
    """A role edit applies without restarting the agent, so the running agent writes its new role in its rooms."""
    runtime_paths = orchestrator_runtime_paths(tmp_path)
    config = bind_runtime_paths(
        Config(
            agents={"helper": AgentConfig(display_name="Helper")},
            models={"default": ModelConfig(provider="openai", id="test-model")},
        ),
        runtime_paths,
    )
    orchestrator = _MultiAgentOrchestrator(runtime_paths=runtime_paths, config=config, api_enabled=False)
    matrix_ids = entity_ids(config, runtime_paths)
    clients = {}
    for name in ("helper", ROUTER_AGENT_NAME):
        user = AgentMatrixUser(
            agent_name=name,
            user_id=matrix_ids[name].full_id,
            display_name=name,
            password=TEST_PASSWORD,
        )
        bot = AgentBot(user, rooms=[], orchestrator=orchestrator)
        bot.running = True
        client = _client(_NOT_FOUND, user_id=user.user_id)
        client.rooms = {room_id: nio.MatrixRoom(room_id, user.user_id) for room_id in ("!b:localhost", "!a:localhost")}
        clients[name] = bot.client = client
        orchestrator.fleet.add(name, bot)
    monkeypatch.setattr(AgentBot, "refresh_presence", AsyncMock())
    edited = config.model_copy(update={"agents": {"helper": AgentConfig(display_name="Helper", **edit)}})
    try:
        write_config_yaml(edited, runtime_paths.config_path)
        assert await orchestrator.config_reload._update_config() is False
        assert orchestrator.agent_bots["helper"].client is clients["helper"]
    finally:
        # The stand-in clients cannot shut down a sync loop.
        for bot in orchestrator.agent_bots.values():
            bot.client = None
        await orchestrator.stop()
    actual = [
        c.args for c in clients["helper"].room_put_state.await_args_list if c.args[1] == MINDROOM_SERVER_EVENT_TYPE
    ]
    expected = [(room_id, MINDROOM_SERVER_EVENT_TYPE, {"role": ROLE}) for room_id in ("!a:localhost", "!b:localhost")]
    assert actual == (expected if published else [])
    assert all(
        c.args[1] != MINDROOM_SERVER_EVENT_TYPE for c in clients[ROUTER_AGENT_NAME].room_get_state_event.await_args_list
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("projected", [True, False], ids=["in-sync", "not-yet-in-sync"])
async def test_reload_role_survives_a_join_with_an_older_write_in_flight(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    projected: bool,
) -> None:
    """A delayed join write cannot restore the old role, even as reload writes another room concurrently."""
    bot = _agent_bot(tmp_path)
    other_room = "!second:example.org"
    client = _client(_NOT_FOUND, user_id=bot.agent_user.user_id)
    client.rooms = {other_room: nio.MatrixRoom(other_room, AGENT)}
    if projected:
        client.rooms[ROOM] = nio.MatrixRoom(ROOM, AGENT)
    bot.client = client
    monkeypatch.setattr(bot.orchestrator, "api_enabled", False)
    previous = bot.config
    previous.agents["code"].role = "Old role"
    old_write, release, other_written = (asyncio.Event() for _ in range(3))
    state: dict[str, dict[str, object]] = {}

    async def write(room_id: str, event_type: str, content: dict[str, object], *, state_key: str) -> nio.Response:
        assert (event_type, state_key) == (MINDROOM_SERVER_EVENT_TYPE, client.user_id)
        if content == {"role": "Old role"}:
            old_write.set()
            await release.wait()
        state[room_id] = content
        if room_id == other_room:
            other_written.set()
        return nio.RoomPutStateResponse(event_id="$state", room_id=room_id)

    client.room_put_state.side_effect = write
    async with asyncio.timeout(5), asyncio.TaskGroup() as tasks:
        tasks.create_task(bot._publish_server_state(ROOM))
        await old_write.wait()
        updated = previous.model_copy(update={"agents": {"code": AgentConfig(display_name="Code", role=ROLE)}})
        monkeypatch.setattr(bot.orchestrator, "config", updated)
        tasks.create_task(bot.refresh_server_state(previous))
        await other_written.wait()
        release.set()

    assert state == {ROOM: {"role": ROLE}, other_room: {"role": ROLE}}


@pytest.mark.asyncio
async def test_reloading_recall_adds_and_removes_the_hint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reloading recall replaces the published state in a joined room without replacing the bot."""
    runtime_paths = orchestrator_runtime_paths(tmp_path)
    api_main.initialize_api_app(api_main.app, runtime_paths)
    config = bind_runtime_paths(
        Config(
            agents={"helper": AgentConfig(display_name="Helper")},
            models={"default": ModelConfig(provider="openai", id="test-model")},
        ),
        runtime_paths,
    )
    orchestrator = _MultiAgentOrchestrator(runtime_paths=runtime_paths, config=config, api_enabled=True)
    user = AgentMatrixUser(
        agent_name="helper",
        user_id=entity_ids(config, runtime_paths)["helper"].full_id,
        display_name="Helper",
        password=TEST_PASSWORD,
    )
    bot = AgentBot(user, rooms=[], orchestrator=orchestrator)
    base = {"api_origin": "http://localhost:8765", "computer": False}
    enabled = {**base, "recall": {"v": 1}}
    client = make_matrix_client_mock(user_id=user.user_id)
    client.rooms = {ROOM: MagicMock()}
    client.room_put_state.return_value = nio.RoomPutStateResponse(event_id="$state", room_id=ROOM)
    bot.client = client
    bot.running = True
    orchestrator.fleet.add("helper", bot)
    monkeypatch.setattr(AgentBot, "refresh_presence", AsyncMock())
    try:
        for recall_enabled, before, after in [(True, base, enabled), (False, enabled, base)]:
            edited = config.model_copy(update={"recall": RecallConfig(enabled=recall_enabled)})
            client.room_get_state_event.return_value = nio.RoomGetStateEventResponse(
                before,
                MINDROOM_SERVER_EVENT_TYPE,
                user.user_id,
                ROOM,
            )
            client.room_put_state.reset_mock()
            write_config_yaml(edited, runtime_paths.config_path)
            assert await orchestrator.config_reload._update_config() is False
            assert orchestrator.agent_bots["helper"].client is client
            writes = [
                write for write in client.room_put_state.await_args_list if write.args[1] == MINDROOM_SERVER_EVENT_TYPE
            ]
            assert writes == [call(ROOM, MINDROOM_SERVER_EVENT_TYPE, after, state_key=user.user_id)]
    finally:
        bot.client = None
        await orchestrator.stop()


@pytest.mark.parametrize("recall_enabled", [False, True], ids=["recall-off", "recall-on"])
@pytest.mark.parametrize("public_origin", [True, False])
def test_p1_server_state_advertises_matrix_http_independently_of_origin(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    public_origin: bool,
    recall_enabled: bool,
) -> None:
    """Matrix HTTP needs an active device, while recall needs a direct API origin."""
    env = (
        {"MINDROOM_PUBLIC_URL": "https://mindroom.example.org"}
        if public_origin
        else {"MINDROOM_PORT": "tcp://10.0.0.1:8765"}
    )
    paths = _paths(tmp_path, **env)
    monkeypatch.setattr(server_state, "worker_computer_provider", lambda *_args: object())
    config = Config(
        agents={"helper": AgentConfig(display_name="Helper", role=" Helper ")},
        recall=RecallConfig(enabled=recall_enabled),
    )
    expected: dict[str, object] = {"role": "Helper", "matrix_http": {"v": 1, "device_id": "DEV1234567"}}
    if public_origin:
        expected |= {"api_origin": "https://mindroom.example.org", "computer": True}
        if recall_enabled:
            expected["recall"] = {"v": 1}
    assert (
        server_state_content("helper", config, paths, api_enabled=True, matrix_http_device_id="DEV1234567") == expected
    )
    assert server_state_content("helper", config, paths, api_enabled=False, matrix_http_device_id="DEV1234567") == {
        "role": "Helper",
    }


@pytest.mark.parametrize(
    ("value", "advertised"),
    [(None, True), ("", True), ("true", True), ("false", False), ("0", False)],
    ids=["unset", "blank", "true", "false", "zero"],
)
def test_server_state_omits_matrix_http_when_disabled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    value: str | None,
    advertised: bool,
) -> None:
    """Turning Matrix HTTP off removes only the hint Chat uses to pick the Matrix carrier."""
    origin = "https://mindroom.example.org"
    env = {} if value is None else {"MINDROOM_MATRIX_HTTP_ENABLED": value}
    paths = _paths(tmp_path, MINDROOM_PUBLIC_URL=origin, **env)
    monkeypatch.setattr(server_state, "worker_computer_provider", lambda *_args: "browser")
    config = Config(agents={"helper": AgentConfig(display_name="Helper", role=ROLE)})
    expected: dict[str, object] = {"api_origin": origin, "computer": True, "role": ROLE}
    if advertised:
        expected["matrix_http"] = {"v": 1, "device_id": "DEV1234567"}
    assert (
        server_state_content("helper", config, paths, api_enabled=True, matrix_http_device_id="DEV1234567") == expected
    )


@pytest.mark.parametrize(
    ("olm", "device", "advertised"),
    [(None, "DEV1234567", False), (object(), "", False), (object(), "DEV1234567", True)],
)
def test_browser_hint_requires_a_live_olm_device(tmp_path: Path, olm: object, device: str, advertised: bool) -> None:
    """A device ID alone does not prove the bot can use Olm."""
    bot = _agent_bot(tmp_path)
    client = make_matrix_client_mock(user_id=bot.agent_user.user_id)
    client.olm = olm
    client.device_id = device
    bot.client = client
    assert ("matrix_http" in bot._server_state_content(bot.config)) is advertised
