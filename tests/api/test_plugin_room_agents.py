"""Plugin routes learn which of a room's agents their caller may use there, and the workspace each gives them.

They ask the worker Computer's question through the same check, and each workspace's root is the one a turn of that
agent for that caller resolves.
"""

from __future__ import annotations

import asyncio
import re
import sys
import threading
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import nio
import pytest
from fastapi import FastAPI, HTTPException, Request
from structlog.testing import capture_logs

from mindroom.api import config_lifecycle
from mindroom.api.app_state import ensure_app_state
from mindroom.api.client_sessions import client_session_store
from mindroom.api.main import bind_embedded_runtime
from mindroom.background_tasks import wait_for_background_tasks
from mindroom.config.access import ResponderAccessConfig
from mindroom.config.agent import AgentConfig, AgentPrivateConfig, TeamConfig
from mindroom.config.main import Config
from mindroom.config.runtime import validate_config_with_runtime_tools
from mindroom.constants import ROUTER_AGENT_NAME, resolve_runtime_paths, tracking_dir
from mindroom.contacts.store import ContactParty, ContactRecord, ContactSide, update_contacts
from mindroom.credentials.manager import get_runtime_credentials_manager
from mindroom.orchestration.plugin_http_runtime import bind_room_members
from mindroom.plugin_http import AgentWorkspace, RoomReader, require_room_reader
from mindroom.runtime_resolution import ResolvedAgentRuntime, resolve_agent_runtime
from mindroom.tool_system.metadata import get_tool_by_name
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.settings import ToolConfigOverrideError, offered_functions
from mindroom.tool_system.worker_routing import build_tool_execution_identity, normal_worker_key
from tests.access_schema_support import joined_members_response
from tests.identity_helpers import entity_ids
from tests.runtime_fakes import RecordingRouter, ready_runtime
from tests.runtime_fixture_helpers import bind_runtime_paths, test_runtime_paths
from tests.support.plugins import publish_test_plugins
from tests.test_generated_agents import _load, _personal, _with_template

if TYPE_CHECKING:
    from collections.abc import Awaitable
    from pathlib import Path

    from mindroom.constants import RuntimePaths

pytestmark = pytest.mark.usefixtures("enforce_turn_authorization")

ROOM = "!room:localhost"
ALICE = "@alice:localhost"
BOB = "@bob:localhost"
CAROL = "@carol:localhost"
DAVE = "@dave:localhost"
# Bob's power level keeps him from posting; Alice and Carol may post.
POWER_LEVELS = {"users": {ALICE: 100, CAROL: 10}, "events_default": 10}
READ_ONLY_FILE = {"file": {"exclude_tools": ["write_file", "edit_file"]}}
# The functions of each built-in toolkit that change the workspace's files, by writing them or by running code there.
WRITING_FUNCTIONS = {
    "filesystem": ("write_file", "edit_file"),
    "script": ("script_write",),
    "workflow": ("workflow_write",),
    "claude_agent": ("claude_agent_write",),
    "docker": ("docker_container", "docker_resource"),
}


def _agents() -> dict[str, AgentConfig]:
    """A shared agent with files and a shell that Carol may not use, and a private one whose files only read."""
    return {
        "coder": AgentConfig(
            display_name="Coder",
            tools=["file", "shell"],
            access=ResponderAccessConfig(users=[ALICE, BOB]),
            terminals="type",
        ),
        "notes": AgentConfig(
            display_name="Notes",
            tools=[READ_ONLY_FILE],
            private=AgentPrivateConfig(per="user"),
            access=ResponderAccessConfig(users=[ALICE, BOB, CAROL]),
        ),
    }


class _Room:
    """A running router, Alice, Bob, Carol, and the ``joined`` agents in ``ROOM``, which the API serves ``config`` for.

    The runtime is the production one, so each access check refreshes grants through the runtime's own refresh.
    """

    def __init__(self, config: Config, paths: RuntimePaths, joined: tuple[str, ...]) -> None:
        self.paths = paths
        self.config = config
        self.ids = {name: matrix_id.full_id for name, matrix_id in entity_ids(config, paths).items()}
        members = [ALICE, BOB, CAROL, self.ids[ROUTER_AGENT_NAME], *(self.ids[name] for name in joined)]
        self.client = SimpleNamespace(
            user_id=self.ids[ROUTER_AGENT_NAME],
            rooms={ROOM: nio.MatrixRoom(ROOM, self.ids[ROUTER_AGENT_NAME])},
            joined_members=AsyncMock(return_value=joined_members_response(ROOM, *members)),
            joined_rooms=AsyncMock(return_value=nio.JoinedRoomsResponse(rooms=[ROOM])),
            room_get_state=AsyncMock(
                return_value=nio.RoomGetStateResponse(
                    [
                        {"type": "m.room.create", "state_key": "", "sender": ALICE, "content": {"room_version": "10"}},
                        {"type": "m.room.power_levels", "state_key": "", "sender": ALICE, "content": POWER_LEVELS},
                    ],
                    ROOM,
                ),
            ),
        )
        self.router = RecordingRouter(self.client, config)
        self.runtime = ready_runtime(config, paths)
        self.runtime.fleet.add(ROUTER_AGENT_NAME, self.router)  # type: ignore[arg-type]
        self.app = FastAPI()
        state = ensure_app_state(self.app)
        state.api_state = config_lifecycle.ApiState(
            threading.Lock(),
            config_lifecycle.ApiSnapshot(1, self.paths, runtime_config=self.config),
        )
        bind_embedded_runtime(self.app, self.runtime.embedded_runtime())
        # Another running bot in the room answers room reads while the router is down; each agent's own bot runs too.
        self.other = SimpleNamespace(client=self.client, running=True, config=config)
        self.bots = {ROUTER_AGENT_NAME: self.router, "other": self.other}
        bind_room_members(self.app, self.bots)  # type: ignore[arg-type]
        self.apply(config)

    def serve(self, config: Config) -> None:
        """Serve ``config`` from the API, as a config save does."""
        state = config_lifecycle.require_api_state(self.app)
        state.snapshot = config_lifecycle.ApiSnapshot(state.snapshot.generation + 1, self.paths, runtime_config=config)

    def apply(self, config: Config) -> None:
        """Run ``config`` in the runtime, as a reload does once the API serves it."""
        self.runtime.config = config
        for name in config.agents:
            self.bots.setdefault(name, SimpleNamespace(client=self.client, running=True))
        for bot in self.bots.values():
            bot.config = config

    def refreshes(self) -> int:
        """How many grant refreshes the router's client has served."""
        return self.client.joined_rooms.await_count

    async def agents(self, user_id: str) -> list[AgentWorkspace]:
        return await (await self._reader(user_id)).agents()

    async def agent(self, user_id: str, agent_user_id: str) -> AgentWorkspace:
        return await (await self._reader(user_id)).agent(agent_user_id)

    async def _reader(self, user_id: str) -> RoomReader:
        token = client_session_store(self.app).create(user_id).token
        request = Request(
            {"type": "http", "app": self.app, "headers": [(b"authorization", f"Bearer {token}".encode())]},
        )
        return await require_room_reader(request, ROOM)


def _paths(tmp_path: Path, **env: str) -> RuntimePaths:
    """A runtime whose agents' shell commands run in a dedicated Docker worker, unless ``env`` places them elsewhere."""
    paths = test_runtime_paths(tmp_path)
    return resolve_runtime_paths(
        config_path=paths.config_path,
        storage_path=paths.storage_root,
        process_env={**paths.process_env, "MINDROOM_WORKER_BACKEND": "docker", **env},
    )


def _room(
    tmp_path: Path,
    agents: dict[str, AgentConfig],
    *,
    joined: tuple[str, ...] | None = None,
    **env: str,
) -> _Room:
    """A room with ``agents``, all of them joined unless ``joined`` names some, under a runtime ``env`` changes."""
    config = Config(agents=agents, server_emoji={"enabled": True})
    return _Room(config, _paths(tmp_path, **env), joined or tuple(agents))


async def _status(read: Awaitable[object]) -> tuple[int, object]:
    """The status and detail a read answers: 200 and None when it returns, else its HTTP error's."""
    try:
        async with asyncio.timeout(5):
            await read
    except HTTPException as error:
        return error.status_code, error.detail
    return 200, None


def _turn(room: _Room, agent_name: str, requester_id: str) -> ResolvedAgentRuntime:
    """The runtime a turn of ``agent_name`` for ``requester_id`` in a thread of ``ROOM`` resolves."""
    identity = build_tool_execution_identity(
        channel="matrix",
        agent_name=agent_name,
        runtime_paths=room.paths,
        requester_id=requester_id,
        room_id=ROOM,
        thread_id="$thread",
        resolved_thread_id="$thread",
        session_id="session",
    )
    return resolve_agent_runtime(agent_name, room.config, room.paths, identity)


def _turn_root(room: _Room, agent_name: str, requester_id: str) -> Path:
    """The workspace a turn of ``agent_name`` for ``requester_id`` in a thread of ``ROOM`` resolves."""
    return _turn(room, agent_name, requester_id).workspace.root


def _turn_worker(room: _Room, agent_name: str, requester_id: str) -> str | None:
    """The key of the dedicated worker a turn of ``agent_name`` for ``requester_id`` in a thread of ``ROOM`` uses."""
    return normal_worker_key(_turn(room, agent_name, requester_id).execution.worker_target)


def _access(workspaces: list[AgentWorkspace]) -> list[tuple[str, str, str]]:
    return [(workspace.name, workspace.files, workspace.terminal) for workspace in workspaces]


@pytest.mark.asyncio
async def test_agents_lists_those_the_caller_may_use_in_config_order_with_what_they_may_do(tmp_path: Path) -> None:
    """Writing and typing need power to post; files that only read never write; the roots are the turns' own."""
    room = _room(tmp_path, _agents())

    alice = await room.agents(ALICE)
    bob = await room.agents(BOB)
    carol = await room.agents(CAROL)

    assert _access(alice) == [("coder", "write", "type"), ("notes", "read", "none")]
    assert _access(bob) == [("coder", "read", "watch"), ("notes", "read", "none")]
    assert _access(carol) == [("notes", "read", "none")]
    coder = alice[0]
    assert (coder.user_id, coder.display_name, coder.private) == (room.ids["coder"], "Coder", False)
    assert coder.config is room.config
    assert coder.root == bob[0].root == _turn_root(room, "coder", ALICE)
    assert not coder.root.exists()
    assert (alice[1].private, alice[1].root, bob[1].root, carol[0].root) == (
        True,
        _turn_root(room, "notes", ALICE),
        _turn_root(room, "notes", BOB),
        _turn_root(room, "notes", CAROL),
    )
    assert len({alice[1].root, bob[1].root, carol[0].root}) == 3


@pytest.mark.asyncio
async def test_each_workspace_names_the_worker_the_caller_s_turns_use(tmp_path: Path) -> None:
    """Callers of a shared agent share its worker, and each caller of a per-user private agent gets their own."""
    room = _room(tmp_path, _agents())

    alice = await room.agents(ALICE)
    bob = await room.agents(BOB)

    workers = [normal_worker_key(workspace.worker_target) for workspace in (*alice, *bob)]
    assert workers == [
        _turn_worker(room, "coder", ALICE),
        _turn_worker(room, "notes", ALICE),
        _turn_worker(room, "coder", BOB),
        _turn_worker(room, "notes", BOB),
    ]
    assert workers[0] == workers[2]
    assert len({workers[0], workers[1], workers[3]}) == 3
    assert None not in workers


@pytest.mark.asyncio
async def test_a_bridge_alias_opens_the_workspace_its_person_s_turns_use(tmp_path: Path) -> None:
    """A caller signed in as a bridge alias of Alice gets the private root Alice's turns resolve, not one of its own."""
    alias = "@telegram_alice:localhost"
    config = Config(agents=_agents(), authorization={"aliases": {ALICE: [alias]}})
    room = _Room(config, _paths(tmp_path), ("coder", "notes"))
    room.client.joined_members.return_value = joined_members_response(ROOM, alias, *room.ids.values())

    (coder, notes) = await room.agents(alias)

    assert (coder.name, notes.name, notes.root) == ("coder", "notes", _turn_root(room, "notes", ALICE))


@pytest.mark.asyncio
async def test_an_agent_not_joined_or_refusing_the_caller_is_left_out(tmp_path: Path) -> None:
    """Only joined agents whose access rules admit the caller are listed; the others answer 403 by name."""
    room = _room(tmp_path, _agents(), joined=("coder",))

    assert _access(await room.agents(CAROL)) == []
    assert await _status(room.agent(CAROL, room.ids["coder"])) == (403, "Requester cannot use this agent.")
    assert await _status(room.agent(ALICE, room.ids["notes"])) == (
        403,
        "Requester and agent must both be joined to this room.",
    )
    assert (await room.agent(ALICE, room.ids["coder"])).files == "write"


@pytest.mark.asyncio
async def test_agent_refuses_a_user_that_is_no_current_agent(tmp_path: Path) -> None:
    """The router, a team, a person, and an unknown user are no agent anyone opens."""
    team = TeamConfig(display_name="Crew", role="Coordinate", agents=["coder"], mode="coordinate")
    room = _Room(Config(agents=_agents(), teams={"crew": team}), test_runtime_paths(tmp_path), ("coder", "crew"))

    for user_id in (room.ids[ROUTER_AGENT_NAME], room.ids["crew"], BOB, "@ghost:localhost"):
        assert await _status(room.agent(ALICE, user_id)) == (403, "The selected user is not a current agent.")


@pytest.mark.parametrize(
    ("tools", "files"),
    [
        ([{"file": {"exclude_tools": ["write_file"]}}], "write"),
        ([{"file": {"enable_delete_file": True, **READ_ONLY_FILE["file"]}}], "read"),
        ([{"filesystem": {"enable_delete_file": True, "include_tools": ["delete_file"]}}], "read"),
        ([{"file": READ_ONLY_FILE["file"]}], "read"),
        ([{"file": {"include_tools": ["delete_file"]}}], "none"),
        ([{"coding": {"include_tools": ["read_file", "grep"]}}], "read"),
        ([{"shell": {"enable_run_shell_command": False}}], "none"),
        (["matrix_message"], "read"),
        (["calculator"], "none"),
    ],
)
@pytest.mark.asyncio
async def test_files_follow_what_each_toolkit_offers_by_its_own_settings(
    tmp_path: Path,
    tools: list[object],
    files: str,
) -> None:
    """Toolkits that take local paths give read; those that edit files or run code give write."""
    room = _room(tmp_path, {"helper": AgentConfig(display_name="Helper", tools=tools, access={"users": [ALICE]})})

    assert _access(await room.agents(ALICE)) == [("helper", files, "none")]


# Where the agent's shell runs: in the primary process, the shared runner seeing only its own storage, the shared runner
# mounting the agents' storage, or a dedicated worker.
_PRIMARY = {"MINDROOM_WORKER_BACKEND": "static_runner"}
_SCRATCH_RUNNER = {"MINDROOM_WORKER_BACKEND": "static_runner", "MINDROOM_SANDBOX_PROXY_URL": "http://runner:8766"}
_STORAGE_RUNNER = {**_SCRATCH_RUNNER, "MINDROOM_STATIC_RUNNER_AGENT_STORAGE": "true"}


@pytest.mark.parametrize(
    ("mode", "env", "other_tools", "files"),
    [
        ("read_only", _PRIMARY, [], "read"),
        ("workspace_write", _PRIMARY, [], "write"),
        ("off", _PRIMARY, [], "write"),
        ("read_only", _STORAGE_RUNNER, [], "write"),
        ("read_only", _PRIMARY, ["filesystem"], "write"),
    ],
)
@pytest.mark.asyncio
async def test_workspace_files_reflect_local_shell_sandbox_mode(
    tmp_path: Path,
    mode: str,
    env: dict[str, str],
    other_tools: list[str],
    files: str,
) -> None:
    """Only a primary-local read-only shell stops counting as a workspace writer."""
    helper = AgentConfig(
        display_name="Helper",
        tools=[{"shell": {"local_sandbox": mode}}, *other_tools],
        access={"users": [ALICE]},
    )
    room = _room(tmp_path, {"helper": helper}, **env)
    assert _access(await room.agents(ALICE)) == [("helper", files, "none")]


@pytest.mark.parametrize(
    ("terminals", "env", "alice", "bob"),
    [
        ("type", {}, "type", "watch"),
        ("type", _STORAGE_RUNNER, "type", "watch"),
        ("type", _SCRATCH_RUNNER, "watch", "watch"),
        ("type", _PRIMARY, "none", "none"),
        ("watch", {}, "watch", "watch"),
        ("watch", _STORAGE_RUNNER, "watch", "watch"),
        ("watch", _SCRATCH_RUNNER, "watch", "watch"),
        ("watch", _PRIMARY, "none", "none"),
        (None, {}, "none", "none"),
        (None, _STORAGE_RUNNER, "none", "none"),
        (None, _SCRATCH_RUNNER, "none", "none"),
        (None, _PRIMARY, "none", "none"),
    ],
)
@pytest.mark.asyncio
async def test_people_get_terminals_only_as_the_agent_allows_and_type_only_where_its_shell_works_in_its_workspace(
    tmp_path: Path,
    terminals: str | None,
    env: dict[str, str],
    alice: str,
    bob: str,
) -> None:
    """Terminals run beside a worker's shell, for people only as far as ``terminals`` allows, which is ``none`` unset.

    Alice, who may post, types where the agent allows typing and that worker mounts the workspace.
    """
    setting = {} if terminals is None else {"terminals": terminals}
    helper = AgentConfig(display_name="Helper", tools=["shell"], access={"users": [ALICE, BOB]}, **setting)
    room = _room(tmp_path, {"helper": helper}, **env)

    assert [workspace.terminal for workspace in await room.agents(ALICE)] == [alice]
    assert [workspace.terminal for workspace in await room.agents(BOB)] == [bob]


@pytest.mark.parametrize(
    ("env", "tools", "files"),
    [
        ({}, ["file"], "write"),
        (_PRIMARY, ["file"], "write"),
        (_STORAGE_RUNNER, ["file"], "write"),
        (_SCRATCH_RUNNER, ["file"], "read"),
        (_SCRATCH_RUNNER, ["shell", "terminal"], "read"),
    ],
)
@pytest.mark.asyncio
async def test_a_writing_toolkit_writes_only_where_it_works_in_the_workspace(
    tmp_path: Path,
    env: dict[str, str],
    tools: list[str],
    files: str,
) -> None:
    """In the primary or a worker that mounts the workspace a writing toolkit writes; on a scratch runner it only reads."""
    helper = AgentConfig(display_name="Helper", tools=tools, access={"users": [ALICE]})
    room = _room(tmp_path, {"helper": helper}, **env)

    assert [workspace.files for workspace in await room.agents(ALICE)] == [files]


@pytest.mark.parametrize("env", [{}, _SCRATCH_RUNNER, _PRIMARY])
@pytest.mark.asyncio
async def test_the_terminal_toolkit_adds_nothing_to_what_the_shell_gives(tmp_path: Path, env: dict[str, str]) -> None:
    """It types only into the agent's shell, so an agent with both may do what one with the shell alone may."""
    access = ResponderAccessConfig(users=[ALICE, BOB])
    agents = {
        "both": AgentConfig(display_name="Both", tools=["shell", "terminal"], access=access, terminals="type"),
        "shell": AgentConfig(display_name="Shell", tools=["shell"], access=access, terminals="type"),
        "terminal": AgentConfig(display_name="Terminal", tools=["terminal"], access=access, terminals="type"),
    }
    room = _room(tmp_path, agents, **env)

    for caller in (ALICE, BOB):
        both, shell, terminal = _access(await room.agents(caller))
        assert both[1:] == shell[1:]
        assert terminal[1:] == ("none", "none")
    assert _access(await room.agents(BOB))[0][1] == "read"


PLUGIN_TOOLS = """
from mindroom.plugin_api import (
    ConfigField, FunctionDisableRule, ToolCategory, ToolFileAccess, Toolkit, register_tool_with_metadata, tool,
)


class NotesTools(Toolkit):
    name = "notes"

    def __init__(self, *, allow_edits: bool = {default}) -> None:
        super().__init__()
        if not allow_edits:
            self.functions.pop("save_note")

    @tool
    def read_note(self, path: str) -> str:
        \"\"\"Read a note.

        Args:
            path: The note's path.
        \"\"\"
        return path

    @tool
    def save_note(self, path: str) -> str:
        \"\"\"Save a note.

        Args:
            path: The note's path.
        \"\"\"
        return path


@register_tool_with_metadata(
    name="notes",
    file_access=ToolFileAccess.{file_access},
    executes_code={executes_code},
    function_names={names!r},
    workspace_writers={writers!r},
    {field_group}=[ConfigField(name="allow_edits", label="Allow edits", type="boolean", required=False,
                               default={default})],
    {exclusion},
    display_name="Notes",
    description="Notes in the workspace",
    category=ToolCategory.PRODUCTIVITY,
)
def notes_tools() -> type[NotesTools]:
    return NotesTools
"""

_NOTES_WRITE_RULE = 'disabled_function_rules=(FunctionDisableRule("allow_edits", ("save_note",)),)'


def _write_notes_plugin(tmp_path: Path, tools_source: str) -> None:
    """Write a path plugin without loading or publishing it."""
    plugin = tmp_path / "plugins" / "notes"
    plugin.mkdir(parents=True)
    (plugin / "mindroom.plugin.json").write_text('{"name": "notes", "tools_module": "tools.py"}')
    (plugin / "tools.py").write_text(tools_source)


def _room_with_notes_plugin(tmp_path: Path, tools_source: str, tool: object) -> _Room:
    """Publish the Notes plugin and make it available to a room agent."""
    _write_notes_plugin(tmp_path, tools_source)
    paths = test_runtime_paths(tmp_path)
    helper = AgentConfig(display_name="Helper", tools=[tool], access={"users": [ALICE]})
    config = bind_runtime_paths(Config(plugins=["./plugins/notes"], agents={"helper": helper}), paths)
    publish_test_plugins(config, paths)
    return _Room(config, paths, ("helper",))


def test_cold_config_validation_applies_notes_rules_without_candidate_modules(tmp_path: Path) -> None:
    """An unrelated approval rule needs the Notes preview after the candidate plugin has been unloaded."""
    _write_notes_plugin(
        tmp_path,
        PLUGIN_TOOLS.format(
            file_access="AGENT",
            executes_code=False,
            names=("read_note", "save_note"),
            writers=("save_note",),
            field_group="config_fields",
            default=False,
            exclusion=_NOTES_WRITE_RULE,
        ),
    )
    _, candidate, skipped = validate_config_with_runtime_tools(
        {
            "plugins": ["./plugins/notes"],
            "models": {"default": {"provider": "openai", "id": "test-model"}},
            "agents": {"helper": {"display_name": "Helper", "tools": ["notes", "filesystem"]}},
            "tool_approval": {"rules": [{"match": "write_file", "action": "require_approval"}]},
        },
        test_runtime_paths(tmp_path),
    )

    assert skipped == ()
    notes = candidate.entries["notes"]
    assert notes.factory is not None
    assert notes.factory.__module__ not in sys.modules
    assert offered_functions(notes, {}) == (frozenset({"read_note"}), False)


@pytest.mark.parametrize(
    ("file_access", "executes_code", "writers", "tool", "files"),
    [
        ("AGENT", False, (), "notes", "read"),
        ("NONE", True, (), "notes", "write"),
        ("NONE", True, (), {"notes": {"include_tools": []}}, "none"),
        ("NONE", True, (), {"notes": {"include_tools": ["read_note"]}}, "write"),
        ("AGENT", False, ("save_note",), "notes", "write"),
        pytest.param(
            "AGENT",
            False,
            ("save_note",),
            {"notes": {"allow_edits": False}},
            "read",
            id="constructor-disables-writer",
        ),
        ("AGENT", False, ("save_note",), {"notes": {"include_tools": ["save_note"]}}, "write"),
        ("AGENT", False, ("save_note",), {"notes": {"include_tools": ["read_note"]}}, "read"),
        ("NONE", True, ("save_note",), {"notes": {"include_tools": ["read_note"]}}, "read"),
        ("AGENT", False, ("save_note",), {"notes": {"exclude_tools": ["save_note"]}}, "read"),
        ("NONE", True, ("save_note",), {"notes": {"exclude_tools": ["save_note"]}}, "read"),
    ],
)
@pytest.mark.asyncio
async def test_a_plugin_toolkit_that_names_no_functions_counts_by_its_declarations(
    tmp_path: Path,
    file_access: str,
    executes_code: bool,
    writers: tuple[str, ...],
    tool: object,
    files: str,
) -> None:
    """A plugin toolkit that declares no function names counts as offering what its build offers, unless filtered off.

    One that names its writing functions writes through those alone, else through any function when it runs code.
    """
    tools_source = PLUGIN_TOOLS.format(
        file_access=file_access,
        executes_code=executes_code,
        names=(),
        writers=writers,
        field_group="config_fields",
        default=True,
        exclusion=_NOTES_WRITE_RULE,
    )
    room = _room_with_notes_plugin(tmp_path, tools_source, tool)

    assert _access(await room.agents(ALICE)) == [("helper", files, "none")]


@pytest.mark.parametrize(
    "exclusion",
    [
        pytest.param(_NOTES_WRITE_RULE, id="rule"),
        pytest.param('function_action_toggles={"save_note": ("allow_edits",)}', id="action-toggles"),
    ],
)
@pytest.mark.parametrize(("tool", "files"), [("notes", "read"), ({"notes": {"allow_edits": True}}, "write")])
@pytest.mark.asyncio
async def test_a_plugin_writer_off_by_default_in_agent_overrides_does_not_grant_workspace_write(
    tmp_path: Path,
    exclusion: str,
    tool: object,
    files: str,
) -> None:
    """Room access follows the constructor's agent-only default unless the agent explicitly enables edits."""
    tools_source = PLUGIN_TOOLS.format(
        file_access="AGENT",
        executes_code=False,
        names=(),
        writers=("save_note",),
        field_group="agent_override_fields",
        default=False,
        exclusion=exclusion,
    )
    room = _room_with_notes_plugin(tmp_path, tools_source, tool)

    assert _access(await room.agents(ALICE)) == [("helper", files, "none")]


def test_the_built_in_toolkits_declare_their_writing_functions_among_their_own() -> None:
    """Exactly these toolkits name what writes, and a renamed function would otherwise turn ``write`` into ``read``."""
    tools = builtin_tool_registry().entries
    declared = {name: set(metadata.workspace_writers) for name, metadata in tools.items() if metadata.workspace_writers}

    assert declared == {name: set(functions) for name, functions in WRITING_FUNCTIONS.items()}
    for name, functions in declared.items():
        assert functions <= set(tools[name].function_names), name


def _writing_toolkit_cases() -> list[tuple[object, str]]:
    """Each writing toolkit as it is, with each of its writing functions alone, and with none of them."""
    cases: list[tuple[object, str]] = []
    for name, functions in WRITING_FUNCTIONS.items():
        cases.append((name, "write"))
        if name in ("script", "workflow"):  # They take no function filters.
            continue
        cases.extend(({name: {"include_tools": [function]}}, "write") for function in functions)
        cases.append(({name: {"exclude_tools": list(functions)}}, "read"))
    return cases


@pytest.mark.parametrize(("tool", "files"), _writing_toolkit_cases())
@pytest.mark.asyncio
async def test_a_writing_toolkit_writes_through_its_writing_functions_alone(
    tmp_path: Path,
    tool: object,
    files: str,
) -> None:
    """Each built-in toolkit that writes or runs code gives ``write`` exactly while one of its writing functions is on."""
    room = _room(tmp_path, {"helper": AgentConfig(display_name="Helper", tools=[tool], access={"users": [ALICE]})})

    assert _access(await room.agents(ALICE)) == [("helper", files, "none")]


@pytest.mark.asyncio
async def test_a_setting_saved_on_the_dashboard_counts_like_an_authored_one(tmp_path: Path) -> None:
    """A stored filter, even one saved as legacy comma-separated text, takes writing functions away as the build does."""
    room = _room(tmp_path, {"helper": AgentConfig(display_name="Helper", tools=["file"], access={"users": [ALICE]})})
    assert _access(await room.agents(ALICE)) == [("helper", "write", "none")]

    get_runtime_credentials_manager(room.paths).save_credentials(
        "filesystem",
        {"exclude_tools": "write_file, edit_file"},
    )

    assert _access(await room.agents(ALICE)) == [("helper", "read", "none")]


@pytest.mark.parametrize("service", ["file", "coding"])
@pytest.mark.asyncio
async def test_settings_stored_under_an_old_name_stop_the_toolkit_and_its_workspace_grant(
    tmp_path: Path,
    service: str,
) -> None:
    """A dashboard document saved for file or coding is never guessed at: no toolkit and no grant until it is moved."""
    room = _room(tmp_path, {"helper": AgentConfig(display_name="Helper", tools=[service], access={"users": [ALICE]})})
    manager = get_runtime_credentials_manager(room.paths)
    manager.save_credentials(service, {"_source": "ui"})
    assert _access(await room.agents(ALICE)) == [("helper", "write", "none")]

    manager.save_credentials(service, {"_source": "ui", "exclude_tools": ["write_file", "edit_file"]})

    assert _access(await room.agents(ALICE)) == []
    message = f"under '{service}'.*delete them, and save any you still want under 'filesystem'"
    with pytest.raises(ToolConfigOverrideError, match=message):
        await room.agent(ALICE, room.ids["helper"])
    with pytest.raises(ToolConfigOverrideError, match=message):
        get_tool_by_name("filesystem", room.paths, tools=builtin_tool_registry(), worker_target=None)


@pytest.mark.parametrize(
    ("stored", "replacement"),
    [
        ({"enable_save_file": False}, "exclude_tools: [write_file]"),
        ({"exclude_tools": ["save_file", "replace_file_chunk"]}, "exclude_tools: [write_file]"),
    ],
)
@pytest.mark.asyncio
async def test_old_settings_copied_under_filesystem_stop_the_toolkit_and_its_workspace_grant(
    tmp_path: Path,
    stored: dict[str, object],
    replacement: str,
) -> None:
    """An old document saved again as it was would be ignored, so it fails like the same settings in the config."""
    room = _room(tmp_path, {"helper": AgentConfig(display_name="Helper", tools=["file"], access={"users": [ALICE]})})
    get_runtime_credentials_manager(room.paths).save_credentials("filesystem", {"_source": "ui", **stored})

    assert _access(await room.agents(ALICE)) == []
    with pytest.raises(ToolConfigOverrideError, match=re.escape(replacement)):
        get_tool_by_name("filesystem", room.paths, tools=builtin_tool_registry(), worker_target=None)


@pytest.mark.asyncio
async def test_retired_stored_claude_agent_filters_fail_closed_and_block_workspace_write_grant(
    tmp_path: Path,
) -> None:
    """Stored dashboard filters naming retired claude_agent writers fail closed instead of granting write access."""
    room = _room(
        tmp_path,
        {"helper": AgentConfig(display_name="Helper", tools=["claude_agent"], access={"users": [ALICE]})},
    )
    manager = get_runtime_credentials_manager(room.paths)
    assert _access(await room.agents(ALICE)) == [("helper", "write", "none")]

    manager.save_credentials(
        "claude_agent",
        {"_source": "ui", "exclude_tools": ["claude_start_session", "claude_send"]},
    )

    assert _access(await room.agents(ALICE)) == []
    with pytest.raises(
        ToolConfigOverrideError,
        match=r"claude_agent: stored setting exclude_tools:.*claude_agent_write",
    ):
        await room.agent(ALICE, room.ids["helper"])
    with pytest.raises(
        ToolConfigOverrideError,
        match=r"claude_agent: stored setting exclude_tools:.*claude_agent_write",
    ):
        get_tool_by_name("claude_agent", room.paths, tools=builtin_tool_registry(), worker_target=None)


@pytest.mark.parametrize(
    ("toolkit_name", "stored", "replacement", "expected_guidance"),
    [
        ("terminal", {"exclude_tools": ["terminal_open"]}, "terminal_write", None),
        ("thread_model", {"exclude_tools": ["switch_thread_model"]}, "thread_model", None),
        ("thread_snooze", {"exclude_tools": ["snooze_thread"]}, "thread_snooze", None),
        ("thread_resolution", {"exclude_tools": ["resolve_thread"]}, "thread_resolution", None),
        ("serper", {"exclude_tools": ["scrape_webpage"]}, "serper", "`enable_*` settings"),
        ("hackernews", {"exclude_tools": ["get_top_hackernews_stories"]}, "hackernews", "`enable_*` settings"),
        (
            "google_bigquery",
            {"exclude_tools": ["list_tables"]},
            "google_bigquery_inspect",
            "`list_tables`/`describe_table` settings",
        ),
        ("usage_stats", {"exclude_tools": ["get_all_usage"]}, "usage_stats", None),
        ("attachments", {"exclude_tools": ["register_attachment"]}, "attachment", None),
        ("triggers", {"exclude_tools": ["create_trigger"]}, "triggers_write", None),
        ("triggers", {"exclude_tools": ["triggers"]}, "`triggers_read`, `triggers_write`", None),
        ("slack", {"exclude_tools": ["slack_watch"]}, "triggers_write", None),
        ("matrix_api", {"exclude_tools": ["matrix_api"]}, "`matrix_api_read`, `matrix_api_write`", None),
    ],
)
def test_retired_stored_tool_filters_fail_closed_across_consolidated_toolkits(
    tmp_path: Path,
    toolkit_name: str,
    stored: dict[str, object],
    replacement: str,
    expected_guidance: str | None,
) -> None:
    """Stored dashboard settings naming retired consolidated functions fail closed in resolve_tool_settings."""
    paths = test_runtime_paths(tmp_path)
    manager = get_runtime_credentials_manager(paths)
    manager.save_credentials(toolkit_name, {"_source": "ui", **stored})

    with pytest.raises(
        ToolConfigOverrideError,
        match=rf"{toolkit_name}: stored setting exclude_tools:.*{replacement}",
    ) as exc_info:
        get_tool_by_name(
            toolkit_name,
            paths,
            tools=builtin_tool_registry(),
            credentials_manager=manager,
            worker_target=None,
        )
    if expected_guidance is not None:
        message = str(exc_info.value)
        assert expected_guidance in message
        assert "tool_approval.rules" in message
        assert "no per-action allowlist filter" not in message


def test_retired_desktop_override_filter_fails_closed(tmp_path: Path) -> None:
    """Authored desktop function filters naming retired `desktop` fail closed and name the split functions."""
    paths = test_runtime_paths(tmp_path)
    with pytest.raises(
        ToolConfigOverrideError,
        match=r"desktop\.exclude_tools: desktop.*`desktop_read`, `desktop_control`.*`run_desktop_shell`",
    ):
        get_tool_by_name(
            "desktop",
            paths,
            tools=builtin_tool_registry(),
            tool_config_overrides={"exclude_tools": ["desktop"]},
            worker_target=None,
        )


@pytest.mark.asyncio
async def test_pending_membership_policy_answers_503_until_matrix_confirms_it(tmp_path: Path) -> None:
    """While the router's rooms are unknown, a check that waits on a room grant answers 503, never a guess.

    A caller the agent's own rules admit is still listed.
    """
    room = _room(
        tmp_path,
        {
            "helper": AgentConfig(
                display_name="Helper",
                tools=["file"],
                access={"current_room_members": True, "users": [ALICE]},
            ),
        },
    )
    room.client.joined_rooms.return_value = nio.JoinedRoomsError("unavailable")

    pending = (503, "Responder membership policy is unresolved.")
    assert await _status(room.agents(BOB)) == pending
    assert await _status(room.agent(BOB, room.ids["helper"])) == pending
    assert _access(await room.agents(ALICE)) == [("helper", "write", "none")]

    room.client.joined_rooms.return_value = nio.JoinedRoomsResponse(rooms=[ROOM])
    assert _access(await room.agents(BOB)) == [("helper", "read", "none")]


@pytest.mark.asyncio
async def test_a_member_who_joined_after_the_last_refresh_is_admitted_after_one_refresh(tmp_path: Path) -> None:
    """The router applies joins from its own sync, which can trail the room's live roster, so one refresh catches up.

    That refresh reads only the caller's room again, however many rooms the router is in.
    """
    room = _room(
        tmp_path,
        {"helper": AgentConfig(display_name="Helper", tools=["file"], access={"current_room_members": True})},
    )
    others = [f"!other{index}:localhost" for index in range(20)]
    room.client.joined_rooms.return_value = nio.JoinedRoomsResponse(rooms=[ROOM, *others])
    assert [workspace.name for workspace in await room.agents(ALICE)] == ["helper"]
    assert room.refreshes() == 1

    room.client.joined_members.return_value = joined_members_response(ROOM, ALICE, BOB, CAROL, DAVE, *room.ids.values())
    reads = room.client.joined_members.await_count
    assert [workspace.name for workspace in await room.agents(DAVE)] == ["helper"]
    assert (room.refreshes(), room.client.joined_members.await_count - reads) == (2, 2)

    for _ in range(2):
        assert (await room.agent(DAVE, room.ids["helper"])).name == "helper"
        assert [workspace.name for workspace in await room.agents(ALICE)] == ["helper"]
    assert room.refreshes() == 2


def _broken(room: _Room, kind: str) -> str:
    """Add an agent ``kind`` breaks, joined to the room unless it has no account, and return its user ID."""
    agents = _agents()
    if kind == "unprepared":
        agents["broken"] = AgentConfig(display_name="Broken", tools=["file"], access={"users": [ALICE]})
        config = Config(agents=agents)
        room.serve(config)
        room.apply(config)
        return "@mindroom_broken:localhost"
    if kind == "pending":
        # A grant room MindRoom has not created stays unresolved.
        agents["broken"] = AgentConfig(display_name="Broken", tools=["file"], access={"members_of_rooms": ["lobby"]})
    else:
        agents["broken"] = AgentConfig(display_name="Broken", tools=["docker"], access={"users": [ALICE]})
        get_runtime_credentials_manager(room.paths).save_credentials("docker", {"exclude_tools": 5})
    config = Config(agents=agents, rooms={"lobby": {}})
    ids = entity_ids(config, room.paths)
    room.ids["broken"] = ids["broken"].full_id
    members = [ALICE, BOB, CAROL, *(matrix_id.full_id for matrix_id in ids.values())]
    room.client.joined_members.return_value = joined_members_response(ROOM, *members)
    room.serve(config)
    room.apply(config)
    return room.ids["broken"]


@pytest.mark.parametrize(
    ("kind", "error"),
    [
        ("unprepared", (503, "Agent identities are not ready.")),
        ("pending", (503, "Responder membership policy is unresolved.")),
        ("tool_setting", TypeError),
    ],
)
@pytest.mark.asyncio
async def test_one_agent_that_cannot_be_resolved_is_left_out_and_the_rest_are_listed(
    tmp_path: Path,
    kind: str,
    error: tuple[int, str] | type[Exception],
) -> None:
    """An agent without its account, with an unresolved grant room, or with a corrupt stored setting fails only itself."""
    room = _room(tmp_path, _agents())
    broken = _broken(room, kind)

    with capture_logs() as logs:
        listed = await room.agents(ALICE)

    assert _access(listed) == [("coder", "write", "type"), ("notes", "read", "none")]
    assert [log["agent_name"] for log in logs if log["event"] == "room_agent_left_out"] == ["broken"]
    assert await room.agent(ALICE, room.ids["coder"]) == listed[0]
    if isinstance(error, tuple):
        assert await _status(room.agent(ALICE, broken)) == error
    else:
        with pytest.raises(error):
            await room.agent(ALICE, broken)


@pytest.mark.asyncio
async def test_a_changed_membership_policy_waits_for_the_runtime_without_touching_its_grants(tmp_path: Path) -> None:
    """While the runtime still runs another room-grant policy, the API's newer one answers 503 and refreshes nothing."""
    room = _room(tmp_path, _agents())
    saved = Config(
        agents={
            **room.config.agents,
            "coder": AgentConfig(display_name="Coder", tools=["file"], access={"current_room_members": True}),
        },
    )
    room.serve(saved)

    assert await _status(room.agents(ALICE)) == (503, "Agent access is unavailable; try again.")
    room.client.joined_rooms.assert_not_called()

    room.apply(saved)
    assert _access(await room.agents(CAROL)) == [("coder", "write", "none"), ("notes", "read", "none")]


@pytest.mark.asyncio
async def test_a_config_save_that_removes_access_shows_on_the_next_request(tmp_path: Path) -> None:
    """Each request answers under the config the API serves when it arrives, and its workspaces carry that config."""
    room = _room(tmp_path, _agents())
    assert [workspace.name for workspace in await room.agents(ALICE)] == ["coder", "notes"]

    agents = _agents()
    agents["notes"].access = ResponderAccessConfig(users=[BOB])
    saved = Config(agents=agents)
    room.serve(saved)

    (coder,) = await room.agents(ALICE)
    assert (coder.name, coder.config) == ("coder", saved)
    assert await _status(room.agent(ALICE, room.ids["notes"])) == (403, "Requester cannot use this agent.")


@pytest.mark.asyncio
async def test_agent_access_answers_without_the_owner_account_and_503_without_any_bot(tmp_path: Path) -> None:
    """Any running bot serves the access check; with none running nobody is admitted or refused."""
    room = _room(tmp_path, _agents())
    reader = await room._reader(ALICE)
    listed = [agent.name for agent in await reader.agents()]
    room.router.running = False
    assert [agent.name for agent in await reader.agents()] == listed != []

    for bot in room.bots.values():
        bot.running = False
    assert await _status(reader.agents()) == (503, "Agent access is unavailable; try again.")


@pytest.mark.asyncio
async def test_an_agent_opens_no_workspace_before_or_without_its_own_running_bot(tmp_path: Path) -> None:
    """A saved grant opens nothing until the agent's own bot runs it; a stopped agent opens nothing while others run."""
    room = _room(tmp_path, _agents())
    agents = _agents()
    agents["coder"].access = ResponderAccessConfig(users=[ALICE, BOB, CAROL])
    saved = Config(agents=agents)
    room.serve(saved)

    assert [workspace.name for workspace in await room.agents(CAROL)] == ["notes"]
    assert await _status(room.agent(CAROL, room.ids["coder"])) == (503, "Agent access is unavailable; try again.")

    room.apply(saved)
    assert [workspace.name for workspace in await room.agents(CAROL)] == ["coder", "notes"]

    room.bots["coder"].running = False
    assert [workspace.name for workspace in await room.agents(CAROL)] == ["notes"]
    assert await _status(room.agent(CAROL, room.ids["coder"])) == (503, "Agent access is unavailable; try again.")


@pytest.mark.asyncio
async def test_a_contact_room_opens_no_workspace(tmp_path: Path) -> None:
    """A contact room runs its agent's turns as the agent's owner, so nobody opens that agent's workspace through it."""
    data = _with_template()
    data["personal_agents"]["mind"]["agent"] |= {"contacts": {}, "tools": ["file"], "terminals": "type"}
    room = _Room(_load(tmp_path, data, entries=[_personal(ALICE)]), _paths(tmp_path), ("mind_alice",))
    agent_id = room.ids["mind_alice"]
    assert _access(await room.agents(ALICE)) == [("mind_alice", "write", "type")]

    record = ContactRecord(
        id="c1",
        status="active",
        requester=ContactParty(kind="agent", id="mind_alice", owner=ALICE),
        target=ContactParty(kind="person", id=BOB, owner=BOB),
        reason="Plan the dinner",
        requester_side=ContactSide(),
        target_side=ContactSide(),
        origin_room_id="!origin:localhost",
        origin_thread_id=None,
        room_id=ROOM,
    )
    update_contacts(room.paths, lambda book: book.contacts.append(record))

    assert await room.agents(ALICE) == []
    assert await _status(room.agent(ALICE, agent_id)) == (403, "No workspace opens through a contact room.")


@pytest.mark.asyncio
async def test_a_corrupt_contacts_store_leaves_out_only_the_personal_agent(tmp_path: Path) -> None:
    """Only a personal agent reads the contacts store, so a corrupt one leaves out that agent and lists the rest."""
    data = _with_template()
    data["personal_agents"]["mind"]["agent"] |= {"contacts": {}, "tools": ["file"]}
    data["agents"]["creator"]["access"] = {"users": [ALICE]}
    room = _Room(
        _load(tmp_path, data, entries=[_personal(ALICE)]),
        test_runtime_paths(tmp_path),
        ("mind_alice", "creator"),
    )
    tracking_dir(room.paths).mkdir(parents=True, exist_ok=True)
    (tracking_dir(room.paths) / "contacts.json").write_text("{not json", encoding="utf-8")

    assert [workspace.name for workspace in await room.agents(ALICE)] == ["creator"]
    with pytest.raises(ValueError, match="Contacts file"):
        await room.agent(ALICE, room.ids["mind_alice"])


@pytest.mark.asyncio
async def test_requests_refresh_grants_only_when_they_need_it_and_share_one_refresh(tmp_path: Path) -> None:
    """With the router in many rooms, a burst of requests makes one refresh, and once grants are current none makes one.

    Each request still reads the room's own members once.
    """
    room = _room(tmp_path, _agents())
    others = [f"!other{index}:localhost" for index in range(60)]
    room.client.joined_rooms.return_value = nio.JoinedRoomsResponse(rooms=[ROOM, *others])

    def grant_room_reads() -> int:
        return sum(call.args[0] != ROOM for call in room.client.joined_members.await_args_list)

    burst = await asyncio.gather(*(room.agents(ALICE) for _ in range(5)))

    assert [_access(listed) for listed in burst] == [[("coder", "write", "type"), ("notes", "read", "none")]] * 5
    assert (room.refreshes(), grant_room_reads()) == (1, len(others))
    for _ in range(3):
        before = room.client.joined_members.await_count
        assert len(await room.agents(BOB)) == 2
        assert (await room.agent(CAROL, room.ids["notes"])).name == "notes"
        assert room.client.joined_members.await_count - before == 2
    assert (room.refreshes(), grant_room_reads()) == (1, len(others))


@pytest.mark.asyncio
async def test_a_member_who_joined_is_admitted_while_another_grant_room_is_unresolved(tmp_path: Path) -> None:
    """A refresh that keeps the ready rooms while another stays unresolved still reads the joined caller's room again."""
    agents = {
        "helper": AgentConfig(display_name="Helper", tools=["file"], access={"current_room_members": True}),
        "lobbyist": AgentConfig(display_name="Lobbyist", tools=["file"], access={"members_of_rooms": ["lobby"]}),
    }
    room = _Room(Config(agents=agents, rooms={"lobby": {}}), test_runtime_paths(tmp_path), ("helper",))
    assert [workspace.name for workspace in await room.agents(ALICE)] == ["helper"]

    room.client.joined_members.return_value = joined_members_response(ROOM, ALICE, BOB, CAROL, DAVE, *room.ids.values())
    reads = room.client.joined_members.await_count
    assert [workspace.name for workspace in await room.agents(DAVE)] == ["helper"]

    # Dave's own roster read, and one read of the room for the grants; the unresolved room has nothing to read.
    assert room.client.joined_members.await_count - reads == 2


@pytest.mark.asyncio
async def test_a_member_who_joined_while_a_refresh_read_the_room_is_admitted(tmp_path: Path) -> None:
    """A refresh already reading the room may predate a join, so grants that still lack the joined caller refresh again."""
    room = _room(
        tmp_path,
        {"helper": AgentConfig(display_name="Helper", tools=["file"], access={"current_room_members": True})},
    )
    assert [workspace.name for workspace in await room.agents(ALICE)] == ["helper"]
    before = room.client.joined_members.return_value
    after = joined_members_response(ROOM, ALICE, BOB, CAROL, DAVE, *room.ids.values())
    reading = asyncio.Event()
    release = asyncio.Event()

    async def joined_members(_room_id: str) -> nio.JoinedMembersResponse:
        if not reading.is_set():
            # The router's refresh reads the room before Dave joins, and answers once he has.
            reading.set()
            await release.wait()
            return before
        return after

    checks = 0
    joining = asyncio.Event()

    async def refresh_for_check() -> None:
        nonlocal checks
        checks += 1
        joining.set()
        await room.runtime.refresh_agent_reply_memberships_when_needed()

    bind_embedded_runtime(
        room.app,
        replace(room.runtime.embedded_runtime(), refresh_agent_reply_memberships_when_needed=refresh_for_check),
    )
    room.runtime.agent_reply_membership_sync.invalidate(room.runtime.config, reason="test")
    room.client.joined_members.side_effect = joined_members
    frame = asyncio.create_task(
        room.runtime.agent_reply_membership_sync.refresh_if_needed(
            room.runtime.config,
            room.runtime.refresh_agent_reply_memberships,
        ),
    )
    await reading.wait()
    listing = asyncio.create_task(room.agents(DAVE))
    # Dave's check reads the room's roster itself, then waits on the refresh in flight.
    await joining.wait()
    release.set()

    assert [workspace.name for workspace in await listing] == ["helper"]
    await frame
    # Dave's check joined the refresh in flight, then read the room again.
    assert checks == 2
    assert room.refreshes() == 3


@pytest.mark.asyncio
async def test_a_room_the_grants_do_not_track_never_refreshes_them(tmp_path: Path) -> None:
    """Grants hold no view of a room outside the router's rooms, so its callers refresh only when grants need it."""
    room = _room(tmp_path, _agents())
    room.client.joined_rooms.return_value = nio.JoinedRoomsResponse(rooms=["!other:localhost"])

    for _ in range(3):
        assert len(await room.agents(ALICE)) == 2

    assert room.refreshes() == 1


@pytest.mark.asyncio
async def test_a_refresh_a_request_starts_while_the_router_backs_off_runs_the_runtime_follow_up_once(
    tmp_path: Path,
) -> None:
    """A request refreshes grants the router's backoff left stale, and turns, calls, and invites resume once."""
    room = _room(tmp_path, _agents())
    membership_sync = room.runtime.agent_reply_membership_sync

    async def router_frame() -> None:
        await membership_sync.refresh_if_needed(room.runtime.config, room.runtime.refresh_agent_reply_memberships)
        assert await wait_for_background_tasks(5, owner=room.runtime.turn_recovery.task_owner)

    room.client.joined_rooms.return_value = nio.JoinedRoomsError("unavailable")
    await router_frame()
    assert room.runtime.agent_reply_memberships.needs_refresh(room.config)
    room.client.joined_rooms.return_value = nio.JoinedRoomsResponse(rooms=[ROOM])
    await router_frame()
    assert room.refreshes() == 1, "the router backs off"
    room.router.follow_ups.clear()

    assert len(await room.agents(ALICE)) == 2
    await router_frame()

    assert room.refreshes() == 2
    assert not room.runtime.agent_reply_memberships.needs_refresh(room.config)
    assert sorted(room.router.follow_ups) == ["invites", "reconcile_calls", "revoke_calls", "turns"]


@pytest.mark.asyncio
async def test_a_bot_replaced_while_power_is_read_decides_by_its_replacement(tmp_path: Path) -> None:
    """A replacement bot that denies the requester while the room's power is read opens no workspace."""
    agents = _agents()
    agents["coder"].access = ResponderAccessConfig(users=[ALICE, BOB, CAROL])
    room = _room(tmp_path, agents)
    denying = _agents()
    denying["coder"].access = ResponderAccessConfig(users=[ALICE, BOB])
    read_power = room.client.room_get_state.side_effect

    async def power_while_replaced(*args: object, **kwargs: object) -> object:
        room.bots["coder"] = SimpleNamespace(client=room.client, running=True, config=Config(agents=denying))
        return room.client.room_get_state.return_value if read_power is None else await read_power(*args, **kwargs)

    assert [workspace.name for workspace in await room.agents(CAROL)] == ["coder", "notes"]
    room.client.room_get_state.side_effect = power_while_replaced
    assert [workspace.name for workspace in await room.agents(CAROL)] == ["notes"]
    room.bots["coder"].config = room.config
    assert await _status(room.agent(CAROL, room.ids["coder"])) == (503, "Agent access is unavailable; try again.")
