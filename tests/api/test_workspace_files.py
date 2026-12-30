"""Chat clients list the workspaces a room opens to them, and read and change their files as the room lets them.

Alice may post and use both agents, Bob may use both but not post, and Carol may use only the private ``notes``.
"""

from __future__ import annotations

import asyncio
import base64
import errno
import hashlib
import hmac
import json
import os
import threading
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING
from urllib.parse import quote

import aiohttp
import nio
import pytest
from fastapi import HTTPException
from fastapi.routing import iter_route_contexts
from fastapi.testclient import TestClient
from starlette.requests import ClientDisconnect

from mindroom.api import agent_streams, main, workspace_files
from mindroom.api.client_api import create_client_api_app
from mindroom.api.client_sessions import client_session_store
from mindroom.config.access import ResponderAccessConfig
from mindroom.config.agent import AgentConfig, AgentPrivateConfig
from mindroom.config.main import Config
from mindroom.constants import resolve_runtime_paths
from mindroom.requester_identity import agent_instances
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.workers.backends._dedicated_worker_common import plan_scoped_workspace_mounts
from mindroom.workspace_files import operations, raw, watch
from tests.access_schema_support import joined_members_response
from tests.api.test_plugin_room_agents import (
    ALICE,
    BOB,
    CAROL,
    ROOM,
    _agents,
    _Room,
    _room,
    _turn,
    _turn_root,
    _turn_worker,
)
from tests.runtime_fixture_helpers import test_runtime_paths
from tests.support.matrix_http import matrix_http_client, matrix_identity
from tests.test_plugin_client_stream import _serving
from tests.workspace_files.test_watch import broken_scan

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable
    from pathlib import Path

    from httpx import Response
    from starlette.types import Message, Scope

__all__ = []

pytestmark = pytest.mark.usefixtures("enforce_turn_authorization")

BASE = f"/api/rooms/{ROOM}"
WORKSPACES = f"{BASE}/workspaces"
ORIGIN = "https://chat.example.org"


class _Client:
    """Each person's requests to the routes, each signed in with a fresh client session of theirs."""

    def __init__(self, room: _Room) -> None:
        room.app.include_router(workspace_files.router)
        room.app.include_router(workspace_files.direct_router)
        self.room = room
        self.http = TestClient(room.app)

    def _headers(self, user_id: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {client_session_store(self.room.app).create(user_id).token}"}

    def _url(self, agent: str, route: str) -> str:
        return f"{BASE}/agents/{self.room.ids[agent]}/workspace/{route}"

    def workspaces(self, user_id: str) -> Response:
        return self.http.get(WORKSPACES, headers=self._headers(user_id))

    def get(self, user_id: str, agent: str, route: str, **params: str) -> Response:
        return self.http.get(self._url(agent, route), params=params, headers=self._headers(user_id))

    def put(self, user_id: str, agent: str, route: str, body: dict[str, object]) -> Response:
        return self.http.put(self._url(agent, route), json=body, headers=self._headers(user_id))

    def post(self, user_id: str, agent: str, route: str, body: dict[str, object]) -> Response:
        return self.http.post(self._url(agent, route), json=body, headers=self._headers(user_id))

    def delete(self, user_id: str, agent: str, route: str, **params: str) -> Response:
        return self.http.delete(self._url(agent, route), params=params, headers=self._headers(user_id))


@pytest.fixture
def client(tmp_path: Path) -> _Client:
    """Alice, Bob and Carol in a room with ``coder`` and ``notes``."""
    return _Client(_room(tmp_path, _agents()))


def _etag(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def test_every_route_needs_a_client_session(client: _Client) -> None:
    """Without a session the routes answer 401 before reading the room."""
    coder = client.room.ids["coder"]

    assert client.http.get(WORKSPACES).status_code == 401
    assert client.http.get(f"{BASE}/agents/{coder}/workspace/folder").status_code == 401
    assert (
        client.http.put(f"{BASE}/agents/{coder}/workspace/file", json={"path": "a", "content": ""}).status_code == 401
    )


def test_the_room_lists_the_workspaces_each_caller_may_open_and_what_they_may_do(client: _Client) -> None:
    """Writing and typing need power to post; the private agent's files only read and it has no shell for terminals.

    Carol sees only what she may use.
    """
    ids = client.room.ids
    coder = {"agent_user_id": ids["coder"], "display_name": "Coder", "private": False}
    notes = {
        "agent_user_id": ids["notes"],
        "display_name": "Notes",
        "private": True,
        "files": "read",
        "terminal": "none",
    }

    assert client.workspaces(ALICE).json() == {
        "workspaces": [coder | {"files": "write", "terminal": "type"}, notes],
    }
    assert client.workspaces(BOB).json() == {
        "workspaces": [coder | {"files": "read", "terminal": "watch"}, notes],
    }
    assert client.workspaces(CAROL).json() == {"workspaces": [notes]}


def test_an_agent_whose_tools_reach_no_files_opens_no_workspace(tmp_path: Path) -> None:
    """Without a toolkit that takes paths or runs code, the agent is left out and its workspace answers 403."""
    client = _Client(_room(tmp_path, {"chat": AgentConfig(display_name="Chat", tools=[], access={"users": [ALICE]})}))

    assert client.workspaces(ALICE).json() == {"workspaces": []}
    assert client.get(ALICE, "chat", "folder").status_code == 403


@pytest.mark.parametrize("scratch", [False, True], ids=["ordinary", "scratch"])
def test_room_omits_workspaces_backed_only_by_unavailable_workers(tmp_path: Path, *, scratch: bool) -> None:
    """A worker-only shell grants neither a workspace nor terminal discovery in scratch mode."""
    env = {"MINDROOM_WORKER_BACKEND": "kubernetes"}
    if scratch:
        env["MINDROOM_KUBERNETES_SCRATCH_WORKER_URL_TEMPLATE"] = "https://workers.example.org/{worker}"
    coder = AgentConfig(
        display_name="Coder",
        tools=["shell"],
        worker_tools=["shell"],
        terminals="type",
        access={"users": [ALICE]},
    )
    client = _Client(_room(tmp_path, {"coder": coder}, **env))
    advertised = {
        "agent_user_id": client.room.ids["coder"],
        "display_name": "Coder",
        "private": False,
        "files": "write",
        "terminal": "type",
    }
    assert client.workspaces(ALICE).json() == {"workspaces": [] if scratch else [advertised]}


def test_bob_reads_but_cannot_change_and_carol_cannot_open(client: _Client) -> None:
    """A caller who may not post reads (200) and is refused every change (403); one the agent refuses gets 403."""
    assert client.put(ALICE, "coder", "file", {"path": "plan.md", "content": "# Plan\n"}).status_code == 200

    assert client.get(BOB, "coder", "file", path="plan.md").json()["content"] == "# Plan\n"
    assert client.put(BOB, "coder", "file", {"path": "plan.md", "content": "# Bob\n"}).status_code == 403
    assert client.post(BOB, "coder", "folder", {"path": "docs"}).status_code == 403
    assert client.post(BOB, "coder", "move", {"path": "plan.md", "to": "old.md"}).status_code == 403
    assert client.delete(BOB, "coder", "entry", path="plan.md").status_code == 403
    assert client.get(CAROL, "coder", "file", path="plan.md").status_code == 403
    assert client.get(CAROL, "coder", "folder").status_code == 403
    assert client.get(ALICE, "coder", "file", path="plan.md").json()["content"] == "# Plan\n"


def test_a_save_before_the_agent_s_first_turn_makes_the_workspace_a_turn_would(tmp_path: Path) -> None:
    """The first save makes the private root this caller's turns resolve, then the file in it."""
    agents = {
        "diary": AgentConfig(
            display_name="Diary",
            tools=["file"],
            private=AgentPrivateConfig(per="user"),
            access={"users": [ALICE]},
        ),
    }
    client = _Client(_room(tmp_path, agents))
    root = _turn_root(client.room, "diary", ALICE)
    assert not root.exists()
    assert client.get(ALICE, "diary", "folder").json() == {
        "path": "",
        "entries": [],
        "truncated": False,
    }

    saved = client.put(ALICE, "diary", "file", {"path": "today/entry.md", "content": "Dear diary\n"})

    assert saved.status_code == 200
    assert saved.json()["etag"] == _etag(b"Dear diary\n")
    assert (root / "today" / "entry.md").read_text() == "Dear diary\n"
    assert _turn_root(client.room, "diary", ALICE) == root


@pytest.fixture
def room_with_private_siblings(tmp_path: Path, prior_use: str) -> _Room:
    """Build a room whose two private agents use one requester worker."""
    template = tmp_path / "template"
    (template / "docs").mkdir(parents=True)
    (template / "docs" / "starter.md").write_text("Starter", encoding="utf-8")
    parent = AgentConfig(
        display_name="Parent",
        tools=["file"],
        private=AgentPrivateConfig(per="user"),
        access={"users": [ALICE]},
    )
    child = AgentConfig(
        display_name="Child",
        tools=["file"],
        private=AgentPrivateConfig(
            per="user",
            root={"historical-ancestor": "new", "prepared-ancestor": "old"}.get(prior_use),
            template_dir="template",
            knowledge={"path": "docs"},
        ),
        access={"users": [ALICE]},
    )
    return _room(tmp_path, {"parent": parent, "child": child})


@pytest.mark.parametrize(
    ("prior_use", "first_write"),
    [
        ("none", "file"),
        ("none", "folder"),
        ("session", "file"),
        ("historical-ancestor", "file"),
        ("prepared-ancestor", "file"),
    ],
)
def test_first_write_to_a_prepared_workspace_materializes_it(
    room_with_private_siblings: _Room,
    prior_use: str,
    first_write: str,
) -> None:
    """The first save or folder creation initializes a prepared workspace, even for a discoverable agent."""
    room = room_with_private_siblings
    child = room.config.agents["child"]
    client = _Client(room)
    assert client.put(ALICE, "parent", "file", {"path": "parent.md", "content": "Parent"}).status_code == 200
    worker_key = _turn_worker(room, "parent", ALICE)
    assert worker_key is not None
    runtime = _turn(room, "child", ALICE)
    root = runtime.workspace.root
    original = config = room.config
    if prior_use == "session":
        create_session_storage("child", config, room.paths, runtime.execution.execution_identity)
    elif prior_use.endswith("ancestor"):
        assert client.put(ALICE, "child", "file", {"path": "old.md", "content": "Previous root"}).status_code == 200
        assert client.delete(ALICE, "child", "entry", path="docs/starter.md").status_code == 204
        assert not runtime.state_root.exists()
        config = _switch_private_root(room, child, "new/workspace")
        root = root.parent / "new/workspace"
    expected = [] if prior_use == "none" else [("child", ALICE)]
    assert not root.exists()
    assert agent_instances(config, room.paths, ["child"]) == expected
    plan_scoped_workspace_mounts(
        worker_key=worker_key,
        local_shared_storage_root=room.paths.storage_root,
        worker_visible_shared_storage_root=room.paths.storage_root,
        private_agent_names=None,
        resolved_agent_policies=config.get_agent_policies(),
        create_shared=True,
    )
    assert root.is_dir()
    assert client.get(ALICE, "child", "folder").json()["entries"] == []
    assert agent_instances(config, room.paths, ["child"]) == expected

    if prior_use.endswith("ancestor"):
        # A pending new leaf must not reinitialize the old one or lose the pending scaffolding on a revert.
        room.serve(original)
        room.apply(original)
        assert client.put(ALICE, "child", "file", {"path": "old.md", "content": "Edited"}).status_code == 200
        assert not (runtime.workspace.root / "docs" / "starter.md").exists()
        if prior_use == "prepared-ancestor":
            config = _switch_private_root(room, child, "new")
            root = root.parent
        else:
            room.serve(config)
            room.apply(config)

    if first_write == "file":
        _assert_starter_already_exists(client)
        assert client.put(ALICE, "child", "file", {"path": "new.md", "content": "Saved"}).status_code == 200
    else:
        assert client.post(ALICE, "child", "folder", {"path": "new"}).status_code == 204
        assert (root / "new").is_dir()

    assert (root / "docs" / "starter.md").read_text(encoding="utf-8") == "Starter"
    [knowledge_link] = (root / "knowledge").iterdir()
    assert knowledge_link.is_symlink()
    assert knowledge_link.resolve() == root / "docs"
    assert agent_instances(config, room.paths, ["child"]) == [("child", ALICE)]

    if prior_use == "prepared-ancestor":
        # Completing the parent path must not claim an independently prepared descendant.
        _switch_private_root(room, child, "new/workspace")
        _assert_starter_already_exists(client)


def _assert_starter_already_exists(client: _Client) -> None:
    conflict = client.put(ALICE, "child", "file", {"path": "docs/starter.md", "content": "Wrong", "create": True})
    assert conflict.status_code == 409


def _switch_private_root(room: _Room, child: AgentConfig, root: str) -> Config:
    assert child.private is not None
    moved_child = child.model_copy(update={"private": child.private.model_copy(update={"root": root})})
    config = Config(agents=room.config.agents | {"child": moved_child}, server_emoji={"enabled": True})
    room.serve(config)
    room.apply(config)
    return config


def test_a_save_with_a_stale_etag_answers_409_with_the_current_one(client: _Client) -> None:
    """A save of a version someone replaced changes nothing and names the file's etag, null once it is gone."""
    first = client.put(ALICE, "coder", "file", {"path": "plan.md", "content": "one"}).json()["etag"]
    second = client.put(ALICE, "coder", "file", {"path": "plan.md", "content": "two", "etag": first})
    assert second.status_code == 200

    stale = client.put(ALICE, "coder", "file", {"path": "plan.md", "content": "three", "etag": first})

    assert stale.status_code == 409
    assert stale.json()["etag"] == _etag(b"two") == second.json()["etag"]
    assert client.get(ALICE, "coder", "file", path="plan.md").json()["content"] == "two"
    client.delete(ALICE, "coder", "entry", path="plan.md")
    gone = client.put(ALICE, "coder", "file", {"path": "plan.md", "content": "four", "etag": first})
    assert (gone.status_code, gone.json()["etag"]) == (409, None)


def test_a_create_only_save_writes_only_where_nothing_is(client: _Client) -> None:
    """``create`` makes a new file, answers 409 over a taken name without changing it, and refuses an etag with 422."""
    new = client.put(ALICE, "coder", "file", {"path": "notes.md", "content": "# Notes\n", "create": True})
    assert (new.status_code, new.json()["etag"]) == (200, _etag(b"# Notes\n"))

    taken = client.put(ALICE, "coder", "file", {"path": "notes.md", "content": "", "create": True})

    assert (taken.status_code, taken.json()) == (409, {"detail": "Something is already there."})
    assert client.get(ALICE, "coder", "file", path="notes.md").json()["content"] == "# Notes\n"
    both = {"path": "other.md", "content": "", "create": True, "etag": _etag(b"")}
    assert client.put(ALICE, "coder", "file", both).status_code == 422
    assert client.get(ALICE, "coder", "file", path="other.md").status_code == 404


def test_files_travel_as_text_or_base64_both_ways(client: _Client) -> None:
    """Binary content saves and reads as base64, and content that is not base64 answers 400."""
    binary = bytes(range(256))
    encoded = base64.b64encode(binary).decode()

    saved = client.put(
        ALICE,
        "coder",
        "file",
        {"path": "data.bin", "content": encoded, "encoding": "base64"},
    )
    read = client.get(ALICE, "coder", "file", path="data.bin").json()

    assert saved.json()["size"] == 256
    assert (read["encoding"], read["content"], read["etag"]) == ("base64", encoded, _etag(binary))
    for not_base64 in ("@@", "é"):
        body = {"path": "x", "content": not_base64, "encoding": "base64"}
        assert client.put(ALICE, "coder", "file", body).status_code == 400


def test_a_save_over_the_limit_answers_413(client: _Client, monkeypatch: pytest.MonkeyPatch) -> None:
    """Content over the file size limit answers 413 before anything is written."""
    monkeypatch.setattr(operations, "_MAX_FILE_BYTES", 4)

    assert client.put(ALICE, "coder", "file", {"path": "big.txt", "content": "12345"}).status_code == 413
    assert client.put(ALICE, "coder", "file", {"path": "ok.txt", "content": "1234"}).status_code == 200


def test_folders_moves_and_deletes_change_the_workspace(client: _Client) -> None:
    """Making, moving and deleting answer 204, and a listing shows the result."""
    client.put(ALICE, "coder", "file", {"path": "src/main.py", "content": "print()\n"})

    assert client.post(ALICE, "coder", "folder", {"path": "docs/guide"}).status_code == 204
    assert client.post(ALICE, "coder", "folder", {"path": "docs/guide"}).status_code == 409
    assert client.post(ALICE, "coder", "move", {"path": "src", "to": "lib/src"}).status_code == 204
    assert client.delete(ALICE, "coder", "entry", path="docs").status_code == 204

    listing = client.get(ALICE, "coder", "folder", path="lib/src").json()
    assert [(entry["path"], entry["kind"], entry["size"]) for entry in listing["entries"]] == [
        ("lib/src/main.py", "file", 8),
    ]
    assert [entry["name"] for entry in client.get(ALICE, "coder", "folder").json()["entries"]] == [
        "lib",
    ]


def test_paths_that_leave_or_name_credentials_are_refused_through_the_routes(client: _Client) -> None:
    """``..`` answers 400, a credential 404 as an absent file, and Git's files and ``.config`` 403."""
    root = _turn_root(client.room, "coder", ALICE)
    (root / ".config" / "gh").mkdir(parents=True)
    (root / ".env").write_text("TOKEN=1\n")

    assert client.get(ALICE, "coder", "file", path="../config.yaml").status_code == 400
    assert client.get(ALICE, "coder", "file", path=".env").status_code == 404
    assert client.put(ALICE, "coder", "file", {"path": "repo/.git/config", "content": ""}).status_code == 403
    assert client.post(ALICE, "coder", "move", {"path": ".config", "to": "config"}).status_code == 403
    assert [entry["name"] for entry in client.get(ALICE, "coder", "folder").json()["entries"]] == [
        ".config",
    ]


def test_mindroom_serves_the_routes_to_chat_clients_on_other_origins(tmp_path: Path) -> None:
    """The API answers from the client origins the Computer allows, and nothing it answers is cached."""
    paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={"MINDROOM_COMPUTER_ALLOWED_ORIGINS": json.dumps([ORIGIN])},
    )
    main.initialize_api_app(main.app, paths)

    response = TestClient(main.app).get(WORKSPACES, headers={"Origin": ORIGIN})

    assert response.status_code == 401
    assert response.headers["access-control-allow-origin"] == ORIGIN
    assert response.headers["cache-control"] == "no-store"


def test_text_that_is_not_unicode_answers_400(client: _Client) -> None:
    """JSON may escape half of a surrogate pair, which no UTF-8 file can hold."""
    coder = client.room.ids["coder"]

    response = client.http.put(
        f"{BASE}/agents/{coder}/workspace/file",
        content='{"path": "half.txt", "content": "a\\ud800b"}',
        headers={**client._headers(ALICE), "Content-Type": "application/json"},
    )

    assert response.status_code == 400


def test_a_bridge_alias_saves_into_the_workspace_its_person_s_turns_use(tmp_path: Path) -> None:
    """A caller signed in as Alice's bridge alias makes and writes Alice's private workspace, not one of its own."""
    alias = "@telegram_alice:localhost"
    diary = AgentConfig(
        display_name="Diary",
        tools=["file"],
        private=AgentPrivateConfig(per="user"),
        access={"users": [ALICE]},
    )
    config = Config(agents={"diary": diary}, authorization={"aliases": {ALICE: [alias]}})
    room = _Room(config, test_runtime_paths(tmp_path), ("diary",))
    room.client.joined_members.return_value = joined_members_response(ROOM, alias, *room.ids.values())
    power_levels = {"type": "m.room.power_levels", "state_key": "", "sender": ALICE, "content": {"users": {alias: 50}}}
    room.client.room_get_state.return_value = nio.RoomGetStateResponse([power_levels], ROOM)
    client = _Client(room)

    saved = client.put(
        alias,
        "diary",
        "file",
        {"path": "entry.md", "content": "Dear diary\n"},
    )

    assert saved.status_code == 200
    assert (_turn_root(room, "diary", ALICE) / "entry.md").read_text() == "Dear diary\n"


def _stream_room(tmp_path: Path, agents: dict[str, AgentConfig] | None = None) -> _Room:
    """A room whose API admits streams from ``ORIGIN``, with ``coder`` and ``notes`` unless ``agents`` are given."""
    return _room(tmp_path, agents or _agents(), MINDROOM_COMPUTER_ALLOWED_ORIGINS=json.dumps([ORIGIN]))


@asynccontextmanager
async def _served(room: _Room) -> AsyncIterator[Callable[[str, str], Awaitable[aiohttp.ClientWebSocketResponse]]]:
    """Serve the workspace stream and yield a call that opens it for a person and agent."""
    room.app.include_router(workspace_files.direct_router)
    async with _serving(room.app) as port, aiohttp.ClientSession() as client:

        async def follow(user_id: str, agent: str) -> aiohttp.ClientWebSocketResponse:
            url = f"ws://127.0.0.1:{port}/api/rooms/{quote(ROOM, safe='')}/agents/{room.ids[agent]}/workspace/changes"
            token = client_session_store(room.app).create(user_id).token
            return await client.ws_connect(
                url,
                protocols=["mindroom-session", f"mindroom-session.{token}"],
                origin=ORIGIN,
            )

        yield follow


async def _ready(stream: aiohttp.ClientWebSocketResponse) -> None:
    """Wait for the stream to say it follows the workspace."""
    async with asyncio.timeout(10):
        assert await stream.receive_json() == {"type": "ready"}


async def _changed_until(stream: aiohttp.ClientWebSocketResponse, path: str) -> set[str]:
    """Collect the paths the stream reports until ``path`` shows, checking each batch is sorted."""
    seen: set[str] = set()
    async with asyncio.timeout(10):
        while path not in seen:
            message = await stream.receive_json()
            assert message["type"] == "changed"
            assert message["paths"] == sorted(message["paths"])
            seen.update(message["paths"])
    return seen


@pytest.mark.asyncio
async def test_the_change_stream_reports_what_changes_but_never_git_or_credentials(tmp_path: Path) -> None:
    """Bob, who may only read, follows the shared workspace and hears each changed path, sorted, in batches."""
    room = _stream_room(tmp_path)
    root = _turn_root(room, "coder", ALICE)
    (root / ".git").mkdir(parents=True)
    async with _served(room) as follow:
        stream = await follow(BOB, "coder")
        await _ready(stream)
        (root / ".git" / "index").write_text("x")
        (root / ".env").write_text("TOKEN=1\n")
        (root / "notes.md").write_text("# Notes\n")

        seen = await _changed_until(stream, "notes.md")

    assert not {path for path in seen if path.startswith((".git", ".env"))}


@pytest.mark.asyncio
async def test_the_change_stream_closes_once_the_workspace_is_no_longer_open(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Carol, whom the agent leaves out, is closed at once; Alice once a save takes the agent from her, Bob once it moves."""
    monkeypatch.setattr(agent_streams, "RECHECK_SECONDS", 0.5)
    room = _stream_room(tmp_path)
    async with _served(room) as follow:
        carol = await follow(CAROL, "coder")
        assert ((await carol.receive()).type, carol.close_code) == (aiohttp.WSMsgType.CLOSE, 1008)

        alice = await follow(ALICE, "coder")
        bob = await follow(BOB, "coder")
        await _ready(alice)
        await _ready(bob)
        agents = _agents()
        agents["coder"].access = ResponderAccessConfig(users=[BOB])
        room.serve(Config(agents=agents))
        async with asyncio.timeout(10):
            message = await alice.receive()
        assert (message.type, alice.close_code) == (aiohttp.WSMsgType.CLOSE, 1008)

        # Bob keeps the agent, but once it is private his workspace is his own, not the one he follows.
        agents["coder"].private = AgentPrivateConfig(per="user")
        room.serve(Config(agents=agents))
        async with asyncio.timeout(10):
            message = await bob.receive()

    assert (message.type, bob.close_code) == (aiohttp.WSMsgType.CLOSE, 1008)


@pytest.mark.asyncio
async def test_the_change_stream_of_an_agent_whose_tools_reach_no_files_closes(tmp_path: Path) -> None:
    """An agent Alice may use but whose tools take no paths and run no code opens no workspace to follow."""
    chat = AgentConfig(display_name="Chat", tools=[], access={"users": [ALICE]})
    room = _stream_room(tmp_path, {"chat": chat})
    async with _served(room) as follow:
        stream = await follow(ALICE, "chat")
        # Before the first recheck: the stream never opens.
        async with asyncio.timeout(5):
            message = await stream.receive()

    assert (message.type, stream.close_code, message.extra) == (
        aiohttp.WSMsgType.CLOSE,
        1008,
        "This agent's tools reach no files.",
    )


@pytest.mark.asyncio
async def test_the_change_stream_closes_once_the_agent_s_tools_no_longer_reach_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Alice may still use the agent, but once a config save takes its tools away there are no files to follow."""
    monkeypatch.setattr(agent_streams, "RECHECK_SECONDS", 0.5)
    room = _stream_room(tmp_path)
    async with _served(room) as follow:
        stream = await follow(ALICE, "coder")
        await _ready(stream)
        agents = _agents()
        agents["coder"].tools = []
        room.serve(Config(agents=agents))
        async with asyncio.timeout(10):
            message = await stream.receive()

    assert (message.type, stream.close_code, message.extra) == (
        aiohttp.WSMsgType.CLOSE,
        1008,
        "This agent's tools reach no files.",
    )


@pytest.mark.asyncio
async def test_the_change_stream_closes_with_1013_while_access_cannot_be_told(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A recheck that can't finish in time closes the stream for the client to try again."""
    monkeypatch.setattr(agent_streams, "RECHECK_SECONDS", 0.5)
    room = _stream_room(tmp_path)
    root = _turn_root(room, "coder", ALICE)
    root.mkdir(parents=True)
    async with _served(room) as follow:
        stream = await follow(ALICE, "coder")
        # Admitted and following, so only a recheck reads the room from here on.
        await _ready(stream)
        stalled = asyncio.Event()

        async def stall(*_args: object, **_kwargs: object) -> None:
            await stalled.wait()

        room.client.joined_members.side_effect = stall
        async with asyncio.timeout(10):
            message = await stream.receive()
        stalled.set()

    assert (message.type, stream.close_code, message.extra) == (
        aiohttp.WSMsgType.CLOSE,
        1013,
        "Agent access is unavailable; try again.",
    )


@pytest.mark.asyncio
async def test_the_change_stream_closes_with_1013_once_its_scanner_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A scan that breaks with something other than a file error closes the stream for the client to try again."""
    room = _stream_room(tmp_path)
    root = _turn_root(room, "coder", ALICE)
    root.mkdir(parents=True)

    async with _served(room) as follow:
        stream = await follow(ALICE, "coder")
        await _ready(stream)
        monkeypatch.setattr(watch, "_scan", broken_scan)
        async with asyncio.timeout(10):
            message = await stream.receive()

    assert (message.type, stream.close_code, message.extra) == (
        aiohttp.WSMsgType.CLOSE,
        1013,
        "The workspace's changes can't be followed now; connect again.",
    )


@pytest.mark.asyncio
async def test_the_watcher_stops_once_the_client_leaves(tmp_path: Path) -> None:
    """A client that closes its stream releases the workspace's watcher at once, without waiting for a change."""
    room = _stream_room(tmp_path)
    root = _turn_root(room, "coder", ALICE)
    root.mkdir(parents=True)
    async with _served(room) as follow:
        stream = await follow(ALICE, "coder")
        await _ready(stream)
        assert list(watch._watches) == [root]

        await stream.close()
        async with asyncio.timeout(5):
            while watch._watches:  # noqa: ASYNC110 - the watcher table signals nothing
                await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_a_client_that_stops_reading_is_told_to_connect_again(monkeypatch: pytest.MonkeyPatch) -> None:
    """A send that can't finish within one recheck ends the stream, so a stalled client holds nothing for long."""
    monkeypatch.setattr(agent_streams, "RECHECK_SECONDS", 0.05)
    stalled = asyncio.Event()

    class _StalledSocket:
        async def send_json(self, _message: object) -> None:
            await stalled.wait()

    async def next_changes() -> list[str]:
        return ["notes.md"]

    with pytest.raises(HTTPException) as ended:
        async with asyncio.timeout(5):
            await workspace_files._send_changes(_StalledSocket(), next_changes)  # type: ignore[arg-type]

    assert ended.value.status_code == 503


@pytest.fixture
def raw_root(client: _Client) -> Path:
    """Create the shared workspace Bob may read."""
    root = _turn_root(client.room, "coder", BOB)
    root.mkdir(parents=True)
    return root


def _raw_ticket(client: _Client, path: str, *, user_id: str = BOB) -> str:
    response = client.post(user_id, "coder", "raw-ticket", {"path": path})
    assert response.status_code == 200, response.text
    return str(response.json()["ticket"])


_MP4 = b"\x00\x00\x00\x18ftypisom\x00\x00\x00\x00isommp41"
_RAW_HEADERS = {
    "accept-ranges": "bytes",
    "cache-control": "no-store",
    "x-content-type-options": "nosniff",
    "referrer-policy": "no-referrer",
}


@pytest.fixture
def raw_video(client: _Client, raw_root: Path) -> tuple[bytes, str]:
    """A video with distinct offsets, large enough to require multiple reads."""
    payload = _MP4 + bytes(range(256)) * 720
    (raw_root / "demo.mp4").write_bytes(payload)
    return payload, _raw_ticket(client, "demo.mp4")


def test_ticket_uses_canonical_path_and_expires(
    client: _Client,
    raw_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reader can mint a ticket through an internal link; fetching it is independent of the link and session."""
    (raw_root / "videos").mkdir()
    (raw_root / "videos" / "demo.mp4").write_bytes(_MP4)
    (raw_root / "link").symlink_to("videos", target_is_directory=True)
    monkeypatch.setattr(raw, "time", lambda: 1000)
    minted = client.post(BOB, "coder", "raw-ticket", {"path": "./link//demo.mp4"})
    assert minted.status_code == 200
    assert minted.headers["cache-control"] == "no-store"
    ticket = minted.json()["ticket"]
    assert ticket.startswith("v1.")
    assert minted.json()["expires_at"] == 1060
    (raw_root / "link").unlink()

    url = client._url("coder", "raw")
    monkeypatch.setattr(raw, "time", lambda: 1060)
    for method in ("GET", "HEAD"):
        answer = client.http.request(method, url, params={"ticket": ticket})
        assert (answer.status_code, answer.content) == (200, _MP4 if method == "GET" else b"")
        assert answer.headers["content-disposition"] == 'inline; filename="demo.mp4"'
    monkeypatch.setattr(raw, "time", lambda: 1060.001)
    assert client.http.get(url, params={"ticket": ticket}).status_code == 401


@pytest.mark.parametrize("target", ["~clip.mp4", "clip\\part.mp4"])
def test_ticket_reopens_literal_posix_names_reached_through_an_internal_link(
    client: _Client,
    raw_root: Path,
    target: str,
) -> None:
    """Canonical filenames reached through links need not be valid client path syntax."""
    (raw_root / target).write_bytes(_MP4)
    alias = raw_root / "clip.mp4"
    alias.symlink_to(target)
    assert client.post(BOB, "coder", "raw-ticket", {"path": target}).status_code == 400
    ticket = _raw_ticket(client, alias.name)
    alias.unlink()

    answer = client.http.get(client._url("coder", "raw"), params={"ticket": ticket})
    assert (answer.status_code, answer.content) == (200, _MP4)


def test_minting_requires_a_session_room_and_confined_regular_file(client: _Client, raw_root: Path) -> None:
    """Bad authentication and inaccessible, invalid or non-regular paths never get a ticket."""
    (raw_root / "ok").write_bytes(b"ok")
    (raw_root / "folder").mkdir()
    (raw_root / "out").symlink_to(raw_root.parent / "outside")
    os.mkfifo(raw_root / "pipe")
    url = client._url("coder", "raw-ticket")
    assert client.http.post(url, json={"path": "ok"}).status_code == 401
    for user, path, status in (
        ("@outsider:localhost", "ok", 403),
        (CAROL, "ok", 403),
        (BOB, "absent", 404),
        (BOB, "folder", 400),
        (BOB, "pipe", 400),
        (BOB, "out", 403),
        (BOB, "", 400),
        (BOB, "../outside", 400),
    ):
        assert client.post(user, "coder", "raw-ticket", {"path": path}).status_code == status
    agents = _agents()
    agents["coder"].tools = []
    client.room.serve(Config(agents=agents))
    assert client.post(BOB, "coder", "raw-ticket", {"path": "ok"}).status_code == 403


@pytest.mark.parametrize(
    ("method", "header", "status", "start", "stop"),
    [
        ("GET", None, 200, 0, None),
        ("GET", "bytes=0-1023", 206, 0, 1024),
        ("GET", "bytes=1024-70000", 206, 1024, 70001),
        ("GET", "bytes=70000-", 206, 70000, None),
        ("GET", "bytes=-512", 206, -512, None),
        ("GET", "bytes=-999999", 206, 0, None),
        ("GET", "BYTES=70000-999999", 206, 70000, None),
        ("GET", "items=0-10", 200, 0, None),
        ("GET", "bytes=0-10, 20-30", 200, 0, None),
        ("HEAD", None, 200, 0, None),
        ("HEAD", "bytes=1024-70000", 200, 0, None),
        ("HEAD", "bytes=999999-", 200, 0, None),
    ],
)
def test_raw_streaming_ranges(
    client: _Client,
    raw_video: tuple[bytes, str],
    method: str,
    header: str | None,
    status: int,
    start: int,
    stop: int | None,
) -> None:
    """Even a partial response uses the file's actual type and serves exactly its advertised byte slice."""
    payload, ticket = raw_video
    result = client.http.request(
        method,
        client._url("coder", "raw"),
        params={"ticket": ticket},
        headers={} if header is None else {"Range": header},
    )
    expected = payload[start:stop]
    first, end, _ = slice(start, stop).indices(len(payload))
    assert result.status_code == status
    assert result.content == (expected if method == "GET" else b"")
    assert dict(result.headers) == _RAW_HEADERS | {
        "content-type": "video/mp4",
        "content-disposition": 'inline; filename="demo.mp4"',
        "content-length": str(len(expected)),
    } | ({"content-range": f"bytes {first}-{end - 1}/{len(payload)}"} if status == 206 else {})


def test_raw_if_range_without_a_validator_serves_the_full_file(client: _Client, raw_video: tuple[bytes, str]) -> None:
    """If-Range cannot match because raw responses have no validators."""
    payload, ticket = raw_video
    result = client.http.get(
        client._url("coder", "raw"),
        params={"ticket": ticket},
        headers={"Range": "bytes=0-1023", "If-Range": '"unknown-etag"'},
    )
    assert (result.status_code, result.content) == (200, payload)
    assert result.headers["content-length"] == str(len(payload))
    assert "content-range" not in result.headers


@pytest.mark.parametrize("header", ["bytes=999999-", "bytes=50-10", "bytes=abc"])
def test_raw_unsatisfiable(client: _Client, raw_video: tuple[bytes, str], header: str) -> None:
    """An unsatisfiable GET advertises the full file size with 416 and no body."""
    payload, ticket = raw_video
    url = client._url("coder", "raw")
    result = client.http.get(url, params={"ticket": ticket}, headers={"Range": header})
    assert (result.status_code, result.content) == (416, b"")
    assert dict(result.headers) == _RAW_HEADERS | {"content-range": f"bytes */{len(payload)}", "content-length": "0"}


def test_raw_empty_file(client: _Client, raw_root: Path) -> None:
    """An empty file can be fetched, but no nonempty range of it can be served."""
    (raw_root / "empty").touch()
    params = {"ticket": _raw_ticket(client, "empty")}
    url = client._url("coder", "raw")
    full = client.http.get(url, params=params)
    partial = client.http.get(url, params=params, headers={"Range": "bytes=0-"})
    assert (full.status_code, full.content, full.headers["content-length"]) == (200, b"", "0")
    assert (partial.status_code, partial.content, partial.headers["content-range"]) == (416, b"", "bytes */0")


def test_raw_has_no_json_size_cap(client: _Client, raw_root: Path) -> None:
    """A large workspace file streams in full while the JSON route still refuses it."""
    with (raw_root / "large.mp4").open("wb") as file:
        file.write(_MP4)
        file.seek((5 << 20) + (1 << 19) - 1)
        file.write(b"!")
    response = client.http.get(client._url("coder", "raw"), params={"ticket": _raw_ticket(client, "large.mp4")})
    assert response.status_code == 200
    assert response.content == (raw_root / "large.mp4").read_bytes()
    assert client.get(BOB, "coder", "file", path="large.mp4").status_code == 413


def test_raw_refuses_missing_tampered_and_mis_scoped_tickets(client: _Client, raw_video: tuple[bytes, str]) -> None:
    """Only an authentic ticket for this room and agent authorizes a fetch, regardless of a session header."""
    _, ticket = raw_video
    url = client._url("coder", "raw")
    prefix, signature = ticket.rsplit(".", 1)
    tampered = f"{prefix}.{'B' if signature[0] == 'A' else 'A'}{signature[1:]}"
    assert client.get(BOB, "coder", "raw").status_code == 401
    assert client.http.get(url, params={"ticket": tampered}).status_code == 401
    for wrong_url in (url.replace(ROOM, "!other:localhost"), client._url("notes", "raw")):
        assert client.http.get(wrong_url, params={"ticket": ticket}).status_code == 403


@pytest.mark.parametrize("revocation", ["room", "workspace", "path"])
def test_raw_checks_live_access(
    client: _Client,
    raw_root: Path,
    raw_video: tuple[bytes, str],
    revocation: str,
) -> None:
    """A previously valid ticket cannot bypass changed membership, access rules, or path confinement."""
    _, ticket = raw_video
    if revocation == "room":
        client.room.client.joined_members.return_value = joined_members_response(ROOM, ALICE, *client.room.ids.values())
    elif revocation == "workspace":
        agents = _agents()
        agents["coder"].access = ResponderAccessConfig(users=[ALICE])
        client.room.serve(Config(agents=agents))
    else:
        outside = raw_root.parent / "outside"
        (raw_root / "demo.mp4").rename(outside)
        (raw_root / "demo.mp4").symlink_to(outside)
    assert client.http.get(client._url("coder", "raw"), params={"ticket": ticket}).status_code == 403


def test_raw_ticket_does_not_follow_a_workspace_root_change(client: _Client, raw_root: Path) -> None:
    """A reload from shared to private invalidates the old ticket even though its user still has access."""
    path = "clip.mp4"
    (raw_root / path).write_bytes(b"shared")
    url = client._url("coder", "raw")
    params = {"ticket": _raw_ticket(client, path, user_id=ALICE)}
    shared = client.http.get(url, params=params)
    assert (shared.status_code, shared.content) == (200, b"shared")

    agents = _agents()
    agents["coder"].private = AgentPrivateConfig(per="user")
    config = Config(agents=agents)
    client.room.serve(config)
    client.room.apply(config)
    assert client.put(ALICE, "coder", "file", {"path": path, "content": "private"}).status_code == 200
    assert (raw_root / path).read_bytes() == b"shared"

    private = client.http.get(url, params={"ticket": _raw_ticket(client, path, user_id=ALICE)})
    assert (private.status_code, private.content) == (200, b"private")
    denied = client.http.get(url, params=params)
    assert denied.status_code == 403


@pytest.mark.parametrize("replace_parent", [False, True], ids=["file", "parent"])
def test_raw_rejects_an_internal_link_replacing_the_signed_path(
    client: _Client,
    raw_root: Path,
    replace_parent: bool,
) -> None:
    """A ticket cannot follow a new link, even to another file inside the same workspace."""
    signed = raw_root / "signed" / "demo.mp4"
    other = raw_root / "other" / "demo.mp4"
    signed.parent.mkdir()
    other.parent.mkdir()
    signed.write_bytes(_MP4)
    other.write_bytes(b"another file")
    ticket = _raw_ticket(client, "signed/demo.mp4")
    replaced, target = (signed.parent, other.parent) if replace_parent else (signed, other)
    replaced.rename(raw_root / "old")
    replaced.symlink_to(target, target_is_directory=replace_parent)

    result = client.http.get(client._url("coder", "raw"), params={"ticket": ticket})
    assert result.status_code == 403
    assert result.json() == {"detail": "The signed file path was replaced by a link."}


@pytest.mark.parametrize("path", ["../file", "/file", "", ".", "file\0"])
def test_reopen_raw_file_rejects_invalid_canonical_paths(tmp_path: Path, path: str) -> None:
    """Only a nonempty, relative POSIX path is eligible for ticket redemption."""
    with pytest.raises(HTTPException) as invalid:
        operations.reopen_raw_file(tmp_path, path)
    assert invalid.value.status_code == 400


@pytest.mark.parametrize(
    ("filename", "payload"),
    [
        ('vidé"o.mp4', b"<!DOCTYPE html><script>alert(1)</script>"),
        ("page.html", b"<html></html>"),
        ("icon.svg", b'<svg xmlns="http://www.w3.org/2000/svg"/>'),
        ("module.js", b"console.log('hello')"),
        ("clip.webm", b"\x1a\x45\xdf\xa3\x81\x00"),
    ],
)
def test_raw_downloads_unrecognized_content(client: _Client, raw_root: Path, filename: str, payload: bytes) -> None:
    """Active content and files without a recognized media signature download with inert metadata."""
    (raw_root / filename).write_bytes(payload)
    response = client.http.get(client._url("coder", "raw"), params={"ticket": _raw_ticket(client, filename)})
    assert (response.status_code, response.content) == (200, payload)
    assert response.headers["content-type"] == "application/octet-stream"
    assert response.headers["x-content-type-options"] == "nosniff"
    disposition = response.headers["content-disposition"]
    if filename.startswith("vidé"):
        assert disposition == """attachment; filename="vid?\\"o.mp4"; filename*=UTF-8''vid%C3%A9%22o.mp4"""
    else:
        assert disposition == f'attachment; filename="{filename}"'


def test_raw_endpoints_are_direct_http_only() -> None:
    """Neither route is on Matrix HTTP; the combined playback route stays out of OpenAPI."""
    workspace = "/api/rooms/{room_id}/agents/{agent_user_id}/workspace"
    routes = {f"{workspace}/raw-ticket": {"POST"}, f"{workspace}/raw": {"GET", "HEAD"}}
    assert {
        route.path: route.methods for route in iter_route_contexts(main.app.routes) if route.path in routes
    } == routes
    assert not any(route.path in routes for route in iter_route_contexts(main.client_api_app.routes))
    paths = main.app.openapi()["paths"]
    assert "post" in paths[f"{workspace}/raw-ticket"]
    assert f"{workspace}/raw" not in paths


def test_raw_endpoints_reject_a_matrix_room_member(client: _Client, raw_video: tuple[bytes, str]) -> None:
    """The same member and valid playback ticket work directly but not over Matrix HTTP."""
    payload, ticket = raw_video
    url = client._url("coder", "raw")
    params = {"ticket": ticket}
    direct = client.http.get(url, params=params, headers={"Range": "bytes=4-7"})
    assert (direct.status_code, direct.content) == (206, payload[4:8])
    matrix = matrix_http_client(create_client_api_app(client.room.app), matrix_identity(BOB))
    denied = matrix.post(client._url("coder", "raw-ticket"), json={"path": "demo.mp4"})
    for response in (denied, matrix.get(url, params=params), matrix.head(url, params=params)):
        assert response.status_code == 404
        assert response.headers["cache-control"] == "no-store"


def test_raw_ticket_format_and_claim_validation() -> None:
    """Use a standard HMAC over ASCII version and payload; signed invalid claims still fail verification."""
    key = bytes(32)
    agent = "@agent:localhost"
    root_id = "opaque-root"
    ticket, expires_at = raw.sign_raw_ticket(
        key,
        user_id=BOB,
        room_id=ROOM,
        agent_user_id=agent,
        root_id=root_id,
        path="demo.mp4",
        now=10,
    )
    claims = raw.verify_raw_ticket(key, ticket, now=expires_at)
    assert claims == raw.RawTicketClaims(BOB, ROOM, agent, root_id, "demo.mp4", 70)
    message, tag = ticket.rsplit(".", 1)
    assert tag == base64.urlsafe_b64encode(hmac.digest(key, message.encode("ascii"), "sha256")).decode().rstrip("=")
    encoded = message.split(".")[1]
    fields = json.loads(base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4)))
    invalid = [b"v2." + encoded.encode(), b"v1.+/", b"v1.a", b"v1.eA"]
    patches: list[dict[str, object]] = [
        {"user_id": ""},
        {"room_id": []},
        {"root_id": ""},
        {"path": None},
        {"expires_at": True},
        {"unknown": 0},
    ]
    invalid.extend(
        b"v1." + base64.urlsafe_b64encode(json.dumps(fields | patch).encode()).rstrip(b"=") for patch in patches
    )
    for bad_message in invalid:
        signature = base64.urlsafe_b64encode(hmac.digest(key, bad_message, "sha256")).rstrip(b"=")
        with pytest.raises(raw.InvalidRawTicketError):
            raw.verify_raw_ticket(key, (bad_message + b"." + signature).decode(), now=10)


def test_byte_range_parser_validates_ascii_and_handles_large_decimal_offsets() -> None:
    """Clamp ordinary oversize bounds while rejecting malformed or excessively long integers."""
    huge = "9" * 5000
    assert raw.parse_byte_range("  ", 5) is None
    assert raw.parse_byte_range("bytes=0002-999999", 5) == raw.ByteRange(2, 4)
    assert raw.parse_byte_range("bytes=-999999", 5) == raw.ByteRange(0, 4)
    malformed = ("bytes=-", "bytes=1-2-3", "bytes=\uff12-", "bytes=-0")
    oversized = (f"bytes={huge}-", f"bytes=2-{huge}", f"bytes=-{huge}")
    for header in (*malformed, *oversized):
        with pytest.raises(raw.UnsatisfiableRangeError) as invalid:
            raw.parse_byte_range(header, 5)
        assert invalid.value.size == 5


@pytest.mark.parametrize(
    ("filename", "head", "media_type"),
    [
        ("a.mov", b"\x00\x00\x00\x10ftypqt  " + bytes(4), "video/quicktime"),
        ("a.bin", b"\x00\x00\x00\x14ftypXAVC" + bytes(4) + b"mp42", "video/mp4"),
        ("a.bin", b"\x00\x00\x00\x10ftypM4A " + bytes(4), "audio/mp4"),
        ("a.m4a", _MP4, "audio/mp4"),
        ("a.bin", b"\x00\x00\x00\x14ftypmif1" + bytes(4) + b"avif", "image/avif"),
        ("a.heic", b"\x00\x00\x00\x18ftypheic" + bytes(4) + b"mif1heic", "application/octet-stream"),
        ("a.m4a", b"\x00\x00\x00\x10ftypmif1" + bytes(4), "application/octet-stream"),
        ("a.bin", b"\x1a\x45\xdf\xa3\x87\x42\x82\x84webm", "video/webm"),
        ("a.weba", b"\x1a\x45\xdf\xa3\x87\x42\x82\x84webm", "audio/webm"),
        ("a.webm", b"\x1a\x45\xdf\xa3\x81\x00", "application/octet-stream"),
        ("a.webm", b"\x1a\x45\xdf\xa3<?xml version='1.0'?>", "application/octet-stream"),
        ("a.bin", b"OggS\0\x80theora", "video/ogg"),
        ("a.ogv", b"OggS", "video/ogg"),
        ("a.bin", b"OggS", "audio/ogg"),
        ("a.bin", b"RIFF\0\0\0\0WAVE", "audio/wav"),
        ("a.bin", b"fLaC", "audio/flac"),
        ("a.bin", b"ID3\x04", "audio/mpeg"),
        ("a.bin", b"\xff\xfb\x90\0", "audio/mpeg"),
        ("a.aac", b"\xff\xf1\x50\x80\x04\x1f\xfc", "audio/aac"),
        ("a.mp3", b"\xff\xff\xff\xff", "application/octet-stream"),
        ("a.bin", b"\x89PNG\r\n\x1a\n", "image/png"),
        ("a.bin", b"\xff\xd8\xff", "image/jpeg"),
        ("a.bin", b"GIF89a", "image/gif"),
        ("a.bin", b"RIFF\0\0\0\0WEBP", "image/webp"),
        ("a.bin", b"%PDF-1.7", "application/pdf"),
        ("a.png", b"not a PNG", "application/octet-stream"),
        ("a.mp4", b"var ftypName = 'just text'", "application/octet-stream"),
    ],
)
def test_safe_media_type_needs_a_recognized_signature(filename: str, head: bytes, media_type: str) -> None:
    """Recognize only the safe inline types, with extension hints only inside a recognized container."""
    assert raw.sniff_safe_media(filename, head) == (
        media_type,
        "attachment" if media_type == "application/octet-stream" else "inline",
    )


def test_content_disposition_strips_controls_and_escapes_quoted_strings() -> None:
    """Header syntax is safe even for quotes, backslashes and non-printing characters in a name."""
    assert raw.content_disposition("inline", 'a\0\n\rb\t\\".mp4\x7f') == 'inline; filename="ab\\\\\\".mp4"'


@pytest.mark.asyncio
@pytest.mark.parametrize("fail_at", ["http.response.start", "http.response.body", None])
async def test_raw_response_closes_fd_on_disconnect_or_early_eof(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fail_at: str | None,
) -> None:
    """The response owns the descriptor, even if the send fails or the file was truncated after opening."""
    path = tmp_path / "file"
    path.write_bytes(b"short" + b"\0" * 100_000)
    opened = operations.open_raw_file(tmp_path, "file")
    response = workspace_files._RawResponse(opened.fd, 0, opened.size, 200, {})
    path.write_bytes(b"short")
    scope: Scope = {"type": "http", "asgi": {"spec_version": "2.4"}}
    chunks: list[bytes] = []
    pread = os.pread

    def bounded_pread(fd: int, length: int, offset: int) -> bytes:
        assert 0 < length <= 65536
        return pread(fd, length, offset)

    monkeypatch.setattr(os, "pread", bounded_pread)

    async def receive() -> Message:
        pytest.fail("ASGI 2.4 sends signal disconnects")

    async def send(message: Message) -> None:
        if message["type"] == fail_at:
            raise BrokenPipeError
        if message["type"] == "http.response.body":
            chunks.append(message["body"])

    if fail_at is None:
        await response(scope, receive, send)
        assert chunks == [b"short", b""]
    else:
        with pytest.raises(ClientDisconnect):
            await response(scope, receive, send)
    with pytest.raises(OSError, match=os.strerror(errno.EBADF)) as closed:
        os.fstat(opened.fd)
    assert closed.value.errno == errno.EBADF


@pytest.mark.asyncio
async def test_cancelling_a_raw_open_closes_the_unclaimed_fd(tmp_path: Path) -> None:
    """Cancellation cannot leave a worker's file descriptor without an owner."""
    (tmp_path / "file").touch()
    loop = asyncio.get_running_loop()
    started: asyncio.Future[int] = loop.create_future()
    finish = threading.Event()

    def slow_open(root: Path, path: str) -> operations.OpenedRawFile:
        opened = operations.open_raw_file(root, path)
        loop.call_soon_threadsafe(started.set_result, opened.fd)
        finish.wait(timeout=5)
        return opened

    task = asyncio.create_task(workspace_files._open_raw(slow_open, tmp_path, "file"))
    fd = await started
    task.cancel()
    finish.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    with pytest.raises(OSError, match=os.strerror(errno.EBADF)) as closed:
        os.fstat(fd)
    assert closed.value.errno == errno.EBADF
