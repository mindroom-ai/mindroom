"""Tests for the tool that lets an agent share a directory with other agents."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock

import nio
import pytest

from mindroom.config.access import ResponderAccessConfig
from mindroom.config.agent import AgentConfig, AgentPrivateConfig, TeamConfig
from mindroom.config.main import Config
from mindroom.constants import resolve_runtime_paths
from mindroom.custom_tools.shared_directories import SharedDirectoryTools
from mindroom.message_target import MessageTarget
from mindroom.shared_directories.paths import (
    agent_shared_directory_views,
    describe_agent_pending_invitations,
    describe_agent_shared_directories,
)
from mindroom.shared_directories.store import create_shared_directory, load_shared_directories
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.runtime_context import ToolRuntimeContext, tool_runtime_context
from mindroom.tool_system.toolkits import adapt_toolkit
from mindroom.tool_system.worker_routing import resolve_unscoped_worker_key
from mindroom.workers.backends._dedicated_worker_common import SharedDirectoryMount, plan_shared_directory_mounts
from tests.authorization_helpers import make_test_tool_runtime_context
from tests.identity_helpers import entity_ids, persist_entity_accounts
from tests.runtime_fixture_helpers import (
    bind_runtime_paths,
    make_conversation_reader_mock,
    make_relation_lookup,
    runtime_paths_for,
    test_runtime_paths,
)

pytestmark = pytest.mark.usefixtures("enforce_turn_authorization")

_ROOM = "!room:localhost"
_USER = "@user:localhost"
_BOBS_USER = "@bobs-user:localhost"


_DOCKER_WORKERS = {"MINDROOM_WORKER_BACKEND": "docker", "MINDROOM_DOCKER_WORKER_IMAGE": "worker:test"}


def _config(tmp_path: Path, *, dedicated_workers: bool = False, **bob_overrides: object) -> Config:
    allowed = ResponderAccessConfig(users=[_USER])
    runtime_paths = test_runtime_paths(tmp_path)
    if dedicated_workers:
        runtime_paths = resolve_runtime_paths(
            config_path=runtime_paths.config_path,
            storage_path=runtime_paths.storage_root,
            process_env={**runtime_paths.process_env, **_DOCKER_WORKERS},
        )
    return bind_runtime_paths(
        Config(
            agents={
                # Their file tools read shared directories where those tools run.
                "alice": AgentConfig(display_name="Alice", access=allowed, tools=["file"]),
                "bob": AgentConfig(**{"display_name": "Bob", "access": allowed, "tools": ["file"], **bob_overrides}),
                "carol": AgentConfig(display_name="Carol", access=allowed, private=AgentPrivateConfig(per="user")),
            },
            teams={"crew": TeamConfig(display_name="Crew", role="Crew", agents=["alice", "bob"])},
        ),
        runtime_paths,
    )


def _context(config: Config, agent_name: str = "alice", requester_id: str = _USER) -> ToolRuntimeContext:
    runtime_paths = runtime_paths_for(config)
    persist_entity_accounts(config, runtime_paths)
    client = AsyncMock(spec=nio.AsyncClient)
    client.user_id = entity_ids(config, runtime_paths)[agent_name].full_id
    return make_test_tool_runtime_context(
        agent_name=agent_name,
        target=MessageTarget.resolve(room_id=_ROOM, thread_id=None, reply_to_event_id=None),
        requester_id=requester_id,
        client=client,
        config=config,
        runtime_paths=runtime_paths,
        relations=make_relation_lookup(),
        conversation_reader=make_conversation_reader_mock(),
    )


def _call(
    context: ToolRuntimeContext,
    function: str,
    *args: str,
    acting_agent: str | None = None,
    **kwargs: object,
) -> dict[str, object]:
    tools = SharedDirectoryTools(agent_name=acting_agent or context.agent_name)
    with tool_runtime_context(context):
        return json.loads(getattr(tools, function)(*args, **kwargs))


def _write(
    context: ToolRuntimeContext,
    action: str,
    name: str,
    *,
    agent_name: str | None = None,
    owner: str | None = None,
    access: str | None = None,
    acting_agent: str | None = None,
) -> dict[str, object]:
    return _call(
        context,
        "shared_directories_write",
        action,
        name,
        agent_name=agent_name,
        owner=owner,
        access=access,
        acting_agent=acting_agent,
    )


@pytest.mark.parametrize("scratch", [False, True], ids=["ordinary", "scratch"])
def test_owner_creates_invites_and_lists(tmp_path: Path, *, scratch: bool) -> None:
    """The owner and members get worker paths and restart notices only when their tools can run there."""
    config = _config(tmp_path, dedicated_workers=not scratch)
    if scratch:
        paths = runtime_paths_for(config)
        paths = resolve_runtime_paths(
            config_path=paths.config_path,
            storage_path=paths.storage_root,
            process_env={
                **paths.process_env,
                "MINDROOM_WORKER_BACKEND": "kubernetes",
                "MINDROOM_KUBERNETES_WORKER_IMAGE": "worker:test",
                "MINDROOM_KUBERNETES_SCRATCH_WORKER_URL_TEMPLATE": "https://workers.example.org/{worker}",
            },
        )
        config = bind_runtime_paths(config, paths)
        config.defaults.allow_shell_without_worker = True
        for name in ("alice", "bob"):
            config.agents[name].tools = ["filesystem", "shell"]
            config.agents[name].worker_tools = ["filesystem"]
    context = _context(config)
    root = context.runtime_paths.storage_root if scratch else Path("/app/worker")
    share_path = str(root / "shared_directories" / "alice" / "report")

    created = _write(context, "create", "report")
    invited = _write(context, "invite", "report", agent_name="bob")
    listed = _call(context, "shared_directories_read")

    assert created["status"] == "ok"
    assert (created["path"], "restart" in str(created["message"])) == (share_path, not scratch)
    assert invited["status"] == "ok"
    assert invited["members"] == ["bob"]
    assert ("restart" in str(invited["message"])) is not scratch
    assert listed["directories"] == [
        {
            "owner": "alice",
            "name": "report",
            "members": ["bob"],
            "writers": [],
            "access": "read-write",
            "path": share_path,
            "pending": [],
        },
    ]
    assert listed["invitations"] == []


def test_member_sees_the_directory_read_only(tmp_path: Path) -> None:
    """An invited agent lists the directory it joined as read-only; others see nothing."""
    config = _config(tmp_path)
    _write(_context(config), "create", "report")
    _write(_context(config), "invite", "report", agent_name="bob")

    bob_listing = _call(_context(config, "bob"), "shared_directories_read")

    assert [(entry["owner"], entry["access"]) for entry in bob_listing["directories"]] == [("alice", "read-only")]


def test_owner_changes_a_members_access(tmp_path: Path) -> None:
    """Inviting a member with an access changes it and restarts only that member; without one it changes nothing."""
    config = _config(tmp_path, dedicated_workers=True)
    context = _context(config)
    _write(context, "create", "report")
    _write(context, "invite", "report", agent_name="bob")
    share = "/app/worker/shared_directories/alice/report"

    def bob_access() -> tuple[object, ...]:
        [entry] = _call(_context(config, "bob"), "shared_directories_read")["directories"]
        [mount] = _bob_mounts(config)
        assert "pending" not in entry
        return (
            entry["access"],
            entry["writers"],
            mount.read_only,
            describe_agent_shared_directories(config, runtime_paths_for(config), "bob"),
        )

    upgraded = _write(context, "invite", "report", agent_name="bob", access="write")
    assert upgraded["message"] == (
        "bob now has write access. bob: worker restarts on the next tool call, ending running background shells."
    )
    assert bob_access() == ("read-write", ["bob"], False, (f"`{share}` (from alice, read-write)",))

    unchanged = _write(context, "invite", "report", agent_name="bob")
    assert (unchanged["message"], unchanged["writers"]) == ("bob already has write access.", ["bob"])

    downgraded = _write(context, "invite", "report", agent_name="bob", access="read")
    assert str(downgraded["message"]).startswith("bob now has read access. bob: worker restarts")
    assert bob_access() == ("read-only", [], True, (f"`{share}` (from alice, read-only)",))


@pytest.mark.parametrize("action", ["invite", "remove", "delete"])
def test_a_writer_does_not_manage_the_directory(tmp_path: Path, action: str) -> None:
    """Write access covers the files only: a writer cannot invite, remove, or delete."""
    config = _config(tmp_path)
    _write(_context(config), "create", "report")
    _write(_context(config), "invite", "report", agent_name="bob", access="write")

    kwargs = {} if action == "delete" else {"agent_name": "alice"}
    payload = _write(_context(config, "bob"), action, "report", **kwargs)

    assert payload["status"] == "error"
    assert "bob has no shared directory named 'report'" in str(payload["message"])


@pytest.mark.parametrize(
    ("target", "fragment"),
    [
        ("alice", "cannot invite yourself"),
        ("carol", "carol is private"),
        ("crew", "'crew' is not an agent"),
        ("ghost", "'ghost' is not an agent"),
    ],
)
def test_invite_refuses_invalid_targets(tmp_path: Path, target: str, fragment: str) -> None:
    """Only other configured, non-private agents can be invited."""
    context = _context(_config(tmp_path))
    _write(context, "create", "report")

    payload = _write(context, "invite", "report", agent_name=target)

    assert payload["status"] == "error"
    assert fragment in str(payload["message"])
    assert load_shared_directories(context.runtime_paths)[0].members == ()


def _bobs_own_config(tmp_path: Path) -> Config:
    """Alice's user cannot use bob, and bob's user cannot use alice."""
    return _config(tmp_path, dedicated_workers=True, access=ResponderAccessConfig(users=[_BOBS_USER]))


def _bob_mounts(config: Config) -> tuple[SharedDirectoryMount, ...]:
    return plan_shared_directory_mounts(
        worker_key=resolve_unscoped_worker_key("bob"),
        runtime_paths=runtime_paths_for(config),
        worker_visible_shared_storage_root=Path("/app/worker"),
        resolved_agent_policies=config.get_agent_policies(),
    )


def _pending_report(config: Config) -> dict[str, object]:
    _write(_context(config), "create", "report")
    return _write(_context(config), "invite", "report", agent_name="bob")


def test_invite_to_an_agent_the_requester_cannot_use_waits_for_acceptance(tmp_path: Path) -> None:
    """The invitation is recorded as pending, so the invited agent gets no path, no mount, and only a prompt line."""
    config = _bobs_own_config(tmp_path)

    payload = _pending_report(config)

    assert payload["status"] == "pending"
    assert "waits until a user who may use bob accepts it through bob" in str(payload["message"])
    assert "restart" not in str(payload["message"])
    [directory] = load_shared_directories(runtime_paths_for(config))
    assert directory.members == ()
    assert [(invitation.agent, invitation.requester) for invitation in directory.pending] == [("bob", _USER)]
    assert agent_shared_directory_views(config, runtime_paths_for(config), "bob") == ()
    assert describe_agent_shared_directories(config, runtime_paths_for(config), "bob") == ()
    assert describe_agent_pending_invitations(config, runtime_paths_for(config), "bob") == (
        "`alice/report` (read-only)",
    )
    assert _bob_mounts(config) == ()
    bob_listing = _call(_context(config, "bob", _BOBS_USER), "shared_directories_read")
    assert bob_listing["directories"] == []
    assert bob_listing["invitations"] == [
        {
            "owner": "alice",
            "name": "report",
            "access": "read",
            "requested_by": _USER,
            "requested_at": directory.pending[0].requested_at,
        },
    ]
    [owner_entry] = _call(_context(config), "shared_directories_read")["directories"]
    assert owner_entry["pending"] == [
        {
            "agent": "bob",
            "access": "read",
            "requested_by": _USER,
            "requested_at": directory.pending[0].requested_at,
        },
    ]


def test_accepting_through_the_invited_agent_for_its_user_makes_it_a_member(tmp_path: Path) -> None:
    """Bob's own user accepts through bob, so bob sees the path and its worker mounts the directory read-only."""
    config = _bobs_own_config(tmp_path)
    _pending_report(config)

    payload = _write(_context(config, "bob", _BOBS_USER), "accept", "report", owner="alice")

    share = runtime_paths_for(config).storage_root / "shared_directories" / "alice" / "report"
    assert payload["status"] == "ok"
    assert payload["path"] == "/app/worker/shared_directories/alice/report"
    assert "bob: worker restarts on the next tool call" in str(payload["message"])
    [directory] = load_shared_directories(runtime_paths_for(config))
    assert (directory.members, directory.pending) == (("bob",), ())
    assert describe_agent_shared_directories(config, runtime_paths_for(config), "bob") == (
        "`/app/worker/shared_directories/alice/report` (from alice, read-only)",
    )
    assert describe_agent_pending_invitations(config, runtime_paths_for(config), "bob") == ()
    assert _bob_mounts(config) == (
        SharedDirectoryMount(
            local_path=share,
            worker_visible_path=Path("/app/worker/shared_directories/alice/report"),
            read_only=True,
        ),
    )


def test_pending_write_access_is_shown_before_it_is_accepted(tmp_path: Path) -> None:
    """Bob's prompt and listing name the offered access, which the owner may still change, and accepting gives it."""
    config = _bobs_own_config(tmp_path)
    _pending_report(config)

    updated = _write(_context(config), "invite", "report", agent_name="bob", access="write")

    assert updated["status"] == "pending"
    assert "waits until a user who may use bob accepts it" in str(updated["message"])
    assert describe_agent_pending_invitations(config, runtime_paths_for(config), "bob") == (
        "`alice/report` (read-write)",
    )
    [invitation] = _call(_context(config, "bob", _BOBS_USER), "shared_directories_read")["invitations"]
    assert invitation["access"] == "write"
    assert _bob_mounts(config) == ()

    accepted = _write(_context(config, "bob", _BOBS_USER), "accept", "report", owner="alice")

    assert str(accepted["message"]).startswith("Accepted; you now have write access.")
    assert [mount.read_only for mount in _bob_mounts(config)] == [False]


@pytest.mark.parametrize(("access", "granted"), [(None, "read"), ("write", "write")])
def test_waiting_write_offer_does_not_decide_a_later_direct_invite(
    tmp_path: Path,
    access: str | None,
    granted: str,
) -> None:
    """Whoever may use bob adds it with the access that call names, so an unnamed one only reads despite the offer."""
    config = _bobs_own_config(tmp_path)
    _pending_report(config)
    _write(_context(config), "invite", "report", agent_name="bob", access="write")
    kept = _write(_context(config), "invite", "report", agent_name="bob")
    assert [entry["access"] for entry in kept["pending"]] == ["write"]

    joined = _write(_context(config, requester_id=_BOBS_USER), "invite", "report", agent_name="bob", access=access)

    assert joined["status"] == "ok"
    assert str(joined["message"]).startswith(f"bob now has {granted} access.")
    assert [mount.read_only for mount in _bob_mounts(config)] == [granted == "read"]


def test_owner_changes_the_access_of_a_member_its_user_cannot_use(tmp_path: Path) -> None:
    """Once bob joined, the owner's user widens or narrows its access without another acceptance."""
    config = _bobs_own_config(tmp_path)
    _pending_report(config)
    _write(_context(config, "bob", _BOBS_USER), "accept", "report", owner="alice")

    for access, read_only in (("write", False), ("read", True)):
        payload = _write(_context(config), "invite", "report", agent_name="bob", access=access)

        assert payload["status"] == "ok"
        assert str(payload["message"]).startswith(f"bob now has {access} access. bob: worker restarts")
        assert [mount.read_only for mount in _bob_mounts(config)] == [read_only]


@pytest.mark.parametrize(
    ("acting_agent", "requester_id", "fragment"),
    [
        ("bob", _USER, "no access to bob outside the current room, so it cannot be accepted"),
        ("alice", _USER, "alice has no pending invitation to alice's shared directory 'report'"),
    ],
)
def test_accept_by_another_user_or_agent_is_refused(
    tmp_path: Path,
    acting_agent: str,
    requester_id: str,
    fragment: str,
) -> None:
    """Only the invited agent, acting for a user who may use it, accepts; the invitation stays pending otherwise."""
    config = _bobs_own_config(tmp_path)
    _pending_report(config)

    payload = _write(_context(config, acting_agent, requester_id), "accept", "report", owner="alice")

    assert payload["status"] == "error"
    assert fragment in str(payload["message"])
    [directory] = load_shared_directories(runtime_paths_for(config))
    assert directory.members == ()
    assert [invitation.agent for invitation in directory.pending] == ["bob"]


def test_accept_refuses_when_no_user_is_acting(tmp_path: Path) -> None:
    """An agent acting in its own name cannot accept."""
    config = _bobs_own_config(tmp_path)
    _pending_report(config)
    context = _context(config, "bob", _BOBS_USER)

    payload = _write(replace(context, requester_id=context.client.user_id), "accept", "report", owner="alice")

    assert payload["status"] == "error"
    assert "on behalf of a user" in str(payload["message"])
    assert load_shared_directories(runtime_paths_for(config))[0].members == ()


@pytest.mark.parametrize(
    ("acting_agent", "requester_id", "action", "kwargs", "fragment"),
    [
        ("bob", _BOBS_USER, "decline", {"owner": "alice"}, "Declined."),
        ("alice", _USER, "remove", {"agent_name": "bob"}, "The invitation to bob is cancelled."),
        ("alice", _USER, "delete", {}, "Deleted. alice: worker restarts"),
    ],
)
def test_decline_remove_and_delete_clear_the_pending_invitation(
    tmp_path: Path,
    acting_agent: str,
    requester_id: str,
    action: str,
    kwargs: dict[str, str],
    fragment: str,
) -> None:
    """The invited agent's user declines, or the owner cancels, and nothing waits for bob any more."""
    config = _bobs_own_config(tmp_path)
    _pending_report(config)

    payload = _write(_context(config, acting_agent, requester_id), action, "report", **kwargs)

    assert payload["status"] == "ok"
    assert fragment in str(payload["message"])
    assert "bob:" not in str(payload["message"])
    assert all(directory.pending == () for directory in load_shared_directories(runtime_paths_for(config)))
    assert describe_agent_pending_invitations(config, runtime_paths_for(config), "bob") == ()
    accepted = _write(_context(config, "bob", _BOBS_USER), "accept", "report", owner="alice")
    assert accepted["status"] == "error"


def test_decline_by_a_user_who_cannot_use_the_invited_agent_is_refused(tmp_path: Path) -> None:
    """Declining also needs a user who may use the invited agent."""
    config = _bobs_own_config(tmp_path)
    _pending_report(config)

    payload = _write(_context(config, "bob", _USER), "decline", "report", owner="alice")

    assert payload["status"] == "error"
    assert "cannot be declined" in str(payload["message"])
    assert [invitation.agent for invitation in load_shared_directories(runtime_paths_for(config))[0].pending] == ["bob"]


def test_repeated_invitation_while_pending_is_idempotent(tmp_path: Path) -> None:
    """Inviting again keeps the first invitation and says it is still waiting."""
    config = _bobs_own_config(tmp_path)
    _pending_report(config)
    first = load_shared_directories(runtime_paths_for(config))[0].pending

    again = _write(_context(config), "invite", "report", agent_name="bob")

    assert again["status"] == "pending"
    assert "already waiting to be accepted" in str(again["message"])
    assert load_shared_directories(runtime_paths_for(config))[0].pending == first


def test_an_agent_holds_at_most_ten_pending_invitations(tmp_path: Path) -> None:
    """The eleventh pending invitation for one agent is refused, while members and other agents are unaffected."""
    config = _bobs_own_config(tmp_path)
    context = _context(config)
    for index in range(11):
        _write(context, "create", f"report{index}")
    _write(_context(config, requester_id=_BOBS_USER), "invite", "report10", agent_name="bob")
    for index in range(10):
        assert _write(context, "invite", f"report{index}", agent_name="bob")["status"] == "pending"
    _write(_context(config, requester_id=_BOBS_USER), "invite", "report0", agent_name="bob")
    assert _write(context, "invite", "report9", agent_name="bob")["status"] == "pending"

    _write(context, "create", "extra")
    _write(context, "create", "again")
    accepted_one = _write(context, "invite", "extra", agent_name="bob")
    refused = _write(context, "invite", "again", agent_name="bob")

    assert accepted_one["status"] == "pending"
    assert refused["status"] == "error"
    assert "bob already has 10 pending invitations" in str(refused["message"])
    assert load_shared_directories(runtime_paths_for(config))[0].pending == ()
    assert len(describe_agent_pending_invitations(config, runtime_paths_for(config), "bob")) == 10


def test_invitation_by_a_user_of_the_invited_agent_replaces_the_pending_one(tmp_path: Path) -> None:
    """A requester who may use both agents invites directly, which also settles the waiting invitation."""
    config = _bobs_own_config(tmp_path)
    _pending_report(config)

    payload = _write(_context(config, requester_id=_BOBS_USER), "invite", "report", agent_name="bob")

    assert payload["status"] == "ok"
    [directory] = load_shared_directories(runtime_paths_for(config))
    assert (directory.members, directory.pending) == (("bob",), ())


def test_invite_refuses_when_no_user_is_acting(tmp_path: Path) -> None:
    """An agent acting in its own name cannot invite, as for any user-only action."""
    context = _context(_config(tmp_path))
    _write(context, "create", "report")
    context = replace(context, requester_id=context.client.user_id)

    payload = _write(context, "invite", "report", agent_name="bob")

    assert payload["status"] == "error"
    assert "on behalf of a user" in str(payload["message"])


def test_private_agents_cannot_share(tmp_path: Path) -> None:
    """A private agent cannot create a shared directory."""
    context = _context(_config(tmp_path), "carol")

    payload = _write(context, "create", "report")

    assert payload["status"] == "error"
    assert "Private agents cannot share directories" in str(payload["message"])
    assert load_shared_directories(context.runtime_paths) == ()


@pytest.mark.parametrize(
    ("action", "kwargs"),
    [
        ("invite", {"agent_name": "alice"}),
        ("remove", {"agent_name": "alice"}),
        ("delete", {}),
    ],
)
def test_only_the_owner_changes_a_directory(tmp_path: Path, action: str, kwargs: dict[str, str]) -> None:
    """Another agent cannot change or delete a directory it does not own."""
    config = _config(tmp_path)
    _write(_context(config), "create", "report")

    payload = _write(_context(config, "bob"), action, "report", **kwargs)

    assert payload["status"] == "error"
    assert "bob has no shared directory named 'report'" in str(payload["message"])
    assert len(load_shared_directories(runtime_paths_for(config))) == 1


def test_invite_and_remove_are_idempotent(tmp_path: Path) -> None:
    """Repeating an invitation or removal reports the state without restarting anything."""
    context = _context(_config(tmp_path, dedicated_workers=True))
    _write(context, "create", "report")
    _write(context, "invite", "report", agent_name="bob")

    again = _write(context, "invite", "report", agent_name="bob")
    removed = _write(context, "remove", "report", agent_name="bob")
    removed_again = _write(context, "remove", "report", agent_name="bob")

    assert again["status"] == "ok"
    assert "bob already has read access" in str(again["message"])
    assert "restart" not in str(again["message"])
    assert "bob: worker restarts" in str(removed["message"])
    assert removed_again["status"] == "ok"
    assert "bob is not a member" in str(removed_again["message"])
    assert "restart" not in str(removed_again["message"])


def test_delete_empties_the_directory_and_names_every_restart(tmp_path: Path) -> None:
    """Deleting forgets the directory, removes every file in it, and names the owner and members."""
    context = _context(_config(tmp_path))
    created = _write(context, "create", "report")
    context = _context(_config(tmp_path, dedicated_workers=True))
    _write(context, "invite", "report", agent_name="bob")

    payload = _write(context, "delete", "report")

    assert payload["status"] == "ok"
    assert "alice and bob: worker restarts" in str(payload["message"])
    assert list(Path(str(created["path"])).iterdir()) == []
    assert load_shared_directories(context.runtime_paths) == ()


def test_invalid_name_is_reported_to_the_model(tmp_path: Path) -> None:
    """A refused name comes back as a tool error, not an exception."""
    payload = _write(_context(_config(tmp_path)), "create", "../x")

    assert payload["status"] == "error"
    assert "Shared directory names" in str(payload["message"])


@pytest.mark.parametrize(
    ("backend_env", "expected_root"),
    [
        ({"MINDROOM_WORKER_BACKEND": "docker", "MINDROOM_DOCKER_WORKER_IMAGE": "worker:test"}, Path("/app/worker")),
        (
            {
                "MINDROOM_WORKER_BACKEND": "docker",
                "MINDROOM_DOCKER_WORKER_IMAGE": "worker:test",
                "MINDROOM_DOCKER_WORKER_STORAGE_MOUNT_PATH": "/srv/worker",
            },
            Path("/srv/worker"),
        ),
    ],
)
def test_paths_name_the_worker_mount_when_tools_run_in_a_dedicated_worker(
    tmp_path: Path,
    backend_env: dict[str, str],
    expected_root: Path,
) -> None:
    """An agent whose file tools run in a dedicated worker is told the path its worker mounts."""
    runtime_paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={"MATRIX_HOMESERVER": "http://localhost:8008", **backend_env},
    )
    config = bind_runtime_paths(
        Config(agents={"alice": AgentConfig(display_name="Alice", tools=["shell"], worker_tools=["shell"])}),
        runtime_paths,
    )
    create_shared_directory(runtime_paths, owner="alice", name="report")
    in_primary = bind_runtime_paths(
        Config(agents={"alice": AgentConfig(display_name="Alice", tools=["shell"], worker_tools=[])}),
        runtime_paths,
    )

    assert [view.path for view in agent_shared_directory_views(config, runtime_paths, "alice")] == [
        expected_root / "shared_directories" / "alice" / "report",
    ]
    assert [view.path for view in agent_shared_directory_views(in_primary, runtime_paths, "alice")] == [
        runtime_paths.storage_root / "shared_directories" / "alice" / "report",
    ]


def test_restart_notice_appears_only_with_dedicated_workers(tmp_path: Path) -> None:
    """Without dedicated workers nothing restarts, so the result does not claim it."""
    context = _context(_config(tmp_path))

    created = _write(context, "create", "report")
    invited = _write(context, "invite", "report", agent_name="bob")

    assert "restart" not in str(created["message"])
    assert invited["message"] == "bob now has read access."


def test_mcp_gateway_never_offers_the_tool() -> None:
    """Gateway calls run without the requester and room the tool authorizes against, so the gateway leaves it out."""
    assert builtin_tool_registry().entries["shared_directories"].mcp_available is False


def test_a_team_member_shares_as_itself(tmp_path: Path) -> None:
    """In a team run the tool acts for the member that calls it, not for the team."""
    config = _config(tmp_path)
    team_context = _context(config, "crew")

    created = _write(team_context, "create", "report", acting_agent="alice")
    invited = _write(team_context, "invite", "report", agent_name="bob", acting_agent="alice")

    assert created["status"] == "ok"
    assert invited["status"] == "ok"
    assert [
        (directory.owner, directory.members) for directory in load_shared_directories(runtime_paths_for(config))
    ] == [
        ("alice", ("bob",)),
    ]


@pytest.mark.parametrize("action", ["remove", "delete"])
def test_changes_succeed_after_a_member_left_the_config(tmp_path: Path, action: str) -> None:
    """A member removed from the config can still be removed, and the directory deleted, with dedicated workers."""
    config = _config(tmp_path, dedicated_workers=True)
    _write(_context(config), "create", "report")
    _write(_context(config), "invite", "report", agent_name="bob")
    without_bob = bind_runtime_paths(
        config.model_copy(update={"agents": {k: v for k, v in config.agents.items() if k != "bob"}, "teams": {}}),
        runtime_paths_for(config),
    )

    kwargs = {"agent_name": "bob"} if action == "remove" else {}
    payload = _write(_context(without_bob), action, "report", **kwargs)

    assert payload["status"] == "ok"
    assert "bob:" not in str(payload["message"])
    assert "and bob" not in str(payload["message"])


def test_shared_directory_meta_schema_flags() -> None:
    """Writes keep background_after for recursive deletion while listing omits it; both omit mindroom_output_path."""
    by_name = {fn.name: fn for fn in adapt_toolkit(SharedDirectoryTools("alice")).functions}
    assert set(by_name) == {"shared_directories_read", "shared_directories_write"}
    assert (
        by_name["shared_directories_write"].offer_background_after,
        by_name["shared_directories_write"].offer_output_path,
    ) == (True, False)
    assert (
        by_name["shared_directories_read"].offer_background_after,
        by_name["shared_directories_read"].offer_output_path,
    ) == (False, False)


@pytest.mark.parametrize(
    ("action", "kwargs", "fragment"),
    [
        ("bogus", {}, "Unsupported action"),
        ("create", {"agent_name": "bob"}, "cannot be used"),
        ("create", {"owner": "alice"}, "cannot be used"),
        ("create", {"access": "write"}, "cannot be used"),
        ("delete", {"agent_name": "bob"}, "cannot be used"),
        ("delete", {"owner": "alice"}, "cannot be used"),
        ("invite", {}, "agent_name"),
        ("invite", {"agent_name": "bob", "owner": "alice"}, "cannot be used"),
        ("remove", {}, "agent_name"),
        ("remove", {"agent_name": "bob", "owner": "alice"}, "cannot be used"),
        ("accept", {}, "owner"),
        ("accept", {"owner": "alice", "agent_name": "bob"}, "cannot be used"),
        ("accept", {"owner": "alice", "access": "write"}, "cannot be used"),
        ("decline", {}, "owner"),
        ("decline", {"owner": "alice", "agent_name": "bob"}, "cannot be used"),
    ],
)
def test_shared_directories_write_validates_action_and_parameters(
    tmp_path: Path,
    action: str,
    kwargs: dict[str, str],
    fragment: str,
) -> None:
    """Invalid actions, missing required parameters, and cross-action parameters return error payloads."""
    context = _context(_config(tmp_path))

    payload = _write(context, action, "report", **kwargs)

    assert payload["status"] == "error"
    assert fragment in str(payload["message"])
