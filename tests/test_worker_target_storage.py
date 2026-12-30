"""A plugin stores an agent's worker target and loads it back after a restart, never with another worker in it."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest

from mindroom.config.agent import AgentConfig, AgentPrivateConfig
from mindroom.config.main import Config
from mindroom.constants import resolve_runtime_paths
from mindroom.plugin_api import ResolvedWorkerTarget, dump_worker_target, load_worker_target
from mindroom.runtime_resolution import resolve_agent_execution
from mindroom.tool_system.worker_routing import build_tool_execution_identity
from mindroom.workers.models import WorkerSandboxConfig
from mindroom.workers.placements import DedicatedWorkerPlacement
from tests.runtime_fixture_helpers import bind_runtime_paths

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


def _target(tmp_path: Path, agent: AgentConfig) -> ResolvedWorkerTarget:
    """The target one of Alice's turns of ``agent`` in a room resolves, under a tenant and an account."""
    paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={"CUSTOMER_ID": "tenant-1", "ACCOUNT_ID": "account-1"},
    )
    config = bind_runtime_paths(Config(agents={"coder": agent}), paths)
    identity = build_tool_execution_identity(
        channel="matrix",
        agent_name="coder",
        runtime_paths=paths,
        requester_id="@alice:localhost",
        room_id="!room:localhost",
        thread_id="$thread",
        resolved_thread_id="$thread",
        session_id="session-1",
    )
    return resolve_agent_execution("coder", config, paths, identity).worker_target


_AGENTS = {
    "shared": AgentConfig(display_name="Coder", worker_scope="shared"),
    "private per user": AgentConfig(display_name="Coder", private=AgentPrivateConfig(per="user")),
    "private per user and agent": AgentConfig(display_name="Coder", private=AgentPrivateConfig(per="user_agent")),
    "shared per user and agent": AgentConfig(display_name="Coder", worker_scope="user_agent"),
    "unscoped": AgentConfig(display_name="Coder"),
}


@pytest.mark.parametrize("agent", _AGENTS.values(), ids=_AGENTS.keys())
def test_a_dumped_target_loads_back_as_the_same_target_after_passing_through_json(
    tmp_path: Path,
    agent: AgentConfig,
) -> None:
    """Every field survives a JSON round trip, the identity's and a subagent turn's placement included."""
    target = replace(_target(tmp_path, agent), placement=DedicatedWorkerPlacement("c" * 32, "large"))

    stored = _through_json(target)
    loaded = load_worker_target(stored)

    # Equality leaves the placement out, so it is compared on its own.
    assert (loaded, loaded.placement) == (target, target.placement)
    assert stored["version"] == 2


def test_a_version_1_target_loads_without_a_placement(tmp_path: Path) -> None:
    """A target an earlier MindRoom stored loads with no placement, so it reaches the agent's normal worker as before."""
    stored = {key: value for key, value in _stored(tmp_path).items() if key != "placement"}

    loaded = load_worker_target({**stored, "version": 1})

    assert (loaded, loaded.placement) == (_target(tmp_path, _AGENTS["private per user and agent"]), None)


def test_a_legacy_two_key_placement_loads_without_sandbox(tmp_path: Path) -> None:
    """A v2026.11.690 placement dict with only subagent_id and resource_profile loads with sandbox=None."""
    stored = _placement(_stored(tmp_path), resource_profile="small")

    loaded = load_worker_target(stored)

    assert loaded.placement == DedicatedWorkerPlacement("c" * 32, "small", None)


@pytest.mark.parametrize(
    "sandbox",
    [
        WorkerSandboxConfig(mount_dir=None, mount_read_only=False),
        WorkerSandboxConfig(mount_dir="repo/app", mount_read_only=False),
        WorkerSandboxConfig(mount_dir="repo/app", mount_read_only=True),
    ],
    ids=["scratch", "mount-rw", "mount-ro"],
)
def test_a_sandboxed_placement_round_trips_through_json(tmp_path: Path, sandbox: WorkerSandboxConfig) -> None:
    """Sandboxed placement (scratch, mount RW, mount RO) survives dump/load without losing mount flags."""
    target = replace(
        _target(tmp_path, _AGENTS["private per user and agent"]),
        placement=DedicatedWorkerPlacement("c" * 32, "standard", sandbox),
    )

    loaded = load_worker_target(_through_json(target))

    assert (loaded, loaded.placement) == (target, target.placement)


def _through_json(target: ResolvedWorkerTarget) -> dict[str, Any]:
    return json.loads(json.dumps(dump_worker_target(target)))


def _stored(tmp_path: Path) -> dict[str, Any]:
    return _through_json(_target(tmp_path, _AGENTS["private per user and agent"]))


def _identity(stored: dict[str, Any], **changes: object) -> dict[str, Any]:
    identity = stored["execution_identity"]
    assert isinstance(identity, dict)
    return {**stored, "execution_identity": {**identity, **changes}}


def _placement(stored: dict[str, Any], **changes: object) -> dict[str, Any]:
    return {**stored, "placement": {"subagent_id": "c" * 32, "resource_profile": None, **changes}}


_MALFORMED: dict[str, Callable[[dict[str, Any]], object]] = {
    "not an object": lambda _: [],
    "a future version": lambda stored: {**stored, "version": 3},
    "true for the version": lambda stored: {**stored, "version": True},
    "a float for the version": lambda stored: {**stored, "version": 2.0},
    "a placement in version 1": lambda stored: {**stored, "version": 1},
    "no version": lambda stored: {key: value for key, value in stored.items() if key != "version"},
    "an unknown field": lambda stored: {**stored, "extra": None},
    "a missing field": lambda stored: {key: value for key, value in stored.items() if key != "worker_key"},
    "an unknown scope": lambda stored: {**stored, "worker_scope": "room"},
    "a number for a name": lambda stored: {**stored, "routing_agent_name": 1},
    "a string for the private agents": lambda stored: {**stored, "private_agent_names": "coder"},
    "a number among the private agents": lambda stored: {**stored, "private_agent_names": [1]},
    "a list among the private agents": lambda stored: {**stored, "private_agent_names": [["coder"]]},
    "an identity that is not an object": lambda stored: {**stored, "execution_identity": "alice"},
    "an unknown identity channel": lambda stored: _identity(stored, channel="email"),
    "an unknown identity field": lambda stored: _identity(stored, extra=None),
    "a placement that is not an object": lambda stored: {**stored, "placement": "c" * 32},
    "thread without a resolved root": lambda stored: _identity(
        {**stored, "placement": {"thread": True}},
        resolved_thread_id=None,
    ),
    "thread with a supplied key": lambda stored: {**stored, "placement": {"thread": True, "key": "another"}},
    "an unknown placement field": lambda stored: _placement(stored, extra=None),
    "a subagent ID that is not one": lambda stored: _placement(stored, subagent_id="C" * 32),
    "an unknown resource profile": lambda stored: _placement(stored, resource_profile="huge"),
    "a list for the resource profile": lambda stored: _placement(stored, resource_profile=["large"]),
    "a malformed sandbox object": lambda stored: _placement(stored, sandbox="yes"),
    "a sandbox with unknown field": lambda stored: _placement(
        stored,
        sandbox={"mount_dir": None, "mount_read_only": False, "extra": True},
    ),
    "a read-only sandbox without mount_dir": lambda stored: _placement(
        stored,
        sandbox={"mount_dir": None, "mount_read_only": True},
    ),
    "a sandbox with non-bool mount_read_only": lambda stored: _placement(
        stored,
        sandbox={"mount_dir": "repo", "mount_read_only": 1},
    ),
    # A worker key that is not the one its scope, agent, and identity resolve to, here another person's worker.
    "another person's worker key": lambda stored: {
        **stored,
        "worker_key": str(stored["worker_key"]).replace("@alice", "@mallory"),
    },
    "another person's identity": lambda stored: _identity(stored, requester_id="@mallory:localhost"),
    "another agent": lambda stored: {**stored, "routing_agent_name": "other"},
    "another agent's visibility": lambda stored: {**stored, "private_agent_names": ["coder", "other"]},
    "visible private agents without an agent": lambda stored: {
        **stored,
        "routing_agent_name": None,
        "execution_identity": None,
        "worker_key": None,
        "private_agent_names": [],
    },
}


@pytest.mark.parametrize("change", _MALFORMED.values(), ids=_MALFORMED.keys())
def test_a_target_that_is_malformed_or_names_another_worker_raises_value_error(
    tmp_path: Path,
    change: Callable[[dict[str, Any]], object],
) -> None:
    """Load refuses anything it does not know and any target whose worker its own fields do not resolve to."""
    with pytest.raises(ValueError, match="worker target"):
        load_worker_target(change(_stored(tmp_path)))


def test_a_target_with_no_identity_round_trips(tmp_path: Path) -> None:
    """A target without an identity, here an unscoped agent's, loads back as it was."""
    target = replace(_target(tmp_path, _AGENTS["unscoped"]), execution_identity=None, tenant_id=None, account_id=None)

    assert load_worker_target(_through_json(target)) == target
