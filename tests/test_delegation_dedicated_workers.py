"""Subagents that run their worker-routed tool calls in a dedicated worker of their own."""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from typing import TYPE_CHECKING, ClassVar
from unittest.mock import MagicMock

import pytest

from mindroom.ai_policy import (
    AIPolicyScope,
    _narrow_ai_policy_scope,
    agent_ai_policy_scope,
    allowed_tags,
    current_ai_policy_scope,
    team_ai_policy_scope,
)
from mindroom.config.agent import AgentConfig
from mindroom.config.ai_policy import AIPolicyConfig
from mindroom.constants import resolve_runtime_paths
from mindroom.custom_tools.delegate import DelegateTools
from mindroom.delegation.lifecycle import child_run_context, prepare_child_turn, start_child_turn
from mindroom.delegation.state import DelegationChild, DelegationExecutor
from mindroom.delegation.targets import resolve_fresh_target
from mindroom.delegation.workers import child_placement, dedicated_worker_refusal
from mindroom.tool_system.authoring import Toolkit
from mindroom.tool_system.runtime_context import current_execution_identity, tool_runtime_context
from mindroom.tool_system.worker_routing import ToolExecutionIdentity, agent_workspace_root_path
from mindroom.workers.placements import DedicatedWorkerPlacement, dedicated_worker_placement, placement_for_session
from mindroom.workers.runtime import idle_worker_cleanup_owner
from tests.access_schema_support import with_responder_access
from tests.agent_tool_helpers import toolkit_offers
from tests.delegation_helpers import (
    ScriptedAgents,
    _delegate_runtime_context,
    default_delegation_executor,
    direct_failure_text,
    inline_delegation_config,
    respond,
)
from tests.fakes.scripted_model import ScriptedModel, answer, calls, tool_call
from tests.identity_helpers import entity_ids
from tests.scripted_agent_helpers import registered_toolkit

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths

_REQUESTER = "@alice:example.org"
_KUBERNETES = {"MINDROOM_WORKER_BACKEND": "kubernetes", "MINDROOM_WORKER_CLEANUP_INTERVAL_SECONDS": "30"}
_DOCKER = {"MINDROOM_WORKER_BACKEND": "docker", "MINDROOM_WORKER_CLEANUP_INTERVAL_SECONDS": "30"}


@pytest.fixture
def no_idle_cleanup() -> None:
    """Run the requesting test as a runtime that cleans up no idle workers, as ``mindroom run --no-api`` does."""


@pytest.fixture(autouse=True)
def _idle_worker_cleanup(request: pytest.FixtureRequest) -> Iterator[None]:
    """Run every other test as a runtime whose API server cleans up idle workers."""
    if "no_idle_cleanup" in request.fixturenames:
        yield
        return
    with idle_worker_cleanup_owner():
        yield


def _paths(tmp_path: Path, env: dict[str, str]) -> RuntimePaths:
    return resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path, process_env=dict(env))


def _config(paths: RuntimePaths, *, allowed: bool = True) -> Config:
    config = with_responder_access(
        inline_delegation_config(
            {
                "leader": AgentConfig(
                    display_name="Leader",
                    delegate_to=["leader", "code"],
                    dedicated_subagent_workers=allowed,
                ),
                "code": AgentConfig(display_name="Code", tools=["placement_probe"], delegate_to=["code"]),
            },
            models={"default": {"provider": "openai", "id": "test-model"}},
        ),
        "code",
        users=[_REQUESTER],
    )
    entity_ids(config, paths)
    return config


def _identity(agent_name: str = "leader") -> ToolExecutionIdentity:
    return ToolExecutionIdentity("matrix", agent_name, _REQUESTER, "!room:example.org", "$thread", "$thread", "parent")


def _tools(
    config: Config,
    paths: RuntimePaths,
    *,
    delegation_executor: DelegationExecutor | None = None,
) -> DelegateTools:
    return DelegateTools(
        agent_name="leader",
        runtime_paths=paths,
        config=config,
        workspace_root=agent_workspace_root_path(paths.storage_root, "leader"),
        execution_identity=_identity(),
        delegation_executor=delegation_executor or default_delegation_executor(),
    )


def _child(
    config: Config,
    paths: RuntimePaths,
    caller: str = "leader",
    agent: str = "code",
    **worker: object,
) -> DelegationChild:
    return prepare_child_turn(
        caller,
        agent,
        "task",
        owner=_identity(caller),
        config=config,
        runtime_paths=paths,
        depth=0,
        budget_monitor=None,
        model=None,
        agent_mode="standard",
        previous=None,
        persona=None,
        **worker,  # type: ignore[arg-type]
    )


class PlacementProbeTools(Toolkit):
    """Record the worker placement the calling child's session has when the child calls ``probe``."""

    seen: ClassVar[list[DedicatedWorkerPlacement | None]] = []

    def __init__(self) -> None:
        super().__init__(name="placement_probe", tools=[self.probe])

    def probe(self) -> str:
        """Report where this call's worker tools run."""
        identity = current_execution_identity()
        type(self).seen.append(placement_for_session(identity.session_id if identity is not None else None))
        return "probed"


@pytest.mark.parametrize(
    ("env", "allowed", "offered"),
    [
        (_KUBERNETES, True, {"dedicated_worker", "resource_profile", "sandbox", "mount_dir", "mount_read_only"}),
        ({**_KUBERNETES, "MINDROOM_KUBERNETES_NAMED_WORKERS_MAX": "0"}, True, {"dedicated_worker", "resource_profile"}),
        (_DOCKER, True, {"dedicated_worker"}),
        (_KUBERNETES, False, set()),
        ({**_KUBERNETES, "MINDROOM_WORKER_CLEANUP_INTERVAL_SECONDS": "0"}, True, set()),
        ({}, True, set()),
    ],
    ids=["kubernetes", "kubernetes-sandbox-disabled", "docker", "not-allowed", "no-cleanup", "static-runner"],
)
def test_dedicated_options_are_offered_only_where_they_work(
    tmp_path: Path,
    env: dict[str, str],
    *,
    allowed: bool,
    offered: set[str],
) -> None:
    """The caller sees the worker/sandbox options only with its setting, backend, cleanup, and ephemeral cap."""
    paths = _paths(tmp_path, env)
    function = toolkit_offers(_tools(_config(paths, allowed=allowed), paths), "run_subagent")

    assert (
        set(function.parameters["properties"])
        & {"dedicated_worker", "resource_profile", "sandbox", "mount_dir", "mount_read_only"}
        == offered
    )
    assert "dedicated_worker" not in (function.description or "")


@pytest.mark.usefixtures("no_idle_cleanup")
def test_a_runtime_without_idle_cleanup_offers_no_dedicated_workers(tmp_path: Path) -> None:
    """Without a running cleanup loop dedicated workers would never be removed, so none are offered or placed."""
    paths = _paths(tmp_path, _KUBERNETES)
    config = _config(paths)
    child = _child(config, paths, dedicated_worker=True)

    assert "dedicated_worker" not in toolkit_offers(_tools(config, paths), "run_subagent").parameters["properties"]
    assert child_placement(child, config, paths) is None
    with idle_worker_cleanup_owner():
        assert "dedicated_worker" in toolkit_offers(_tools(config, paths), "run_subagent").parameters["properties"]
        assert child_placement(child, config, paths) == DedicatedWorkerPlacement(child.subagent_id)


@pytest.mark.parametrize(
    ("env", "allowed", "args", "refusal"),
    [
        (
            _KUBERNETES,
            False,
            {"dedicated_worker": True},
            "Cannot delegate: leader may not run subagents in dedicated workers.",
        ),
        (
            {},
            True,
            {"dedicated_worker": True},
            "Cannot delegate: dedicated workers need the docker or kubernetes worker backend and idle-worker "
            "cleanup, which the API server runs when MINDROOM_WORKER_CLEANUP_INTERVAL_SECONDS is above 0.",
        ),
        (
            _KUBERNETES,
            True,
            {"resource_profile": "large"},
            "Cannot delegate: resource_profile requires dedicated_worker=true.",
        ),
        (
            _DOCKER,
            True,
            {"dedicated_worker": True, "resource_profile": "large"},
            "Cannot delegate: resource_profile requires the kubernetes worker backend.",
        ),
        (
            _KUBERNETES,
            True,
            {"dedicated_worker": True, "resource_profile": "huge"},
            "Cannot delegate: resource_profile must be small, standard, or large.",
        ),
        (
            _KUBERNETES,
            True,
            {"dedicated_worker": "yes"},
            "Cannot delegate: dedicated_worker must be a boolean or null.",
        ),
    ],
    ids=["not-allowed", "no-backend", "profile-alone", "profile-on-docker", "unknown-profile", "not-a-boolean"],
)
def test_a_fresh_child_that_cannot_have_its_own_worker_is_refused(
    tmp_path: Path,
    env: dict[str, str],
    args: dict[str, object],
    refusal: str,
    *,
    allowed: bool,
) -> None:
    """Each reason a fresh child cannot get the worker it asked for is reported before it starts."""
    paths = _paths(tmp_path, env)

    result = resolve_fresh_target(
        {"agent_name": "code", "task": "task", **args},
        caller_name="leader",
        config=_config(paths, allowed=allowed),
        runtime_paths=paths,
        depth=0,
        workspace_root=lambda: agent_workspace_root_path(paths.storage_root, "leader"),
        cap=None,
    )

    assert result == refusal


def test_a_caller_a_reload_removed_is_refused(tmp_path: Path) -> None:
    """A caller the live config no longer has is refused instead of failing the call."""
    paths = _paths(tmp_path, _KUBERNETES)
    config = _config(paths)
    del config.agents["leader"]

    assert dedicated_worker_refusal("leader", config, paths, resource_profile=None) == (
        "Cannot delegate: leader may not run subagents in dedicated workers."
    )


def test_a_follow_up_keeps_the_title_its_child_started_with(tmp_path: Path) -> None:
    """The title the starting call named stays the sub-agent's across its turns, like its worker choice."""
    paths = _paths(tmp_path, _KUBERNETES)
    config = _config(paths)
    child = _child(config, paths, title="Measure cold start")

    follow_up = prepare_child_turn(
        "leader",
        "code",
        "again",
        owner=_identity(),
        config=config,
        runtime_paths=paths,
        depth=0,
        budget_monitor=None,
        model=None,
        agent_mode="standard",
        previous=child,
        persona=None,
    )

    assert (child.title, follow_up.title) == ("Measure cold start", "Measure cold start")


def test_a_dedicated_child_records_its_choice_and_its_follow_ups_keep_it(tmp_path: Path) -> None:
    """A follow-up keeps its child's worker and profile; a child's own children choose for themselves."""
    paths = _paths(tmp_path, _KUBERNETES)
    config = _config(paths)

    child = _child(config, paths, dedicated_worker=True, worker_resource_profile="large")
    follow_up = prepare_child_turn(
        "leader",
        "code",
        "again",
        owner=_identity(),
        config=config,
        runtime_paths=paths,
        depth=0,
        budget_monitor=None,
        model=None,
        agent_mode="standard",
        previous=child,
        persona=None,
    )
    grandchild = prepare_child_turn(
        "code",
        "code",
        "nested",
        owner=_identity("code"),
        config=config,
        runtime_paths=paths,
        depth=1,
        budget_monitor=None,
        model=None,
        agent_mode="standard",
        previous=None,
        persona=None,
    )

    assert (child.dedicated_worker, child.worker_resource_profile) == (True, "large")
    assert (follow_up.dedicated_worker, follow_up.worker_resource_profile) == (True, "large")
    assert follow_up.subagent_id == child.subagent_id
    assert child_placement(child, config, paths) == DedicatedWorkerPlacement(child.subagent_id, "large")
    # The grandchild's calls name its own session, so they stay on its normal worker inside the child's attempt too.
    with dedicated_worker_placement(child.session_id, child_placement(child, config, paths)):
        assert placement_for_session(grandchild.session_id) is None
        with dedicated_worker_placement(grandchild.session_id, child_placement(grandchild, config, paths)):
            assert placement_for_session(grandchild.session_id) is None


def test_a_child_whose_caller_lost_the_setting_runs_on_its_normal_worker(tmp_path: Path) -> None:
    """Each attempt rechecks its caller's setting and the backend, so later turns fall back to the normal worker."""
    paths = _paths(tmp_path, _KUBERNETES)
    child = _child(_config(paths), paths, dedicated_worker=True)

    assert child_placement(child, _config(paths, allowed=False), paths) is None
    assert child_placement(child, _config(paths), _paths(tmp_path / "static", {})) is None
    without_caller = _config(paths)
    del without_caller.agents["leader"]
    assert child_placement(child, without_caller, paths) is None


@pytest.mark.asyncio
async def test_an_attempt_follows_the_live_setting_not_its_responses_snapshot(tmp_path: Path) -> None:
    """A caller whose setting an operator turned off runs its child's next attempt on the normal worker."""
    paths = _paths(tmp_path, _KUBERNETES)
    snapshot, live = _config(paths), _config(paths, allowed=False)
    child = _child(snapshot, paths, dedicated_worker=True)
    await start_child_turn(
        child,
        parent_run_id="parent",
        config=snapshot,
        runtime_paths=paths,
        caller_execution_identity=_identity(),
    )
    runtime = replace(
        _delegate_runtime_context(snapshot, paths, execution_identity=_identity()),
        config_provider=lambda: live,
    )

    with tool_runtime_context(runtime):
        async with child_run_context(child, config=snapshot, runtime_paths=paths):
            assert placement_for_session(child.session_id) is None
        runtime = replace(runtime, config_provider=lambda: snapshot)
        with tool_runtime_context(runtime):
            async with child_run_context(child, config=snapshot, runtime_paths=paths):
                assert placement_for_session(child.session_id) == DedicatedWorkerPlacement(child.subagent_id)


@pytest.mark.asyncio
async def test_child_execution_uses_its_own_live_zone(tmp_path: Path) -> None:
    """Another agent's child, a grandchild too, runs under its own live zone, in a team too, within the instance policy."""
    paths = _paths(tmp_path, _KUBERNETES)
    snapshot, live = _config(paths), _config(paths)
    live.agents["leader"].allow_ai_tags = ["local"]
    live.agents["code"].allow_ai_tags = ["remote"]
    child = _child(snapshot, paths)
    copy = _child(snapshot, paths, agent="leader")
    grandchild = _child(snapshot, paths, caller="code", agent="leader")
    for started in (child, copy, grandchild):
        await start_child_turn(
            started,
            parent_run_id="parent",
            config=snapshot,
            runtime_paths=paths,
            caller_execution_identity=_identity(started.caller_agent_name),
        )
    runtime = replace(
        _delegate_runtime_context(snapshot, paths, execution_identity=_identity()),
        config_provider=lambda: live,
    )
    with tool_runtime_context(runtime), agent_ai_policy_scope(live, "leader"):
        async with child_run_context(child, config=snapshot, runtime_paths=paths):
            assert allowed_tags(None, "chat") == {"remote"}
            assert current_ai_policy_scope() == AIPolicyScope(frozenset({"remote"}), "agents.code", ("code",))
            async with child_run_context(grandchild, config=snapshot, runtime_paths=paths):
                assert allowed_tags(None, "chat") == {"local"}
            assert allowed_tags(None, "chat") == {"remote"}
        async with child_run_context(copy, config=snapshot, runtime_paths=paths):
            assert allowed_tags(None, "chat") == {"local"}
        with _narrow_ai_policy_scope(["remote"], label="outer delegation"):
            async with child_run_context(copy, config=snapshot, runtime_paths=paths):
                assert allowed_tags(None, "chat") == set()
        assert allowed_tags(None, "chat") == {"local"}
        with team_ai_policy_scope(live, ("leader", "code")):
            assert allowed_tags(None, "chat") == set()
            async with child_run_context(child, config=snapshot, runtime_paths=paths):
                assert allowed_tags(None, "chat") == {"remote"}
                assert allowed_tags(AIPolicyConfig(default=["local"]), "chat") == set()
        live.agents["code"].allow_ai_tags = "any"
        async with child_run_context(child, config=snapshot, runtime_paths=paths):
            assert allowed_tags(None, "chat") is None


def test_child_snapshot_without_worker_fields_runs_on_its_normal_worker(tmp_path: Path) -> None:
    """A child an earlier release stored reads as running on its normal worker."""
    paths = _paths(tmp_path, _KUBERNETES)
    config = _config(paths)
    stored = asdict(_child(config, paths, dedicated_worker=True, worker_resource_profile="small"))
    del stored["dedicated_worker"], stored["worker_resource_profile"]

    child = DelegationChild.from_dict(stored)

    assert (child.dedicated_worker, child.worker_resource_profile) == (False, None)
    assert child_placement(child, config, paths) is None


@pytest.mark.asyncio
async def test_a_direct_child_runs_placed_in_its_own_worker(tmp_path: Path) -> None:
    """The direct adapter forwards the choice and runs the child placed in its worker."""
    paths = _paths(tmp_path, _DOCKER)
    config = _config(paths)
    seen: list[DedicatedWorkerPlacement | None] = []

    async def run_child(child: DelegationChild, **_kwargs: object) -> str:
        seen.append(placement_for_session(child.session_id))
        return "done"

    executor = DelegationExecutor(run_child=run_child)
    with tool_runtime_context(_delegate_runtime_context(config, paths, execution_identity=_identity())):
        result = await _tools(config, paths, delegation_executor=executor).run_subagent(
            agent_name="code",
            task="Probe",
            dedicated_worker=True,
        )

    assert "Partial text (not a final answer):\ndone" in json.loads(direct_failure_text(result))["result"]
    [placement] = seen
    assert placement is not None
    assert placement.resource_profile is None


@pytest.mark.asyncio
async def test_a_background_child_records_its_choice(tmp_path: Path) -> None:
    """A managed background call forwards the choice into the child its job runs."""
    paths = _paths(tmp_path, _KUBERNETES)
    config = _config(paths)
    jobs: list[DelegationChild] = []

    def delegation_call_job(child: DelegationChild, **_kwargs: object) -> MagicMock:
        jobs.append(child)
        return MagicMock()

    executor = replace(default_delegation_executor(), build_job=delegation_call_job)
    with tool_runtime_context(_delegate_runtime_context(config, paths, execution_identity=_identity())):
        await _tools(config, paths, delegation_executor=executor).managed_job(
            "run_subagent",
            {"agent_name": "code", "task": "Probe", "dedicated_worker": True, "resource_profile": "small"},
            job_id="job-1",
            runtime=MagicMock(),
        )

    [child] = jobs
    assert (child.dedicated_worker, child.worker_resource_profile) == (True, "small")


@pytest.mark.asyncio
async def test_an_inline_child_calls_its_tools_placed_in_its_own_worker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The tools of a child started with dedicated_worker run placed in that child's worker, and only during its run."""
    paths = _paths(tmp_path, _KUBERNETES)
    config = _config(paths)
    PlacementProbeTools.seen.clear()
    leader = ScriptedModel(
        [
            calls(
                tool_call(
                    "run_subagent",
                    "delegate-0",
                    agent_name="code",
                    task="Probe",
                    dedicated_worker=True,
                    resource_profile="large",
                ),
            ),
            answer("Parent done"),
        ],
    )
    code = ScriptedModel([calls(tool_call("probe", "probe-0")), answer("Probed")])
    ScriptedAgents({"leader": leader, "code": code}).install(monkeypatch)

    with registered_toolkit("placement_probe", PlacementProbeTools):
        await respond("leader", "delegate", config=config, runtime_paths=paths, identity=_identity(), run_id="parent")

    [handle] = (paths.storage_root / "subagent_sessions").glob("*.json")
    child = DelegationChild.from_dict(json.loads(handle.read_text())["child"])
    assert (child.dedicated_worker, child.worker_resource_profile) == (True, "large")
    assert PlacementProbeTools.seen == [DedicatedWorkerPlacement(child.subagent_id, "large")]
    assert placement_for_session(child.session_id) is None
