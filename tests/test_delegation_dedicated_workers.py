"""Subagents that run their worker-routed tool calls in a dedicated worker of their own."""

from __future__ import annotations

import json
import os
import shutil
import sys
from dataclasses import asdict, replace
from pathlib import Path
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
from mindroom.config.approval import ApprovalRuleConfig
from mindroom.config.models import ModelConfig
from mindroom.constants import resolve_runtime_paths, subagent_sessions_dir
from mindroom.custom_tools.delegate import DelegateTools
from mindroom.delegation.lifecycle import child_run_context, prepare_child_turn, start_child_turn
from mindroom.delegation.state import DelegationChild, DelegationExecutor
from mindroom.delegation.targets import resolve_fresh_target
from mindroom.delegation.workers import child_placement, dedicated_worker_refusal
from mindroom.hooks.decorators import hook
from mindroom.hooks.registry import HookRegistry
from mindroom.hooks.types import EVENT_DELEGATION_BEFORE_DISPATCH, EVENT_TOOL_BEFORE_CALL, EVENT_TURN_BEFORE_REQUEST
from mindroom.llm.errors import AuthenticationFailed
from mindroom.providers import registry
from mindroom.shell.local_sandbox import LocalSandboxError, _probe_local_sandbox
from mindroom.tool_system.authoring import Toolkit
from mindroom.tool_system.runtime_context import current_execution_identity, tool_runtime_context
from mindroom.tool_system.worker_routing import ToolExecutionIdentity, agent_workspace_root_path
from mindroom.workers.models import WorkerSandboxConfig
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
    offered_tools,
    respond,
    subagent_id_from_result,
    system_prompts,
)
from tests.fakes.scripted_model import Await, ScriptedModel, answer, calls, tool_call
from tests.identity_helpers import entity_ids
from tests.scripted_agent_helpers import registered_toolkit
from tests.support.plugins import publish_hook_plugin
from tests.test_tool_hooks import _plugin

if TYPE_CHECKING:
    from collections.abc import Iterator

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.hooks.context import (
        BeforeRequestContext,
        DelegationBeforeDispatchContext,
        RequestMessage,
        ToolBeforeCallContext,
    )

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


def _local_config(paths: RuntimePaths) -> Config:
    config = _config(paths, allowed=False)
    config.agents["leader"].tools = ["shell", "filesystem", "delegate"]
    config.agents["leader"].file_access = "unrestricted"
    config.agents["leader"].worker_tools = []
    config.defaults.allow_shell_without_worker = True
    return config


@pytest.mark.parametrize("backend", ["docker", "kubernetes"])
def test_local_directory_sandbox_options(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str) -> None:
    """A Docker primary with a local shell offers directory options, never a Kubernetes worker's network flag."""
    monkeypatch.setattr("mindroom.delegation.workers.sys.platform", "linux")
    monkeypatch.setattr("mindroom.delegation.workers.shutil.which", lambda _: "/bin/bwrap")
    paths = _paths(tmp_path, {"MINDROOM_WORKER_BACKEND": backend})
    fn = toolkit_offers(_tools(_local_config(paths), paths), "run_subagent")
    options = {"mount_dir", "mount_read_only", "network", "dedicated_worker", "sandbox", "resource_profile"}
    assert options & fn.parameters["properties"].keys() == (
        {"mount_dir", "mount_read_only", "network"} if backend == "docker" else set()
    )
    assert ("network" in fn.strict_boolean_arguments) is (backend == "docker")
    if backend == "kubernetes":
        sandbox = WorkerSandboxConfig("project", True)
        assert sandbox.to_stored_dict() == {"mount_dir": "project", "mount_read_only": True}
        assert WorkerSandboxConfig.from_stored_dict(sandbox.to_stored_dict()) == sandbox


@pytest.mark.asyncio
@pytest.mark.parametrize("mount_dir", ["none", "null", None], ids=["none-string", "null-string", "json-null"])
async def test_local_directory_mount_names_are_literal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mount_dir: str | None,
) -> None:
    """Only JSON null, not a directory named none or null, selects an ordinary child."""
    monkeypatch.setattr("mindroom.delegation.workers.sys.platform", "linux")
    real_which = shutil.which
    monkeypatch.setattr(shutil, "which", lambda name: "/bin/bwrap" if name == "bwrap" else real_which(name))
    paths = _paths(tmp_path, _DOCKER)
    config = _local_config(paths)
    workspace = agent_workspace_root_path(paths.storage_root, "leader")
    for name in ("none", "null"):
        (workspace / name).mkdir(parents=True)
    parent = ScriptedModel(
        [
            calls(
                tool_call("run_subagent", "delegate", task="Check", mount_dir=mount_dir, mount_read_only=False),
            ),
            answer("Done"),
        ],
    )
    child = ScriptedModel([answer("Child finished")])
    identity = _identity()
    ScriptedAgents({"leader": child}, by_session={identity.session_id: parent}).install(monkeypatch)

    await respond("leader", "Delegate", config=config, runtime_paths=paths, identity=identity)

    [record] = subagent_sessions_dir(paths).glob("*.json")
    stored = json.loads(record.read_text())["child"]["worker_sandbox"]
    if mount_dir is None:
        assert stored is None
    else:
        assert stored == {"mount_dir": str(workspace / mount_dir), "mount_read_only": False, "network": True}
        assert offered_tools(child) == [["run_shell_command"]]


@pytest.mark.asyncio
async def test_local_directory_self_copy_respects_model_and_dispatch_policy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A local self-copy checks both model fences and dispatch policy, including on provider failover."""
    monkeypatch.setattr("mindroom.delegation.workers.sys.platform", "linux")
    real_which = shutil.which
    monkeypatch.setattr(shutil, "which", lambda name: "/bin/bwrap" if name == "bwrap" else real_which(name))
    paths = _paths(tmp_path, _DOCKER)
    config = _local_config(paths)
    for alias in ("agent-only", "delegation-only", "fallback"):
        config.models[alias] = ModelConfig(provider="openai", id=alias)
    config.models["default"].fallbacks = ["fallback"]
    leader = config.agents["leader"]
    leader.allowed_models = ["default", "agent-only", "fallback"]
    leader.allowed_subagent_models = ["default", "delegation-only", "fallback"]
    (agent_workspace_root_path(paths.storage_root, "leader") / "project").mkdir(parents=True)

    async def unavailable() -> None:
        message = "Primary model unavailable"
        raise AuthenticationFailed(message, provider="openai", retry_after_seconds=120)

    primary = ScriptedModel([[Await(unavailable)]])
    fallback = ScriptedModel([])
    providers = {config.models["default"].id: primary, config.models["fallback"].id: fallback}
    monkeypatch.setattr(registry, "_build_adapter", lambda model, *_args, **_kwargs: providers[model.id])
    seen: list[tuple[str | None, str | None]] = []

    @hook(EVENT_DELEGATION_BEFORE_DISPATCH)
    async def deny_fallback(context: DelegationBeforeDispatchContext) -> None:
        seen.append((context.requested_model, context.resolved_model))
        if context.resolved_model == "fallback":
            context.deny("Fallback cannot receive this task.")

    view = publish_hook_plugin(config, paths, "local-directory-policy", [deny_fallback])
    context = _delegate_runtime_context(config, paths, execution_identity=_identity(), hook_registry=view.hooks)
    with tool_runtime_context(context):
        tools = _tools(config, paths)
        agent_only = await tools.run_subagent("Check files", model="agent-only", mount_dir="project", network=False)
        assert "model is not allowed" in direct_failure_text(agent_only)
        delegation_only = await tools.run_subagent(
            "Check files",
            model="delegation-only",
            mount_dir="project",
            network=False,
        )
        assert "Model `delegation-only` is not allowed" in direct_failure_text(delegation_only)
        denied = await tools.run_subagent("Check files", model="fallback", mount_dir="project", network=False)
        assert "Fallback cannot receive this task." in direct_failure_text(denied)
        assert not list(subagent_sessions_dir(paths).glob("*.json"))
        unavailable_primary = await tools.run_subagent("Check files", mount_dir="project", network=False)
        assert "Primary model unavailable" in direct_failure_text(unavailable_primary)
    assert seen == [("fallback", "fallback"), ("default", "default"), ("default", "fallback")]
    assert offered_tools(primary) == [["run_shell_command"]]
    assert not fallback.requests


@pytest.mark.asyncio
@pytest.mark.skipif(sys.platform != "linux", reason="directory sandboxes use bubblewrap")
async def test_local_directory_subagent_rechecks_live_policy_before_each_command(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An already-offered shell must not start after policy changes during the model request."""
    try:
        _probe_local_sandbox()
    except LocalSandboxError as exc:
        if os.environ.get("MINDROOM_TEST_REQUIRE_LOCAL_SANDBOX") == "1":
            pytest.fail(str(exc))
        pytest.skip(str(exc))
    paths = _paths(tmp_path / "runtime", _DOCKER)
    config = _local_config(paths)
    live = config
    project = tmp_path / "project"
    project.mkdir()

    async def require_approval() -> None:
        nonlocal live
        live = config.model_copy(deep=True)
        live.tool_approval.rules.append(ApprovalRuleConfig(match="run_shell_command", action="require_approval"))

    command = [str(Path(sys.executable).resolve()), "-c", "from pathlib import Path; Path('started').touch()"]
    model = ScriptedModel(
        [[Await(require_approval), *calls(tool_call("run_shell_command", "write", args=command))], answer("Finished")],
    )
    ScriptedAgents({"leader": model, "default": model}).install(monkeypatch)
    context = _delegate_runtime_context(config, paths, execution_identity=_identity())
    with tool_runtime_context(replace(context, config_provider=lambda: live)):
        result = await _tools(config, paths).run_subagent("Write a marker", mount_dir=str(project), network=False)
        subagent_id_from_result(result)
    assert not (project / "started").exists()
    [refusal] = [message for message in model.requests[1].messages if message.tool_call_id == "write"]
    assert refusal.content == "Local directory sandbox shell access was revoked."


@pytest.mark.asyncio
@pytest.mark.skipif(sys.platform != "linux", reason="directory sandboxes use bubblewrap")
async def test_local_directory_subagent_continues_from_disk(  # noqa: PLR0915 - one run exercises the stored lifecycle
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise the actual child response, shell-only tool surface, and persisted mount through the delegate API."""
    try:
        _probe_local_sandbox()
    except LocalSandboxError as exc:
        if os.environ.get("MINDROOM_TEST_REQUIRE_LOCAL_SANDBOX") == "1":
            pytest.fail(str(exc))
        pytest.skip(str(exc))
    paths = _paths(
        tmp_path / "runtime",
        {
            **_DOCKER,
            "PATH": os.defpath + ":" + str(Path(shutil.which("bash") or "/bin/bash").parent),
            "PARENT_SECRET": "synthetic",
        },
    )
    config = _local_config(paths)
    workspace = agent_workspace_root_path(paths.storage_root, "leader")
    project = workspace / "project"
    project.mkdir(parents=True)
    model = ScriptedModel(
        [
            calls(tool_call("run_shell_command", "write", args='test -z "${PARENT_SECRET+x}" && printf result > done')),
            answer("First pass"),
            calls(tool_call("run_shell_command", "read", args=["cat", "done"])),
            answer("Follow-up pass"),
            answer("Ordinary child"),
            answer("Online child"),
        ],
    )
    ScriptedAgents({"leader": model, "default": model}).install(monkeypatch)
    seen_tools = []
    seen_requests = []

    @hook(EVENT_TOOL_BEFORE_CALL)
    async def before(context: ToolBeforeCallContext) -> None:
        seen_tools.append(context.tool_name)
        if context.tool_name == "run_shell_command":
            context.decline("The parent hook must not run inside the child.")

    @hook(EVENT_TURN_BEFORE_REQUEST)
    async def before_request(context: BeforeRequestContext) -> list[RequestMessage]:
        seen_requests.append((context.session_id, context.requester_id))
        return list(context.messages)

    registry = HookRegistry.from_plugins([_plugin("parent-policy", [before, before_request])])
    with tool_runtime_context(
        _delegate_runtime_context(config, paths, execution_identity=_identity(), hook_registry=registry),
    ):
        tools = _tools(config, paths)
        result = await tools.run_subagent(
            "Write a file",
            title="Write a file",
            mount_dir="project",
            network=False,
            minimal=True,
            system_prompt="Keep it short.",
        )
        subagent_id = subagent_id_from_result(result)
        assert (project / "done").read_text() == "result"
        stored = json.loads((subagent_sessions_dir(paths) / f"{subagent_id}.json").read_text())["child"]
        assert stored["worker_sandbox"] == {"mount_dir": str(project), "mount_read_only": False, "network": False}
        assert not stored["dedicated_worker"]
        assert stored["agent_mode"] == "standard"
        assert stored["worker_resource_profile"] is None
        tools = _tools(config, paths)
        follow_up = await tools.continue_subagent(subagent_id, "Read it")
        assert subagent_id_from_result(follow_up) == subagent_id
        fork = await tools.run_subagent("Fork it", fork_of=subagent_id)
        assert "Cannot fork a local directory sandbox" in direct_failure_text(fork)
        ordinary = subagent_id_from_result(await tools.run_subagent("Ordinary child"))
        ordinary_session = json.loads((subagent_sessions_dir(paths) / f"{ordinary}.json").read_text())["child"][
            "session_id"
        ]
        fork = await tools.run_subagent("Fork it", fork_of=ordinary, mount_dir="project")
        assert "Cannot fork into a local directory sandbox" in direct_failure_text(fork)
        online = subagent_id_from_result(await tools.run_subagent("Online child", mount_dir="project"))
        stored = json.loads((subagent_sessions_dir(paths) / f"{online}.json").read_text())["child"]
        assert stored["worker_sandbox"]["network"] is True
        config.agents["leader"].file_access = "workspace"
        refused = await tools.continue_subagent(subagent_id, "No longer eligible")
        assert "requires unrestricted self-copy shell access" in direct_failure_text(refused)
        refused = await tools.run_subagent("No longer eligible", mount_dir="missing-dir", network=False)
        assert "requires unrestricted self-copy shell access" in direct_failure_text(refused)
        config.agents["leader"].file_access = "unrestricted"
        missing = await tools.run_subagent("No mount", mount_read_only=True)
        assert "require mount_dir" in direct_failure_text(missing)
        project.rename(tmp_path / "moved")
        assert "local directory sandbox" in direct_failure_text(await tools.continue_subagent(subagent_id, "Again"))
    assert offered_tools(model)[:4] == [["run_shell_command"]] * 4
    assert offered_tools(model)[-1] == ["run_shell_command"]
    assert "Keep it short." in system_prompts(model)[0]
    assert "Internet is disabled" in system_prompts(model)[0]
    assert "Public internet via the HTTP/HTTPS proxy" in system_prompts(model)[-1]
    assert "run_shell_command" not in seen_tools
    assert seen_requests == [(ordinary_session, _REQUESTER)]
