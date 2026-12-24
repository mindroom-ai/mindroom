"""Callers can run a subagent in token-efficient minimal mode."""

from __future__ import annotations

import asyncio
import json
import os
import re
from dataclasses import dataclass, replace
from itertools import pairwise
from types import SimpleNamespace
from typing import TYPE_CHECKING
from uuid import uuid4

import pytest
from pydantic import TypeAdapter

from mindroom import ai
from mindroom.agent_cli.protocol import ToolCallOperation, ToolListOperation
from mindroom.agent_cli.session import CONFIG_RELOAD_CALL, RELOAD_STOPPED, TurnToolRegistry
from mindroom.budgets.monitor import BudgetMonitor
from mindroom.config.agent import AgentConfig
from mindroom.config.approval import ApprovalRuleConfig, ToolApprovalConfig
from mindroom.config.knowledge import RerankerConfig
from mindroom.config.main import Config
from mindroom.config.models import DefaultsConfig, ModelConfig
from mindroom.constants import MAX_DELEGATION_DEPTH, resolve_runtime_paths
from mindroom.custom_tools.delegate import DelegateTools
from mindroom.delegation.direct import run_direct_child_turn
from mindroom.delegation.execution import delegation_call_job
from mindroom.delegation.legacy_snapshots import migrate_subagent_sessions
from mindroom.delegation.lifecycle import prepare_child_turn, reload_stopped_child_result
from mindroom.delegation.recovery import settled_subagent
from mindroom.delegation.state import SubagentPersona
from mindroom.llm.events import ReportedCall
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.response_turn import ResponseTurnContext
from mindroom.runtime_state import clear_api_server_address, set_api_server_address
from mindroom.tool_jobs.results import read_result_payload
from mindroom.tool_jobs.runtime import JobSpec
from mindroom.tool_system.agent_tool_calls import PreparedAgentToolCatalog
from mindroom.tool_system.runtime_context import get_call_progress_sink, note_call_refusal, tool_runtime_context
from mindroom.tool_system.toolkits import toolkit_function
from mindroom.tool_system.worker_routing import agent_workspace_root_path
from mindroom.workers.runtime import idle_worker_cleanup_owner
from tests.delegation_helpers import (
    ScriptedAgents,
    _delegate_runtime_context,
    default_delegation_executor,
    direct_failure_text,
)
from tests.fakes.scripted_model import Await, ScriptedModel, answer, calls, tool_call
from tests.identity_helpers import entity_ids
from tests.minimal_agent_fixtures import (  # noqa: F401 - agent_cli_api is a pytest fixture
    agent_cli_api,
    cli_window,
    install_scripted_shell,
    offered_tools,
    settled_receipt,
    shell_cli_owner,
)
from tests.test_delegation_direct_audit import _identity
from tests.test_mode_commands import _CLI_DEPLOYMENT_ENV
from tests.tool_job_helpers import JOB_TEST_TIMEOUT, admit_delegation_spec, tool_job_runtime, wait_for_status

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from pathlib import Path

    from mindroom.agent_cli.turn import LiveTurnTools
    from mindroom.agent_modes import AgentMode
    from mindroom.constants import RuntimePaths
    from mindroom.delegation.state import DelegationChild
    from mindroom.tool_system.runtime_context import ToolRuntimeContext
    from mindroom.tool_system.tool_access import ToolKey
    from mindroom.tool_system.tool_function import ToolFunction
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

_LONG_ROLE = "optional long role " * 200


def _config(*, helper_tools: list[str], approval: ToolApprovalConfig | None = None) -> Config:
    return Config(
        agents={
            "leader": AgentConfig(display_name="Leader", delegate_to=["helper", "plain"]),
            "helper": AgentConfig(display_name="Helper", role=_LONG_ROLE, tools=helper_tools, memory_backend="file"),
            "plain": AgentConfig(display_name="Plain"),
        },
        models={"default": ModelConfig(provider="openai", id="gpt-6-astra")},
        defaults=DefaultsConfig(tools=[]),
        memory={"backend": "none"},
        **({"tool_approval": approval} if approval is not None else {}),
    )


def _paths(tmp_path: Path, env: dict[str, str]) -> RuntimePaths:
    return resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path, process_env=env)


def _workspace(tmp_path: Path, agent_name: str) -> Path:
    """Return the workspace of a shared agent stored under ``tmp_path``."""
    return agent_workspace_root_path(tmp_path, agent_name)


def _live_context(config: Config, paths: RuntimePaths) -> ToolRuntimeContext:
    """Bind the managed Matrix response owner a minimal child's CLI requires."""
    context = _delegate_runtime_context(config, paths, execution_identity=_identity())
    return replace(
        context,
        # The parent's reply target stays on the child's runtime for its Matrix tools.
        target=replace(context.target, reply_to_event_id="$parent-reply"),
        orchestrator=SimpleNamespace(
            config=config,
            agent_cli_registry=TurnToolRegistry(),
            budgets=BudgetMonitor(runtime_paths=paths, config_provider=lambda: config),
        ),
        membership_turn_id="$turn",
        correlation_id="correlation",
    )


def _leader_turn(identity: ToolExecutionIdentity, *, agent_mode: AgentMode = "standard") -> ResponseTurnContext:
    return ResponseTurnContext(
        agent_mode=agent_mode,
        entity_label="leader",
        session_id=identity.session_id,
        run_id=None,
        correlation_id="correlation",
        reply_to_event_id="$parent-reply",
        room_id=identity.room_id,
        thread_id=identity.resolved_thread_id,
        requester_id=identity.requester_id,
        matrix_run_metadata=None,
    )


async def _delegate(
    toolkit: DelegateTools,
    config: Config,
    paths: RuntimePaths,
    tool_name: str,
    *,
    leader: ScriptedModel | None,
    **arguments: object,
) -> str:
    """Call a delegate function directly, or, given the ``leader``'s model, through its reply and the native driver.

    The native call's result is what the leader's next request answers the call with.
    """
    if leader is None:
        result = await toolkit.functions[tool_name](**arguments)
        return result if isinstance(result, str) else direct_failure_text(result)
    call_id = f"{tool_name}-call-{len(leader.requests)}"
    leader.turns.extend([calls(tool_call(tool_name, call_id, **arguments)), answer("Parent done")])
    result = await ai.ai_response(
        replace(
            _leader_turn(_identity()),
            prompt="Delegate",
            execution_identity=_identity(),
            supports_native_tool_approval=True,
        ),
        paths,
        config,
    )
    assert "Parent done" in result.text
    return next(
        message.get_content_string()
        for message in leader.requests[-1].messages
        if message.role == "tool" and message.tool_call_id == call_id
    )


def _run_subagent(toolkit: DelegateTools) -> ToolFunction:
    """Return ``run_subagent`` as an agent offered ``toolkit`` is offered it."""
    function = toolkit_function(toolkit, "run_subagent")
    assert function is not None
    return function


def test_authoring_guidance_mentions_minimal_only_when_offered(tmp_path: Path) -> None:
    """A caller authoring its own copies is told minimal=true overrides a profile only when it can pass minimal."""
    config = _config(helper_tools=["shell"])
    config.agents["helper"].delegate_to = ["helper"]

    def guidance() -> str:
        toolkit = DelegateTools("helper", _paths(tmp_path, {}), config, _workspace(tmp_path, "helper"))
        return _run_subagent(toolkit).parameters["properties"]["profile"]["description"]

    # A local shell calls back through the running API, which this test starts only below.
    assert "Explicit model overrides." in guidance()
    set_api_server_address("0.0.0.0", 8765)  # noqa: S104 - the default bind address
    try:
        assert "Explicit model or minimal=true overrides." in guidance()
    finally:
        clear_api_server_address()


def test_minimal_option_is_advertised_only_for_capable_subagents(tmp_path: Path) -> None:
    """The description recommends minimal mode, and the schema offers it, only where a subagent can run it."""
    config = _config(helper_tools=["shell"])

    def offered(toolkit: DelegateTools) -> bool:
        function = _run_subagent(toolkit)
        assert "short prompt" not in (function.description or "")
        return "minimal" in function.parameters["properties"]

    # A local shell calls back through the running API, which this test starts only below.
    unready = DelegateTools("leader", _paths(tmp_path, {}), config, _workspace(tmp_path, "leader"))
    assert not offered(unready)
    set_api_server_address("0.0.0.0", 8765)  # noqa: S104 - the default bind address
    try:
        ready = DelegateTools(
            "leader",
            _paths(tmp_path, _CLI_DEPLOYMENT_ENV),
            config,
            _workspace(tmp_path, "leader"),
        )
        description = _run_subagent(ready).parameters["properties"]["minimal"]["description"]
        assert description.startswith("Supported targets: helper: short prompt + one Bash tool")
        assert description.endswith("Use standard mode for approvals or full role/docs.")
        # Hiding the option must not change the schema other callers receive.
        assert offered(ready)
        # A local shell needs only the running API.
        assert offered(
            DelegateTools("leader", _paths(tmp_path, {}), config, _workspace(tmp_path, "leader")),
        )

        openai_caller = replace(_identity(), channel="openai_compat")
        detached = DelegateTools(
            "leader",
            _paths(tmp_path, _CLI_DEPLOYMENT_ENV),
            config,
            _workspace(tmp_path, "leader"),
            execution_identity=openai_caller,
        )
        assert not offered(detached)

        gated = _config(
            helper_tools=["shell"],
            approval=ToolApprovalConfig(
                rules=[ApprovalRuleConfig(match="run_shell_command", action="require_approval")],
            ),
        )
        gated_tools = DelegateTools(
            "leader",
            _paths(tmp_path, _CLI_DEPLOYMENT_ENV),
            gated,
            _workspace(tmp_path, "leader"),
        )
        assert not offered(gated_tools)
    finally:
        clear_api_server_address()


def test_sandbox_only_minimal_guidance_does_not_override_profile(tmp_path: Path) -> None:
    """A Matrix sandbox offers Bash-only minimal mode even when standard children cannot run it."""
    config = _config(helper_tools=[])
    leader = config.agents["leader"]
    leader.delegate_to.append("leader")
    leader.dedicated_subagent_workers = True
    paths = _paths(
        tmp_path,
        {
            **_CLI_DEPLOYMENT_ENV,
            "MINDROOM_WORKER_BACKEND": "kubernetes",
            "MINDROOM_WORKER_CLEANUP_INTERVAL_SECONDS": "30",
        },
    )
    with idle_worker_cleanup_owner():
        toolkit = DelegateTools("leader", paths, config, _workspace(tmp_path, "leader"), execution_identity=_identity())
        properties = _run_subagent(toolkit).parameters["properties"]
    assert properties["minimal"]["description"] == "With sandbox=true: Bash-only sandbox."
    assert properties["profile"]["description"].endswith("Explicit model overrides.")


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api")
@pytest.mark.parametrize("native", [False, True], ids=["direct", "native"])
@pytest.mark.parametrize(
    ("target", "approval"),
    [
        ("plain", None),
        (
            "helper",
            ToolApprovalConfig(rules=[ApprovalRuleConfig(match="run_shell_command", action="require_approval")]),
        ),
    ],
)
async def test_ineligible_minimal_child_fails_with_a_standard_subagent_hint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    target: str,
    approval: ToolApprovalConfig | None,
    native: bool,
) -> None:
    """A child without usable shell commands fails before any Bash and tells the caller how to recover."""
    config = _config(helper_tools=["shell"], approval=approval)
    paths = _paths(tmp_path, _CLI_DEPLOYMENT_ENV)
    entity_ids(config, paths)
    toolkit = DelegateTools(
        "leader",
        paths,
        config,
        _workspace(tmp_path, "leader"),
        execution_identity=_identity(),
        delegation_executor=default_delegation_executor(),
    )
    leader = ScriptedModel([])
    ScriptedAgents({"leader": leader, "helper": ScriptedModel([]), "plain": ScriptedModel([])}).install(monkeypatch)

    with tool_runtime_context(_live_context(config, paths)):
        result = await _delegate(
            toolkit,
            config,
            paths,
            "run_subagent",
            leader=leader if native else None,
            task="Report",
            agent_name=target,
            minimal=True,
        )

    assert "`run_shell_command` shell permission" in result, result
    assert "Start a new subagent without minimal." in result


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api")
@pytest.mark.parametrize("native", [False, True], ids=["direct", "native"])
async def test_minimal_subagent_requests_only_bash_and_follow_ups_keep_its_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    native: bool,
) -> None:
    """A minimal child sees one Bash tool and a short prompt, never gated tools; its follow-up stays minimal."""
    config = _config(
        helper_tools=["shell", "calculator", "sleep"],
        approval=ToolApprovalConfig(rules=[ApprovalRuleConfig(match="sleep", action="require_approval")]),
    )
    paths = _paths(tmp_path, _CLI_DEPLOYMENT_ENV)
    entity_ids(config, paths)
    identity = _identity()
    live = _live_context(config, paths)
    listings: list[set[str]] = []

    async def run_shell_command(args: str, kill_after: int = 120, tail: int = 100) -> str:  # noqa: ARG001
        assert args == "mindroom-agent tools list"
        listing = await shell_cli_owner(live.orchestrator.agent_cli_registry).operation(
            window=cli_window(),
            operation=ToolListOperation(operation="tools.list"),
        )
        listings.append({item["function"] for item in listing["items"]})
        return str(listing)

    child = ScriptedModel(
        [
            calls(tool_call("bash", "bash-0", command="mindroom-agent tools list")),
            answer("Child answer 0"),
            calls(tool_call("bash", "bash-1", command="mindroom-agent tools list")),
            answer("Child answer 1"),
        ],
    )
    leader = ScriptedModel([])
    install_scripted_shell(monkeypatch, run_shell_command)
    ScriptedAgents({"leader": leader, "helper": child}).install(monkeypatch)
    toolkit = DelegateTools(
        "leader",
        paths,
        config,
        _workspace(tmp_path, "leader"),
        execution_identity=identity,
        delegation_executor=default_delegation_executor(),
    )

    with tool_runtime_context(live):
        result = await _delegate(
            toolkit,
            config,
            paths,
            "run_subagent",
            leader=leader if native else None,
            task="Report",
            agent_name="helper",
            minimal=True,
        )
        assert "Child answer 0" in result, result

        handles = list((paths.storage_root / "subagent_sessions").glob("*.json"))
        assert len(handles) == 1
        saved = json.loads(handles[0].read_text())["child"]
        assert saved["agent_mode"] == "minimal"
        follow_up = await _delegate(
            toolkit,
            config,
            paths,
            "continue_subagent",
            leader=leader if native else None,
            subagent_id=saved["subagent_id"],
            message="More detail",
        )
        assert "Child answer 1" in follow_up, follow_up

    assert len(child.requests) == 4
    for request in child.requests:
        assert offered_tools(request) == ["bash"]
        system = request.messages[0].get_content_string()
        assert request.messages[0].role == "system"
        assert "optional long role" not in system
        assert "mindroom-agent" in system
    assert len(listings) == 2
    # Native callers support approval, but a minimal child must never pause for it.
    assert all("calculate" in names and "sleep" not in names for names in listings), listings


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api")
@pytest.mark.parametrize(
    ("caller", "bash_runs"),
    [("direct", True), ("native", True), ("approval_overlay", True), ("stale_approval_overlay", False)],
)
async def test_a_minimal_subagent_started_after_a_reload_runs_its_bash(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caller: str,
    bash_runs: bool,
) -> None:
    """A reload after the caller's turn began leaves a fresh minimal child its Bash, not the caller's stale snapshot.

    A pre-approval overlay is not part of the config a reload is checked against, but
    its base is: an overlay built before a reload leaves a child whose tools that reload revokes.
    """
    config = _config(helper_tools=["shell"])
    snapshot = config.model_copy(deep=True)
    _add_reranker(snapshot)
    paths = _paths(tmp_path, _CLI_DEPLOYMENT_ENV)
    entity_ids(config, paths)
    identity = _identity()
    # The caller's turn holds the config it started with; the reloaded one is current.
    live = replace(_live_context(snapshot, paths), config_provider=lambda: config)
    listings: list[str] = []

    async def run_shell_command(args: str, kill_after: int = 120, tail: int = 100) -> str:  # noqa: ARG001
        assert args == "mindroom-agent tools list"
        listing = await shell_cli_owner(live.orchestrator.agent_cli_registry).operation(
            window=cli_window(),
            operation=ToolListOperation(operation="tools.list"),
        )
        listings.append(str(listing))
        return str(listing)

    child = ScriptedModel(
        [calls(tool_call("bash", "bash-0", command="mindroom-agent tools list")), answer("Child answer")],
    )
    leader = ScriptedModel([])
    install_scripted_shell(monkeypatch, run_shell_command)
    ScriptedAgents({"leader": leader, "helper": child}).install(monkeypatch)
    toolkit = DelegateTools(
        "leader",
        paths,
        snapshot,
        _workspace(tmp_path, "leader"),
        execution_identity=identity,
        delegation_executor=default_delegation_executor(),
    )

    with tool_runtime_context(live):
        if caller in {"approval_overlay", "stale_approval_overlay"}:
            base = snapshot if caller == "stale_approval_overlay" else config
            child_turn = prepare_child_turn(
                "leader",
                "helper",
                "Report",
                owner=identity,
                config=config,
                runtime_paths=paths,
                depth=0,
                budget_monitor=None,
                model=None,
                agent_mode="minimal",
                previous=None,
                persona=None,
            )
            overlay = base.model_copy(
                update={
                    "tool_approval": ToolApprovalConfig(
                        rules=[ApprovalRuleConfig(match="sleep", action="require_approval")],
                    ),
                },
            )
            completed = await run_direct_child_turn(
                child_turn,
                owner=identity,
                parent_run_id=None,
                config=base,
                runtime_paths=paths,
                refresh_scheduler=None,
                approval_config=overlay,
                run_child=ai.run_delegated_child_response,
            )
            result = completed.text
        else:
            result = await _delegate(
                toolkit,
                snapshot,
                paths,
                "run_subagent",
                leader=leader if caller == "native" else None,
                task="Report",
                agent_name="helper",
                minimal=True,
            )

    assert ("Child answer" in result) is bash_runs, result
    assert len(listings) == int(bash_runs)
    # A child whose tools the reload refuses stops at its first call, without another request.
    assert ("so the turn stopped" in result) is not bash_runs
    assert len(child.requests) == 1 + int(bash_runs)


def _add_reranker(config: Config) -> None:
    config.reranker = TypeAdapter(RerankerConfig).validate_python({"provider": "typesafe"})


def _exclude_memory_archive(config: Config) -> None:
    config.memory.search.exclude.append(f"archive-{len(config.memory.search.exclude)}/**")


_RELOAD_STOPPED = "MindRoom's configuration was reloaded while this turn ran, so the turn stopped"
_CALL_REFUSED = "This MindRoom call did not run: the configuration was reloaded"
# The control call a completed `switch_thread_model` call for the current response reports.
_SWITCHED = {"tool": "thread_model", "action": "switch", "status": "ok", "when": "after-toolcall", "model": "default"}
_SWITCH_CALL = ReportedCall("switch", "thread_model", None, json.dumps(_SWITCHED))


@dataclass
class _ReloadedRun:
    """A minimal `helper` turn whose config reloaded while it ran."""

    result: str
    # The config each shell command's catalog ran under, and each config a reload made current.
    ran_under: list[Config]
    reloaded: list[Config]
    child: ScriptedModel
    paths: RuntimePaths
    # What a `continue_subagent` call after the turn answered, when one was made.
    resumed: str | None = None

    def receipt(self) -> dict[str, object]:
        """Return the child as its delegation settled it."""
        (handle,) = (self.paths.storage_root / "subagent_sessions").glob("*.json")
        return json.loads(handle.read_text())["child"]


async def _run_minimal_turn_through_a_reload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    reload: Callable[[Config], object],
    *,
    via: str = "direct",
    reload_at: str = "between_bash_calls",
    resume: bool = False,
    after_cli_call: Callable[[LiveTurnTools], Awaitable[object]] | None = None,
) -> _ReloadedRun:
    """Run a minimal `helper` turn of three Bash calls whose config reloads once while it runs.

    Each command calls the calculator through the CLI. The reload lands after the first command (``between_bash_calls``),
    while the first command runs before its CLI call (``before_cli_call``), or while that call's toolkit is bound
    (``during_bind``). ``via`` is how the turn runs: `leader`'s ``direct`` subagent call, a call in its own ``reply``,
    a subagent ``job``, or ``top_level`` as `helper`'s own turn. With ``resume``, `leader` then continues the subagent.
    Each command awaits ``after_cli_call`` with the turn's CLI owner once its CLI call settled.
    Alice administers the deployment, so real authorization admits her.
    """
    config = _config(helper_tools=["shell", "calculator"])
    config.administrators = ["@alice:example.org"]
    paths = _paths(tmp_path, _CLI_DEPLOYMENT_ENV)
    entity_ids(config, paths)
    current = [config]
    reloaded: list[Config] = []
    live = replace(_live_context(config, paths), config_provider=lambda: current[0])
    ran_under: list[Config] = []

    def reload_once(at: str) -> None:
        if at == reload_at and not reloaded:
            reloaded.append(current[0].model_copy(deep=True))
            reload(reloaded[0])
            current[0] = reloaded[0]

    bind = PreparedAgentToolCatalog.bind

    async def bind_through_a_reload(catalog: PreparedAgentToolCatalog, key: ToolKey, **kwargs: object) -> object:
        binding = await bind(catalog, key, **kwargs)
        if key.toolkit == "calculator":
            reload_once("during_bind")
        return binding

    monkeypatch.setattr(PreparedAgentToolCatalog, "bind", bind_through_a_reload)

    async def run_shell_command(args: str, kill_after: int = 120, tail: int = 100) -> str:  # noqa: ARG001
        owner = shell_cli_owner(live.orchestrator.agent_cli_registry)
        ran_under.append(owner.catalog.runtime_context.config)
        reload_once("before_cli_call")
        call_id = uuid4()
        await owner.operation(
            window=cli_window(),
            operation=ToolCallOperation(
                operation="tools.call",
                toolkit="calculator",
                function="calculate",
                arguments={"action": "is_prime", "a": 7},
                call_id=call_id,
            ),
        )
        receipt = await settled_receipt(owner, str(call_id))
        if after_cli_call is not None:
            await after_cli_call(owner)
        reload_once("between_bash_calls")
        return f"{receipt['status']}: {receipt['outcome']}"

    command = "mindroom-agent calculator is_prime 7"
    child = ScriptedModel(
        [*(calls(tool_call("bash", f"bash-{turn}", command=command)) for turn in range(3)), answer("Child answer")],
    )
    leader = ScriptedModel([])
    install_scripted_shell(monkeypatch, run_shell_command)
    ScriptedAgents({"leader": leader, "helper": child}).install(monkeypatch)
    run = _ReloadedRun("", ran_under, reloaded, child, paths)
    if via == "top_level":
        identity = replace(_identity(), agent_name="helper")
        turn = replace(
            _leader_turn(identity, agent_mode="minimal"),
            entity_label="helper",
            prompt="Report",
            execution_identity=identity,
        )
        with tool_runtime_context(replace(live, agent_name="helper")):
            run.result = (await ai.ai_response(turn, paths, config)).text
        return run
    toolkit = DelegateTools(
        "leader",
        paths,
        config,
        _workspace(tmp_path, "leader"),
        execution_identity=_identity(),
        delegation_executor=default_delegation_executor(),
    )
    with tool_runtime_context(live):
        if via == "job":
            run.result = await _run_subagent_job(tmp_path, config, paths, toolkit._caller_identity())
        else:
            run.result = await _delegate(
                toolkit,
                config,
                paths,
                "run_subagent",
                leader=leader if via == "reply" else None,
                task="Report",
                agent_name="helper",
                minimal=True,
            )
        if resume:
            child.turns[:] = [calls(tool_call("bash", "bash-resumed", command=command)), answer("Resumed answer")]
            run.resumed = await _delegate(
                toolkit,
                current[0],
                paths,
                "continue_subagent",
                leader=None,
                subagent_id=str(run.receipt()["subagent_id"]),
                message="continue",
            )
    return run


async def _run_subagent_job(tmp_path: Path, config: Config, paths: RuntimePaths, owner: ToolExecutionIdentity) -> str:
    """Run a minimal `helper` child as a managed job and return its full parent-facing result."""
    child_turn = prepare_child_turn(
        "leader",
        "helper",
        "Report",
        owner=owner,
        config=config,
        runtime_paths=paths,
        depth=0,
        budget_monitor=None,
        model=None,
        agent_mode="minimal",
        previous=None,
        persona=None,
    )
    runtime = await tool_job_runtime(tmp_path)
    try:
        spec = delegation_call_job(
            child_turn,
            job_id=child_turn.delegation_id,
            runtime=runtime,
            owner=owner,
            parent_run_id=None,
            tool_name="run_subagent",
            arguments={"agent_name": "helper", "task": "Report"},
            run_child=ai.run_delegated_child_response,
            config=config,
            runtime_paths=paths,
            refresh_scheduler=None,
        )
        assert isinstance(spec, JobSpec), spec
        _job, claim = await admit_delegation_spec(runtime, child_turn, spec, owner=owner)
        await runtime.release_wait(child_turn.delegation_id, claim)
        waited = await asyncio.wait_for(runtime.wait(child_turn.delegation_id, owner=owner, depth=0), JOB_TEST_TIMEOUT)
        payload = await read_result_payload(runtime, waited.job)
        await runtime.release_wait(child_turn.delegation_id, waited.claim)
    finally:
        await runtime.shutdown()
    assert isinstance(payload.value, str)
    return payload.value


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api", "enforce_turn_authorization")
@pytest.mark.parametrize("reload", [_add_reranker, _exclude_memory_archive], ids=["reranker", "memory_search_exclude"])
@pytest.mark.parametrize("via", ["direct", "reply", "job"])
async def test_a_reload_stops_a_minimal_subagent_at_its_refused_call_and_a_follow_up_resumes_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    reload: Callable[[Config], object],
    via: str,
) -> None:
    """A reload between two Bash calls ends the child's turn as failed, and `continue_subagent` runs it on."""
    run = await _run_minimal_turn_through_a_reload(tmp_path, monkeypatch, reload, via=via, resume=True)

    # The refused call never ran, and the model was asked nothing after the batch that held it.
    assert run.ran_under[0] is not run.reloaded[0]
    outcome = json.loads(run.result)
    assert outcome["runtime"]["status"] == "failed"
    assert outcome["runtime"]["stop_reason"] == "config_reload"
    assert "Child answer" not in outcome["result"], outcome
    assert _RELOAD_STOPPED in outcome["result"], outcome
    receipt = run.receipt()
    subagent_id = receipt["subagent_id"]
    assert (
        f'Resume this subagent with continue_subagent(subagent_id="{subagent_id}", message="continue").'
        in outcome["result"]
    )
    # The follow-up is a new turn under the reloaded config: its Bash runs, after the stopped turn's history.
    assert run.resumed is not None
    assert "Resumed answer" in run.resumed, run.resumed
    assert run.ran_under[1:] == [run.reloaded[0]]
    assert len(run.child.requests) == 4
    resumed = str(run.child.requests[2].messages)
    assert "Report" in resumed
    assert _CALL_REFUSED in resumed
    assert "turn stopped" not in resumed
    assert "completed: " in str(run.child.requests[3].messages[-1])
    assert receipt["status"] == "completed", receipt


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api", "enforce_turn_authorization")
@pytest.mark.parametrize("via", ["direct", "job"])
async def test_a_minimal_subagent_a_reload_stopped_settles_failed_with_how_to_resume_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    via: str,
) -> None:
    """The stopped child's receipt is failed, never completed, and says how its caller resumes it."""
    run = await _run_minimal_turn_through_a_reload(tmp_path, monkeypatch, _add_reranker, via=via)

    assert len(run.ran_under) == 1
    assert len(run.child.requests) == 2
    receipt = run.receipt()
    assert receipt["status"] == "failed", receipt
    assert _RELOAD_STOPPED in str(receipt["result"]), receipt
    assert f'continue_subagent(subagent_id="{receipt["subagent_id"]}"' in str(receipt["result"]), receipt
    outcome = json.loads(run.result)
    assert outcome["runtime"]["status"] == "failed"
    assert str(receipt["result"]) in outcome["result"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api", "enforce_turn_authorization")
@pytest.mark.parametrize("reload_at", ["before_cli_call", "during_bind"])
async def test_a_cli_call_a_reload_refuses_inside_a_running_bash_stops_the_minimal_subagent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    reload_at: str,
) -> None:
    """A CLI call refused at dispatch, before or after its toolkit is bound, stops the run after its Bash call."""
    run = await _run_minimal_turn_through_a_reload(tmp_path, monkeypatch, _add_reranker, reload_at=reload_at)

    assert len(run.ran_under) == 1
    assert len(run.child.requests) == 1
    receipt = run.receipt()
    assert receipt["status"] == "failed", receipt
    assert _RELOAD_STOPPED in str(receipt["result"]), receipt


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api", "enforce_turn_authorization")
async def test_a_reload_stop_wins_over_a_model_switch_in_the_same_batch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A switch that asks for another attempt does not continue a turn whose reload stop said it ended."""

    async def complete_a_model_switch(owner: LiveTurnTools) -> None:
        owner.control_calls.append(_SWITCH_CALL)

    run = await _run_minimal_turn_through_a_reload(
        tmp_path,
        monkeypatch,
        _add_reranker,
        reload_at="before_cli_call",
        after_cli_call=complete_a_model_switch,
    )

    assert len(run.ran_under) == 1
    assert len(run.child.requests) == 1
    receipt = run.receipt()
    assert receipt["status"] == "failed", receipt
    assert _RELOAD_STOPPED in str(receipt["result"]), receipt


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api", "enforce_turn_authorization")
async def test_a_minimal_subagent_cancelled_after_a_reload_refused_its_call_settles_cancelled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A command that outlives its refused call is cancelled as any child is: the reload stop names completed runs."""
    refused = asyncio.Event()

    async def keep_running(_owner: LiveTurnTools) -> None:
        refused.set()
        await asyncio.Event().wait()

    turn = asyncio.create_task(
        _run_minimal_turn_through_a_reload(
            tmp_path,
            monkeypatch,
            _add_reranker,
            reload_at="before_cli_call",
            after_cli_call=keep_running,
        ),
    )
    await asyncio.wait_for(refused.wait(), JOB_TEST_TIMEOUT)
    turn.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(turn, JOB_TEST_TIMEOUT)

    (handle,) = (_paths(tmp_path, _CLI_DEPLOYMENT_ENV).storage_root / "subagent_sessions").glob("*.json")
    receipt = json.loads(handle.read_text())["child"]
    assert receipt["status"] == "cancelled", receipt
    assert "continue_subagent" not in str(receipt["result"]), receipt


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api", "enforce_turn_authorization")
async def test_a_reload_stopped_minimal_subagent_recovers_as_failed_after_a_restart(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A restart between the stopped run's save and the child's settlement settles the child from the stored run."""
    run = await _run_minimal_turn_through_a_reload(tmp_path, monkeypatch, _add_reranker)
    settled = run.receipt()
    (handle,) = (run.paths.storage_root / "subagent_sessions").glob("*.json")
    saved = json.loads(handle.read_text())
    saved["child"] |= {"status": "running", "result": None}
    handle.write_text(json.dumps(saved))

    recovered = await settled_subagent(
        str(settled["subagent_id"]),
        owner=replace(_identity(), transport_agent_name="leader"),
        config=run.reloaded[0],
        runtime_paths=run.paths,
        depth=0,
    )

    assert (recovered.status, recovered.result) == ("failed", settled["result"])
    assert f'continue_subagent(subagent_id="{recovered.subagent_id}"' in str(recovered.result)


def test_only_a_completed_run_is_reload_stopped_and_a_workflow_participant_is_not_told_to_continue(
    tmp_path: Path,
) -> None:
    """A workflow participant cannot be continued outside its workflow; a run that ended another way settles as that."""
    config = _config(helper_tools=["shell"])
    paths = _paths(tmp_path, _CLI_DEPLOYMENT_ENV)

    def stopped_run(status: RunStatus) -> RunRecord:
        marker = {CONFIG_RELOAD_CALL: RELOAD_STOPPED}
        return RunRecord(run_id="run", session_id="session", status=status, metadata=marker)

    stopped = stopped_run(RunStatus.completed)

    def own_copy(*, workflow_run_id: str | None = None) -> DelegationChild:
        child = prepare_child_turn(
            "leader",
            "leader",
            "Review",
            owner=_identity(),
            config=config,
            runtime_paths=paths,
            depth=0,
            budget_monitor=None,
            model=None,
            agent_mode="minimal",
            previous=None,
            persona=SubagentPersona(source_kind="inline", source_name="review", system_prompt="Review."),
        )
        return replace(child, workflow_run_id=workflow_run_id)

    inline = own_copy()
    resume = f'Resume this subagent with continue_subagent(subagent_id="{inline.subagent_id}", message="continue").'
    assert reload_stopped_child_result(inline, stopped) == f"{RELOAD_STOPPED} {resume}"
    assert reload_stopped_child_result(own_copy(workflow_run_id="wf-" + "a" * 32), stopped) == RELOAD_STOPPED
    assert reload_stopped_child_result(inline, RunRecord(run_id="run", session_id="session")) is None
    # A refused call marks the run, which may still be cancelled, fail, or pause before its batch ends.
    for status in (RunStatus.cancelled, RunStatus.error, RunStatus.paused):
        assert reload_stopped_child_result(inline, stopped_run(status)) is None


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api", "enforce_turn_authorization")
async def test_a_reload_ends_a_minimal_turn_in_a_room_with_the_reason(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A minimal turn that is no subagent's stops at the refused call too, and its reply ends with why."""
    run = await _run_minimal_turn_through_a_reload(tmp_path, monkeypatch, _add_reranker, via="top_level")

    assert len(run.ran_under) == 1
    assert len(run.child.requests) == 2
    assert run.result.rstrip().endswith("A new turn runs under the reloaded configuration."), run.result
    assert _RELOAD_STOPPED in run.result
    assert "continue_subagent" not in run.result


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api")
async def test_minimal_delegation_through_cli_records_parents_and_stops_at_depth_limit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Minimal children can delegate via their CLI; each run links to its parent and keeps its actual depth."""
    config = _config(helper_tools=["shell"])
    chain = ["leader", "helper", *(f"helper{i}" for i in range(2, MAX_DELEGATION_DEPTH + 2))]
    targets = dict(pairwise(chain))
    for name in chain:
        config.agents[name] = AgentConfig(
            display_name=name,
            tools=["shell"],
            memory_backend="file",
            delegate_to=[targets[name]] if name in targets else [],
        )
    paths = _paths(tmp_path, _CLI_DEPLOYMENT_ENV)
    entity_ids(config, paths)
    identity = _identity()
    live = _live_context(config, paths)
    receipts = {}

    async def run_shell_command(args: str, kill_after: int = 120, tail: int = 100) -> str:  # noqa: ARG001
        owner = shell_cli_owner(live.orchestrator.agent_cli_registry)
        name = owner.owner.execution_identity.agent_name
        call_id = uuid4()
        await owner.operation(
            window=cli_window(),
            operation=ToolCallOperation(
                operation="tools.call",
                toolkit="delegate",
                function="run_subagent",
                arguments={"agent_name": targets[name], "task": "Delegate again", "title": "Delegate", "minimal": True},
                call_id=call_id,
            ),
        )
        receipts[name] = await settled_receipt(owner, str(call_id))
        return str(receipts[name]["outcome"])

    async def report_child_progress() -> None:
        assert get_call_progress_sink() is None
        note_call_refusal()

    models = {
        name: ScriptedModel([calls(tool_call("bash", f"{name}-bash", command="delegate")), answer(f"{name} done")])
        for name in chain[:-1]
    }
    for name in chain[1:-1]:
        models[name].turns[0].insert(0, Await(report_child_progress))
    install_scripted_shell(monkeypatch, run_shell_command)
    ScriptedAgents(models).install(monkeypatch)
    turn = _leader_turn(identity, agent_mode="minimal")
    with tool_runtime_context(live):
        result = await ai.ai_response(replace(turn, prompt="Delegate", execution_identity=identity), paths, config)

    assert "leader done" in result.text, result
    assert set(receipts) == set(chain[:-1])
    for name, model in models.items():
        assert [offered_tools(request) for request in model.requests] == [["bash"], ["bash"]]
        if name == chain[-2]:
            assert receipts[name]["status"] == "failed", receipts[name]
            assert "delegate" in receipts[name]["outcome"]
        else:
            assert receipts[name]["status"] == "completed", receipts[name]
            assert receipts[name]["progress"] is None
            assert receipts[name]["error_kind"] is None
            assert f"{targets[name]} done" in str(model.requests[-1].messages)

    parent_id = None
    for name in chain[1:-1]:
        (path,) = _workspace(tmp_path, name).glob(".mindroom/delegations/*/*/run.json")
        run = json.loads(path.read_text(encoding="utf-8"))
        assert run["parent_delegation_id"] == parent_id
        parent_id = run["delegation_id"]
    assert not list(_workspace(tmp_path, chain[-1]).glob(".mindroom/delegations/*/*/run.json"))


@pytest.mark.asyncio
async def test_child_snapshot_without_mode_continues_in_standard_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A subagent saved before modes existed continues in standard mode with its full tool surface once rewritten."""
    config = _config(helper_tools=["shell"])
    paths = _paths(tmp_path, {})
    entity_ids(config, paths)
    child = ScriptedModel([answer("Answer 0"), answer("Answer 1")])
    ScriptedAgents({"helper": child}).install(monkeypatch)
    toolkit = DelegateTools(
        "leader",
        paths,
        config,
        _workspace(tmp_path, "leader"),
        execution_identity=_identity(),
        delegation_executor=default_delegation_executor(),
    )

    with tool_runtime_context(_live_context(config, paths)):
        first = await toolkit.run_subagent(task="Report", agent_name="helper")
        assert isinstance(first, str)
        assert "Answer 0" in first
        handle = next((paths.storage_root / "subagent_sessions").glob("*.json"))
        payload = json.loads(handle.read_text())
        del payload["child"]["agent_mode"]
        payload["child"]["parent_requirement_id"] = "retired-parent-wait"
        handle.write_text(json.dumps(payload))
        await migrate_subagent_sessions(paths)
        assert json.loads(handle.read_text())["child"]["agent_mode"] == "standard"
        follow_up = await toolkit.continue_subagent(payload["child"]["subagent_id"], "More")
        assert isinstance(follow_up, str)
        assert "Answer 1" in follow_up

    assert "bash" not in offered_tools(child.requests[1])
    assert "run_shell_command" in offered_tools(child.requests[1])


def _extract_background_pid_and_log(messages: list[object]) -> tuple[int, str]:
    text = "\n".join(str(message) for message in messages)
    pid_match = re.search(r"moved to the background \(PID (\d+)\)\.", text)
    log_match = re.search(r"Log: (\S+) \(receives ongoing", text)
    assert pid_match is not None, text
    assert log_match is not None, text
    return int(pid_match.group(1)), log_match.group(1)


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api")
async def test_minimal_child_auto_backgrounds_untimed_bash_and_cleans_up_on_finish(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A minimal child backgrounds a slow Bash call, keeps running next Bash calls, and stops it when the child ends."""
    monkeypatch.setattr("mindroom.shell.policy._DEFAULT_RUN_TIMEOUT_SECONDS", 0.2)
    config = _config(helper_tools=["shell"])
    config.defaults.allow_shell_without_worker = True
    paths = _paths(tmp_path, {})
    entity_ids(config, paths)
    live_pid: list[int] = []

    async def check_still_running() -> None:
        pid, _ = _extract_background_pid_and_log(child.requests[1].messages)
        os.kill(pid, 0)
        live_pid.append(pid)

    child = ScriptedModel(
        [
            calls(tool_call("bash", "slow-call", command="echo started; sleep 5")),
            [Await(check_still_running), *calls(tool_call("bash", "fast-call", command="echo next-step"))],
            answer("Child done"),
        ],
    )
    ScriptedAgents({"helper": child}).install(monkeypatch)
    toolkit = DelegateTools(
        "leader",
        paths,
        config,
        _workspace(tmp_path, "leader"),
        execution_identity=_identity(),
        delegation_executor=default_delegation_executor(),
    )

    with tool_runtime_context(_live_context(config, paths)):
        result = await toolkit.run_subagent(task="Run slow work", agent_name="helper", minimal=True)

    assert isinstance(result, str)
    assert "Child done" in result
    pid, rel_log = _extract_background_pid_and_log(child.requests[1].messages)
    assert live_pid == [pid]
    assert "next-step" in str(child.requests[2].messages[-1])
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    log_path = _workspace(tmp_path, "helper") / rel_log
    assert "[MindRoom: stopped when turn ended]" in log_path.read_text(encoding="utf-8")


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api")
async def test_minimal_child_job_cancellation_stops_auto_backgrounded_bash(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancelling a delegated minimal child job stops its auto-backgrounded Bash process group."""
    monkeypatch.setattr("mindroom.shell.policy._DEFAULT_RUN_TIMEOUT_SECONDS", 0.2)
    config = _config(helper_tools=["shell"])
    config.defaults.allow_shell_without_worker = True
    paths = _paths(tmp_path, {})
    entity_ids(config, paths)
    backgrounded = asyncio.Event()

    async def wait_for_cancel() -> None:
        backgrounded.set()
        await asyncio.Event().wait()

    child = ScriptedModel(
        [
            calls(tool_call("bash", "slow-call", command="sleep 10")),
            [Await(wait_for_cancel)],
        ],
    )
    ScriptedAgents({"helper": child}).install(monkeypatch)
    owner = _identity()
    child_turn = prepare_child_turn(
        "leader",
        "helper",
        "Run slow work",
        owner=owner,
        config=config,
        runtime_paths=paths,
        depth=0,
        budget_monitor=None,
        model=None,
        agent_mode="minimal",
        previous=None,
        persona=None,
    )
    runtime = await tool_job_runtime(tmp_path)
    try:
        with tool_runtime_context(_live_context(config, paths)):
            spec = delegation_call_job(
                child_turn,
                job_id=child_turn.delegation_id,
                runtime=runtime,
                owner=owner,
                parent_run_id=None,
                tool_name="run_subagent",
                arguments={"agent_name": "helper", "task": "Run slow work", "minimal": True},
                run_child=ai.run_delegated_child_response,
                config=config,
                runtime_paths=paths,
                refresh_scheduler=None,
            )
            assert isinstance(spec, JobSpec), spec
            _job, claim = await admit_delegation_spec(runtime, child_turn, spec, owner=owner)
            await runtime.release_wait(child_turn.delegation_id, claim)
            await asyncio.wait_for(backgrounded.wait(), JOB_TEST_TIMEOUT)
            pid, rel_log = _extract_background_pid_and_log(child.requests[1].messages)
            os.kill(pid, 0)
            await runtime.request_cancel(child_turn.delegation_id)
            await wait_for_status(runtime, child_turn.delegation_id, "cancelled")
    finally:
        await runtime.shutdown()

    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    log_path = _workspace(tmp_path, "helper") / rel_log
    assert "[MindRoom: stopped when turn ended]" in log_path.read_text(encoding="utf-8")
