"""Saved Matrix approvals reconstruct the exact delegated executable owner on the owned loop."""

from __future__ import annotations

import asyncio
import json
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest

from mindroom.approval.placement import approval_tool_digest
from mindroom.approval.response import identify_approval_tools, plan_approval_calls
from mindroom.budgets.run_budget import RunCostBudget, run_cost_budget_scope
from mindroom.config.agent import AgentConfig
from mindroom.config.approval import ApprovalRuleConfig
from mindroom.custom_tools.calculator import CalculatorTools
from mindroom.delegation.execution import _answered_delegation_calls
from mindroom.delegation.recovery import read_child_run
from mindroom.delegation.state import DELEGATION_STATE_KEY, DelegationState, child_execution_identity
from mindroom.event_journal.approval_calls import ApprovalCall, approval_arguments_digest
from mindroom.llm.provider import ModelIdentity
from mindroom.llm.runs import RunRecord, ToolExecution
from mindroom.response_turn import CompletedApprovalRun, PausedAnswer, PausedAttempt
from mindroom.script_runs import manager
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.tool_system.worker_routing import pinned_worker_kind, pinned_worker_state_scope_key, resolve_worker_key
from mindroom.workflow_runs.models import WorkflowRunState
from tests import delegation_helpers
from tests.approval_continuation_helpers import approval_continuation, decided_calls
from tests.budget_helpers import priced_model
from tests.delegation_helpers import (
    ScriptedAgents,
    _deferred_call,
    _delegate_runtime_context,
    _runtime_paths,
    approval_calls_for,
    approval_executor,
    native_delegation_config,
    respond,
    resume,
)
from tests.fakes.scripted_model import ScriptedModel, answer, calls, tool_call, usage
from tests.identity_helpers import entity_ids
from tests.test_delegation_direct_audit import _identity
from tests.workflow_helpers import workflow_stack

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.tool_system.runtime_context import ToolRuntimeContext


def _stored_parent(config: Config, paths: RuntimePaths, run_id: str) -> RunRecord:
    record = create_session_storage("leader", config, paths, _identity()).get_run(run_id)
    assert isinstance(record, RunRecord)
    return record


def _save_parent(config: Config, paths: RuntimePaths, record: RunRecord) -> None:
    storage = create_session_storage("leader", config, paths, _identity())
    session = storage.load_session(_identity().session_id or "")
    assert session is not None
    storage.save_run(session, record, record_usage=False)


@pytest.mark.asyncio
@pytest.mark.parametrize("scratch", [False, True], ids=["workspace", "scratch"])
async def test_approved_delegated_shell_reaches_the_childs_named_worker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scratch: bool,
) -> None:
    """An approved child shell has a named worker under the child's turn, not only under its caller."""
    from mindroom.workers import named  # noqa: PLC0415
    from mindroom.workers.runtime import idle_worker_cleanup_owner  # noqa: PLC0415
    from tests.test_named_workers import (  # noqa: PLC0415
        _FakeBackend,
        _retired,
        _route_through,
        _static_worker_manager_lease,
    )

    paths = _runtime_paths(tmp_path)
    paths = replace(
        paths,
        process_env={
            **paths.process_env,
            "MINDROOM_WORKER_BACKEND": "kubernetes",
            "MINDROOM_WORKER_CLEANUP_INTERVAL_SECONDS": "30",
            "MINDROOM_SANDBOX_PROXY_TOKEN": "test-token",
            **({"MINDROOM_KUBERNETES_SCRATCH_WORKER_URL_TEMPLATE": "https://{worker}.example.org"} if scratch else {}),
        },
    )
    config = native_delegation_config(
        agents={
            "leader": AgentConfig(display_name="Leader", tools=[], delegate_to=["child"]),
            "child": AgentConfig(display_name="Child", tools=["shell"], worker_scope="user_agent", named_workers=1),
        },
        tool_approval={"rules": [{"match": "run_shell_command", "action": "require_approval"}]},
    )
    if scratch:
        config.agents["child"].worker_tools = []
        config.defaults.allow_shell_without_worker = True
    entity_ids(config, paths)
    identity = _identity()
    args = {"args": ["printf", "approved"], "worker": "child-build"}
    child = ScriptedModel([calls(tool_call("run_worker_command", "child-shell", **args)), answer("Child finished.")])
    parent = ScriptedModel(
        [calls(tool_call("run_subagent", "delegate", agent_name="child", task="Run it")), answer("Done.")],
    )
    ScriptedAgents({"leader": parent, "child": child}, by_session={identity.session_id or "": parent}).install(
        monkeypatch,
    )
    backend = _FakeBackend()
    posts = _route_through(monkeypatch, backend)
    monkeypatch.setattr(
        named,
        "lease_configured_primary_worker_manager",
        lambda _paths: _static_worker_manager_lease(backend),
    )
    with idle_worker_cleanup_owner():
        paused = await respond(
            "leader",
            "Delegate",
            config=config,
            runtime_paths=paths,
            identity=identity,
            run_id="parent-run",
        )
        assert isinstance(paused, PausedAttempt)
        assert posts == []
        plan = await plan_approval_calls(
            identify_approval_tools(paused, default_agent_name="leader"),
            config=config,
            runtime_paths=paths,
            requester_id=identity.requester_id or "",
            toolkit_owners=paused.toolkit_owners,
            room_id=identity.room_id,
            thread_id=identity.thread_id,
        )
        [call] = plan.calls
        assert (call.invoking_agent, call.toolkit_name, call.tool_name) == ("child", "shell", "run_worker_command")
        assert (call.human_approval_required, call.decision) == (True, None)
        assert call.arguments_digest == approval_tool_digest("run_worker_command", args, paths, toolkit_name="shell")
        result = await resume(
            approval_executor(config, paths),
            paused,
            (call,),
            agent_name="leader",
            identity=identity,
            config=config,
            runtime_paths=paths,
            decisions={call.tool_call_id: True},
        )

    assert isinstance(result, CompletedApprovalRun)
    child_result = child.requests[-1].messages[-1].content
    assert len(posts) == 1, child_result
    assert "[worker: child-build, started]" in str(child_result)
    [worker] = backend.specs
    assert (worker.sandbox is not None) == scratch
    child_scope = resolve_worker_key("user_agent", identity, agent_name="child")
    assert worker.state_scope_worker_key == pinned_worker_state_scope_key(worker.worker_key) == child_scope
    assert pinned_worker_kind(worker.worker_key) == "named"
    [(_, request)] = posts
    assert request["function_name"] == "run_shell_command"
    assert request["kwargs"] == {"args": args["args"]}
    if scratch:
        assert request["worker_key"] == "opaque-runner-1" != worker.worker_key
        assert request["execution_identity"] is request["routing_agent_name"] is request["config_snapshot"] is None
        assert (request["base_dir"], request["private_agent_names"]) == (None, [])
    else:
        assert request["worker_key"] == worker.worker_key
        assert request["routing_agent_name"] == "child"
        assert request["execution_identity"]["requester_id"] == identity.requester_id
    assert await _retired(backend) == [worker.worker_key]


@pytest.mark.asyncio
@pytest.mark.parametrize("parent_kind", ["agent", "self"])
@pytest.mark.parametrize(
    "decision",
    [
        "approve",
        "deny_removed",
        "approve_removed",
        "wrong_owner",
        "approve_planted",
        "deny_gate",
        "approve_gate",
        "rewrite_gate",
        "approve_planted_gate",
        "deny_planted_gate",
    ],
)
async def test_saved_child_approval_preserves_executable_ownership(  # noqa: PLR0915
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    parent_kind: str,
    decision: str,
) -> None:
    """Reconstruction may restore an approved owner, but cannot substitute, add, or revive a tool call."""
    child_name = "leader" if parent_kind == "self" else "child"
    gate = decision.endswith("gate")
    paths = _runtime_paths(tmp_path)
    config = native_delegation_config(
        agents={
            name: AgentConfig(
                display_name=name.title(),
                tools=[{"calculator": {"defer": True}}],
                delegate_to=[child_name],
            )
            for name in {"leader", child_name}
        },
        tool_approval={"rules": [{"match": "run_subagent" if gate else "calculate", "action": "require_approval"}]},
    )
    entity_ids(config, paths)
    identity = _identity()
    child_model = ScriptedModel(
        [calls(_deferred_call("child-add", "calculate", action="add", a=2, b=3)), answer("Child finished.")],
    )
    parent_model = ScriptedModel(
        [
            calls(tool_call("run_subagent", "delegate", agent_name=child_name, task="Add 2 and 3")),
            answer("Parent finished."),
        ],
    )
    ScriptedAgents(
        {"leader": parent_model if parent_kind == "agent" else child_model, "child": child_model},
        by_session={identity.session_id or "": parent_model},
    ).install(monkeypatch)
    executed: list[tuple[float, float]] = []
    original_calculate = CalculatorTools.calculate

    def calculate(self: CalculatorTools, action: str, a: float, b: float | None = None) -> str:
        executed.append((a, b))
        return original_calculate(self, action, a, b)  # type: ignore[arg-type]

    monkeypatch.setattr(CalculatorTools, "calculate", calculate)

    paused = await respond(
        "leader",
        "Delegate",
        config=config,
        runtime_paths=paths,
        identity=identity,
        run_id="parent-run",
    )

    assert isinstance(paused, PausedAttempt)
    assert executed == []
    stored = _stored_parent(config, paths, "parent-run")
    invoking_agent = "leader" if gate else child_name
    function_name = "run_subagent" if gate else "calculate"
    toolkit_name = "delegate" if gate else "calculator"
    assert paused.toolkit_owners[(invoking_agent, function_name)] == toolkit_name
    call = ApprovalCall(
        tool_call_id=str(paused.tools[0].tool_call_id),
        tool_name=function_name,
        invoking_agent=invoking_agent,
        toolkit_name="file" if decision == "wrong_owner" else toolkit_name,
        expires_at_ns=2**62,
        arguments_digest=approval_arguments_digest(paused.tools[0].tool_args),
    )
    if decision.endswith("removed"):
        config.agents[child_name].tools = []
    planted_key = "planted"
    if decision == "rewrite_gate":
        # Only the separate external requirement changes; the approved gate card keeps its arguments.
        rewritten = deepcopy(stored)
        external = next(item for item in rewritten.requirements if item.needs_external_execution)
        external.tool_execution.tool_args = {**(external.tool_execution.tool_args or {}), "task": "Add 40 and 2"}
        _save_parent(config, paths, rewritten)
    elif decision.endswith("planted_gate"):
        # A second delegation and an approved gate for it appear only in the stored run.
        planted_run = deepcopy(stored)
        external = next(item for item in planted_run.requirements if item.needs_external_execution)
        planted_tool = deepcopy(external.tool_execution)
        planted_tool.tool_call_id = "planted"
        # A delegation call of its own: no child or hooks are kept under an id for it yet.
        planted_tool.pause_id = None
        planted_tool.tool_args = {**(planted_tool.tool_args or {}), "task": "Add 40 and 2"}
        planted_run.tools = [*(planted_run.tools or ()), planted_tool]
        planted_state = DelegationState.from_metadata(planted_run.metadata)
        planted_state.gates[planted_key] = True
        planted_run.metadata = {**(planted_run.metadata or {}), DELEGATION_STATE_KEY: planted_state.to_dict()}
        _save_parent(config, paths, planted_run)
    elif decision == "approve_planted":
        child = DelegationState.from_metadata(stored.metadata).children[0]
        child_run = await read_child_run(child, config, paths)
        assert child_run is not None
        child_run.tools = [
            *(child_run.tools or ()),
            ToolExecution(
                tool_call_id="planted",
                tool_name="calculate",
                tool_args={"a": 40, "b": 2},
                requires_confirmation=True,
                confirmed=True,
            ),
        ]
        child_storage = create_session_storage(child_name, config, paths, child_execution_identity(child))
        child_session = child_storage.load_session(child.session_id)
        assert child_session is not None
        child_storage.save_run(child_session, child_run, record_usage=False)
    approved = not decision.startswith("deny")
    with pytest.raises(RuntimeError, match="pending arguments") if decision == "rewrite_gate" else nullcontext():
        result = await resume(
            approval_executor(config, paths),
            paused,
            (call,),
            agent_name="leader",
            identity=identity,
            config=config,
            runtime_paths=paths,
            decisions={call.tool_call_id: approved},
            denial_reasons={call.tool_call_id: "Requester declined"},
            approval_id="saved-child-approval",
        )
    if decision == "rewrite_gate":
        assert executed == []
        assert not list(tmp_path.glob("agents/*/workspace/.mindroom/delegations/*/*/run.json"))
        return
    if decision.endswith("planted_gate"):
        # Only the approved delegation may start; the planted one waits for its own card.
        runs = list(tmp_path.glob("agents/*/workspace/.mindroom/delegations/*/*/run.json"))
        assert len(runs) == (1 if approved else 0)
        assert executed == ([(2, 3)] if approved else [])
        assert isinstance(result, PausedAttempt)
        assert [tool.tool_call_id for tool in result.tools] == [planted_key]
        return
    assert isinstance(result, CompletedApprovalRun)
    assert executed == ([(2, 3)] if decision in {"approve", "approve_gate"} else [])
    child_result = str(
        next(message.content for message in parent_model.requests[-1].messages if message.role == "tool"),
    )
    if decision == "deny_gate":
        assert "child was not executed" in child_result
        assert not list(tmp_path.glob("agents/*/workspace/.mindroom/delegations/*/*/run.json"))
    elif decision in {"approve_removed", "wrong_owner", "approve_planted"}:
        assert "failed" in child_result
    else:
        assert "Child finished." in child_result


@pytest.mark.asyncio
@pytest.mark.parametrize("delegation_pause", ["gate", "child"])
async def test_parent_call_beside_a_pausing_delegation_runs_once_every_card_is_approved(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    delegation_pause: str,
) -> None:
    """The delegation's card comes first, so the parent's own card is approved in the continuation that runs it."""
    child_pauses = delegation_pause == "child"
    paths = _runtime_paths(tmp_path)
    config = native_delegation_config(
        agents={
            "leader": AgentConfig(display_name="Leader", tools=["calculator"], delegate_to=["child"]),
            "child": AgentConfig(display_name="Child", tools=["calculator"] if child_pauses else []),
        },
        tool_approval={
            "rules": [
                {"match": "calculate", "action": "require_approval"},
                *([] if child_pauses else [{"match": "run_subagent", "action": "require_approval"}]),
            ],
        },
    )
    entity_ids(config, paths)
    identity = _identity()
    child_model = ScriptedModel(
        [
            *([calls(tool_call("calculate", "child-add", action="add", a=5, b=6))] if child_pauses else []),
            answer("Child finished."),
        ],
    )
    parent_model = ScriptedModel(
        [
            calls(
                tool_call("calculate", "parent-add", action="add", a=1, b=2),
                tool_call("run_subagent", "delegate", agent_name="child", task="Add 5 and 6"),
            ),
            answer("Parent finished."),
        ],
    )
    ScriptedAgents({"leader": parent_model, "child": child_model}).install(monkeypatch)
    executed: list[tuple[float, float]] = []
    original_calculate = CalculatorTools.calculate

    def calculate(self: CalculatorTools, action: str, a: float, b: float | None = None) -> str:
        executed.append((a, b))
        return original_calculate(self, action, a, b)  # type: ignore[arg-type]

    monkeypatch.setattr(CalculatorTools, "calculate", calculate)
    executor = approval_executor(config, paths)

    result = await respond(
        "leader",
        "Delegate",
        config=config,
        runtime_paths=paths,
        identity=identity,
        run_id="parent-run",
    )

    cards = []
    for index in range(3):
        if not isinstance(result, PausedAttempt):
            break
        calls_for_cards = tuple(
            ApprovalCall(
                tool_call_id=str(tool.tool_call_id),
                tool_name=str(tool.tool_name),
                invoking_agent=result.approval_agent_name or "leader",
                toolkit_name="delegate" if tool.tool_name == "run_subagent" else "calculator",
                expires_at_ns=2**62,
                arguments_digest=approval_arguments_digest(tool.tool_args),
            )
            for tool in result.tools
        )
        cards.append([(call.invoking_agent, call.tool_name) for call in calls_for_cards])
        if index == 1:
            # The parent asks about its own call only once the delegation's answer is on its stored call.
            [(key, answer_text)] = _answered_delegation_calls(_stored_parent(config, paths, "parent-run")).items()
            assert key == (None, "delegate")
            assert "Child finished." in answer_text
        result = await resume(
            executor,
            result,
            calls_for_cards,
            agent_name="leader",
            identity=identity,
            config=config,
            runtime_paths=paths,
            decisions={call.tool_call_id: True for call in calls_for_cards},
            approval_id=f"card-{index}",
        )

    assert isinstance(result, CompletedApprovalRun)
    first_card = [("child", "calculate")] if child_pauses else [("leader", "run_subagent")]
    assert cards == [first_card, [("leader", "calculate")]]
    assert executed == ([(5, 6), (1, 2)] if child_pauses else [(1, 2)])


@pytest.mark.asyncio
async def test_an_approved_childs_call_and_its_delegation_keep_their_own_results(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The resumed reply shows the child's approved call with its own result, and the delegation with the child's."""
    paths = _runtime_paths(tmp_path)
    config = native_delegation_config(
        agents={
            "leader": AgentConfig(display_name="Leader", tools=[], delegate_to=["child"]),
            "child": AgentConfig(display_name="Child", tools=[{"calculator": {"defer": True}}]),
        },
        tool_approval={"rules": [{"match": "calculate", "action": "require_approval"}]},
    )
    entity_ids(config, paths)
    identity = _identity()
    child = ScriptedModel(
        [calls(_deferred_call("child-add", "calculate", action="add", a=2, b=3)), answer("Child finished.")],
    )
    parent = ScriptedModel(
        [calls(tool_call("run_subagent", "delegate", agent_name="child", task="Add 2 and 3")), answer("Done.")],
    )
    ScriptedAgents({"leader": parent, "child": child}, by_session={identity.session_id or "": parent}).install(
        monkeypatch,
    )
    paused = await respond("leader", "Delegate", config=config, runtime_paths=paths, identity=identity, run_id="p")
    assert isinstance(paused, PausedAttempt)
    (pending,) = paused.tools
    call = ApprovalCall(
        tool_call_id=pending.tool_call_id,
        tool_name="calculate",
        invoking_agent="child",
        toolkit_name="calculator",
        expires_at_ns=2**62,
        arguments_digest=approval_arguments_digest(pending.tool_args),
    )
    continuation = approval_continuation(
        approval_id="approval",
        run_id=paused.run_id,
        session_id=paused.session_id,
        entity_name="leader",
        room_id=identity.room_id,
        thread_id=identity.thread_id,
        requester_id=identity.requester_id,
        state="claimed",
        calls=decided_calls((call,), {call.tool_call_id: True}),
        runtime_model_name=paused.runtime_model_name,
        delegation_storage_bindings=paused.delegation_storage_bindings,
    )

    result = await approval_executor(config, paths).continue_run(
        continuation,
        paused_answer=PausedAnswer(text=paused.response_text, tool_trace=paused.tool_trace),
        tool_context=_delegate_runtime_context(config, paths, execution_identity=identity, agent_name="leader"),
        quiet=False,
        progress=None,
        system_enrichment_items=(),
    )

    assert isinstance(result, CompletedApprovalRun)
    assert result.response_text == "🔧 `run_subagent` [1]\n\n🔧 `calculate` [2]\n\nDone."
    assert [(entry.type, entry.tool_name) for entry in result.tool_trace] == [
        ("tool_call_completed", "run_subagent"),
        ("tool_call_completed", "calculate"),
    ]
    assert json.loads(result.tool_trace[0].result_preview or "")["result"] == "Child finished."
    assert result.tool_trace[1].result_preview == '{"operation": "addition", "result": 5.0}'


@pytest.mark.asyncio
@pytest.mark.parametrize(("cap", "request_count"), [(1.0, 2), (1.2, 3)])
@pytest.mark.parametrize("scenario", ["direct-approval", "nested-approval", "follow-up"])
async def test_approved_child_counts_prior_descendant_spend_once(  # noqa: PLR0915
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cap: float,
    request_count: int,
    scenario: str,
) -> None:
    """Approval settles the pending tool, but only a child with headroom can make another request."""
    paths = _runtime_paths(tmp_path)
    nested = scenario == "nested-approval"
    approving_agent = "middle" if nested else "child"
    agents = {
        "leader": AgentConfig(display_name="Leader", delegate_to=["child"]),
        approving_agent: AgentConfig(
            display_name="Approving agent",
            tools=[{"calculator": {"defer": True}}],
            delegate_to=["grandchild"],
        ),
        "grandchild": AgentConfig(display_name="Grandchild"),
    }
    if nested:
        agents["child"] = AgentConfig(display_name="Child", delegate_to=[approving_agent])
    config = native_delegation_config(
        agents=agents,
        models={"default": priced_model("priced")},
        tool_approval={"rules": [{"match": "calculate", "action": "require_approval"}]},
    )
    entity_ids(config, paths)
    identity = _identity()
    model_identity = ModelIdentity(id="priced", provider="OpenAI")
    approver = ScriptedModel(
        [
            calls(tool_call("run_subagent", "nested", agent_name="grandchild", task="Investigate")),
            calls(_deferred_call("child-add", "calculate", action="add", a=2, b=3), metrics=usage(600_000, 0)),
            answer("Child finished."),
        ],
        identity=model_identity,
    )
    grandchild = ScriptedModel([answer("Nested result", usage(500_000, 0))], identity=model_identity)
    parent = ScriptedModel(
        [
            calls(tool_call("run_subagent", "delegate", agent_name="child", task="Work", max_cost_usd=cap)),
            answer("Done."),
        ],
        identity=model_identity,
    )
    models = {"leader": parent, approving_agent: approver, "grandchild": grandchild}
    if nested:
        models["child"] = ScriptedModel(
            [
                calls(
                    tool_call("run_subagent", "middle", agent_name=approving_agent, task="Investigate"),
                    metrics=usage(50_000, 0),
                ),
                answer("Child finished."),
            ],
            identity=model_identity,
        )
    ScriptedAgents(models).install(monkeypatch)
    if scenario == "follow-up":
        approver.turns.insert(0, answer("Initial answer.", usage(500_000, 0)))
        done = parent.turns[-1]
        parent.turns[:] = [calls(tool_call("run_subagent", "first", agent_name="child", task="Start")), done]
        assert await respond("leader", "Start", config=config, runtime_paths=paths, identity=identity, run_id="seed")
        (initial,) = DelegationState.from_metadata(_stored_parent(config, paths, "seed").metadata).children
        config.tool_approval.rules.append(
            ApprovalRuleConfig(match="continue_subagent", arguments={"max_cost_usd": cap}, action="require_approval"),
        )
        parent.turns[:] = [
            calls(
                tool_call(
                    "continue_subagent",
                    "delegate",
                    subagent_id=initial.subagent_id,
                    message="More",
                    max_cost_usd=cap,
                ),
            ),
            done,
        ]
        request_count += 1
    paused = await respond("leader", "Delegate", config=config, runtime_paths=paths, identity=identity, run_id="p")
    assert isinstance(paused, PausedAttempt)
    if scenario == "follow-up":
        (pending,) = paused.tools
        assert pending.tool_name == "continue_subagent"
        assert pending.tool_args == {"subagent_id": initial.subagent_id, "message": "More", "max_cost_usd": cap}
        gate = approval_calls_for(paused, default_agent="leader", toolkit_names={"continue_subagent": "delegate"})
        paused = await resume(
            approval_executor(config, paths),
            paused,
            gate,
            agent_name="leader",
            identity=identity,
            config=config,
            runtime_paths=paths,
            decisions={pending.tool_call_id: True},
        )
        assert isinstance(paused, PausedAttempt)
    (retained,) = DelegationState.from_metadata(_stored_parent(config, paths, "p").metadata).children
    if nested:
        assert retained.subagents_cost_usd is None  # The middle agent hasn't handed over its result yet.
        paused_child = await read_child_run(retained, config, paths)
        assert paused_child is not None
        (retained,) = DelegationState.from_metadata(paused_child.metadata).children
    assert retained.cost_usd == pytest.approx(1.1)
    assert retained.subagents_cost_usd == pytest.approx(0.5)
    if not nested:
        assert retained.max_cost_usd == cap
    (pending,) = paused.tools
    call = ApprovalCall(
        tool_call_id=pending.tool_call_id,
        tool_name="calculate",
        invoking_agent=approving_agent,
        toolkit_name="calculator",
        expires_at_ns=2**62,
        arguments_digest=approval_arguments_digest(pending.tool_args),
    )

    result = await resume(
        approval_executor(config, paths),
        paused,
        (call,),
        agent_name="leader",
        identity=identity,
        config=config,
        runtime_paths=paths,
        decisions={call.tool_call_id: True},
    )

    assert isinstance(result, CompletedApprovalRun)
    stored = await read_child_run(retained, config, paths)
    assert stored is not None
    (calculation,) = [tool for tool in stored.tools or () if tool.tool_name == "calculate"]
    assert calculation.result == '{"operation": "addition", "result": 5.0}'
    assert len(approver.requests) == request_count
    if nested:
        assert len(models["child"].requests) == request_count - 1


@pytest.mark.asyncio
@pytest.mark.parametrize("live_budget", [False, True], ids=["standalone", "live-ledger"])
async def test_child_approval_resume_counts_workflow_spend_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    live_budget: bool,
) -> None:
    """Charge the workflow's $0.06 and the child's own $0.05, whether the ledger survives approval or not."""
    paths, identity = _runtime_paths(tmp_path), _identity()
    config = native_delegation_config(
        agents={
            "leader": AgentConfig(display_name="Leader", delegate_to=["child"]),
            "child": AgentConfig(
                display_name="Child",
                tools=["workflow", {"calculator": {"defer": True}}],
                delegate_to=["worker"],
            ),
            "worker": AgentConfig(display_name="Worker"),
        },
        models={"default": priced_model("priced")},
        tool_approval={"rules": [{"match": "calculate", "action": "require_approval"}]},
    )
    config.defaults.allow_shell_without_worker = True
    entity_ids(config, paths)
    monkeypatch.setattr(manager, "background_script_supervision_supported", lambda: True)
    model_identity = ModelIdentity(id="priced", provider="OpenAI")
    cap = 0.15 if live_budget else 0.10
    parent = ScriptedModel(
        [
            calls(tool_call("run_subagent", "delegate", agent_name="child", task="Work", max_cost_usd=cap)),
            answer("Done."),
        ],
        identity=model_identity,
    )
    child = ScriptedModel(
        [
            calls(
                tool_call("workflow_write", "wf", action="start", source="def main(args): return 1"),
                metrics=usage(20_000, 0),
            ),
            calls(_deferred_call("child-add", "calculate", action="add", a=2, b=3), metrics=usage(30_000, 0)),
            answer("Child finished."),
        ],
        identity=model_identity,
    )
    worker = ScriptedModel([answer("Node result", usage(60_000, 0))], identity=model_identity)
    ScriptedAgents({"leader": parent, "child": child, "worker": worker}).install(monkeypatch)
    budget = RunCostBudget(1) if live_budget else None
    with workflow_stack(tmp_path / "workflow") as stack:
        orchestrator = stack.context.orchestrator
        assert orchestrator is not None
        orchestrator.config = config

        def context_with_workflow(*args: Any, **kwargs: Any) -> ToolRuntimeContext:  # noqa: ANN401
            return replace(_delegate_runtime_context(*args, **kwargs), orchestrator=orchestrator)

        monkeypatch.setattr(delegation_helpers, "_delegate_runtime_context", context_with_workflow)
        stack.context = stack.resolver.context = context_with_workflow(config, paths, agent_name="child")
        await stack.open_jobs()
        try:
            with run_cost_budget_scope(budget):
                async with asyncio.TaskGroup() as tasks:
                    lead = tasks.create_task(
                        respond(
                            "leader",
                            "Delegate",
                            config=config,
                            runtime_paths=paths,
                            identity=identity,
                            run_id="p",
                        ),
                    )
                    await stack.until(
                        lambda: (
                            lead.done() or any(row.state is WorkflowRunState.RUNNING for row in stack.store.list_runs())
                        ),
                    )
                    (run,) = stack.store.list_runs()
                    stack.run_id = run.run_id
                    assert run.job_id is None
                    with run_cost_budget_scope(None):
                        assert await stack.result("@0", "agent", {"prompt": "Work", "agent": "worker"}) == "Node result"
                        await stack.finish_attempt(result="Workflow done")
                paused = lead.result()
                assert isinstance(paused, PausedAttempt)
                (call,) = approval_calls_for(paused, default_agent="child", toolkit_names={"calculate": "calculator"})
                result = await resume(
                    approval_executor(config, paths),
                    paused,
                    (call,),
                    agent_name="leader",
                    identity=identity,
                    config=config,
                    runtime_paths=paths,
                    decisions={call.tool_call_id: True},
                )
        finally:
            await stack.close()

    assert isinstance(result, CompletedApprovalRun)
    assert len(child.requests) == (3 if live_budget else 2)
    (retained,) = DelegationState.from_metadata(_stored_parent(config, paths, "p").metadata).children
    stored = await read_child_run(retained, config, paths)
    assert stored is not None
    (calculation,) = [tool for tool in stored.tools or () if tool.tool_name == "calculate"]
    assert calculation.result == '{"operation": "addition", "result": 5.0}'
    assert retained.subagents_cost_usd == pytest.approx(0.06)
    assert retained.cost_usd == pytest.approx(0.11)
    if budget is not None:
        assert budget.child_spend_usd == pytest.approx(0.11)
