"""Native subagents preserve plugin gates across durable approval pauses."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from mindroom.config.agent import AgentConfig, TeamConfig
from mindroom.config.main import Config
from mindroom.delegation.execution import _ChildOutcome
from mindroom.delegation.hooks import before_delegation
from mindroom.delegation.recovery import _cancel_delegations
from mindroom.delegation.sessions import reserve_subagent_turn
from mindroom.delegation.state import DELEGATION_STATE_KEY, RUN_SUBAGENT, DelegationHookState, DelegationState
from mindroom.hooks.context import HookBindings, ToolAfterCallContext, ToolBeforeCallContext
from mindroom.hooks.decorators import hook
from mindroom.hooks.registry import HookRegistry
from mindroom.hooks.types import EVENT_TOOL_AFTER_CALL, EVENT_TOOL_BEFORE_CALL
from mindroom.llm.runs import RunRecord, RunStatus, TeamRunRecord
from mindroom.response_turn import CompletedApprovalRun, PausedAttempt
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.tool_system.plugins import ConfigPlugins
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.worker_routing import serialize_tool_execution_identity
from tests.delegation_helpers import (
    ScriptedAgents,
    _delegate_runtime_context,
    _runtime_paths,
    _saved_approval_calls,
    approval_executor,
    native_delegation_config,
    respond,
    resume,
    stored_run,
)
from tests.fakes.scripted_model import ScriptedModel, answer, calls, tool_call
from tests.identity_helpers import entity_ids
from tests.test_delegation_audit import _child
from tests.test_delegation_direct_audit import _identity, _only_run
from tests.test_tool_hooks import _plugin

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.delegation.state import DelegationChild


def _leader_and_child(**config: object) -> Config:
    return native_delegation_config(
        agents={
            "leader": AgentConfig(display_name="Leader", delegate_to=["child"]),
            "child": AgentConfig(display_name="Child", tools=["calculator"]),
        },
        **config,
    )


@pytest.mark.asyncio
async def test_member_subagent_hooks_keep_live_room_capabilities(tmp_path: Path) -> None:
    """A member's hook keeps the surrounding team's Matrix bindings under its own name."""
    observed: list[tuple[str, str | None, bool]] = []

    @hook(EVENT_TOOL_BEFORE_CALL)
    async def before(context: ToolBeforeCallContext) -> None:
        observed.append((context.agent_name, context.session_id, context.room_state_querier is room_state_querier))

    config = Config(agents={"leader": AgentConfig(display_name="Leader")})
    paths = _runtime_paths(tmp_path)
    identity = _identity()
    room_state_querier = AsyncMock()
    context = replace(
        _delegate_runtime_context(config, paths, execution_identity=identity),
        agent_name="coordinating_team",
        hooks=HookBindings(
            registry=HookRegistry.from_plugins([_plugin("member-policy", [before])]),
            room_state_querier=room_state_querier,
        ),
    )
    with tool_runtime_context(context):
        await before_delegation(
            execution_identity=identity,
            arguments={},
            tool_name=RUN_SUBAGENT,
            config=config,
            runtime_paths=paths,
        )
    assert observed == [("leader", identity.session_id, True)]


@pytest.mark.asyncio
async def test_a_delegated_child_s_calls_tell_their_hooks_the_chat_does_not_show_them(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A child's calls read as hidden, as its turn hides them, while its caller's reply shows the delegation call."""
    seen: list[tuple[str, str, bool]] = []

    @hook(EVENT_TOOL_BEFORE_CALL)
    async def before(context: ToolBeforeCallContext) -> None:
        seen.append((context.agent_name, context.tool_name, context.shown))

    config = _leader_and_child()
    paths = _runtime_paths(tmp_path)
    entity_ids(config, paths)
    identity = _identity()
    parent = ScriptedModel(
        [calls(tool_call("run_subagent", "delegate", agent_name="child", task="Add them")), answer("Parent done")],
    )
    child = ScriptedModel([calls(tool_call("calculate", "add", action="add", a=1, b=2)), answer("Child done")])
    ScriptedAgents({"child": child}, by_session={identity.session_id: parent}).install(monkeypatch)
    registry = HookRegistry.from_plugins([_plugin("call-mirror", [before])])

    answered = await respond(
        "leader",
        "Delegate",
        config=config,
        runtime_paths=paths,
        identity=identity,
        run_id="parent-run",
        hook_registry=registry,
    )

    # The reply shows its own delegation call and none of the child's.
    assert answered == "🔧 `run_subagent` [1]\n\nParent done"
    assert seen == [("leader", "run_subagent", True), ("child", "calculate", False)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "outcome",
    ["blocked", "approved", "cancel", "recovery_cancel", "foreign_hook", "live_cancel", "cancelled_output", "revoke"],
)
async def test_native_subagent_preserves_plugin_call_lifecycle(  # noqa: C901, PLR0912, PLR0915
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    outcome: str,
) -> None:
    """A parent tool has one gate and one terminal observer, even after reconstruction."""
    hook_calls: list[tuple[str, str, str | None]] = []
    after_contexts: list[ToolAfterCallContext] = []

    @hook(EVENT_TOOL_BEFORE_CALL, agents=["leader"])
    async def before(context: ToolBeforeCallContext) -> None:
        if context.tool_name == "run_subagent":
            hook_calls.append(("before", context.agent_name, context.session_id))
            context.arguments["task"] = "Hook mutation must stay isolated"
            if outcome == "blocked":
                context.decline("Subagents disabled by plugin")

    @hook(EVENT_TOOL_AFTER_CALL, agents=["leader"])
    async def after(context: ToolAfterCallContext) -> None:
        if context.tool_name == "run_subagent":
            hook_calls.append(("after", context.agent_name, context.session_id))
            after_contexts.append(context)

    plugin = _plugin("subagent-policy", [before, after])
    registry = HookRegistry.from_plugins([plugin])
    config = _leader_and_child(tool_approval={"rules": [{"match": "calculate", "action": "require_approval"}]})
    paths = _runtime_paths(tmp_path)
    entity_ids(config, paths)
    identity = replace(_identity(), transport_agent_name="leader")
    parent = ScriptedModel(
        [
            calls(tool_call("run_subagent", "delegate", agent_name="child", task="Do original task")),
            answer("Parent done"),
        ],
    )
    child = ScriptedModel([calls(tool_call("calculate", "add", action="add", a=1, b=2)), answer("Child done")])
    ScriptedAgents({"child": child}, by_session={identity.session_id: parent}).install(monkeypatch)
    if outcome in {"live_cancel", "cancelled_output"}:

        async def cancelled(delegated: DelegationChild, **_kwargs: object) -> _ChildOutcome:
            if outcome == "live_cancel":
                raise asyncio.CancelledError
            return _ChildOutcome(
                RunRecord(
                    run_id=delegated.run_id,
                    session_id=delegated.session_id,
                    status=RunStatus.cancelled,
                    content="Child cancelled",
                ),
                {},
            )

        monkeypatch.setattr("mindroom.delegation.execution._execute_child", cancelled)
    options = {"config": config, "runtime_paths": paths, "identity": identity, "hook_registry": registry}
    if outcome == "live_cancel":
        with pytest.raises(asyncio.CancelledError):
            await respond("leader", "Delegate", **options, run_id="parent-run")
    else:
        paused = await respond("leader", "Delegate", **options, run_id="parent-run")
    if outcome in {"approved", "cancel", "recovery_cancel", "foreign_hook", "revoke"}:
        assert isinstance(paused, PausedAttempt)
        assert hook_calls == [("before", "leader", identity.session_id)]
        stored = stored_run("leader", "parent-run", config=config, runtime_paths=paths, identity=identity)
        assert stored.status is RunStatus.paused
        state = DelegationState.from_metadata(stored.metadata)
        assert state.children[0].task == "Do original task"
        if outcome in {"cancel", "recovery_cancel", "foreign_hook"}:
            if outcome == "recovery_cancel":
                monkeypatch.setattr(ConfigPlugins, "hooks", property(lambda _plugins: registry))
            if outcome == "foreign_hook":
                [saved_hook] = state.hooks.values()
                saved_hook.execution_identity["requester_id"] = "@other:example.org"
                stored.metadata = {**(stored.metadata or {}), DELEGATION_STATE_KEY: state.to_dict()}
            context = (
                None
                if outcome == "recovery_cancel"
                else _delegate_runtime_context(config, paths, execution_identity=identity, hook_registry=registry)
            )
            with tool_runtime_context(context):
                for _ in range(2):
                    await _cancel_delegations(
                        stored,
                        parent_run_id=stored.run_id,
                        parent_owners=(identity,),
                        config=config,
                        runtime_paths=paths,
                        reason="Delegation cancelled.",
                    )
            if outcome == "foreign_hook":
                assert hook_calls == [("before", "leader", identity.session_id)]
                assert _only_run(tmp_path)["status"] == "cancelled"
                return
        else:
            if outcome == "revoke":
                config.agents["leader"].delegate_to = []
            approvals = _saved_approval_calls(state)
            result = await resume(
                approval_executor(config, paths),
                paused,
                approvals,
                agent_name="leader",
                **options,
                decisions={call.tool_call_id: True for call in approvals},
            )
            assert isinstance(result, CompletedApprovalRun)

    assert hook_calls == [("before", "leader", identity.session_id), ("after", "leader", identity.session_id)]
    observed = after_contexts[0]
    assert observed.arguments["task"] == "Do original task"
    assert observed.blocked == (outcome == "blocked")
    if outcome == "blocked":
        assert "TOOL CALL DECLINED" in observed.result
        assert not list(tmp_path.glob("agents/child/workspace/.mindroom/delegations/*/*/run.json"))
        assert child.requests == []
        # The parent reads the decline as a failed call, which Claude and Gemini mark as one.
        [declined] = [message for message in parent.requests[-1].messages if message.role == "tool"]
        assert (declined.tool_call_id, declined.content, declined.tool_call_error) == (
            "delegate",
            observed.result,
            True,
        )
    elif outcome == "approved":
        assert "Child done" in observed.result
    else:
        assert _only_run(tmp_path)["status"] == "cancelled"
        if outcome in {"cancel", "recovery_cancel", "live_cancel"}:
            assert isinstance(observed.error, asyncio.CancelledError)


@pytest.mark.asyncio
async def test_team_cancellation_only_calls_hooks_for_their_own_retained_child(tmp_path: Path) -> None:
    """A team member cannot receive a sibling's child result or dispatch a hook from another run."""
    paths = _runtime_paths(tmp_path)
    config = _leader_and_child()
    config.agents["peer"] = AgentConfig(display_name="Peer")
    config.teams = {
        "squad": TeamConfig(display_name="Squad", role="Delegate", agents=["leader", "peer"], mode="coordinate"),
    }
    owner = replace(_identity(), transport_agent_name="squad")
    peer = replace(owner, agent_name="peer")
    observed: list[tuple[str, str | None]] = []

    @hook(EVENT_TOOL_AFTER_CALL)
    async def after(context: ToolAfterCallContext) -> None:
        observed.append((context.agent_name, context.result))

    state = DelegationState()
    for pause_id, parent_run_id, recipient in (
        ("genuine", "team-run", owner),
        ("forged", "team-run", peer),
        ("copied", "other-run", owner),
    ):
        child_id = uuid4().hex
        child = replace(
            _child(),
            subagent_id=child_id,
            delegation_id=child_id,
            parent_requirement_id=pause_id,
            status="completed",
            result=f"{pause_id} result",
        )
        await reserve_subagent_turn(child, owner=owner, runtime_paths=paths, parent_run_id=parent_run_id)
        state.children.append(child)
        state.hooks[pause_id] = DelegationHookState(
            execution_identity=serialize_tool_execution_identity(recipient),
            arguments={"task": child.task},
            started_at=0.0,
        )
    response = TeamRunRecord(run_id="team-run", team_id="squad", metadata={DELEGATION_STATE_KEY: state.to_dict()})
    context = _delegate_runtime_context(
        config,
        paths,
        execution_identity=owner,
        agent_name="squad",
        hook_registry=HookRegistry.from_plugins([_plugin("team-policy", [after])]),
    )
    with tool_runtime_context(context):
        await _cancel_delegations(
            response,
            parent_run_id=response.run_id,
            parent_owners=(replace(owner, agent_name="squad"), owner, peer),
            config=config,
            runtime_paths=paths,
            reason="Team stopped",
        )
    assert observed == [("leader", "genuine result")]


@pytest.mark.asyncio
@pytest.mark.parametrize("revoke", [False, True], ids=["plugin-gate", "authorization-refused"])
async def test_stored_hook_record_never_skips_gated_subagent_plugin_gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    revoke: bool,
) -> None:
    """A planted hook cannot replace the real gate or dispatch an after hook when authorization is refused."""
    hook_calls: list[str] = []

    @hook(EVENT_TOOL_BEFORE_CALL, agents=["leader"])
    async def before(context: ToolBeforeCallContext) -> None:
        if context.tool_name == "run_subagent":
            hook_calls.append("before")
            context.decline("Subagents disabled by plugin")

    @hook(EVENT_TOOL_AFTER_CALL, agents=["leader"])
    async def after(context: ToolAfterCallContext) -> None:
        if context.tool_name == "run_subagent":
            hook_calls.append("after")

    config = _leader_and_child(tool_approval={"default": "require_approval"})
    config.agents["child"].tools = []
    config.agents["other"] = AgentConfig(display_name="Other")
    paths = _runtime_paths(tmp_path)
    entity_ids(config, paths)
    identity = replace(_identity(), transport_agent_name="leader")
    registry = HookRegistry.from_plugins([_plugin("subagent-policy", [before, after])])
    parent = ScriptedModel(
        [calls(tool_call("run_subagent", "delegate", agent_name="child", task="Do task")), answer("Parent done")],
    )
    child = ScriptedModel([answer("Child done")])
    ScriptedAgents({"child": child}, by_session={identity.session_id: parent}).install(monkeypatch)
    options = {"config": config, "runtime_paths": paths, "identity": identity, "hook_registry": registry}

    paused = await respond("leader", "Delegate", **options, run_id="parent-run")
    assert isinstance(paused, PausedAttempt)
    assert hook_calls == []
    store = create_session_storage("leader", config, paths, identity)
    session = store.load_session(identity.session_id)
    assert session is not None
    stored = store.get_run("parent-run")
    assert isinstance(stored, RunRecord)
    assert stored.status is RunStatus.paused
    approvals = _saved_approval_calls(DelegationState.from_metadata(stored.metadata))
    planted = DelegationState.from_metadata(stored.metadata)
    # The delegation call's hooks are kept under the id the driver gave the call.
    pause_id = stored.requirements[0].tool_execution.pause_id
    assert pause_id is not None
    planted.hooks[pause_id] = DelegationHookState(
        execution_identity=serialize_tool_execution_identity(identity),
        arguments={"agent_name": "child", "task": "Do task"},
        started_at=0.0,
        after_called=not revoke,
    )
    stored.metadata = {**(stored.metadata or {}), DELEGATION_STATE_KEY: planted.to_dict()}
    store.save_run(session, stored, record_usage=False)
    if revoke:
        config.agents["leader"].delegate_to = ["other"]
    result = await resume(
        approval_executor(config, paths),
        paused,
        approvals,
        agent_name="leader",
        **options,
        decisions={call.tool_call_id: True for call in approvals},
    )

    assert isinstance(result, CompletedApprovalRun)
    assert hook_calls == ([] if revoke else ["before", "after"])
    completed = stored_run("leader", "parent-run", config=config, runtime_paths=paths, identity=identity)
    assert completed.status is RunStatus.completed
    final_state = DelegationState.from_metadata(completed.metadata)
    assert final_state.children == []
    if revoke:
        assert pause_id not in final_state.hooks
        assert any("Cannot delegate to 'child'" in str(message.content) for message in completed.messages)
    assert not list(tmp_path.glob("agents/child/workspace/.mindroom/delegations/*/*/run.json"))
    assert child.requests == []
