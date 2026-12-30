"""Rejected inline subagent calls settle their visible Matrix tool traces."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import pytest

from mindroom.config.agent import AgentConfig, AgentPrivateConfig
from mindroom.hooks.decorators import hook
from mindroom.hooks.registry import HookRegistry
from mindroom.hooks.types import EVENT_TOOL_AFTER_CALL, EVENT_TOOL_BEFORE_CALL
from mindroom.private_storage.private_instance_identity_store import private_instances_for_agent
from mindroom.response_turn import CompletedApprovalRun, PausedAttempt
from tests.delegation_helpers import (
    ScriptedAgents,
    _delegate_runtime_context,
    _runtime_paths,
    approval_calls_for,
    approval_executor,
    inline_delegation_config,
    respond,
    resume,
)
from tests.fakes.scripted_model import ScriptedModel, answer, calls, tool_call
from tests.identity_helpers import entity_ids, fixture_entity_matrix_id
from tests.test_delegation_direct_audit import _identity
from tests.test_tool_hooks import _plugin

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.hooks.context import ToolAfterCallContext, ToolBeforeCallContext


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("rejection", "expected_result"),
    [
        ("arguments", "Input should be a valid string"),
        ("authorization", "Cannot delegate to 'child'"),
        ("policy", "Not approved by requester"),
        ("plugin", "Subagents disabled by plugin"),
        ("private", "Cannot delegate to 'child': a private agent runs only for a person or bot account."),
    ],
)
async def test_rejected_subagent_closes_streaming_tool_trace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    rejection: str,
    expected_result: str,
) -> None:
    """Every rejection must deliver its result through the real stream presentation, answering the call as failed."""
    config = inline_delegation_config(
        agents={
            "leader": AgentConfig(display_name="Leader", delegate_to=["child"]),
            "child": AgentConfig(
                display_name="Child",
                private=AgentPrivateConfig(per="user") if rejection == "private" else None,
            ),
        },
        tool_approval={
            "rules": [{"match": "run_subagent", "action": "require_approval"}] if rejection == "policy" else [],
        },
    )
    if rejection == "authorization":
        config.agents["leader"].delegate_to = ["leader"]
    paths = _runtime_paths(tmp_path)
    entity_ids(config, paths)
    identity = _identity()
    if rejection == "private":
        # A shared agent's turn without a human requester, such as its automation, runs as the agent's own account.
        leader_id = fixture_entity_matrix_id("leader", config.get_domain(paths), paths).full_id
        identity = replace(identity, requester_id=leader_id)

    @hook(EVENT_TOOL_BEFORE_CALL)
    async def before(context: ToolBeforeCallContext) -> None:
        if rejection == "plugin":
            context.decline("Subagents disabled by plugin")

    registry = HookRegistry.from_plugins([_plugin("subagent-policy", [before])])
    task = 42 if rejection == "arguments" else "Do work"
    parent_model = ScriptedModel(
        [calls(tool_call("run_subagent", "delegate", agent_name="child", task=task)), answer("Parent done")],
    )
    child_model = ScriptedModel([])
    ScriptedAgents({"child": child_model}, by_session={identity.session_id: parent_model}).install(monkeypatch)

    result = await respond(
        "leader",
        "Delegate",
        config=config,
        runtime_paths=paths,
        identity=identity,
        hook_registry=registry,
    )
    if rejection == "policy":
        assert isinstance(result, PausedAttempt)
        calls_for_pause = approval_calls_for(result, default_agent="leader", toolkit_names={"run_subagent": "delegate"})
        finished = await resume(
            approval_executor(config, paths),
            result,
            calls_for_pause,
            agent_name="leader",
            identity=identity,
            config=config,
            runtime_paths=paths,
            decisions={"delegate": False},
        )
        assert isinstance(finished, CompletedApprovalRun)
        result = finished.response_text
    assert isinstance(result, str)
    assert result.endswith("Parent done")
    [refused] = [message for message in parent_model.requests[-1].messages if message.role == "tool"]
    assert expected_result in str(refused.content)
    assert refused.tool_call_error is True
    assert result.count("🔧 `run_subagent`") == 1
    assert child_model.requests == []
    assert not list(tmp_path.glob("agents/child/workspace/.mindroom/delegations/*/*/run.json"))
    assert private_instances_for_agent(paths.storage_root, "child", "user") == ()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("rejection", "expected_result"),
    [
        ("plugin", "[TOOL CALL DECLINED]\nTool: run_subagent\nReason: Subagents disabled by plugin"),
        ("policy", "Not approved by requester"),
    ],
)
async def test_a_refused_subagent_call_answers_with_its_refusal_instead_of_its_output_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    rejection: str,
    expected_result: str,
) -> None:
    """A refusal after the output path was accepted writes no file; the model reads the refusal as a failed call."""
    config = inline_delegation_config(
        agents={
            # A private leader has the workspace that output redirection writes to.
            "leader": AgentConfig(display_name="Leader", delegate_to=["child"], private=AgentPrivateConfig(per="user")),
            "child": AgentConfig(display_name="Child"),
        },
        tool_approval={
            "rules": [{"match": "run_subagent", "action": "require_approval"}] if rejection == "policy" else [],
        },
    )
    paths = _runtime_paths(tmp_path)
    entity_ids(config, paths)
    identity = _identity()
    observed: list[object] = []

    @hook(EVENT_TOOL_BEFORE_CALL)
    async def before(context: ToolBeforeCallContext) -> None:
        if rejection == "plugin":
            context.decline("Subagents disabled by plugin")

    @hook(EVENT_TOOL_AFTER_CALL)
    async def after(context: ToolAfterCallContext) -> None:
        observed.append(context.result)

    context = _delegate_runtime_context(
        config,
        paths,
        execution_identity=identity,
        hook_registry=HookRegistry.from_plugins([_plugin("subagent-policy", [before, after])]),
    )
    parent_model = ScriptedModel(
        [
            calls(
                tool_call(
                    "run_subagent",
                    "delegate",
                    agent_name="child",
                    task="Write the report",
                    mindroom_output_path="report.txt",
                ),
            ),
            answer("Parent done"),
        ],
    )
    child_model = ScriptedModel([])
    ScriptedAgents({"child": child_model}, by_session={identity.session_id: parent_model}).install(monkeypatch)

    result = await respond(
        "leader",
        "Delegate",
        config=config,
        runtime_paths=paths,
        identity=identity,
        hook_registry=context.hooks.registry,
    )
    if rejection == "policy":
        assert isinstance(result, PausedAttempt)
        calls_for_pause = approval_calls_for(result, default_agent="leader", toolkit_names={"run_subagent": "delegate"})
        result = await resume(
            approval_executor(config, paths),
            result,
            calls_for_pause,
            agent_name="leader",
            identity=identity,
            config=config,
            runtime_paths=paths,
            decisions={call.tool_call_id: False for call in calls_for_pause},
        )
        assert isinstance(result, CompletedApprovalRun)
    else:
        assert isinstance(result, str)

    [refused] = [message for message in parent_model.requests[-1].messages if message.role == "tool"]
    assert str(refused.content).startswith(expected_result)
    assert refused.tool_call_error is True
    assert not list(tmp_path.rglob("report.txt"))
    assert child_model.requests == []
    if rejection == "plugin":
        assert len(observed) == 1
        assert str(observed[0]).startswith(expected_result)
