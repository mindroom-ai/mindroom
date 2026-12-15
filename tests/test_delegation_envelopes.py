"""Subagent lifecycle regressions through the actual MindRoom response envelope."""

from __future__ import annotations

import asyncio
import json
import threading
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest

from mindroom import ai
from mindroom.config.agent import AgentConfig
from mindroom.config.models import ModelConfig
from mindroom.custom_tools.delegate import DelegateTools
from mindroom.delegation import sessions
from mindroom.delegation.execution import _drive_delegations
from mindroom.delegation.lifecycle import note_child_run_id
from mindroom.delegation.records import DelegationRecordOwner
from mindroom.delegation.state import DelegationState, child_execution_identity
from mindroom.durable_write import write_json_file_durable
from mindroom.llm.errors import ProviderError
from mindroom.llm.runs import RunStatus
from mindroom.response_turn import CompletedApprovalRun, PausedAttempt
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.worker_routing import agent_workspace_root_path
from tests.delegation_helpers import (
    ScriptedAgents,
    _deferred_call,
    _delegate_runtime_context,
    _runtime_paths,
    _saved_approval_calls,
    approval_executor,
    default_delegation_executor,
    native_delegation_config,
    pause_parent,
    respond,
    resume,
    stored_run,
    system_prompts,
)
from tests.fakes.scripted_model import Await, ScriptedModel, ScriptStep, answer, calls, tool_call
from tests.identity_helpers import entity_ids
from tests.test_delegation_audit import _child
from tests.test_delegation_direct_audit import _identity, _only_run

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.delegation.records import DelegationMetadata, DelegationRecordHandle
    from mindroom.delegation.state import DelegationChild
    from mindroom.llm.provider import ModelProvider
    from mindroom.llm.runs import ToolExecution
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity


def _leader_and_child() -> Config:
    return native_delegation_config(
        agents={
            "leader": AgentConfig(display_name="Leader", delegate_to=["child"]),
            "child": AgentConfig(display_name="Child"),
        },
    )


def _child_tools(child: DelegationChild, config: Config, paths: RuntimePaths) -> list[ToolExecution]:
    """Return every tool call the ``child`` agent's store recorded, across its own and its nested runs."""
    store = create_session_storage("child", config, paths, child_execution_identity(child))
    return [
        tool
        for session_id, _updated in store.list_updated_sessions(since=-1)
        for run in store.list_runs(session_id)
        for tool in run.tools or ()
    ]


@pytest.mark.asyncio
async def test_direct_subagent_success_keeps_real_terminal_outcome(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A real child envelope must complete its audit with its actual final response."""
    config = _leader_and_child()
    paths = _runtime_paths(tmp_path)
    entity_ids(config, paths)
    ScriptedAgents({"child": ScriptedModel([answer("Child completed the work.")])}).install(monkeypatch)
    identity = _identity()
    toolkit = DelegateTools(
        "leader",
        paths,
        config,
        agent_workspace_root_path(paths.storage_root, "leader"),
        execution_identity=identity,
        delegation_executor=default_delegation_executor(),
    )

    with tool_runtime_context(_delegate_runtime_context(config, paths, execution_identity=identity)):
        result = await toolkit.run_subagent(agent_name="child", task="Do the work")

    assert "Child completed the work." in result
    run = _only_run(tmp_path)
    assert run["status"] == "completed"
    assert run["output"] == "Child completed the work."
    assert run["error"] is None
    receipts = list(tmp_path.glob("agents/leader/workspace/.mindroom/delegation_receipts/*/*.json"))
    assert len(receipts) == 1
    receipt = json.loads(receipts[0].read_text())
    assert receipt["status"] == "completed"
    assert receipt["subagent_id"] == run["subagent_id"]
    assert f"Subagent ID: {run['subagent_id']}" in result


def _gate_attempt_write(
    monkeypatch: pytest.MonkeyPatch,
    *,
    fail: bool = False,
) -> tuple[asyncio.Event, threading.Event, threading.Event]:
    entered, release, finished = asyncio.Event(), threading.Event(), threading.Event()
    loop = asyncio.get_running_loop()

    def write(path: Path, payload: object, *, strict_atomic_replace: bool) -> None:
        # Skip the initial reservation; gate the first update to the retained turn.
        gated = path.exists() and not finished.is_set()
        try:
            if gated:
                loop.call_soon_threadsafe(entered.set)
                if not release.wait(5):
                    msg = "Attempt write was not released by the event loop"
                    raise TimeoutError(msg)
                if fail:
                    msg = "Attempt publication failed"
                    raise OSError(msg)
            write_json_file_durable(path, payload, strict_atomic_replace=strict_atomic_replace)
        finally:
            if gated:
                finished.set()

    monkeypatch.setattr(sessions, "write_json_file_durable", write)
    return entered, release, finished


@pytest.mark.asyncio
@pytest.mark.parametrize("fail", [False, True], ids=["success", "failure"])
async def test_child_waits_for_publication_without_blocking_the_loop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fail: bool,
) -> None:
    """The loop can run while durable IO is held, but the agent attempt cannot start."""
    config = _leader_and_child()
    paths = _runtime_paths(tmp_path)
    entity_ids(config, paths)
    ScriptedAgents({"child": ScriptedModel([answer("Child completed the work.")])}).install(monkeypatch)
    identity = _identity()
    toolkit = DelegateTools(
        "leader",
        paths,
        config,
        agent_workspace_root_path(paths.storage_root, "leader"),
        execution_identity=identity,
        delegation_executor=default_delegation_executor(),
    )
    start = Mock(wraps=ai._start_agent_run)
    monkeypatch.setattr(ai, "_start_agent_run", start)
    entered, release, finished = _gate_attempt_write(monkeypatch, fail=fail)

    with tool_runtime_context(_delegate_runtime_context(config, paths, execution_identity=identity)):
        task = asyncio.create_task(toolkit.run_subagent(agent_name="child", task="Inspect"))
        try:
            await asyncio.wait_for(entered.wait(), timeout=10)
            assert not finished.is_set(), "The event loop was blocked until the gated write timed out"
            start.assert_not_called()
        finally:
            release.set()
            await task

    assert start.call_count == (0 if fail else 1)
    run = _only_run(tmp_path)
    assert run["status"] == ("failed" if fail else "completed")


@pytest.mark.asyncio
async def test_cancelling_child_publication_drains_the_write(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Cancellation cannot escape the publication await while the accepted write is still pending."""
    paths = _runtime_paths(tmp_path)
    child = _child()
    await sessions.reserve_subagent_turn(child, owner=_identity(), runtime_paths=paths)
    entered, release, _finished = _gate_attempt_write(monkeypatch)
    task = asyncio.create_task(note_child_run_id(child, "new-attempt", paths, model_name="new-model"))
    try:
        await asyncio.wait_for(entered.wait(), timeout=10)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)

    assert task.cancelled()
    retained = await sessions.load_retained_subagent_turn(child, paths)
    assert retained is not None
    assert (retained.run_id, retained.model_name) == ("new-attempt", "new-model")
    assert retained.requested_model_name == "new-model"


@pytest.mark.asyncio
@pytest.mark.parametrize("native", [False, True])
async def test_cancel_during_audit_creation_settles_record_and_receipt(  # noqa: PLR0915
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    native: bool,
) -> None:
    """Cancelling a durable startup write cannot strand an audit without its locator."""
    config = _leader_and_child()
    paths = _runtime_paths(tmp_path)
    entity_ids(config, paths)
    identity = _identity()
    created = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    original_start = DelegationRecordOwner._start

    def delayed_start(
        owner: DelegationRecordOwner,
        metadata: DelegationMetadata,
        *,
        caller_execution_identity: ToolExecutionIdentity | None,
        child_execution_identity: ToolExecutionIdentity | None,
        delegation_id: str | None,
    ) -> DelegationRecordHandle:
        handle = original_start(
            owner,
            metadata,
            caller_execution_identity=caller_execution_identity,
            child_execution_identity=child_execution_identity,
            delegation_id=delegation_id,
        )
        loop.call_soon_threadsafe(created.set)
        if not release.wait(10):
            msg = "Audit creation was not released by the test"
            raise TimeoutError(msg)
        return handle

    async def unused_child(*_args: object, **_kwargs: object) -> str:
        pytest.fail("The child must not start before its audit exists")

    parent = None
    if native:
        parent_model = ScriptedModel([calls(tool_call("run_subagent", "delegate", agent_name="child", task="Inspect"))])
        ScriptedAgents({}, by_session={identity.session_id: parent_model}).install(monkeypatch)
        with tool_runtime_context(_delegate_runtime_context(config, paths, execution_identity=identity)):
            parent = await pause_parent("leader", "Delegate", config=config, runtime_paths=paths, identity=identity)
    monkeypatch.setattr(DelegationRecordOwner, "_start", delayed_start)
    if parent is not None:
        # The parent's run stored its pause; the driver owns the delegation from there.
        operation = _drive_delegations(
            parent.record,
            continue_parent=parent.runner,
            agent_name="leader",
            run_child=unused_child,
            config=config,
            runtime_paths=paths,
            execution_identity=identity,
        )
    else:
        toolkit = DelegateTools(
            "leader",
            paths,
            config,
            agent_workspace_root_path(paths.storage_root, "leader"),
            execution_identity=identity,
            delegation_executor=default_delegation_executor(),
        )
        operation = toolkit.run_subagent(agent_name="child", task="Inspect")
    with tool_runtime_context(_delegate_runtime_context(config, paths, execution_identity=identity)):
        task = asyncio.create_task(operation)
        try:
            await asyncio.wait_for(created.wait(), timeout=10)
            task.cancel()
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    run = _only_run(tmp_path)
    assert run["status"] == "cancelled"
    receipts = list(tmp_path.glob("agents/leader/workspace/.mindroom/delegation_receipts/*/*.json"))
    assert len(receipts) == 1
    assert json.loads(receipts[0].read_text())["status"] == "cancelled"
    if parent is not None:
        retained = parent.store.get_run("parent-run")
        assert retained is not None
        child = DelegationState.from_metadata(retained.metadata).children[0]
        assert child.status == "cancelled"
        assert child.record_locator
    else:
        handle_path = next((paths.storage_root / "subagent_sessions").glob("*.json"))
        child_payload = json.loads(handle_path.read_text())["child"]
        assert child_payload["status"] == "cancelled"
        assert child_payload["record_locator"]


def _provider_unavailable() -> list[ScriptStep]:
    async def fail() -> None:
        msg = "Child provider unavailable."
        raise ProviderError(msg, provider="Synthetic")

    return [Await(fail)]


def _continuation_turns(continuation: str) -> list[list[ScriptStep]]:
    """Script the child's requests for approval, nested work, deferred tools, and failures."""
    turns = [calls(tool_call("calculate", "approved-add", action="add", a=1, b=2))]
    if continuation == "model_switch":
        turns.insert(
            0,
            calls(
                tool_call(
                    "thread_model",
                    "switch-model",
                    action="switch",
                    model_name="alternate",
                    when="after-toolcall",
                ),
            ),
        )
    if continuation == "nested_deferred_tool":
        turns.insert(0, calls(tool_call("run_subagent", "nested", agent_name="child", task="Add then list files")))
    if continuation in {"deferred_tool", "nested_deferred_tool"}:
        turns.append(calls(_deferred_call("list-files", "ls")))
    if continuation == "preparation_error":
        # The continuation after this switch rebuilds the child, whose model preparation then fails.
        turns.append(
            calls(
                tool_call(
                    "thread_model",
                    "switch-model",
                    action="switch",
                    model_name="default",
                    when="after-toolcall",
                ),
            ),
        )
    if continuation == "nested_subagent":
        turns.extend(
            [
                calls(tool_call("run_subagent", "nested", agent_name="child", task="Check the sum")),
                answer("Nested check finished."),
            ],
        )
    if continuation == "nested_deferred_tool":
        turns.append(answer("Nested check finished."))
    turns.append(
        _provider_unavailable() if continuation == "provider_error" else answer("Child finished the requested work."),
    )
    return turns


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("continuation", "approval"),
    [
        ("none", True),
        ("deferred_tool", True),
        ("nested_subagent", True),
        ("nested_deferred_tool", True),
        ("model_switch", True),
        ("provider_error", True),
        ("provider_error", False),
        ("preparation_error", True),
    ],
)
async def test_native_child_finishes_through_its_normal_envelope(  # noqa: PLR0915
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    continuation: str,
    approval: bool,
) -> None:
    """Native children settle real failures and preserve tool results across continuation."""
    config = native_delegation_config(
        agents={
            "leader": AgentConfig(display_name="Leader", delegate_to=["child"]),
            "child": AgentConfig(
                display_name="Child",
                tools=["calculator", {"filesystem": {"defer": True}}, "thread_model"],
                delegate_to=["child"],
            ),
        },
        tool_approval={"rules": [{"match": "calculate", "action": "require_approval"}] if approval else []},
        prompts={"INTERACTIVE_QUESTION_PROMPT": "UNSUPPORTED_INTERACTIVE_MARKER"},
        models={
            "default": ModelConfig(provider="openai", id="default-model"),
            "alternate": ModelConfig(provider="openai", id="alternate-model"),
        },
    )
    paths = _runtime_paths(tmp_path)
    entity_ids(config, paths)
    identity = _identity()
    parent = ScriptedModel(
        [
            calls(tool_call("run_subagent", "delegate", agent_name="child", task="Add then inspect files")),
            answer("Parent finished."),
        ],
    )
    model = ScriptedModel(_continuation_turns(continuation))
    child_models: list[str] = []

    def build(
        _config: Config,
        _paths: RuntimePaths,
        model_name: str,
        execution_identity: ToolExecutionIdentity | None = None,
    ) -> ModelProvider:
        assert execution_identity is not None
        if execution_identity.session_id == identity.session_id:
            return parent
        child_models.append(model_name)
        if continuation == "preparation_error" and len(model.requests) >= 2:
            msg = "Child model preparation failed."
            raise RuntimeError(msg)
        return model

    monkeypatch.setattr("mindroom.providers.registry.build_model_provider", build)
    options = {"config": config, "runtime_paths": paths, "identity": identity}
    reply = await respond("leader", "Delegate", **options, run_id="parent-run")
    paused = stored_run("leader", "parent-run", **options)
    state = DelegationState.from_metadata(paused.metadata)
    if approval:
        assert isinstance(reply, PausedAttempt)
        assert paused.status is RunStatus.paused
        assert {source.toolkit_name for source in state.pending_tool_sources.values()} == {"calculator"}
        approval_calls = _saved_approval_calls(state)
        assert {(call.invoking_agent, call.toolkit_name) for call in approval_calls} == {("child", "calculator")}
        result = await resume(
            approval_executor(config, paths),
            reply,
            approval_calls,
            agent_name="leader",
            **options,
            decisions={call.tool_call_id: True for call in approval_calls},
        )
        assert isinstance(result, CompletedApprovalRun)

    completed = stored_run("leader", "parent-run", **options)
    assert completed.status is RunStatus.completed
    if continuation == "model_switch":
        assert state.children[0].model_name == "alternate"
        assert child_models == ["default", "alternate", "alternate"]
    child_id = state.children[0].delegation_id
    run_path = next(tmp_path.glob(f"agents/child/workspace/.mindroom/delegations/*/{child_id}/run.json"))
    if continuation in {"provider_error", "preparation_error"}:
        settled = DelegationState.from_metadata(completed.metadata).children[0]
        assert settled.status == "failed"
        assert json.loads(run_path.read_text())["status"] == "failed"
        assert settled.result
        assert any("failed" in str(tool.result) for tool in completed.tools or () if tool.tool_name == "run_subagent")
        return
    assert model.turns == []
    assert json.loads(run_path.read_text())["output"] == "Child finished the requested work."
    [approved] = [tool for tool in _child_tools(state.children[0], config, paths) if tool.tool_name == "calculate"]
    assert not approved.is_error
    assert "3" in str(approved.result)
    prompts = system_prompts(model)
    assert prompts
    assert all("UNSUPPORTED_INTERACTIVE_MARKER" not in prompt for prompt in prompts)
    if continuation in {"deferred_tool", "nested_deferred_tool"}:
        events = [
            json.loads(line)
            for event_path in tmp_path.glob("agents/child/workspace/.mindroom/delegations/*/*/events.jsonl")
            for line in event_path.read_text().splitlines()
        ]
        assert any(event["kind"] == "tool_result" and event["data"]["tool_name"] == "ls" for event in events)


@pytest.mark.asyncio
async def test_a_resumed_child_that_answered_after_a_refused_model_switch_is_not_started_again(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A switch the child's call limit refused never ran, so the child's answer after it settles the delegation."""
    config = native_delegation_config(
        agents={
            "leader": AgentConfig(display_name="Leader", delegate_to=["child"]),
            "child": AgentConfig(
                display_name="Child",
                tools=["calculator", "thread_model"],
                max_tool_calls_per_turn=1,
            ),
        },
        tool_approval={"rules": [{"match": "calculate", "action": "require_approval"}]},
        models={
            "default": ModelConfig(provider="openai", id="default-model"),
            "alternate": ModelConfig(provider="openai", id="alternate-model"),
        },
    )
    paths = _runtime_paths(tmp_path)
    entity_ids(config, paths)
    identity = _identity()
    parent = ScriptedModel(
        [
            calls(tool_call("run_subagent", "delegate", agent_name="child", task="Add, then switch models")),
            answer("Parent finished."),
        ],
    )
    model = ScriptedModel(
        [
            calls(tool_call("calculate", "approved-add", action="add", a=1, b=2)),
            calls(
                tool_call(
                    "thread_model",
                    "switch-model",
                    action="switch",
                    model_name="alternate",
                    when="after-toolcall",
                ),
            ),
            answer("Child finished the requested work."),
            answer("Child started over."),
        ],
    )
    child_models: list[str] = []

    def build(
        _config: Config,
        _paths: RuntimePaths,
        model_name: str,
        execution_identity: ToolExecutionIdentity | None = None,
    ) -> ModelProvider:
        assert execution_identity is not None
        if execution_identity.session_id == identity.session_id:
            return parent
        child_models.append(model_name)
        return model

    monkeypatch.setattr("mindroom.providers.registry.build_model_provider", build)
    options = {"config": config, "runtime_paths": paths, "identity": identity}
    reply = await respond("leader", "Delegate", **options, run_id="parent-run")
    assert isinstance(reply, PausedAttempt)
    state = DelegationState.from_metadata(stored_run("leader", "parent-run", **options).metadata)
    approval_calls = _saved_approval_calls(state)
    assert {(call.invoking_agent, call.toolkit_name) for call in approval_calls} == {("child", "calculator")}

    result = await resume(
        approval_executor(config, paths),
        reply,
        approval_calls,
        agent_name="leader",
        **options,
        decisions={call.tool_call_id: True for call in approval_calls},
    )

    assert isinstance(result, CompletedApprovalRun)
    assert len(model.requests) == 3
    assert "alternate" not in child_models
    child_id = state.children[0].delegation_id
    run_path = next(tmp_path.glob(f"agents/child/workspace/.mindroom/delegations/*/{child_id}/run.json"))
    assert json.loads(run_path.read_text())["output"] == "Child finished the requested work."
