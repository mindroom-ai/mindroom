"""Hidden control outcomes stop real Bash without inventing provider calls."""

# ruff: noqa: ANN001, ANN003, ANN202, ARG001, D103, PLR0915
from __future__ import annotations

import asyncio
import json
import os
import sys
from dataclasses import replace
from typing import TYPE_CHECKING
from uuid import uuid4

import pytest

from mindroom import agents
from mindroom.agent_cli import cli_approval_recovery
from mindroom.agent_cli.approval import CliApprovalCall
from mindroom.agent_cli.delegation import advance_cli_delegation, approval_calls_for_cli_pause
from mindroom.agent_cli.events import stream_cli_events
from mindroom.agent_cli.lifetime import cli_control_calls, response_cli_lifetime
from mindroom.agent_cli.protocol import ContextReadOperation, ToolCallOperation, ToolDescribeOperation
from mindroom.agent_cli.response_owner import bind_response_owner
from mindroom.agent_cli.session import CONFIG_RELOAD_CALL, CliBashWindowRequiredError, CliTurnOwner, TurnToolRegistry
from mindroom.agent_cli.shell_contract import AgentCliShellEnv
from mindroom.ai import run_delegated_child_response
from mindroom.config.agent import AgentConfig
from mindroom.config.approval import ApprovalRuleConfig
from mindroom.config.main import Config
from mindroom.config.models import DefaultsConfig, ModelConfig
from mindroom.config.runtime import validate_config_with_runtime
from mindroom.custom_tools.compact_context import CompactContextTools
from mindroom.custom_tools.memory import MemoryTools
from mindroom.delegation.records import DelegationRecordLocator, DelegationRecordOwner
from mindroom.delegation.sessions import load_retained_subagent_turn
from mindroom.delegation.state import DelegationState
from mindroom.history.types import HistoryScope
from mindroom.interactive import parse_and_format_interactive
from mindroom.llm.events import ReportedCall, ToolCallOrigin, ToolCompleted
from mindroom.llm.runs import RunRecord, RunRequirement, RunStatus
from mindroom.mcp.manager import MCPServerManager
from mindroom.mcp.toolkit import bind_mcp_server_manager
from mindroom.memory.functions import search_agent_memories
from mindroom.prompts import INTERACTIVE_QUESTION_PROMPT
from mindroom.response_turn import (
    PausedAnswer,
    PausedAttempt,
    apply_exact_approval_decisions,
    collect_streamed_response_content,
)
from mindroom.run_storage import RunStorage
from mindroom.session_storage.agent_storage import create_agent_state_storage, create_session_storage
from mindroom.tool_system.agent_tool_calls import AgentToolCallWaiting, DeferredAgentToolkit, execute_agent_tool_call
from mindroom.tool_system.events import CollectedStreamPresentation
from mindroom.tool_system.metadata import get_tool_by_name
from mindroom.tool_system.output_files import ToolOutputFilePolicy
from mindroom.tool_system.plugins import config_plugins
from mindroom.tool_system.runtime_context import get_call_progress_sink, note_call_refusal, tool_runtime_context
from mindroom.tool_system.skills import Skill, SkillsToolkit
from mindroom.tool_system.tool_access import ToolKey
from mindroom.tool_system.tool_function import AdaptedToolkit, ToolGate
from mindroom.tool_system.toolkits import adapt_callable, adapt_toolkit
from mindroom.tool_system.worker_routing import agent_workspace_root_path
from mindroom.turn_continuation import continuation_decision_from_tools
from tests.access_schema_support import with_responder_access
from tests.approval_continuation_helpers import answered_calls, approval_continuation
from tests.delegation_helpers import ScriptedAgents, _delegate_runtime_context, _runtime_paths, registered_report_tool
from tests.fakes.scripted_model import ScriptedModel, answer, calls, tool_call
from tests.identity_helpers import entity_ids
from tests.minimal_agent_fixtures import (  # noqa: F401 - agent_cli_api is a pytest fixture
    agent_cli_api,
    cli_window,
    run_bash_batch,
    settled_receipt,
)
from tests.runtime_fakes import ready_runtime
from tests.runtime_fixture_helpers import bind_runtime_paths
from tests.support.sessions import seed_session_row
from tests.support.turn_inputs import live_turn_tools_for_test
from tests.support.turn_mocks import make_turn_context
from tests.test_agent_tool_calls import _catalog, _toolkit
from tests.test_compact_context import _make_config
from tests.turn_model_helpers import turn_model

if TYPE_CHECKING:
    from collections.abc import Callable

    from mindroom.agent_cli.turn import LiveTurnTools


def _output_policy(catalog) -> ToolOutputFilePolicy:
    """Return the output-file policy of the catalog agent's workspace, as its CLI turn's surface does."""
    runtime = catalog.runtime_context
    workspace = agent_workspace_root_path(runtime.runtime_paths.storage_root, runtime.agent_name)
    return ToolOutputFilePolicy.from_runtime(workspace, runtime.runtime_paths)


def _owner(catalog, **options) -> LiveTurnTools:
    async def authorize(key, arguments):
        return None

    return live_turn_tools_for_test(
        CliTurnOwner(catalog.runtime_context.execution_identity, "turn", "run"),
        catalog=catalog,
        authorize=authorize,
        **({"output_file_policy": _output_policy(catalog)} | options),
    )


def _flagged(
    name: str,
    *entrypoints: Callable[..., object],
    gate: ToolGate | None = None,
    requires_confirmation: bool = False,
    stop_after_tool_call: bool = False,
) -> AdaptedToolkit:
    """Return a toolkit named ``name`` whose functions carry the given gate and stop flag."""
    resolved_gate = gate if gate is not None else (ToolGate.CONFIRM if requires_confirmation else None)
    functions = tuple(
        replace(adapt_callable(entrypoint), gate=resolved_gate, stop_after_call=stop_after_tool_call)
        for entrypoint in entrypoints
    )
    return AdaptedToolkit(name=name, functions=functions, instructions=None)


async def _delegation_catalog(
    tmp_path,
    config,
    paths,
    toolkits,
    *,
    max_tool_calls_per_turn=None,
    approval_handler=None,
):
    """Return a delegating turn's catalog: a stored session, the parent run and its checkpoint, and its requester."""
    entity_ids(config, paths)
    catalog = await _catalog(tmp_path, toolkits, max_tool_calls_per_turn=max_tool_calls_per_turn)
    runtime = _delegate_runtime_context(config, paths)
    runtime = replace(
        runtime,
        agent_name="helper",
        target=replace(runtime.target, session_id="session"),
        cli_approval_handler=approval_handler,
    )
    catalog.authority = runtime
    identity = runtime.execution_identity
    store = create_session_storage("helper", config, paths, identity)
    catalog.store = store
    seed_session_row(store, catalog.session)
    catalog.record = RunRecord(
        run_id="run",
        session_id="session",
        agent_id="helper",
        user_id=identity.requester_id,
        status=RunStatus.running,
    )
    # A delegating CLI call runs inside a Bash call, which first saved the run as its cancelled checkpoint.
    store.save_run(catalog.session, replace(catalog.record, status=RunStatus.cancelled), record_usage=False)
    return catalog, runtime, identity


@pytest.mark.asyncio
@pytest.mark.parametrize("raises", [False, True])
async def test_control_stops_batch_and_settles_admitted_work(tmp_path, raises) -> None:
    sibling_running, control_entered, pending_bash = (asyncio.Event() for _ in range(3))
    switch_id, queued_id = uuid4(), uuid4()
    payload = json.dumps(
        {"tool": "thread_model", "action": "switch", "status": "ok", "model": "next", "when": "after-toolcall"},
    )

    async def thread_model() -> str:
        control_entered.set()
        await pending_bash.wait()
        if raises:
            msg = "switch rejected"
            raise ValueError(msg)
        return payload

    async def mutate() -> str:
        pytest.fail("the control must fence this call")

    async def submit(function, call_id) -> None:
        await owner.operation(
            window=cli_window(),
            operation=ToolCallOperation(operation="tools.call", call_id=call_id, toolkit="control", function=function),
        )

    async def run_shell_command(args: str, tail: int = 100) -> str:
        if args == "switch":
            await sibling_running.wait()
            await submit("thread_model", switch_id)
            await submit("mutate", queued_id)
            return payload
        assert args == "already-running"
        sibling_running.set()
        await control_entered.wait()
        await owner.get_call(str(switch_id), wait=5)
        with pytest.raises(CliBashWindowRequiredError, match="continuation requires a rebuilt tool catalog"):
            await submit("mutate", uuid4())
        return "sibling finished"

    async def authorize(key, arguments) -> None:
        if key.toolkit == "shell" and arguments["args"] == "not-dispatched":
            await control_entered.wait()
            pending_bash.set()  # The controller still holds the catalog lock when this Bash attempts dispatch.

    catalog = await _catalog(
        tmp_path,
        [
            _toolkit("shell", run_shell_command),
            _flagged("control", thread_model, stop_after_tool_call=True),
            _toolkit("control", mutate),
        ],
    )
    catalog.store = create_agent_state_storage("helper", tmp_path)
    owner = live_turn_tools_for_test(
        CliTurnOwner(catalog.runtime_context.execution_identity, "turn", "run"),
        catalog=catalog,
        authorize=authorize,
        output_file_policy=_output_policy(catalog),
    )
    owner.shell_env = AgentCliShellEnv("http://127.0.0.1:9", "test-grant")
    async with asyncio.timeout(5):
        record = await run_bash_batch(owner, "switch", "already-running", "not-dispatched")
    results = record.tools or []
    assert record.content is None  # The control ends the run after its batch.
    assert [item.stop_after_call for item in results] == [True, True, True]
    assert [item.is_error for item in results] == [False, False, True]
    assert [item.result for item in results] == [
        payload,
        "sibling finished",
        "Bash cancelled before dispatch: continuation requires a rebuilt tool catalog.",
    ]
    first, second = [await owner.get_call(str(call_id)) for call_id in (switch_id, queued_id)]
    assert first["status"] == ("failed" if raises else "completed")
    assert first["outcome"] == ("switch rejected" if raises else payload)
    assert second["status"] == "cancelled"
    assert "continuation" in second["outcome"].lower()
    assert second["parent_bash_call_id"] == "bash-0"
    decision = continuation_decision_from_tools(owner.control_calls, original_prompt="task", continuation_count=0)
    assert (None if decision.continuation is None else decision.continuation.model_name) == (None if raises else "next")
    await owner.close()


@pytest.mark.asyncio
async def test_a_later_attempt_never_reads_the_controls_of_an_earlier_run(tmp_path) -> None:
    """The response's owner outlives its attempts, so a control belongs only to the run whose catalog ran it."""
    owner = _owner(await _catalog(tmp_path, []))
    control = ReportedCall("control-call", "thread_model", {}, result="switched")
    owner.control_calls.append(control)
    async with response_cli_lifetime() as lifetime:
        lifetime.register(owner, TurnToolRegistry())
        assert cli_control_calls("run") == (control,)
        # The next attempt retires this catalog, but binds none of its own, as when its CLI is unavailable.
        await lifetime.retire_attempt()
        assert cli_control_calls("next-run") == ()


def _delegation_config(**helper) -> Config:
    return with_responder_access(
        Config(
            agents={
                "helper": AgentConfig(display_name="Helper", delegate_to=["code"], **helper),
                "code": AgentConfig(display_name="Code"),
                "other": AgentConfig(display_name="Other"),
            },
            models={
                "default": ModelConfig(provider="openai", id="gpt-6-astra"),
                "alternate": ModelConfig(provider="anthropic", id="claude-sonnet-5"),
            },
            defaults=DefaultsConfig(tools=[]),
            memory={"backend": "none"},
        ),
        "code",
        users=["@alice:example.org"],
    )


async def run_subagent(agent_name: str, task: str, model: str | None = None) -> str:
    pytest.fail("external raw body")


async def continue_subagent(subagent_id: str, message: str) -> str:
    pytest.fail("external raw body")


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [None, 1])
@pytest.mark.parametrize("model", [None, "alternate"])
@pytest.mark.parametrize(("target", "depth", "allowed"), [("code", 0, True), ("other", 0, False), ("code", 3, False)])
async def test_hidden_delegation_uses_native_child_owner(
    tmp_path,
    monkeypatch,
    target,
    depth,
    allowed,
    limit,
    model,
) -> None:
    config = _delegation_config()
    paths = _runtime_paths(tmp_path)
    ScriptedAgents({"code": ScriptedModel([answer("child done"), answer("child done")])}).install(monkeypatch)
    catalog, _runtime, identity = await _delegation_catalog(
        tmp_path,
        config,
        paths,
        [_flagged("delegate", run_subagent, continue_subagent, gate=ToolGate.DELEGATION)],
        max_tool_calls_per_turn=limit,
    )
    children = []

    async def child_response(child, **kwargs):
        assert not catalog._lock.locked()
        children.append(child)
        return await run_delegated_child_response(child, **kwargs)

    owner = live_turn_tools_for_test(
        CliTurnOwner(identity, "turn", "run"),
        catalog=catalog,
        authorize=_allow,
        output_file_policy=_output_policy(catalog),
        run_child=child_response,
        delegation_depth=depth,
    )
    call_id = uuid4()
    async with owner._window("bash-parent") as window:
        await owner.operation(
            window=window,
            operation=ToolCallOperation(
                operation="tools.call",
                call_id=call_id,
                toolkit="delegate",
                function="run_subagent",
                arguments={"agent_name": target, "task": "work", "model": model},
            ),
        )
    receipt = await owner.get_call(str(call_id))
    # A refused delegation answers as a failed call.
    assert receipt["status"] == ("completed" if allowed else "failed"), receipt
    assert len(children) == int(allowed)
    if allowed:
        delivery = json.loads(receipt["outcome"])
        assert delivery["result"] == "child done"
        assert delivery["receipt"].startswith("Delegation ")
        child = children[0]
        assert child.model_name == (model or "default")
        assert child.parent_tool_call_id == str(call_id)
        assert child.execution_identity["requester_id"] == "@alice:example.org"
        assert catalog.record is not None
        state = DelegationState.from_metadata(catalog.record.metadata)
        assert state.children[0].run_id == child.run_id
        assert catalog.store is not None
        saved = catalog.store.get_run("run")
        assert saved is not None
        assert saved.requirements == []
        followup_id = uuid4()
        async with owner._window("bash-followup") as window:
            await owner.operation(
                window=window,
                operation=ToolCallOperation(
                    operation="tools.call",
                    call_id=followup_id,
                    toolkit="delegate",
                    function="continue_subagent",
                    arguments={"subagent_id": child.subagent_id, "message": "continue work"},
                ),
            )
        continued = await owner.get_call(str(followup_id))
        if limit == 1:
            assert continued["status"] == "failed"
            assert "Tool call limit" in continued["outcome"]
            assert len(children) == 1
        else:
            assert continued["status"] == "completed"
            assert "child done" in continued["outcome"]
            assert len(children) == 2
            assert children[1].model_name == (model or "default")
            assert children[1].session_id == child.session_id
            assert children[1].run_id != child.run_id
            assert children[1].parent_tool_call_id == str(followup_id)
    else:
        assert "Cannot delegate" in receipt["outcome"]
    await owner.close()


async def _allow(key, arguments) -> None:
    return None


@pytest.mark.asyncio
@pytest.mark.parametrize("saved_gate", [True, False])
@pytest.mark.parametrize("approved", [True, False])
async def test_hidden_delegation_never_inherits_an_approval_under_a_reused_call_id(
    tmp_path,
    monkeypatch,
    approved,
    saved_gate,
) -> None:
    """The CLI caller chooses call IDs, so a decision saved under one in the run never decides a new call."""
    config = _delegation_config()
    config.tool_approval.default = "require_approval"
    paths = _runtime_paths(tmp_path)
    ScriptedAgents({"code": ScriptedModel([answer("child done")])}).install(monkeypatch)
    asked = []

    async def decide(paused):
        asked.extend(str(tool.tool_call_id) for tool in paused.tools)
        return tuple(
            apply_exact_approval_decisions(
                paused.requirements,
                answered_calls(asked, approved=approved, reason="denied"),
            ),
        )

    catalog, _runtime, identity = await _delegation_catalog(
        tmp_path,
        config,
        paths,
        [_flagged("delegate", run_subagent, gate=ToolGate.DELEGATION)],
        approval_handler=decide,
    )
    call_id = uuid4()
    # A recovered follow-up turn inherits the run metadata that decided an earlier call under this ID.
    assert catalog.record is not None
    catalog.record.metadata = {"mindroom_delegation": DelegationState(gates={str(call_id): saved_gate}).to_dict()}
    children = []

    async def child_response(child, **kwargs):
        children.append(child)
        return await run_delegated_child_response(child, **kwargs)

    owner = live_turn_tools_for_test(
        CliTurnOwner(identity, "turn", "run"),
        catalog=catalog,
        authorize=_allow,
        output_file_policy=_output_policy(catalog),
        run_child=child_response,
    )

    async def checkpoint(parent):
        assert parent == "bash-parent"

    monkeypatch.setattr(owner.checkpoint, "persist_approval", checkpoint)
    async with owner._window("bash-parent") as window:
        await owner.operation(
            window=window,
            operation=ToolCallOperation(
                operation="tools.call",
                call_id=call_id,
                toolkit="delegate",
                function="run_subagent",
                arguments={"agent_name": "code", "task": "a task nobody approved"},
            ),
        )
    receipt = await owner.get_call(str(call_id))

    assert asked == [str(call_id)]
    assert [child.task for child in children] == (["a task nobody approved"] if approved else [])
    # The requester's denial answers as a failed call.
    assert receipt["status"] == ("completed" if approved else "failed"), receipt
    await owner.close()


@pytest.mark.asyncio
async def test_a_cancel_while_a_delegation_awaits_approval_is_deferred(tmp_path, monkeypatch) -> None:
    """A cancel during a delegate call's approval wait only marks the call, so a sibling's approval still works."""
    config = _delegation_config()
    config.tool_approval.default = "require_approval"
    paths = _runtime_paths(tmp_path)
    ScriptedAgents({"code": ScriptedModel([answer("child done")])}).install(monkeypatch)
    asking = asyncio.Event()
    release = asyncio.Event()
    asked: list[str] = []
    interrupted: list[str] = []

    async def decide(paused):
        ids = [str(tool.tool_call_id) for tool in paused.tools]
        asked.extend(ids)
        if len(asked) == 1:
            asking.set()
            try:
                await release.wait()
            except asyncio.CancelledError:
                interrupted.extend(ids)
                raise
        return tuple(apply_exact_approval_decisions(paused.requirements, answered_calls(ids, approved=True)))

    catalog, _runtime, identity = await _delegation_catalog(
        tmp_path,
        config,
        paths,
        [_flagged("delegate", run_subagent, gate=ToolGate.DELEGATION)],
        approval_handler=decide,
    )
    children = []

    async def child_response(child, **kwargs):
        children.append(child)
        return await run_delegated_child_response(child, **kwargs)

    owner = live_turn_tools_for_test(
        CliTurnOwner(identity, "turn", "run"),
        catalog=catalog,
        authorize=_allow,
        output_file_policy=_output_policy(catalog),
        run_child=child_response,
    )

    async def checkpoint(parent):
        assert parent == "bash-parent"

    monkeypatch.setattr(owner.checkpoint, "persist_approval", checkpoint)

    def delegation(call_id, task: str) -> ToolCallOperation:
        return ToolCallOperation(
            operation="tools.call",
            call_id=call_id,
            toolkit="delegate",
            function="run_subagent",
            arguments={"agent_name": "code", "task": task},
        )

    first_id, second_id = uuid4(), uuid4()
    async with asyncio.timeout(30), owner._window("bash-parent") as window:
        await owner.operation(window=window, operation=delegation(first_id, "cancelled task"))
        await asking.wait()
        await owner.operation(window=window, operation=delegation(second_id, "sibling task"))
        deferred = await owner.cancel_call(str(first_id))
        assert deferred["status"] not in {"cancelled", "failed", "completed"}
        release.set()
    first = await owner.get_call(str(first_id))
    second = await owner.get_call(str(second_id))

    assert interrupted == []
    assert first["status"] == "cancelled", first
    assert second["status"] == "completed", second
    assert asked == [str(first_id), str(second_id)]
    assert [child.task for child in children] == ["sibling task"]
    await owner.close()


@pytest.mark.asyncio
async def test_a_delegated_child_never_reports_on_its_delegate_call_receipt(tmp_path, monkeypatch) -> None:
    """A child's worker progress and named-worker refusal belong to the child's calls, not to the delegate call."""
    config = _delegation_config()
    paths = _runtime_paths(tmp_path)
    ScriptedAgents({"code": ScriptedModel([answer("child done")])}).install(monkeypatch)
    catalog, _runtime, identity = await _delegation_catalog(
        tmp_path,
        config,
        paths,
        [_flagged("delegate", run_subagent, gate=ToolGate.DELEGATION)],
    )
    sinks = []

    async def child_response(child, **kwargs):
        sink = get_call_progress_sink()
        sinks.append(sink)
        if sink is not None:
            sink("starting worker of the child...")
        note_call_refusal()
        # A reported progress message reaches its receipt on the next pass of the loop.
        await asyncio.sleep(0)
        return await run_delegated_child_response(child, **kwargs)

    owner = live_turn_tools_for_test(
        CliTurnOwner(identity, "turn", "run"),
        catalog=catalog,
        authorize=_allow,
        output_file_policy=_output_policy(catalog),
        run_child=child_response,
    )
    call_id = uuid4()
    async with owner._window("bash-parent") as window:
        await owner.operation(
            window=window,
            operation=ToolCallOperation(
                operation="tools.call",
                call_id=call_id,
                toolkit="delegate",
                function="run_subagent",
                arguments={"agent_name": "code", "task": "work"},
            ),
        )
    receipt = await owner.get_call(str(call_id))

    assert sinks == [None]
    assert receipt["status"] == "completed", receipt
    assert receipt["progress"] is None
    assert receipt["error_kind"] is None
    await owner.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["live", "recover", "recover_again", "deny", "cancel", "control"])
async def test_hidden_child_pause_reuses_native_resume(tmp_path, monkeypatch, mode) -> None:  # noqa: C901
    # Delegation records fsync every event; disk flush latency under parallel runs is not under test.
    monkeypatch.setattr(os, "fsync", lambda _descriptor: None)
    paths = _runtime_paths(tmp_path)
    child_ids = []
    reached = asyncio.Event()
    control_payload = '{"tool":"thread_model","action":"switch","status":"ok","model":"next","when":"after-toolcall"}'

    async def thread_model() -> str:
        return control_payload

    with registered_report_tool() as report:
        config = with_responder_access(
            Config(
                agents={
                    "helper": AgentConfig(display_name="Helper", tools=["shell"], delegate_to=["code"]),
                    "code": AgentConfig(display_name="Code", tools=["report"]),
                },
                defaults=DefaultsConfig(tools=[]),
                memory={"backend": "none"},
                tool_approval={"rules": [{"match": "write_report", "action": "require_approval"}]},
            ),
            "code",
            users=["@alice:example.org"],
        )
        code = ScriptedModel(
            [
                calls(tool_call("write_report", "child-write")),
                calls(tool_call("write_report", "child-write-again"))
                if mode == "recover_again"
                else answer("child done"),
            ],
        )
        ScriptedAgents({"helper": ScriptedModel([]), "code": code}).install(monkeypatch)
        approval_ids = []

        async def approve(paused):
            assert report.written == []
            assert paused.approval_agent_name == "code"
            assert paused.toolkit_owners == {("code", "write_report"): "report"}
            # The parent run's model, which the approved child's follow-up continues the parent on.
            assert paused.runtime_model_name == "parent-model"
            approval_ids.extend(str(tool.tool_call_id) for tool in paused.tools)
            if mode == "control":
                switched = await owner.operation(
                    window=next(iter(owner._windows)),
                    operation=ToolCallOperation(
                        operation="tools.call",
                        call_id=uuid4(),
                        toolkit="control",
                        function="thread_model",
                    ),
                )
                await settled_receipt(owner, switched["call_id"])
            return tuple(
                apply_exact_approval_decisions(
                    paused.requirements,
                    answered_calls(approval_ids, approved=mode != "deny", reason="denied"),
                ),
            )

        catalog, runtime, identity = await _delegation_catalog(
            tmp_path,
            config,
            paths,
            [
                _flagged("delegate", run_subagent, gate=ToolGate.DELEGATION),
                _flagged("control", thread_model, stop_after_tool_call=True),
            ],
            approval_handler=approve,
        )
        catalog.run = replace(catalog.run, model_name="parent-model")

        async def child_response(child, **kwargs):
            child_ids.append(
                (child.run_id, child.session_id, child.parent_tool_call_id, child.execution_identity["requester_id"]),
            )
            reached.set()
            if mode == "cancel":
                await asyncio.Event().wait()
            return await run_delegated_child_response(child, **kwargs)

        owner = live_turn_tools_for_test(
            CliTurnOwner(identity, "turn", "run"),
            catalog=catalog,
            authorize=_allow,
            output_file_policy=_output_policy(catalog),
            run_child=child_response,
        )

        async def checkpoint(parent):
            assert parent == "bash-parent"

        monkeypatch.setattr(owner.checkpoint, "persist_approval", checkpoint)
        call_id = uuid4()
        arguments = {"agent_name": "code", "task": "work"}
        if mode in {"recover", "recover_again"}:
            binding = await catalog.bind(ToolKey("delegate", "run_subagent"))
            events = [event async for event in execute_agent_tool_call(binding, str(call_id), arguments)]
            requirement = next(event.requirement for event in events if isinstance(event, AgentToolCallWaiting))
            with tool_runtime_context(catalog.runtime_context):
                for _ in range(2):
                    paused = await advance_cli_delegation(
                        binding,
                        requirement,
                        parent_bash_call_id="bash-parent",
                        delegation_depth=0,
                        refresh_scheduler=None,
                        approval_calls=None,
                        on_event=lambda _event: None,
                        run_child=child_response,
                    )
            assert isinstance(paused, PausedAttempt)
            assert paused.cli_call is not None
            assert paused.toolkit_owners == {("code", "write_report"): "report"}
            assert paused.runtime_model_name == "parent-model"
            pause_id = requirement.tool_execution.pause_id
            assert pause_id is not None
            assert CliApprovalCall.from_dict(paused.cli_call).delegation_pause_id == pause_id
            approved = [
                RunRequirement(replace(waiting.tool_execution, confirmed=True)) for waiting in paused.requirements
            ]
            approval_calls = approval_calls_for_cli_pause(paused, "helper", approved)

            presentation = CollectedStreamPresentation(show_tool_calls=True, track_hidden_tools=True)
            presentation.start_tool(
                requirement.tool_execution.call,
                origin=ToolCallOrigin("bash-parent", "delegate"),
            )
            for tool in paused.tools:
                presentation.start_tool(tool.call, origin=ToolCallOrigin("bash-parent", "report"))
            continuation = approval_continuation(
                continuation_count=2,
                run_id="run",
                session_id="session",
                entity_name="helper",
                room_id=runtime.room_id,
                thread_id=runtime.thread_id,
                requester_id=runtime.requester_id,
                response_event_id="$response",
                state="claimed",
                calls=approval_calls,
                cli_call=paused.cli_call,
            )
            assert catalog.store is not None
            persisted = catalog.store.get_run("run")
            session = catalog.store.load_session("session")
            assert isinstance(persisted, RunRecord)
            assert session is not None
            build = agents.create_agent(
                "helper",
                config,
                paths,
                identity,
                agent_mode="minimal",
                supports_native_tool_approval=True,
                knowledge=None,
                model=turn_model(config, paths, "helper"),
                plugins=config_plugins(config, paths),
            )

            async def authorize_binding(binding):
                return None

            with tool_runtime_context(runtime):
                result = await cli_approval_recovery.continue_cli_approval(
                    build,
                    continuation,
                    CliApprovalCall.from_dict(continuation.cli_call),
                    persisted,
                    RunStorage(catalog.store, session, None),
                    paused_answer=PausedAnswer(
                        text=presentation.final_text(),
                        tool_trace=tuple(presentation.tool_trace),
                    ),
                    runtime_context=runtime,
                    tool_trace_collector=[],
                    authorize=authorize_binding,
                    run_child=child_response,
                    progress=None,
                )
            if mode == "recover_again":
                assert isinstance(result, PausedAttempt)
                assert result.continuation_count == 2
                assert str(result.tools[0].tool_call_id).endswith(":child-write-again")
                assert [entry.type for entry in result.tool_trace] == [
                    "tool_call_started",
                    "tool_call_completed",
                    "tool_call_started",
                ]
                assert [entry.toolkit_name for entry in result.tool_trace] == ["delegate", "report", "report"]
                assert all(entry.parent_bash_call_id == "bash-parent" for entry in result.tool_trace)
            else:
                assert isinstance(result, cli_approval_recovery.CliFollowUpTurn)
                trace = result.presentation.tool_trace
                assert len(trace) == 2
                assert all(entry.type == "tool_call_completed" for entry in trace)
                assert [entry.toolkit_name for entry in trace] == ["delegate", "report"]
                assert all(entry.parent_bash_call_id == "bash-parent" for entry in trace)
                assert trace[1].tool_call_id == approval_calls[0].tool_call_id
                assert trace[1].result_preview is not None
                assert "report written" in trace[1].result_preview
                assert "⏳" not in result.presentation.final_text()
                assert "child done" in result.ctx.transient_enrichment_items[0].text
        else:

            async def run_window():
                async with owner._window("bash-parent") as window:
                    await owner.operation(
                        window=window,
                        operation=ToolCallOperation(
                            operation="tools.call",
                            call_id=call_id,
                            toolkit="delegate",
                            function="run_subagent",
                            arguments=arguments,
                        ),
                    )

            async def source():
                await run_window()
                yield None

            running = asyncio.create_task(
                collect_streamed_response_content(
                    stream_cli_events(source()),
                    presentation=CollectedStreamPresentation(show_tool_calls=True),
                ),
            )
            if mode == "cancel":
                await reached.wait()
                running.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await running
            else:
                async with asyncio.timeout(10):
                    await running
                receipt = await owner.get_call(str(call_id))
                assert receipt["status"] == "completed", receipt
                assert "child done" in receipt["outcome"]
                if mode == "deny":
                    # The child's model is answered with the reason the requester denied its call with.
                    assert [
                        (message.tool_call_id, str(message.content))
                        for message in code.requests[-1].messages
                        if message.role == "tool"
                    ] == [("child-write", "denied")]
                assert len(approval_ids) == 1
                assert approval_ids[0].endswith(":child-write")
                text, trace = running.result()
                child_trace = [entry for entry in trace if entry.tool_name == "write_report"]
                assert len(child_trace) == 1
                assert child_trace[0].type == "tool_call_completed"
                assert child_trace[0].parent_bash_call_id == "bash-parent"
                assert child_trace[0].toolkit_name == "report"
                assert child_trace[0].tool_call_id == approval_ids[0]
                assert "⏳" not in text
        assert report.written == (["written"] if mode in {"live", "recover", "recover_again", "control"} else [])
    assert len(child_ids) == 1
    assert catalog.record is not None
    state_metadata = catalog.record.metadata
    if mode in {"recover", "recover_again"}:
        assert catalog.store is not None
        saved_run = catalog.store.get_run("run")
        assert saved_run is not None
        state_metadata = saved_run.metadata
    child = DelegationState.from_metadata(state_metadata).children[0]
    assert (
        child.run_id,
        child.session_id,
        child.parent_tool_call_id,
        child.execution_identity["requester_id"],
    ) == child_ids[0]
    assert child.parent_tool_call_id == str(call_id)
    assert child.status == ("cancelled" if mode == "cancel" else "paused" if mode == "recover_again" else "completed")
    await owner.close()


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api")
@pytest.mark.parametrize("reload", [False, True], ids=["unchanged", "catalog_reloaded"])
async def test_live_child_pause_settles_when_approval_redispatch_is_refused(tmp_path, monkeypatch, reload) -> None:
    """The old Bash stops on reload only after its hidden child's approval wait is closed."""
    paths = _runtime_paths(tmp_path)
    config = with_responder_access(_delegation_config(tools=["shell"]), "helper", users=["@alice:example.org"])
    config.agents["code"].tools = ["report"]
    config.tool_approval.rules = [ApprovalRuleConfig(match="write_report", action="require_approval")]
    current = config
    code = ScriptedModel([calls(tool_call("write_report", "child-write")), answer("child done")])
    ScriptedAgents({"code": code}).install(monkeypatch)
    call_id = uuid4()

    async def approve(paused):
        nonlocal current
        assert paused.approval_agent_name == "code"
        if reload:
            current = config.model_copy(deep=True)
            current.agents["helper"].max_tool_calls_per_turn = 20
        decisions = answered_calls([tool.tool_call_id for tool in paused.tools], approved=True)
        return tuple(apply_exact_approval_decisions(paused.requirements, decisions))

    async def run_shell_command(args: str, tail: int = 100) -> str:
        await owner.operation(
            window=cli_window(),
            operation=ToolCallOperation(
                operation="tools.call",
                call_id=call_id,
                toolkit="delegate",
                function="run_subagent",
                arguments={"agent_name": "code", "task": args},
            ),
        )
        receipt = await settled_receipt(owner, str(call_id))
        return str(receipt["outcome"])

    with registered_report_tool() as report:
        catalog, runtime, _identity = await _delegation_catalog(
            tmp_path,
            config,
            paths,
            [_toolkit("shell", run_shell_command), _flagged("delegate", run_subagent, gate=ToolGate.DELEGATION)],
            approval_handler=approve,
        )
        catalog.authority = replace(
            runtime,
            orchestrator=ready_runtime(config, paths),
            config_provider=lambda: current,
            turn_id="$turn",
        )
        async with response_cli_lifetime() as lifetime:
            owner = bind_response_owner(
                catalog,
                lifetime=lifetime,
                response_context=make_turn_context(
                    "helper",
                    session_id="session",
                    run_id="run",
                    room_id=runtime.room_id,
                    requester_id=runtime.requester_id,
                ),
                context_documents={},
                output_file_policy=_output_policy(catalog),
                delegation_depth=0,
                refresh_scheduler=None,
                reload_ends_run=True,
                run_child=run_delegated_child_response,
            )

            async def batch():
                yield await run_bash_batch(owner, "work")

            events = [event async for event in stream_cli_events(batch())]
            receipt = await owner.get_call(str(call_id))
        assert report.written == ([] if reload else ["written"])
    assert receipt["status"] == ("failed" if reload else "completed"), receipt
    assert ("configuration was reloaded" if reload else "child done") in str(receipt["outcome"])
    assert [call.tool_name for call in owner.control_calls] == ([CONFIG_RELOAD_CALL] if reload else [])
    assert len(code.requests) == (1 if reload else 2)
    record = events[-1]
    assert isinstance(record, RunRecord)
    assert record.content == (None if reload else "done")
    assert catalog.store is not None
    saved = catalog.store.get_run("run")
    assert isinstance(saved, RunRecord)
    state = DelegationState.from_metadata(saved.metadata)
    assert state.pending_child_id is None
    assert not state.pending_tools
    assert not state.pending_tool_sources
    [child] = state.children
    retained = await load_retained_subagent_turn(child, paths)
    assert retained is not None
    assert child.status == retained.status == ("cancelled" if reload else "completed")
    [hook] = state.hooks.values()
    assert hook.after_called
    handle = await DelegationRecordOwner(config, paths).reopen(DelegationRecordLocator.from_dict(child.record_locator))
    audit = json.loads((handle.child_workspace / handle.scoped_path / "run.json").read_text())
    assert audit["status"] == retained.status
    assert audit["finished_at"]
    closed = [event.call for event in events if isinstance(event, ToolCompleted)]
    assert [(call.tool_name, bool(call.is_error)) for call in closed] == [
        ("write_report", reload),
        ("run_subagent", reload),
    ]


@pytest.mark.asyncio
async def test_live_cli_refuses_and_settles_changed_child_placement(tmp_path, monkeypatch) -> None:
    """A live Bash call must settle the child it cannot resume before answering."""
    paths = replace(_runtime_paths(tmp_path), process_env={"MINDROOM_WORKER_BACKEND": "kubernetes"})
    config = _delegation_config()
    config.agents["code"].tools = ["report"]
    config.agents["code"].thread_workers = True
    config.tool_approval.rules = [ApprovalRuleConfig(match="write_report", action="require_approval")]
    current = config
    code = ScriptedModel([calls(tool_call("write_report", "child-write")), answer("child done")])
    ScriptedAgents({"helper": ScriptedModel([]), "code": code}).install(monkeypatch)

    async def approve(paused):
        nonlocal current
        assert paused.approval_agent_name == "code"
        current = config.model_copy(deep=True)
        current.agents["code"].thread_workers = False
        decisions = answered_calls([tool.tool_call_id for tool in paused.tools], approved=True)
        return tuple(apply_exact_approval_decisions(paused.requirements, decisions))

    async def checkpoint(parent):
        assert parent == "bash-parent"

    with registered_report_tool() as report:
        catalog, runtime, _ = await _delegation_catalog(
            tmp_path,
            config,
            paths,
            [_flagged("delegate", run_subagent, gate=ToolGate.DELEGATION)],
            approval_handler=approve,
        )
        catalog.authority = replace(
            runtime,
            target=replace(runtime.target, source_thread_id="$thread", resolved_thread_id="$thread"),
            config_provider=lambda: current,
        )
        owner = _owner(catalog, run_child=run_delegated_child_response)
        # The test window starts with the Bash checkpoint saved by _delegation_catalog.
        monkeypatch.setattr(owner.checkpoint, "persist_approval", checkpoint)
        call_id = uuid4()
        try:
            async with owner._window("bash-parent") as window:
                await owner.operation(
                    window=window,
                    operation=ToolCallOperation(
                        operation="tools.call",
                        call_id=call_id,
                        toolkit="delegate",
                        function="run_subagent",
                        arguments={"agent_name": "code", "task": "work"},
                    ),
                )
            receipt = await owner.get_call(str(call_id))
            assert receipt["status"] == "failed", receipt
            assert "thread worker placement changed" in receipt["outcome"], receipt
            assert "retry" in receipt["outcome"], receipt
            assert not report.written
            assert len(code.requests) == 1
            assert catalog.store is not None
            saved = catalog.store.get_run("run")
            assert isinstance(saved, RunRecord)
            state = DelegationState.from_metadata(saved.metadata)
            assert state.pending_child_id is None
            assert not state.pending_tools
            [child] = state.children
            retained = await load_retained_subagent_turn(child, paths)
            assert retained is not None
            assert retained.status == "cancelled"
            locator = DelegationRecordLocator.from_dict(child.record_locator)
            handle = await DelegationRecordOwner(config, paths).reopen(locator)
            audit = json.loads((handle.child_workspace / handle.scoped_path / "run.json").read_text())
            assert audit["status"] == "cancelled"
            assert audit["finished_at"]
        finally:
            await owner.close()


@pytest.mark.asyncio
async def test_hidden_memory_write_standard_read_and_live_compaction(tmp_path) -> None:

    config, paths = _make_config(tmp_path)
    config.agents["helper"] = AgentConfig(display_name="Helper", memory_backend="file")
    config.memory.backend = "file"
    bind_runtime_paths(config, paths)
    memory = adapt_toolkit(MemoryTools("helper", config, paths))
    catalog = await _catalog(tmp_path, [memory])
    identity = catalog.runtime_context.execution_identity
    await catalog.prepare(
        [adapt_toolkit(CompactContextTools("helper", config, paths, identity), key="compact_context")],
    )
    binding = await catalog.bind(ToolKey("memory", "memory"))
    events = [
        event
        async for event in execute_agent_tool_call(
            binding,
            "memory-write",
            {"action": "add", "content": "Canonical hidden memory"},
        )
    ]
    assert events[-1].call.result == "Memorized: Canonical hidden memory"
    memories = await search_agent_memories("Canonical hidden", "helper", config, paths, limit=5)
    assert any(item["memory"] == "Canonical hidden memory" for item in memories.results)
    catalog.run.session_state["sentinel"] = "kept"
    original = catalog.run.session_state
    compact_binding = await catalog.bind(ToolKey("compact_context", "compact_context"))
    events = [event async for event in execute_agent_tool_call(compact_binding, "compact", {})]
    assert events[-1].kind == "completed"
    assert "before the next model request in this scope" in events[-1].call.result
    assert HistoryScope(kind="agent", scope_id="helper") in catalog.run.compaction_requests
    assert catalog.run.session_state is original
    assert catalog.run.session_state["sentinel"] == "kept"
    await catalog.close()


@pytest.mark.asyncio
async def test_hidden_unsupported_requirement_never_runs_body(tmp_path) -> None:
    """A call only an outside party could finish is refused, never run, unless it is a delegation."""
    effects = []

    async def unsupported(answer: str) -> str:
        effects.append(answer)
        return answer

    catalog = await _catalog(tmp_path, [_flagged("tools", unsupported, gate=ToolGate.DELEGATION)])
    owner = _owner(catalog)
    with pytest.raises(ExceptionGroup) as error:
        async with owner._window("bash-parent") as window:
            await owner.operation(
                window=window,
                operation=ToolCallOperation(
                    operation="tools.call",
                    call_id=uuid4(),
                    toolkit="tools",
                    function="unsupported",
                    arguments={"answer": "do not run"},
                ),
            )
    assert "unsupported non-confirmation requirement" in str(error.value.exceptions[0])
    assert not effects
    await owner.close()


@pytest.mark.asyncio
async def test_a_waiting_delegation_whose_function_no_longer_delegates_is_refused(tmp_path) -> None:
    """Only a delegate function that still pauses for the delegation driver may advance a waiting delegation."""
    config = _delegation_config()
    paths = _runtime_paths(tmp_path)
    catalog, _runtime, _identity = await _delegation_catalog(
        tmp_path,
        config,
        paths,
        [_flagged("delegate", run_subagent, gate=ToolGate.DELEGATION)],
    )
    binding = await catalog.bind(ToolKey("delegate", "run_subagent"))
    arguments = {"agent_name": "code", "task": "work"}
    events = [event async for event in execute_agent_tool_call(binding, "delegation-call", arguments)]
    requirement = next(event.requirement for event in events if isinstance(event, AgentToolCallWaiting))
    changed = replace(binding, function=replace(binding.function, gate=None))

    with (
        tool_runtime_context(catalog.runtime_context),
        pytest.raises(ValueError, match="not owned by the delegate toolkit"),
    ):
        await advance_cli_delegation(
            changed,
            requirement,
            parent_bash_call_id="bash-parent",
            delegation_depth=0,
            refresh_scheduler=None,
            approval_calls=None,
            on_event=lambda _event: None,
            run_child=run_delegated_child_response,
        )


@pytest.mark.asyncio
async def test_generated_skills_and_deferred_upstream_mcp_keep_live_catalog(tmp_path) -> None:

    skill_dir = tmp_path / "skills" / "local-guide"
    skill_dir.mkdir(parents=True)
    skill = Skill(
        name="local-guide",
        description="Local guide",
        content="Use the original session.",
        source_path=skill_dir,
    )
    skills = adapt_toolkit(SkillsToolkit({skill.name: skill}, workspace_roots={}))
    catalog = await _catalog(tmp_path, [skills], owners={})
    binding = await catalog.bind(ToolKey("agent", "skill"))
    events = [
        event
        async for event in execute_agent_tool_call(
            binding,
            "skill-read",
            {"name": "local-guide"},
        )
    ]
    assert "Use the original session." in events[-1].call.result
    script = tmp_path / "server.py"
    script.write_text(
        'from mcp.server.mcpserver import MCPServer\nserver = MCPServer("echo")\n@server.tool()\ndef echo(text: str) -> str:\n    return "echo:" + text\nserver.run()\n',
    )
    paths = catalog.runtime_context.runtime_paths
    config = validate_config_with_runtime(
        {"mcp_servers": {"echo": {"transport": "stdio", "command": sys.executable, "args": [str(script)]}}},
        paths,
    )
    manager = MCPServerManager(paths)
    bind_mcp_server_manager(manager)
    materialized = []

    async def materialize():
        materialized.append(True)
        await manager.sync_servers(config)
        return adapt_toolkit(
            get_tool_by_name("mcp_echo", paths, worker_target=None, tools=config_plugins(config, paths).tools),
        )

    catalog.add_deferred(DeferredAgentToolkit("upstream", "Echo", materialize))
    assert not materialized
    assert catalog.metadata()[-1]["deferred"] is True
    binding = await catalog.bind(ToolKey("upstream", "echo_echo"))
    events = [event async for event in execute_agent_tool_call(binding, "mcp-call", {"text": "same-owner"})]
    assert events[-1].kind == "completed"
    assert "echo:same-owner" in events[-1].call.result
    assert binding.catalog is catalog
    assert materialized == [True]
    await catalog.close()
    await manager.shutdown()


@pytest.mark.asyncio
async def test_interactive_context_renders_native_question(tmp_path) -> None:
    """The interactive guidance minimal mode reads through the CLI produces questions the reply renders natively."""
    catalog = await _catalog(tmp_path, [])
    owner = _owner(catalog, context={"interactive": INTERACTIVE_QUESTION_PROMPT})
    async with owner._window("interactive") as window:
        guidance = await owner.operation(
            window=window,
            operation=ContextReadOperation(operation="context.read", name="interactive"),
        )
    question = "```interactive" + guidance["text"].split("```interactive", 1)[1].split("```", 1)[0] + "```"
    rendered = parse_and_format_interactive(question, extract_mapping=True)
    assert "Fast and automated" in rendered.formatted_text
    assert rendered.interactive_metadata is not None
    assert rendered.interactive_metadata.option_map["1"]
    await owner.close()


@pytest.mark.asyncio
async def test_control_fences_deferred_materialization_waiting_for_catalog(tmp_path) -> None:

    entered = asyncio.Event()
    release = asyncio.Event()
    materialized = []

    async def thread_model() -> str:
        entered.set()
        await release.wait()
        return '{"tool":"thread_model","action":"switch","status":"ok","model":"next","when":"after-toolcall"}'

    catalog = await _catalog(tmp_path, [_flagged("control", thread_model, stop_after_tool_call=True)])

    async def late() -> str:
        return "must not run"

    async def materialize():
        materialized.append(True)
        return _toolkit("late", late)

    catalog.add_deferred(DeferredAgentToolkit("late", "Deferred", materialize))
    owner = _owner(catalog)
    async with owner._window("bash-parent") as window:
        switch_call = await owner.operation(
            window=window,
            operation=ToolCallOperation(
                operation="tools.call",
                call_id=uuid4(),
                toolkit="control",
                function="thread_model",
            ),
        )
        await entered.wait()
        describe = asyncio.create_task(
            owner.operation(
                window=window,
                operation=ToolDescribeOperation(operation="tools.describe", toolkit="late", function="late"),
            ),
        )
        await owner.operation(
            window=window,
            operation=ToolCallOperation(operation="tools.call", call_id=uuid4(), toolkit="late", function="late"),
        )
        await asyncio.sleep(0)
        release.set()
        await settled_receipt(owner, switch_call["call_id"])
        # The fence rejects calls from every window, even one whose command is still running.
        with pytest.raises(CliBashWindowRequiredError, match="continuation requires a rebuilt tool catalog"):
            await owner.operation(
                window=window,
                operation=ToolCallOperation(operation="tools.call", call_id=uuid4(), toolkit="late", function="late"),
            )
    with pytest.raises(ValueError, match="continuation"):
        await describe
    assert materialized == []
    await owner.close()
