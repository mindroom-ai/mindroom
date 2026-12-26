"""Shared framework wait metadata remains outside application arguments."""

from __future__ import annotations

import asyncio
import json
from contextlib import nullcontext
from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock

import pytest

from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.config.models import BackgroundToolJobsConfig
from mindroom.custom_tools.attachments import AttachmentTools
from mindroom.custom_tools.calculator import CalculatorTools
from mindroom.custom_tools.chat_ui import ChatUITools
from mindroom.custom_tools.dynamic_tools import DynamicToolsToolkit
from mindroom.custom_tools.filesystem import FilesystemTools
from mindroom.custom_tools.job import JobTools
from mindroom.custom_tools.subagent_parent import SubagentParentTools
from mindroom.custom_tools.workflow_peers import WorkflowPeerTools
from mindroom.delegation.state import STEER_SUBAGENT
from mindroom.llm.provider import ToolSpec
from mindroom.llm.runs import RunStatus
from mindroom.participation import ParticipationGate
from mindroom.shell import policy as shell_policy
from mindroom.tool_jobs.approvals import ToolJobApproval
from mindroom.tool_jobs.background_after import background_after_schema, service_schema
from mindroom.tool_jobs.control import JobControl, job_control_context
from mindroom.tool_jobs.execution import _project_definitions, approval_can_run_as_job, offered_definitions, wait_mode
from mindroom.tool_jobs.instances import background_runtime_scope, pin_background_tool_jobs
from mindroom.tool_jobs.notices import JobNotices, job_notice_context, turn_start_job_context_messages
from mindroom.tool_jobs.resources import execution_resources
from mindroom.tool_jobs.results import encode_tool_result
from mindroom.tool_jobs.runtime import ManagedJobToolkit, register_background_runtime
from mindroom.tool_system.agent_tool_calls import cli_dispatch_scope
from mindroom.tool_system.authoring import Toolkit
from mindroom.tool_system.construction import ToolConstruction
from mindroom.tool_system.dynamic_toolkits import DeferredToolkit, ToolDeferral
from mindroom.tool_system.invocation import ToolCallContext, run_tool_call
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.tool_access import tool_definition
from mindroom.tool_system.tool_function import BoundToolRun, ToolGate
from mindroom.tools.shell import shell_tools
from tests.delegation_helpers import _delegate_runtime_context, _runtime_paths
from tests.fakes.scripted_model import ScriptedModel, answer, calls, tool_call
from tests.tool_job_helpers import (
    JOB_TEST_TIMEOUT,
    call_job_tool,
    job_actor,
    job_tool,
    run_job_turn,
    saved_jobs,
    tool_job_runtime,
    toolkit_job_tools,
    wait_for_status,
)

if TYPE_CHECKING:
    from pathlib import Path

    from pytest_mock import MockerFixture

    from mindroom.shell.local_sandbox import LocalSandboxMode
    from mindroom.tool_jobs.execution_authority import JobTool
    from mindroom.tool_system.invocation import ToolCall, ToolNext
    from mindroom.tool_system.runtime_context import ToolRuntimeContext
    from tests.tool_job_helpers import ProcessRuntime


async def _managed_context(tmp_path: Path) -> tuple[ToolRuntimeContext, ProcessRuntime]:
    """A reply's context in a conversation whose calls can become jobs, with that runtime registered."""
    paths = _runtime_paths(tmp_path)
    context = _delegate_runtime_context(Config(agents={"leader": AgentConfig(display_name="Leader")}), paths)
    runtime = await tool_job_runtime(tmp_path)
    pin_background_tool_jobs(context.config, paths)
    register_background_runtime(paths, runtime)
    return context, runtime


@pytest.mark.asyncio
@pytest.mark.parametrize("depth", [0, 1])
async def test_application_background_after_collision_fails_before_execution(tmp_path: Path, depth: int) -> None:
    """An application argument cannot silently become runtime metadata, including in nested calls."""
    invoked = []

    async def application(background_after: int = 7) -> str:
        invoked.append(background_after)
        return str(background_after)

    context, runtime = await _managed_context(tmp_path)
    owner = context.execution_identity
    actor = job_actor(job_tool(application), depth=depth)
    model = ScriptedModel([calls(tool_call("application", "collision", background_after=None)), answer("done")])
    try:
        async with execution_resources():
            with tool_runtime_context(context):
                record = await run_job_turn(actor, model)
        [schema] = model.requests[0].tools
        assert schema.parameters["properties"]["background_after"]["type"] == "integer"
        [tool] = record.tools
        assert tool.is_error
        assert "exclude_toolkits" in str(tool.result)
        assert invoked == []
        assert await runtime.list_jobs(owner=owner, depth=depth) == []
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_shared_schema_adds_optional_wait_without_changing_application_schema(tmp_path: Path) -> None:
    """A managed function's definition offers the optional wait budget; its own schema and the job controls' stay."""

    def application(value: str) -> str:
        return value

    context, runtime = await _managed_context(tmp_path)
    controls = toolkit_job_tools(
        JobTools(context.runtime_paths),
        authored_name="job",
    )
    tool = job_tool(application)
    actor = job_actor(tool, *controls.values())
    model = ScriptedModel([answer("done")])
    try:
        async with execution_resources():
            with tool_runtime_context(context):
                await run_job_turn(actor, model)
        offered = {definition.name: definition for definition in model.requests[0].tools}
        schema = offered["application"].parameters
        assert schema["properties"]["background_after"] == background_after_schema(None)
        assert "service" not in schema["properties"]
        assert "background_after" not in schema["required"]
        assert "background_after" not in tool.function.parameters["properties"]
        # The job controls keep their own wait_timeout, and gain no background_after.
        control_schema = offered["job"].parameters
        assert control_schema == controls["job"].function.parameters
        assert "background_after" not in control_schema["properties"]
        assert "omit `wait_timeout` (null)" in control_schema["properties"]["wait_timeout"]["description"]
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("depth", [0, 1], ids=["top-level", "subagent"])
@pytest.mark.parametrize("local_sandbox", ["off", "read_only"])
async def test_shell_description_matches_its_projected_wait_schema(
    tmp_path: Path,
    depth: int,
    local_sandbox: LocalSandboxMode,
) -> None:
    """The request describes only the shell lifecycle it gets, even with named workers or a local sandbox."""
    context, runtime = await _managed_context(tmp_path)
    toolkit = shell_tools()(
        runtime_paths=context.runtime_paths,
        local_sandbox=local_sandbox,
        named_workers=local_sandbox == "off",
    )
    shell = toolkit_job_tools(toolkit, authored_name="shell")["run_shell_command"]
    try:
        async with execution_resources():
            with tool_runtime_context(context):
                [definition] = offered_definitions(job_actor(shell, depth=depth), (shell.function.definition(),))
        description = definition.description or ""
        guidance = "Omit `kill_after` (null) unless the command may hang; setting it hard-kills the command."
        assert (guidance in description) == (depth == 0 or local_sandbox == "off")
        assert ("mindroom_output_path" in description) == (local_sandbox == "off")
        if depth == 0:
            assert definition.parameters["properties"]["background_after"] == background_after_schema(120.0)
            assert definition.parameters["properties"]["service"] == service_schema()
            assert "`job_id`" in description
            assert "no `nohup`" in description
            assert not any(text in description for text in ("PID", "wait/stop", "turn ends"))
        else:
            assert "background_after" not in definition.parameters["properties"]
            assert "service" not in definition.parameters["properties"]
            assert not any(text in description for text in ("background_after", "job_id", "job handle"))
            if local_sandbox == "off":
                foreground_note = "Outside a managed shell job, turn-scoped calls wait up to 120s in the foreground."
                assert foreground_note in description
                assert "PID/log/wait/stop" in description
                assert "turn ends" in description
            else:
                stop_note = "Outside a managed shell job, the command stops at `kill_after` if set, otherwise at 120s."
                assert stop_note in description
                assert "Set `kill_after` above 120s for commands that need longer in that case." in description
                assert "don't detach" in description
                assert "PID" not in description
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(("depth", "inline_only"), [(0, False), (1, False), (0, True)])
async def test_portable_search_projects_the_deferred_shell_for_its_caller(
    tmp_path: Path,
    depth: int,
    inline_only: bool,
) -> None:
    """A search running as a job still describes what its caller can do, not what the job can do."""
    context, runtime = await _managed_context(tmp_path)
    toolkit = shell_tools()(runtime_paths=context.runtime_paths)
    shell = toolkit_job_tools(toolkit, authored_name="shell")["run_shell_command"]
    deferred = DeferredToolkit(ToolDeferral("shell", "Command execution", None), (shell.function,))
    search = DynamicToolsToolkit(deferred_toolkits=lambda: (deferred,))
    actor = replace(
        job_actor(shell, *toolkit_job_tools(search, authored_name="dynamic_tools").values(), depth=depth),
        inline_only=inline_only,
    )
    try:
        async with execution_resources():
            with tool_runtime_context(context):
                [offered] = offered_definitions(actor, (shell.function.definition(),))
                result = await call_job_tool(actor, "tool_search", {"query": "run_shell_command"})
        [match] = json.loads(result.content)["matches"]
        assert match == {**tool_definition(offered), "toolkit": "shell"}
        assert ("background_after" in match["parameters"]["properties"]) == (depth == 0 and not inline_only)
        assert ("service" in match["parameters"]["properties"]) == (depth == 0 and not inline_only)
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_the_participation_decision_offers_the_wait_budget_the_reply_offers(tmp_path: Path) -> None:
    """The job definitions project before the participation gate decides, so the decision sends the reply's tools.

    The decision is the reply's request plus the decision prompt, so with job starts enabled both carry the
    optional ``background_after`` of the actor's managed function.
    """

    def application(value: str) -> str:
        return value

    context, runtime = await _managed_context(tmp_path)
    actor = job_actor(job_tool(application))
    model = ScriptedModel([answer('{"action":"respond","reason":"Asked to start."}'), answer("done")])
    try:
        async with execution_resources():
            with tool_runtime_context(context):
                await run_job_turn(actor, model, participation=ParticipationGate())
        decision, reply = model.requests
        assert decision.tools == reply.tools
        [schema] = reply.tools
        assert schema.parameters["properties"]["background_after"] == background_after_schema(None)
    finally:
        await runtime.shutdown()


def test_a_strict_definition_requires_the_wait_budget_and_a_declared_one_stays() -> None:
    """A strict schema requires every property; a function's own background_after keeps its authored schema."""
    strict = ToolSpec(
        name="strict",
        description=None,
        parameters={"type": "object", "properties": {}},
        strict=True,
    )
    declared = ToolSpec(
        name="declared",
        description=None,
        parameters={"type": "object", "properties": {"background_after": {"type": "integer"}}},
        strict=None,
    )

    projected = _project_definitions((strict, declared), {"strict": None, "declared": None}, service_tools={"strict"})

    assert projected[0].parameters == {
        "type": "object",
        "properties": {"background_after": background_after_schema(None), "service": service_schema()},
        "required": ["background_after", "service"],
    }
    assert projected[1] is declared
    assert strict.parameters == {"type": "object", "properties": {}}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "arguments",
    [{}, {"background_after": None}, {"background_after": 0}, {"background_after": 0.01}],
)
async def test_wait_metadata_never_reaches_callable_or_hook(tmp_path: Path, arguments: dict[str, object]) -> None:
    """A real no-keyword callable executes once and bounded waits return without cancellation."""
    invoked = []
    hooked = []
    gate, entered = asyncio.Event(), asyncio.Event()

    async def application(service: str) -> str:
        invoked.append(service)
        entered.set()
        await gate.wait()
        return "finished"

    async def before(call: ToolCall, call_next: ToolNext) -> object:
        hooked.append(call.arguments)
        return await call_next(call.arguments)

    context, runtime = await _managed_context(tmp_path)
    owner = context.execution_identity
    actor = job_actor(job_tool(application))
    sent = {**arguments, "service": "web"}
    try:
        async with execution_resources():
            with tool_runtime_context(context):
                waiting = asyncio.create_task(call_job_tool(actor, "application", sent, middleware=(before,)))
                if arguments.get("background_after") is None:
                    await asyncio.wait_for(entered.wait(), JOB_TEST_TIMEOUT)
                    assert not waiting.done()
                    gate.set()
                    outcome = await asyncio.wait_for(waiting, JOB_TEST_TIMEOUT)
                    assert outcome.content == "finished"
                else:
                    outcome = await asyncio.wait_for(waiting, JOB_TEST_TIMEOUT)
                    handle = json.loads(outcome.content)
                    assert handle["status"] == "running"
                    gate.set()
                    completed = await runtime.wait(handle["job_id"], owner=owner, depth=0)
                    assert completed.job.result == "finished"
                assert invoked == ["web"]
                assert hooked == [{"service": "web"}]
                assert sent == {**arguments, "service": "web"}
                jobs = await runtime.list_jobs(owner=owner, depth=0)
                assert jobs[0].adapter["arguments"] == encode_tool_result(sent)
                assert "service" not in jobs[0].adapter
    finally:
        gate.set()
        await runtime.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("arguments", [{}, {"background_after": None}])
async def test_a_shell_job_without_a_wait_budget_holds_its_reply_only_as_long_as_a_command_outside_a_job_runs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    arguments: dict[str, object],
) -> None:
    """A shell command whose length the model misjudged continues in the background instead of holding the reply."""
    gate = asyncio.Event()

    async def run_shell_command(args: str) -> str:
        await gate.wait()
        return args

    monkeypatch.setattr(shell_policy, "_DEFAULT_RUN_TIMEOUT_SECONDS", 0.01)
    context, runtime = await _managed_context(tmp_path)
    owner = context.execution_identity
    actor = job_actor(job_tool(run_shell_command, authored_name="shell"))
    model = ScriptedModel([calls(tool_call("run_shell_command", "call", args="slow", **arguments)), answer("done")])
    try:
        async with execution_resources():
            with tool_runtime_context(context):
                record = await asyncio.wait_for(run_job_turn(actor, model), JOB_TEST_TIMEOUT)
                [schema] = model.requests[0].tools
                assert schema.parameters["properties"]["background_after"] == background_after_schema(0.01)
                [tool] = record.tools
                handle = json.loads(str(tool.result))
                assert handle["status"] == "running"
                gate.set()
                completed = await runtime.wait(handle["job_id"], owner=owner, depth=0)
                assert completed.job.result == "slow"
    finally:
        gate.set()
        await runtime.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "value", "error"),
    [
        ("managed", "true", "service must be a boolean"),
        ("managed", 1, "service must be a boolean"),
        ("managed", [], "service must be a boolean"),
        ("nested", True, "requires a managed top-level"),
        ("inline", True, "requires a managed top-level"),
        ("disabled", True, "requires a managed top-level"),
        ("unsandboxed", True, "not supported for run_unsandboxed_shell_command"),
    ],
)
async def test_invalid_service_is_refused_before_job_admission_or_approval(
    tmp_path: Path,
    mode: str,
    value: object,
    error: str,
) -> None:
    """Even a model call that needs inline approval must not proceed with unsupported service intent."""
    context, runtime = await _managed_context(tmp_path)
    toolkit = shell_tools()(runtime_paths=context.runtime_paths, local_sandbox="read_only")
    name = "run_unsandboxed_shell_command" if mode == "unsandboxed" else "run_shell_command"
    tool = toolkit_job_tools(toolkit, authored_name="shell")[name]
    entrypoint = AsyncMock(return_value="unreachable")
    gate = ToolGate.POLICY if mode == "disabled" else tool.function.gate
    tool = replace(tool, function=replace(tool.function, entrypoint=entrypoint, gate=gate))
    actor = replace(job_actor(tool, depth=int(mode == "nested")), inline_only=mode == "inline")
    model = ScriptedModel([calls(tool_call(name, "call", args="true", service=value)), answer("done")])
    runtime_scope = background_runtime_scope(context.runtime_paths, None) if mode == "disabled" else nullcontext()
    try:
        async with execution_resources():
            with tool_runtime_context(context), runtime_scope:
                record = await run_job_turn(actor, model)
                result = await call_job_tool(actor, name, {"args": "true", "service": value})
        [tool_call_record] = record.tools
        assert tool_call_record.is_error
        assert error in str(tool_call_record.result)
        assert result.is_error
        assert error in result.content
        assert ("service" in model.requests[0].tools[0].parameters["properties"]) == (mode == "managed")
        assert runtime.retained_jobs() == ()
        entrypoint.assert_not_called()
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_service_rejected_by_direct_unmanaged_invocation(tmp_path: Path) -> None:
    """A shell call cannot detach simply by bypassing the agent's job admission middleware."""
    toolkit = shell_tools()(runtime_paths=_runtime_paths(tmp_path))
    shell = toolkit_job_tools(toolkit, authored_name="shell")["run_shell_command"].function
    entrypoint = AsyncMock(return_value="inline")
    shell = replace(shell, entrypoint=entrypoint)
    context = ToolCallContext(run_id="run", session_id="session", user_id=None)
    policy = AsyncMock(side_effect=AssertionError("invalid service reached policy"))
    rejected = await run_tool_call(shell, {"args": "true", "service": True}, context, middleware=(policy,))
    policy.assert_not_awaited()
    assert not rejected.succeeded
    assert "requires a managed top-level" in rejected.failure_text
    entrypoint.assert_not_called()
    accepted = await run_tool_call(shell, {"args": "true", "service": None}, context, middleware=())
    assert accepted.succeeded
    assert accepted.value == "inline"
    entrypoint.assert_awaited_once_with(args="true")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "budget",
    [{}, {"background_after": None}, {"background_after": 0.0}, {"background_after": 0.01}],
)
async def test_service_handle_reattaches_and_supports_explicit_management(
    tmp_path: Path,
    mocker: MockerFixture,
    budget: dict[str, object],
) -> None:
    """Service intent survives admission and persistence; only explicit inspection receives its result."""
    context, runtime = await _managed_context(tmp_path)
    shell = toolkit_job_tools(shell_tools()(runtime_paths=context.runtime_paths), authored_name="shell")
    tool = shell["run_shell_command"]
    finish = asyncio.Event()

    async def command(args: str) -> str:
        await finish.wait()
        return args

    entrypoint = AsyncMock(side_effect=command)
    actor = job_actor(replace(tool, function=replace(tool.function, entrypoint=entrypoint)))
    arguments = {"args": "output", "service": True, **budget}
    wait = mocker.spy(runtime, "wait")
    jobs = JobTools(context.runtime_paths)
    try:
        async with execution_resources():
            with tool_runtime_context(context):
                result = await asyncio.wait_for(call_job_tool(actor, tool.function.name, arguments), JOB_TEST_TIMEOUT)
                # An explicit budget bounds the whole wait; a service's default only bounds work.
                background_after = budget.get("background_after")
                assert wait.call_args.kwargs["timeout"] == background_after
                assert wait.call_args.kwargs["work_timeout"] == (0.0 if background_after is None else None)
                handle = json.loads(result.content)
                job_id = handle["job_id"]
                assert (handle["status"], handle["service"]) == ("running", True)
                assert "readiness is not yet verified" in handle["note"]
                assert f'job(action="wait", job_id="{job_id}", wait_timeout=0)' in handle["note"]
                assert f'job(action="cancel", job_id="{job_id}")' in handle["note"]
                reattached = await call_job_tool(actor, tool.function.name, arguments)
                assert json.loads(reattached.content)["job_id"] == job_id
                saved = await runtime._store.load_by_id(job_id)
                assert saved is not None
                assert "service" not in json.loads(saved.job_json)
                assert (await saved_jobs(tmp_path))[job_id].adapter["service"] is True
                [listed] = json.loads(await jobs.job(action="list"))
                assert listed["service"] is True
                assert json.loads(await jobs.job(action="wait", job_id=job_id, wait_timeout=0))["status"] == "running"

                finish.set()
                await wait_for_status(runtime, job_id, "completed")
                with job_notice_context(JobNotices()):
                    assert not await turn_start_job_context_messages()
                assert await jobs.job(action="collect") == "No ended background jobs."
                assert await jobs.job(action="wait", job_id=job_id, wait_timeout=0) == "output"
                entrypoint.assert_awaited_once_with(args="output")

                finish.clear()
                started = await call_job_tool(actor, tool.function.name, arguments, call_id="cancel-me")
                other_id = json.loads(started.content)["job_id"]
                assert json.loads(await jobs.job(action="cancel", job_id=other_id))["service"] is True
                await wait_for_status(runtime, other_id, "cancelled")
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "budget",
    [
        -1,
        True,
        "1",
        float("nan"),
        float("inf"),
        pytest.param(10**400, id="overflow"),
        pytest.param(-(10**400), id="negative-overflow"),
    ],
)
async def test_invalid_wait_budget_never_starts_application(tmp_path: Path, budget: object) -> None:
    """Reject malformed framework metadata before accepting any execution."""
    invoked = []

    async def application() -> str:
        invoked.append(True)
        return "finished"

    context, runtime = await _managed_context(tmp_path)
    try:
        async with execution_resources():
            with tool_runtime_context(context):
                outcome = await call_job_tool(
                    job_actor(job_tool(application)),
                    "application",
                    {"background_after": budget},
                )
        assert outcome.is_error
        assert "background_after" in outcome.content
        assert invoked == []
        assert await runtime.list_jobs(owner=context.execution_identity, depth=0) == []
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_batch_tools_keep_independent_wait_budgets(tmp_path: Path) -> None:
    """A detached call cannot block a sibling call or lose its original arguments."""
    gate = asyncio.Event()
    invoked = []

    async def slow(value: str) -> str:
        invoked.append(value)
        await gate.wait()
        return value

    async def fast(value: str) -> str:
        invoked.append(value)
        return value

    context, runtime = await _managed_context(tmp_path)
    owner = context.execution_identity
    model = ScriptedModel(
        [
            calls(
                tool_call("slow", "slow-call", value="slow-result", background_after=0),
                tool_call("fast", "fast-call", value="fast-result", background_after=None),
            ),
            answer("ready"),
        ],
    )
    plugin = Toolkit(name="plugin", tools=[slow, fast])
    actor = job_actor(*toolkit_job_tools(plugin, authored_name="plugin").values())
    try:
        async with execution_resources():
            with tool_runtime_context(context):
                record = await asyncio.wait_for(run_job_turn(actor, model), JOB_TEST_TIMEOUT)
                results = {tool.tool_name: tool for tool in record.tools}
                handle = json.loads(str(results["slow"].result))
                assert handle["status"] == "running"
                assert results["fast"].result == "fast-result"
                assert results["slow"].tool_args == {"value": "slow-result", "background_after": 0}
                gate.set()
                completed = await runtime.wait(handle["job_id"], owner=owner, depth=0)
                assert completed.job.result == "slow-result"
        assert sorted(invoked) == ["fast-result", "slow-result"]
    finally:
        gate.set()
        await runtime.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "arguments",
    [{}, {"background_after": None}, {"background_after": 0}, {"background_after": 1}],
)
async def test_owned_nested_application_cannot_create_detached_job(
    tmp_path: Path,
    arguments: dict[str, object],
) -> None:
    """Nested execution stays in its outer job; advertised or explicit detach budgets cannot be ignored."""
    called = []

    async def application() -> str:
        called.append(True)
        return "inline result"

    context, runtime = await _managed_context(tmp_path)
    model = ScriptedModel([calls(tool_call("application", "call", **arguments)), answer("done")])
    try:
        async with execution_resources():
            with tool_runtime_context(context), job_control_context(JobControl()):
                record = await run_job_turn(job_actor(job_tool(application)), model)
        assert "background_after" not in model.requests[0].tools[0].parameters["properties"]
        [tool] = record.tools
        if arguments.get("background_after") is None:
            assert not tool.is_error
            assert tool.result == "inline result"
            assert called == [True]
        else:
            assert tool.is_error
            assert "outer job" in str(tool.result)
            assert called == []
        owner = context.execution_identity
        assert await runtime.list_jobs(owner=owner, depth=0) == []
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("nested", "invalid_budget"),
    [
        pytest.param(False, "bad", id="invalid-type"),
        pytest.param(False, 10**400, id="overflow"),
        pytest.param(True, 0, id="nested"),
    ],
)
async def test_invalid_batched_wait_is_correctable_without_losing_siblings(
    tmp_path: Path,
    nested: bool,
    invalid_budget: object,
) -> None:
    """A batch reports one tool failure and keeps its siblings and the correction turn alive."""
    invoked: list[str] = []

    async def application(value: str) -> str:
        invoked.append(value)
        return value

    context, runtime = await _managed_context(tmp_path)
    model = ScriptedModel(
        [
            calls(
                tool_call("application", "invalid", value="must-not-run", background_after=invalid_budget),
                tool_call("application", "sibling", value="sibling", background_after=None),
            ),
            calls(tool_call("application", "corrected", value="corrected", background_after=None)),
            answer("done"),
        ],
    )
    try:
        async with execution_resources():
            with tool_runtime_context(context), job_control_context(JobControl()) if nested else nullcontext():
                record = await run_job_turn(job_actor(job_tool(application)), model)
        assert record.status is RunStatus.completed
        assert invoked == ["sibling", "corrected"]
        rejected = next(tool for tool in record.tools if tool.tool_call_id == "invalid")
        assert rejected.is_error
        assert "background_after" in str(rejected.result)
        assert rejected.tool_args == {"value": "must-not-run", "background_after": invalid_budget}
        assert any(
            message.tool_call_id == "invalid" and "background_after" in str(message.content)
            for message in model.requests[1].messages
        )
        jobs = await runtime.list_jobs(owner=context.execution_identity, depth=0)
        assert len(jobs) == (0 if nested else 2)
        assert all(job.adapter["tool_call_id"] != "invalid" for job in jobs)
    finally:
        await runtime.shutdown()


class _ConnectedTools(Toolkit):
    """A toolkit the SDK connects for one run, like Postgres."""

    requires_connect = True

    def __init__(self) -> None:
        super().__init__(name="connected", tools=[self.query])

    def query(self) -> str:
        """Return synthetic rows."""
        return "rows"


class _InlineResultTools(_ConnectedTools):
    """A toolkit that cannot let job collection write its result to the workspace."""

    requires_connect = False
    allow_output_files = False


def _excluded_tool() -> JobTool:
    """A function of a toolkit built as shell, which the test settings exclude."""
    toolkit = Toolkit(name="shell", tools=[_ordinary])
    toolkit.tool_construction = ToolConstruction("shell", None)
    return toolkit_job_tools(toolkit, authored_name="shell")["_ordinary"]


def _ordinary() -> str:
    return "ordinary"


class _ManagedTools(Toolkit, ManagedJobToolkit):
    """A toolkit that prepares its own job after any required approval."""


@pytest.mark.parametrize(
    ("case", "mode", "approval"),
    [
        ("ordinary", "managed", True),
        ("nested", "inline", True),
        ("already_owned", "inline", True),
        ("inline_only", "inline", True),
        ("cli", "inline", True),
        ("stops_step", "inline", False),
        ("explicit_approval", "inline", False),
        ("job", "native", False),
        ("job_in_child", "native", False),
        ("subagent_parent", "native", False),
        ("workflow_peers", "native", False),
        ("native_run", "native", False),
        ("compact_context", "native", False),
        ("file_free", "native", False),
        ("run_connection", "native", False),
        ("excluded", "native", True),
        ("managed_toolkit", "managed", False),
        ("steer", "native", True),
    ],
)
def test_wait_mode_and_approval_eligibility(tmp_path: Path, case: str, mode: str, approval: bool) -> None:
    """Compare execution placement and approval placement, including where they intentionally differ."""
    paths = _runtime_paths(tmp_path)
    config = Config(
        background_tool_jobs=BackgroundToolJobsConfig(exclude_toolkits=["shell"]),
        agents={"leader": AgentConfig(display_name="Leader")},
    )
    context = _delegate_runtime_context(config, paths)
    ordinary = job_tool(_ordinary)
    # Change only the relevant predicate; other flags on these real tools need not match their class's policy.
    toolkits = {
        "job": lambda: JobTools(paths),
        "job_in_child": lambda: JobTools(paths),
        "subagent_parent": lambda: Mock(spec=SubagentParentTools),
        "workflow_peers": lambda: WorkflowPeerTools(run_id="run", node_key="node"),
        "run_connection": _ConnectedTools,
        "managed_toolkit": lambda: _ManagedTools(name="managed"),
    }
    flags = {
        "native_run": {"bind_run": lambda _host: BoundToolRun(middleware=AsyncMock())},
        "compact_context": {"registered_toolkit": "compact_context"},
        "file_free": {"allow_output_files": False},
        "explicit_approval": {"require_explicit_approval": True},
        "stops_step": {"stop_after_call": True},
        "steer": {"name": STEER_SUBAGENT, "registered_toolkit": "delegate"},
    }
    if case in toolkits:
        tool = replace(ordinary, toolkit=toolkits[case]())
    elif case == "excluded":
        tool = _excluded_tool()
    else:
        tool = replace(ordinary, function=replace(ordinary.function, **flags.get(case, {})))
    owned = case in {"already_owned", "job_in_child"}
    with (
        tool_runtime_context(context),
        job_control_context(JobControl()) if owned else nullcontext(),
        cli_dispatch_scope(active=case == "cli"),
    ):
        depth = int(case in {"nested", "job_in_child"})
        assert approval_can_run_as_job(tool.function, tool.toolkit) is approval
        assert wait_mode(tool, depth=depth, context=context, inline_only=case == "inline_only") == mode


@pytest.mark.asyncio
@pytest.mark.parametrize("toolkit_class", [_ConnectedTools, _InlineResultTools], ids=["connected", "inline-result"])
async def test_native_toolkits_run_inline_without_wait_metadata(tmp_path: Path, toolkit_class: type[Toolkit]) -> None:
    """Run-scoped connections and file-free results stay in the reply, including when approval is needed."""
    context, runtime = await _managed_context(tmp_path)
    owner = context.execution_identity
    toolkit = toolkit_class()
    (tool,) = toolkit_job_tools(toolkit, authored_name="connected").values()
    actor = job_actor(tool)
    model = ScriptedModel(
        [
            calls(
                tool_call("query", "connected"),
                # A stale budget is rejected rather than silently running the call without detaching it.
                tool_call("query", "stale", background_after=0),
            ),
            answer("done"),
        ],
    )
    try:
        assert not approval_can_run_as_job(tool.function, toolkit)
        async with execution_resources():
            with tool_runtime_context(context):
                record = await run_job_turn(actor, model)
        assert "background_after" not in model.requests[0].tools[0].parameters.get("properties", {})
        results = {tool.tool_call_id: tool for tool in record.tools}
        assert not results["connected"].is_error
        assert results["connected"].result == "rows"
        assert results["stale"].is_error
        assert "background_after" in str(results["stale"].result)
        assert await runtime.list_jobs(owner=owner, depth=0) == []
    finally:
        await runtime.shutdown()


def test_background_after_schema_omits_default_description_and_formats_caps(tmp_path: Path) -> None:
    """Only tools with a finite default wait budget emit a concise description; anyOf stays nullable."""
    assert background_after_schema(None) == {"anyOf": [{"type": "number", "minimum": 0}, {"type": "null"}]}
    assert background_after_schema(120.0) == {
        "anyOf": [{"type": "number", "minimum": 0}, {"type": "null"}],
        "description": "Default: 120s.",
    }
    assert background_after_schema(0.0) == {
        "anyOf": [{"type": "number", "minimum": 0}, {"type": "null"}],
        "description": "Default: 0s (backgrounds immediately).",
    }
    assert "wait time in seconds" in (JobTools(_runtime_paths(tmp_path)).instructions or "")


@pytest.mark.asyncio
async def test_legacy_chat_ui_calls_keep_their_managed_job_schema(tmp_path: Path) -> None:
    """Managed replies still offer the legacy wait budgets and the bounded panel enum."""
    context, runtime = await _managed_context(tmp_path)
    tools = toolkit_job_tools(ChatUITools(), authored_name="chat_ui")
    actor = job_actor(*tools.values())
    raw_defs = tuple(tool.function.definition() for tool in tools.values())
    try:
        async with execution_resources():
            with tool_runtime_context(context):
                projected = {definition.name: definition for definition in offered_definitions(actor, raw_defs)}
        for name in ("open_settings", "open_panel"):
            schema = projected[name].parameters
            assert schema["properties"]["background_after"] == background_after_schema(None)
            assert "background_after" not in schema.get("required", [])
        assert projected["open_panel"].parameters["properties"]["panel"]["enum"] == ["members", "computer"]
        for name in ("find_ui", "open_ui"):
            assert "background_after" not in projected[name].parameters["properties"]
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_offer_background_after_false_hides_schema_while_keeping_job_gate_intact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Opted-out built-ins omit background_after from definitions while keeping ToolGate.JOB approval and runtime jobs."""
    context, runtime = await _managed_context(tmp_path)
    calc = CalculatorTools()
    fs = FilesystemTools(base_dir=str(tmp_path))
    dyn = DynamicToolsToolkit(deferred_toolkits=lambda: ())
    att = AttachmentTools(tool_output_workspace_root=tmp_path)
    shell = shell_tools()(base_dir=tmp_path, runtime_paths=context.runtime_paths, allow_without_worker=True)
    job_tools = {
        **toolkit_job_tools(calc, authored_name="calculator"),
        **toolkit_job_tools(fs, authored_name="filesystem"),
        **toolkit_job_tools(dyn, authored_name="dynamic_tools"),
        **toolkit_job_tools(att, authored_name="attachments"),
        **toolkit_job_tools(shell, authored_name="shell"),
    }
    # Opting out of schema projection must never disable ToolGate.JOB async approvals or managed execution.
    assert approval_can_run_as_job(job_tools["calculate"].function, calc)
    assert approval_can_run_as_job(job_tools["write_file"].function, fs)
    gated_add = replace(job_tools["calculate"], function=replace(job_tools["calculate"].function, gate=ToolGate.JOB))
    job_tools["calculate"] = gated_add

    actor = job_actor(*job_tools.values())
    raw_defs = tuple(tool.function.definition() for tool in job_tools.values())
    try:
        async with execution_resources():
            with tool_runtime_context(context):
                projected = {defn.name: defn for defn in offered_definitions(actor, raw_defs)}
                assert wait_mode(gated_add, depth=0, context=context) == "managed"
        for hidden in ("calculate", "write_file", "read_file", "tool_search", "view_file"):
            assert "background_after" not in projected[hidden].parameters["properties"]
        for shown in ("grep", "find_files", "call_tool", "attachment", "run_shell_command"):
            assert "background_after" in projected[shown].parameters["properties"]
            assert "background_after" not in projected[shown].parameters.get("required", [])

        approved_calls: list[str] = []

        async def approve(*_args: object, **_kwargs: object) -> ToolJobApproval:
            approved_calls.append("approved")
            return ToolJobApproval(True, None, human_approved=True)

        monkeypatch.setattr("mindroom.tool_jobs.execution.ask_tool_call_approval", approve)
        model = ScriptedModel([calls(tool_call("calculate", "gated-add", action="add", a=2, b=3)), answer("done")])
        async with execution_resources():
            with tool_runtime_context(context):
                record = await run_job_turn(actor, model)
        assert approved_calls == ["approved"]
        assert record.tools[0].result == '{"operation": "addition", "result": 5.0}'
    finally:
        await runtime.shutdown()
