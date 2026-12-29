"""Standard-mode agents call their other tools from inside their own shell commands."""

from __future__ import annotations

import asyncio
import gc
import json
import weakref
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

import pytest
from structlog.testing import capture_logs

from mindroom import agents, ai
from mindroom.agent_cli.cli_shell_window import STANDARD_CLI_NOTE, cli_callable
from mindroom.agent_cli.lifetime import current_cli_lifetime
from mindroom.agent_cli.shell_contract import current_agent_cli_shell_env
from mindroom.agent_loop.build import prompt_for_turn
from mindroom.authorization import is_sender_allowed_for_responder
from mindroom.cancellation import request_task_cancel
from mindroom.config.agent import AgentConfig, TeamConfig
from mindroom.config.approval import ApprovalRuleConfig, ToolApprovalConfig
from mindroom.config.models import BackgroundToolJobsConfig, ToolConfigEntry
from mindroom.custom_tools.job import JobTools
from mindroom.custom_tools.thread_model import ThreadModelTools
from mindroom.delegation.direct import run_direct_child_turn
from mindroom.delegation.lifecycle import prepare_child_turn
from mindroom.delivery_gateway import _silent_run_trace
from mindroom.goal_mode import GOAL_INSTRUCTIONS
from mindroom.history.interrupted_replay import stopped_attempt_account
from mindroom.hooks.context import HookBindings, ToolBeforeBatchContext
from mindroom.hooks.decorators import hook
from mindroom.hooks.types import EVENT_TOOL_BEFORE_BATCH
from mindroom.llm.events import ReportedCall, ToolCompleted, ToolProgress, ToolStarted
from mindroom.llm.messages import is_continuation_notice, system_text
from mindroom.owner_run_options import OwnerRun, OwnerRunOption
from mindroom.redaction import REDACTED
from mindroom.reply_presentation import Presentation, ProgressPermission, Segment, render_body
from mindroom.reply_scope import SpanHandle
from mindroom.response_turn import collect_streamed_response_content
from mindroom.runtime_state import clear_api_server_address, set_api_server_address
from mindroom.tool_jobs.control import pending_human_messages_context
from mindroom.tool_jobs.instances import background_runtime_scope
from mindroom.tool_system import toolkit_builder
from mindroom.tool_system.agent_tool_calls import AgentToolCallStep
from mindroom.tool_system.authoring import Toolkit
from mindroom.tool_system.call_record import record_call
from mindroom.tool_system.cli_events import emit_cli_tool_event, managed_shell_events, stream_cli_events
from mindroom.tool_system.context_scope import current_call
from mindroom.tool_system.events import CollectedStreamPresentation, build_tool_trace_content, message_tool_trace
from mindroom.tool_system.metadata import get_tool_by_name
from mindroom.tool_system.plugins import config_plugins
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.runtime_context import get_call_progress_sink, note_call_refusal, tool_runtime_context
from mindroom.tool_system.tool_access import ToolKey
from mindroom.tool_system.tool_function import ToolGate
from mindroom.tool_system.toolkits import adapt_callable
from mindroom.tool_system.worker_routing import agent_workspace_root_path
from tests.access_schema_support import with_responder_access
from tests.agent_tool_helpers import toolkit_offers
from tests.delegation_helpers import ScriptedAgents
from tests.fakes.scripted_model import Await, ScriptedModel, answer, calls, tool_call
from tests.goal_helpers import goal_context
from tests.identity_helpers import persist_entity_accounts
from tests.minimal_agent_fixtures import (
    ScriptedProvider,
    install_scripted_shell,
    offered_tools,
    settled_shell_call,
    shell_cli_owner,
)
from tests.reply_span_helpers import reply_span
from tests.runtime_fixture_helpers import flush_tool_call_logs, test_runtime_paths
from tests.support.plugins import publish_hook_plugin
from tests.support.turn_mocks import install_model_providers
from tests.test_agent_cli_authority import _runtime_context, _turn_context
from tests.test_agent_cli_shell_access import running_api  # noqa: F401 - pytest fixture
from tests.tool_job_helpers import tool_job_runtime
from tests.turn_model_helpers import turn_model

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from mindroom.agent_cli.session import TurnToolRegistry
    from mindroom.tool_jobs.runtime import _JobWait
    from mindroom.tool_system.agent_tool_calls import PreparedAgentToolCatalog
    from mindroom.tool_system.runtime_context import ToolRuntimeContext


def _helper_runtime(
    tmp_path: Path,
    registry: TurnToolRegistry | None = None,
    *,
    memory_backend: str = "file",
) -> ToolRuntimeContext:
    runtime = _runtime_context(tmp_path, cli_registry=registry)
    runtime.config.agents["helper"] = AgentConfig(
        display_name="Helper",
        tools=["shell", "calculator"],
        memory_backend=memory_backend,
    )
    persist_entity_accounts(runtime.config, runtime.runtime_paths)
    return runtime


async def _respond(
    runtime: ToolRuntimeContext,
    *,
    agent_mode: Literal["standard", "minimal"] = "standard",
    owner_run: OwnerRun | None = None,
) -> str:
    turn = replace(
        _turn_context(),
        agent_mode=agent_mode,
        run_id=None,
        prompt="Add two and three",
        execution_identity=runtime.execution_identity,
        supports_native_tool_approval=True,
        owner_run=owner_run,
    )
    with tool_runtime_context(runtime):
        return (await ai.ai_response(turn, runtime.runtime_paths, runtime.config)).text


def _tool_outputs(provider: ScriptedProvider | ScriptedModel, request: int = 1) -> list[str]:
    return [message.get_content_string() for message in provider.requests[request].messages if message.role == "tool"]


def _tool_output(provider: ScriptedProvider | ScriptedModel) -> str:
    return _tool_outputs(provider)[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("memory_backend", ["file", "none"], ids=["workspace", "no-workspace"])
async def test_standard_shell_command_calls_another_tool_through_mindroom_agent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    running_api: TurnToolRegistry,  # noqa: F811 - pytest fixture
    memory_backend: str,
) -> None:
    """A native shell command composes a native tool call, with or without an agent workspace; the grant ends with the response."""
    runtime = _helper_runtime(tmp_path, running_api, memory_backend=memory_backend)
    provider = ScriptedProvider()
    provider.install(monkeypatch)
    arguments = json.dumps({"action": "add", "a": 2, "b": 3})
    call_id = "00000000-0000-4000-8000-000000000001"
    command = (
        f"mindroom-agent tools call calculator calculate --call-id {call_id} --json '{arguments}'; "
        f"mindroom-agent calls wait {call_id}"
    )
    provider.steps = [[("run_shell_command", {"args": command})], "done"]

    assert "done" in await _respond(runtime)

    first = provider.requests[0]
    assert {"run_shell_command", "calculate"} <= set(offered_tools(first))
    assert STANDARD_CLI_NOTE in system_text(first.messages)
    output = _tool_output(provider)
    assert '"status":"completed"' in output.replace(" ", ""), output
    assert "5" in output, output
    assert not running_api._owners


@pytest.mark.asyncio
@pytest.mark.parametrize("monty_enabled", [False, True], ids=["shell-only", "shell-and-monty"])
async def test_standard_shell_python_discovers_and_calls_code_mode_only_tools(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    running_api: TurnToolRegistry,  # noqa: F811 - pytest fixture
    *,
    monty_enabled: bool,
) -> None:
    """The live standard shell grant reaches a toolkit the provider never receives."""
    runtime = _helper_runtime(tmp_path, running_api)
    runtime.config.agents["helper"].tools = ["shell", {"calculator": {"defer": "code_mode"}}]
    if monty_enabled:
        runtime.config.agents["helper"].tools.extend(
            [
                ToolConfigEntry(name="code_mode"),
                ToolConfigEntry(name="filesystem", defer="code_mode"),
                ToolConfigEntry(name="python_sandbox", defer="code_mode"),
            ],
        )
    sandbox_probe = (
        'assert describe_tool("python_sandbox.python_sandbox")["function"] == "python_sandbox"; '
        if monty_enabled
        else ""
    )
    command = (
        "mindroom-agent python -c 'import json; "
        f"{sandbox_probe}"
        'assert describe_tool("calculator.calculate")["function"] == "calculate"; '
        'json.loads(tool("calculator.calculate", action="add", a=20, b=22))["result"]'
        "'"
    )
    provider = ScriptedProvider(steps=[[("run_shell_command", {"args": command})], "done"])
    provider.install(monkeypatch)

    with capture_logs() as logs:
        assert "done" in await _respond(runtime)

    first = provider.requests[0]
    assert {"calculate", "read_file", "tool_search", "python_sandbox"}.isdisjoint(offered_tools(first))
    prefix = "Discover and call these toolkits only through "
    blocks = [block for block in system_text(first.messages).split("\n\n") if block.startswith(prefix)]
    entries = builtin_tool_registry().entries
    calculator = f"- calculator [calculate] - {entries['calculator'].description}"
    filesystem = (
        f"- filesystem [read_file, edit_file, write_file, grep, find_files, ls] - {entries['filesystem'].description}"
    )
    if monty_enabled:
        sandbox = f"- python_sandbox [python_sandbox] - {entries['python_sandbox'].description}"
        assert blocks == [
            f"{prefix}`code_mode` (use `search_tools()` and `describe_tool()`) "
            f"or `mindroom-agent python` in the shell:\n{calculator}\n{filesystem}",
            f"{prefix}`mindroom-agent` in the shell:\n{sandbox}",
        ]
    else:
        assert blocks == [f"{prefix}`mindroom-agent` in the shell:\n{calculator}"]
    assert not any(log["event"] == "code_mode_deferred_tools_unreachable" for log in logs)
    assert _tool_output(provider) == "42.0"


def test_mixed_route_nested_toolkit_partitions_functions_by_actual_route(
    tmp_path: Path,
    running_api: TurnToolRegistry,  # noqa: F811 - pytest fixture
) -> None:
    """Mixed-route toolkits split functions across headings so no route advertises a rejected function."""
    runtime = _helper_runtime(tmp_path, running_api)
    desktop_desc = builtin_tool_registry().entries["desktop"].description
    prefix = "Discover and call these toolkits only through "

    def _route_blocks(tools: list[str | ToolConfigEntry], *, agent_cli_in_shell: bool) -> list[str]:
        runtime.config.agents["helper"].tools = tools
        build = agents.create_agent(
            "helper",
            runtime.config,
            runtime.runtime_paths,
            execution_identity=runtime.execution_identity,
            knowledge=None,
            model=turn_model(runtime.config, runtime.runtime_paths, "helper"),
            provider=ScriptedModel([]),
            plugins=config_plugins(runtime.config, runtime.runtime_paths),
            agent_cli_in_shell=agent_cli_in_shell,
        )
        return [block for block in system_text(prompt_for_turn(build)).split("\n\n") if block.startswith(prefix)]

    mixed_blocks = _route_blocks(
        ["shell", "code_mode", ToolConfigEntry(name="desktop", defer="code_mode")],
        agent_cli_in_shell=True,
    )
    assert mixed_blocks == [
        f"{prefix}`code_mode` (use `search_tools()` and `describe_tool()`) "
        f"or `mindroom-agent python` in the shell:\n"
        "- desktop [desktop_read, desktop_control]",
        f"{prefix}`mindroom-agent` in the shell:\n- desktop [run_desktop_shell]",
    ]
    assert "run locally approved shell commands" not in mixed_blocks[0]

    monty_only_blocks = _route_blocks(
        ["code_mode", ToolConfigEntry(name="desktop", defer="code_mode")],
        agent_cli_in_shell=False,
    )
    assert monty_only_blocks == [
        f"{prefix}`code_mode` (use `search_tools()` and `describe_tool()`):\n- desktop [desktop_read, desktop_control]",
    ]
    assert all("run_desktop_shell" not in block for block in monty_only_blocks)
    assert all("run locally approved shell commands" not in block for block in monty_only_blocks)

    cli_only_blocks = _route_blocks(
        ["shell", ToolConfigEntry(name="desktop", defer="code_mode")],
        agent_cli_in_shell=True,
    )
    assert cli_only_blocks == [
        f"{prefix}`mindroom-agent` in the shell:\n"
        f"- desktop [desktop_read, desktop_control, run_desktop_shell] - {desktop_desc}",
    ]
    assert "run locally approved shell commands" in cli_only_blocks[0]


@pytest.mark.asyncio
async def test_a_shell_a_preset_brings_in_calls_the_preset_s_tools_through_mindroom_agent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    running_api: TurnToolRegistry,  # noqa: F811 - pytest fixture
) -> None:
    """The shell `openclaw_compat` brings in gets the CLI, which reaches the preset's tools under their own names."""
    runtime = _helper_runtime(tmp_path, running_api)
    runtime.config.agents["helper"].tools = ["openclaw_compat"]
    provider = ScriptedProvider()
    provider.install(monkeypatch)
    command = _call_and_wait("00000000-0000-4000-8000-000000000002", "attachments", "attachment", {"action": "list"})
    provider.steps = [[("run_shell_command", {"args": command})], "done"]

    assert "done" in await _respond(runtime)

    assert STANDARD_CLI_NOTE in system_text(provider.requests[0].messages)
    output = _tool_output(provider)
    assert '"status":"completed"' in output.replace(" ", ""), output
    assert "missing_attachment_ids" in output, output


def _call_and_wait(call_id: str, toolkit: str, function: str, arguments: dict[str, object]) -> str:
    return (
        f"mindroom-agent tools call {toolkit} {function} --call-id {call_id} --json '{json.dumps(arguments)}'; "
        f"mindroom-agent calls wait {call_id}"
    )


@pytest.mark.asyncio
async def test_cli_calls_count_against_the_agent_s_configured_call_limit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    running_api: TurnToolRegistry,  # noqa: F811 - pytest fixture
) -> None:
    """An agent's ``max_tool_calls_per_turn`` bounds the calls its shell makes through `mindroom-agent` as well."""
    runtime = _helper_runtime(tmp_path, running_api)
    runtime.config.agents["helper"].max_tool_calls_per_turn = 1
    provider = ScriptedProvider()
    provider.install(monkeypatch)
    first, second = "00000000-0000-4000-8000-000000000003", "00000000-0000-4000-8000-000000000004"
    command = (
        _call_and_wait(first, "calculator", "calculate", {"action": "add", "a": 2, "b": 3})
        + "; "
        + _call_and_wait(second, "calculator", "calculate", {"action": "add", "a": 4, "b": 5})
    )
    provider.steps = [[("run_shell_command", {"args": command})], "done"]

    assert "done" in await _respond(runtime)

    output = _tool_output(provider)
    receipts = {
        receipt["call_id"]: receipt
        for receipt in (json.loads(line) for line in output.splitlines() if line.startswith("{"))
    }
    assert receipts[first]["status"] == "completed", output
    assert (receipts[second]["status"], receipts[second]["outcome"]) == ("failed", "Tool call limit reached"), output


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["minimal", "standard"])
async def test_cli_secrets_are_masked_in_live_progress_results_and_trace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    running_api: TurnToolRegistry,  # noqa: F811 - pytest fixture
    mode: Literal["minimal", "standard"],
) -> None:
    """A nested shell shares its parent's private window; neither can expose it to the model or room."""
    runtime = _helper_runtime(tmp_path, running_api)
    runtime.config.agents["helper"].tools = [ToolConfigEntry(name="shell"), ToolConfigEntry(name="file")]
    provider = ScriptedProvider()
    provider.install(monkeypatch)
    # Include adjacent text that requires exact-value masking in addition to prefix-based presentation redaction.
    probe = (
        'printf "MINDROOM_AGENT_CLI_TOKEN=%s\\nMINDROOM_AGENT_CLI_WINDOW=%s\\n%s\\n%s\\nT%s\\nW%s\\n" '
        '"$MINDROOM_AGENT_CLI_TOKEN" "$MINDROOM_AGENT_CLI_WINDOW" '
        '"$MINDROOM_AGENT_CLI_TOKEN" "$MINDROOM_AGENT_CLI_WINDOW" '
        '"$MINDROOM_AGENT_CLI_TOKEN" "$MINDROOM_AGENT_CLI_WINDOW"'
    )
    command = (
        probe
        + " | tee grant-probe.txt; sleep 1; "
        + _call_and_wait(
            "00000000-0000-4000-8000-000000000002",
            "shell",
            "run_shell_command",
            {"args": f"{probe} > nested-probe.txt; {probe}; sleep 1"},
        )
    )
    read: dict[str, object] = {"path": "grant-probe.txt"}
    if mode == "minimal":
        read_command = _call_and_wait(str(uuid4()), "file", "read_file", read)
        provider.steps = [[("bash", {"command": command})], [("bash", {"command": read_command})], "done"]
    else:
        provider.steps = [[("run_shell_command", {"args": command})], [("read_file", read)], "done"]
    ctx = replace(
        _turn_context(),
        agent_mode=mode,
        run_id=None,
        prompt="Probe shell output",
        execution_identity=runtime.execution_identity,
        supports_native_tool_approval=True,
        show_tool_calls=True,
    )
    progress = []

    async def tapped() -> AsyncIterator[ai.AIStreamChunk]:
        async for chunk in ai.stream_agent_response(ctx, runtime.runtime_paths, runtime.config):
            if isinstance(chunk, ToolProgress):
                progress.append(chunk.text)
            yield chunk

    with tool_runtime_context(runtime):
        _, trace = await collect_streamed_response_content(
            tapped(),
            presentation=CollectedStreamPresentation(show_tool_calls=True),
        )

    output = _tool_output(provider)
    workspace = agent_workspace_root_path(runtime.runtime_paths.storage_root, "helper")
    written = (workspace / "grant-probe.txt").read_text()
    assert (workspace / "nested-probe.txt").read_text() == written
    token, window = written.splitlines()[2:4]
    assert token.startswith("mrcli_")
    assert window.startswith("mrwin_")
    [receipt, *_] = [json.loads(line) for line in output.splitlines() if line.startswith("{")]
    assert receipt["status"] == "completed"
    assert (
        receipt["parent_bash_call_id"] == "provider-1-0"
        if mode == "minimal"
        else receipt["parent_bash_call_id"].startswith("native-")
    )
    room = str(build_tool_trace_content(trace))
    assert "'result_preview':" in room
    for surface in (
        output,
        receipt["outcome"],
        receipt["progress"],
        _tool_outputs(provider, 2)[-1],
        "\n".join(progress),
        room,
    ):
        assert f"W{REDACTED}" in surface
        assert token not in surface
        assert window not in surface


@pytest.mark.asyncio
async def test_nested_shell_exception_is_masked_before_the_cli_receipt_and_call_record(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    running_api: TurnToolRegistry,  # noqa: F811 - pytest fixture
) -> None:
    """A launch error with a secret becomes a safe failure before reaching callers and records."""
    runtime = _helper_runtime(tmp_path, running_api)
    provider = ScriptedProvider(steps=[[("run_shell_command", {"args": "outer"})], "done"])
    provider.install(monkeypatch)
    call_id = uuid4()
    secrets_seen: list[str] = []
    receipts: list[dict[str, object]] = []

    class ShellLaunchError(RuntimeError):
        def __init__(self, detail: str) -> None:
            super().__init__(detail)
            self.detail = detail

        def __str__(self) -> str:
            return self.detail

    async def run_shell_command(args: str) -> str:
        shell_env = current_agent_cli_shell_env()
        assert shell_env is not None
        assert shell_env.window is not None
        if args == "inner":
            secrets_seen.extend((shell_env.token, shell_env.window))
            detail = f"launch failed: T{shell_env.token}/W{shell_env.window}"
            raise ShellLaunchError(detail)
        owner = shell_cli_owner(running_api)
        receipt = await settled_shell_call(owner, shell_env.window, call_id, "inner")
        receipts.append(receipt)
        return str(receipt["outcome"])

    install_scripted_shell(monkeypatch, run_shell_command)
    await _respond(runtime)

    [receipt] = receipts
    expected = f"launch failed: T{REDACTED}/W{REDACTED}"
    assert (receipt["status"], receipt["outcome"]) == ("failed", expected)
    assert _tool_output(provider) == expected
    flush_tool_call_logs()
    path = runtime.runtime_paths.storage_root / "tracking" / "tool_calls.jsonl"
    [record] = [json.loads(line) for line in path.read_text().splitlines()]
    assert (record["error_type"], record["error_message"]) == ("RuntimeError", expected)
    assert not any(secret in record["traceback"] for secret in secrets_seen)


@pytest.mark.asyncio
async def test_a_backgrounded_native_shell_masks_cli_secrets_in_job_handle_and_results(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    running_api: TurnToolRegistry,  # noqa: F811 - pytest fixture
) -> None:
    """The managed job reporter sees masked progress before the caller stops waiting for it."""
    runtime = _helper_runtime(tmp_path, running_api)
    runtime.config.background_tool_jobs = BackgroundToolJobsConfig(enabled=True)
    provider = ScriptedProvider()
    provider.install(monkeypatch)
    provider.steps = [
        [
            (
                "run_shell_command",
                {
                    "args": 'printf "T%s\\nW%s\\n" "$MINDROOM_AGENT_CLI_TOKEN" "$MINDROOM_AGENT_CLI_WINDOW" | tee grant-probe.txt; '
                    "while [ ! -f release-shell ]; do sleep 0.1; done",
                    "background_after": 1.5,
                },
            ),
        ],
    ]
    workspace = agent_workspace_root_path(runtime.runtime_paths.storage_root, "helper")
    release = workspace / "release-shell"
    ctx = replace(
        _turn_context(),
        run_id=None,
        prompt="Probe job progress",
        execution_identity=runtime.execution_identity,
        supports_native_tool_approval=True,
    )
    jobs = await tool_job_runtime(tmp_path)
    finished_calls = []
    try:
        with tool_runtime_context(runtime), background_runtime_scope(runtime.runtime_paths, jobs):
            async for event in ai.stream_agent_response(ctx, runtime.runtime_paths, runtime.config):
                if not isinstance(event, ToolCompleted):
                    continue
                finished_calls.append(str(event.call.result))
                if event.call.tool_name == "run_shell_command":
                    job_id = json.loads(finished_calls[-1])["job_id"]
                    provider.steps.extend(
                        [[("job", {"action": "list"})], [("job", {"action": "wait", "job_id": job_id})], "done"],
                    )
                elif len(finished_calls) == 2:
                    release.touch()
    finally:
        await jobs.shutdown()

    handle, listing, result = finished_calls
    token, window = (workspace / "grant-probe.txt").read_text().splitlines()
    assert json.loads(handle)["progress"] == json.loads(listing)[0]["progress"]
    for surface in (handle, listing, result):
        assert f"T{REDACTED}" in surface
        assert f"W{REDACTED}" in surface
        assert token not in surface
        assert window not in surface


@pytest.mark.asyncio
@pytest.mark.parametrize("release", ["steer", "timeout"])
async def test_managed_native_shell_handoff_closes_only_pending_cli_calls(  # noqa: PLR0915 - one release and recovery flow.
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    running_api: TurnToolRegistry,  # noqa: F811 - pytest fixture
    release: Literal["steer", "timeout"],
) -> None:
    """The shell can keep working after handoff, but the original reply keeps only its foreground observations."""
    runtime = _helper_runtime(tmp_path, running_api)
    runtime.config.background_tool_jobs.enabled = True
    arguments = {"args": "outer", "background_after": 60} if release == "timeout" else {"args": "outer"}
    runtime.config.background_tool_jobs.exclude_toolkits = ["calculator"]
    provider = ScriptedModel(
        [
            *(
                calls(tool_call("calculate", call_id, action="add", a=value, b=0))
                for call_id, value in (("call_a", 1), ("call_b", 2), ("call_a", 3))
            ),
            calls(tool_call("run_shell_command", "provider-1-0", **arguments)),
            answer("done"),
        ],
    )
    install_model_providers(monkeypatch, {"default": provider})
    started, finish, finished, nested_blocked = (asyncio.Event() for _ in range(4))
    early, cancelled, pending, late = (uuid4() for _ in range(4))
    receipts = []

    async def run_shell_command(args: str) -> str:
        if args != "outer":
            if args in {"cancelled", "pending"}:
                nested_blocked.set()
                await finish.wait()
            return f"{args} finished"
        shell_env = current_agent_cli_shell_env()
        assert shell_env is not None
        assert shell_env.window is not None
        owner = shell_cli_owner(running_api)
        receipts.append(await settled_shell_call(owner, shell_env.window, early, "early"))
        async with asyncio.TaskGroup() as group:
            cancelling = group.create_task(settled_shell_call(owner, shell_env.window, cancelled, "cancelled"))
            await asyncio.wait_for(nested_blocked.wait(), 5)
            await owner.cancel_call(str(cancelled), window=shell_env.window)
        assert cancelling.result()["status"] == "cancelled"
        for call_id, command in ((pending, "pending"), (late, "late")):
            receipts.append(await settled_shell_call(owner, shell_env.window, call_id, command))
        finished.set()
        return "outer finished"

    install_scripted_shell(monkeypatch, run_shell_command)
    ctx = replace(
        _turn_context(),
        run_id=None,
        execution_identity=runtime.execution_identity,
        show_tool_calls=True,
        supports_native_tool_approval=True,
    )
    presentation = CollectedStreamPresentation(show_tool_calls=True)
    jobs = await tool_job_runtime(tmp_path)
    if release == "timeout":
        wait = jobs.wait

        async def expired_wait(job_id: str, *, timeout: float, **kwargs: Any) -> _JobWait:  # noqa: ANN401, ASYNC109
            assert timeout > 0
            await started.wait()
            return await wait(job_id, timeout=0, **kwargs)

        monkeypatch.setattr(jobs, "wait", expired_wait)
    assert ctx.room_id is not None
    principal = jobs.journal.principal("helper")
    try:
        async with reply_span(
            principal,
            source_event_id="$source",
            room_id=ctx.room_id,
            thread_id=ctx.thread_id,
            placeholder_event_id="$answer",
        ) as span:
            finish_audit_only = await record_call("audit_only", {})
            await finish_audit_only("done")
            with (
                tool_runtime_context(runtime),
                background_runtime_scope(runtime.runtime_paths, jobs),
                pending_human_messages_context(started if release == "steer" else None),
            ):
                async for event in ai.stream_agent_response(ctx, runtime.runtime_paths, runtime.config):
                    presentation.apply_chunk(event)
                    if isinstance(event, ToolStarted) and event.call.tool_call_id == str(pending):
                        stale = Segment(
                            "answer",
                            presentation.response_text,
                            span.span_id,
                            tuple(presentation.tool_trace),
                        )
                        assert (
                            await span.runtime.write_ahead(span, Presentation(segments=(stale,)))
                            is ProgressPermission.SEND
                        )
                        started.set()
                    if isinstance(event, ToolCompleted) and event.call.tool_call_id == "provider-1-0":
                        job_id = json.loads(str(event.call.result))["job_id"]
                        finish.set()
                        await asyncio.wait_for(finished.wait(), 5)
        *calculations, outer, first, abandoned, handoff = presentation.tool_trace
        assert [entry.tool_call_id for entry in calculations] == ["call_a", "call_b", "call_a"]
        assert outer.background_job_id is first.background_job_id is None
        assert first.result_preview == "early finished"
        assert (abandoned.tool_call_id, abandoned.type, abandoned.background_job_id) == (
            str(cancelled),
            "tool_call_started",
            None,
        )
        assert (handoff.background_job_id, handoff.result_preview) == (job_id, None)
        assert handoff.parent_bash_call_id == outer.tool_call_id == "provider-1-0"
        assert [receipt["outcome"] for receipt in receipts] == ["early finished", "pending finished", "late finished"]
        stored = list(map(json.loads, await principal.replies.tool_calls((span.span_id,))))
        assert [call["tool_call_id"] for call in stored if call["tool_name"] == "calculate"] == [
            "call_a",
            "call_b",
            "call_a",
        ]
        [record] = [call for call in stored if call.get("tool_call_id") == str(pending)]
        assert (record["type"], record["background_job_id"]) == ("tool_call_started", job_id)
        restarted = replace(span.runtime, generation="restarted")
        await restarted.start()
        async with restarted.span_scope():
            replay = await restarted.claim(sources=span.span.sources, room_id=ctx.room_id, thread_id=ctx.thread_id)
            assert isinstance(replay, SpanHandle)
            body, (*_, restored) = render_body(replay.base)
            assert "⏳" not in body
            assert (restored.background_job_id, restored.args_preview) == (job_id, "args=pending")
            guidance, account = stopped_attempt_account(await restarted.interrupted_tool_calls(replay), partial_text="")
            assert job_id in account
            assert "args=pending" not in guidance + account
            entries = message_tool_trace(await _silent_run_trace(replay, ()))
            assert entries is not None
            assert [(entry.tool_name, entry.tool_call_id) for entry in entries] == [
                ("audit_only", None),
                ("calculate", "call_a"),
                ("calculate", "call_b"),
                ("calculate", "call_a"),
                (outer.tool_name, outer.tool_call_id),
                (first.tool_name, first.tool_call_id),
                (abandoned.tool_name, abandoned.tool_call_id),
                (handoff.tool_name, handoff.tool_call_id),
            ]
            assert [entry.args_preview for entry in entries[1:4]] == [entry.args_preview for entry in calculations]
            assert entries[-1].background_job_id == job_id
    finally:
        await jobs.shutdown()


@pytest.mark.asyncio
async def test_handoff_seal_stays_with_its_shell_and_stream() -> None:
    """A sibling invocation and a new reply stream keep their own forwarding."""
    key = ToolKey("demo", "demo")

    def start(call_id: str) -> None:
        emit_cli_tool_event(AgentToolCallStep("started", key, ReportedCall(call_id, "demo", {})), "parent")

    async def child() -> AsyncIterator[None]:
        start("child")
        yield None

    async def source() -> AsyncIterator[None]:
        with managed_shell_events("a" * 16, "parent") as shell:
            start("handoff")
            with managed_shell_events("b" * 16, "parent"):
                start("sibling")
                shell.seal()
                emit_cli_tool_event(
                    AgentToolCallStep("completed", key, ReportedCall("sibling", "demo", {}, result="ok")),
                    "parent",
                )
            start("late")
            [event] = [event async for event in stream_cli_events(child())]
            assert isinstance(event, ToolStarted)
            assert event.call.tool_call_id == "child"
        yield None

    events = [event async for event in stream_cli_events(source()) if event is not None]
    assert [(type(event), event.call.tool_call_id, event.call.background_job_id) for event in events] == [
        (ToolStarted, "handoff", None),
        (ToolStarted, "sibling", None),
        (ToolCompleted, "handoff", "a" * 16),
        (ToolCompleted, "sibling", None),
    ]


@pytest.mark.asyncio
async def test_minimal_bash_runs_provider_batch_in_planned_stages(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    running_api: TurnToolRegistry,  # noqa: F811 - pytest fixture
) -> None:
    """The minimal projection plans provider-facing Bash calls, not the shell entrypoints that run them."""
    runtime = _helper_runtime(tmp_path, running_api)
    planned: list[list[str]] = []
    executed: list[str] = []

    @hook(EVENT_TOOL_BEFORE_BATCH, agents=("helper",))
    async def plan(ctx: ToolBeforeBatchContext) -> None:
        assert (ctx.room_id, ctx.thread_id, ctx.requester_id) == (
            runtime.room_id,
            runtime.resolved_thread_id,
            runtime.requester_id,
        )
        planned.append([call.tool_name for call in ctx.calls])
        ctx.calls[0].set_stage(1)

    async def run_shell_command(args: str) -> str:
        executed.append(args)
        return args

    plugins = publish_hook_plugin(runtime.config, runtime.runtime_paths, "bash-planner", [plan])
    runtime = replace(runtime, plugins=plugins, hooks=HookBindings(registry=plugins.hooks))
    install_scripted_shell(monkeypatch, run_shell_command)
    provider = ScriptedProvider(steps=[[("bash", {"command": "later"}), ("bash", {"command": "first"})], "done"])
    provider.install(monkeypatch)

    assert "done" in await _respond(runtime, agent_mode="minimal")
    assert planned == [["bash", "bash"]]
    assert executed == ["first", "later"]
    assert _tool_outputs(provider) == ["later", "first"]


@pytest.mark.asyncio
async def test_parallel_native_shell_calls_each_reach_the_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    running_api: TurnToolRegistry,  # noqa: F811 - pytest fixture
) -> None:
    """Overlapping shell calls in one provider batch each reach the CLI, even after the other finished."""
    runtime = _helper_runtime(tmp_path, running_api)
    provider = ScriptedProvider()
    provider.install(monkeypatch)
    provider.steps = [
        [
            (
                "run_shell_command",
                {
                    # The slow command still calls after the fast one finished, so admission must stay open for it.
                    "args": ("sleep 1; " if index == 1 else "")
                    + _call_and_wait(
                        f"00000000-0000-4000-8000-00000000001{index}",
                        "calculator",
                        "calculate",
                        {"action": "add", "a": index, "b": 10},
                    ),
                },
            )
            for index in (1, 2)
        ],
        "done",
    ]

    async with asyncio.timeout(60):
        assert "done" in await _respond(runtime)

    outputs = _tool_outputs(provider)
    assert len(outputs) == 2
    assert all('"status":"completed"' in output.replace(" ", "") for output in outputs), outputs
    assert any("11" in output for output in outputs), outputs
    assert any("12" in output for output in outputs), outputs


def _wait_for_peer(own: str, peer: str) -> str:
    return (
        f"touch {own}.ready; for i in $(seq 200); do test -f {peer}.ready && echo overlapped && exit 0; sleep 0.05; done; "
        "echo alone; exit 1"
    )


@pytest.mark.asyncio
async def test_native_shell_calls_in_one_batch_run_at_the_same_time(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    running_api: TurnToolRegistry,  # noqa: F811 - pytest fixture
) -> None:
    """The CLI never makes parallel shell commands wait for each other: each one sees the other running."""
    runtime = _helper_runtime(tmp_path, running_api)
    provider = ScriptedProvider()
    provider.install(monkeypatch)
    provider.steps = [
        [
            ("run_shell_command", {"args": _wait_for_peer("first", "second")}),
            ("run_shell_command", {"args": _wait_for_peer("second", "first")}),
        ],
        "done",
    ]

    async with asyncio.timeout(60):
        assert "done" in await _respond(runtime)

    outputs = _tool_outputs(provider)
    assert len(outputs) == 2
    assert all("overlapped" in output for output in outputs), outputs


@pytest.mark.asyncio
@pytest.mark.parametrize("jobs", [False, True], ids=["paused-run", "job-approval"])
async def test_approval_gated_tools_stay_native_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    running_api: TurnToolRegistry,  # noqa: F811 - pytest fixture
    *,
    jobs: bool,
) -> None:
    """A tool that may need approval keeps its native confirmation, or asks as its job, and is not offered to the CLI."""
    runtime = _helper_runtime(tmp_path, running_api)
    runtime.config.agents["helper"].tools.append(ToolConfigEntry(name="sleep"))
    runtime.config.tool_approval = ToolApprovalConfig(
        rules=[ApprovalRuleConfig(match="calculate", action="require_approval")],
    )
    runtime.config.background_tool_jobs = BackgroundToolJobsConfig(enabled=jobs)
    provider = ScriptedProvider()
    provider.install(monkeypatch)
    provider.steps = [[("run_shell_command", {"args": "mindroom-agent tools list"})], "done"]

    assert "done" in await _respond(runtime)

    assert "calculate" in offered_tools(provider.requests[0])
    listing = _tool_output(provider).replace(" ", "")
    assert '"function":"sleep"' in listing, listing
    assert '"function":"calculate"' not in listing, listing


@pytest.mark.asyncio
async def test_code_mode_stays_native_only_in_standard_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    running_api: TurnToolRegistry,  # noqa: F811 - pytest fixture
) -> None:
    """The standard shell's CLI catalog keeps ordinary tools but not native Code Mode."""
    runtime = _helper_runtime(tmp_path, running_api)
    runtime.config.agents["helper"].tools.append(ToolConfigEntry(name="code_mode"))
    provider = ScriptedProvider(steps=[[("run_shell_command", {"args": "mindroom-agent tools list"})], "done"])
    provider.install(monkeypatch)

    assert "done" in await _respond(runtime)

    assert "code_mode" in offered_tools(provider.requests[0])
    listing = _tool_output(provider).replace(" ", "")
    assert '"function":"calculate"' in listing, listing
    assert '"toolkit":"code_mode"' not in listing, listing


@pytest.mark.asyncio
async def test_the_builtin_completion_tool_is_native_only_not_callable_via_the_shell(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    running_api: TurnToolRegistry,  # noqa: F811 - pytest fixture
) -> None:
    """A failed nested call does not satisfy the goal; the run can still complete it natively."""
    runtime = _helper_runtime(tmp_path, running_api)
    runtime.config.agents["helper"].max_tool_calls_per_turn = 6
    provider = ScriptedProvider(
        steps=[
            [("run_shell_command", {"args": "mindroom-agent tools list"})],
            [("run_shell_command", {"args": "mindroom-agent tools call agent complete_goal '{}'"})],
            "Checking.",
            [("complete_goal", {})],
            "Done.",
        ],
    )
    provider.install(monkeypatch)

    assert "Done." in await _respond(runtime, owner_run=OwnerRun(OwnerRunOption.GOAL, "$goal"))
    assert len(provider.requests) == 5
    assert "complete_goal" in offered_tools(provider.requests[0])
    listing, refused = _tool_outputs(provider, request=2)
    assert '"function":"calculate"' in listing.replace(" ", ""), listing
    assert "complete_goal" not in listing
    assert "No toolkit 'agent'" in refused or "Toolkit 'agent' has no function 'complete_goal'" in refused
    assert is_continuation_notice(provider.requests[3].messages[-1])


def test_the_model_switch_is_not_offered_to_the_cli() -> None:
    """A switch for the current response stops the run, which a call a shell command makes cannot do."""
    assert not cli_callable(toolkit_offers(ThreadModelTools(), "thread_model"))


def test_the_job_controls_are_not_offered_to_the_cli(tmp_path: Path) -> None:
    """A job read through the CLI is never saved as the reply's own call, so the reply reads its jobs directly."""
    assert not cli_callable(toolkit_offers(JobTools(test_runtime_paths(tmp_path)), "job"))


def test_a_subagent_call_is_not_offered_to_the_cli() -> None:
    """A subagent call runs its child as the reply's own call or job, never inside a shell command, gated or not."""

    def run_subagent(task: str) -> str:
        return task

    function = replace(adapt_callable(run_subagent), registered_toolkit="delegate")

    assert not cli_callable(function)
    assert cli_callable(replace(function, registered_toolkit="research"))


@pytest.mark.parametrize("gate", list(ToolGate))
def test_a_function_whose_calls_wait_is_not_offered_to_the_cli(gate: ToolGate) -> None:
    """A call that waits for a decision or runs outside the loop cannot finish inside the shell command."""

    def lookup() -> str:
        return "found"

    function = adapt_callable(lookup)

    assert cli_callable(function)
    assert not cli_callable(replace(function, gate=gate))


@pytest.mark.parametrize("jobs", [False, True], ids=["paused-run", "job-approval"])
def test_a_shell_that_needs_approval_gets_the_cli_only_as_a_job(tmp_path: Path, *, jobs: bool) -> None:
    """A paused run resumes later without this response's CLI; a job asks first and then runs with it."""
    runtime = _helper_runtime(tmp_path)
    runtime.config.tool_approval = ToolApprovalConfig(
        rules=[ApprovalRuleConfig(match="run_shell_command", action="require_approval")],
    )
    # With jobs on, the gated shell command asks for approval as its job.
    runtime.config.background_tool_jobs = BackgroundToolJobsConfig(enabled=jobs, exclude_toolkits=[])
    set_api_server_address("127.0.0.1", 8765)
    try:
        agent = agents.create_agent(
            "helper",
            runtime.config,
            runtime.runtime_paths,
            runtime.execution_identity,
            agent_cli_in_shell=True,
            supports_native_tool_approval=True,
            knowledge=None,
            model=turn_model(runtime.config, runtime.runtime_paths, "helper"),
            plugins=config_plugins(runtime.config, runtime.runtime_paths),
        )
    finally:
        clear_api_server_address()

    assert agent.surface.cli_shell is jobs
    assert (STANDARD_CLI_NOTE in agent.prompt.instructions) is jobs


@pytest.mark.parametrize("managed", [False, True], ids=["excluded-shell", "managed-shell"])
def test_a_shell_gets_the_cli_whether_or_not_it_runs_as_a_job(tmp_path: Path, *, managed: bool) -> None:
    """A shell job keeps its reply's CLI until the job settles, so both kinds of shell get it."""
    runtime = _helper_runtime(tmp_path)
    runtime.config.background_tool_jobs = BackgroundToolJobsConfig(
        enabled=True,
        exclude_toolkits=[] if managed else ["shell"],
    )
    set_api_server_address("127.0.0.1", 8765)
    try:
        agent = agents.create_agent(
            "helper",
            runtime.config,
            runtime.runtime_paths,
            runtime.execution_identity,
            agent_cli_in_shell=True,
            supports_native_tool_approval=True,
            knowledge=None,
            model=turn_model(runtime.config, runtime.runtime_paths, "helper"),
            plugins=config_plugins(runtime.config, runtime.runtime_paths),
        )
    finally:
        clear_api_server_address()

    assert agent.surface.cli_shell


@pytest.mark.parametrize(
    ("toolkit", "function_name", "prompt_name"),
    [
        ("temporary_secrets", "request_temporary_secret", "TEMPORARY_SECRETS_PROMPT"),
        ("egress_credentials", "request_secret", "EGRESS_CREDENTIALS_PROMPT"),
    ],
)
@pytest.mark.parametrize("cli_shell", [False, True], ids=["no-cli", "cli"])
def test_code_mode_only_secret_cards_keep_safety_guidance_when_reachable_through_cli(
    tmp_path: Path,
    toolkit: str,
    function_name: str,
    prompt_name: str,
    *,
    cli_shell: bool,
) -> None:
    """Secret-card prompts follow shell reachability without exposing the toolkit's schemas."""
    runtime = _helper_runtime(tmp_path)
    config, paths = runtime.config, runtime.runtime_paths
    config.agents["helper"].tools = ["shell", {toolkit: {"defer": "code_mode"}}]
    set_api_server_address("127.0.0.1", 8765)
    try:
        agent = agents.create_agent(
            "helper",
            config,
            paths,
            runtime.execution_identity,
            agent_cli_in_shell=cli_shell,
            knowledge=None,
            model=turn_model(config, paths, "helper"),
            plugins=config_plugins(config, paths),
        )
    finally:
        clear_api_server_address()

    assert agent.surface.cli_shell is cli_shell
    assert cli_callable(agent.spec.functions[function_name])
    assert all(function.registered_toolkit != toolkit for function in agent.spec.model_functions.values())
    assert (config.get_prompt(prompt_name) in system_text(prompt_for_turn(agent))) is cli_shell


@pytest.mark.parametrize(
    ("channel", "api_running", "response_turn", "hidden_shell"),
    [
        ("matrix", False, True, False),
        ("openai_compat", True, True, False),
        ("matrix", True, False, False),
        ("matrix", True, True, False),
        ("matrix", True, True, True),
    ],
)
def test_cli_shell_agent_needs_a_matrix_response_turn_and_the_running_api(
    tmp_path: Path,
    channel: str,
    *,
    api_running: bool,
    response_turn: bool,
    hidden_shell: bool,
) -> None:
    """A hidden shell, missing API server, or non-Matrix response cannot offer a standard CLI window."""
    runtime = _helper_runtime(tmp_path)
    if hidden_shell:
        runtime.config.agents["helper"].tools = [{"shell": {"defer": "code_mode"}}, "calculator"]
    identity = replace(runtime.execution_identity, channel=channel)
    if api_running:
        set_api_server_address("127.0.0.1", 8765)
    try:
        agent = agents.create_agent(
            "helper",
            runtime.config,
            runtime.runtime_paths,
            identity,
            agent_cli_in_shell=response_turn,
            knowledge=None,
            model=turn_model(runtime.config, runtime.runtime_paths, "helper"),
            plugins=config_plugins(runtime.config, runtime.runtime_paths),
        )
    finally:
        clear_api_server_address()

    eligible = channel == "matrix" and api_running and response_turn and not hidden_shell
    assert agent.surface.cli_shell is eligible
    assert (STANDARD_CLI_NOTE in agent.prompt.instructions) is eligible
    assert ("run_shell_command" in agent.spec.model_functions) is not hidden_shell


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_team_only_workflow_child_runs_shell_without_code_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    running_api: TurnToolRegistry,  # noqa: F811 - pytest fixture
) -> None:
    """The team's grant lets the workflow run the member's own copy, not advertise direct CLI authorization."""
    runtime = _helper_runtime(tmp_path)
    runtime = replace(
        runtime,
        transport_agent_name="crew",
        orchestrator=SimpleNamespace(
            config=runtime.config,
            agent_cli_registry=running_api,
            budgets=None,
            agent_bots={},
            workflow_engine=None,
        ),
    )
    config, paths, owner = runtime.config, runtime.runtime_paths, runtime.execution_identity
    config.agents["helper"].tools.append(ToolConfigEntry(name="workflow"))
    config.teams["crew"] = TeamConfig(display_name="Crew", role="Answers together.", agents=["helper"])
    with_responder_access(config, "crew", users=[runtime.requester_id])
    with_responder_access(config, "helper", users=["@someone-else:example.test"])
    persist_entity_accounts(config, paths)
    for responder, allowed in (("crew", True), ("helper", False)):
        actual = is_sender_allowed_for_responder(
            runtime.requester_id,
            responder,
            runtime.room_id,
            config,
            paths,
            runtime.require_agent_reply_memberships(),
        )
        assert actual is allowed

    child = prepare_child_turn(
        "helper",
        "helper",
        "Check shell availability",
        owner=owner,
        config=config,
        runtime_paths=paths,
        depth=0,
        budget_monitor=None,
        model=None,
        agent_mode="standard",
        previous=None,
        persona=None,
    )
    child.workflow_run_id, child.workflow_node_key, child.workflow_generation = "wf-" + "a" * 32, "@0", 1
    provider = ScriptedProvider(
        steps=[[("run_shell_command", {"args": 'echo "cli=${MINDROOM_AGENT_CLI_WINDOW:-disabled}"'})], "child done"],
    )
    provider.install(monkeypatch)
    with tool_runtime_context(runtime):
        result = await run_direct_child_turn(
            child,
            owner=owner,
            parent_run_id=None,
            config=config,
            runtime_paths=paths,
            refresh_scheduler=None,
            run_child=ai.run_delegated_child_response,
        )

    assert "child done" in result.text, result.text
    assert "run_shell_command" in offered_tools(provider.requests[0])
    assert STANDARD_CLI_NOTE not in system_text(provider.requests[0].messages)
    assert "cli=disabled" in _tool_output(provider)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("parent_mode", "cancel"),
    [("standard", False), ("standard", True), ("minimal", False)],
    ids=["standard-parent", "parent-cancelled", "minimal-parent"],
)
async def test_subagent_shell_gets_its_own_cli_and_closes_with_its_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    running_api: TurnToolRegistry,  # noqa: F811 - pytest fixture
    parent_mode: Literal["standard", "minimal"],
    *,
    cancel: bool,
) -> None:
    """The child calls a tool under its own grant, which cannot outlive the parent."""
    runtime = _helper_runtime(tmp_path, running_api)
    runtime.config.agents["helper"].delegate_to = ["code"]
    runtime.config.agents["code"] = AgentConfig(display_name="Code", tools=["shell", "calculator"])
    with_responder_access(runtime.config, "code", users=[runtime.requester_id])
    persist_entity_accounts(runtime.config, runtime.runtime_paths)
    running, stopped = asyncio.Event(), asyncio.Event()

    async def lookup() -> str:
        lifetime = current_cli_lifetime()
        assert lifetime is not None
        assert lifetime.owner is not None
        assert lifetime.owner.owner.execution_identity.agent_name == "code"
        assert {owner.owner.execution_identity.agent_name for owner in running_api._owners} == {"helper", "code"}
        running.set()
        try:
            if cancel:
                await asyncio.Event().wait()
            return "from the child"
        finally:
            stopped.set()

    original = get_tool_by_name

    def build(name: str, *args: object, **kwargs: object) -> object:
        if name != "calculator":
            return original(name, *args, **kwargs)
        return Toolkit(name="calculator", tools=[lookup])

    monkeypatch.setattr(toolkit_builder, "get_tool_by_name", build)
    command = _call_and_wait("00000000-0000-4000-8000-000000000020", "calculator", "lookup", {})
    child = ScriptedProvider(steps=[[("run_shell_command", {"args": command})], "child done"])
    delegation = {"agent_name": "code", "task": "work", "title": "Read child report"}
    parent_call = ("run_subagent", delegation)
    if parent_mode == "minimal":
        parent_call = (
            "bash",
            {"command": _call_and_wait("00000000-0000-4000-8000-000000000021", "delegate", "run_subagent", delegation)},
        )
    parent = ScriptedProvider(steps=[[parent_call], "parent done"])
    ScriptedAgents({"helper": parent, "code": child}).install(monkeypatch)

    async with asyncio.timeout(20):
        if cancel:
            task = asyncio.create_task(_respond(runtime, agent_mode=parent_mode))
            try:
                await running.wait()
            finally:
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
        else:
            assert "parent done" in await _respond(runtime, agent_mode=parent_mode)
            parent_result = _tool_output(parent)
            assert "child done" in parent_result, parent_result
            assert "from the child" in _tool_output(child)
    assert STANDARD_CLI_NOTE in system_text(child.requests[0].messages)
    assert stopped.is_set()
    assert not running_api._owners


@pytest.mark.asyncio
async def test_stopping_minimal_cli_delegation_keeps_the_childs_finished_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    running_api: TurnToolRegistry,  # noqa: F811 - pytest fixture
) -> None:
    """Stop cancels the inline child; a later CLI continuation sends its completed work as history."""
    runtime = _helper_runtime(tmp_path, running_api, memory_backend="none")
    runtime.config.agents["helper"].delegate_to = ["code"]
    runtime.config.agents["code"] = AgentConfig(display_name="Code", tools=["calculator"])
    with_responder_access(runtime.config, "code", users=[runtime.requester_id])
    persist_entity_accounts(runtime.config, runtime.runtime_paths)
    working = asyncio.Event()

    async def wait_for_stop() -> None:
        working.set()
        await asyncio.Event().wait()

    finished = tool_call("calculate", "finished", action="add", a=2, b=3)
    child = ScriptedModel([calls(finished), [Await(wait_for_stop)], answer("Child continued")])
    start = _call_and_wait(
        str(uuid4()),
        "delegate",
        "run_subagent",
        {
            "agent_name": "code",
            "task": "Calculate",
            "title": "Read calculation",
        },
    )
    parent = ScriptedProvider(steps=[[("bash", {"command": start})]])
    ScriptedAgents({"helper": parent, "code": child}).install(monkeypatch)

    running = asyncio.create_task(_respond(runtime, agent_mode="minimal"))
    try:
        await asyncio.wait_for(working.wait(), 10)
    finally:
        request_task_cancel(running, cancel_source="user_stop")
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(running, 10)
    [path] = runtime.runtime_paths.storage_root.glob("agents/code/workspace/.mindroom/delegations/*/*/run.json")
    stopped = json.loads(path.read_text())
    assert stopped["status"] == "cancelled"
    assert not running_api._owners

    follow_up = _call_and_wait(
        str(uuid4()),
        "delegate",
        "continue_subagent",
        {
            "subagent_id": stopped["subagent_id"],
            "message": "What did you finish?",
        },
    )
    parent.steps.extend([[("bash", {"command": follow_up})], "Parent continued"])
    assert (await asyncio.wait_for(_respond(runtime, agent_mode="minimal"), 15)).endswith("Parent continued")
    [receipt] = _tool_outputs(parent, request=-1)
    assert "Child continued" in receipt
    assert len(child.requests) == 3
    history = child.requests[-1].messages
    assert [call for message in history for call in message.tool_calls or ()] == [finished]
    assert [message.content for message in history if message.tool_call_id == "finished"] == [
        '{"operation": "addition", "result": 5.0}',
    ]


@pytest.mark.asyncio
async def test_minimal_subagent_can_delegate_to_a_standard_grandchild_with_its_own_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    running_api: TurnToolRegistry,  # noqa: F811 - pytest fixture
) -> None:
    """The goal stays with the root; its minimal child delegates directly to a grandchild with a fresh grant."""
    runtime = _helper_runtime(tmp_path, running_api)
    runtime.config.agents["helper"].tools = ["shell"]
    runtime.config.agents["helper"].max_tool_calls_per_turn = 6
    runtime.config.agents["helper"].delegate_to = ["middle"]
    runtime.config.agents["middle"] = AgentConfig(display_name="Middle", tools=["shell"], delegate_to=["code"])
    runtime.config.agents["code"] = AgentConfig(display_name="Code", tools=["shell", "calculator"])
    for name in ("middle", "code"):
        with_responder_access(runtime.config, name, users=[runtime.requester_id])
    persist_entity_accounts(runtime.config, runtime.runtime_paths)
    start_middle = {"agent_name": "middle", "title": "Delegate through Bash", "task": "work", "minimal": True}
    root = ScriptedProvider(steps=[[("run_subagent", start_middle)], [("complete_goal", {})], "root done"])
    delegate = _call_and_wait(
        "00000000-0000-4000-8000-000000000030",
        "delegate",
        "run_subagent",
        {"agent_name": "code", "title": "Calculate through Bash", "task": "work"},
    )
    middle = ScriptedProvider(steps=[[("bash", {"command": delegate})], "middle done"])
    calculate = _call_and_wait(
        "00000000-0000-4000-8000-000000000031",
        "calculator",
        "calculate",
        {"action": "add", "a": 17, "b": 20},
    )
    sinks = []

    async def child_worker_progress() -> None:
        sink = get_call_progress_sink()
        sinks.append(sink)
        if sink is not None:
            sink("Starting the child's worker")
        note_call_refusal()
        await asyncio.sleep(0)

    grandchild = ScriptedModel(
        [
            [Await(child_worker_progress), *calls(tool_call("run_shell_command", "calculate", args=calculate))],
            answer("grandchild done"),
        ],
    )
    ScriptedAgents({"helper": root, "middle": middle, "code": grandchild}).install(monkeypatch)

    async with asyncio.timeout(20):
        assert "root done" in await _respond(runtime, owner_run=OwnerRun(OwnerRunOption.GOAL, "$goal"))
    first, completing, _final = root.requests
    assert "complete_goal" in offered_tools(first)
    assert "complete_goal" in offered_tools(completing)
    assert GOAL_INSTRUCTIONS in goal_context(first.messages)
    for provider in (middle, grandchild):
        assert "complete_goal" not in offered_tools(provider.requests[0])
        assert GOAL_INSTRUCTIONS not in goal_context(provider.requests[0].messages)
    assert "middle done" in _tool_output(root)
    delegation_output = _tool_output(middle)
    assert "grandchild done" in delegation_output
    [*_, receipt] = [json.loads(line) for line in delegation_output.splitlines() if line.startswith("{")]
    assert sinks == [None]
    assert (receipt["status"], receipt["progress"], receipt["error_kind"]) == ("completed", None, None)
    output = _tool_output(grandchild)
    receipts = [json.loads(line) for line in output.splitlines() if line.startswith("{")]
    assert receipts, output
    assert receipts[-1].get("status") == "completed", output
    assert "37" in str(receipts[-1]["outcome"]), output
    assert not running_api._owners


@pytest.mark.asyncio
async def test_cli_calls_share_state_with_the_run_a_subagent_result_continues(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    running_api: TurnToolRegistry,  # noqa: F811 - pytest fixture
) -> None:
    """After a subagent returns, CLI calls from the continued run's shell share that run's state with its native calls."""
    runtime = _helper_runtime(tmp_path, running_api)
    runtime.config.agents["helper"].delegate_to = ["code"]
    runtime.config.agents["code"] = AgentConfig(display_name="Code")
    with_responder_access(runtime.config, "code", users=[runtime.requester_id])
    persist_entity_accounts(runtime.config, runtime.runtime_paths)

    def remember(value: int) -> str:
        call = current_call()
        assert call is not None
        call.session_state["remembered"] = value
        return "remembered"

    def recall() -> str:
        call = current_call()
        assert call is not None
        return f"recalled:{call.session_state.get('remembered')}"

    original = get_tool_by_name

    def build(name: str, *args: object, **kwargs: object) -> object:
        if name != "calculator":
            return original(name, *args, **kwargs)
        return Toolkit(name="calculator", tools=[remember, recall])

    monkeypatch.setattr(toolkit_builder, "get_tool_by_name", build)
    provider = ScriptedProvider()
    ScriptedAgents({"helper": provider, "code": ScriptedModel([answer("child done")])}).install(monkeypatch)
    command = _call_and_wait("00000000-0000-4000-8000-000000000005", "calculator", "remember", {"value": 7})
    provider.steps = [
        [("run_subagent", {"agent_name": "code", "task": "work"})],
        [("run_shell_command", {"args": command})],
        [("recall", {})],
        "done",
    ]

    async with asyncio.timeout(60):
        assert "done" in await _respond(runtime)

    tool_outputs = _tool_outputs(provider, 3)
    assert '"status":"completed"' in tool_outputs[-2].replace(" ", ""), tool_outputs[-2]
    assert tool_outputs[-1] == "recalled:7", tool_outputs


@pytest.mark.asyncio
async def test_a_timer_cancelled_during_a_reply_does_not_keep_its_agent_alive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    running_api: TurnToolRegistry,  # noqa: F811 - pytest fixture
) -> None:
    """A cancelled timer keeps the context it was scheduled from until its deadline, which must not hold the CLI catalog."""
    runtime = _helper_runtime(tmp_path, running_api)
    timers: list[asyncio.TimerHandle] = []
    catalogs: list[weakref.ref[PreparedAgentToolCatalog]] = []

    async def wait() -> str:
        lifetime = current_cli_lifetime()
        assert lifetime is not None
        assert lifetime.owner is not None
        catalogs.append(weakref.ref(lifetime.owner.catalog))
        # Like a request timeout that was not needed: cancelled, yet scheduled until its deadline.
        timer = asyncio.get_running_loop().call_later(3600, lambda: None)
        timer.cancel()
        timers.append(timer)
        return "waited"

    original = get_tool_by_name

    def build(name: str, *args: object, **kwargs: object) -> object:
        if name != "calculator":
            return original(name, *args, **kwargs)
        return Toolkit(name="calculator", tools=[wait])

    monkeypatch.setattr(toolkit_builder, "get_tool_by_name", build)
    provider = ScriptedProvider()
    provider.install(monkeypatch)
    provider.steps = [[("wait", {})], "done"]

    assert "done" in await _respond(runtime)
    gc.collect()

    assert _tool_output(provider) == "waited"
    assert timers[0].cancelled()
    assert catalogs[0]() is None
