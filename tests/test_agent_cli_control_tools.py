"""Hidden control outcomes stop real Bash without inventing provider calls."""

# ruff: noqa: ANN001, ANN003, ANN202, ARG001, D103
from __future__ import annotations

import asyncio
import json
import sys
from dataclasses import replace
from typing import TYPE_CHECKING
from uuid import uuid4

import pytest

from mindroom.agent_cli.lifetime import cli_control_calls, response_cli_lifetime
from mindroom.agent_cli.protocol import ContextReadOperation, ToolCallOperation, ToolDescribeOperation
from mindroom.agent_cli.session import CliBashWindowRequiredError, CliTurnOwner, TurnToolRegistry
from mindroom.agent_cli.shell_contract import AgentCliShellEnv
from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.config.models import DefaultsConfig, ModelConfig
from mindroom.config.runtime import validate_config_with_runtime
from mindroom.custom_tools.compact_context import CompactContextTools
from mindroom.custom_tools.memory import MemoryTools
from mindroom.history.types import HistoryScope
from mindroom.interactive import parse_and_format_interactive
from mindroom.llm.events import ReportedCall
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.mcp.manager import MCPServerManager
from mindroom.mcp.toolkit import bind_mcp_server_manager
from mindroom.memory.functions import search_agent_memories
from mindroom.prompts import INTERACTIVE_QUESTION_PROMPT
from mindroom.session_storage.agent_storage import create_agent_state_storage, create_session_storage
from mindroom.tool_system.agent_tool_calls import DeferredAgentToolkit, execute_agent_tool_call
from mindroom.tool_system.metadata import get_tool_by_name
from mindroom.tool_system.output_files import ToolOutputFilePolicy
from mindroom.tool_system.plugins import config_plugins
from mindroom.tool_system.skills import Skill, SkillsToolkit
from mindroom.tool_system.tool_access import ToolKey
from mindroom.tool_system.tool_function import AdaptedToolkit, ToolGate
from mindroom.tool_system.toolkits import adapt_callable, adapt_toolkit
from mindroom.tool_system.worker_routing import agent_workspace_root_path
from mindroom.turn_continuation import continuation_decision_from_tools
from tests.access_schema_support import with_responder_access
from tests.delegation_helpers import _delegate_runtime_context
from tests.identity_helpers import entity_ids
from tests.minimal_agent_fixtures import (  # noqa: F401 - agent_cli_api is a pytest fixture
    agent_cli_api,
    cli_window,
    run_bash_batch,
    settled_receipt,
)
from tests.runtime_fixture_helpers import bind_runtime_paths
from tests.support.sessions import seed_session_row
from tests.support.turn_inputs import live_turn_tools_for_test
from tests.test_agent_tool_calls import _catalog, _toolkit
from tests.test_compact_context import _make_config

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
    decision = continuation_decision_from_tools(owner.control_calls, continuation_count=0)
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


async def _allow(key, arguments) -> None:
    return None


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
