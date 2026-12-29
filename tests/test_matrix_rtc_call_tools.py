"""Tests for materializing a MindRoom agent's tools and prompt for realtime and cascaded voice calls."""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import replace
from functools import partial
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock, MagicMock

import nio
import pytest
from structlog.testing import capture_logs

from mindroom.agent_loop.build import AgentBuild, AgentSurface, prompt_for_turn
from mindroom.agent_loop.prompt import _MATRIX_MARKDOWN_OUTPUT_FORMAT, MARKDOWN_OUTPUT_FORMAT, PromptSpec
from mindroom.agent_loop.spec import AgentSpec
from mindroom.agent_loop.tools import offered_toolkits
from mindroom.agents import create_agent
from mindroom.ai import TurnResult, _matches_goal_start_offer
from mindroom.ai_policy import AIPolicyError, allowed_tags
from mindroom.config.agent import AgentConfig, AgentPrivateConfig
from mindroom.config.ai_policy import AIPolicyConfig
from mindroom.config.approval import ApprovalRuleConfig, ToolApprovalConfig
from mindroom.config.budgets import BudgetsConfig
from mindroom.config.main import Config
from mindroom.config.models import BackgroundToolJobsConfig, ModelConfig, ModelPricing
from mindroom.helper_usage import HelperUsageOwner, get_helper_usage_owner, record_helper_usage
from mindroom.history.turn_recorder import TurnRecorder
from mindroom.hooks.context import HookBindings
from mindroom.hooks.types import EnrichmentItem
from mindroom.knowledge.availability import KnowledgeAvailability
from mindroom.knowledge.search import AgentKnowledge, KnowledgeSource, KnowledgeSourceDescription
from mindroom.knowledge.utils import KnowledgeAvailabilityDetail
from mindroom.llm.media import Image
from mindroom.llm.messages import system_text
from mindroom.llm.provider import ModelIdentity, ModelRequest
from mindroom.llm.runs import RunStatus
from mindroom.llm.usage import HelperUsage, ModelMetrics, RunMetrics, TokenCounts
from mindroom.matrix_rtc.call_tools import (
    _TEXT_CHAT_REQUIRED_MESSAGE,
    CallAgentTooling,
    _call_agent_run_state,
    _call_instructions,
    _CallAgentCache,
    _CallAgentRunState,
    _CallResponseTracker,
    _spoken,
    _wrap_tool_function,
    build_call_tools,
)
from mindroom.matrix_rtc.voice_agent import CallAgentResponse
from mindroom.memory.functions import MemoryPromptParts
from mindroom.message_target import MessageTarget
from mindroom.run_metadata_keys import AI_RUN_METADATA_KEY
from mindroom.runtime_resolution import resolve_agent_runtime
from mindroom.session_storage.store import ConversationStore
from mindroom.shell.background_scope import ShellBackgroundScope
from mindroom.thread_models import set_thread_model_override
from mindroom.tool_jobs.execution import agent_tool_middleware, offered_definitions
from mindroom.tool_jobs.instances import pin_background_tool_jobs
from mindroom.tool_jobs.resources import execution_resources
from mindroom.tool_jobs.runtime import register_background_runtime
from mindroom.tool_system import plugins as plugins_module
from mindroom.tool_system.authoring import passthrough_tool
from mindroom.tool_system.call_record import recording_tool_calls
from mindroom.tool_system.context_scope import get_tool_runtime_context, tool_runtime_context
from mindroom.tool_system.events import ToolTraceEntry
from mindroom.tool_system.invocation import ToolCall, ToolCallContext, run_tool_call
from mindroom.tool_system.plugins import config_plugins
from mindroom.tool_system.tool_function import AdaptedToolkit, ToolFunction, ToolGate, ToolValue
from mindroom.tool_system.toolkits import adapt_callable
from mindroom.tool_system.worker_routing import build_tool_execution_identity
from mindroom.usage.stats import collect_admin_usage
from mindroom.workers.runtime import idle_worker_cleanup_owner
from tests.access_schema_support import with_responder_access
from tests.authorization_helpers import (
    make_test_tool_runtime_context,
)
from tests.auxiliary_shell_helpers import scratch_runtime_paths
from tests.budget_helpers import budget_monitor_with_spend, set_month_spend
from tests.fakes.scripted_model import ScriptedModel, answer, calls, tool_call
from tests.fakes.token_counter import fake_token_counter
from tests.history_helpers import replay_settings
from tests.runtime_fixture_helpers import (
    bind_runtime_paths,
    make_conversation_reader_mock,
    make_relation_lookup,
    test_runtime_paths,
)
from tests.support.delivery import delivered_matrix_side_effect
from tests.support.turn_mocks import install_model_providers, make_turn_context
from tests.tool_job_helpers import tool_job_runtime
from tests.turn_model_helpers import turn_model

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Mapping

    from mindroom.constants import RuntimePaths
    from mindroom.history.interrupted_replay import InterruptedReplaySnapshot
    from mindroom.llm.provider import TokenCounter
    from mindroom.response_turn import ResponseTurnContext, TurnSinks
    from mindroom.session_storage.types import ConversationSession
    from mindroom.tool_system.invocation import ToolMiddleware, ToolNext
    from mindroom.tool_system.runtime_context import ToolRuntimeContext, ToolRuntimeSupport
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

AGENT = "helper"
REQUESTER = "@alice:example.org"
_USAGE_OWNER = HelperUsageOwner(storage_factory=MagicMock(), session_id="call")
_CALL_CONTEXT = ToolCallContext(run_id="call:voice", session_id="call", user_id=REQUESTER)
_EMPTY_SCHEMA = {"type": "object", "properties": {}}


@asynccontextmanager
async def _authorized_call_operation() -> AsyncIterator[bool]:
    """Model a live admitted caller for call-tool unit tests."""
    yield True


def _interruption(run_id: str, snapshot: InterruptedReplaySnapshot) -> dict[str, object]:
    """Return what a call stores of an interrupted reply: its run and the facts of its record."""
    return {
        "run_id": run_id,
        "user_message": snapshot.user_message,
        "user_message_is_structured": snapshot.user_message_is_structured,
        "partial_text": snapshot.partial_text,
        "completed_tools": snapshot.completed_tools,
        "interrupted_tools": snapshot.interrupted_tools,
        "run_metadata": snapshot.run_metadata,
        "original_status": snapshot.original_status,
    }


async def _unconnected() -> None:
    """Connect nothing, for a function whose toolkit holds no connection."""


def _ready_knowledge() -> AgentKnowledge:
    """Return an agent's knowledge handle over one published index."""
    source = KnowledgeSource(description=KnowledgeSourceDescription(base_id="docs", description=""), index=object())
    return AgentKnowledge(sources=(source,))


def _config() -> Config:
    return Config(agents={AGENT: AgentConfig(display_name="Helper")}, models={})


def _context() -> SimpleNamespace:
    # The wrapper only stores and re-binds the context, and a call reads whether it may save its result to a file; a
    # stand-in suffices.
    return SimpleNamespace(
        room_id="!room:example.org",
        current_config=_config(),
        hooks=HookBindings(registry=object()),  # type: ignore[arg-type]
        orchestrator=None,
        tool_output_paths=True,
    )


def _runtime_context(
    *,
    config: Config,
    runtime_paths: object,
    target: MessageTarget,
    hook_registry: object | None = None,
    orchestrator: object | None = None,
) -> ToolRuntimeContext:
    """Build the real typed call context expected by production code."""
    client = MagicMock()
    client.room_get_state = AsyncMock(
        return_value=nio.RoomGetStateResponse(
            events=[{"type": "m.room.member", "state_key": REQUESTER, "content": {"membership": "join"}}],
            room_id=target.room_id,
        ),
    )
    return make_test_tool_runtime_context(
        agent_name=AGENT,
        target=target,
        requester_id=REQUESTER,
        client=client,
        config=config,
        runtime_paths=runtime_paths,  # type: ignore[arg-type]
        relations=make_relation_lookup(),
        conversation_reader=make_conversation_reader_mock(),
        hooks=HookBindings(registry=hook_registry or MagicMock()),  # type: ignore[arg-type]
        orchestrator=orchestrator,  # type: ignore[arg-type]
    )


def _bound_tool_context() -> ToolRuntimeContext:
    """Return the tool runtime context the call bound around its agent turn."""
    context = get_tool_runtime_context()
    assert context is not None
    return context


def _function(
    entrypoint: Callable[..., Any],
    parameters: dict[str, Any] | None = None,
    *,
    name: str = "add",
    gate: ToolGate | None = None,
) -> ToolFunction:
    if parameters is None:
        return replace(adapt_callable(entrypoint), name=name, description="Add two numbers", gate=gate)
    return replace(
        adapt_callable(passthrough_tool(name=name, description="Add two numbers", parameters=parameters)(entrypoint)),
        gate=gate,
    )


def _toolkit(*functions: ToolFunction, name: str = "call_tools") -> AdaptedToolkit:
    return AdaptedToolkit(
        name=name,
        functions=tuple(replace(fn, toolkit=name, registered_toolkit=name) for fn in functions),
        instructions=None,
    )


def _build(
    *toolkits: AdaptedToolkit,
    policy: tuple[ToolMiddleware, ...] = (),
    role: str = "THE CHAT ROLE",
) -> AgentBuild:
    """Return an agent build offering ``toolkits`` under the tool-call ``policy``, as ``create_agent`` returns one."""
    return AgentBuild(
        spec=AgentSpec(
            id=AGENT,
            name="Helper",
            model=ScriptedModel([]),
            system_messages=(),
            toolkits=offered_toolkits(list(toolkits), agent=AGENT),
        ),
        prompt=PromptSpec(role=role, instructions=()),
        request_template=ModelRequest(messages=()),
        history_settings=replay_settings(),
        surface=AgentSurface(
            mode="standard",
            cli_shell=False,
            deferred=(),
            context_documents=(),
            context_files=(),
            knowledge_sources=(),
            output_file_policy=None,
        ),
        tool_policy=policy,
        tool_jobs=None,
    )


def test_a_plugin_start_goal_does_not_invalidate_a_voice_build() -> None:
    """A caller's tool sharing the name of the native goal offer does not change that offer."""
    plugin_tool = _toolkit(_function(lambda: "Plugin result", name="start_goal"), name="plugin")
    build = _build(plugin_tool)
    turn = replace(make_turn_context(AGENT), inline_tools=True, reusable_build=build)
    assert _matches_goal_start_offer(build, turn)


def test_a_call_s_build_leaves_out_the_chat_s_markdown_format() -> None:
    """A call speaks its replies, so its build drops the Markdown block the chat prompt states."""
    build = _build()
    chat = replace(
        build,
        prompt=replace(
            build.prompt,
            markdown=True,
            markdown_format=_MATRIX_MARKDOWN_OUTPUT_FORMAT,
            turn_context="Today.",
        ),
    )

    assert _MATRIX_MARKDOWN_OUTPUT_FORMAT in system_text(prompt_for_turn(chat))
    instructions = _call_instructions(_spoken(chat))
    assert MARKDOWN_OUTPUT_FORMAT not in instructions
    assert _MATRIX_MARKDOWN_OUTPUT_FORMAT not in instructions
    assert instructions == "<your_role>\nTHE CHAT ROLE\n</your_role>\n\nToday."


def _functions(build: AgentBuild) -> Mapping[str, ToolFunction]:
    return build.spec.functions


def _wrap(function: ToolFunction, *, middleware: tuple[ToolMiddleware, ...] = ()):  # noqa: ANN202
    return _wrap_tool_function(
        function,
        middleware=middleware,
        call_context=_CALL_CONTEXT,
        context=_context(),  # type: ignore[arg-type]
        agent_name=AGENT,
        authorize_operation=_authorized_call_operation,
        usage_owner=_USAGE_OWNER,
        shell_scope=ShellBackgroundScope(),
        connect=_unconnected,
    )


def _tool_names(tools: tuple[Any, ...]) -> list[str]:
    return [tool.info.raw_schema["name"] for tool in tools]


def _ollama_config(runtime_paths: object, **agent: Any) -> Config:  # noqa: ANN401
    """Return a one-agent config on a local model whose builds never contact a provider."""
    return bind_runtime_paths(
        Config(
            agents={AGENT: AgentConfig(display_name="Helper", **agent)},
            models={"default": ModelConfig(provider="ollama", id="test")},
        ),
        runtime_paths,  # type: ignore[arg-type]
    )


def _identity(runtime_paths: RuntimePaths) -> ToolExecutionIdentity:
    return build_tool_execution_identity(
        channel="matrix",
        agent_name=AGENT,
        runtime_paths=runtime_paths,
        requester_id=REQUESTER,
        room_id="!room:example.org",
        thread_id=None,
        resolved_thread_id=None,
        session_id="!room:example.org",
    )


def _room_target() -> MessageTarget:
    """Return the room-level target a call in ``!room:example.org`` runs its turns for."""
    return MessageTarget(
        room_id="!room:example.org",
        source_thread_id=None,
        resolved_thread_id=None,
        reply_to_event_id=None,
        session_id="!room:example.org",
    )


def _tool_support(config: Config, runtime_paths: object) -> SimpleNamespace:
    """Return the call manager's tool support for the requester in one Matrix room."""
    return SimpleNamespace(
        build_context=lambda target, **_kwargs: _runtime_context(
            config=config,
            runtime_paths=runtime_paths,
            target=target,
        ),
    )


def _chat_build(config: Config, runtime_paths: RuntimePaths, context: ToolRuntimeContext) -> AgentBuild:
    """Return the build a text-chat reply in the call's room runs for the call's requester."""
    return create_agent(
        AGENT,
        config,
        runtime_paths,
        context.execution_identity,
        supports_native_tool_approval=True,
        knowledge=None,
        model=turn_model(config, runtime_paths, AGENT),
        plugins=config_plugins(config, runtime_paths),
    )


@pytest.mark.parametrize("enabled", [False, True])
def test_voice_thread_uses_the_same_worker_for_built_and_composed_tools(tmp_path: Path, enabled: bool) -> None:
    """A voice dispatch has a real Matrix thread even though it does not own a chat reply turn ID."""
    runtime_paths = replace(test_runtime_paths(tmp_path), process_env={"MINDROOM_WORKER_BACKEND": "kubernetes"})
    config = _ollama_config(runtime_paths, thread_workers=enabled)
    target = replace(_room_target(), source_thread_id="$thread", resolved_thread_id="$thread")
    context = _runtime_context(config=config, runtime_paths=runtime_paths, target=target)
    assert context.turn_id is None
    build = _chat_build(config, runtime_paths, context)
    route = context.resolve_worker_target().thread_worker_key
    assert route == build.spec.thread_worker_key
    assert (route is not None) == enabled


def _cached_call_build(config: Config, runtime_paths: RuntimePaths, context: ToolRuntimeContext) -> AgentBuild:
    """Return the build a cascaded or Live call's cache makes for its turns."""
    cache = _CallAgentCache(
        agent_name=AGENT,
        config=config,
        runtime_paths=runtime_paths,
        context=context,
        active_model_name=None,
    )
    build, _ = cache._build(knowledge=None, refresh_scheduler=None)
    return build


@pytest.mark.asyncio
async def test_realtime_call_tool_does_not_run_after_authorization_is_revoked() -> None:
    """A realtime provider cannot invoke a tool after current call access is denied."""
    calls: list[dict[str, object]] = []

    async def entrypoint(a: int, b: int) -> str:
        calls.append({"a": a, "b": b})
        return "unexpected"

    @asynccontextmanager
    async def denied_operation() -> AsyncIterator[bool]:
        yield False

    wrapped = _wrap_tool_function(
        _function(entrypoint),
        middleware=(),
        call_context=_CALL_CONTEXT,
        context=_context(),  # type: ignore[arg-type]
        agent_name=AGENT,
        authorize_operation=denied_operation,
        usage_owner=_USAGE_OWNER,
        shell_scope=ShellBackgroundScope(),
        connect=_unconnected,
    )

    assert await wrapped({"a": 2, "b": 3}) == "Call access was revoked before this tool could run."
    assert calls == []


@pytest.mark.parametrize("jobs", [False, True], ids=["paused-run", "job-approval"])
@pytest.mark.asyncio
async def test_call_agent_keeps_chat_tool_surface_and_refuses_text_chat_functions(
    tmp_path: Path,
    *,
    jobs: bool,
) -> None:
    """The cached call agent keeps the chat surface except for history lookup and the Markdown format.

    No job runtime runs here, so chat's prompt has no background-job guidance for the call's to leave out either.
    A gated call is refused in a call whether chat would pause for it or ask as its job, before any other tool-call
    policy sees it, so no card is posted and nothing is recorded.
    """
    runtime_paths = test_runtime_paths(tmp_path)
    config = bind_runtime_paths(
        Config(
            agents={
                AGENT: AgentConfig(display_name="Helper", tools=["calculator", "sleep"], delegate_to=["other"]),
                "other": AgentConfig(display_name="Other"),
            },
            models={"default": ModelConfig(provider="ollama", id="test")},
            tool_approval=ToolApprovalConfig(rules=[ApprovalRuleConfig(match="calculate", action="require_approval")]),
            background_tool_jobs=BackgroundToolJobsConfig(enabled=jobs),
        ),
        runtime_paths,
    )
    context = _runtime_context(config=config, runtime_paths=runtime_paths, target=_room_target())
    call_build = _cached_call_build(config, runtime_paths, context)
    chat_build = _chat_build(config, runtime_paths, context)
    call_functions = _functions(call_build)
    chat_functions = _functions(chat_build)

    assert list(chat_functions) == [*call_functions, "read_tool_output"]
    assert _MATRIX_MARKDOWN_OUTPUT_FORMAT in system_text(prompt_for_turn(chat_build))
    assert _MATRIX_MARKDOWN_OUTPUT_FORMAT not in system_text(prompt_for_turn(call_build))
    assert system_text(prompt_for_turn(call_build)) == system_text(
        prompt_for_turn(replace(chat_build, prompt=replace(chat_build.prompt, markdown=False))),
    )
    assert chat_functions["calculate"].gate is (ToolGate.JOB if jobs else ToolGate.POLICY)
    add = call_functions["calculate"]
    assert add.gate is None
    # Chat can run a subagent call as a job; the voice call runs it inline.
    assert chat_functions["run_subagent"].gate is None
    assert call_functions["run_subagent"].gate is None

    started: list[str] = []

    class _Recorder:
        async def started(self, tool_name: str, _args: Mapping[str, object]) -> str:
            started.append(tool_name)
            return tool_name

        async def finished(self, *_args: object) -> None:
            return None

    with recording_tool_calls(_Recorder()):
        refused = await run_tool_call(
            add,
            {"action": "add", "a": 1, "b": 2},
            _CALL_CONTEXT,
            middleware=agent_tool_middleware(call_build),
        )
        slept = await run_tool_call(
            call_functions["sleep"],
            {"seconds": 0},
            _CALL_CONTEXT,
            middleware=agent_tool_middleware(call_build),
        )

    assert refused.value == _TEXT_CHAT_REQUIRED_MESSAGE
    assert "Slept for 0 seconds" in str(slept.value)
    assert started == ["sleep"]
    # The call refuses only what needs text chat; its delegation goes on to run the child turn.
    refuse = call_build.tool_policy[0]

    async def delegate(_arguments: dict[str, object]) -> str:
        return "delegated"

    delegation = ToolCall(function=call_functions["run_subagent"], arguments={}, context=_CALL_CONTEXT)
    assert await refuse(delegation, delegate) == "delegated"


@pytest.mark.parametrize("realtime", [False, True], ids=["cascaded", "realtime"])
@pytest.mark.asyncio
async def test_a_call_s_agent_is_not_offered_background_subagent_waits(tmp_path: Path, *, realtime: bool) -> None:
    """A call runs its tools inline, so its agent is never told a subagent call can continue as a background job.

    Chat's agent, built while the same instance runs background jobs, is told so.
    """
    runtime_paths = test_runtime_paths(tmp_path)
    config = bind_runtime_paths(
        Config(
            agents={
                AGENT: AgentConfig(display_name="Helper", delegate_to=["other"]),
                "other": AgentConfig(display_name="Other"),
            },
            models={"default": ModelConfig(provider="ollama", id="test")},
            background_tool_jobs=BackgroundToolJobsConfig(enabled=True),
        ),
        runtime_paths,
    )
    pin_background_tool_jobs(config, runtime_paths)
    runtime = await tool_job_runtime(runtime_paths.storage_root)
    register_background_runtime(runtime_paths, runtime)
    try:
        context = _runtime_context(config=config, runtime_paths=runtime_paths, target=_room_target())
        chat_build = _chat_build(config, runtime_paths, context)
        chat_fn = _functions(chat_build)["run_subagent"]
        assert chat_build.tool_jobs is not None
        async with execution_resources():
            with tool_runtime_context(context):
                [chat_definition] = offered_definitions(chat_build.tool_jobs, (chat_fn.definition(),))
        if realtime:
            tooling = await build_call_tools(
                agent_name=AGENT,
                config=config,
                runtime_paths=runtime_paths,
                tool_support=_tool_support(config, runtime_paths),  # type: ignore[arg-type]
                room_id="!room:example.org",
                requester_id=REQUESTER,
                authorize_operation=_authorized_call_operation,
            )
            [call_schema] = [
                tool.info.raw_schema for tool in tooling.tools if tool.info.raw_schema["name"] == "run_subagent"
            ]
            call_properties = call_schema["parameters"]["properties"]
            description = call_schema["description"]
            instructions = tooling.instructions
        else:
            call_build = _cached_call_build(config, runtime_paths, context)
            call_fn = _functions(call_build)["run_subagent"]
            call_properties = call_fn.parameters["properties"]
            description = call_fn.description
            instructions = _call_instructions(call_build)
    finally:
        await runtime.shutdown()

    background_instructions = config.get_prompt("DELEGATE_BACKGROUND_JOB_INSTRUCTIONS")
    assert "background_after" in chat_definition.parameters["properties"]
    assert "Waits inline;" not in (chat_definition.description or "")
    assert background_instructions in system_text(prompt_for_turn(chat_build))
    assert "background_after" not in call_properties
    assert "Waits inline;" in (description or "")
    assert background_instructions not in instructions


@pytest.mark.asyncio
async def test_call_agent_cache_build_cancellation_waits_for_the_build(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancellation during a build waits for the accepted build to finish and keeps nothing it produced."""
    build_started = Event()
    release_build = Event()
    build_finished = Event()

    def _create_agent(*_args: object, **_kwargs: object) -> AgentBuild:
        build_started.set()
        if not release_build.wait(timeout=5):
            msg = "test did not release cached agent construction"
            raise TimeoutError(msg)
        build_finished.set()
        return _build()

    async def render(_build: AgentBuild, _refused: frozenset[str]) -> str:
        return "rendered"

    monkeypatch.setattr("mindroom.matrix_rtc.call_tools.create_agent", _create_agent)
    config = _config()
    runtime_paths = test_runtime_paths(tmp_path)
    cache = _CallAgentCache(
        agent_name=AGENT,
        config=config,
        runtime_paths=runtime_paths,
        context=_runtime_context(config=config, runtime_paths=runtime_paths, target=_room_target()),
        active_model_name="default",
    )

    run_task = asyncio.create_task(
        cache.run(
            knowledge=None,
            refresh_scheduler=None,
            active_model_name=cache.active_model_name,
            operation=render,
        ),
    )
    try:
        assert await asyncio.to_thread(build_started.wait, 5)
        run_task.cancel()
        await asyncio.sleep(0)
        assert not run_task.done()

        release_build.set()
        with pytest.raises(asyncio.CancelledError):
            await run_task
    finally:
        release_build.set()
        await asyncio.gather(run_task, return_exceptions=True)

    assert build_finished.is_set()
    assert cache.build is None


@pytest.mark.asyncio
async def test_wrapped_tool_executes_sync_entrypoint_off_the_loop_in_context() -> None:
    """Sync entrypoints run in a worker thread with the call's runtime context bound."""
    seen: list[tuple[object, int]] = []

    def add(a: int, b: int) -> int:
        seen.append((get_tool_runtime_context(), threading.get_ident()))
        return a + b

    assert await _wrap(_function(add))({"a": 2, "b": 3}) == "5"
    assert seen
    assert seen[0][0] is not None
    assert seen[0][1] != threading.get_ident()


@pytest.mark.asyncio
async def test_wrapped_tool_executes_async_entrypoint() -> None:
    """Async entrypoints are awaited directly."""

    async def add(a: int, b: int) -> str:
        return f"sum={a + b}"

    assert await _wrap(_function(add))({"a": 1, "b": 1}) == "sum=2"


@pytest.mark.asyncio
async def test_retained_voice_tool_uses_the_live_agent_zone() -> None:
    """Speech transport does not impose an agent zone, but the realtime model's tool call inherits one."""
    context = _context()

    def observe(a: int, b: int) -> str:
        return f"{a + b}: {sorted(allowed_tags(None, 'ai_tool') or ())}"

    wrapped = _wrap_tool_function(
        _function(observe),
        middleware=(),
        call_context=_CALL_CONTEXT,
        context=context,  # type: ignore[arg-type]
        agent_name=AGENT,
        authorize_operation=_authorized_call_operation,
        usage_owner=_USAGE_OWNER,
        shell_scope=ShellBackgroundScope(),
        connect=_unconnected,
    )
    context.current_config.agents[AGENT].allow_ai_tags = ["local"]
    assert await wrapped({"a": 2, "b": 3}) == "5: ['local']"
    context.current_config.agents[AGENT].allow_ai_tags = ["remote"]
    assert await wrapped({"a": 2, "b": 3}) == "5: ['remote']"
    assert allowed_tags(None, "ai_tool") is None


@pytest.mark.asyncio
async def test_wrapped_tool_gives_the_realtime_model_the_text_of_a_tool_result() -> None:
    """A tool that returns a tool result, as MCP-backed tools do, gives the voice model its text, not its repr."""

    async def add(a: int, b: int) -> ToolValue:
        return ToolValue(content=f"sum={a + b}")

    assert await _wrap(_function(add))({"a": 1, "b": 1}) == "sum=2"


@pytest.mark.asyncio
async def test_wrapped_ordinary_tool_result_stays_capped() -> None:
    """The builtin result allowance does not apply to other tools, even if one uses the same name."""
    function = _function(lambda: "x" * 8_001, name="find_ui")
    assert await _wrap(function)({}) == "x" * 8_000 + " …(truncated)"


@pytest.mark.asyncio
async def test_wrapped_tool_runs_under_the_builds_tool_call_policy() -> None:
    """A voice tool call runs through the build's policy, which sees the call and may change its result."""
    calls: list[str] = []
    seen: list[tuple[str, dict[str, object], str | None]] = []

    def add(a: int, b: int) -> int:
        calls.append("tool")
        return a + b

    async def policy(call: ToolCall, call_next: ToolNext) -> object:
        seen.append((call.function.name, dict(call.arguments), call.context.user_id))
        return f"hooked={await call_next(call.arguments)}"

    assert await _wrap(_function(add), middleware=(policy,))({"a": 2, "b": 4}) == "hooked=6"
    assert calls == ["tool"]
    assert seen == [("add", {"a": 2, "b": 4}, REQUESTER)]


@pytest.mark.asyncio
async def test_wrapped_tool_does_not_run_when_the_policy_declines_it() -> None:
    """A policy that answers the call itself, such as a declining plugin hook, keeps the tool from running."""
    calls: list[object] = []

    def add(a: int, b: int) -> int:
        calls.append((a, b))
        return a + b

    async def decline(_call: ToolCall, _call_next: ToolNext) -> object:
        return "Tool approval is required; use the text chat."

    result = await _wrap(_function(add), middleware=(decline,))({"a": 1, "b": 2})

    assert "approval" in result.lower()
    assert calls == []


@pytest.mark.asyncio
async def test_wrapped_tool_reports_failures_to_the_model(tmp_path: Path) -> None:
    """Even when live config vetoes diagnostic details, the model still receives the actual error."""

    def boom() -> None:
        msg = "database on fire"
        raise RuntimeError(msg)

    config = _config()
    live_config = config.model_copy(deep=True)
    context = replace(
        _runtime_context(config=config, runtime_paths=test_runtime_paths(tmp_path), target=_room_target()),
        config_provider=lambda: live_config,
    )
    wrapped = _wrap_tool_function(
        _function(boom, parameters=_EMPTY_SCHEMA, name="boom"),
        middleware=(),
        call_context=_CALL_CONTEXT,
        context=context,
        agent_name=AGENT,
        authorize_operation=_authorized_call_operation,
        usage_owner=_USAGE_OWNER,
        shell_scope=ShellBackgroundScope(),
        connect=_unconnected,
    )

    with capture_logs() as inherited_logs:
        assert await wrapped({}) == "Tool boom failed: database on fire"
    live_config.agents[AGENT].log_llm_requests = False
    with capture_logs() as opted_out_logs:
        assert await wrapped({}) == "Tool boom failed: database on fire"

    warning = {"event": "call_tool_failed", "log_level": "warning", "tool": "boom", "agent": AGENT}
    assert [entry for entry in inherited_logs if entry["event"] == "call_tool_failed"] == [
        {**warning, "error": "database on fire"},
    ]
    assert [entry for entry in opted_out_logs if entry["event"] == "call_tool_failed"] == [
        {**warning, "error_type": "RuntimeError"},
    ]


def _add_numbers(a: int, b: int) -> int:
    """Add two numbers.

    Args:
        a: First number.
        b: Second number.

    """
    return a + b


def _ping() -> str:
    """Check that the service answers."""
    return "pong"


def _mcp_function(parameters: dict[str, Any]) -> ToolFunction:
    """Return a function built the way the MCP toolkit builds one: the server's schema, used as is."""

    @passthrough_tool(name="docs_search", description="Search the docs.", parameters=parameters)
    async def call_tool(**_kwargs: object) -> str:
        return "ok"

    return adapt_callable(call_tool)


_SEARCH_SCHEMA = {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}


@pytest.mark.parametrize(
    ("function", "expected"),
    [
        pytest.param(replace(adapt_callable(_add_numbers), name="add"), None, id="derived-with-arguments"),
        pytest.param(replace(adapt_callable(_ping), name="ping"), None, id="derived-without-arguments"),
        pytest.param(_mcp_function(_SEARCH_SCHEMA), _SEARCH_SCHEMA, id="mcp-schema"),
    ],
)
def test_realtime_schemas_are_the_schemas_every_other_model_is_offered(
    function: ToolFunction,
    expected: dict[str, object] | None,
) -> None:
    """The realtime model reads a function's parameters schema as text chat offers it, an MCP tool's as sent."""
    parameters = _wrap(function).info.raw_schema["parameters"]

    assert parameters == function.parameters
    if expected is not None:
        assert parameters == expected


def test_realtime_schemas_send_an_empty_schema_as_an_object_without_properties() -> None:
    """A tool that supplies an empty schema reaches the realtime model as an object without properties."""
    assert _wrap(_mcp_function({})).info.raw_schema["parameters"] == {"type": "object", "properties": {}}


@pytest.mark.asyncio
async def test_call_responder_prepares_full_requester_prompt_before_first_turn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live must receive every context file before delegating, without crossing caller scopes."""
    runtime_paths = test_runtime_paths(tmp_path)
    config = bind_runtime_paths(
        Config(
            agents={
                AGENT: AgentConfig(
                    display_name="Helper",
                    instructions=["Keep the caller's preferences."],
                    private=AgentPrivateConfig(per="user_agent", context_files=["USER.md", "SOUL.md"]),
                ),
            },
            models={"default": ModelConfig(provider="ollama", id="test")},
        ),
        runtime_paths,
    )

    async def respond(turn: ResponseTurnContext, *_args: object, **_kwargs: object) -> TurnResult:
        assert turn.reusable_build is not None
        return TurnResult(system_text(prompt_for_turn(turn.reusable_build)))

    monkeypatch.setattr("mindroom.ai.ai_response", respond)
    for requester, name, other in (("@alice:example.org", "Alice", "Bob"), ("@bob:example.org", "Bob", "Alice")):
        identity = build_tool_execution_identity(
            channel="matrix",
            agent_name=AGENT,
            runtime_paths=runtime_paths,
            requester_id=requester,
            room_id="!call:example.org",
            thread_id=None,
            resolved_thread_id=None,
            session_id=requester,
        )
        workspace = resolve_agent_runtime(
            AGENT,
            config,
            runtime_paths,
            execution_identity=identity,
            create=True,
        ).workspace
        assert workspace is not None
        (workspace.root / "USER.md").write_text(f"The caller is {name}.")
        (workspace.root / "SOUL.md").write_text("Use a warm, concise voice.")
        support = SimpleNamespace(
            build_context=lambda target, *, user_id, **_kwargs: make_test_tool_runtime_context(
                agent_name=AGENT,
                target=target,
                requester_id=user_id,
                client=MagicMock(),
                config=config,
                runtime_paths=runtime_paths,
                relations=make_relation_lookup(),
                conversation_reader=make_conversation_reader_mock(),
                hooks=HookBindings(registry=MagicMock()),
            ),
        )
        tooling = await build_call_tools(
            agent_name=AGENT,
            config=config,
            runtime_paths=runtime_paths,
            tool_support=support,
            room_id="!call:example.org",
            requester_id=requester,
            session_id=requester,
            authorize_operation=_authorized_call_operation,
            enable_responder=True,
            reconcile_spoken_response=False,
        )
        assert tooling.close is not None
        try:
            assert tooling.get_system_prompt is not None
            prompt = await tooling.get_system_prompt()
            assert f"The caller is {name}." in prompt
            assert f"The caller is {other}." not in prompt
            assert "Use a warm, concise voice." in prompt
            assert "Keep the caller's preferences." in prompt
            assert tooling.tools == ()
            # The first delegated turn reuses the prepared build and its context snapshot.
            (workspace.root / "USER.md").write_text("This file changed after the call started.")
            assert tooling.responder is not None
            response = await tooling.responder("Who am I?", None)
            assert f"The caller is {name}." in response.text
            assert "This file changed" not in response.text
        finally:
            await tooling.close()


@pytest.mark.asyncio
async def test_each_transcript_of_a_call_runs_its_tools_under_a_turn_id_of_its_own(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A call's transcripts are separate turns, so the tool calls of each carry a turn ID the other's do not."""
    runtime_paths = test_runtime_paths(tmp_path)
    config = _ollama_config(runtime_paths)
    turn_ids: list[str | None] = []

    async def respond(*_args: object, **_kwargs: object) -> TurnResult:
        turn_ids.append(_bound_tool_context().turn_id)
        return TurnResult("Sure.")

    monkeypatch.setattr("mindroom.ai.ai_response", respond)
    tooling = await build_call_tools(
        agent_name=AGENT,
        config=config,
        runtime_paths=runtime_paths,
        tool_support=_tool_support(config, runtime_paths),
        room_id="!call:example.org",
        requester_id=REQUESTER,
        authorize_operation=_authorized_call_operation,
        enable_responder=True,
        reconcile_spoken_response=False,
    )
    assert tooling.close is not None
    try:
        assert tooling.responder is not None
        await tooling.responder("What time is it?", None)
        await tooling.responder("And the weather?", None)
    finally:
        await tooling.close()

    assert len(turn_ids) == 2
    assert len(set(turn_ids) - {None}) == 2


@pytest.mark.asyncio
async def test_realtime_tools_do_not_need_chat_but_responder_turns_do(tmp_path: Path) -> None:
    """A speech-only deployment can use realtime tools, but a delegated chat turn is still refused."""
    runtime_paths = test_runtime_paths(tmp_path)
    config = _ollama_config(runtime_paths, instructions=["Help the person on the call."])
    config.ai_policy = AIPolicyConfig(default="any", purposes={"chat": []})
    build = partial(
        build_call_tools,
        agent_name=AGENT,
        config=config,
        runtime_paths=runtime_paths,
        tool_support=_tool_support(config, runtime_paths),
        room_id="!room:example.org",
        requester_id=REQUESTER,
        authorize_operation=_authorized_call_operation,
    )
    rates: list[float] = []
    realtime = await build(set_speaking_rate=rates.append)
    assert "Help the person on the call." in realtime.instructions
    control = realtime.tools[_tool_names(realtime.tools).index("set_speaking_rate")]
    await control({"rate": 1.1})
    assert rates == [1.1]
    assert realtime.close is not None
    await realtime.close()

    delegated = await build(enable_responder=True)
    assert delegated.responder is not None
    with pytest.raises(AIPolicyError, match="blocked for chat"):
        await delegated.responder("Can you help?", None)


@pytest.mark.asyncio
async def test_build_call_tools_returns_same_agent_prompt_and_tools(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The bridge materializes the chat agent's functions and system prompt for the call's requester."""
    call_contexts: list[ToolCallContext] = []

    def add(a: int, b: int) -> int:
        runtime_context = get_tool_runtime_context()
        assert runtime_context is not None
        assert runtime_context.tool_function_filter is not None
        assert runtime_context.tool_function_filter(native_only)
        return a + b

    async def record_call(call: ToolCall, call_next: ToolNext) -> object:
        call_contexts.append(call.context)
        return await call_next(call.arguments)

    built = _build(_toolkit(_function(add)), policy=(record_call,))
    native_only = replace(built.spec.model_functions["add"], bind_run=MagicMock())
    create_calls: list[tuple[object, ...]] = []
    create_kwargs: dict[str, object] = {}
    knowledge = object()
    refresh_scheduler = object()
    config = _config()
    runtime_paths = test_runtime_paths(tmp_path)
    execution_identity = build_tool_execution_identity(
        channel="matrix",
        agent_name=AGENT,
        runtime_paths=runtime_paths,
        requester_id=REQUESTER,
        room_id="!room:example.org",
        thread_id=None,
        resolved_thread_id=None,
        session_id="!room:example.org",
    )
    knowledge_calls: list[dict[str, object]] = []

    def fake_create_agent(*args: object, **kwargs: object) -> AgentBuild:
        # Bind the real signature so a stale keyword fails here instead of in production.
        inspect.signature(create_agent).bind(*args, **kwargs)
        create_calls.append(args)
        create_kwargs.update(kwargs)
        offered_filter = kwargs["tool_function_filter"]
        assert callable(offered_filter)
        assert not offered_filter(native_only)
        return built

    monkeypatch.setattr("mindroom.matrix_rtc.call_tools.create_agent", fake_create_agent)

    async def fake_resolve_knowledge(*_args: object, **kwargs: object) -> SimpleNamespace:
        knowledge_calls.append(kwargs)
        return SimpleNamespace(knowledge=knowledge)

    monkeypatch.setattr(
        "mindroom.matrix_rtc.call_tools.resolve_agent_knowledge_access_async",
        fake_resolve_knowledge,
    )
    seen_targets: list[MessageTarget] = []
    built_contexts: list[ToolRuntimeContext] = []

    class StrictToolSupport:
        def build_context(
            self,
            target: MessageTarget,
            *,
            user_id: str | None,
            agent_name: str | None = None,
            active_model_name: str | None = None,
        ) -> ToolRuntimeContext:
            assert user_id == REQUESTER
            assert agent_name == AGENT
            assert active_model_name == "default"
            seen_targets.append(target)
            context = _runtime_context(
                config=config,
                runtime_paths=runtime_paths,
                target=target,
                orchestrator=SimpleNamespace(knowledge_refresh_scheduler=refresh_scheduler, budgets=None),
            )
            built_contexts.append(context)
            # A publication after the turn captured its plugins must not reach the turn's agent build.
            plugins_module.publish_plugins(plugins_module.PluginGeneration())
            return context

    tooling = await build_call_tools(
        agent_name=AGENT,
        config=config,
        runtime_paths=runtime_paths,
        tool_support=StrictToolSupport(),  # type: ignore[arg-type]
        room_id="!room:example.org",
        requester_id=REQUESTER,
        authorize_operation=_authorized_call_operation,
    )
    assert _tool_names(tooling.tools) == ["add"]
    assert tooling.instructions == "<your_role>\nTHE CHAT ROLE\n</your_role>"
    assert create_kwargs["eager_deferred_tools"] is True
    assert create_kwargs["include_interactive_questions"] is False
    [built_context] = built_contexts
    assert create_kwargs["plugins"] is built_context.plugins
    assert built_context.plugins is not config_plugins(config, runtime_paths)
    assert create_kwargs["knowledge"] is knowledge
    assert create_kwargs["refresh_scheduler"] is refresh_scheduler
    # The call runs for the identity its context derives from the call's target and requester.
    assert (create_calls[0][3], knowledge_calls[0]["execution_identity"], tooling.execution_identity) == (
        execution_identity,
        execution_identity,
        execution_identity,
    )
    [seen_target] = seen_targets
    assert seen_target.session_id == "!room:example.org"
    assert await tooling.tools[0]({"a": 2, "b": 3}) == "5"
    [call_context] = call_contexts
    assert (call_context.user_id, call_context.session_id) == (REQUESTER, "!room:example.org")


@pytest.mark.asyncio
@pytest.mark.parametrize("reconcile_spoken_response", [True, False], ids=["cascaded", "live"])
async def test_call_responder_uses_normal_agent_turn_and_refuses_unsafe_functions(  # noqa: C901, PLR0915
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    reconcile_spoken_response: bool,
) -> None:
    """Cascaded transcripts reuse ai_response with full identity and a function-level call policy."""
    config = _config()
    config.tool_approval = ToolApprovalConfig(
        rules=[ApprovalRuleConfig(match="policy_approval", action="require_approval")],
    )
    knowledge = _ready_knowledge()
    refresh_scheduler = object()
    calls: list[tuple[ResponseTurnContext, Config]] = []
    persisted_interruptions: list[dict[str, object]] = []
    completed_tools = [
        ToolTraceEntry(type="tool_call_completed", tool_name="weather"),
        ToolTraceEntry(type="tool_call_completed", tool_name="weather"),
    ]
    contexts: list[ToolRuntimeContext] = []
    turn_contexts: list[ToolRuntimeContext] = []
    recorded_tool_uses: list[list[str]] = []
    runtime_paths = test_runtime_paths(tmp_path)
    execution_identity = build_tool_execution_identity(
        channel="matrix",
        agent_name=AGENT,
        runtime_paths=runtime_paths,
        requester_id=REQUESTER,
        room_id="!room:example.org",
        thread_id=None,
        resolved_thread_id=None,
        session_id="!room:example.org:call:one",
    )
    authorization_allowed = True

    @asynccontextmanager
    async def authorize_operation() -> AsyncIterator[bool]:
        yield authorization_allowed

    class StrictToolSupport:
        def build_context(
            self,
            target: MessageTarget,
            *,
            user_id: str | None,
            agent_name: str | None = None,
            active_model_name: str | None = None,
        ) -> ToolRuntimeContext:
            context = make_test_tool_runtime_context(
                agent_name=agent_name or AGENT,
                target=target,
                requester_id=user_id or REQUESTER,
                client=MagicMock(),
                config=config,
                runtime_paths=runtime_paths,
                relations=make_relation_lookup(),
                conversation_reader=make_conversation_reader_mock(),
                hooks=HookBindings(registry=MagicMock()),
                orchestrator=SimpleNamespace(knowledge_refresh_scheduler=refresh_scheduler, budgets=None),  # type: ignore[arg-type]
                active_model_name=active_model_name,
            )
            contexts.append(context)
            return context

    async def fake_ai_response(
        turn: ResponseTurnContext,
        _paths: RuntimePaths,
        config: Config,
        *,
        sinks: TurnSinks,
    ) -> TurnResult:
        context = _bound_tool_context()
        assert context.tool_function_filter is not None
        turn_contexts.append(context)
        calls.append((turn, config))
        recorder = sinks.turn_recorder
        assert recorder is not None
        # The turn driver starts the turn's record with its user message.
        recorder.start(user_message=turn.prompt, user_message_is_structured=False, run_metadata={})
        recorder.record_completed(
            run_id="call-run-1",
            run_metadata={"model": "same-chat-model"},
            assistant_text="It is sunny.",
            completed_tools=completed_tools,
        )
        return TurnResult("It is sunny.")

    confirm = _function(lambda: "confirm", _EMPTY_SCHEMA, name="confirm", gate=ToolGate.CONFIRM)
    cached_build = _build(
        _toolkit(
            _function(lambda: "safe", _EMPTY_SCHEMA, name="safe"),
            confirm,
            _function(lambda: "policy", _EMPTY_SCHEMA, name="policy_approval"),
            _function(lambda: "workflow", _EMPTY_SCHEMA, name="run_workflow"),
        ),
    )
    create_agent_mock = MagicMock(return_value=cached_build)
    monkeypatch.setattr("mindroom.matrix_rtc.call_tools.create_agent", create_agent_mock)
    monkeypatch.setattr(
        "mindroom.matrix_rtc.call_tools.resolve_agent_knowledge_access_async",
        AsyncMock(return_value=SimpleNamespace(knowledge=knowledge, unavailable=())),
    )
    monkeypatch.setattr("mindroom.ai.ai_response", fake_ai_response)
    call_store = ConversationStore(tmp_path / "call.db")
    monkeypatch.setattr("mindroom.matrix_rtc.call_tools.create_session_storage", lambda *_args: call_store)

    def record_interruption(
        *,
        storage: ConversationStore,
        session: ConversationSession,
        run_id: str,
        snapshot: InterruptedReplaySnapshot,
    ) -> None:
        assert storage is call_store
        # The interrupted run is written in the database's lane, behind the conversation's other storage work.
        assert threading.current_thread().name.startswith("conversation-store")
        persisted_interruptions.append(
            {"session": (session.session_id, session.kind, session.owner_id), **_interruption(run_id, snapshot)},
        )

    monkeypatch.setattr("mindroom.matrix_rtc.call_tools.persist_interrupted_replay_snapshot", record_interruption)
    if not reconcile_spoken_response:
        monkeypatch.setattr(
            "mindroom.matrix_rtc.call_tools._CallResponseTracker.register",
            MagicMock(side_effect=AssertionError("Live results must not wait for speech reconciliation")),
        )
    tooling = await build_call_tools(
        agent_name=AGENT,
        config=config,
        runtime_paths=runtime_paths,
        tool_support=StrictToolSupport(),  # type: ignore[arg-type]
        room_id="!room:example.org",
        requester_id=REQUESTER,
        authorize_operation=authorize_operation,
        session_id="!room:example.org:call:one",
        enable_responder=True,
        reconcile_spoken_response=reconcile_spoken_response,
        voice_instructions="Speak briefly.",
        active_model_name="call_fast",
    )

    assert tooling.tools == ()
    assert tooling.instructions == ""
    assert tooling.execution_identity == execution_identity
    assert tooling.responder is not None
    response = await tooling.responder("What is the weather?", recorded_tool_uses.append)

    assert response.text == "It is sunny."
    assert response.tool_names == ("weather",)
    assert (response.turn_id is not None) == reconcile_spoken_response
    assert recorded_tool_uses == [["weather"]]
    authorization_allowed = False
    denied = await tooling.responder("Run another turn", recorded_tool_uses.append)
    assert denied == CallAgentResponse(text="")
    assert len(calls) == 1
    authorization_allowed = True
    create_agent_mock.assert_called_once()
    turn, turn_config = calls[0]
    assert turn.entity_label == AGENT
    assert turn.requester_id == REQUESTER
    assert turn.session_id == "!room:example.org:call:one"
    # No reply owns a call's outcomes afterwards, so its tool calls finish inside the turn.
    assert turn.inline_tools
    assert turn.active_model_name == "call_fast"
    assert contexts[0].active_model_name == "call_fast"
    assert turn.system_enrichment_items[0].text == "Speak briefly."
    assert turn_config is config
    assert turn.knowledge is knowledge
    assert turn.execution_identity == execution_identity
    assert turn.refresh_scheduler is refresh_scheduler
    assert turn.include_interactive_questions is True
    assert turn.tool_function_filter is None
    assert turn.show_tool_calls is False
    assert turn.eager_deferred_tools is True
    used_build = turn.reusable_build
    assert used_build is not None
    assert used_build.prompt == cached_build.prompt
    # The cached delegate keeps chat's tools and prompt, so calls reuse chat's prompt cache.
    assert "tool_function_filter" not in create_agent_mock.call_args.kwargs
    assert "include_interactive_questions" not in create_agent_mock.call_args.kwargs
    assert create_agent_mock.call_args.kwargs["supports_native_tool_approval"] is True
    assert "agent_cli_in_shell" not in create_agent_mock.call_args.kwargs
    used = _functions(used_build)
    cached = _functions(cached_build)
    assert list(used) == ["safe", "confirm", "policy_approval", "run_workflow"]
    assert used["safe"] is cached["safe"]
    safe = await run_tool_call(used["safe"], {}, _CALL_CONTEXT, middleware=agent_tool_middleware(used_build))
    assert safe.value == "safe"
    for name in ("confirm", "policy_approval", "run_workflow"):
        refused = used[name]
        assert refused.gate is None
        assert refused.parameters == cached[name].parameters
        result = await run_tool_call(refused, {}, _CALL_CONTEXT, middleware=agent_tool_middleware(used_build))
        assert result.value == _TEXT_CHAT_REQUIRED_MESSAGE
    if reconcile_spoken_response:
        assert tooling.finalize_spoken_response is not None
        finalize = tooling.finalize_spoken_response(response.turn_id, "It is", True)
        assert finalize is not None
        await finalize
    else:
        assert tooling.finalize_spoken_response is None
    assert persisted_interruptions == (
        [
            {
                "session": ("!room:example.org:call:one", "agent", AGENT),
                "run_id": "call-run-1",
                "user_message": "What is the weather?",
                "user_message_is_structured": False,
                "partial_text": "It is",
                "completed_tools": tuple(completed_tools),
                "interrupted_tools": (),
                "run_metadata": {"model": "same-chat-model"},
                "original_status": RunStatus.cancelled,
            },
        ]
        if reconcile_spoken_response
        else []
    )

    async def cancel_before_playout(turn: ResponseTurnContext, *_args: object, sinks: TurnSinks) -> TurnResult:
        recorder = sinks.turn_recorder
        assert recorder is not None
        recorder.start(user_message=turn.prompt, user_message_is_structured=False, run_metadata={})
        recorder.record_interrupted(
            run_id="call-run-2",
            run_metadata={"model": "same-chat-model"},
            assistant_text="generated but never spoken",
            completed_tools=(ToolTraceEntry(type="tool_call_completed", tool_name="calendar"),),
            interrupted_tools=(),
            original_status=RunStatus.cancelled,
        )
        raise asyncio.CancelledError

    monkeypatch.setattr("mindroom.ai.ai_response", cancel_before_playout)
    with pytest.raises(asyncio.CancelledError):
        await tooling.responder("Never speak this", recorded_tool_uses.append)
    assert persisted_interruptions[-1]["run_id"] == "call-run-2"
    assert persisted_interruptions[-1]["user_message"] == "Never speak this"
    assert persisted_interruptions[-1]["partial_text"] == ""
    assert persisted_interruptions[-1]["original_status"] is RunStatus.cancelled
    assert recorded_tool_uses[-1] == ["calendar"]

    async def return_error_without_run_id(turn: ResponseTurnContext, *_args: object, sinks: TurnSinks) -> TurnResult:
        recorder = sinks.turn_recorder
        assert recorder is not None
        recorder.start(user_message=turn.prompt, user_message_is_structured=False, run_metadata={})
        recorder.record_interrupted(
            run_id=None,
            run_metadata={"model": "same-chat-model"},
            assistant_text="provider failed",
            completed_tools=(),
            interrupted_tools=(),
            original_status=RunStatus.error,
        )
        return TurnResult("provider failed")

    monkeypatch.setattr("mindroom.ai.ai_response", return_error_without_run_id)
    error_response = await tooling.responder("Trigger an error", recorded_tool_uses.append)
    if reconcile_spoken_response:
        assert error_response.turn_id is not None
        assert tooling.finalize_spoken_response is not None
        persist_error = tooling.finalize_spoken_response(error_response.turn_id, "provider failed", False)
        assert persist_error is not None
        await persist_error
    else:
        assert error_response.turn_id is None
    assert str(persisted_interruptions[-1]["run_id"]).startswith("!room:example.org:call:one:turn:")
    assert persisted_interruptions[-1]["partial_text"] == ("provider failed" if reconcile_spoken_response else "")
    assert persisted_interruptions[-1]["original_status"] is RunStatus.error

    # Delegated children and script runs still hide these functions through the turn's runtime context.
    tool_filter = turn_contexts[0].tool_function_filter
    assert tool_filter is not None
    assert tool_filter(cached["safe"]) is True
    assert tool_filter(cached["confirm"]) is False
    assert tool_filter(cached["policy_approval"]) is False
    assert tool_filter(cached["run_workflow"]) is False
    assert contexts[0].tool_function_filter is None
    assert tooling.close is not None
    await tooling.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("active_model_name", "thread_id", "expected_model_name", "expected_model_id", "expected_context_window"),
    [
        ("call_fast", "$thread", "call_fast", "fast-model", 16_000),
        (None, "$thread", "thread", "thread-model", 24_000),
        (None, None, "large", "large-model", 48_000),
    ],
)
async def test_cascaded_responder_records_effective_selected_model_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    active_model_name: str | None,
    thread_id: str | None,
    expected_model_name: str,
    expected_model_id: str,
    expected_context_window: int,
) -> None:
    """A validated thread owns delegated turns and overrides the room model, but not the call profile."""
    runtime_paths = test_runtime_paths(tmp_path)
    config = bind_runtime_paths(
        Config(
            agents={AGENT: AgentConfig(display_name="Helper", model="default")},
            room_models={"!room:example.org": "large"},
            models={
                "default": ModelConfig(provider="openai", id="default-model"),
                "large": ModelConfig(provider="openai", id="large-model", context_window=48_000),
                "call_fast": ModelConfig(provider="openai", id="fast-model", context_window=16_000),
                "thread": ModelConfig(provider="openai", id="thread-model", context_window=24_000),
            },
        ),
        runtime_paths,
    )
    if thread_id is not None:
        set_thread_model_override(
            runtime_paths,
            thread_id=thread_id,
            model_name="thread",
            entity_names=[AGENT],
            config=config,
        )
    persisted_interruptions: list[dict[str, object]] = []

    class StrictToolSupport:
        def build_context(
            self,
            target: MessageTarget,
            *,
            user_id: str | None,
            agent_name: str | None = None,
            active_model_name: str | None = None,
        ) -> ToolRuntimeContext:
            return make_test_tool_runtime_context(
                agent_name=agent_name or AGENT,
                target=target,
                requester_id=user_id or REQUESTER,
                client=MagicMock(),
                config=config,
                runtime_paths=runtime_paths,
                relations=make_relation_lookup(),
                conversation_reader=make_conversation_reader_mock(),
                hooks=HookBindings(registry=MagicMock()),
                active_model_name=active_model_name,
            )

    def scripted_provider(_config: Config, _runtime_paths: object, model_name: str, **_kwargs: object) -> ScriptedModel:
        model_id = config.models[model_name].id
        return ScriptedModel(
            [answer("It is sunny.")],
            identity=ModelIdentity(id=model_id, provider="OpenAI"),
        )

    create_agent_mock = MagicMock(side_effect=create_agent)
    monkeypatch.setattr("mindroom.providers.registry.build_model_provider", scripted_provider)
    monkeypatch.setattr("mindroom.matrix_rtc.call_tools.create_agent", create_agent_mock)
    monkeypatch.setattr("mindroom.ai.build_memory_prompt_parts", AsyncMock(return_value=MemoryPromptParts()))
    monkeypatch.setattr(
        "mindroom.matrix_rtc.call_tools.resolve_agent_knowledge_access_async",
        AsyncMock(return_value=SimpleNamespace(knowledge=None, unavailable=())),
    )
    monkeypatch.setattr(
        "mindroom.matrix_rtc.call_tools.persist_interrupted_replay_snapshot",
        lambda *, session, run_id, snapshot, **_: persisted_interruptions.append(
            {"session": session, **_interruption(run_id, snapshot)},
        ),
    )

    tooling = await build_call_tools(
        agent_name=AGENT,
        config=config,
        runtime_paths=runtime_paths,
        tool_support=StrictToolSupport(),  # type: ignore[arg-type]
        room_id="!room:example.org",
        requester_id=REQUESTER,
        authorize_operation=_authorized_call_operation,
        session_id="!room:example.org:call:metadata",
        thread_id=thread_id,
        enable_responder=True,
        active_model_name=active_model_name,
    )

    assert tooling.responder is not None
    response = await tooling.responder("What is the weather?", None)
    assert response.text == "It is sunny."
    assert response.turn_id is not None
    assert tooling.finalize_spoken_response is not None
    finalize = tooling.finalize_spoken_response(response.turn_id, "It is", True)
    assert finalize is not None
    await finalize

    assert create_agent_mock.call_args.kwargs["model"].model_name == expected_model_name
    run_metadata = persisted_interruptions[0]["run_metadata"]
    assert isinstance(run_metadata, dict)
    assert run_metadata.get("thread_id") == thread_id
    payload = run_metadata[AI_RUN_METADATA_KEY]
    assert payload["model"]["config"] == expected_model_name
    assert payload["model"]["id"] == expected_model_id
    assert payload["context"]["window_tokens"] == expected_context_window


def test_call_response_tracker_keeps_fifo_without_retaining_settled_tokens(tmp_path: Path) -> None:
    """Explicit settlement must not leave an ever-growing fallback-order index."""
    tracker = _CallResponseTracker(
        agent_name=AGENT,
        config=_config(),
        runtime_paths=test_runtime_paths(tmp_path),
        execution_identity=_identity(test_runtime_paths(tmp_path)),
    )
    state = _CallAgentRunState(
        session_id="call-session",
        run_id="run",
        user_message="hello",
        completed_tools=(),
        interrupted_tools=(),
        run_metadata={},
        outcome="completed",
        original_status=None,
    )
    first = tracker.register(state)
    second = tracker.register(state)

    assert tracker.finalize(None, "done", False) is None
    assert tuple(tracker.pending) == (second,)
    assert tracker.finalize(second, "done", False) is None
    for _ in range(1_000):
        token = tracker.register(state)
        assert tracker.finalize(token, "done", False) is None
    assert tracker.pending == {}
    assert first not in tracker.pending


@pytest.mark.asyncio
async def test_cascaded_cancellation_during_knowledge_resolution_persists_transcript(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancellation during knowledge lookup must persist the admitted transcript."""
    config = _config()
    runtime_paths = test_runtime_paths(tmp_path)
    resolution_started = asyncio.Event()

    async def blocked_resolution(*_args: object, **_kwargs: object) -> SimpleNamespace:
        resolution_started.set()
        await asyncio.Event().wait()
        msg = "blocked resolution unexpectedly resumed"
        raise AssertionError(msg)

    persisted_interruptions: list[dict[str, object]] = []
    monkeypatch.setattr(
        "mindroom.matrix_rtc.call_tools.resolve_agent_knowledge_access_async",
        blocked_resolution,
    )
    monkeypatch.setattr(
        "mindroom.matrix_rtc.call_tools.persist_interrupted_replay_snapshot",
        lambda *, session, run_id, snapshot, **_: persisted_interruptions.append(
            {"session": session, **_interruption(run_id, snapshot)},
        ),
    )
    tooling = await build_call_tools(
        agent_name=AGENT,
        config=config,
        runtime_paths=runtime_paths,
        tool_support=_tool_support(config, runtime_paths),  # type: ignore[arg-type]
        room_id="!room:example.org",
        requester_id=REQUESTER,
        authorize_operation=_authorized_call_operation,
        session_id="call-session",
        enable_responder=True,
    )
    assert tooling.responder is not None

    response_task = asyncio.create_task(tooling.responder("Never speak this", None))
    await asyncio.wait_for(resolution_started.wait(), timeout=5)
    response_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await response_task

    assert len(persisted_interruptions) == 1
    persisted = persisted_interruptions[0]
    assert persisted["session"].session_id == "call-session"
    assert persisted["user_message"] == "Never speak this"
    assert persisted["partial_text"] == ""
    assert persisted["original_status"] is RunStatus.cancelled


@pytest.mark.asyncio
async def test_call_response_tracker_failed_settlement_does_not_abort_next_turn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """History-write failure stays on the event task instead of failing the next response."""
    tracker = _CallResponseTracker(
        agent_name=AGENT,
        config=_config(),
        runtime_paths=test_runtime_paths(tmp_path),
        execution_identity=_identity(test_runtime_paths(tmp_path)),
    )
    state = _CallAgentRunState(
        session_id="call-session",
        run_id="failed-run",
        user_message="hello",
        completed_tools=(),
        interrupted_tools=(),
        run_metadata={},
        outcome="completed",
        original_status=None,
    )
    started = Event()
    release = Event()

    def fail_persistence(*_args: object) -> None:
        started.set()
        assert release.wait(timeout=5)
        msg = "history unavailable"
        raise RuntimeError(msg)

    monkeypatch.setattr(tracker, "_persist", fail_persistence)
    token = tracker.register(state)
    settlement = tracker.finalize(token, "partial", True)
    assert settlement is not None
    assert await asyncio.to_thread(started.wait, 5)
    next_turn = asyncio.create_task(tracker.wait_for_settlements())
    try:
        await asyncio.sleep(0)
        assert not next_turn.done()
    finally:
        release.set()

    await next_turn
    with pytest.raises(RuntimeError, match="history unavailable"):
        await settlement


@pytest.mark.asyncio
async def test_waiting_for_settlements_returns_when_one_finished_before_its_done_callback_ran(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A finished settlement still in the set, because its done callback has not run yet, does not hold the next turn."""
    tracker = _settlement_tracker(tmp_path)

    async def persisted(*_args: object) -> None:
        return None

    monkeypatch.setattr(tracker, "_persist_serialized", persisted)
    settlement = tracker.finalize(tracker.register(_completed_run_state("settled-run")), "partial", True)
    assert isinstance(settlement, asyncio.Task)
    # The settlement's only step runs just before this coroutine resumes, so its done callback has not run yet.
    await asyncio.sleep(0)
    assert settlement.done()
    assert settlement in tracker.settlements
    waited, stuck = threading.Event(), threading.Event()

    def unstick() -> None:
        # A wait spinning on the finished settlement never yields to the loop, so only another thread can end it.
        if not waited.wait(5):
            stuck.set()
            tracker.settlements.discard(settlement)

    watchdog = threading.Thread(target=unstick, daemon=True)
    watchdog.start()
    await tracker.wait_for_settlements()
    waited.set()
    watchdog.join()
    assert not stuck.is_set()


@pytest.mark.asyncio
async def test_waiting_for_settlements_also_waits_for_one_started_meanwhile(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A settlement started while the next turn waits, as a later playout's is, is waited for too."""
    tracker = _settlement_tracker(tmp_path)
    later = tracker.register(_completed_run_state("later-run"))
    settled: list[str] = []

    async def persisted(state: _CallAgentRunState, *_args: object) -> None:
        if state.run_id != "later-run":
            tracker.finalize(later, "partial", True)
            return
        # Still running several loop iterations after the wait for the first settlement returns.
        for _ in range(10):
            await asyncio.sleep(0)
        settled.append(state.run_id)

    monkeypatch.setattr(tracker, "_persist_serialized", persisted)
    tracker.finalize(tracker.register(_completed_run_state("first-run")), "partial", True)
    await tracker.wait_for_settlements()
    assert settled == ["later-run"]


def _settlement_tracker(tmp_path: Path) -> _CallResponseTracker:
    runtime_paths = test_runtime_paths(tmp_path)
    return _CallResponseTracker(
        agent_name=AGENT,
        config=_config(),
        runtime_paths=runtime_paths,
        execution_identity=_identity(runtime_paths),  # type: ignore[arg-type]
    )


def _completed_run_state(run_id: str) -> _CallAgentRunState:
    return _CallAgentRunState(
        session_id="call-session",
        run_id=run_id,
        user_message="hello",
        completed_tools=(),
        interrupted_tools=(),
        run_metadata={},
        outcome="completed",
        original_status=None,
    )


@pytest.mark.asyncio
async def test_cancelled_realtime_tooling_finishes_its_agent_build_first(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A call that stops while its realtime agent is built waits for the build, so no build outlives the call."""
    config = Config(agents={AGENT: AgentConfig(display_name="Helper")})
    runtime_paths = test_runtime_paths(tmp_path)
    started = threading.Event()
    release = threading.Event()

    def blocked_create_agent(*_args: object, **_kwargs: object) -> AgentBuild:
        started.set()
        release.wait(timeout=5)
        return _build()

    class ToolSupport:
        def build_context(self, target: MessageTarget, **_kwargs: object) -> ToolRuntimeContext:
            return _runtime_context(config=config, runtime_paths=runtime_paths, target=target)

    async def resolve_knowledge(*_args: object, **_kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(knowledge=None, unavailable={})

    monkeypatch.setattr("mindroom.matrix_rtc.call_tools.resolve_agent_knowledge_access_async", resolve_knowledge)
    monkeypatch.setattr("mindroom.matrix_rtc.call_tools.create_agent", blocked_create_agent)
    building = asyncio.create_task(
        build_call_tools(
            agent_name=AGENT,
            config=config,
            runtime_paths=runtime_paths,
            tool_support=ToolSupport(),  # type: ignore[arg-type]
            room_id="!room:example.org",
            requester_id=REQUESTER,
            authorize_operation=_authorized_call_operation,
        ),
    )
    try:
        assert await asyncio.to_thread(started.wait, 5)
        building.cancel()
        for _ in range(20):
            await asyncio.sleep(0)
        assert not building.done()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(building, timeout=5)


@pytest.mark.asyncio
async def test_cascaded_responder_uses_the_fallback_for_an_over_budget_caller(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A voice call must not keep an over-budget requester on a priced model."""
    config = Config(
        agents={AGENT: AgentConfig(display_name="Helper", model="large")},
        models={
            "large": ModelConfig(provider="openai", id="large-model", pricing=ModelPricing(input=5, output=30)),
            "cheap": ModelConfig(provider="openai", id="cheap-model"),
        },
        budgets=BudgetsConfig(fallback_model="cheap", monthly_limit_usd=0),
    )
    runtime_paths = test_runtime_paths(tmp_path)
    ai_calls: list[ResponseTurnContext] = []

    class ToolSupport:
        def build_context(self, target: MessageTarget, **kwargs: object) -> ToolRuntimeContext:
            context = _runtime_context(config=config, runtime_paths=runtime_paths, target=target)
            return replace(context, active_model_name=cast("str | None", kwargs.get("active_model_name")))

    async def resolve_knowledge(*_args: object, **_kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(knowledge=None, unavailable={})

    async def fake_ai_response(turn: ResponseTurnContext, *_args: object, **_kwargs: object) -> TurnResult:
        assert _bound_tool_context().active_model_name == "cheap"
        ai_calls.append(turn)
        return TurnResult("answer")

    monkeypatch.setattr("mindroom.matrix_rtc.call_tools.resolve_agent_knowledge_access_async", resolve_knowledge)
    monkeypatch.setattr("mindroom.matrix_rtc.call_tools.create_agent", MagicMock(return_value=_build()))
    monkeypatch.setattr("mindroom.ai.ai_response", fake_ai_response)
    tooling = await build_call_tools(
        agent_name=AGENT,
        config=config,
        runtime_paths=runtime_paths,
        tool_support=ToolSupport(),  # type: ignore[arg-type]
        room_id="!room:example.org",
        requester_id=REQUESTER,
        authorize_operation=_authorized_call_operation,
        enable_responder=True,
    )
    assert tooling.responder is not None

    await tooling.responder("hello", None)

    assert [turn.active_model_name for turn in ai_calls] == ["cheap"]
    assert tooling.close is not None
    await tooling.close()


@pytest.mark.asyncio
async def test_cascaded_responder_switches_to_the_fallback_when_the_caller_crosses_the_cap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each new voice reply must check the budget again, not keep the model from call setup."""
    config = Config(
        agents={AGENT: AgentConfig(display_name="Helper", model="large")},
        models={
            "large": ModelConfig(provider="openai", id="large-model", pricing=ModelPricing(input=5, output=30)),
            "cheap": ModelConfig(provider="openai", id="cheap-model"),
        },
        budgets=BudgetsConfig(fallback_model="cheap", monthly_limit_usd=10),
    )
    runtime_paths = test_runtime_paths(tmp_path)
    monitor = budget_monitor_with_spend(runtime_paths, {})
    orchestrator = SimpleNamespace(knowledge_refresh_scheduler=None, budgets=monitor)
    turn_models: list[str | None] = []

    class ToolSupport:
        def build_context(self, target: MessageTarget, **kwargs: object) -> ToolRuntimeContext:
            context = _runtime_context(
                config=config,
                runtime_paths=runtime_paths,
                target=target,
                orchestrator=orchestrator,
            )
            return replace(context, active_model_name=cast("str | None", kwargs.get("active_model_name")))

    async def resolve_knowledge(*_args: object, **_kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(knowledge=None, unavailable={})

    ai_models: list[str | None] = []

    async def fake_ai_response(turn: ResponseTurnContext, *_args: object, **_kwargs: object) -> TurnResult:
        turn_models.append(_bound_tool_context().active_model_name)
        ai_models.append(turn.active_model_name)
        return TurnResult("answer")

    create_agent_mock = MagicMock(side_effect=lambda *_args, **_kwargs: _build())
    monkeypatch.setattr("mindroom.matrix_rtc.call_tools.resolve_agent_knowledge_access_async", resolve_knowledge)
    monkeypatch.setattr("mindroom.matrix_rtc.call_tools.create_agent", create_agent_mock)
    monkeypatch.setattr("mindroom.ai.ai_response", fake_ai_response)
    tooling = await build_call_tools(
        agent_name=AGENT,
        config=config,
        runtime_paths=runtime_paths,
        tool_support=ToolSupport(),  # type: ignore[arg-type]
        room_id="!room:example.org",
        requester_id=REQUESTER,
        authorize_operation=_authorized_call_operation,
        enable_responder=True,
    )
    assert tooling.responder is not None

    first = await tooling.responder("first", None)
    assert tooling.finalize_spoken_response is not None
    assert tooling.finalize_spoken_response(first.turn_id, first.text, False) is None
    set_month_spend(monitor, {REQUESTER: 12.0})
    await tooling.responder("second", None)

    assert ai_models == ["large", "cheap"]
    assert turn_models == ["large", "cheap"]
    assert [call.kwargs["model"].model_name for call in create_agent_mock.call_args_list] == ["large", "cheap"]
    assert tooling.close is not None
    await tooling.close()


def _connected_build(log: list[str], **entrypoints: tuple[str, Callable[..., Awaitable[str]]]) -> AgentBuild:
    """Return a build offering one toolkit per name, each holding a connection whose connect and close ``log`` records.

    Each keyword names a toolkit and gives the name and entrypoint of its one function, which takes ``value``.
    """

    def connecting(toolkit: AdaptedToolkit) -> AdaptedToolkit:
        async def close() -> None:
            log.append(f"{toolkit.name} close")

        async def connect() -> Callable[[], Awaitable[None]]:
            log.append(f"{toolkit.name} connect")
            return close

        return replace(toolkit, connect=connect)

    schema = {"type": "object", "properties": {"value": {"type": "string"}}}
    toolkits = []
    for toolkit_name, (function_name, entrypoint) in entrypoints.items():
        toolkits.append(_toolkit(_function(entrypoint, schema, name=function_name), name=toolkit_name))
    build = _build(*toolkits)
    connected = tuple(connecting(adapted) for adapted in build.spec.toolkits)
    return replace(build, spec=replace(build.spec, toolkits=connected))


async def _call_tools_over(build: AgentBuild, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> CallAgentTooling:
    """Build a realtime call's tools for an agent whose ``create_agent`` returns ``build``."""
    config = _config()
    runtime_paths = test_runtime_paths(tmp_path)
    monkeypatch.setattr("mindroom.matrix_rtc.call_tools.create_agent", MagicMock(return_value=build))
    monkeypatch.setattr(
        "mindroom.matrix_rtc.call_tools.resolve_agent_knowledge_access_async",
        AsyncMock(return_value=SimpleNamespace(knowledge=None)),
    )
    tool_support = _tool_support(config, runtime_paths)
    return await build_call_tools(
        agent_name=AGENT,
        config=config,
        runtime_paths=runtime_paths,
        tool_support=tool_support,  # type: ignore[arg-type]
        room_id="!room:example.org",
        requester_id=REQUESTER,
        authorize_operation=_authorized_call_operation,
    )


@pytest.mark.asyncio
async def test_realtime_call_tools_connect_their_toolkit_when_first_used_and_close_it_with_the_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A toolkit that holds a connection for one run is connected once for the call and closed when the call ends."""
    log: list[str] = []

    async def lookup(value: str) -> str:
        return f"found {value}"

    async def query(value: str) -> str:
        return f"rows for {value}"

    build = _connected_build(log, server=("lookup", lookup), database=("query", query))
    tooling = await _call_tools_over(build, tmp_path, monkeypatch)
    tools = dict(zip(_tool_names(tooling.tools), tooling.tools, strict=True))

    assert log == []
    assert [await tools["lookup"]({"value": value}) for value in ("a", "b")] == ["found a", "found b"]
    assert log == ["server connect"]
    assert tooling.close is not None
    await tooling.close()
    # A call the provider sends after the call ended connects nothing, even to a toolkit no call has used yet.
    assert await tools["query"]({"value": "x"}) == "rows for x"
    assert log == ["server connect", "server close"]


@pytest.mark.asyncio
async def test_a_realtime_tool_whose_toolkit_fails_to_connect_answers_with_its_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed connect is the call's own failure, answered as any failed tool call is, and the next call retries."""
    log: list[str] = []

    async def lookup(value: str) -> str:
        return f"found {value}"

    build = _connected_build(log, server=("lookup", lookup))
    [toolkit] = build.spec.toolkits
    connect = toolkit.connect
    assert connect is not None
    attempts: list[str] = []

    async def failing_twice() -> Callable[[], Awaitable[None]] | None:
        attempts.append("connect")
        if len(attempts) == 1:
            msg = "server unreachable"
            raise ConnectionError(msg)
        if len(attempts) == 2:
            raise TimeoutError
        return await connect()

    build = replace(build, spec=replace(build.spec, toolkits=(replace(toolkit, connect=failing_twice),)))
    tooling = await _call_tools_over(build, tmp_path, monkeypatch)
    [tool] = tooling.tools

    assert await tool({"value": "a"}) == "Tool lookup failed: server unreachable"
    # An exception without text still tells the voice model what failed.
    assert await tool({"value": "a"}) == "Tool lookup failed: TimeoutError"
    assert await tool({"value": "b"}) == "found b"
    assert log == ["server connect"]
    assert tooling.close is not None
    await tooling.close()


@pytest.mark.asyncio
async def test_a_realtime_call_connects_the_toolkit_of_the_function_it_offers_under_a_shared_name(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When two toolkits offer a function of one name, the call offers the first and connects only its toolkit."""
    log: list[str] = []

    async def lookup(value: str) -> str:
        return f"found {value}"

    async def shadowed_lookup(value: str) -> str:
        return f"shadowed {value}"

    build = _connected_build(log, server=("lookup", lookup), shadowed=("lookup", shadowed_lookup))
    tooling = await _call_tools_over(build, tmp_path, monkeypatch)
    tools = dict(zip(_tool_names(tooling.tools), tooling.tools, strict=True))

    assert await tools["lookup"]({"value": "a"}) == "found a"
    assert log == ["server connect"]
    assert tooling.close is not None
    await tooling.close()
    assert log == ["server connect", "server close"]


@pytest.mark.asyncio
async def test_a_realtime_tool_call_cancelled_while_connecting_leaves_the_connect_to_the_next_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A call interrupted during its toolkit's connect does not count as connecting it for the rest of the call."""
    log: list[str] = []

    async def lookup(value: str) -> str:
        return f"found {value}"

    build = _connected_build(log, server=("lookup", lookup))
    server = build.spec.toolkits[0]
    assert server.connect is not None
    connecting = asyncio.Event()

    async def interrupted() -> None:
        connecting.set()
        await asyncio.Event().wait()

    attempts = iter([interrupted, server.connect])

    async def connect() -> Callable[[], Awaitable[None]] | None:
        return await next(attempts)()

    build = replace(build, spec=replace(build.spec, toolkits=(replace(server, connect=connect),)))
    tooling = await _call_tools_over(build, tmp_path, monkeypatch)
    (tool,) = tooling.tools
    first = asyncio.create_task(tool({"value": "a"}))
    await asyncio.wait_for(connecting.wait(), timeout=5)
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first

    assert await tool({"value": "b"}) == "found b"
    assert log == ["server connect"]
    assert tooling.close is not None
    await tooling.close()
    assert log == ["server connect", "server close"]


@pytest.mark.asyncio
async def test_realtime_call_tools_use_the_callers_budget_and_count_helper_usage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Realtime tools such as claude_agent start on an over-budget caller's fallback and count toward the caller."""
    config = Config(
        agents={AGENT: AgentConfig(display_name="Helper", model="large")},
        models={
            "large": ModelConfig(provider="anthropic", id="claude-opus-5-6", pricing=ModelPricing(input=5, output=25)),
            "cheap": ModelConfig(provider="anthropic", id="claude-haiku-5-5"),
        },
        budgets=BudgetsConfig(fallback_model="cheap", monthly_limit_usd=0),
    )
    runtime_paths = test_runtime_paths(tmp_path)

    async def claude_send(prompt: str) -> str:
        # Like claude_agent, a paid helper tool records its usage under the bound owner.
        owner = get_helper_usage_owner()
        assert owner is not None
        model = ModelMetrics(
            tokens=TokenCounts(input_tokens=100, total_tokens=100),
            id="claude-haiku-5-5",
            provider="Anthropic",
        )
        await record_helper_usage(
            HelperUsage(
                run_id="turn",
                model=None,
                provider=None,
                metrics=RunMetrics(tokens=TokenCounts(input_tokens=100, total_tokens=100), details={"model": [model]}),
            ),
            owner=owner,
            kind="claude_agent",
            requester_id=REQUESTER,
        )
        return f"done: {prompt}"

    create_agent_mock = MagicMock(
        return_value=_build(_toolkit(_function(claude_send, {"type": "object"}, name="claude_send"))),
    )
    monkeypatch.setattr("mindroom.matrix_rtc.call_tools.create_agent", create_agent_mock)
    monkeypatch.setattr(
        "mindroom.matrix_rtc.call_tools.resolve_agent_knowledge_access_async",
        AsyncMock(return_value=SimpleNamespace(knowledge=None)),
    )
    tool_support = _tool_support(config, runtime_paths)

    tooling = await build_call_tools(
        agent_name=AGENT,
        config=config,
        runtime_paths=runtime_paths,
        tool_support=tool_support,  # type: ignore[arg-type]
        room_id="!room:example.org",
        requester_id=REQUESTER,
        authorize_operation=_authorized_call_operation,
    )

    assert create_agent_mock.call_args.kwargs["model"].model_name == "cheap"
    assert await tooling.tools[0]({"prompt": "fix it"}) == "done: fix it"
    report = collect_admin_usage(config=config, runtime_paths=runtime_paths)
    assert [(user.user_id, user.totals.input_tokens) for user in report.user_breakdown] == [(REQUESTER, 100)]


@pytest.mark.asyncio
async def test_cascaded_responder_refreshes_knowledge_and_availability_each_turn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A call can use a knowledge index that becomes ready after the call joins."""
    config = _config()
    runtime_paths = test_runtime_paths(tmp_path)
    first_scheduler = object()
    second_scheduler = object()
    orchestrator = SimpleNamespace(knowledge_refresh_scheduler=first_scheduler, budgets=None)
    execution_identity = _identity(runtime_paths)
    ready_knowledge = _ready_knowledge()
    resolver_calls: list[dict[str, object]] = []
    ai_calls: list[ResponseTurnContext] = []
    resolutions = iter(
        (
            SimpleNamespace(
                knowledge=None,
                unavailable={
                    "docs": KnowledgeAvailabilityDetail(
                        availability=KnowledgeAvailability.INITIALIZING,
                        search_available=False,
                    ),
                },
            ),
            SimpleNamespace(knowledge=ready_knowledge, unavailable={}),
        ),
    )

    class ToolSupport:
        def build_context(self, target: MessageTarget, **_kwargs: object) -> ToolRuntimeContext:
            return _runtime_context(
                config=config,
                runtime_paths=runtime_paths,
                target=target,
                orchestrator=orchestrator,
            )

    async def resolve_knowledge(*_args: object, **kwargs: object) -> SimpleNamespace:
        resolver_calls.append(kwargs)
        return next(resolutions)

    async def fake_ai_response(turn: ResponseTurnContext, *_args: object, **_kwargs: object) -> TurnResult:
        assert _bound_tool_context().tool_function_filter is not None
        ai_calls.append(turn)
        return TurnResult(f"answer-{len(ai_calls)}")

    first_build = _build(role="first base")
    second_build = _build(role="second base")
    create_agent_mock = MagicMock(side_effect=(first_build, second_build))
    monkeypatch.setattr(
        "mindroom.matrix_rtc.call_tools.resolve_agent_knowledge_access_async",
        resolve_knowledge,
    )
    monkeypatch.setattr("mindroom.matrix_rtc.call_tools.create_agent", create_agent_mock)
    monkeypatch.setattr("mindroom.ai.ai_response", fake_ai_response)
    tooling = await build_call_tools(
        agent_name=AGENT,
        config=config,
        runtime_paths=runtime_paths,
        tool_support=ToolSupport(),  # type: ignore[arg-type]
        room_id="!room:example.org",
        requester_id=REQUESTER,
        authorize_operation=_authorized_call_operation,
        enable_responder=True,
        voice_instructions="Speak briefly.",
    )
    assert resolver_calls == []
    assert tooling.responder is not None
    assert tooling.finalize_spoken_response is not None

    first = await tooling.responder("first turn", None)
    assert tooling.finalize_spoken_response(first.turn_id, first.text, False) is None
    orchestrator.knowledge_refresh_scheduler = second_scheduler
    second = await tooling.responder("second turn", None)
    assert tooling.finalize_spoken_response(second.turn_id, second.text, False) is None

    assert [call["refresh_scheduler"] for call in resolver_calls] == [first_scheduler, second_scheduler]
    assert all(call["execution_identity"] == execution_identity for call in resolver_calls)
    assert ai_calls[0].knowledge is None
    assert ai_calls[1].knowledge is ready_knowledge
    first_used, second_used = ai_calls[0].reusable_build, ai_calls[1].reusable_build
    assert first_used is not None
    assert first_used.prompt == first_build.prompt
    assert second_used is not None
    assert second_used.prompt == second_build.prompt
    assert create_agent_mock.call_count == 2
    assert [item.key for item in ai_calls[0].system_enrichment_items] == ["voice_call"]
    assert [item.key for item in ai_calls[0].transient_enrichment_items] == ["knowledge_availability"]
    assert [item.key for item in ai_calls[1].system_enrichment_items] == ["voice_call"]
    assert ai_calls[1].transient_enrichment_items == ()
    assert tooling.close is not None
    await tooling.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("origin_brief", "expected_origin_items"),
    [
        (None, ()),
        ("brief text", (EnrichmentItem(key="call_origin", text="brief text", cache_policy="stable"),)),
    ],
)
async def test_call_responder_adds_origin_brief_enrichment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    origin_brief: str | None,
    expected_origin_items: tuple[EnrichmentItem, ...],
) -> None:
    """The delegate agent gets the call origin brief as a stable system enrichment item beside the voice rules."""
    config = _config()
    runtime_paths = test_runtime_paths(tmp_path)
    turns: list[ResponseTurnContext] = []

    async def fake_ai_response(turn: ResponseTurnContext, *_args: object, **_kwargs: object) -> TurnResult:
        turns.append(turn)
        return TurnResult("answer")

    monkeypatch.setattr(
        "mindroom.matrix_rtc.call_tools.resolve_agent_knowledge_access_async",
        AsyncMock(return_value=SimpleNamespace(knowledge=None, unavailable={})),
    )
    monkeypatch.setattr("mindroom.matrix_rtc.call_tools.create_agent", MagicMock(return_value=_build()))
    monkeypatch.setattr("mindroom.ai.ai_response", fake_ai_response)
    monkeypatch.setattr("mindroom.matrix_rtc.call_tools.model_token_counter", lambda *_a, **_k: fake_token_counter())
    tooling = await build_call_tools(
        agent_name=AGENT,
        config=config,
        runtime_paths=runtime_paths,
        tool_support=_tool_support(config, runtime_paths),  # type: ignore[arg-type]
        room_id="!room:example.org",
        requester_id=REQUESTER,
        authorize_operation=_authorized_call_operation,
        enable_responder=True,
        voice_instructions="Speak briefly.",
        origin_brief=None if origin_brief is None else lambda _counter: origin_brief,
    )
    assert tooling.responder is not None

    await tooling.responder("What did we decide?", None)

    assert turns[0].system_enrichment_items == (
        EnrichmentItem(key="voice_call", text="Speak briefly.", cache_policy="stable"),
        *expected_origin_items,
    )


@pytest.mark.asyncio
async def test_call_responder_sizes_the_origin_brief_with_its_own_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The brief goes to the responder's model, so that model's counter fits it, not the default model's."""
    config = Config(
        agents={AGENT: AgentConfig(display_name="Helper", model="thinker")},
        models={"thinker": ModelConfig(provider="openai", id="gpt-4o")},
    )
    runtime_paths = test_runtime_paths(tmp_path)
    counters: dict[str, TokenCounter] = {}
    brief_counters: list[TokenCounter] = []

    def brief(counter: TokenCounter) -> str:
        brief_counters.append(counter)
        return "brief text"

    async def fake_ai_response(_turn: ResponseTurnContext, *_args: object, **_kwargs: object) -> TurnResult:
        return TurnResult("answer")

    monkeypatch.setattr(
        "mindroom.matrix_rtc.call_tools.resolve_agent_knowledge_access_async",
        AsyncMock(return_value=SimpleNamespace(knowledge=None, unavailable={})),
    )
    monkeypatch.setattr("mindroom.matrix_rtc.call_tools.create_agent", MagicMock(return_value=_build()))
    monkeypatch.setattr("mindroom.ai.ai_response", fake_ai_response)
    monkeypatch.setattr(
        "mindroom.matrix_rtc.call_tools.model_token_counter",
        lambda _config, _paths, model_name, **_kwargs: counters.setdefault(model_name, fake_token_counter()),
    )
    tooling = await build_call_tools(
        agent_name=AGENT,
        config=config,
        runtime_paths=runtime_paths,
        tool_support=_tool_support(config, runtime_paths),  # type: ignore[arg-type]
        room_id="!room:example.org",
        requester_id=REQUESTER,
        authorize_operation=_authorized_call_operation,
        enable_responder=True,
        voice_instructions="Speak briefly.",
        origin_brief=brief,
    )
    assert tooling.responder is not None

    await tooling.responder("What did we decide?", None)

    assert list(counters) == ["thinker"]
    assert len(brief_counters) == 1
    assert brief_counters[0] is counters["thinker"]


@pytest.mark.asyncio
async def test_cascaded_responder_waits_for_interrupted_playout_settlement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The next agent run cannot race a whole-session interrupted-history rewrite."""
    config = _config()
    runtime_paths = test_runtime_paths(tmp_path)
    started = Event()
    release = Event()
    ai_prompts: list[str] = []
    persisted: list[str] = []

    class ToolSupport:
        def build_context(self, target: MessageTarget, **_kwargs: object) -> ToolRuntimeContext:
            return _runtime_context(config=config, runtime_paths=runtime_paths, target=target)

    async def fake_ai_response(turn: ResponseTurnContext, *_args: object, sinks: TurnSinks) -> TurnResult:
        assert _bound_tool_context().tool_function_filter is not None
        prompt = turn.prompt
        ai_prompts.append(prompt)
        recorder = sinks.turn_recorder
        assert recorder is not None
        recorder.record_completed(
            run_id=None,
            run_metadata={},
            assistant_text=f"answer to {prompt}",
            completed_tools=(),
        )
        return TurnResult(f"answer to {prompt}")

    def persist_interrupted(**kwargs: object) -> None:
        started.set()
        assert release.wait(timeout=5)
        persisted.append(cast("str", kwargs["run_id"]))

    monkeypatch.setattr(
        "mindroom.matrix_rtc.call_tools.resolve_agent_knowledge_access_async",
        AsyncMock(return_value=SimpleNamespace(knowledge=None, unavailable={})),
    )
    monkeypatch.setattr("mindroom.matrix_rtc.call_tools.create_agent", MagicMock(return_value=_build()))
    monkeypatch.setattr("mindroom.ai.ai_response", fake_ai_response)
    monkeypatch.setattr("mindroom.matrix_rtc.call_tools.persist_interrupted_replay_snapshot", persist_interrupted)
    tooling = await build_call_tools(
        agent_name=AGENT,
        config=config,
        runtime_paths=runtime_paths,
        tool_support=ToolSupport(),  # type: ignore[arg-type]
        room_id="!room:example.org",
        requester_id=REQUESTER,
        authorize_operation=_authorized_call_operation,
        enable_responder=True,
    )
    assert tooling.responder is not None
    assert tooling.finalize_spoken_response is not None

    first = await tooling.responder("first", None)
    settlement = tooling.finalize_spoken_response(first.turn_id, "partial", True)
    assert settlement is not None
    assert await asyncio.to_thread(started.wait, 5)
    second_task = asyncio.create_task(tooling.responder("second", None))
    try:
        await asyncio.sleep(0.05)
        assert ai_prompts == ["first"]
        assert not second_task.done()
    finally:
        release.set()
    await settlement
    second = await second_task
    assert tooling.finalize_spoken_response(second.turn_id, second.text, False) is None
    assert ai_prompts == ["first", "second"]
    assert len(persisted) == 1


@pytest.mark.asyncio
async def test_build_call_tools_offers_every_function_of_the_build_in_offer_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every function the build offers reaches realtime, async-only and generated ones included, in offer order."""

    async def async_add(a: int, b: int) -> int:
        return a + b

    async_only = _toolkit(_function(async_add, name="async_add"), name="async_tools")
    generated = _toolkit(
        _function(lambda: "knowledge", _EMPTY_SCHEMA, name="search_knowledge_base"),
        _function(lambda: "skill", _EMPTY_SCHEMA, name="skill"),
    )
    monkeypatch.setattr(
        "mindroom.matrix_rtc.call_tools.create_agent",
        lambda *_args, **_kwargs: _build(async_only, generated),
    )
    monkeypatch.setattr(
        "mindroom.matrix_rtc.call_tools.resolve_agent_knowledge_access_async",
        AsyncMock(return_value=SimpleNamespace(knowledge=None)),
    )
    config = _config()
    runtime_paths = test_runtime_paths(tmp_path)

    tooling = await build_call_tools(
        agent_name=AGENT,
        config=config,
        runtime_paths=runtime_paths,
        tool_support=_tool_support(config, runtime_paths),  # type: ignore[arg-type]
        room_id="!room:example.org",
        requester_id=REQUESTER,
        authorize_operation=_authorized_call_operation,
    )

    assert _tool_names(tooling.tools) == ["async_add", "search_knowledge_base", "skill"]
    assert await tooling.tools[0]({"a": 1, "b": 2}) == "3"


@pytest.mark.asyncio
async def test_realtime_find_ui_returns_the_complete_published_lookup(tmp_path: Path) -> None:
    """The actual realtime tool can read the topic index and its hits, even at the largest result limit."""
    runtime_paths = test_runtime_paths(tmp_path)
    config = _ollama_config(runtime_paths, tools=["chat_ui"])
    tooling = await build_call_tools(
        agent_name=AGENT,
        config=config,
        runtime_paths=runtime_paths,
        tool_support=_tool_support(config, runtime_paths),  # type: ignore[arg-type]
        room_id=f"!{'r' * 43}:example.org",
        thread_id=f"${'t' * 43}",
        requester_id=REQUESTER,
        authorize_operation=_authorized_call_operation,
    )
    assert tooling.close is not None
    try:
        (find_ui,) = (tool for tool in tooling.tools if tool.info.raw_schema["name"] == "find_ui")
        topics = json.loads(await find_ui({"query": "please"}))["topics"]
        assert topics["guides"][0]["group"] == "Finding your way"
        assert "Message Spacing" in topics["destinations"]["Settings"]["Appearance"]
        result = json.loads(await find_ui({"query": "room", "limit": 25}))
        assert result["topics"] == topics
        assert len(result["guides"]) == 5
        assert len(result["results"]) + len(result["patterns"]) == 25
    finally:
        await tooling.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("gated", [False, True], ids=["ungated", "gated"])
async def test_build_call_tools_hides_the_knowledge_search_when_it_needs_approval(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    gated: bool,
) -> None:
    """Call approval policy reaches the knowledge search the build adds beside the configured toolkits."""
    runtime_paths = test_runtime_paths(tmp_path)
    config = _ollama_config(runtime_paths)
    if gated:
        config.tool_approval = ToolApprovalConfig(
            rules=[ApprovalRuleConfig(match="search_knowledge_base", action="require_approval")],
        )
    monkeypatch.setattr(
        "mindroom.matrix_rtc.call_tools.resolve_agent_knowledge_access_async",
        AsyncMock(return_value=SimpleNamespace(knowledge=_ready_knowledge())),
    )

    tooling = await build_call_tools(
        agent_name=AGENT,
        config=config,
        runtime_paths=runtime_paths,
        tool_support=_tool_support(config, runtime_paths),  # type: ignore[arg-type]
        room_id="!room:example.org",
        requester_id=REQUESTER,
        authorize_operation=_authorized_call_operation,
    )

    assert ("search_knowledge_base" in _tool_names(tooling.tools)) is not gated


@pytest.mark.asyncio
async def test_build_call_tools_hides_functions_needing_text_chat(tmp_path: Path) -> None:
    """A function an approval rule may gate never enters the voice schema; its toolkit's other functions do."""
    runtime_paths = test_runtime_paths(tmp_path)
    config = _ollama_config(runtime_paths, tools=["reasoning"])
    config.tool_approval = ToolApprovalConfig(
        rules=[ApprovalRuleConfig(match="think", action="require_approval")],
    )

    tooling = await build_call_tools(
        agent_name=AGENT,
        config=config,
        runtime_paths=runtime_paths,
        tool_support=_tool_support(config, runtime_paths),  # type: ignore[arg-type]
        room_id="!room:example.org",
        requester_id=REQUESTER,
        authorize_operation=_authorized_call_operation,
    )

    names = _tool_names(tooling.tools)
    assert "think" not in names
    assert "analyze" in names


@pytest.mark.asyncio
async def test_build_call_tools_hides_offered_functions_needing_text_chat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Functions a build offers beside its filtered toolkits never enter the voice schema when they need text chat."""
    functions = {
        name: _function(lambda name=name: name, _EMPTY_SCHEMA, name=name)
        for name in ("safe", "confirm", "policy_approval", "run_workflow")
    }
    functions["confirm"] = replace(functions["confirm"], gate=ToolGate.CONFIRM)
    config = _config()
    config.tool_approval = ToolApprovalConfig(
        rules=[ApprovalRuleConfig(match="policy_approval", action="require_approval")],
    )
    monkeypatch.setattr(
        "mindroom.matrix_rtc.call_tools.create_agent",
        lambda *_args, **_kwargs: _build(_toolkit(*functions.values())),
    )
    monkeypatch.setattr(
        "mindroom.matrix_rtc.call_tools.resolve_agent_knowledge_access_async",
        AsyncMock(return_value=SimpleNamespace(knowledge=None)),
    )
    runtime_paths = test_runtime_paths(tmp_path)

    tooling = await build_call_tools(
        agent_name=AGENT,
        config=config,
        runtime_paths=runtime_paths,
        tool_support=_tool_support(config, runtime_paths),  # type: ignore[arg-type]
        room_id="!room:example.org",
        requester_id=REQUESTER,
        authorize_operation=_authorized_call_operation,
    )

    assert _tool_names(tooling.tools) == ["safe"]


@pytest.mark.asyncio
async def test_realtime_call_offers_named_workers_only_to_its_subagent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Direct tools have no turn owner, but a subagent started by the call owns its turn."""
    runtime_paths = scratch_runtime_paths(tmp_path)
    config = _ollama_config(
        runtime_paths,
        tools=["shell"],
        worker_tools=[],
        named_workers=2,
        delegate_to=[AGENT],
        include_default_tools=False,
    )
    config.defaults.allow_shell_without_worker = True
    with_responder_access(config, AGENT, users=[REQUESTER])
    child = ScriptedModel([answer("Child finished.")])
    install_model_providers(monkeypatch, {"default": child})
    context = _runtime_context(config=config, runtime_paths=runtime_paths, target=_room_target())
    with idle_worker_cleanup_owner(auxiliary_scratch=True):
        assert "run_worker_command" in _cached_call_build(config, runtime_paths, context).spec.model_functions
        tooling = await build_call_tools(
            agent_name=AGENT,
            config=config,
            runtime_paths=runtime_paths,
            tool_support=_tool_support(config, runtime_paths),  # type: ignore[arg-type]
            room_id="!room:example.org",
            requester_id=REQUESTER,
            authorize_operation=_authorized_call_operation,
        )
        tools = dict(zip(_tool_names(tooling.tools), tooling.tools, strict=True))
        assert "run_shell_command" in tools
        assert "run_worker_command" not in tools
        result = await tools["run_subagent"]({"agent_name": AGENT, "task": "Check the build."})

    assert "Child finished." in result
    [request] = child.requests
    assert "run_worker_command" in {tool.name for tool in request.tools}


@pytest.mark.asyncio
@pytest.mark.parametrize("code_mode_only", [False, True], ids=["tool-search", "code-mode-only"])
async def test_code_mode_stays_on_native_call_turns_but_not_direct_realtime_tools(
    tmp_path: Path,
    *,
    code_mode_only: bool,
) -> None:
    """Only native call turns can run Code Mode; neither advertises Code Mode-only tools directly."""
    runtime_paths = test_runtime_paths(tmp_path)
    config = _ollama_config(
        runtime_paths,
        tools=[{"calculator": {"defer": "code_mode" if code_mode_only else True}}, "code_mode"],
        include_default_tools=False,
    )
    context = _runtime_context(config=config, runtime_paths=runtime_paths, target=_room_target())
    spec = _cached_call_build(config, runtime_paths, context).spec
    assert spec.model_functions["code_mode"].registered_toolkit == "code_mode"
    assert "calculate" in spec.functions
    assert ("calculate" in spec.model_functions) is not code_mode_only

    tooling = await build_call_tools(
        agent_name=AGENT,
        config=config,
        runtime_paths=runtime_paths,
        tool_support=_tool_support(config, runtime_paths),  # type: ignore[arg-type]
        room_id="!room:example.org",
        requester_id=REQUESTER,
        authorize_operation=_authorized_call_operation,
    )

    names = _tool_names(tooling.tools)
    assert ("calculate" in names) is not code_mode_only
    assert "code_mode" not in names
    assert "Discover and call these toolkits" not in tooling.instructions


@pytest.mark.asyncio
async def test_native_call_code_mode_hides_authored_confirmation_gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Guests hide unconditional refusals and report conditional voice refusals as failed calls."""
    pytest.importorskip("pydantic_monty")
    runtime_paths = test_runtime_paths(tmp_path)
    room_id = "!room:example.org"
    config = _ollama_config(
        runtime_paths,
        tools=["code_mode", "self_config", "triggers"],
        rooms=[room_id],
        include_default_tools=False,
    )
    config.tool_approval.rules = [ApprovalRuleConfig(match="script_write", action="require_approval")]
    watch = {"action": "watch_script", "prompt": "Alert", "source": "def check():\n    return None"}
    script = f"""\
names = [row['function'] for row in list_tools() if row['toolkit'] == 'self_config']
write, gated, allowed = batch([
    ('self_config', 'update_own_config', {{'display_name': 'Changed'}}),
    ('triggers', 'triggers_write', {watch!r}),
    ('triggers', 'triggers_write', {{
        'action': 'create', 'trigger_id': 'voice-webhook', 'public_key': 'AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=',
    }}),
])
assert gated == {{'ok': False, 'error': {_TEXT_CHAT_REQUIRED_MESSAGE!r}}}, gated
assert allowed['ok'] and '/api/triggers/voice-webhook' in allowed['result'], allowed
(names, write['ok'])
"""
    model = ScriptedModel(
        [
            calls(
                tool_call("update_own_config", "direct", display_name="Changed"),
                tool_call("triggers_write", "direct-alias", **watch),
                tool_call("code_mode", "guest", code=script),
            ),
            answer("Done."),
        ],
    )
    install_model_providers(monkeypatch, {"default": model})
    tooling = await build_call_tools(
        agent_name=AGENT,
        config=config,
        runtime_paths=runtime_paths,
        tool_support=_tool_support(config, runtime_paths),  # type: ignore[arg-type]
        room_id=room_id,
        requester_id=REQUESTER,
        authorize_operation=_authorized_call_operation,
        enable_responder=True,
    )

    assert tooling.responder is not None
    assert (await tooling.responder("Show me the voice tools.", None)).text == "Done."
    results = {
        message.tool_call_id: message.content for message in model.requests[-1].messages if message.role == "tool"
    }
    assert results["direct"] == results["direct-alias"] == _TEXT_CHAT_REQUIRED_MESSAGE
    assert "Result: (['get_own_config'], False)" in str(results["guest"])


@pytest.mark.asyncio
async def test_voice_can_send_plain_text_to_its_matrix_conversation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A spoken answer is not a Matrix reply, so the call can also send a text message to its room."""
    runtime_paths = test_runtime_paths(tmp_path)
    config = _ollama_config(runtime_paths, tools=["matrix_message"], include_default_tools=False, memory_backend="none")
    send = AsyncMock(side_effect=delivered_matrix_side_effect("$sent"))
    monkeypatch.setattr("mindroom.custom_tools.matrix_conversation_operations.send_message_result", send)
    tooling = await build_call_tools(
        agent_name=AGENT,
        config=config,
        runtime_paths=runtime_paths,
        tool_support=cast("ToolRuntimeSupport", _tool_support(config, runtime_paths)),
        room_id="!room:example.org",
        requester_id=REQUESTER,
        authorize_operation=_authorized_call_operation,
    )

    tool = tooling.tools[_tool_names(tooling.tools).index("matrix_message")]
    result = json.loads(await tool({"action": "send", "message": "Here is the link."}))

    assert result["status"] == "ok"
    assert result["event_id"] == "$sent"
    assert send.await_args.args[1] == "!room:example.org"
    assert tooling.close is not None
    await tooling.close()


@pytest.mark.asyncio
async def test_build_call_tools_requires_runtime_context(tmp_path: Path) -> None:
    """Voice cannot silently downgrade when same-agent tool context is unavailable."""
    tool_support = SimpleNamespace(build_context=lambda *_a, **_k: None)

    with pytest.raises(RuntimeError, match="runtime context unavailable"):
        await build_call_tools(
            agent_name=AGENT,
            config=_config(),
            runtime_paths=test_runtime_paths(tmp_path),
            tool_support=tool_support,  # type: ignore[arg-type]
            room_id="!room:example.org",
            requester_id=REQUESTER,
            authorize_operation=_authorized_call_operation,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("defer_message", "code_mode", "approval", "realtime_available", "native_available"),
    [
        pytest.param(False, None, None, True, True, id="direct"),
        pytest.param(False, None, "matrix_message", False, False, id="direct-refused"),
        pytest.param(True, None, None, False, False, id="no-code-mode"),
        pytest.param(True, "code_mode", None, False, True, id="monty"),
        pytest.param(
            True,
            {"code_mode": {"exclude_tools": ["code_mode"]}},
            None,
            False,
            False,
            id="code-mode-filtered",
        ),
        pytest.param(True, "code_mode", "code_mode", False, False, id="code-mode-refused"),
        pytest.param(True, "code_mode", "matrix_message", False, False, id="matrix-message-refused"),
    ],
)
async def test_call_handoff_note_requires_a_callable_matrix_message(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    defer_message: bool,
    code_mode: str | dict[str, object] | None,
    approval: str | None,
    realtime_available: bool,
    native_available: bool,
) -> None:
    """Only the native responder can use Monty to send a message, and calls cannot answer approval prompts."""
    pytest.importorskip("pydantic_monty")
    runtime_paths = test_runtime_paths(tmp_path)
    tools: list[str | dict[str, object]] = [
        {"matrix_message": {"defer": "code_mode"}} if defer_message else "matrix_message",
    ]
    if code_mode is not None:
        tools.append(code_mode)
    config = _ollama_config(runtime_paths, tools=tools, include_default_tools=False, memory_backend="none")
    if approval is not None:
        config.tool_approval.rules = [ApprovalRuleConfig(match=approval, agents=AGENT, action="require_approval")]
    model = ScriptedModel([answer("Done.")])
    install_model_providers(monkeypatch, {"default": model})
    build = partial(
        build_call_tools,
        agent_name=AGENT,
        config=config,
        runtime_paths=runtime_paths,
        tool_support=cast("ToolRuntimeSupport", _tool_support(config, runtime_paths)),
        room_id="!room:example.org",
        requester_id=REQUESTER,
        authorize_operation=_authorized_call_operation,
    )
    note = "Start longer work in the origin thread."

    realtime = await build()
    native = await build(enable_responder=True, handoff_note=note)

    assert realtime.matrix_message_available is realtime_available
    assert ("matrix_message" in _tool_names(realtime.tools)) is realtime_available
    assert native.responder is not None
    assert (await native.responder("Can you do some work?", None)).text == "Done."
    assert (note in system_text(model.requests[0].messages)) is native_available


def test_an_interrupted_voice_reply_drops_the_tools_its_fold_summarized() -> None:
    """A voice reply that compacted mid-turn is saved without the calls the summary holds."""
    recorder = TurnRecorder()
    recorder.start(user_message="question", user_message_is_structured=False, run_metadata={"source": "voice"})
    recorder.record_folded_tool_calls({"folded"})
    recorder.record_interrupted(
        run_id=None,
        run_metadata=None,
        assistant_text="",
        completed_tools=[
            ToolTraceEntry(type="tool_call_completed", tool_name="search", tool_call_id="folded"),
            ToolTraceEntry(type="tool_call_completed", tool_name="search", tool_call_id="after"),
        ],
        interrupted_tools=(),
        original_status=RunStatus.cancelled,
    )

    state = _call_agent_run_state(recorder, {}, session_id="session", fallback_run_id="run")

    assert state.run_metadata["source"] == "voice"
    assert [tool.tool_call_id for tool in state.completed_tools] == ["after"]


@pytest.mark.asyncio
async def test_realtime_call_tools_bind_shell_background_scope_and_close_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Realtime call tools run inside a ShellBackgroundScope that tooling.close() stops alongside toolkits."""
    from mindroom.shell.background_log import BackgroundLogPolicy  # noqa: PLC0415
    from mindroom.shell.background_scope import (  # noqa: PLC0415
        ShellBackgroundScope,
        current_shell_background_scope,
    )

    log: list[str] = []
    observed: dict[str, Any] = {}

    async def run_bg() -> str:
        scope = current_shell_background_scope()
        assert isinstance(scope, ShellBackgroundScope)
        result = await scope.registry.run_or_background(
            namespace=scope.namespace,
            argv=["bash", "-c", "echo voice-start; sleep 30"],
            env=dict(os.environ),
            cwd=str(tmp_path),
            tail=10,
            timeout=0.15,
            background_log=BackgroundLogPolicy(log_dir=str(tmp_path / "logs")),
        )
        assert result.handle is not None
        record = scope.registry._records[result.handle]
        observed["scope"] = scope
        observed["pid"] = record.pid
        observed["log_path"] = record._log_path
        return result.message

    build = _connected_build(log, runner=("run_bg", run_bg))
    tooling = await _call_tools_over(build, tmp_path, monkeypatch)
    tools = dict(zip(_tool_names(tooling.tools), tooling.tools, strict=True))

    output = await tools["run_bg"]({})
    assert "Still running" in output
    scope = observed["scope"]
    pid = observed["pid"]
    os.kill(pid, 0)
    assert not scope.closed
    assert len(scope.registry._records) == 1

    assert tooling.close is not None
    await tooling.close()

    assert scope.closed
    assert len(scope.registry._records) == 0
    assert log == ["runner connect", "runner close"]
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        await asyncio.sleep(0.02)
    else:
        pytest.fail(f"Process {pid} remained alive after tooling.close()")
    assert "[MindRoom: stopped when turn ended]" in Path(observed["log_path"]).read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_realtime_set_speaking_rate_tool_validates_authorizes_and_runs_on_event_loop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Realtime calls expose set_speaking_rate with bounds validation, authorization, and event-loop affinity."""
    config = _config()
    runtime_paths = test_runtime_paths(tmp_path)
    monkeypatch.setattr("mindroom.matrix_rtc.call_tools.create_agent", MagicMock(return_value=_build()))
    monkeypatch.setattr(
        "mindroom.matrix_rtc.call_tools.resolve_agent_knowledge_access_async",
        AsyncMock(return_value=SimpleNamespace(knowledge=None)),
    )
    tool_support = _tool_support(config, runtime_paths)

    authorized = True

    @asynccontextmanager
    async def guard() -> AsyncIterator[bool]:
        yield authorized

    loop_thread = threading.current_thread()
    applied: list[tuple[float, threading.Thread]] = []
    tooling = await build_call_tools(
        agent_name=AGENT,
        config=config,
        runtime_paths=runtime_paths,
        tool_support=tool_support,  # type: ignore[arg-type]
        room_id="!room:example.org",
        requester_id=REQUESTER,
        authorize_operation=guard,
        set_speaking_rate=lambda rate: applied.append((rate, threading.current_thread())),
        speaking_rate_bounds=(0.25, 1.5),
        initial_speaking_rate=1.2,
    )
    tools = dict(zip(_tool_names(tooling.tools), tooling.tools, strict=True))
    assert "set_speaking_rate" in tools
    tool = tools["set_speaking_rate"]
    assert "(started at 1.2x)" in tool.info.raw_schema["description"]
    assert (
        tool.info.raw_schema["parameters"]["properties"]["rate"]["description"]
        == "Multiplier from 0.25 (slower) to 1.5 (faster); 1.0 is normal."
    )

    assert await tool({"rate": 1.25}) == "Speaking rate set to 1.25x."
    assert await tool({"rate": 1}) == "Speaking rate set to 1x."
    assert applied == [(1.25, loop_thread), (1.0, loop_thread)]

    for bad_args in (
        {},
        {"rate": True},
        {"rate": False},
        {"rate": "1.2"},
        {"rate": float("nan")},
        {"rate": float("inf")},
        {"rate": 0.2},
        {"rate": 1.6},
    ):
        message = await tool(bad_args)
        assert "Invalid speaking rate" in message
    assert len(applied) == 2

    authorized = False
    assert "revoked" in await tool({"rate": 0.8})
    assert len(applied) == 2

    assert tooling.close is not None
    await tooling.close()


@pytest.mark.asyncio
async def test_responder_call_cache_attaches_set_speaking_rate_and_runs_it_in_agent_turn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cascaded and live responder builds attach call-only set_speaking_rate with its effective starting rate."""
    config = _config()
    runtime_paths = test_runtime_paths(tmp_path)
    monkeypatch.setattr("mindroom.matrix_rtc.call_tools.create_agent", MagicMock(return_value=_build()))
    monkeypatch.setattr(
        "mindroom.matrix_rtc.call_tools.resolve_agent_knowledge_access_async",
        AsyncMock(return_value=SimpleNamespace(knowledge=None, unavailable={})),
    )

    loop_thread = threading.current_thread()
    applied: list[tuple[float, threading.Thread]] = []
    captured_builds: list[AgentBuild] = []

    async def fake_ai_response(turn: ResponseTurnContext, *_args: object, **_kwargs: object) -> TurnResult:
        build = turn.reusable_build
        assert isinstance(build, AgentBuild)
        captured_builds.append(build)
        assert "set_speaking_rate" in build.spec.functions
        function = build.spec.functions["set_speaking_rate"]
        assert function.description is not None
        assert "(started at 1.4x)" in function.description
        ctx = ToolCallContext(run_id="run", session_id="session", user_id=REQUESTER)
        ok = await run_tool_call(function, {"rate": 2.0}, ctx, middleware=build.tool_policy)
        assert ok.error is None
        assert ok.value == "Speaking rate set to 2x."
        bad = await run_tool_call(function, {"rate": 4.5}, ctx, middleware=build.tool_policy)
        assert bad.error is None
        assert "Invalid speaking rate" in str(bad.value)
        return TurnResult("Adjusted.")

    monkeypatch.setattr("mindroom.ai.ai_response", fake_ai_response)
    tooling = await build_call_tools(
        agent_name=AGENT,
        config=config,
        runtime_paths=runtime_paths,
        tool_support=_tool_support(config, runtime_paths),  # type: ignore[arg-type]
        room_id="!room:example.org",
        requester_id=REQUESTER,
        authorize_operation=_authorized_call_operation,
        enable_responder=True,
        set_speaking_rate=lambda rate: applied.append((rate, threading.current_thread())),
        speaking_rate_bounds=(0.25, 4.0),
        initial_speaking_rate=1.4,
    )
    assert tooling.responder is not None

    reply = await tooling.responder("Speak twice as fast", None)
    assert reply.text == "Adjusted."
    assert applied == [(2.0, loop_thread)]

    # Second turn reuses the same cached build (stable tool schema prefix).
    await tooling.responder("Thanks", None)
    assert len(captured_builds) == 2
    assert captured_builds[0] is captured_builds[1]

    assert tooling.close is not None
    await tooling.close()


@pytest.mark.asyncio
async def test_set_speaking_rate_obeys_tool_approval_on_realtime_and_responder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A matching tool_approval rule hides set_speaking_rate on realtime and refuses it on responder."""
    config = _config()
    config.tool_approval = ToolApprovalConfig(
        rules=[ApprovalRuleConfig(match="*", agents=AGENT, action="require_approval")],
    )
    runtime_paths = test_runtime_paths(tmp_path)
    monkeypatch.setattr("mindroom.matrix_rtc.call_tools.create_agent", MagicMock(return_value=_build()))
    monkeypatch.setattr(
        "mindroom.matrix_rtc.call_tools.resolve_agent_knowledge_access_async",
        AsyncMock(return_value=SimpleNamespace(knowledge=None, unavailable={})),
    )

    applied: list[float] = []
    realtime_tooling = await build_call_tools(
        agent_name=AGENT,
        config=config,
        runtime_paths=runtime_paths,
        tool_support=_tool_support(config, runtime_paths),  # type: ignore[arg-type]
        room_id="!room:example.org",
        requester_id=REQUESTER,
        authorize_operation=_authorized_call_operation,
        set_speaking_rate=applied.append,
        speaking_rate_bounds=(0.25, 1.5),
    )
    assert "set_speaking_rate" not in _tool_names(realtime_tooling.tools)
    assert realtime_tooling.close is not None
    await realtime_tooling.close()

    async def fake_ai_response(turn: ResponseTurnContext, *_args: object, **_kwargs: object) -> TurnResult:
        build = turn.reusable_build
        assert isinstance(build, AgentBuild)
        function = build.spec.functions["set_speaking_rate"]
        ctx = ToolCallContext(run_id="run", session_id="session", user_id=REQUESTER)
        result = await run_tool_call(function, {"rate": 1.2}, ctx, middleware=build.tool_policy)
        assert result.error is None
        assert result.value == _TEXT_CHAT_REQUIRED_MESSAGE
        return TurnResult("Please change that in text chat.")

    monkeypatch.setattr("mindroom.ai.ai_response", fake_ai_response)
    responder_tooling = await build_call_tools(
        agent_name=AGENT,
        config=config,
        runtime_paths=runtime_paths,
        tool_support=_tool_support(config, runtime_paths),  # type: ignore[arg-type]
        room_id="!room:example.org",
        requester_id=REQUESTER,
        authorize_operation=_authorized_call_operation,
        enable_responder=True,
        set_speaking_rate=applied.append,
        speaking_rate_bounds=(0.25, 1.5),
    )
    assert responder_tooling.responder is not None
    await responder_tooling.responder("Speak faster", None)
    assert applied == []
    assert responder_tooling.close is not None
    await responder_tooling.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("supported", [False, True])
async def test_only_the_prepared_delegate_can_advertise_or_receive_a_screen(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    supported: bool,
) -> None:
    """A text fallback, including a failed image send, never claims to have seen the screen."""
    paths = test_runtime_paths(tmp_path)
    config = _ollama_config(paths, include_default_tools=False, memory_backend="none")
    model = ScriptedModel([])
    model.capabilities = replace(model.capabilities, live_screen=supported)
    install_model_providers(monkeypatch, {"default": model})
    source = MagicMock(return_value=Image(content=b"synthetic", mime_type="image/jpeg"))
    monkeypatch.setattr("mindroom.matrix_rtc.call_tools.current_screen_image", source)

    async def no_receipt(turn: ResponseTurnContext, *_args: object, **_kwargs: object) -> TurnResult:
        assert (turn.live_vision is not None) is supported
        return TurnResult("A text-only response.")

    monkeypatch.setattr("mindroom.ai.ai_response", no_receipt)
    tooling = await build_call_tools(
        agent_name=AGENT,
        config=config,
        runtime_paths=paths,
        tool_support=cast("ToolRuntimeSupport", _tool_support(config, paths)),
        room_id="!room:example.org",
        requester_id=REQUESTER,
        authorize_operation=_authorized_call_operation,
        enable_responder=True,
        reconcile_spoken_response=False,
    )
    assert tooling.screen_available is not None
    assert not tooling.screen_available()
    assert tooling.get_system_prompt is not None
    await tooling.get_system_prompt()
    assert tooling.screen_available() is supported
    assert tooling.responder is not None
    result = await tooling.responder("Read my screen.", None)
    assert "No live screen image received" in result.text
    assert source.call_count == (2 if supported else 1)
    assert tooling.close is not None
    await tooling.close()
