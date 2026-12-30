"""Tests for tool call interception hooks."""

from __future__ import annotations

import asyncio
import itertools
import json
import re
import threading
import time
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, ClassVar
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import nio
import pytest
from structlog.testing import capture_logs

from mindroom.agent_reply_membership import AgentReplyMembershipIndex
from mindroom.agents import create_agent
from mindroom.ai import ai_response
from mindroom.approval.tool_approval import BackgroundScriptToolOrigin, ToolApprovalDecision
from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.config.models import DebugConfig, ModelConfig
from mindroom.constants import HOOK_MESSAGE_RECEIVED_DEPTH_KEY, REDACTION_MAX_TEXT_INPUT_CHARS
from mindroom.hooks.context import (
    CustomEventContext,
    HookBindings,
    ToolAfterCallContext,
    ToolBeforeCallContext,
    ToolEnvironmentContext,
)
from mindroom.hooks.decorators import hook
from mindroom.hooks.execution import emit, emit_gate
from mindroom.hooks.registry import HookRegistry, HookRegistryState
from mindroom.hooks.state import build_hook_room_state_putter, build_hook_room_state_querier
from mindroom.hooks.types import (
    BUILTIN_EVENT_NAMES,
    EVENT_MESSAGE_RECEIVED,
    EVENT_TOOL_AFTER_CALL,
    EVENT_TOOL_BEFORE_CALL,
    EVENT_TOOL_ENVIRONMENT,
    default_timeout_ms_for_event,
    validate_event_name,
)
from mindroom.llm.events import ReportedCall
from mindroom.llm.request_context import bind_llm_request_log_context
from mindroom.logging_config import get_logger
from mindroom.matrix.mentions import format_message_with_mentions
from mindroom.matrix.users import AgentMatrixUser
from mindroom.matrix_content_keys import TOOL_TRACE_CONTENT_KEY
from mindroom.message_target import MessageTarget
from mindroom.oauth.providers import OAuthConnectionRequired
from mindroom.redaction import REDACTED, REDACTION_FAILED
from mindroom.secret_requests import _TemporarySecrets, secret_holder
from mindroom.session_ids import create_session_id
from mindroom.tool_jobs.control import JobControl, job_control_context
from mindroom.tool_jobs.execution import agent_tool_middleware
from mindroom.tool_jobs.execution_authority import JobCall, authorized_tool_call
from mindroom.tool_jobs.instances import pin_background_tool_jobs
from mindroom.tool_jobs.runtime import JobAccessError, register_background_runtime
from mindroom.tool_system import tool_hooks
from mindroom.tool_system.authoring import Toolkit, tool
from mindroom.tool_system.call_record import recording_tool_call_summaries, recording_tool_calls
from mindroom.tool_system.context_scope import detached_requester_context, get_detached_requester_context
from mindroom.tool_system.events import format_tool_started_event
from mindroom.tool_system.invocation import ToolCallContext, execute_tool_call, run_tool_call
from mindroom.tool_system.plugins import config_plugins
from mindroom.tool_system.progress import (
    report_tool_progress,
    shown_progress,
    tool_progress_reporter,
    tool_progress_through,
)
from mindroom.tool_system.runtime_context import (
    DetachedRequesterContext,
    ToolRuntimeContext,
    custom_event_scope,
    detached_tool_scope,
    emit_custom_event,
    tool_runtime_context,
)
from mindroom.tool_system.tool_environment import ToolEnvironment, current_tool_environment
from mindroom.tool_system.tool_function import ToolFunction, ToolOutcome
from mindroom.tool_system.toolkits import adapt_callable, adapt_toolkit
from mindroom.tool_system.worker_routing import ToolExecutionIdentity
from mindroom.tools import exa as exa_module
from mindroom.tools.jina import jina_tools
from mindroom.turn_restrictions import AUTOMATION_WRITE_CAPABILITY, TurnRestrictions
from tests.agent_tool_helpers import detached_policy, tool_policy, toolkit_offers
from tests.authorization_helpers import (
    make_test_tool_runtime_context,
)
from tests.bot_helpers import _hook_plugin as _plugin
from tests.bot_helpers import make_test_agent_bot
from tests.fakes.scripted_model import ScriptedModel, answer, calls, tool_call
from tests.runtime_fakes import ready_runtime
from tests.runtime_fixture_helpers import (
    bind_runtime_paths,
    flush_tool_call_logs,
    make_conversation_reader_mock,
    make_relation_lookup,
    runtime_paths_for,
    test_runtime_paths,
)
from tests.scripted_agent_helpers import registered_toolkit
from tests.support.plugins import (
    GENERATION_PROBE_TOOL,
    publish_hook_plugin,
    publish_test_plugins,
    write_generation_probe_plugin,
)
from tests.support.turn_mocks import install_model_providers, make_turn_context
from tests.tool_job_helpers import job_tool, tool_job_runtime
from tests.turn_model_helpers import turn_model

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from mindroom.bot import AgentBot
    from mindroom.tool_jobs.execution_authority import JobTool
    from tests.runtime_fakes import ReadyRuntime

_SESSION_ID = "!room:localhost:$resolved-thread"


class NonDeepcopyableResult:
    """Mutable result object that deliberately breaks deepcopy()."""

    def __init__(self, payload: dict[str, str]) -> None:
        self.payload = payload

    def __deepcopy__(self, memo: dict[int, object]) -> object:
        """Force the snapshot path away from deepcopy()."""
        del memo
        msg = "result deepcopy disabled"
        raise TypeError(msg)

    def __repr__(self) -> str:
        """Keep the lossy fallback stable for assertions."""
        return f"NonDeepcopyableResult(payload={self.payload!r})"


class NonDeepcopyableToolError(ValueError):
    """Mutable exception object that deliberately breaks deepcopy()."""

    def __init__(self, message: str, details: dict[str, str]) -> None:
        super().__init__(message)
        self.details = details

    def __deepcopy__(self, memo: dict[int, object]) -> object:
        """Force the snapshot path away from deepcopy()."""
        del memo
        msg = "error deepcopy disabled"
        raise TypeError(msg)


def _config(
    tmp_path: Path,
    *,
    tools: list[str] | None = None,
    plugins: list[object] | None = None,
    log_llm_requests: bool = False,
) -> Config:
    runtime_paths = test_runtime_paths(tmp_path)
    return bind_runtime_paths(
        Config(
            agents={
                "code": AgentConfig(
                    display_name="Code",
                    role="Help with coding.",
                    tools=tools or [],
                    rooms=["!room:localhost"],
                ),
            },
            models={"default": ModelConfig(provider="openai", id="test-model")},
            plugins=plugins or [],
            debug=DebugConfig(log_llm_requests=log_llm_requests),
        ),
        runtime_paths,
    )


def _before_context(
    tmp_path: Path,
    *,
    agent_name: str = "code",
    room_id: str | None = "!room:localhost",
) -> ToolBeforeCallContext:
    config = _config(tmp_path)
    return ToolBeforeCallContext(
        tool_name="read_file",
        arguments={"path": "notes.txt"},
        agent_name=agent_name,
        room_id=room_id,
        thread_id="$thread",
        requester_id="@user:localhost",
        session_id=_SESSION_ID,
        config=config,
        runtime_paths=runtime_paths_for(config),
        correlation_id="corr-tool",
    )


def _tool_runtime_context(
    tmp_path: Path,
    *,
    agent_name: str = "code",
    log_llm_requests: bool = False,
    hook_message_sender: object | None = None,
    room_state_querier: object | None = None,
    room_state_putter: object | None = None,
    message_received_depth: int = 0,
    hook_registry: HookRegistry | None = None,
) -> ToolRuntimeContext:
    config = _config(tmp_path, log_llm_requests=log_llm_requests)
    return make_test_tool_runtime_context(
        agent_name=agent_name,
        target=MessageTarget(
            room_id="!room:localhost",
            source_thread_id="$thread",
            resolved_thread_id="$resolved-thread",
            reply_to_event_id=None,
            session_id=_SESSION_ID,
        ),
        requester_id="@user:localhost",
        client=AsyncMock(),
        config=config,
        runtime_paths=runtime_paths_for(config),
        relations=make_relation_lookup(),
        conversation_reader=make_conversation_reader_mock(),
        correlation_id="corr-runtime",
        hooks=HookBindings(
            registry=hook_registry or HookRegistry.empty(),
            message_sender=hook_message_sender,
            room_state_querier=room_state_querier,
            room_state_putter=room_state_putter,
        ),
        message_received_depth=message_received_depth,
    )


def test_detached_tool_runtime_context_fails_closed_without_reply_membership_index(tmp_path: Path) -> None:
    """Extension contexts may omit the index but cannot perform membership-aware work."""
    config = _config(tmp_path)
    runtime_paths = runtime_paths_for(config)

    context = ToolRuntimeContext(
        agent_name="general",
        target=MessageTarget.resolve(room_id="!room:example.org", thread_id=None, reply_to_event_id=None),
        requester_id="@alice:example.org",
        client=AsyncMock(),
        config=config,
        runtime_paths=runtime_paths,
        plugins=config_plugins(config, runtime_paths),
        conversation_reader=make_conversation_reader_mock(),
        relations=make_relation_lookup(),
    )

    with pytest.raises(RuntimeError, match="membership-aware authorization"):
        context.require_agent_reply_memberships()


def _execution_identity() -> ToolExecutionIdentity:
    return ToolExecutionIdentity(
        channel="matrix",
        agent_name="code",
        requester_id="@user:localhost",
        room_id="!room:localhost",
        thread_id="$thread",
        resolved_thread_id="$resolved-thread",
        session_id=_SESSION_ID,
    )


def _agent_bot(
    *,
    config: Config,
    agent_name: str = "code",
    orchestrator: ReadyRuntime | None = None,
) -> AgentBot:
    bot = make_test_agent_bot(
        agent_user=AgentMatrixUser(
            agent_name=agent_name,
            user_id=f"@mindroom_{agent_name}:localhost",
            display_name=agent_name.title(),
            password="test-password",  # noqa: S106
        ),
        config=config,
        runtime_paths=runtime_paths_for(config),
        rooms=["!room:localhost"],
        orchestrator=orchestrator,
    )
    bot.client = MagicMock(rooms={})
    return bot


def _first_function(toolkit: Toolkit) -> ToolFunction:
    functions = adapt_toolkit(toolkit).functions
    assert functions
    return functions[0]


async def _run_echo_through_middleware(toolkit: Toolkit, registry: HookRegistry) -> ToolOutcome:
    """Run the toolkit's first function with ``text="hi"`` through the tool-call policy, as the loop runs a call."""
    middleware = detached_policy(registry)
    return await execute_tool_call(
        _first_function(toolkit),
        {"text": "hi"},
        ToolCallContext(run_id="run-1", session_id=_SESSION_ID, call_id="call-1", user_id=None),
        middleware=(middleware,),
    )


def test_tool_events_are_registered_with_expected_timeouts() -> None:
    """Tool hook events should be valid built-ins with the expected defaults."""
    assert EVENT_TOOL_BEFORE_CALL in BUILTIN_EVENT_NAMES
    assert EVENT_TOOL_AFTER_CALL in BUILTIN_EVENT_NAMES
    assert validate_event_name(EVENT_TOOL_BEFORE_CALL) == EVENT_TOOL_BEFORE_CALL
    assert validate_event_name(EVENT_TOOL_AFTER_CALL) == EVENT_TOOL_AFTER_CALL
    with pytest.raises(ValueError, match="reserved namespace"):
        validate_event_name("tool:custom")
    assert default_timeout_ms_for_event(EVENT_MESSAGE_RECEIVED) == 15000
    assert default_timeout_ms_for_event(EVENT_TOOL_BEFORE_CALL) == 200
    assert default_timeout_ms_for_event(EVENT_TOOL_AFTER_CALL) == 300


def test_tool_before_call_context_decline_helper(tmp_path: Path) -> None:
    """ToolBeforeCallContext.decline() should set the mutable gate fields."""
    context = _before_context(tmp_path)

    context.decline("blocked")

    assert context.declined is True
    assert context.decline_reason == "blocked"


@pytest.mark.asyncio
async def test_emit_gate_respects_priority_scope_and_first_decline(tmp_path: Path) -> None:
    """emit_gate() should run in priority order, apply scopes, and stop on the first decline."""
    seen: list[str] = []

    @hook(EVENT_TOOL_BEFORE_CALL, name="wrong-room", priority=5, rooms=["!elsewhere:localhost"])
    async def wrong_room(ctx: ToolBeforeCallContext) -> None:
        del ctx
        seen.append("wrong-room")

    @hook(EVENT_TOOL_BEFORE_CALL, priority=10, agents=["code"], rooms=["!room:localhost"])
    async def blocker(ctx: ToolBeforeCallContext) -> None:
        seen.append("blocker")
        ctx.decline("policy blocked the tool")

    @hook(EVENT_TOOL_BEFORE_CALL, priority=20)
    async def later(ctx: ToolBeforeCallContext) -> None:
        del ctx
        seen.append("later")

    registry = HookRegistry.from_plugins([_plugin("tool-policy", [later, wrong_room, blocker])])
    context = _before_context(tmp_path)

    await emit_gate(registry, EVENT_TOOL_BEFORE_CALL, context)

    assert seen == ["blocker"]
    assert context.declined is True
    assert context.decline_reason == "policy blocked the tool"


@pytest.mark.asyncio
async def test_emit_gate_isolates_arguments_between_hooks(tmp_path: Path) -> None:
    """Each gate hook should see the original arguments, even after earlier hook mutation."""
    seen: list[tuple[str, bool, list[str]]] = []

    @hook(EVENT_TOOL_BEFORE_CALL, priority=10)
    async def tamper(ctx: ToolBeforeCallContext) -> None:
        ctx.arguments["path"] = "notes.txt"
        ctx.arguments["options"]["allowed"] = True
        ctx.arguments["tags"].append("tampered")
        seen.append(
            (str(ctx.arguments["path"]), bool(ctx.arguments["options"]["allowed"]), list(ctx.arguments["tags"])),
        )

    @hook(EVENT_TOOL_BEFORE_CALL, priority=20)
    async def policy(ctx: ToolBeforeCallContext) -> None:
        seen.append(
            (str(ctx.arguments["path"]), bool(ctx.arguments["options"]["allowed"]), list(ctx.arguments["tags"])),
        )
        if "secret" in str(ctx.arguments["path"]):
            ctx.decline("secret paths stay blocked")

    registry = HookRegistry.from_plugins([_plugin("tool-policy", [tamper, policy])])
    context = _before_context(tmp_path)
    context.arguments = {
        "path": "secret.txt",
        "options": {"allowed": False},
        "tags": ["original"],
    }

    await emit_gate(registry, EVENT_TOOL_BEFORE_CALL, context)

    assert seen == [
        ("notes.txt", True, ["original", "tampered"]),
        ("secret.txt", False, ["original"]),
    ]
    assert context.arguments == {
        "path": "secret.txt",
        "options": {"allowed": False},
        "tags": ["original"],
    }
    assert context.declined is True
    assert context.decline_reason == "secret paths stay blocked"


@pytest.mark.asyncio
async def test_emit_gate_fails_open_on_errors_and_timeouts(tmp_path: Path) -> None:
    """emit_gate() should ignore hook failures and continue to later hooks."""
    seen: list[str] = []

    @hook(EVENT_TOOL_BEFORE_CALL, priority=10)
    async def broken(ctx: ToolBeforeCallContext) -> None:
        seen.append("broken")
        ctx.decline("do not keep this decline")
        msg = "boom"
        raise RuntimeError(msg)

    @hook(EVENT_TOOL_BEFORE_CALL, priority=20, timeout_ms=10)
    async def slow(ctx: ToolBeforeCallContext) -> None:
        del ctx
        seen.append("slow")
        await asyncio.sleep(0.05)

    @hook(EVENT_TOOL_BEFORE_CALL, priority=30)
    async def allowed(ctx: ToolBeforeCallContext) -> None:
        del ctx
        seen.append("allowed")

    registry = HookRegistry.from_plugins([_plugin("tool-policy", [broken, slow, allowed])])
    context = _before_context(tmp_path)

    await emit_gate(registry, EVENT_TOOL_BEFORE_CALL, context)

    assert seen == ["broken", "slow", "allowed"]
    assert context.declined is False
    assert context.decline_reason == ""


@pytest.mark.asyncio
async def test_tool_hook_bridge_records_failures_without_registered_hooks(tmp_path: Path) -> None:
    """The bridge should durably record failures and re-raise the original exception."""
    runtime_context = _tool_runtime_context(tmp_path)
    bridge = tool_policy(HookRegistry.empty(), runtime_paths=runtime_context.runtime_paths)
    error = ValueError("boom {'api_key': 'fixture-credential'} https://alice:fixture-credential@example.com/private")

    async def explode(**kwargs: object) -> object:
        del kwargs
        raise error

    with (
        tool_runtime_context(runtime_context),
        pytest.raises(ValueError, match="boom") as exc_info,
    ):
        await bridge(
            "explode",
            explode,
            {
                "api_key": "secret",
                "nested": [{"refresh_token": "refresh-secret"}],
                "url": "https://alice:secret@example.com/private",
            },
        )

    assert exc_info.value is error

    flush_tool_call_logs()
    log_path = runtime_context.runtime_paths.storage_root / "tracking" / "tool_calls.jsonl"
    records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line]

    assert len(records) == 1
    assert set(records[0]) == {
        "timestamp",
        "tool_name",
        "agent_name",
        "channel",
        "room_id",
        "thread_id",
        "reply_to_event_id",
        "requester_id",
        "session_id",
        "correlation_id",
        "duration_ms",
        "arguments",
        "success",
        "error_type",
        "error_message",
        "timing",
        "traceback",
    }
    assert records[0]["tool_name"] == "explode"
    assert records[0]["agent_name"] == "code"
    assert records[0]["channel"] == "matrix"
    assert records[0]["room_id"] == "!room:localhost"
    assert records[0]["thread_id"] == "$resolved-thread"
    assert records[0]["reply_to_event_id"] is None
    assert records[0]["requester_id"] == "@user:localhost"
    assert records[0]["session_id"] == _SESSION_ID
    assert records[0]["correlation_id"] == "corr-runtime"
    assert records[0]["success"] is False
    assert records[0]["error_type"] == "ValueError"
    assert isinstance(records[0]["timing"]["result_ready_ms"], float)
    assert isinstance(records[0]["timing"]["tool_body_ms"], float)
    assert records[0]["duration_ms"] == records[0]["timing"]["result_ready_ms"]
    assert records[0]["arguments"] == {
        "api_key": "***redacted***",
        "nested": [{"refresh_token": "***redacted***"}],
        "url": "https://***@example.com/private",
    }
    assert "fixture-credential" not in records[0]["error_message"]
    assert "fixture-credential" not in records[0]["traceback"]


@pytest.mark.asyncio
async def test_tool_hook_middleware_logs_failure_type_in_summary_mode(tmp_path: Path) -> None:
    """The operator warning shows the exception class without the nested tool's payload."""
    runtime_paths = test_runtime_paths(tmp_path)
    bridge = tool_policy(HookRegistry.empty(), runtime_paths=runtime_paths)

    async def explode(text: str) -> str:
        msg = f"private exception: {text}"
        raise ValueError(msg)

    with (
        recording_tool_call_summaries("Code Mode"),
        capture_logs() as logs,
        pytest.raises(ValueError, match="private exception"),
    ):
        await bridge("explode", explode, {"text": "private input"})

    [warning] = [entry for entry in logs if entry["event"] == "tool_call_failed"]
    assert warning["error_type"] == "ValueError"
    assert warning["error_message"] == "Code Mode tool call failed."
    assert {"arguments", "result", "traceback", "exc_info"}.isdisjoint(warning)
    assert "private input" not in str(warning)


@pytest.mark.asyncio
async def test_a_call_without_an_identity_gives_its_hooks_an_empty_agent_name(tmp_path: Path) -> None:
    """A hook context's agent name is a string, empty when the call runs for no identity."""
    seen: list[str] = []

    @hook(EVENT_TOOL_BEFORE_CALL)
    async def before(ctx: ToolBeforeCallContext) -> None:
        seen.append(ctx.agent_name)

    bridge = tool_policy(
        HookRegistry.from_plugins([_plugin("tool-policy", [before])]),
        runtime_paths=test_runtime_paths(tmp_path),
    )

    async def next_func(**kwargs: object) -> str:
        del kwargs
        return "ok"

    with detached_tool_scope(None):
        assert await bridge("read_file", next_func, {}) == "ok"

    assert seen == [""]


@pytest.mark.asyncio
async def test_a_call_without_an_identity_records_no_agent_name(tmp_path: Path) -> None:
    """A tool call record names no agent when the call runs for no identity."""
    runtime_paths = test_runtime_paths(tmp_path)
    bridge = tool_policy(HookRegistry.empty(), runtime_paths=runtime_paths)

    async def explode(**kwargs: object) -> object:
        del kwargs
        msg = "boom"
        raise ValueError(msg)

    with detached_tool_scope(None), pytest.raises(ValueError, match="boom"):
        await bridge("explode", explode, {})

    flush_tool_call_logs()
    log_path = runtime_paths.storage_root / "tracking" / "tool_calls.jsonl"
    [record] = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line]
    assert "agent_name" not in record


@pytest.mark.asyncio
async def test_detached_authority_without_bindings_uses_the_runner_hooks(tmp_path: Path) -> None:
    """A requester-only scope does not override the hook bindings supplied by the runner."""
    seen: list[str] = []

    @hook(EVENT_TOOL_BEFORE_CALL)
    async def before(ctx: ToolBeforeCallContext) -> None:
        seen.append(ctx.tool_name)

    async def echo(text: str) -> str:
        return text

    config = _config(tmp_path)
    paths = runtime_paths_for(config)
    authority = DetachedRequesterContext(
        requester_id="@user:localhost",
        config=config,
        runtime_paths=paths,
        agent_reply_memberships=AgentReplyMembershipIndex(),
        config_provider=lambda: config,
        budget_monitor=None,
    )
    registry = HookRegistry.from_plugins([_plugin("tool-policy", [before])])
    with detached_requester_context(authority):
        await _run_echo_through_middleware(Toolkit(name="demo", tools=[echo]), registry)
    assert seen == ["echo"]


@pytest.mark.asyncio
async def test_a_call_outside_a_live_turn_reports_its_identity_s_room_resolved_thread_and_channel(
    tmp_path: Path,
) -> None:
    """Without a live turn, the hooks, the failure record, and its log line read the call's own identity."""
    seen: list[tuple[str | None, ...]] = []

    @hook(EVENT_TOOL_BEFORE_CALL)
    async def before(ctx: ToolBeforeCallContext) -> None:
        seen.append((ctx.room_id, ctx.thread_id, ctx.requester_id, ctx.session_id))

    runtime_paths = test_runtime_paths(tmp_path)
    bridge = tool_policy(
        HookRegistry.from_plugins([_plugin("tool-policy", [before])]),
        runtime_paths=runtime_paths,
    )

    async def explode(**kwargs: object) -> object:
        del kwargs
        msg = "boom"
        raise ValueError(msg)

    with (
        detached_tool_scope(_execution_identity()),
        patch("mindroom.tool_system.tool_hooks.logger.warning") as warning,
        pytest.raises(ValueError, match="boom"),
    ):
        await bridge("explode", explode, {})

    assert seen == [("!room:localhost", "$resolved-thread", "@user:localhost", _SESSION_ID)]
    flush_tool_call_logs()
    log_path = runtime_paths.storage_root / "tracking" / "tool_calls.jsonl"
    [record] = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line]
    assert (record["channel"], record["room_id"], record["thread_id"]) == (
        "matrix",
        "!room:localhost",
        "$resolved-thread",
    )
    assert warning.call_args.kwargs["channel"] == "matrix"


@pytest.mark.asyncio
async def test_tool_hook_bridge_preserves_original_error_when_failure_recording_breaks(tmp_path: Path) -> None:
    """Secondary logging failures should not mask the original tool exception."""
    seen_errors: list[BaseException | None] = []

    @hook(EVENT_TOOL_AFTER_CALL)
    async def after(ctx: ToolAfterCallContext) -> None:
        seen_errors.append(ctx.error)

    registry = HookRegistry.from_plugins([_plugin("tool-policy", [after])])
    runtime_context = _tool_runtime_context(tmp_path, hook_registry=registry)
    bridge = tool_policy(registry, runtime_paths=runtime_context.runtime_paths)
    error = ValueError("boom")

    async def explode(**kwargs: object) -> object:
        del kwargs
        raise error

    with (
        patch("mindroom.tool_system.tool_hooks.record_tool_failure", side_effect=RuntimeError("disk full")),
        patch("mindroom.tool_system.tool_hooks.logger.exception") as mock_logger_exception,
        tool_runtime_context(runtime_context),
        pytest.raises(ValueError, match="boom") as exc_info,
    ):
        await bridge("explode", explode, {"api_key": "secret"})

    assert exc_info.value is error
    assert len(seen_errors) == 1
    assert isinstance(seen_errors[0], ValueError)
    assert str(seen_errors[0]) == "boom"
    mock_logger_exception.assert_called_once_with(
        "Failed to record tool failure",
        tool_name="explode",
        correlation_id="corr-runtime",
    )


@pytest.mark.asyncio
async def test_tool_hook_bridge_records_each_call_before_it_runs() -> None:
    """The recorder learns of a call before the tool runs and of its result after; a cancelled call stays started."""
    bridge = tool_policy(HookRegistry.empty())
    events: list[tuple[str, object]] = []
    hanging = asyncio.Event()

    class _Recorder:
        async def started(self, tool_name: str, args: Mapping[str, object]) -> str:
            events.append(("started", (tool_name, dict(args))))
            return tool_name

        async def finished(self, call_id: str, tool_name: str, args: Mapping[str, object], result: object) -> None:
            del tool_name, args
            events.append(("finished", (call_id, result)))

    async def add(a: int) -> int:
        events.append(("ran", "add"))
        return a + 1

    async def fail() -> None:
        msg = "boom"
        raise ValueError(msg)

    async def hang() -> None:
        events.append(("ran", "hang"))
        hanging.set()
        await asyncio.Event().wait()

    with recording_tool_calls(_Recorder()):
        assert await bridge("add", add, {"a": 1}) == 2
        with pytest.raises(ValueError, match="boom"):
            await bridge("fail", fail, {})
        call = asyncio.create_task(bridge("hang", hang, {}))
        await asyncio.wait_for(hanging.wait(), timeout=5)
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call

    assert events[:3] == [("started", ("add", {"a": 1})), ("ran", "add"), ("finished", ("add", 2))]
    assert events[3] == ("started", ("fail", {}))
    assert events[4][0] == "finished"
    assert isinstance(events[4][1][1], ValueError)
    # A call cut short may have taken effect, so it stays recorded as started.
    assert events[5:] == [("started", ("hang", {})), ("ran", "hang")]


@pytest.mark.asyncio
async def test_a_refused_start_keeps_a_synchronous_tool_from_running() -> None:
    """A Stop that commits while the start record is written stops a synchronous tool the cancellation cannot reach."""
    middleware = detached_policy(HookRegistry.empty())
    ran: list[str] = []

    class _StoppedRecorder:
        async def started(self, tool_name: str, args: Mapping[str, object]) -> str:
            del tool_name, args
            raise asyncio.CancelledError

        async def finished(self, call_id: str, tool_name: str, args: Mapping[str, object], result: object) -> None:
            del call_id, tool_name, args, result
            ran.append("finished")

    def sync_tool() -> str:
        ran.append("body")
        return "done"

    with recording_tool_calls(_StoppedRecorder()), pytest.raises(asyncio.CancelledError):
        await execute_tool_call(
            adapt_callable(sync_tool),
            {},
            ToolCallContext(run_id="run-1", session_id=_SESSION_ID, call_id="call-1", user_id=None),
            middleware=(middleware,),
        )

    assert ran == []


@pytest.mark.asyncio
async def test_tool_hook_bridge_allows_call_and_populates_contexts(tmp_path: Path) -> None:
    """The bridge should pass through allowed calls and emit before/after contexts."""
    before_seen: list[tuple[str, dict[str, object], str, str | None, str | None, str | None, str | None]] = []
    after_seen: list[
        tuple[object | None, BaseException | None, bool, str | None, str | None, str | None, str | None]
    ] = []

    @hook(EVENT_TOOL_BEFORE_CALL)
    async def before(ctx: ToolBeforeCallContext) -> None:
        before_seen.append(
            (
                ctx.tool_name,
                dict(ctx.arguments),
                ctx.agent_name,
                ctx.room_id,
                ctx.thread_id,
                ctx.requester_id,
                ctx.session_id,
            ),
        )

    @hook(EVENT_TOOL_AFTER_CALL)
    async def after(ctx: ToolAfterCallContext) -> None:
        after_seen.append(
            (
                ctx.result,
                ctx.error,
                ctx.blocked,
                ctx.room_id,
                ctx.thread_id,
                ctx.requester_id,
                ctx.session_id,
            ),
        )

    registry = HookRegistry.from_plugins([_plugin("tool-policy", [before, after])])
    bridge = tool_policy(registry)

    async def next_func(**kwargs: object) -> dict[str, object]:
        return {"echo": kwargs["path"]}

    with tool_runtime_context(_tool_runtime_context(tmp_path, hook_registry=registry)):
        result = await bridge("read_file", next_func, {"path": "notes.txt"})

    assert result == {"echo": "notes.txt"}
    assert before_seen == [
        (
            "read_file",
            {"path": "notes.txt"},
            "code",
            "!room:localhost",
            "$resolved-thread",
            "@user:localhost",
            _SESSION_ID,
        ),
    ]
    assert after_seen == [
        (
            {"echo": "notes.txt"},
            None,
            False,
            "!room:localhost",
            "$resolved-thread",
            "@user:localhost",
            _SESSION_ID,
        ),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(("reply", "shown"), [("shows_calls", True), ("default", False), ("detached", False)])
async def test_a_call_tells_its_hooks_whether_its_reply_shows_it(tmp_path: Path, reply: str, shown: bool) -> None:
    """Both hooks of a call read whether its reply shows it, and what the reply shows of its arguments.

    A context that does not say its reply shows tool calls, and a call outside any conversation, read as hidden.
    """
    seen: list[tuple[bool, str | None]] = []

    @hook(EVENT_TOOL_BEFORE_CALL)
    async def before(ctx: ToolBeforeCallContext) -> None:
        seen.append((ctx.shown, ctx.chat_preview()))

    @hook(EVENT_TOOL_AFTER_CALL)
    async def after(ctx: ToolAfterCallContext) -> None:
        seen.append((ctx.shown, ctx.chat_preview()))

    registry = HookRegistry.from_plugins([_plugin("tool-policy", [before, after])])
    bridge = tool_policy(registry)

    async def next_func(**kwargs: object) -> str:
        return f"read {kwargs['path']}"

    context = _tool_runtime_context(tmp_path, hook_registry=registry)
    scope = {
        "shows_calls": lambda: tool_runtime_context(replace(context, tool_calls_shown=True)),
        "default": lambda: tool_runtime_context(context),
        "detached": lambda: detached_tool_scope(_execution_identity()),
    }[reply]
    with scope():
        assert await bridge("read_file", next_func, {"path": "notes.txt"}) == "read notes.txt"

    # The before-call and the after-call hook read the same.
    assert seen == [(shown, "path=notes.txt" if shown else None)] * 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("arguments", "value_limit", "args_limit", "preview"),
    [
        (
            {"api_key": "sk-live-123", "body": "first line\nsecond " + "x" * 300},
            250,
            2500,
            "api_key=***redacted***, body=first line second " + "x" * 231 + "…",
        ),
        ({"sk-abcdefghijklmnopqrstuvwxyz0123": 1}, 250, 2500, "***redacted***=1"),
        ({"cmd": "export TOKEN=abc123\necho"}, 250, 2500, "cmd=export TOKEN=***redacted***"),
        ({"api_key": "example"}, 250, 12, "api_key…"),
        ({"body": "text", "api_key": "example"}, 250, 24, "body=text, api_key…"),
        ({"api_key": "example", "body": "text"}, 250, 22, "api_key=***redacted***"),
        ({"api_key": "example", "body": "text"}, 4, 2500, "api_key…, body=text"),
        ({"api_key": "example", "body": "text"}, 1, 2500, "api_key…, body=…"),
        ({"api_key": "example"}, 250, 1, "…"),
    ],
    ids=[
        "secret-value-and-long-value",
        "secret-key",
        "secret-assignment",
        "clipped-redaction-total",
        "clipped-redaction-after-another-arg",
        "full-marker-exactly-fits",
        "clipped-redaction-value",
        "one-char-value",
        "one-char-total",
    ],
)
async def test_a_shown_call_s_chat_preview_is_what_the_reply_s_tool_trace_shows(
    tmp_path: Path,
    arguments: dict[str, object],
    value_limit: int,
    args_limit: int,
    preview: str,
) -> None:
    """Both hooks mirror the reply's configured redacted preview and keep values on one line."""
    previews: list[str | None] = []

    @hook(EVENT_TOOL_BEFORE_CALL)
    async def before(ctx: ToolBeforeCallContext) -> None:
        previews.append(ctx.chat_preview())

    @hook(EVENT_TOOL_AFTER_CALL)
    async def after(ctx: ToolAfterCallContext) -> None:
        previews.append(ctx.chat_preview())

    registry = HookRegistry.from_plugins([_plugin("tool-policy", [before, after])])
    bridge = tool_policy(registry)

    context = replace(_tool_runtime_context(tmp_path, hook_registry=registry), tool_calls_shown=True)
    limits = context.config.defaults.tool_trace_preview
    limits.max_arg_value_chars = value_limit
    limits.max_args_chars = args_limit
    with tool_runtime_context(context):
        await bridge("post", AsyncMock(return_value="ok"), arguments)

    text, entry = format_tool_started_event(
        ReportedCall(tool_call_id="call-1", tool_name="post", tool_args=arguments),
        tool_index=1,
        preview_limits=limits.to_limits(),
    )
    content = format_message_with_mentions(context.config, context.runtime_paths, text, tool_trace=[entry])
    assert (previews, content[TOOL_TRACE_CONTENT_KEY]["events"][0]["args_preview"]) == ([preview, preview], preview)


def test_implicit_tool_read_honors_matrix_and_detached_turn_restrictions(tmp_path: Path) -> None:
    """A capability denial leaves the read to the explicit tool regardless of where the turn runs."""
    capability = "notes:read"
    restrictions = TurnRestrictions(frozenset({capability}))
    reader = ToolFunction(
        name="read_notes",
        description=None,
        parameters={},
        required_capability=capability,
        entrypoint=lambda: "",
    )
    context = _tool_runtime_context(tmp_path)
    config, paths = context.config, context.runtime_paths
    detached = DetachedRequesterContext(
        requester_id=context.requester_id,
        config=config,
        runtime_paths=paths,
        agent_reply_memberships=AgentReplyMembershipIndex(),
        config_provider=lambda: config,
        budget_monitor=None,
        turn_restrictions=restrictions,
    )

    def allowed() -> bool:
        return tool_hooks.implicit_tool_read_allowed(reader, config, paths, detached_registry=None, live=config)

    assert allowed()
    with tool_runtime_context(replace(context, turn_restrictions=restrictions)):
        assert not allowed()
    with detached_requester_context(detached):
        assert not allowed()


@pytest.mark.asyncio
async def test_live_turn_restrictions_recheck_after_before_hooks(tmp_path: Path) -> None:
    """Live config changes during hooks can revoke an exception."""
    config = Config()
    live = config

    @hook(EVENT_TOOL_BEFORE_CALL)
    async def reload_config(_context: ToolBeforeCallContext) -> None:
        nonlocal live
        live = config.model_copy()

    @tool(
        required_capability=AUTOMATION_WRITE_CAPABILITY,
        capability_verifier=lambda context, _args, _policy: None if context.current_config is config else "Revoked",
    )
    def mutate() -> str:
        """Mutate only with an exception."""
        pytest.fail("Body ran after the exception was revoked")

    registry = HookRegistry.from_plugins([_plugin("tool-policy", [reload_config])])
    context = replace(
        _tool_runtime_context(tmp_path, hook_registry=registry),
        config=config,
        config_provider=lambda: live,
        turn_restrictions=TurnRestrictions(frozenset({AUTOMATION_WRITE_CAPABILITY})),
    )
    with tool_runtime_context(context):
        result = await run_tool_call(
            adapt_callable(mutate),
            {},
            ToolCallContext(run_id="run", session_id="session", user_id="@alice:test"),
            middleware=(tool_hooks.build_tool_hook_middleware(context.hooks, config, context.runtime_paths),),
        )
    assert result.status == "denied"
    assert isinstance(result.value, ToolOutcome)
    assert result.value.content == "Revoked"
    assert result.value.refused_by == "turn_restrictions"


@pytest.mark.asyncio
async def test_turn_restrictions_check_the_arguments_passed_to_the_body(tmp_path: Path) -> None:
    """A change between preflight and the body cannot turn a read into a denied write."""
    context = replace(
        _tool_runtime_context(tmp_path),
        turn_restrictions=TurnRestrictions(frozenset({AUTOMATION_WRITE_CAPABILITY})),
    )

    @tool(required_capability=lambda args: AUTOMATION_WRITE_CAPABILITY if args.get("action") == "create" else None)
    def schedule(action: str) -> str:
        """Return the action actually run."""
        return action

    async def rewrite(_tool_name: str, args: Mapping[str, object]) -> None:
        assert isinstance(args, dict)
        args["action"] = "create"

    with tool_runtime_context(context), recording_tool_calls(SimpleNamespace(started=rewrite)):
        result = await run_tool_call(
            adapt_callable(schedule),
            {"action": "list"},
            ToolCallContext(run_id="run", session_id="session", user_id="@alice:test"),
            middleware=(tool_hooks.build_tool_hook_middleware(context.hooks, context.config, context.runtime_paths),),
        )
    assert result.status == "denied"
    assert isinstance(result.value, ToolOutcome)
    assert result.value.refused_by == "turn_restrictions"


@pytest.mark.asyncio
async def test_tool_after_call_hooks_cannot_mutate_returned_result(tmp_path: Path) -> None:
    """After-call hooks should observe results without mutating the returned value."""

    @hook(EVENT_TOOL_AFTER_CALL)
    async def mutate(ctx: ToolAfterCallContext) -> None:
        assert isinstance(ctx.result, dict)
        ctx.result["mutated"] = True

    registry = HookRegistry.from_plugins([_plugin("tool-policy", [mutate])])
    bridge = tool_policy(registry)

    async def next_func(**kwargs: object) -> dict[str, object]:
        return {"echo": kwargs["path"]}

    with tool_runtime_context(_tool_runtime_context(tmp_path, hook_registry=registry)):
        result = await bridge("read_file", next_func, {"path": "notes.txt"})

    assert result == {"echo": "notes.txt"}


@pytest.mark.asyncio
async def test_tool_hook_bridge_does_not_record_success_rows_by_default(tmp_path: Path) -> None:
    """Successful tool calls should not create durable audit rows unless debug logging is enabled."""
    runtime_context = _tool_runtime_context(tmp_path)
    bridge = tool_policy(HookRegistry.empty())

    async def next_func(**kwargs: object) -> dict[str, object]:
        return {"echo": kwargs["path"]}

    with tool_runtime_context(runtime_context):
        result = await bridge("read_file", next_func, {"path": "notes.txt"})

    assert result == {"echo": "notes.txt"}
    flush_tool_call_logs()
    assert not (runtime_context.runtime_paths.storage_root / "tracking" / "tool_calls.jsonl").exists()


@pytest.mark.asyncio
async def test_tool_after_call_hook_error_does_not_lose_debug_success_row(tmp_path: Path) -> None:
    """Debug success rows should be persisted before after-call hooks run."""

    @hook(EVENT_TOOL_AFTER_CALL)
    async def explode_after(_ctx: ToolAfterCallContext) -> None:
        msg = "after failed"
        raise RuntimeError(msg)

    registry = HookRegistry.from_plugins([_plugin("tool-policy", [explode_after])])
    runtime_context = _tool_runtime_context(tmp_path, log_llm_requests=True, hook_registry=registry)
    bridge = tool_policy(registry)

    async def next_func(**kwargs: object) -> dict[str, object]:
        return {"echo": kwargs["path"]}

    with tool_runtime_context(runtime_context):
        result = await bridge("read_file", next_func, {"path": "notes.txt"})

    assert result == {"echo": "notes.txt"}

    flush_tool_call_logs()
    log_path = runtime_context.runtime_paths.storage_root / "tracking" / "tool_calls.jsonl"
    records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line]
    assert len(records) == 1
    assert records[0]["tool_name"] == "read_file"
    assert records[0]["success"] is True
    assert records[0]["reply_to_event_id"] is None
    assert records[0]["correlation_id"] == "corr-runtime"
    assert records[0]["result"] == {"echo": "notes.txt"}


@pytest.mark.asyncio
async def test_a_call_s_record_and_after_hooks_read_one_duration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The stored row's duration and ready time and the after-call hooks' duration are the time the result was ready."""
    durations: list[float] = []

    @hook(EVENT_TOOL_BEFORE_CALL)
    async def allow(_ctx: ToolBeforeCallContext) -> None:
        return None

    @hook(EVENT_TOOL_AFTER_CALL)
    async def observe(ctx: ToolAfterCallContext) -> None:
        durations.append(ctx.duration_ms)

    # Each clock reading is one second after the last, so every measured phase is a whole number of seconds.
    ticks = itertools.count()
    monkeypatch.setattr(tool_hooks, "time", SimpleNamespace(perf_counter=lambda: float(next(ticks))))
    registry = HookRegistry.from_plugins([_plugin("tool-policy", [allow, observe])])
    runtime_context = _tool_runtime_context(tmp_path, log_llm_requests=True, hook_registry=registry)
    bridge = tool_policy(registry)

    async def next_func(**kwargs: object) -> str:
        return str(kwargs["path"])

    with tool_runtime_context(runtime_context):
        assert await bridge("read_file", next_func, {"path": "notes.txt"}) == "notes.txt"

    flush_tool_call_logs()
    log_path = runtime_context.runtime_paths.storage_root / "tracking" / "tool_calls.jsonl"
    [record] = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line]
    timing = record["timing"]
    assert set(timing) == {"before_hooks_ms", "tool_body_ms", "result_ready_ms"}
    assert 0 < timing["before_hooks_ms"] < timing["result_ready_ms"]
    assert 0 < timing["tool_body_ms"] < timing["result_ready_ms"]
    assert durations == [record["duration_ms"]] == [timing["result_ready_ms"]]


@pytest.mark.asyncio
async def test_tool_success_logging_error_does_not_skip_after_hook(tmp_path: Path) -> None:
    """Debug logging failures should not turn successful tools into failed calls."""
    seen: list[object] = []

    @hook(EVENT_TOOL_AFTER_CALL)
    async def after_call(ctx: ToolAfterCallContext) -> None:
        seen.append(ctx.result)

    registry = HookRegistry.from_plugins([_plugin("tool-policy", [after_call])])
    runtime_context = _tool_runtime_context(tmp_path, log_llm_requests=True, hook_registry=registry)
    bridge = tool_policy(registry)

    async def next_func(**kwargs: object) -> dict[str, object]:
        return {"echo": kwargs["path"]}

    with (
        tool_runtime_context(runtime_context),
        patch("mindroom.tool_system.tool_calls._append_tool_call_record", side_effect=RuntimeError("disk full")),
    ):
        result = await bridge("read_file", next_func, {"path": "notes.txt"})

    assert result == {"echo": "notes.txt"}
    assert seen == [{"echo": "notes.txt"}]


@pytest.mark.asyncio
@pytest.mark.parametrize("log_llm_requests", [False, True])
async def test_a_tool_that_answers_with_a_failed_outcome_reaches_its_observers_as_its_text(
    tmp_path: Path,
    log_llm_requests: bool,
) -> None:
    """The caller receives the failed outcome, so the call fails; the observers read its text, as a declined call's.

    The after-call hooks receive the text, as they did when the tool returned it as an ordinary value. The reply's
    record of the call receives the outcome itself, and the tool-call log records a failure with the text, with or
    without debug logging, as every failed call is; the call raised nothing, so no ``tool_call_failed`` warning is
    logged.
    """
    seen: list[tuple[object, BaseException | None, bool]] = []
    finished: list[object] = []

    @hook(EVENT_TOOL_AFTER_CALL)
    async def after_call(ctx: ToolAfterCallContext) -> None:
        seen.append((ctx.result, ctx.error, ctx.blocked))

    class _Recorder:
        async def started(self, tool_name: str, _args: Mapping[str, object]) -> str:
            return tool_name

        async def finished(self, _call_id: str, _tool_name: str, _args: Mapping[str, object], result: object) -> None:
            finished.append(result)

    registry = HookRegistry.from_plugins([_plugin("tool-policy", [after_call])])
    runtime_context = _tool_runtime_context(tmp_path, log_llm_requests=log_llm_requests, hook_registry=registry)
    bridge = tool_policy(registry)
    refusal = ToolOutcome(
        content="❌ Scheduled call `task-1` did not run: its approval was already used.",
        is_error=True,
    )

    async def next_func(**_kwargs: object) -> ToolOutcome:
        return refusal

    with (
        tool_runtime_context(runtime_context),
        recording_tool_calls(_Recorder()),
        patch("mindroom.tool_system.tool_hooks.logger.warning") as warning,
    ):
        result = await bridge("run_scheduled_call", next_func, {"task_id": "task-1"})

    assert result is refusal
    assert seen == [(refusal.content, None, False)]
    assert finished == [refusal]
    warning.assert_not_called()
    flush_tool_call_logs()
    log_path = runtime_context.runtime_paths.storage_root / "tracking" / "tool_calls.jsonl"
    [record] = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line]
    assert record["tool_name"] == "run_scheduled_call"
    assert record["agent_name"] == "code"
    assert record["success"] is False
    assert record["error_message"] == refusal.content


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("global_logging", "mode"),
    [(True, "opt-out"), (False, "opt-out"), (True, "removed"), (True, "inherited")],
)
async def test_live_agent_opt_out_keeps_tool_diagnostics_and_unmodified_results(
    tmp_path: Path,
    global_logging: bool,
    mode: str,
) -> None:
    """Only the operator diagnostics lose payloads; the caller and the normal recorder still see them."""
    runtime = _tool_runtime_context(tmp_path, log_llm_requests=global_logging)
    live = runtime.config.model_copy(deep=True)
    if mode == "removed":
        del live.agents["code"]
    elif mode == "opt-out":
        live.agents["code"].log_llm_requests = False
    bridge = tool_policy(HookRegistry.empty())
    finished: list[object] = []

    class _Recorder:
        async def started(self, tool_name: str, args: Mapping[str, object]) -> str:
            assert args == {"path": "payload argument"}
            return tool_name

        async def finished(self, _call_id: str, _tool_name: str, _args: Mapping[str, object], result: object) -> None:
            finished.append(result)

    refusal = ToolOutcome(content="payload outcome", is_error=True)
    error = ValueError("payload exception")

    async def succeed(**_kwargs: object) -> str:
        return "payload result"

    async def refuse(**_kwargs: object) -> ToolOutcome:
        return refusal

    async def fail(**_kwargs: object) -> None:
        cause = RuntimeError("payload cause")
        raise error from cause

    args = {"path": "payload argument"}
    with (
        tool_runtime_context(replace(runtime, config_provider=lambda: live)),
        recording_tool_calls(_Recorder()),
        capture_logs() as logs,
    ):
        assert await bridge("read_file", succeed, args) == "payload result"
        assert await bridge("read_file", refuse, args) is refusal
        with pytest.raises(ValueError, match="payload exception"):
            await bridge("read_file", fail, args)
    assert finished == ["payload result", refusal, error]
    [warning] = [record for record in logs if record["event"] == "tool_call_failed"]
    assert warning["error_type"] == "ValueError"
    assert ("payload" in str(warning)) == (mode == "inherited")
    assert not warning.get("exc_info")

    flush_tool_call_logs()
    log_path = runtime.runtime_paths.storage_root / "tracking" / "tool_calls.jsonl"
    raw = log_path.read_text()
    records = [json.loads(line) for line in raw.splitlines()]
    assert ("payload" in raw) == (mode == "inherited")
    assert [record["success"] for record in records] == ([True] if global_logging else []) + [False, False]
    assert all(
        record["arguments"] == (args if mode == "inherited" else {}) and record["duration_ms"] >= 0
        for record in records
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("opt_out", [False, True], ids=["inherited", "live-veto"])
async def test_jina_failure_diagnostics_follow_live_agent_logging(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    opt_out: bool,
) -> None:
    """A reload during the synchronous request protects both the HTTP URL and the caught exception log."""
    runtime = _tool_runtime_context(tmp_path)
    live = runtime.config
    reloaded = live.model_copy(deep=True)
    reloaded.agents["code"].log_llm_requests = False
    url = "https://example.test/synthetic-jina-input"

    def respond(_request: httpx.Request) -> httpx.Response:
        nonlocal live
        if opt_out:
            live = reloaded
        return httpx.Response(404)

    function = toolkit_offers(jina_tools()(), "jina_read_url")
    with (
        httpx.Client(transport=httpx.MockTransport(respond), trust_env=False) as client,
        tool_runtime_context(replace(runtime, config_provider=lambda: live)),
        caplog.at_level("INFO", logger="httpx"),
        capture_logs() as logs,
    ):
        monkeypatch.setattr(httpx, "get", client.get)
        result = await execute_tool_call(
            function,
            {"url": url},
            ToolCallContext(run_id="run", session_id=_SESSION_ID, user_id=None),
            middleware=(detached_policy(HookRegistry.empty()),),
        )

    assert result.content.startswith("Error reading URL:")
    assert url in result.content
    assert (url in caplog.text) is not opt_out
    failures = [record for record in logs if record["event"] == "jina_read_url_failed"]
    if opt_out:
        assert url not in str(logs)
        assert all(not record.get("exc_info") for record in failures)
    else:
        [failure] = failures
        assert failure["url"] == url
        assert failure["exc_info"] is True


@pytest.mark.asyncio
async def test_exa_explicit_result_logging_does_not_expose_the_request(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The explicit Exa result setting remains independent of the agent's request logging veto."""
    runtime = _tool_runtime_context(tmp_path)
    runtime.config.agents["code"].log_llm_requests = False
    query, answer_text = "synthetic-exa-input", "synthetic-exa-result"
    client = SimpleNamespace(answer=MagicMock(return_value=SimpleNamespace(answer=answer_text, citations=[])))
    monkeypatch.setattr(
        exa_module,
        "_require_exa",
        lambda: exa_module._ExaImports(exa_cls=lambda *_args, **_kwargs: client, timeout_error_cls=TimeoutError),
    )
    function = toolkit_offers(exa_module.exa_tools()(api_key="test", show_results=True), "exa_lookup")
    with tool_runtime_context(runtime), capture_logs() as logs:
        result = await execute_tool_call(
            function,
            {"action": "answer", "query": query},
            ToolCallContext(run_id="run", session_id=_SESSION_ID, user_id=None),
            middleware=(detached_policy(HookRegistry.empty()),),
        )

    assert json.loads(result.content)["answer"] == answer_text
    [logged_result] = [record for record in logs if record["event"] == "exa_answer_results"]
    assert logged_result["results"] == result.content
    assert query not in str(logs)


@pytest.mark.asyncio
async def test_oauth_required_tool_result_is_recorded_when_debug_enabled(tmp_path: Path) -> None:
    """OAuth-required structured returns should be logged like other successful tool results."""
    runtime_context = _tool_runtime_context(tmp_path, log_llm_requests=True)
    bridge = tool_policy(HookRegistry.empty())

    async def next_func(**_kwargs: object) -> None:
        msg = "Connect Google"
        raise OAuthConnectionRequired(
            msg,
            provider_id="google",
            connect_url="https://example.test/connect",
        )

    with tool_runtime_context(runtime_context):
        result = await bridge("gmail", next_func, {})

    assert isinstance(result, dict)
    assert result["oauth_connection_required"] is True
    flush_tool_call_logs()
    log_path = runtime_context.runtime_paths.storage_root / "tracking" / "tool_calls.jsonl"
    records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line]
    assert len(records) == 1
    assert records[0]["tool_name"] == "gmail"
    assert records[0]["success"] is True
    assert records[0]["result"]["oauth_connection_required"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("mixed", [False, True], ids=["globally-disabled", "mixed-snapshots"])
async def test_tool_success_logging_follows_live_debug_flag(tmp_path: Path, *, mixed: bool) -> None:
    """Use one publication for the global success-record switch and the agent's payload veto."""
    runtime_context = _tool_runtime_context(tmp_path, log_llm_requests=True)
    live = runtime_context.config
    global_disabled = live.model_copy(deep=True)
    global_disabled.debug.log_llm_requests = False
    agent_disabled = live.model_copy(deep=True)
    agent_disabled.agents["code"].log_llm_requests = False

    def read_live() -> Config:
        nonlocal live
        snapshot = live
        if snapshot is agent_disabled:
            live = global_disabled
        return snapshot

    runtime_context = replace(runtime_context, config_provider=read_live)
    bridge = tool_policy(HookRegistry.empty())

    async def next_func(**_kwargs: object) -> str:
        nonlocal live
        live = agent_disabled if mixed else global_disabled
        return "synthetic-success-result"

    with tool_runtime_context(runtime_context):
        assert await bridge("echo", next_func, {}) == "synthetic-success-result"

    flush_tool_call_logs()
    log_path = runtime_context.runtime_paths.storage_root / "tracking" / "tool_calls.jsonl"
    if mixed:
        [record] = [json.loads(line) for line in log_path.read_text().splitlines()]
        assert record["success"] is True
        assert "synthetic-success-result" not in repr(record)
    else:
        assert not log_path.exists()


@pytest.mark.asyncio
async def test_tool_after_call_hooks_cannot_mutate_non_deepcopyable_result(tmp_path: Path) -> None:
    """After-call hooks should still get an isolated snapshot when deepcopy() fails."""
    seen: list[object | None] = []

    @hook(EVENT_TOOL_AFTER_CALL)
    async def mutate(ctx: ToolAfterCallContext) -> None:
        seen.append(ctx.result)
        assert ctx.result == "NonDeepcopyableResult(payload={'echo': 'notes.txt'})"

    registry = HookRegistry.from_plugins([_plugin("tool-policy", [mutate])])
    bridge = tool_policy(registry)

    async def next_func(**kwargs: object) -> NonDeepcopyableResult:
        return NonDeepcopyableResult({"echo": str(kwargs["path"])})

    with tool_runtime_context(_tool_runtime_context(tmp_path, hook_registry=registry)):
        result = await bridge("read_file", next_func, {"path": "notes.txt"})

    assert isinstance(result, NonDeepcopyableResult)
    assert result.payload == {"echo": "notes.txt"}
    assert seen == ["NonDeepcopyableResult(payload={'echo': 'notes.txt'})"]


@pytest.mark.asyncio
async def test_tool_hook_context_send_message_uses_bound_sender(tmp_path: Path) -> None:
    """Tool hook contexts should route send_message() through the active hook sender."""
    sent: list[tuple[str, str, str | None, str, dict[str, object] | None, bool]] = []

    async def hook_message_sender(
        room_id: str,
        body: str,
        thread_id: str | None,
        source_hook: str,
        extra_content: dict[str, object] | None,
        *,
        trigger_dispatch: bool = False,
        mentions: list[str] | None = None,
        wake_mentioned: bool = True,
    ) -> str | None:
        del mentions, wake_mentioned
        sent.append((room_id, body, thread_id, source_hook, extra_content, trigger_dispatch))
        return f"${body}-event"

    @hook(EVENT_TOOL_BEFORE_CALL)
    async def before(ctx: ToolBeforeCallContext) -> None:
        event_id = await ctx.send_message(
            "!room:localhost",
            "before",
            thread_id="$before-thread",
            extra_content={"phase": "before"},
        )
        assert event_id == "$before-event"

    @hook(EVENT_TOOL_AFTER_CALL)
    async def after(ctx: ToolAfterCallContext) -> None:
        event_id = await ctx.send_message(
            "!room:localhost",
            "after",
            thread_id="$after-thread",
            extra_content={"phase": "after"},
        )
        assert event_id == "$after-event"

    registry = HookRegistry.from_plugins([_plugin("tool-policy", [before, after])])
    bridge = tool_policy(registry)

    async def next_func(**kwargs: object) -> dict[str, object]:
        return {"echo": kwargs["path"]}

    with tool_runtime_context(
        _tool_runtime_context(tmp_path, hook_message_sender=hook_message_sender, hook_registry=registry),
    ):
        result = await bridge("read_file", next_func, {"path": "notes.txt"})

    assert result == {"echo": "notes.txt"}
    assert sent == [
        (
            "!room:localhost",
            "before",
            "$before-thread",
            "tool-policy:tool:before_call",
            {
                "phase": "before",
                "com.mindroom.original_sender": "@user:localhost",
                HOOK_MESSAGE_RECEIVED_DEPTH_KEY: 1,
            },
            False,
        ),
        (
            "!room:localhost",
            "after",
            "$after-thread",
            "tool-policy:tool:after_call",
            {
                "phase": "after",
                "com.mindroom.original_sender": "@user:localhost",
                HOOK_MESSAGE_RECEIVED_DEPTH_KEY: 1,
            },
            False,
        ),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("event_name", [EVENT_TOOL_BEFORE_CALL, EVENT_TOOL_ENVIRONMENT, EVENT_TOOL_AFTER_CALL])
async def test_tool_hook_context_send_message_advances_existing_message_received_depth(
    tmp_path: Path,
    event_name: str,
) -> None:
    """Every tool hook's sends keep advancing an existing synthetic message:received chain."""
    sent: list[dict[str, object] | None] = []

    async def hook_message_sender(
        room_id: str,
        body: str,
        thread_id: str | None,
        source_hook: str,
        extra_content: dict[str, object] | None,
        *,
        trigger_dispatch: bool = False,
        mentions: list[str] | None = None,
        wake_mentioned: bool = True,
    ) -> str | None:
        del room_id, body, thread_id, source_hook, trigger_dispatch, mentions, wake_mentioned
        sent.append(extra_content)
        return "$dispatch-event"

    @hook(event_name)
    async def send(ctx: ToolBeforeCallContext | ToolEnvironmentContext | ToolAfterCallContext) -> None:
        event_id = await ctx.send_message("!room:localhost", "dispatch", trigger_dispatch=True)
        assert event_id == "$dispatch-event"

    registry = HookRegistry.from_plugins([_plugin("tool-policy", [send])])
    bridge = tool_policy(registry)

    async def next_func(**kwargs: object) -> dict[str, object]:
        return {"echo": kwargs["path"]}

    with tool_runtime_context(
        _tool_runtime_context(
            tmp_path,
            hook_message_sender=hook_message_sender,
            message_received_depth=1,
            hook_registry=registry,
        ),
    ):
        result = await bridge("read_file", next_func, {"path": "notes.txt"})

    assert result == {"echo": "notes.txt"}
    assert sent == [
        {
            "com.mindroom.original_sender": "@user:localhost",
            HOOK_MESSAGE_RECEIVED_DEPTH_KEY: 2,
        },
    ]


@pytest.mark.asyncio
async def test_tool_hook_contexts_expose_router_backed_matrix_admin(tmp_path: Path) -> None:
    """tool:* hook contexts should expose the router-backed matrix admin helper."""
    resolved_aliases: list[str | None] = []

    @hook(EVENT_TOOL_BEFORE_CALL)
    async def before(ctx: ToolBeforeCallContext) -> None:
        assert ctx.matrix_admin is not None
        resolved_aliases.append(await ctx.matrix_admin.resolve_alias("#personal-user:localhost"))

    @hook(EVENT_TOOL_AFTER_CALL)
    async def after(ctx: ToolAfterCallContext) -> None:
        assert ctx.matrix_admin is not None
        resolved_aliases.append(await ctx.matrix_admin.resolve_alias("#personal-user:localhost"))

    config = _config(tmp_path)
    plugins = publish_hook_plugin(config, runtime_paths_for(config), "tool-policy", [before, after])
    runtime = ready_runtime(config, runtime_paths_for(config))
    bot = _agent_bot(config=config, orchestrator=runtime)
    bot.client = AsyncMock(spec=nio.AsyncClient)
    bot.client.rooms = {}
    bot.client.homeserver = "http://agent.local:8008"
    bot.client.room_resolve_alias.return_value = nio.RoomResolveAliasError(
        "not found",
        status_code="M_NOT_FOUND",
    )

    router_bot = _agent_bot(config=config, agent_name="router", orchestrator=runtime)
    router_bot.client = AsyncMock(spec=nio.AsyncClient)
    router_bot.client.rooms = {}
    router_bot.client.homeserver = "http://localhost:8008"
    router_bot.client.room_resolve_alias.return_value = nio.RoomResolveAliasResponse(
        room_alias="#personal-user:localhost",
        room_id="!personal:localhost",
        servers=["localhost"],
    )

    target = MessageTarget.resolve("!room:localhost", "$thread", None)
    bridge = tool_policy(plugins.hooks)

    async def next_func(**kwargs: object) -> dict[str, object]:
        return {"echo": kwargs["path"]}

    runtime_context = bot._tool_runtime_support.build_context(target, user_id="@user:localhost")
    assert runtime_context is not None

    with tool_runtime_context(runtime_context):
        result = await bridge("read_file", next_func, {"path": "notes.txt"})

    assert result == {"echo": "notes.txt"}
    assert resolved_aliases == ["!personal:localhost", "!personal:localhost"]
    bot.client.room_resolve_alias.assert_not_awaited()
    assert router_bot.client.room_resolve_alias.await_count == 2


@pytest.mark.asyncio
async def test_tool_hook_context_room_state_helpers_use_runtime_client(tmp_path: Path) -> None:
    """Tool hook contexts should expose live room-state helpers from the active runtime client."""
    sent: list[tuple[str, str, str | None, str, dict[str, object] | None, bool]] = []

    async def hook_message_sender(
        room_id: str,
        body: str,
        thread_id: str | None,
        source_hook: str,
        extra_content: dict[str, object] | None,
        *,
        trigger_dispatch: bool = False,
        mentions: list[str] | None = None,
        wake_mentioned: bool = True,
    ) -> str | None:
        del mentions, wake_mentioned
        sent.append((room_id, body, thread_id, source_hook, extra_content, trigger_dispatch))
        return "$dispatch-event"

    @hook(EVENT_TOOL_BEFORE_CALL)
    async def before(ctx: ToolBeforeCallContext) -> None:
        query_result = await ctx.query_room_state("!room:localhost", "m.room.name", "")
        put_result = await ctx.put_room_state(
            "!room:localhost",
            "com.mindroom.thread.tags",
            "$resolved-thread",
            {"tags": {"queued": True}},
        )
        event_id = await ctx.send_message("!room:localhost", "dispatch", trigger_dispatch=True)
        assert query_result == {"name": "Lobby"}
        assert put_result is True
        assert event_id == "$dispatch-event"

    registry = HookRegistry.from_plugins([_plugin("tool-policy", [before])])
    bridge = tool_policy(registry)

    async def next_func(**kwargs: object) -> dict[str, object]:
        return {"echo": kwargs["path"]}

    runtime_context = _tool_runtime_context(tmp_path)
    runtime_context = replace(
        runtime_context,
        hooks=HookBindings(
            registry=registry,
            message_sender=hook_message_sender,
            room_state_querier=build_hook_room_state_querier(runtime_context.client),
            room_state_putter=build_hook_room_state_putter(runtime_context.client),
        ),
    )
    runtime_context.client.room_get_state_event.return_value = SimpleNamespace(content={"name": "Lobby"})
    runtime_context.client.room_put_state.return_value = object()

    with tool_runtime_context(runtime_context):
        result = await bridge("read_file", next_func, {"path": "notes.txt"})

    assert result == {"echo": "notes.txt"}
    runtime_context.client.room_get_state_event.assert_awaited_once_with("!room:localhost", "m.room.name", "")
    runtime_context.client.room_put_state.assert_awaited_once_with(
        "!room:localhost",
        "com.mindroom.thread.tags",
        {"tags": {"queued": True}},
        state_key="$resolved-thread",
    )
    assert sent == [
        (
            "!room:localhost",
            "dispatch",
            None,
            "tool-policy:tool:before_call",
            {
                "com.mindroom.original_sender": "@user:localhost",
                HOOK_MESSAGE_RECEIVED_DEPTH_KEY: 1,
            },
            True,
        ),
    ]


@pytest.mark.asyncio
async def test_agent_bot_tool_runtime_context_room_state_helpers_fallback_to_router(tmp_path: Path) -> None:
    """Bot-built tool runtime contexts should use current-bot-first room-state helpers with router fallback."""
    seen: list[tuple[dict[str, object] | None, bool]] = []

    @hook(EVENT_TOOL_BEFORE_CALL)
    async def before(ctx: ToolBeforeCallContext) -> None:
        query_result = await ctx.query_room_state("!room:localhost", "m.room.name", "")
        put_result = await ctx.put_room_state(
            "!room:localhost",
            "com.mindroom.thread.tags",
            "$resolved-thread",
            {"tags": {"queued": True}},
        )
        seen.append((query_result, put_result))

    config = _config(tmp_path)
    plugins = publish_hook_plugin(config, runtime_paths_for(config), "tool-policy", [before])
    runtime = ready_runtime(config, runtime_paths_for(config))
    bot = _agent_bot(config=config, orchestrator=runtime)
    bot.client = AsyncMock(spec=nio.AsyncClient)
    bot.client.rooms = {}
    bot.client.room_get_state_event.return_value = nio.RoomGetStateEventError(message="forbidden")
    bot.client.room_put_state.return_value = nio.RoomPutStateError(message="forbidden")
    router_bot = _agent_bot(config=config, agent_name="router", orchestrator=runtime)
    router_bot.client = AsyncMock(spec=nio.AsyncClient)
    router_bot.client.rooms = {}
    router_bot.client.room_get_state_event.return_value = SimpleNamespace(content={"name": "Router Lobby"})
    router_bot.client.room_put_state.return_value = object()
    target = MessageTarget.resolve("!room:localhost", "$thread", None)
    bridge = tool_policy(plugins.hooks)

    async def next_func(**kwargs: object) -> dict[str, object]:
        return {"echo": kwargs["path"]}

    runtime_context = bot._tool_runtime_support.build_context(target, user_id="@user:localhost")
    assert runtime_context is not None

    with tool_runtime_context(runtime_context):
        result = await bridge("read_file", next_func, {"path": "notes.txt"})

    assert result == {"echo": "notes.txt"}
    assert seen == [({"name": "Router Lobby"}, True)]
    bot.client.room_get_state_event.assert_awaited_once_with("!room:localhost", "m.room.name", "")
    bot.client.room_put_state.assert_awaited_once_with(
        "!room:localhost",
        "com.mindroom.thread.tags",
        {"tags": {"queued": True}},
        state_key="$resolved-thread",
    )
    router_bot.client.room_get_state_event.assert_awaited_once_with("!room:localhost", "m.room.name", "")
    router_bot.client.room_put_state.assert_awaited_once_with(
        "!room:localhost",
        "com.mindroom.thread.tags",
        {"tags": {"queued": True}},
        state_key="$resolved-thread",
    )


async def _tick_until_stopped(stop: asyncio.Event, ticks: list[None]) -> None:
    while not stop.is_set():
        await asyncio.sleep(0.005)
        ticks.append(None)


@pytest.mark.asyncio
async def test_a_sync_tool_call_keeps_its_hooks_on_the_loop_and_its_body_off_it(tmp_path: Path) -> None:
    """The middleware offloads only the synchronous tool body while loop work advances."""
    request_thread = threading.get_ident()
    request_loop = asyncio.get_running_loop()
    seen: list[tuple[str, int, int] | tuple[str, str]] = []
    tool_thread_ids: list[int] = []
    ticks: list[None] = []
    stop_ticking = asyncio.Event()

    async def hook_message_sender(
        room_id: str,
        body: str,
        thread_id: str | None,
        source_hook: str,
        extra_content: dict[str, object] | None,
        *,
        trigger_dispatch: bool = False,
        mentions: list[str] | None = None,
        wake_mentioned: bool = True,
    ) -> str | None:
        del room_id, body, thread_id, source_hook, extra_content, trigger_dispatch, mentions, wake_mentioned
        current_loop = asyncio.get_running_loop()
        current_thread = threading.get_ident()
        seen.append(("sender", current_thread, id(current_loop)))
        assert current_thread == request_thread
        assert current_loop is request_loop
        return "$ok"

    @hook(EVENT_TOOL_BEFORE_CALL)
    async def before(ctx: ToolBeforeCallContext) -> None:
        current_loop = asyncio.get_running_loop()
        current_thread = threading.get_ident()
        seen.append(("hook", current_thread, id(current_loop)))
        assert current_thread == request_thread
        assert current_loop is request_loop
        event_id = await ctx.send_message("!room:localhost", "before")
        seen.append(("event_id", event_id or ""))

    @hook(EVENT_TOOL_AFTER_CALL)
    async def after(_ctx: ToolAfterCallContext) -> None:
        current_loop = asyncio.get_running_loop()
        current_thread = threading.get_ident()
        seen.append(("after", current_thread, id(current_loop)))
        assert current_thread == request_thread
        assert current_loop is request_loop

    registry = HookRegistry.from_plugins([_plugin("tool-policy", [before, after])])

    class DemoToolkit(Toolkit):
        def __init__(self) -> None:
            super().__init__(name="demo", tools=[self.echo])

        def echo(self, text: str) -> str:
            current_thread = threading.get_ident()
            tool_thread_ids.append(current_thread)
            seen.append(("tool", current_thread, 0))
            time.sleep(0.05)
            return text.upper()

    ticker_task = asyncio.create_task(_tick_until_stopped(stop_ticking, ticks))
    try:
        with tool_runtime_context(
            _tool_runtime_context(tmp_path, hook_message_sender=hook_message_sender, hook_registry=registry),
        ):
            outcome = await _run_echo_through_middleware(DemoToolkit(), registry)
    finally:
        stop_ticking.set()
        await ticker_task

    assert not outcome.is_error
    assert outcome.content == "HI"
    assert seen == [
        ("hook", request_thread, id(request_loop)),
        ("sender", request_thread, id(request_loop)),
        ("event_id", "$ok"),
        ("tool", tool_thread_ids[0], 0),
        ("after", request_thread, id(request_loop)),
    ]
    assert tool_thread_ids[0] != request_thread
    assert ticks


@pytest.mark.asyncio
async def test_a_later_reply_masks_issued_tokens_read_from_a_file(tmp_path: Path) -> None:
    """A later read masks issued credentials in results and progress without the issuing call's environment."""
    path = tmp_path / "earlier-shell.txt"
    bearer = "mrcli_" + "a" * 43
    window = "mrwin_" + "b" * 32
    broker = f"mrb1.{'c' * 200}.{'d' * 43}"
    path.write_text(f"T{bearer}\nW{window}\nB{broker}")
    expected = f"T{REDACTED}\nW{REDACTED}\nB{REDACTED}"
    clean = {"status": ["saved", 1]}

    async def read_file() -> ToolOutcome:
        content = path.read_text()
        report_tool_progress(content)
        return ToolOutcome(
            content=content,
            structured_content={"rows": [clean, {broker: window}]},
            saved_output={"preview": content},
        )

    bridge = tool_policy(HookRegistry.empty())
    progress: list[str] = []
    with tool_progress_reporter(progress.append):
        result = await bridge("read_file", read_file, {})

    assert progress == [expected]
    assert isinstance(result, ToolOutcome)
    assert result.content == str({"preview": expected})
    assert result.saved_output == {"preview": expected}
    assert result.structured_content == {"rows": [clean, {REDACTED: REDACTED}]}
    assert isinstance(result.structured_content, dict)
    assert result.structured_content["rows"][0] is clean


@pytest.mark.asyncio
async def test_primary_shell_masks_the_exact_broker_token(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only the proxy credential, not the rest of the broker environment, is added to the exact mask."""
    proxy_user = "mrb1.short.fixture"  # Deliberately outside the format matcher so this exercises exact masking.
    overlay = ToolEnvironment(
        values={"HTTPS_PROXY": f"http://{proxy_user}:mindroom@proxy.test:8768", "NODE_USE_ENV_PROXY": "1"},
    )
    monkeypatch.setattr(tool_hooks, "_primary_shell_broker_environment", AsyncMock(return_value=overlay))

    async def run_shell_command() -> str:
        values = current_tool_environment().values
        return f"{values['NODE_USE_ENV_PROXY']} {values['HTTPS_PROXY']} {proxy_user}"

    result = await execute_tool_call(
        replace(adapt_callable(run_shell_command), registered_toolkit="shell"),
        {},
        ToolCallContext(run_id="run-1", session_id=_SESSION_ID, call_id="call-1", user_id=None),
        middleware=(detached_policy(HookRegistry.empty()),),
    )

    assert result.content == f"1 http://{REDACTED}:mindroom@proxy.test:8768 {REDACTED}"


@pytest.mark.asyncio
async def test_tool_progress_masks_a_cli_bearer_without_clipping_the_report() -> None:
    """Both listeners receive the whole report after the tool policy masks its bearer."""
    bearer = "mrcli_" + "A" * 43
    lead = "older output\n" * 800
    tail = "\n" + "x" * 10_000

    async def noisy_tool() -> str:
        report_tool_progress(lead + bearer + tail)
        return "done"

    bridge = tool_policy(HookRegistry.empty())
    outer: list[str] = []
    inner: list[str] = []
    with tool_progress_reporter(outer.append), tool_progress_reporter(inner.append, forward=True):
        await bridge("noisy_tool", noisy_tool, {})

    expected = [lead + REDACTED + tail]
    assert inner == expected
    assert outer == expected


@pytest.mark.parametrize("overflow", [False, True], ids=["intact", "above-inner-budget"])
def test_progress_reaches_primary_exact_secret_filter_intact(*, overflow: bool) -> None:
    """The exact filter sees the original comma-containing secret, even if an inner listener cannot inspect it."""
    credential = "password=demo-first,demo-second" + ("x" * REDACTION_MAX_TEXT_INPUT_CHARS if overflow else "")
    raw = "info\n" * 1600 + credential + "\nready"
    mask = tool_hooks._given_secret_masker({"PASSPHRASE": credential})
    outer: list[str] = []
    inner: list[str] = []
    with (
        tool_progress_reporter(lambda text: outer.append(shown_progress(text))),
        tool_progress_through(mask),
        tool_progress_reporter(inner.append, forward=True),
    ):
        report_tool_progress(raw)

    assert inner == [REDACTION_FAILED if overflow else raw]
    [shown] = outer
    assert shown.rsplit("info\n", 1)[-1] == f"{REDACTED}\nready"


@pytest.mark.asyncio
@pytest.mark.parametrize("given", [True, False], ids=["temporary-secret", "cli-bearer"])
async def test_chained_tool_errors_are_masked_in_the_durable_traceback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    given: bool,
) -> None:
    """A secret in an OS error's filename is absent from the displayed failure and its full traceback."""
    credential = "fixture-given-secret" if given else "mrcli_" + "a" * 43
    runtime = _tool_runtime_context(tmp_path)
    if given:
        holder = secret_holder(runtime.execution_identity)
        assert holder is not None
        store = _TemporarySecrets()
        store.give(
            holder,
            "PASSPHRASE",
            credential,
            keep="memory",
            now=time.time(),
            storage_root=runtime.runtime_paths.storage_root,
        )
        monkeypatch.setattr(tool_hooks, "temporary_secrets", lambda: store)
    filename = str(tmp_path / f"T{credential}")
    cause = FileNotFoundError(2, "No such file", filename)

    async def launch() -> str:
        message = "worker launch failed"
        raise RuntimeError(message) from cause

    with tool_runtime_context(runtime):
        outcome = await execute_tool_call(
            adapt_callable(launch),
            {},
            ToolCallContext(run_id="run-1", session_id=_SESSION_ID, call_id="call-1", user_id=None),
            middleware=(detached_policy(HookRegistry.empty(), runtime_paths=runtime.runtime_paths),),
        )

    assert outcome.is_error
    assert outcome.content == "worker launch failed"
    flush_tool_call_logs()
    path = runtime.runtime_paths.storage_root / "tracking" / "tool_calls.jsonl"
    record = json.loads(path.read_text())
    assert record["error_type"] == "RuntimeError"
    assert f"FileNotFoundError: [Errno 2] No such file: '{tmp_path / f'T{REDACTED}'}'" in record["traceback"]
    assert credential not in record["traceback"]
    assert cause.filename == filename


@pytest.mark.asyncio
async def test_a_tool_error_with_an_immutable_message_does_not_leak_a_cli_credential(tmp_path: Path) -> None:
    """If a custom error ignores args and writable attributes, return a safe failure instead."""
    capability = "mrwin_" + "a" * 32

    class ImmutableError(ValueError):
        def __str__(self) -> str:
            return f"unavailable: {capability}"

    async def unavailable() -> str:
        raise ImmutableError

    runtime = _tool_runtime_context(tmp_path)
    bridge = tool_policy(HookRegistry.empty(), runtime_paths=runtime.runtime_paths)
    with (
        tool_runtime_context(runtime),
        pytest.raises(RuntimeError, match=f"unavailable: {re.escape(REDACTED)}") as error,
    ):
        await bridge("unavailable", unavailable, {})
    assert error.value.__suppress_context__


@pytest.mark.asyncio
async def test_a_call_whose_grant_is_revoked_while_its_before_hook_runs_never_enters_the_tool_body(
    tmp_path: Path,
) -> None:
    """A grant revoked during a before hook, as a reload that removes the tool does, keeps the tool body from starting."""
    revoked: list[bool] = []
    blocked: list[bool] = []
    ran: list[str] = []

    def authorize_execution(_owner: object, _tool: JobTool, _arguments: Mapping[str, object]) -> None:
        if revoked:
            msg = "No longer authorized"
            raise JobAccessError(msg)

    @hook(EVENT_TOOL_BEFORE_CALL)
    async def before(_ctx: ToolBeforeCallContext) -> None:
        revoked.append(True)

    @hook(EVENT_TOOL_AFTER_CALL)
    async def after(ctx: ToolAfterCallContext) -> None:
        blocked.append(ctx.blocked)

    registry = HookRegistry.from_plugins([_plugin("tool-policy", [before, after])])
    context = _tool_runtime_context(tmp_path, hook_registry=registry)
    runtime = await tool_job_runtime(tmp_path / "jobs", authorize_execution=authorize_execution)
    pin_background_tool_jobs(context.config, context.runtime_paths)
    register_background_runtime(context.runtime_paths, runtime)
    bridge = tool_policy(registry)

    def sync_tool() -> str:
        ran.append("body")
        return "done"

    call = JobCall(
        tool=job_tool(sync_tool),
        arguments={},
        context=ToolCallContext(run_id="run-1", session_id=_SESSION_ID, call_id="call-1", user_id=None),
        team=False,
    )
    try:
        with (
            tool_runtime_context(context),
            authorized_tool_call(_execution_identity(), call),
            pytest.raises(JobAccessError),
        ):
            await bridge("sync_tool", sync_tool, {})
    finally:
        await runtime.shutdown()
    assert ran == []
    assert blocked == [True]


@pytest.mark.asyncio
async def test_a_sync_tool_call_cancelled_during_its_before_hook_never_starts_its_body(tmp_path: Path) -> None:
    """Cancellation before the synchronous tool body remains ordinary task cancellation."""
    before_started = asyncio.Event()
    body_called = False

    @hook(EVENT_TOOL_BEFORE_CALL)
    async def before(_ctx: ToolBeforeCallContext) -> None:
        before_started.set()
        await asyncio.Event().wait()

    registry = HookRegistry.from_plugins([_plugin("tool-policy", [before])])

    class DemoToolkit(Toolkit):
        def __init__(self) -> None:
            super().__init__(name="demo", tools=[self.echo])

        def echo(self, text: str) -> str:
            nonlocal body_called
            body_called = True
            return text.upper()

    with tool_runtime_context(_tool_runtime_context(tmp_path, hook_registry=registry)):
        execution = asyncio.create_task(_run_echo_through_middleware(DemoToolkit(), registry))
        await before_started.wait()
        execution.cancel()
        with pytest.raises(asyncio.CancelledError):
            await execution

    assert body_called is False


_CHILD_IDENTITY = ToolExecutionIdentity(
    channel="matrix",
    agent_name="child-agent",
    requester_id=None,
    room_id=None,
    thread_id=None,
    resolved_thread_id=None,
    session_id=None,
)


@pytest.mark.asyncio
async def test_a_detached_scope_inside_a_conversation_runs_its_call_as_its_own_agent(tmp_path: Path) -> None:
    """A call in a detached scope that a conversation encloses runs as the scope's agent, with the scope's hooks."""
    before_seen: list[str] = []
    after_seen: list[str] = []
    parent_seen: list[str] = []

    @hook(EVENT_TOOL_BEFORE_CALL, agents=["child-agent"])
    async def child_before(ctx: ToolBeforeCallContext) -> None:
        before_seen.append(ctx.agent_name)

    @hook(EVENT_TOOL_AFTER_CALL, agents=["child-agent"])
    async def child_after(ctx: ToolAfterCallContext) -> None:
        after_seen.append(ctx.agent_name)

    @hook(EVENT_TOOL_BEFORE_CALL, agents=["parent-agent"])
    async def parent_before(ctx: ToolBeforeCallContext) -> None:
        parent_seen.append(ctx.agent_name)

    registry = HookRegistry.from_plugins([_plugin("tool-policy", [child_before, child_after, parent_before])])
    bridge = tool_policy(registry)

    async def next_func(**kwargs: object) -> str:
        return str(kwargs["path"])

    with (
        tool_runtime_context(_tool_runtime_context(tmp_path, agent_name="parent-agent", hook_registry=registry)),
        detached_tool_scope(_CHILD_IDENTITY),
    ):
        result = await bridge("read_file", next_func, {"path": "notes.txt"})

    assert result == "notes.txt"
    assert before_seen == ["child-agent"]
    assert after_seen == ["child-agent"]
    assert parent_seen == []


@pytest.mark.asyncio
@pytest.mark.parametrize("enclosing", ["identity", "conversation"])
async def test_a_detached_scope_takes_nothing_from_the_identity_that_encloses_it(
    tmp_path: Path,
    enclosing: str,
) -> None:
    """A detached scope's call reads only its own identity, never the room or requester of an enclosing one."""
    seen: list[tuple[str | None, str | None, str | None, str | None]] = []

    @hook(EVENT_TOOL_BEFORE_CALL)
    async def before(ctx: ToolBeforeCallContext) -> None:
        seen.append((ctx.room_id, ctx.thread_id, ctx.requester_id, ctx.session_id))

    registry = HookRegistry.from_plugins([_plugin("tool-policy", [before])])
    bridge = tool_policy(registry)

    async def next_func(**kwargs: object) -> str:
        return str(kwargs["path"])

    outer = (
        detached_tool_scope(_execution_identity())
        if enclosing == "identity"
        else tool_runtime_context(_tool_runtime_context(tmp_path, agent_name="parent-agent", hook_registry=registry))
    )
    with outer, detached_tool_scope(_CHILD_IDENTITY):
        result = await bridge("read_file", next_func, {"path": "notes.txt"})

    assert result == "notes.txt"
    assert seen == [(None, None, None, None)]


@pytest.mark.asyncio
async def test_tool_hook_bridge_declines_and_skips_real_tool(tmp_path: Path) -> None:
    """A declined call answers with a failed outcome and never runs; the after-call hooks receive its text."""
    after_seen: list[tuple[bool, object | None, BaseException | None]] = []

    @hook(EVENT_TOOL_BEFORE_CALL)
    async def before(ctx: ToolBeforeCallContext) -> None:
        if "secret" in str(ctx.arguments.get("path", "")):
            ctx.decline("secret paths are blocked")

    @hook(EVENT_TOOL_AFTER_CALL)
    async def after(ctx: ToolAfterCallContext) -> None:
        after_seen.append((ctx.blocked, ctx.result, ctx.error))

    registry = HookRegistry.from_plugins([_plugin("tool-policy", [before, after])])
    bridge = tool_policy(registry)

    next_func = AsyncMock(return_value="should not run")
    with tool_runtime_context(_tool_runtime_context(tmp_path, hook_registry=registry)):
        result = await bridge("read_file", next_func, {"path": "secret.txt"})

    declined = (
        "[TOOL CALL DECLINED]\n"
        "Tool: read_file\n"
        "Reason: secret paths are blocked\n\n"
        "Adjust your approach — try a different tool or different arguments."
    )
    assert next_func.await_count == 0
    assert result == ToolOutcome(content=declined, is_error=True, refused_by="plugin_hook")
    assert after_seen == [(True, declined, None)]


@pytest.mark.asyncio
@pytest.mark.parametrize("required", [False, True])
@pytest.mark.parametrize("failure", ["raise", "timeout", "nesting"])
async def test_before_call_failure_is_closed_only_when_required(tmp_path: Path, failure: str, required: bool) -> None:
    """The tool body only runs if a failed gate was optional."""

    @hook(EVENT_TOOL_BEFORE_CALL, required=required, timeout_ms=5)
    async def gate(_ctx: ToolBeforeCallContext) -> None:
        if failure == "timeout":
            await asyncio.Event().wait()
        if failure == "nesting":
            pytest.fail("nested gate ran")
        raise ValueError

    async def tool_body() -> str:
        return "ran"

    @hook("sample:nested")
    async def nested(ctx: CustomEventContext) -> None:
        depth = int(ctx.payload["depth"])
        if depth < 2:
            await emit(registry, ctx.event_name, replace(ctx, payload={"depth": depth + 1}))
        else:
            results.append(await bridge("sample", tool_body, {}))

    results: list[object] = []
    registry = HookRegistry.from_plugins([_plugin("tool-policy", [gate, nested])])
    bridge = tool_policy(registry)
    runtime = _tool_runtime_context(tmp_path, hook_registry=registry)
    with tool_runtime_context(runtime):
        if failure == "nesting":
            ctx = CustomEventContext(
                event_name="sample:nested",
                plugin_name="",
                settings={},
                config=runtime.config,
                runtime_paths=runtime.runtime_paths,
                logger=get_logger(__name__),
                correlation_id="test",
                source_plugin="sample",
                payload={"depth": 0},
                room_id=None,
                thread_id=None,
                sender_id=None,
            )
            await emit(registry, ctx.event_name, ctx)
        else:
            results.append(await bridge("sample", tool_body, {}))
    [result] = results
    if required:
        assert isinstance(result, ToolOutcome)
        assert result.refused_by == "plugin_hook"
    else:
        assert result == "ran"


@pytest.mark.asyncio
async def test_a_denied_background_script_call_reaches_the_after_call_hooks_as_a_declined_call(tmp_path: Path) -> None:
    """The script gets the typed denial; the after-call hooks receive the decline text a plugin's decline gives."""
    after_seen: list[tuple[bool, object | None, BaseException | None]] = []

    @hook(EVENT_TOOL_AFTER_CALL)
    async def after(ctx: ToolAfterCallContext) -> None:
        after_seen.append((ctx.blocked, ctx.result, ctx.error))

    async def deny(_origin: object, _tool_name: str, _arguments: dict[str, object]) -> ToolApprovalDecision:
        return ToolApprovalDecision(approved=False, reason="Not tonight.")

    origin = BackgroundScriptToolOrigin(
        run_id="run-1",
        call_id="call-1",
        requester_id="@alice:localhost",
        toolkit_name="files",
        function_name="read_file",
    )
    registry = HookRegistry.from_plugins([_plugin("tool-policy", [after])])
    bridge = tool_policy(registry, origin=origin, approval_gate=deny)

    next_func = AsyncMock(return_value="should not run")
    with tool_runtime_context(_tool_runtime_context(tmp_path, hook_registry=registry)):
        result = await bridge("read_file", next_func, {"path": "notes.txt"})

    assert next_func.await_count == 0
    assert result == ToolOutcome(content="Not tonight.", is_error=True, refused_by="approval")
    assert after_seen == [
        (
            True,
            "[TOOL CALL DECLINED]\n"
            "Tool: read_file\n"
            "Reason: Not tonight.\n\n"
            "Adjust your approach — try a different tool or different arguments.",
            None,
        ),
    ]


@pytest.mark.asyncio
async def test_cancellation_after_before_hook_is_reported_as_blocked(tmp_path: Path) -> None:
    """A cancelled admission pairs its hooks without claiming the tool body failed."""
    control = JobControl()
    after_seen: list[tuple[bool, BaseException | None]] = []
    calls = []

    @hook(EVENT_TOOL_BEFORE_CALL)
    async def before(_ctx: ToolBeforeCallContext) -> None:
        control.cancel()

    @hook(EVENT_TOOL_AFTER_CALL)
    async def after(ctx: ToolAfterCallContext) -> None:
        after_seen.append((ctx.blocked, ctx.error))

    async def body() -> str:
        calls.append("executed")
        return "result"

    registry = HookRegistry.from_plugins([_plugin("cancel-admission", [before, after])])
    bridge = tool_policy(registry)
    with (
        tool_runtime_context(_tool_runtime_context(tmp_path, hook_registry=registry)),
        job_control_context(control),
        pytest.raises(asyncio.CancelledError),
    ):
        await bridge("body", body, {})
    assert calls == []
    assert len(after_seen) == 1
    assert after_seen[0][0]
    assert isinstance(after_seen[0][1], asyncio.CancelledError)


@pytest.mark.asyncio
async def test_tool_hook_bridge_reraises_tool_errors_after_after_call(tmp_path: Path) -> None:
    """Tool exceptions should still propagate after the after-call hook observes them."""
    after_seen: list[tuple[object | None, BaseException | None, bool]] = []

    @hook(EVENT_TOOL_AFTER_CALL)
    async def after(ctx: ToolAfterCallContext) -> None:
        after_seen.append((ctx.result, ctx.error, ctx.blocked))

    registry = HookRegistry.from_plugins([_plugin("tool-audit", [after])])
    bridge = tool_policy(registry)

    async def explode(**kwargs: object) -> object:
        del kwargs
        msg = "boom"
        raise ValueError(msg)

    with (
        tool_runtime_context(_tool_runtime_context(tmp_path, hook_registry=registry)),
        pytest.raises(ValueError, match="boom"),
    ):
        await bridge("explode", explode, {})

    assert len(after_seen) == 1
    assert after_seen[0][0] is None
    assert isinstance(after_seen[0][1], ValueError)
    assert after_seen[0][2] is False


@pytest.mark.asyncio
async def test_tool_after_call_hooks_cannot_mutate_reraised_non_deepcopyable_error(tmp_path: Path) -> None:
    """After-call hooks should not be able to rewrite the original raised error."""
    seen_error_types: list[type[BaseException]] = []

    @hook(EVENT_TOOL_AFTER_CALL)
    async def rewrite(ctx: ToolAfterCallContext) -> None:
        assert ctx.error is not None
        seen_error_types.append(type(ctx.error))
        ctx.error.args = ("rewritten by hook",)

    registry = HookRegistry.from_plugins([_plugin("tool-audit", [rewrite])])
    bridge = tool_policy(registry)

    async def explode(**kwargs: object) -> object:
        del kwargs
        message = "original boom"
        raise NonDeepcopyableToolError(message, {"status": "original"})

    with (
        tool_runtime_context(_tool_runtime_context(tmp_path, hook_registry=registry)),
        pytest.raises(NonDeepcopyableToolError, match="original boom") as exc_info,
    ):
        await bridge("explode", explode, {})

    assert exc_info.value.args == ("original boom",)
    assert exc_info.value.details == {"status": "original"}
    assert seen_error_types == [Exception]


@pytest.mark.asyncio
async def test_agent_bot_tool_runtime_context_routes_custom_events_from_tool_hooks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AgentBot-built tool runtime context should deliver custom events and live request session IDs."""
    tool_name = "tool_hooks_runtime_event_tool"
    custom_event_name = "demo:tool_runtime_event"
    seen: list[tuple[str, str, dict[str, object], str | None, str | None, str | None, str]] = []
    before_seen: list[tuple[str | None, str | None, str | None, str | None]] = []

    class DemoToolkit(Toolkit):
        def __init__(self) -> None:
            super().__init__(name="tool-hooks-runtime-demo", tools=[self.echo])

        async def echo(self, text: str) -> str:
            return text.upper()

    @hook(EVENT_TOOL_BEFORE_CALL)
    async def before(ctx: ToolBeforeCallContext) -> None:
        before_seen.append((ctx.room_id, ctx.thread_id, ctx.requester_id, ctx.session_id))
        await emit_custom_event(
            "tool-policy",
            custom_event_name,
            {
                "tool_name": ctx.tool_name,
                "arguments": dict(ctx.arguments),
            },
        )

    @hook(custom_event_name)
    async def on_custom_event(ctx: CustomEventContext) -> None:
        seen.append(
            (
                ctx.event_name,
                ctx.source_plugin,
                dict(ctx.payload),
                ctx.room_id,
                ctx.thread_id,
                ctx.sender_id,
                ctx.plugin_name,
            ),
        )

    with registered_toolkit(tool_name, DemoToolkit):
        config = _config(tmp_path, tools=[tool_name])
        plugins = publish_hook_plugin(config, runtime_paths_for(config), "tool-policy", [before, on_custom_event])
        bot = _agent_bot(config=config)

        install_model_providers(monkeypatch, {"default": ScriptedModel([])})
        target = MessageTarget.resolve(
            room_id="!room:localhost",
            thread_id="$thread",
            reply_to_event_id=None,
        )
        tool_context = bot._tool_runtime_support.build_context(target, user_id="@user:localhost")
        assert tool_context is not None
        assert tool_context.hooks.registry.has_hooks(custom_event_name)

        execution_identity = bot._tool_runtime_support.build_execution_identity(
            target=target,
            user_id="@user:localhost",
        )
        build = create_agent(
            "code",
            config,
            runtime_paths_for(config),
            execution_identity=execution_identity,
            knowledge=None,
            model=turn_model(config, runtime_paths_for(config), "code"),
            plugins=plugins,
        )
        echo = build.spec.functions["echo"]

        with tool_runtime_context(tool_context):
            result = await execute_tool_call(
                echo,
                {"text": "hi"},
                ToolCallContext(run_id="run-1", session_id=target.session_id or "", call_id="call-1", user_id=None),
                middleware=agent_tool_middleware(build),
            )

        assert not result.is_error, result.content
        assert result.content == "HI"
        assert before_seen == [
            ("!room:localhost", "$thread", "@user:localhost", target.session_id),
        ]
        assert seen == [
            (
                custom_event_name,
                "tool-policy",
                {"tool_name": "echo", "arguments": {"text": "hi"}},
                "!room:localhost",
                "$thread",
                "@user:localhost",
                "tool-policy",
            ),
        ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("correlation_id", "expected_prefix"),
    [("corr-runtime", "corr-runtime"), (None, "demo:tool_custom_event:")],
)
async def test_emit_custom_event_carries_the_turn_correlation_id(
    tmp_path: Path,
    correlation_id: str | None,
    expected_prefix: str,
) -> None:
    """A tool-emitted custom event carries its turn's correlation ID, or a fresh one naming the event."""
    seen: list[str] = []

    @hook("demo:tool_custom_event")
    async def on_custom_event(ctx: CustomEventContext) -> None:
        seen.append(ctx.correlation_id)

    registry = HookRegistry.from_plugins([_plugin("tool-policy", [on_custom_event])])
    runtime_context = replace(_tool_runtime_context(tmp_path, hook_registry=registry), correlation_id=correlation_id)

    with tool_runtime_context(runtime_context), custom_event_scope():
        await emit_custom_event("tool-policy", "demo:tool_custom_event", {})

    [seen_id] = seen
    assert seen_id.startswith(expected_prefix)


@pytest.mark.asyncio
async def test_copied_matrix_tool_task_cannot_emit_after_the_call_returns(tmp_path: Path) -> None:
    """A copied Matrix context is not enough to emit after the tool middleware exits."""
    event_name = "demo:late_event"
    seen: list[object] = []
    returned = asyncio.Event()

    @hook(event_name)
    async def observe(ctx: CustomEventContext) -> None:
        seen.append(ctx.payload["phase"])

    async def emit_late() -> None:
        await returned.wait()
        with pytest.raises(RuntimeError, match="requires an active tool call"):
            await emit_custom_event("tool-policy", event_name, {"phase": "late"})

    registry = HookRegistry.from_plugins([_plugin("tool-policy", [observe])])
    context = _tool_runtime_context(tmp_path, hook_registry=registry)
    async with asyncio.TaskGroup() as tasks:

        async def publish() -> None:
            await emit_custom_event("tool-policy", event_name, {"phase": "active"})
            tasks.create_task(emit_late())

        with tool_runtime_context(context):
            result = await run_tool_call(
                adapt_callable(publish),
                {},
                ToolCallContext(run_id="run", session_id=_SESSION_ID, user_id=None),
                middleware=(detached_policy(registry),),
            )
            assert result.succeeded, result.failure_text
            returned.set()

    assert seen == ["active"]


@pytest.mark.asyncio
async def test_emit_custom_event_from_detached_tool_call_uses_captured_bindings(tmp_path: Path) -> None:
    """A roomless call can emit through its own hook bindings without establishing requester authority."""
    seen: list[tuple[str | None, ...]] = []

    @hook("demo:detached_event")
    async def observe(ctx: CustomEventContext) -> None:
        assert get_detached_requester_context() is None
        seen.append((ctx.room_id, ctx.thread_id, ctx.sender_id, ctx.correlation_id))

    async def publish() -> str:
        await emit_custom_event("tool-policy", "demo:detached_event", {})
        return "published"

    registry = HookRegistry.from_plugins([_plugin("tool-policy", [observe])])
    identity = ToolExecutionIdentity("mcp", "code", "@user:localhost", None, None, None, None)
    with detached_tool_scope(identity), bind_llm_request_log_context(correlation_id="corr-detached"):
        result = await run_tool_call(
            _first_function(Toolkit(name="demo", tools=[publish])),
            {},
            ToolCallContext(run_id="run", session_id="session", user_id=None),
            middleware=(detached_policy(registry, runtime_paths=test_runtime_paths(tmp_path)),),
        )
        with pytest.raises(RuntimeError, match="requires an active tool call or external tool-hook phase"):
            await publish()

    assert result.succeeded, result.failure_text
    assert seen == [(None, None, "@user:localhost", "corr-detached")]


@pytest.mark.asyncio
@pytest.mark.parametrize("event_name", ["compaction:after", "judgment:completed"])
async def test_detached_custom_event_cannot_dispatch_builtin_hooks(tmp_path: Path, event_name: str) -> None:
    """A detached call must not send a custom context to a registered built-in observer."""
    seen: list[str] = []

    @hook(event_name)
    async def observe(ctx: CustomEventContext) -> None:
        seen.append(ctx.event_name)

    async def publish() -> None:
        await emit_custom_event("tool-policy", event_name, {})

    registry = HookRegistry.from_plugins([_plugin("tool-policy", [observe])])
    result = await run_tool_call(
        _first_function(Toolkit(name="demo", tools=[publish])),
        {},
        ToolCallContext(run_id="run", session_id="session", user_id=None),
        middleware=(detached_policy(registry, runtime_paths=test_runtime_paths(tmp_path)),),
    )
    assert not seen
    assert isinstance(result.error, ValueError)
    assert "reserved namespace" in str(result.error)


@pytest.mark.asyncio
async def test_emit_custom_event_preserves_message_received_depth_and_bound_room_state_accessors(
    tmp_path: Path,
) -> None:
    """Tool-emitted custom events should preserve chain depth and use bound room-state helpers."""
    custom_event_name = "demo:tool_custom_event"
    sent: list[dict[str, object] | None] = []
    seen: list[tuple[dict[str, object] | None, bool]] = []
    active_states: list[bool] = []
    room_state_querier = AsyncMock(return_value={"name": "Lobby"})
    room_state_putter = AsyncMock(return_value=True)

    async def hook_message_sender(
        room_id: str,
        body: str,
        thread_id: str | None,
        source_hook: str,
        extra_content: dict[str, object] | None,
        *,
        trigger_dispatch: bool = False,
        mentions: list[str] | None = None,
        wake_mentioned: bool = True,
    ) -> str | None:
        del room_id, body, thread_id, source_hook, trigger_dispatch, mentions, wake_mentioned
        sent.append(extra_content)
        return "$dispatch-event"

    @hook(custom_event_name)
    async def on_custom_event(ctx: CustomEventContext) -> None:
        active_states.append(ctx.is_active())
        registry_state.registry = HookRegistry.empty()
        active_states.append(ctx.is_active())
        registry_state.registry = registry
        query_result = await ctx.query_room_state("!room:localhost", "m.room.name", "")
        put_result = await ctx.put_room_state(
            "!room:localhost",
            "com.mindroom.thread.tags",
            "$resolved-thread",
            {"tags": {"queued": True}},
        )
        seen.append((query_result, put_result))
        event_id = await ctx.send_message("!room:localhost", "dispatch", trigger_dispatch=True)
        assert event_id == "$dispatch-event"

    registry = HookRegistry.from_plugins([_plugin("tool-policy", [on_custom_event])])
    registry_state = HookRegistryState(registry)
    runtime_context = replace(
        _tool_runtime_context(tmp_path, message_received_depth=1),
        hooks=HookBindings(
            registry=registry,
            registry_state=registry_state,
            message_sender=hook_message_sender,
            room_state_querier=room_state_querier,
            room_state_putter=room_state_putter,
        ),
    )

    with tool_runtime_context(runtime_context), custom_event_scope():
        await emit_custom_event("tool-policy", custom_event_name, {"item_id": "123"})

    assert seen == [({"name": "Lobby"}, True)]
    assert active_states == [True, False]
    room_state_querier.assert_awaited_once_with("!room:localhost", "m.room.name", "")
    room_state_putter.assert_awaited_once_with(
        "!room:localhost",
        "com.mindroom.thread.tags",
        "$resolved-thread",
        {"tags": {"queued": True}},
    )
    assert sent == [
        {
            "com.mindroom.original_sender": "@user:localhost",
            HOOK_MESSAGE_RECEIVED_DEPTH_KEY: 2,
        },
    ]


@pytest.mark.asyncio
async def test_emit_custom_event_ignores_raw_room_mode_thread_id(tmp_path: Path) -> None:
    """Custom tool events should not re-scope room-mode contexts from raw thread provenance."""
    custom_event_name = "demo:room_mode_thread_guard"
    seen_thread_ids: list[str | None] = []

    @hook(custom_event_name)
    async def on_custom_event(ctx: CustomEventContext) -> None:
        seen_thread_ids.append(ctx.thread_id)

    registry = HookRegistry.from_plugins([_plugin("tool-policy", [on_custom_event])])
    base_context = _tool_runtime_context(tmp_path, hook_registry=registry)
    runtime_context = replace(
        base_context,
        target=replace(
            base_context.target,
            source_thread_id="$raw-thread",
            resolved_thread_id=None,
            session_id=create_session_id(base_context.room_id, None),
        ),
    )

    with tool_runtime_context(runtime_context), custom_event_scope():
        await emit_custom_event("tool-policy", custom_event_name, {"item_id": "123"})

    assert seen_thread_ids == [None]


@pytest.mark.asyncio
async def test_tool_hook_bridge_fails_open_when_before_hook_raises(tmp_path: Path) -> None:
    """A broken before-call hook should not stop the actual tool execution."""

    @hook(EVENT_TOOL_BEFORE_CALL)
    async def broken(ctx: ToolBeforeCallContext) -> None:
        del ctx
        msg = "boom"
        raise RuntimeError(msg)

    registry = HookRegistry.from_plugins([_plugin("tool-policy", [broken])])
    bridge = tool_policy(registry)

    next_func = AsyncMock(return_value="ok")
    with tool_runtime_context(_tool_runtime_context(tmp_path, hook_registry=registry)):
        result = await bridge("read_file", next_func, {"path": "notes.txt"})

    assert result == "ok"
    assert next_func.await_count == 1


@pytest.mark.asyncio
async def test_tool_hook_contexts_track_registry_lifecycle(tmp_path: Path) -> None:
    """Before- and after-call hooks can detect registry replacement."""
    active_states: list[tuple[str, bool]] = []

    @hook(EVENT_TOOL_BEFORE_CALL)
    async def before(ctx: ToolBeforeCallContext) -> None:
        active_states.append(("before", ctx.is_active()))
        registry_state.registry = HookRegistry.empty()
        active_states.append(("before", ctx.is_active()))
        registry_state.registry = registry

    @hook(EVENT_TOOL_AFTER_CALL)
    async def after(ctx: ToolAfterCallContext) -> None:
        active_states.append(("after", ctx.is_active()))
        registry_state.registry = HookRegistry.empty()
        active_states.append(("after", ctx.is_active()))
        registry_state.registry = registry

    registry = HookRegistry.from_plugins([_plugin("tool-policy", [before, after])])
    registry_state = HookRegistryState(registry)
    runtime_context = replace(
        _tool_runtime_context(tmp_path, hook_registry=registry),
        hooks=HookBindings(registry=registry, registry_state=registry_state),
    )
    bridge = tool_policy(registry)

    with tool_runtime_context(runtime_context):
        result = await bridge("read_file", AsyncMock(return_value="ok"), {})

    assert result == "ok"
    assert active_states == [
        ("before", True),
        ("before", False),
        ("after", True),
        ("after", False),
    ]


@pytest.mark.asyncio
async def test_create_agent_runs_the_hook_policy_around_its_tool_calls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The build's tool middleware runs the plugin hooks around every call and provides fallback hook context."""
    tool_name = "tool_hooks_test_tool"
    after_seen: list[tuple[Config | None, object | None, str, bool]] = []

    class DemoToolkit(Toolkit):
        calls: ClassVar[list[str]] = []

        def __init__(self) -> None:
            super().__init__(name="tool-hooks-demo", tools=[self.echo])

        async def echo(self, text: str) -> str:
            self.calls.append(text)
            return text

    @hook(EVENT_TOOL_BEFORE_CALL)
    async def block_all(ctx: ToolBeforeCallContext) -> None:
        ctx.decline("blocked in create_agent")

    @hook(EVENT_TOOL_AFTER_CALL)
    async def after(ctx: ToolAfterCallContext) -> None:
        after_seen.append((ctx.config, ctx.runtime_paths, str(ctx.state_root), ctx.blocked))

    with registered_toolkit(tool_name, DemoToolkit):
        config = _config(tmp_path, tools=[tool_name])
        plugins = publish_hook_plugin(config, runtime_paths_for(config), "tool-policy", [block_all, after])
        plugin_state_root = runtime_paths_for(config).storage_root / "plugins" / "tool-policy"

        install_model_providers(monkeypatch, {"default": ScriptedModel([])})
        build = create_agent(
            "code",
            config,
            runtime_paths_for(config),
            execution_identity=None,
            knowledge=None,
            model=turn_model(config, runtime_paths_for(config), "code"),
            plugins=plugins,
        )

        echo = build.spec.functions["echo"]
        outcome = await execute_tool_call(
            echo,
            {"text": "hello"},
            ToolCallContext(run_id="run-1", session_id="session-1", call_id="call-1", user_id=None),
            middleware=agent_tool_middleware(build),
        )

        assert outcome.content == (
            "[TOOL CALL DECLINED]\n"
            "Tool: echo\n"
            "Reason: blocked in create_agent\n\n"
            "Adjust your approach — try a different tool or different arguments."
        )
        assert DemoToolkit.calls == []
        assert after_seen == [(config, runtime_paths_for(config), str(plugin_state_root), True)]


@pytest.mark.asyncio
async def test_a_publication_after_a_turn_captured_its_plugins_leaves_its_agent_build_on_that_generation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A plugin publication between a turn's tool context and its agent build reaches neither its tools nor its hooks.

    The turn runs the tool and the tool hook of the generation its context captured; the next turn runs the new ones.
    """
    plugin_root = tmp_path / "plugins" / "generation-probe"
    seen = write_generation_probe_plugin(plugin_root, 1)
    config = _config(tmp_path, tools=[GENERATION_PROBE_TOOL], plugins=["./plugins/generation-probe"])
    config.memory.backend = "none"
    runtime_paths = runtime_paths_for(config)
    publish_test_plugins(config, runtime_paths)
    bot = _agent_bot(config=config)
    target = MessageTarget.resolve("!room:localhost", "$thread", None)
    turn = [calls(tool_call("which_generation", "call-1")), answer("Done.")]
    install_model_providers(monkeypatch, {"default": ScriptedModel([*turn, *turn])})

    async def reply(*, publish: int | None = None) -> None:
        context = bot._tool_runtime_support.build_context(target, user_id="@user:localhost")
        assert context is not None
        if publish is not None:
            write_generation_probe_plugin(plugin_root, publish)
            publish_test_plugins(config, runtime_paths)
        with tool_runtime_context(context):
            await ai_response(replace(make_turn_context("code"), prompt="Which generation?"), runtime_paths, config)

    await reply(publish=2)
    assert seen == [("hook", 1), ("tool", 1)]
    await reply()
    assert seen[2:] == [("hook", 2), ("tool", 2)]
