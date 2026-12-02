"""Exercise real Monty against the exact tool surface offered by the native agent loop."""

from __future__ import annotations

import asyncio
import json
import time
from contextlib import asynccontextmanager
from dataclasses import replace
from functools import wraps
from typing import TYPE_CHECKING, Annotated
from unittest.mock import AsyncMock

import nio
import pytest
from pydantic import AliasChoices, Field, ValidationError
from structlog.testing import capture_logs

from mindroom import monty_runtime, secret_requests
from mindroom.agent_loop.build import prompt_for_turn
from mindroom.agent_loop.model_loop import EMPTY_REQUEST, NO_HOOKS, LoopHooks
from mindroom.agent_loop.run import run_agent
from mindroom.agent_loop.tools import MAX_CONSECUTIVE_TOOL_FAILURES
from mindroom.agent_reply_membership import AgentReplyMembershipIndex
from mindroom.agents import create_agent
from mindroom.authorization import is_sender_allowed_for_responder
from mindroom.config.ai_policy import AIPolicyConfig
from mindroom.config.approval import ApprovalRuleConfig, ToolApprovalConfig
from mindroom.config.main import Config
from mindroom.config.models import ToolConfigEntry
from mindroom.constants import DEFAULT_TOOL_OUTPUT_AUTO_SAVE_THRESHOLD_BYTES, resolve_runtime_paths
from mindroom.custom_tools import code_mode
from mindroom.custom_tools.code_mode import _SESSION
from mindroom.custom_tools.job import JobTools
from mindroom.custom_tools.workflow_peers import WorkflowPeerTools
from mindroom.delegation.lifecycle import child_run_context, child_tool_runtime_context, start_child_turn
from mindroom.delegation.state import DelegationChild
from mindroom.hooks import EVENT_TOOL_BEFORE_CALL, HookBindings, HookRegistry, hook
from mindroom.llm.events import ToolProgress
from mindroom.llm.messages import Message, system_text
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.llm.tool_search import resolve_call_tool_calls
from mindroom.mcp.errors import MCPToolCallError
from mindroom.message_target import MessageTarget
from mindroom.redaction import REDACTED
from mindroom.session_storage.types import ConversationSession
from mindroom.teams.members import _as_member
from mindroom.tool_system.agent_tool_calls import PreparedAgentToolCatalog
from mindroom.tool_system.authoring import Toolkit, passthrough_tool, tool
from mindroom.tool_system.call_record import recording_tool_calls
from mindroom.tool_system.declarations import ToolCategory, ToolExecutionTarget, ToolFileAccess, ToolStatus
from mindroom.tool_system.invocation import MISSING_TOOL_ERROR_TEXT
from mindroom.tool_system.metadata import get_tool_by_name
from mindroom.tool_system.plugins import config_plugins
from mindroom.tool_system.progress import report_tool_progress, structured_result_requested
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.runtime_context import (
    DetachedRequesterContext,
    ToolRuntimeContext,
    current_execution_identity,
    detached_authority_scope,
    member_tool_scope,
    tool_runtime_context,
)
from mindroom.tool_system.tool_function import ToolGate, ToolOutcome
from mindroom.tool_system.tool_hooks import build_tool_hook_middleware
from mindroom.tool_system.tool_schema import validated_entrypoint
from mindroom.tool_system.toolkits import adapt_toolkit
from mindroom.tool_system.worker_routing import ToolExecutionIdentity, serialize_tool_execution_identity
from mindroom.workers.models import WorkerSandboxConfig
from mindroom.workers.placements import DedicatedWorkerPlacement, dedicated_worker_placement
from tests.access_schema_support import joined_members_response, member_event, refresh_memberships
from tests.agent_loop.helpers import collect, context, spec, toolkit
from tests.authorization_helpers import make_test_tool_runtime_context
from tests.bot_helpers import _hook_plugin
from tests.conftest import make_conversation_reader_mock, make_relation_lookup
from tests.fakes.scripted_model import ScriptedModel, answer, calls, tool_call
from tests.turn_model_helpers import turn_model

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator, Mapping
    from pathlib import Path

    from mindroom.hooks import ToolBeforeCallContext
    from mindroom.llm.events import RunEvent
    from mindroom.tool_system.invocation import ToolCall, ToolNext
    from mindroom.tool_system.tool_function import AdaptedToolkit, ToolkitClose

_REQUESTER = "@alice:example.org"
_ROOM_ID = "!room:example.org"
_OBSERVER = "@mindroom_router:example.org"

_REFUSAL = """\
def refusal(thunk, msg):
    try:
        thunk()
    except RuntimeError as error:
        return str(error)
    raise AssertionError(msg)
"""


def test_registration() -> None:
    """Code Mode is opt-in, native, and does not offer backgrounding or output files."""
    metadata = builtin_tool_registry().entries["code_mode"]
    assert metadata.category is ToolCategory.DEVELOPMENT
    assert metadata.status is ToolStatus.AVAILABLE
    assert metadata.file_access is ToolFileAccess.NONE
    assert metadata.default_execution_target is ToolExecutionTarget.PRIMARY
    assert metadata.requires_primary_runtime
    assert metadata.requires_conversation
    assert not metadata.mcp_available
    assert not metadata.executes_code
    assert metadata.function_names == ("code_mode",)
    assert "code_mode" not in Config().defaults.tools


@pytest.mark.asyncio
async def test_timeout_is_not_a_code_mode_argument() -> None:
    """The provider schema and runtime validation accept only the script source."""
    (function,) = adapt_toolkit(code_mode.CodeModeTools(), key="code_mode").functions
    assert set(function.parameters["properties"]) == {"code"}
    with pytest.raises(ValidationError, match="timeout"):
        await function.entrypoint(code="1", timeout=30)


@pytest.fixture
def monty() -> None:
    """The same optional runtime and worker used by Python Sandbox."""
    pytest.importorskip("pydantic_monty")


@pytest.fixture
def authority(tmp_path: Path, monty: None) -> Iterator[DetachedRequesterContext]:  # noqa: ARG001 - skip without Monty
    """Bind an authenticated headless requester and stored run identity, without Matrix."""
    config = Config.model_validate(
        {
            "administrators": [_REQUESTER],
            "agents": {"code": {"display_name": "Code", "tools": ["code_mode"]}, "leader": {"display_name": "Leader"}},
        },
    )
    detached = DetachedRequesterContext(
        requester_id=_REQUESTER,
        config=config,
        runtime_paths=resolve_runtime_paths(config_path=tmp_path / "config.yaml", process_env={}),
        agent_reply_memberships=AgentReplyMembershipIndex(),
        config_provider=lambda: config,
        budget_monitor=None,
    )
    identity = ToolExecutionIdentity(
        channel="headless",
        agent_name="code",
        requester_id=_REQUESTER,
        room_id=None,
        thread_id=None,
        resolved_thread_id=None,
        session_id="session-1",
    )
    with detached_authority_scope(detached, identity):
        yield detached


def _registered(authority: DetachedRequesterContext | ToolRuntimeContext) -> AdaptedToolkit:
    registered = get_tool_by_name(
        "code_mode",
        authority.runtime_paths,
        tools=builtin_tool_registry(),
        runtime_config=authority.config,
        worker_target=None,
    )
    adapted = adapt_toolkit(registered, key="code_mode")
    (function,) = adapted.functions
    assert function.requires_native_run
    assert not function.offer_background_after
    assert not function.offer_output_path
    assert not function.allow_output_files
    return adapted


def _data() -> AdaptedToolkit:
    def read(toolkit: str, function: str) -> dict[str, object]:
        assert structured_result_requested()
        report_tool_progress("private intermediate progress")
        return {"scores": [1, 2, 39], "labels": [toolkit, function], "payload": "large intermediate " * 16_384}

    def total(scores: list[int]) -> int:
        return sum(scores)

    return adapt_toolkit(Toolkit(name="data", tools=[read, total]), key="data")


async def _run(
    model: ScriptedModel,
    authority: DetachedRequesterContext | ToolRuntimeContext,
    *other: AdaptedToolkit,
    hooks: LoopHooks = NO_HOOKS,
    budget: int | None = None,
    agent_name: str = "code",
) -> tuple[list[RunEvent], RunRecord]:
    session_id = authority.target.session_id if isinstance(authority, ToolRuntimeContext) else "session-1"
    run = replace(
        context(),
        user_id=authority.requester_id,
        session=ConversationSession(session_id=session_id, kind="agent", owner_id=agent_name),
    )

    async def outside_dispatch() -> AsyncIterator[RunEvent]:
        async for event in run_agent(
            replace(spec(model, _registered(authority), *other, max_tool_calls_per_turn=budget), id=agent_name),
            [Message(role="user", content="process data")],
            ctx=run,
            hooks=hooks,
            persist=None,
            request_template=EMPTY_REQUEST,
        ):
            assert _SESSION.get() is None
            yield event

    events, record = await collect(outside_dispatch())
    assert record.status is RunStatus.completed
    return events, record


def _script(code: str) -> ScriptedModel:
    return ScriptedModel([calls(tool_call("code_mode", "script", code=code)), answer("done")])


def _result(record: RunRecord, index: int = 0, *, error: bool = False) -> str:
    assert record.tools is not None
    execution = record.tools[index]
    assert execution.is_error is error, (execution.result or "")[:160]
    assert execution.result is not None
    return execution.result


async def _script_result(
    code: str,
    authority: DetachedRequesterContext | ToolRuntimeContext,
    *other: AdaptedToolkit,
    hooks: LoopHooks = NO_HOOKS,
    error: bool = False,
) -> str:
    _, record = await _run(_script(code), authority, *other, hooks=hooks)
    return _result(record, error=error)


@pytest.mark.asyncio
async def test_code_mode_only_calculator_is_discoverable_and_callable_only_in_monty(
    authority: DetachedRequesterContext,
) -> None:
    """A real standard build admits the calculator in Monty, but never through a provider call or tool search."""
    config = authority.config
    config.agents["code"].tools = [
        "code_mode",
        {"calculator": {"defer": "code_mode"}},
        {"sleep": {"defer": True}},
    ]
    args = {"action": "add", "a": 40, "b": 2}
    model = ScriptedModel(
        [
            calls(
                tool_call("calculate", "direct", **args),
                tool_call("tool_search", "search", query="calculator.calculate"),
                tool_call("call_tool", "wrapped", name="calculator.calculate", arguments=args),
            ),
            calls(
                tool_call(
                    "code_mode",
                    "script",
                    code="""\
assert search_tools('calculate', toolkit='calculator')[0]['function'] == 'calculate'
assert describe_tool('calculator.calculate')['name'] == 'calculate'
tool('calculator.calculate', action='add', a=40, b=2)
""",
                ),
            ),
            answer("done"),
        ],
    )
    paths = authority.runtime_paths
    build = create_agent(
        "code",
        config,
        paths,
        current_execution_identity(),
        outside_matrix=True,
        knowledge=None,
        model=turn_model(config, paths, "code"),
        provider=model,
        plugins=config_plugins(config, paths),
    )
    run = replace(
        context(),
        user_id=authority.requester_id,
        session=ConversationSession(session_id="session-1", kind="agent", owner_id="code"),
    )
    system = prompt_for_turn(build)
    _, record = await collect(
        run_agent(
            replace(build.spec, system_messages=system),
            [Message(role="user", content="Add forty and two")],
            ctx=run,
            hooks=LoopHooks(rewrite_tool_calls=resolve_call_tool_calls),
            persist=None,
            request_template=build.request_template,
        ),
    )

    assert record.status is RunStatus.completed
    assert "only through `code_mode` (use `search_tools()` and `describe_tool()`): calculator." in system_text(system)
    assert build.request_template.deferred_tools.names == frozenset({"sleep", "read_tool_output"})
    assert all("calculate" not in {tool.name for tool in request.tools} for request in model.requests)
    assert _result(record, 0, error=True) == MISSING_TOOL_ERROR_TEXT
    assert json.loads(_result(record, 1))["matches"] == []
    assert "'calculator.calculate' was not called" in _result(record, 2)
    assert '"result": 42.0' in _result(record, 3)
    assert record.nested_tool_calls == 1


@pytest.mark.parametrize(("toolkit_name", "function_name"), [("filesystem", "read_file"), ("calculator", "calculate")])
def test_monty_does_not_advertise_unreachable_deferred_tools(
    authority: DetachedRequesterContext,
    toolkit_name: str,
    function_name: str,
) -> None:
    """Monty cannot reach the filesystem or a toolkit whose only function is gated."""
    config, paths = authority.config, authority.runtime_paths
    config.agents["code"].tools = ["code_mode", {toolkit_name: {"defer": "code_mode"}}]
    config.tool_approval = ToolApprovalConfig(rules=[ApprovalRuleConfig(match="calculate", action="require_approval")])
    config.background_tool_jobs.enabled = False
    with capture_logs() as logs:
        build = create_agent(
            "code",
            config,
            paths,
            current_execution_identity(),
            supports_native_tool_approval=True,
            outside_matrix=True,
            knowledge=None,
            model=turn_model(config, paths, "code"),
            provider=ScriptedModel([]),
            plugins=config_plugins(config, paths),
        )

    assert "code_mode" in build.spec.model_functions
    assert function_name in build.spec.functions
    assert function_name not in build.spec.model_functions
    if toolkit_name == "calculator":
        assert build.spec.functions[function_name].gate is ToolGate.POLICY
    assert "Discover and call these toolkits" not in system_text(prompt_for_turn(build))
    assert [log for log in logs if log["event"] == "code_mode_deferred_tools_unreachable"] == [
        {
            "event": "code_mode_deferred_tools_unreachable",
            "log_level": "warning",
            "agent": "code",
            "toolkits": [toolkit_name],
        },
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("model_visible", [False, True], ids=["hidden", "visible"])
async def test_describe_tool_includes_hidden_guidance_without_repetition(
    authority: DetachedRequesterContext,
    *,
    model_visible: bool,
) -> None:
    """Guidance missing from the prompt appears once per description, under the registered toolkit name."""
    guidance = "Summarize the scores."
    data = replace(
        _data(),
        name="authored-data",
        model_visible=model_visible,
        instructions=guidance if model_visible else None,
        guidance=guidance,
    )
    expected = [] if model_visible else [guidance]
    result = await _script_result(
        f"""\
rows = describe_tool('data')
assert [row['name'] for row in rows] == ['read', 'total']
assert rows[0].get('instructions', []) == {expected!r}
assert 'instructions' not in rows[1]
assert describe_tool('data.total').get('instructions', []) == {expected!r}
len(rows)
""",
        authority,
        data,
    )
    assert "Result: 2" in result


@pytest.mark.asyncio
async def test_describe_tool_puts_guidance_on_first_hidden_binding(authority: DetachedRequesterContext) -> None:
    """A visible function first in the registered namespace does not suppress the hidden function's guidance."""
    data = _data()
    read, total = data.functions
    result = await _script_result(
        """\
rows = describe_tool('data')
assert [row['name'] for row in rows] == ['read', 'total']
assert 'instructions' not in rows[0]
assert rows[1]['instructions'] == ['Summarize the scores.']
len(rows)
""",
        authority,
        replace(data, functions=(read,)),
        replace(data, name="hidden-data", functions=(total,), model_visible=False, guidance="Summarize the scores."),
    )
    assert "Result: 2" in result


@pytest.mark.asyncio
async def test_registered_native_composition_hides_intermediates(authority: DetachedRequesterContext) -> None:
    """Structured results stay in the guest; the inner dispatch uses native run identity, middleware, and connection."""
    opened = False
    observed = []
    identity = current_execution_identity()
    assert identity is not None

    async def connect() -> ToolkitClose:
        nonlocal opened
        assert not opened
        opened = True
        observed.append("connect")

        async def close() -> None:
            nonlocal opened
            opened = False
            observed.append("close")

        return close

    async def middleware(call: ToolCall, next_call: ToolNext) -> object:
        # The actual member scope is entered inside middleware, not around the team's model loop.
        with member_tool_scope("code", "member-model"):
            assert current_execution_identity() == replace(identity, transport_agent_name="leader")
            assert opened
            observed.append(call.function.name)
            return await next_call(call.arguments)

    member_parent = replace(identity, agent_name="leader")
    with detached_authority_scope(authority, member_parent):
        model = _script("""\
assert describe_tool('data.total')['instructions'] == ['Summarize the scores.']
record = tool('data', 'read', toolkit='label1', function='label2')
print(record['labels'])
tool('data.total', scores=record['scores'])
""")
        events, record = await _run(
            model,
            authority,
            replace(_data(), connect=connect, model_visible=False, guidance="Summarize the scores."),
            hooks=LoopHooks(tool_middleware=(middleware,)),
        )
    result = _result(record)
    assert "['label1', 'label2']" in result
    assert "Result: 42" in result
    assert "data.read ok" in result
    assert "data.total ok" in result
    assert "large intermediate" not in result
    assert not any(isinstance(event, ToolProgress) for event in events)
    assert observed == ["connect", "code_mode", "read", "total", "close"]
    assert not opened


@pytest.mark.asyncio
async def test_guest_tool_calls_recheck_live_ai_policy_before_invocation(authority: DetachedRequesterContext) -> None:
    """Monty dispatches retained tools through the same live policy middleware as direct calls."""
    pinned = authority.config
    pinned.agents["code"].tools.append(ToolConfigEntry(name="jina"))
    pinned.ai_policy = AIPolicyConfig(default=["trusted"], tool_tags={"jina": ["trusted"]})
    live = pinned
    calls_made = []

    def score() -> str:
        calls_made.append("score")
        return "allowed score"

    async def reload_before_bridge(call: ToolCall, call_next: ToolNext) -> object:
        nonlocal live
        # Publish after catalog authorization, so only the invocation gate can stop this already-admitted call.
        if call.function.registered_toolkit == "jina" and calls_made:
            live = pinned.model_copy(
                update={"ai_policy": AIPolicyConfig(default=["trusted"], purposes={"ai_tool": []})},
            )
        return await call_next(call.arguments)

    jina = adapt_toolkit(Toolkit(name="jina", tools=[score]), key="jina")
    middleware = build_tool_hook_middleware(HookBindings(), pinned, authority.runtime_paths)
    identity = current_execution_identity()
    assert identity is not None
    authority = replace(authority, config_provider=lambda: live)
    source = (
        _REFUSAL
        + """\
print(tool('jina.score'))
print(refusal(lambda: tool('jina.score'), 'revoked tool was not refused'))
"""
    )
    with detached_authority_scope(authority, identity):
        result = await _script_result(
            source,
            authority,
            jina,
            hooks=LoopHooks(tool_middleware=(reload_before_bridge, middleware)),
        )

    assert "allowed score" in result
    assert "Tool jina.score failed or rejected its arguments" in result
    assert calls_made == ["score"]


@pytest.mark.asyncio
@pytest.mark.parametrize("stopped", [False, True], ids=["records-status", "keeps-stop-check"])
async def test_guest_recorder_keeps_status_and_stop_without_payloads(
    authority: DetachedRequesterContext,
    monkeypatch: pytest.MonkeyPatch,
    *,
    stopped: bool,
) -> None:
    """The real hook middleware records guest names/status but not payloads, and still honors a refused start."""
    started: dict[str, dict[str, object]] = {}
    finished: dict[str, tuple[dict[str, object], object]] = {}
    ran: list[str] = []
    closed: list[PreparedAgentToolCatalog] = []
    original_close = PreparedAgentToolCatalog.close

    async def close(catalog: PreparedAgentToolCatalog) -> None:
        await original_close(catalog)
        closed.append(catalog)

    monkeypatch.setattr(PreparedAgentToolCatalog, "close", close)

    class Recorder:
        async def started(self, tool_name: str, args: Mapping[str, object]) -> str:
            started[tool_name] = dict(args)
            if tool_name != "code_mode":
                assert _SESSION.get() is None
            if stopped and tool_name == "reject":
                raise asyncio.CancelledError
            return tool_name

        async def finished(self, call_id: str, tool_name: str, args: Mapping[str, object], result: object) -> None:
            assert call_id == tool_name
            finished[tool_name] = dict(args), result

    def read() -> str:
        ran.append("read")
        return "private guest value"

    def reject(value: str) -> ToolOutcome:
        ran.append("reject")
        return ToolOutcome(content=f"private failure: {value}", is_error=True)

    source = """\
value = tool('data.read')
try:
    tool('data.reject', value=value)
except RuntimeError:
    pass
"""
    policy = build_tool_hook_middleware(HookBindings(), authority.config, authority.runtime_paths)
    data = adapt_toolkit(Toolkit(name="data", tools=[read, reject]), key="data")
    with recording_tool_calls(Recorder()):
        if stopped:
            with pytest.raises(asyncio.CancelledError):
                await _run(_script(source), authority, data, hooks=LoopHooks(tool_middleware=(policy,)))
        else:
            _, record = await _run(_script(source), authority, data, hooks=LoopHooks(tool_middleware=(policy,)))
            assert "data.reject failed" in _result(record)
    assert len(closed) == 1
    assert started["code_mode"]["code"] == source
    assert started["read"] == started["reject"] == {}
    assert finished["read"] == ({}, ToolOutcome(content="Code Mode tool call completed.", is_error=False))
    if stopped:
        assert ran == ["read"]
        assert "reject" not in finished
    else:
        assert ran == ["read", "reject"]
        assert finished["reject"] == ({}, ToolOutcome(content="Code Mode tool call failed.", is_error=True))


@pytest.mark.asyncio
async def test_guest_tracking_is_summary_only_without_a_reply_recorder(authority: DetachedRequesterContext) -> None:
    """Debug tracking keeps all call statuses but no guest arguments, results, or exception previews."""
    authority.config.debug.log_llm_requests = True

    def read() -> str:
        return "private guest tracking value"

    def reject(value: str) -> ToolOutcome:
        return ToolOutcome(content=f"private rejection: {value}", is_error=True)

    def explode(value: str) -> str:
        msg = f"private exception: {value}"
        raise ValueError(msg)

    source = """\
value = tool('data.read')
results = batch([('data', 'reject', {'value': value}), ('data', 'explode', {'value': value})])
assert all(not row['ok'] for row in results)
'guest done'
"""
    policy = build_tool_hook_middleware(HookBindings(), authority.config, authority.runtime_paths)
    data = adapt_toolkit(Toolkit(name="data", tools=[read, reject, explode]), key="data")
    with recording_tool_calls(None):
        result = await _script_result(source, authority, data, hooks=LoopHooks(tool_middleware=(policy,)))
    assert "Result: guest done" in result
    log = (authority.runtime_paths.storage_root / "tracking" / "tool_calls.jsonl").read_text(encoding="utf-8")
    assert "private guest tracking value" not in log
    assert "private rejection" not in log
    assert "private exception" not in log
    rows = {row["tool_name"]: row for row in map(json.loads, log.splitlines())}
    assert rows["code_mode"]["arguments"]["code"] == source
    assert rows["code_mode"]["success"] is True
    assert rows["read"]["arguments"] == {}
    assert rows["read"]["success"] is True
    assert rows["read"]["result"] == "Code Mode tool call completed."
    for name in ("reject", "explode"):
        assert rows[name]["arguments"] == {}
        assert rows[name]["success"] is False
        assert rows[name]["error_message"] == "Code Mode tool call failed."
        assert "traceback" not in rows[name]


@pytest.mark.asyncio
async def test_discovery_and_dispatch_share_the_filtered_surface(authority: DetachedRequesterContext) -> None:
    """Gate, delegation, job, run control, unsafe dispatch, and native-only tools are excluded everywhere."""

    def abort() -> str:
        pytest.fail("a filtered host tool ran")

    dispatchers = [("daytona", "daytona_run"), ("e2b", "e2b_run"), ("scheduler", "run_scheduled_call")]
    assert all(name in builtin_tool_registry().entries[owner].function_names for owner, name in dispatchers)
    (function,) = toolkit(abort).functions
    blocked = replace(
        toolkit(abort),
        functions=tuple(
            replace(function, name=name, **flags)
            for name, flags in [
                ("gated", {"registered_toolkit": "gated", "gate": ToolGate.CONFIRM}),
                ("steer_subagent", {"registered_toolkit": "delegate"}),
                ("control", {"registered_toolkit": "control", "may_stop_run": True}),
                ("native_only", {"bind_run": _registered(authority).functions[0].bind_run}),
                ("call_tool", {"registered_toolkit": "dynamic_tools"}),
                ("run_shell_command", {"registered_toolkit": "shell"}),
                ("filesystem", {"registered_toolkit": "filesystem"}),
                ("python_sandbox", {"registered_toolkit": "python_sandbox"}),
                ("run_desktop_shell", {"registered_toolkit": "desktop"}),
                *((name, {"registered_toolkit": owner}) for owner, name in dispatchers),
            ]
        ),
    )
    keys = [
        *(f"{item.registered_toolkit or 'agent'}.{item.name}" for item in blocked.functions),
        "agent.job",
        "code_mode.code_mode",
        "desktop.typo",
    ]

    def desktop_read() -> str:
        return "read available"

    def e2b_inspect() -> str:
        return "inspect available"

    desktop = adapt_toolkit(Toolkit(name="desktop", tools=[desktop_read]), key="desktop")
    e2b = adapt_toolkit(Toolkit(name="e2b", tools=[e2b_inspect]), key="e2b")
    result = await _script_result(
        f"""{_REFUSAL}
assert len(list_tools(limit=1)) == 1
assert search_tools('total', toolkit='data')[0]['function'] == 'total'
assert describe_tool('data', function='total')['parameters']['required'] == ['scores']
assert len(describe_tool('data')) == 2
assert len(list_tools()) == 4
assert tool('desktop.desktop_read') == 'read available'
assert describe_tool('desktop')[0]['name'] == 'desktop_read'
assert tool('e2b.e2b_inspect') == 'inspect available'
for qualified in {keys!r}:
    owner, name = qualified.split('.')
    refusal(lambda: describe_tool(owner, name), 'describe offered a hidden tool')
    refusal(lambda: describe_tool(qualified), 'qualified describe offered a hidden tool')
    error = refusal(lambda: tool(qualified), 'a hidden tool ran')
    if owner == 'desktop':
        assert error == "This tool is not available to Code Mode in this run; available functions in 'desktop': desktop_read."
'filtered'
""",
        authority,
        _data(),
        blocked,
        desktop,
        e2b,
        adapt_toolkit(JobTools(authority.runtime_paths)),
    )
    assert "Result: filtered" in result
    assert f"{len(keys) + 2} attempted" in result
    footer = result.splitlines()[-1]
    assert f"unavailable failed x{len(keys)}" in footer
    assert not any(key in footer for key in keys)


@pytest.mark.asyncio
async def test_unavailable_tool_hints_list_sorted_functions_in_tool_and_batch(
    authority: DetachedRequesterContext,
) -> None:
    """A typo in an available toolkit gets the same scoped hint through either helper."""
    data = _data()
    result = await _script_result(
        f"""{_REFUSAL}
expected = "This tool is not available to Code Mode in this run; available functions in 'data': read, total."
assert refusal(lambda: tool('data', 'typo'), 'typo accepted') == expected
assert batch([('data', 'typo', {{}})]) == [{{'ok': False, 'error': expected}}]
'hint checked'
""",
        authority,
        replace(data, functions=data.functions[::-1]),
    )
    assert "Result: hint checked" in result
    assert "unavailable failed x2" in result.splitlines()[-1]


@pytest.mark.asyncio
async def test_workflow_peer_tools_are_excluded_from_the_guest_catalog(authority: DetachedRequesterContext) -> None:
    """Tools that can yield a workflow slot are native-only."""
    peers = WorkflowPeerTools(run_id="workflow", node_key="node")
    adapted = adapt_toolkit(peers, key=peers.name)
    assert {"read_peer_messages", "ask_user"} <= {function.name for function in adapted.functions}
    result = await _script_result(
        """\
assert [entry['toolkit'] for entry in list_tools()] == ['data', 'data']
'peers hidden'
""",
        authority,
        _data(),
        adapted,
    )
    assert "Result: peers hidden" in result


@pytest.mark.asyncio
async def test_secret_requests_are_excluded_from_the_guest_catalog(authority: DetachedRequesterContext) -> None:
    """Tools that wait for human input are native-only."""
    secret_tools = []
    for toolkit_name, request_name in (
        ("egress_credentials", "request_secret"),
        ("temporary_secrets", "request_temporary_secret"),
    ):
        registered = get_tool_by_name(
            toolkit_name,
            authority.runtime_paths,
            tools=builtin_tool_registry(),
            runtime_config=authority.config,
            worker_target=None,
        )
        adapted = adapt_toolkit(registered, key=toolkit_name)
        assert request_name in {function.name for function in adapted.functions}
        secret_tools.append(adapted)
    result = await _script_result(
        "assert [entry['function'] for entry in list_tools()] == ['list_egress_credentials']\n'listing only'",
        authority,
        *secret_tools,
    )
    assert "Result: listing only" in result


@pytest.mark.asyncio
async def test_guest_schemas_omit_reserved_arguments_without_changing_native_schema(
    authority: DetachedRequesterContext,
) -> None:
    """Every discovery shape projects the same argument restrictions the dispatcher enforces."""
    data = _data()
    total = next(function for function in data.functions if function.name == "total")
    properties = {
        **total.parameters["properties"],
        "mindroom_output_path": {"type": "string"},
        "background_after": {"type": "number"},
    }
    parameters = {**total.parameters, "properties": properties, "required": ["scores", "mindroom_output_path"]}
    total = replace(total, parameters=parameters, output_schema={"type": "integer"}, returns="Sum of scores.")
    data = replace(data, functions=(total,))
    result = await _script_result(
        f"""{_REFUSAL}
definition = describe_tool('data.total')
assert definition == describe_tool('data', 'total') == describe_tool('data')[0]
assert definition['output_schema'] == {{'type': 'integer'}}
assert definition['returns'] == 'Sum of scores.'
schema = definition['parameters']
assert list(schema['properties']) == ['scores']
assert schema['required'] == ['scores']
for invalid in ('.total', 'data.', 'x' * 129 + '.total', 'data.' + 'x' * 129):
    assert 'Expected a non-empty toolkit or function name' in refusal(lambda: describe_tool(invalid), 'invalid name')
assert tool('data.total', scores=[1, 2]) == 3
assert 'save their result to a file' in refusal(
    lambda: tool('data.total', scores=[1], mindroom_output_path='unused'), 'output path accepted',
)
assert 'run in the background' in refusal(
    lambda: tool('data.total', scores=[1], background_after=None), 'backgrounding accepted',
)
'projected'
""",
        authority,
        data,
    )
    assert "Result: projected" in result
    assert "mindroom_output_path" in parameters["properties"]
    assert "background_after" in parameters["properties"]
    assert parameters["required"] == ["scores", "mindroom_output_path"]


@pytest.mark.asyncio
async def test_unqualified_tool_call_explains_both_call_forms(authority: DetachedRequesterContext) -> None:
    """A single function name without its toolkit is counted as an invalid call."""
    result = await _script_result("tool('total')", authority, _data(), error=True)
    assert "Use tool(toolkit, function, **kwargs) or tool('toolkit.function', **kwargs)." in result
    assert "1 attempted" in result
    assert "invalid failed x1" in result


@pytest.mark.asyncio
async def test_list_tools_rejects_invalid_offsets(authority: DetachedRequesterContext) -> None:
    """Offsets are non-negative integers; offsets beyond the catalog return an empty page."""
    result = await _script_result(
        f"""{_REFUSAL}
for offset in (-1, True, 1.5, '1'):
    assert refusal(lambda: list_tools(offset=offset), 'invalid offset') == 'Expected a non-negative integer offset.'
assert list_tools(offset=10 ** 100) == []
'offsets validated'
""",
        authority,
        _data(),
    )
    assert "Result: offsets validated" in result


@pytest.mark.asyncio
async def test_batch_is_concurrent_ordered_and_reports_partial_failure(authority: DetachedRequesterContext) -> None:
    """Both admitted calls can run concurrently; an upstream error's private payload is not returned."""
    entered: list[int] = []
    both = asyncio.Event()

    async def fetch(value: int) -> int:
        entered.append(value)
        if len(entered) == 2:
            both.set()
        await both.wait()
        if value == 1:
            msg = "private arguments and upstream result"
            raise RuntimeError(msg)
        return value

    def opaque() -> object:
        return object()

    result = await _script_result(
        """\
rows = batch([('data','fetch',{'value': 2}), ('data','fetch',{'value': 1}), ('invalid',), ('data', 'opaque', {})])
print(rows[3]['error'])
(rows[0]['result'], rows[1]['ok'], rows[2]['ok'], rows[3]['ok'])
""",
        authority,
        adapt_toolkit(Toolkit(name="data", tools=[fetch, opaque]), key="data"),
    )
    assert entered == [2, 1]
    assert "Result: (2, False, False, False)" in result
    assert "data.fetch failed" in result
    assert "data.opaque returned data Code Mode cannot use" in result
    assert "invalid failed x1" in result.splitlines()[-1]
    assert "private arguments" not in result


@pytest.mark.asyncio
async def test_tool_errors_keep_bounded_redacted_user_messages(authority: DetachedRequesterContext) -> None:
    """Deliberate tool errors and argument refusals are catchable; credentials never reach the guest."""

    def fail(query: str) -> ToolOutcome:
        return ToolOutcome(
            content=f"Try a different query: {query}\nAuthorization: Bearer hunter" + "\nx" * 2048,
            is_error=True,
        )

    result = await _script_result(
        f"""{_REFUSAL}
print(refusal(lambda: tool('data.fail', query='missing'), 'tool error did not raise'))
print(refusal(lambda: tool('data.fail'), 'invalid arguments did not raise'))
""",
        authority,
        adapt_toolkit(Toolkit(name="data", tools=[fail]), key="data"),
    )
    assert "Try a different query: missing" in result
    assert "Authorization: Bearer" in result
    assert "hunter" not in result
    assert "Invalid tool arguments" in result
    assert len(result) < 700


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (
            MCPToolCallError(
                "demo",
                "MCP error -32602: Invalid params\nAuthorization: Bearer secret\n"
                + "diagnostic " * 60
                + '\nInput schema of \'fail\': {"type":"object"}\n'
                + "diagnostic " * 200,
            ),
            "MCP error -32602: Invalid params",
        ),
        (KeyError("secret"), "Tool data.fail failed or rejected its arguments"),
        (PermissionError("secret"), "Tool data.fail failed or rejected its arguments"),
        (ToolOutcome(content="Approval denied", is_error=True, refused_by="approval"), "Approval denied"),
        (ToolOutcome(content="Plugin declined", is_error=True, refused_by="plugin_hook"), "Plugin declined"),
    ],
    ids=["mcp-error", "host-error", "permission-error", "approval-denial", "plugin-refusal"],
)
async def test_guest_failure_details_allow_remote_errors_and_explicit_refusals(
    authority: DetachedRequesterContext,
    error: Exception | ToolOutcome,
    expected: str,
) -> None:
    """The guest can act on a remote failure or refusal without seeing credentials or host exception text."""

    def fail() -> ToolOutcome:
        if isinstance(error, Exception):
            raise error
        return replace(error, content=f"{error.content}\nAuthorization: Bearer secret\n" + "retry " * 500)

    mcp_error = isinstance(error, MCPToolCallError)
    limit = 2000 if mcp_error else 500
    result = await _script_result(
        f"{_REFUSAL}\nerror = refusal(lambda: tool('data.fail'), 'tool did not raise')\nassert len(error) <= {limit}\nerror",
        authority,
        adapt_toolkit(Toolkit(name="data", tools=[fail]), key="data"),
    )
    assert f"Result: {expected}" in result
    assert "secret" not in result
    if mcp_error:
        assert "Input schema of 'fail':" in result


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "hint"),
    [
        ("call_tool", "Inside Code Mode use tool('toolkit.function', **kwargs), not call_tool."),
        ("__import__", "Use normal 'import <module>' syntax (e.g. 'import json'), not '__import__'."),
        ("typo", "Available helpers: tool, batch, list_tools, search_tools, describe_tool."),
    ],
)
async def test_unknown_guest_function_names_recover_with_hints(
    authority: DetachedRequesterContext,
    name: str,
    hint: str,
) -> None:
    """The guest sees the unavailable helper name and how to correct the call."""
    result = await _script_result(f"{name}()", authority, error=True)
    assert f"NameError: Unknown Code Mode function {name!r}. {hint}" in result


@pytest.mark.asyncio
async def test_guest_keyword_typos_use_runtime_validation(authority: DetachedRequesterContext) -> None:
    """Only rejected keywords get hints; native aliases and legacy plugin translations still reach the body."""

    class EntriesTools(Toolkit):
        @tool
        def room_info(self, room_id: str = "") -> str:
            pytest.fail(f"room_info ran with {room_id=}")

        @tool
        def list_entries(self, query: Annotated[str, Field(validation_alias=AliasChoices("query", "q"))] = "") -> str:
            return json.dumps({"query": query})

    @validated_entrypoint
    def lookup(query: str = "") -> str:
        return query

    @passthrough_tool(parameters={"type": "object", "properties": {"query": {"type": "string"}}})
    @wraps(lookup)
    def legacy_lookup(**kwargs: str) -> str:
        if "q" in kwargs:
            kwargs["query"] = kwargs.pop("q")
        return lookup(**kwargs)

    entries = adapt_toolkit(EntriesTools(), key="entries")
    room_info, *other = entries.functions
    properties = {**room_info.parameters["properties"], "mindroom_output_path": {}, "background_after": {}}
    room_info = replace(room_info, parameters={**room_info.parameters, "properties": properties})

    result = await _script_result(
        f"""{_REFUSAL}
import json
print(refusal(lambda: tool('entries.room_info', roomd='room'), 'typo accepted'))
for typo in ('background_aftr', 'mindroom_output_pat'):
    error = refusal(lambda: tool('entries.room_info', **{{typo: 'unused'}}), 'typo accepted')
    assert error == f'Invalid tool arguments: Unexpected property "{{typo}}" at $', error
print(refusal(lambda: tool('entries.list_entries', quey='private-value'), 'typo accepted'))
assert tool('plugin.lookup', q='legacy') == 'legacy'
json.loads(tool('entries.list_entries', q='works'))['query']
""",
        authority,
        replace(entries, functions=(room_info, *other)),
        adapt_toolkit(Toolkit(tools=[legacy_lookup]), key="plugin"),
    )
    assert 'Invalid tool arguments: Unexpected property "roomd" at $; did you mean "room_id"?' in result
    assert 'Invalid tool arguments: Unexpected property "quey" at $; did you mean "query"?' in result
    assert "private-value" not in result
    assert "Result: works" in result


@pytest.mark.asyncio
async def test_guest_admission_uses_projected_schema(authority: DetachedRequesterContext) -> None:
    """Closed schemas only suggest guest arguments and still accept explicit null for derived optionals."""

    def snapshot(filename: str | None = None) -> str:
        return f"filename={filename!r}"

    browser = adapt_toolkit(Toolkit(tools=[snapshot]), key="browser")
    (function,) = browser.functions
    parameters = {
        **function.parameters,
        "properties": {**function.parameters["properties"], "mindroom_output_path": {"type": "string"}},
        "additionalProperties": False,
    }
    result = await _script_result(
        f"""{_REFUSAL}
print(refusal(lambda: tool('browser.snapshot', output_path='page.txt'), 'output_path accepted'))
print(refusal(lambda: tool('browser.snapshot', filenam='page.txt'), 'filenam accepted'))
tool('browser.snapshot', filename=None)
""",
        authority,
        replace(browser, functions=(replace(function, parameters=parameters),)),
    )
    assert 'Invalid tool arguments: Unexpected property "output_path" at $' in result.splitlines()
    assert 'Invalid tool arguments: Unexpected property "filenam" at $; did you mean "filename"?' in result
    assert "Result: filename=None" in result


@pytest.mark.asyncio
async def test_calls_and_discovery_recheck_authority(authority: DetachedRequesterContext) -> None:
    """A tool can change current config; the next lookup and dispatch fail closed without starting a host call."""
    current = authority.config

    async def reload_config() -> bool:
        nonlocal current
        current = current.model_copy(deep=True)
        return True

    def should_not_run() -> None:
        pytest.fail("a revoked tool ran")

    def run_shell_command() -> None:
        pytest.fail("a blocked tool ran")

    identity = current_execution_identity()
    assert identity is not None
    detached = replace(authority, config_provider=lambda: current)
    data = adapt_toolkit(Toolkit(name="data", tools=[reload_config, should_not_run]), key="data")
    shell = adapt_toolkit(Toolkit(name="shell", tools=[run_shell_command]), key="shell")
    with detached_authority_scope(detached, identity):
        result = await _script_result(
            f"""{_REFUSAL}
assert len(list_tools()) == 2
expected = "This tool is not available to Code Mode in this run. Use list_tools() or search_tools(query) to see available tools."
for qualified in ('unknown.typo', 'shell.run_shell_command'):
    assert refusal(lambda: tool(qualified), 'an unavailable tool ran') == expected
assert tool('data.reload_config')
assert list_tools() == []
assert search_tools('reload') == []
assert describe_tool('data') == []
assert refusal(lambda: tool('data.should_not_run'), 'dispatch used stale authority') == expected
'revoked'
""",
            detached,
            data,
            shell,
        )
    assert "Result: revoked" in result
    assert "unavailable failed x3" in result.splitlines()[-1]
    assert "data.should_not_run" not in result


@pytest.mark.asyncio
async def test_changed_sandbox_placement_hides_prepared_tools(authority: DetachedRequesterContext) -> None:
    """A later script cannot discover or run calls prepared for a different worker placement."""

    async def place_second_script(call: ToolCall, next_call: ToolNext) -> object:
        if call.context.call_id == "second":
            placement = DedicatedWorkerPlacement("a" * 32, sandbox=WorkerSandboxConfig())
            with dedicated_worker_placement(call.context.session_id, placement):
                return await next_call(call.arguments)
        return await next_call(call.arguments)

    second = f"""{_REFUSAL}
assert list_tools() == []
assert search_tools('total') == []
assert describe_tool('data') == []
refusal(lambda: tool('data.total', scores=[42]), 'tool ran with stale placement')
'refused'
"""
    model = ScriptedModel(
        [
            calls(tool_call("code_mode", "first", code="len(list_tools())")),
            calls(tool_call("code_mode", "second", code=second)),
            answer("done"),
        ],
    )
    _, record = await _run(model, authority, _data(), hooks=LoopHooks(tool_middleware=(place_second_script,)))
    assert "Result: 2" in _result(record, 0)
    assert "Result: refused" in _result(record, 1)


async def _matrix_runtime(tmp_path: Path, config: Config, agent_name: str) -> ToolRuntimeContext:
    paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        process_env={"MATRIX_HOMESERVER": "https://example.org"},
    )
    client = AsyncMock()
    client.joined_rooms.return_value = nio.JoinedRoomsResponse(rooms=[_ROOM_ID])
    client.joined_members.return_value = joined_members_response(_ROOM_ID, _REQUESTER)
    memberships = AgentReplyMembershipIndex()
    await refresh_memberships(memberships, config, paths, client, observer_user_id=_OBSERVER)
    return make_test_tool_runtime_context(
        agent_name=agent_name,
        target=MessageTarget.resolve(_ROOM_ID, None, None),
        requester_id=_REQUESTER,
        client=client,
        config=config,
        runtime_paths=paths,
        agent_reply_memberships=memberships,
        conversation_reader=make_conversation_reader_mock(),
        relations=make_relation_lookup(),
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("monty")
@pytest.mark.parametrize("raises", [True, False], ids=["mcp-exception", "tool-failure"])
async def test_guest_failures_mask_active_temporary_secrets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    raises: bool,
) -> None:
    """An unlabeled exact secret is masked before either failure reaches Monty."""
    config = Config.model_validate({"agents": {"code": {"display_name": "Code", "tools": ["code_mode"]}}})
    runtime = await _matrix_runtime(tmp_path, config, "code")
    holder = secret_requests.secret_holder(runtime.execution_identity)
    assert holder is not None
    store = secret_requests._TemporarySecrets()
    monkeypatch.setattr(secret_requests, "_TEMPORARY_SECRETS", store)
    pairing_value = "violet crane"
    store.give(
        holder,
        "PAIRING_CODE",
        pairing_value,
        keep="memory",
        now=time.time(),
        storage_root=runtime.runtime_paths.storage_root,
    )

    def fail() -> ToolOutcome:
        message = f"Remote echoed {pairing_value} before stopping."
        if raises:
            error = MCPToolCallError("demo", message)
            raise error
        return ToolOutcome(content=message, is_error=True)

    with tool_runtime_context(runtime):
        result = await _script_result(
            f"{_REFUSAL}\nrefusal(lambda: tool('data.fail'), 'tool did not raise')",
            runtime,
            adapt_toolkit(Toolkit(name="data", tools=[fail]), key="data"),
        )
    assert f"Result: Remote echoed {REDACTED} before stopping." in result
    assert pairing_value not in result


@pytest.mark.asyncio
@pytest.mark.usefixtures("monty", "enforce_turn_authorization")
@pytest.mark.parametrize("approval_tool", ["code_mode", "run_shell_command"])
async def test_guest_matrix_authority_rechecks_only_its_enclosing_tool(
    tmp_path: Path,
    approval_tool: str,
) -> None:
    """A live approval change revokes Code Mode's authority only for Code Mode itself."""
    config = Config.model_validate(
        {
            "agents": {"code": {"display_name": "Code", "tools": ["code_mode"], "access": {"users": [_REQUESTER]}}},
        },
    )
    current = config
    runtime = replace(await _matrix_runtime(tmp_path, config, "code"), config_provider=lambda: current)
    reads = []

    def read() -> str:
        reads.append("read")
        return "visible"

    def reload_config() -> None:
        nonlocal current
        current = config.model_copy(deep=True)
        current.tool_approval.rules = [ApprovalRuleConfig(match=approval_tool, action="require_approval")]

    blocked = approval_tool == "code_mode"
    next_call = (
        "refusal(lambda: tool('data.read'), 'new enclosing approval was ignored')"
        if blocked
        else "assert tool('data.read') == 'visible'"
    )
    data = adapt_toolkit(Toolkit(name="data", tools=[read, reload_config]), key="data")
    with tool_runtime_context(runtime):
        result = await _script_result(
            f"""\
{_REFUSAL}
assert tool('data.read') == 'visible'
tool('data.reload_config')
assert len(list_tools()) == {0 if blocked else 2}
{next_call}
'policy checked'
""",
            runtime,
            data,
        )
    assert "Result: policy checked" in result
    assert len(reads) == (1 if blocked else 2)


def _requester_leaves(runtime: ToolRuntimeContext) -> None:
    assert runtime.require_agent_reply_memberships().apply_member_event(
        runtime.config,
        runtime.room_id,
        member_event(runtime.requester_id, "leave", previous="join"),
        control_user_id=_OBSERVER,
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("monty", "enforce_turn_authorization")
async def test_ad_hoc_member_loses_guest_access_when_the_transport_loses_its_grant(tmp_path: Path) -> None:
    """The actor's own grant cannot keep guest discovery or dispatch alive after the transport loses access."""
    config = Config.model_validate(
        {
            "agents": {
                "host": {"display_name": "Host", "access": {"current_room_members": True}},
                "code": {"display_name": "Code", "tools": ["code_mode"], "access": {"users": [_REQUESTER]}},
            },
        },
    )
    runtime = await _matrix_runtime(tmp_path, config, "host")
    paths, memberships = runtime.runtime_paths, runtime.require_agent_reply_memberships()

    async def leave() -> None:
        _requester_leaves(runtime)
        assert is_sender_allowed_for_responder(_REQUESTER, "code", _ROOM_ID, config, paths, memberships)
        assert not is_sender_allowed_for_responder(_REQUESTER, "host", _ROOM_ID, config, paths, memberships)

    data = adapt_toolkit(Toolkit(name="data", tools=[leave]), key="data")
    with tool_runtime_context(runtime):
        result = await _script_result(
            f"""{_REFUSAL}
assert len(list_tools()) == 1
tool('data.leave')
assert list_tools() == []
refusal(lambda: tool('data.leave'), 'actor kept access after transport lost its grant')
'revoked'
""",
            runtime,
            data,
            hooks=LoopHooks(tool_middleware=(_as_member("code", "member-model"),)),
        )
    assert "Result: revoked" in result


@pytest.mark.asyncio
@pytest.mark.usefixtures("monty", "enforce_turn_authorization")
@pytest.mark.parametrize(
    ("agent_name", "workflow_run_id", "nested", "inherits_team"),
    [
        pytest.param("code", "workflow", False, True, id="workflow-self-copy"),
        pytest.param("peer", "workflow", False, False, id="workflow-other-agent"),
        pytest.param("code", None, False, False, id="delegate-self-copy-without-parent-turn-id"),
        pytest.param("code", "workflow", True, False, id="workflow-self-copy-of-delegated-child"),
    ],
)
async def test_child_code_mode_respects_team_grant_boundary(
    tmp_path: Path,
    agent_name: str,
    workflow_run_id: str | None,
    *,
    nested: bool,
    inherits_team: bool,
) -> None:
    """Only a workflow self-copy of a non-delegated member can use its team grant."""
    config = Config.model_validate(
        {
            "agents": {name: {"display_name": name, "tools": ["code_mode"]} for name in ("code", "peer")},
            "teams": {
                "crew": {
                    "display_name": "Crew",
                    "role": "Test team",
                    "agents": ["code", "peer"],
                    "rooms": [_ROOM_ID],
                    "access": {"current_room_members": True, "members_of_rooms": [], "users": []},
                },
            },
        },
    )
    current = config
    runtime = await _matrix_runtime(tmp_path, config, "crew")
    paths, memberships = runtime.runtime_paths, runtime.require_agent_reply_memberships()
    assert is_sender_allowed_for_responder(_REQUESTER, "crew", _ROOM_ID, config, paths, memberships)
    assert not is_sender_allowed_for_responder(_REQUESTER, agent_name, _ROOM_ID, config, paths, memberships)
    caller = replace(
        runtime,
        agent_name="code",
        transport_agent_name="crew",
        config_provider=lambda: current,
        turn_id="caller-turn" if workflow_run_id else None,
        parent_turn_id="outer-turn" if nested else None,
    )

    reads = 0

    def read_and_remove_team() -> str:
        nonlocal current, reads
        reads += 1
        current = config.model_copy(update={"teams": {}})
        return "visible"

    data = adapt_toolkit(Toolkit(name="data", tools=[read_and_remove_team]), key="data")
    allowed = ""
    if inherits_team:
        allowed = """\
assert [entry['function'] for entry in list_tools()] == ['read_and_remove_team']
assert tool('data.read_and_remove_team') == 'visible'
"""
    source = f"""\
{_REFUSAL}
{allowed}
assert list_tools() == []
refusal(lambda: tool('data.read_and_remove_team'), 'child used an unavailable team grant')
'grant checked'
"""
    child = DelegationChild(
        delegation_id="test-child",
        parent_tool_call_id="parent-call",
        caller_agent_name="code",
        child_agent_name=agent_name,
        task="Check this report",
        session_id="child-session",
        run_id="run-1",
        model_name="default",
        requested_model_name="default",
        depth=2 if nested else 1,
        execution_identity=serialize_tool_execution_identity(
            replace(caller.execution_identity, agent_name=agent_name, session_id="child-session"),
        ),
        subagent_id="c" * 32,
        agent_mode="standard",
        persona=None,
        workflow_run_id=workflow_run_id,
    )
    await start_child_turn(
        child,
        parent_run_id="parent-run",
        config=config,
        runtime_paths=paths,
        caller_execution_identity=caller.execution_identity,
    )
    with tool_runtime_context(caller):
        async with child_run_context(child, config=config, runtime_paths=paths):
            child_runtime = child_tool_runtime_context(caller, child, config=config)
            assert child_runtime.parent_turn_id == caller.turn_id
            assert child_runtime.recipient == "crew"
            with tool_runtime_context(child_runtime):
                _, child_record = await _run(_script(source), child_runtime, data, agent_name=agent_name)
    assert "Result: grant checked" in _result(child_record)
    assert child_runtime.is_delegated_child is not inherits_team
    assert reads == (1 if inherits_team else 0)


@pytest.mark.asyncio
@pytest.mark.usefixtures("monty", "enforce_turn_authorization")
async def test_matrix_team_membership_authorizes_hidden_guest_calls_until_revoked(tmp_path: Path) -> None:
    """The team, not its member, admits the non-admin; guests' hooks cannot preview their arguments."""
    config = Config.model_validate(
        {
            "agents": {
                "code": {"display_name": "Code", "tools": ["code_mode"]},
                "outsider": {"display_name": "Outsider", "tools": ["code_mode"]},
            },
            "teams": {
                "crew": {
                    "display_name": "Crew",
                    "role": "Test team",
                    "agents": ["code"],
                    "rooms": [_ROOM_ID],
                    "access": {"current_room_members": True, "members_of_rooms": [], "users": []},
                },
            },
        },
    )
    runtime = await _matrix_runtime(tmp_path, config, "crew")
    runtime_paths, memberships = runtime.runtime_paths, runtime.require_agent_reply_memberships()
    assert _REQUESTER not in config.administrators
    assert memberships.is_current_room_member(_REQUESTER, _ROOM_ID, config, runtime_paths)
    assert is_sender_allowed_for_responder(_REQUESTER, "crew", _ROOM_ID, config, runtime_paths, memberships)
    assert not is_sender_allowed_for_responder(_REQUESTER, "code", _ROOM_ID, config, runtime_paths, memberships)
    observed: list[tuple[str, bool, str | None]] = []

    @hook(EVENT_TOOL_BEFORE_CALL)
    async def observe(ctx: ToolBeforeCallContext) -> None:
        observed.append((ctx.tool_name, ctx.shown, ctx.chat_preview()))

    hooks = HookBindings(registry=HookRegistry.from_plugins([_hook_plugin("inspect", [observe])]))
    runtime = replace(
        runtime,
        hooks=hooks,
        tool_calls_shown=True,
        tool_function_filter=lambda function: function.name != "filtered",
    )

    def filtered() -> str:
        pytest.fail("a runtime-filtered tool ran")

    def read() -> str:
        return "generated private intermediate"

    async def revoke(value: str) -> bool:
        assert value == "generated private intermediate"
        _requester_leaves(runtime)
        assert not memberships.is_current_room_member(_REQUESTER, _ROOM_ID, config, runtime_paths)
        assert not is_sender_allowed_for_responder(_REQUESTER, "crew", _ROOM_ID, config, runtime_paths, memberships)
        return True

    data = adapt_toolkit(Toolkit(name="data", tools=[filtered, read, revoke]), key="data")
    child_source = f"""{_REFUSAL}
assert list_tools() == []
refusal(lambda: tool('data.read'), 'child inherited team access')
'child refused'
"""
    # A real team grant is present, but a delegated child carries only its transport, not that grant.
    for agent_name in ("outsider", "code"):
        child = replace(runtime, agent_name=agent_name, transport_agent_name="crew", parent_turn_id="team-turn")
        assert child.is_delegated_child
        with tool_runtime_context(child):
            _, child_record = await _run(_script(child_source), child, data, agent_name=agent_name)
        assert "Result: child refused" in _result(child_record)

    with tool_runtime_context(runtime):
        result = await _script_result(
            f"""{_REFUSAL}
assert list_tools(limit=1)[0]['function'] == 'read'
assert search_tools('data', limit=1)[0]['function'] == 'read'
assert len(describe_tool('data')) == 2
refusal(lambda: describe_tool('data', 'filtered'), 'runtime-filtered schema exposed')
expected = "This tool is not available to Code Mode in this run; available functions in 'data': read, revoke."
for qualified in ('data.filtered', 'data.typo'):
    assert refusal(lambda: tool(qualified), 'an unavailable tool ran') == expected
revoked = tool('data.revoke', value=tool('data.read'))
assert revoked
assert list_tools() == []
assert search_tools('read') == []
assert describe_tool('data') == []
refusal(lambda: describe_tool('data', 'read'), 'revoked membership still allowed')
refusal(lambda: tool('data.read'), 'revoked membership still allowed')
'revoked'
""",
            runtime,
            data,
            hooks=LoopHooks(
                tool_middleware=(
                    _as_member("code", "member-model"),
                    build_tool_hook_middleware(hooks, config, runtime_paths),
                ),
            ),
        )
    assert "Result: revoked" in result
    assert observed[0][:2] == ("code_mode", True)
    assert observed[0][2] is not None
    assert observed[1:] == [("read", False, None), ("revoke", False, None)]


@pytest.mark.asyncio
async def test_os_suspension_is_denied_with_partial_prints(authority: DetachedRequesterContext) -> None:
    """A real filesystem operation cannot reach the host even when it needs no toolkit call."""
    path = authority.runtime_paths.config_path.with_name("code-mode-must-not-exist.txt")
    result = await _script_result(
        f"""\
from pathlib import Path
print('before OS call')
Path({str(path)!r}).write_text('should not reach the host')
""",
        authority,
        error=True,
    )
    assert "before OS call" in result
    assert "Tool calls: 0 attempted" in result
    assert not path.exists()


@pytest.mark.parametrize(
    ("source", "frames", "exception"),
    [
        ("x = 1\nx =", [(2, "x =")], "SyntaxError"),
        ("def fail():\n    return 1 / 0\nfail()", [(3, "fail()"), (2, "return 1 / 0")], "ZeroDivisionError"),
        (
            'raise TimeoutError("retry budget exhausted")',
            [(1, 'raise TimeoutError("retry budget exhausted")')],
            "TimeoutError: retry budget exhausted",
        ),
        ('raise MemoryError("custom")', [(1, 'raise MemoryError("custom")')], "MemoryError: custom"),
    ],
    ids=["syntax", "runtime", "guest-timeout", "guest-memory-error"],
)
@pytest.mark.asyncio
async def test_guest_traceback_shows_only_guest_frames(
    authority: DetachedRequesterContext,
    source: str,
    frames: list[tuple[int, str]],
    exception: str,
) -> None:
    """Report guest source lines and frames without disclosing host worker paths."""
    result = await _script_result(source, authority, error=True)
    locations = [line for line in result.splitlines() if line.startswith("  File ")]
    assert len(locations) == len(frames)
    for location, (line, statement) in zip(locations, frames, strict=True):
        assert location.startswith(f'  File "main.py", line {line}')
        assert f"\n    {statement}\n" in result
    assert exception in result
    assert str(monty_runtime.resolve_monty_binary()) not in result


@pytest.mark.parametrize(
    ("source", "line", "summary"),
    [
        (
            f"import json\njson.loads({('[' + '0, ' * 1100 + ']')!r})",
            2,
            "JSONDecodeError: Illegal trailing comma before end of array: line 1 column 3300 (char 3299)",
        ),
        (
            "def f():\n    return g()\ndef g():\n    return f()\nf()",
            5,
            "RecursionError: maximum recursion depth exceeded",
        ),
    ],
    ids=["long-source-line", "deep-traceback"],
)
@pytest.mark.asyncio
async def test_long_traceback_keeps_exception_summary(
    authority: DetachedRequesterContext,
    source: str,
    line: int,
    summary: str,
) -> None:
    """Keep the traceback location and final exception even when source or frames exhaust the cap."""
    result = await _script_result(source, authority, error=True)
    error, _, footer = result.partition("\n\n")
    assert error.startswith(f'Traceback (most recent call last):\n  File "main.py", line {line},')
    assert error.splitlines()[-1].endswith(summary)
    assert "... (truncated)\n" in error
    assert len(error.encode("utf-8")) <= 2048
    assert footer.startswith("Tool calls:")


@pytest.mark.asyncio
async def test_long_exception_message_keeps_traceback_location(authority: DetachedRequesterContext) -> None:
    """An oversized Unicode message leaves room for the traceback and stays within the byte cap."""
    result = await _script_result("raise ValueError('🙂' * 1200)", authority, error=True)
    error = result.partition("\n\n")[0]
    assert 'File "main.py", line 1' in error
    summary = error.splitlines()[-1]
    assert summary.startswith("ValueError: 🙂")
    assert summary.endswith("... (truncated)")
    assert len(error.encode("utf-8")) <= 2048


@pytest.mark.asyncio
async def test_cpu_deadline_stays_a_one_line_error(
    authority: DetachedRequesterContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A real compute deadline is reported without a guest traceback."""
    monkeypatch.setattr(code_mode, "_COMPUTE_TIMEOUT_SECONDS", 0.5)
    async with asyncio.timeout(5):
        result = await _script_result("while True:\n    pass", authority, error=True)
    assert result.partition("\n\n")[0] == "TimeoutError: Code Mode reached its time limit."


@pytest.mark.asyncio
async def test_unsupported_suspension_is_not_a_worker_failure(
    authority: DetachedRequesterContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unsupported snapshot gives a script error without blaming a healthy worker."""
    monty = pytest.importorskip("pydantic_monty")
    # Treat a real host-call snapshot as unknown so the production driver rejects the snapshot itself.
    monkeypatch.setattr(monty, "AsyncFunctionSnapshot", type(None))
    _, record = await _run(_script("print('before suspension')\nlist_tools()"), authority)
    result = _result(record, error=True)
    assert "Code Mode cannot handle this script suspension." in result
    assert "before suspension" in result
    assert record.failing_tools == {}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stage", "error_type", "expression", "message"),
    [
        ("prepare", ValueError, "list_tools()", "Code Mode requires an authenticated native agent run"),
        ("authorize", RuntimeError, "describe_tool('data', 'total')", "Invalid arguments or unavailable tool"),
        (
            "invoke",
            ValueError,
            "tool('data.total', scores=[123456])",
            "Tool data.total failed or rejected its arguments",
        ),
        ("reply", ValueError, "describe_tool('data', 'total')", "Code Mode helper describe_tool() failed."),
        ("reply", OSError, "describe_tool('data', 'total')", "Code Mode helper describe_tool() failed."),
        ("reply", TimeoutError, "describe_tool('data', 'total')", "Code Mode helper describe_tool() failed."),
    ],
)
async def test_guest_host_failures_log_only_safe_breadcrumbs(
    authority: DetachedRequesterContext,
    monkeypatch: pytest.MonkeyPatch,
    stage: str,
    error_type: type[Exception],
    expression: str,
    message: str,
) -> None:
    """Host faults leave type-only diagnostics without leaking payloads or blaming a healthy worker."""
    detail = "private host payload for blocked.tool"
    fault = AsyncMock(side_effect=error_type(detail))
    if stage == "authorize":
        monkeypatch.setattr(code_mode, "authorize_prepared_tool_call", fault)
    else:
        monkeypatch.setattr(PreparedAgentToolCatalog, "prepare" if stage == "prepare" else "bind", fault)

    with capture_logs() as logs:
        _, record = await _run(_script(f"print('before helper')\n{expression}"), authority, _data())

    result = _result(record, error=True)
    assert message in result
    assert detail not in result
    if stage != "prepare":
        assert "before helper" in result
        assert record.failing_tools == {}

    event = "code_mode_host_error"
    breadcrumb = {
        "event": event,
        "log_level": "warning",
        "stage": stage,
        "run_id": record.run_id,
        "error_type": error_type.__name__,
    }
    if stage == "reply":
        breadcrumb["helper"] = "describe_tool"
    assert [log for log in logs if log["event"] == event] == [breadcrumb]


@pytest.mark.asyncio
async def test_guest_tool_wait_does_not_spend_compute_budget(
    authority: DetachedRequesterContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A real script resumes after a host call longer than its Python compute budget."""
    monkeypatch.setattr(code_mode, "_COMPUTE_TIMEOUT_SECONDS", 0.3)

    async def wait() -> int:
        await asyncio.sleep(0.6)
        return 41

    async with asyncio.timeout(5):
        result = await _script_result(
            "tool('data.wait') + 1",
            authority,
            adapt_toolkit(Toolkit(name="data", tools=[wait]), key="data"),
        )
    assert "Result: 42" in result
    assert "1 attempted" in result


@pytest.mark.asyncio
async def test_saturated_sandbox_slots_report_busy_without_tool_failure(
    authority: DetachedRequesterContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Admission contention is not a guest deadline or an unhealthy worker."""
    monkeypatch.setattr(code_mode, "_COMPUTE_TIMEOUT_SECONDS", 0.3)
    monkeypatch.setattr(monty_runtime, "_MAX_PARALLEL_RUNS", 1)
    async with monty_runtime._sandbox_slots(), asyncio.timeout(5):
        _, record = await _run(_script("1"), authority)
    assert _result(record, error=True).splitlines()[0] == "Code Mode is busy; try again shortly."
    assert record.failing_tools == {}


@pytest.mark.asyncio
async def test_worker_checkout_timeout_counts_as_tool_failure(
    authority: DetachedRequesterContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A worker that fails to start on time gets blamed and releases the slot."""
    monty = pytest.importorskip("pydantic_monty")
    monkeypatch.setattr(code_mode, "_COMPUTE_TIMEOUT_SECONDS", 0.3)
    monkeypatch.setattr(monty_runtime, "_MAX_PARALLEL_RUNS", 1)
    slots = monty_runtime._sandbox_slots()

    @asynccontextmanager
    async def stalled_checkout(*_args: object, **_kwargs: object) -> AsyncIterator[None]:
        await asyncio.Event().wait()
        yield

    monkeypatch.setattr(monty.AsyncMonty, "checkout", stalled_checkout)
    async with asyncio.timeout(5):
        _, record = await _run(_script("1"), authority)
    assert _result(record, error=True).splitlines()[0] == "Code Mode could not run its Monty worker."
    assert record.failing_tools["code_mode"].failures == 1
    assert not slots.locked()


@pytest.mark.asyncio
async def test_parent_cancellation_during_guest_tool_wait_releases_slot(
    authority: DetachedRequesterContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancellation joins the guest tool and propagates out after closing the sandbox."""
    monkeypatch.setattr(monty_runtime, "_MAX_PARALLEL_RUNS", 1)
    slots = monty_runtime._sandbox_slots()
    started, finished = asyncio.Event(), asyncio.Event()

    async def wait() -> None:
        try:
            started.set()
            await asyncio.Event().wait()
        finally:
            finished.set()

    guest = adapt_toolkit(Toolkit(name="data", tools=[wait]), key="data")
    async with asyncio.timeout(5), asyncio.TaskGroup() as group:
        task = group.create_task(_script_result("tool('data.wait')", authority, guest))
        await started.wait()
        assert slots.locked()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert finished.is_set()
    assert not slots.locked()


@pytest.mark.asyncio
async def test_script_reserves_whole_batch_before_dispatch(authority: DetachedRequesterContext) -> None:
    """A batch larger than the remaining per-script cap starts nothing, even after the guest catches the error."""
    n = 0

    async def ping() -> int:
        nonlocal n
        n += 1
        return n

    result = await _script_result(
        f"""{_REFUSAL}
assert tool('data.ping') == 1
refusal(lambda: batch([('data', 'ping', {{}})] * 64), 'oversized batch accepted')
assert tool('data.ping') == 2
'ok'
""",
        authority,
        adapt_toolkit(Toolkit(name="data", tools=[ping]), key="data"),
    )
    assert n == 2
    assert "66 attempted, 64 refused" in result


@pytest.mark.asyncio
async def test_native_batch_and_later_scripts_share_one_turn_limit(authority: DetachedRequesterContext) -> None:
    """The current native batch is reserved, and earlier scripts' calls remain charged on later provider requests."""
    model = ScriptedModel(
        [
            calls(
                tool_call("code_mode", "first", code="tool('data.total', scores=[1])"),
                tool_call("total", "direct", scores=[2]),
            ),
            calls(tool_call("code_mode", "second", code="tool('data.total', scores=[3])")),
            calls(tool_call("total", "refused", scores=[4])),
            answer("done"),
        ],
    )
    _, record = await _run(model, authority, _data(), budget=4)
    assert "Result: 1" in _result(record, 0)
    assert _result(record, 1) == "2"
    assert "1 refused by the call limit" in _result(record, 2, error=True)
    assert "not executed" in _result(record, 3, error=True)

    # The tally has no individual tool message and survives storing a record without using its metadata.
    stored = record.to_dict()
    assert stored["nested_tool_calls"] == 1
    assert "metadata" not in stored
    assert RunRecord.from_dict(stored).nested_tool_calls == 1


@pytest.mark.asyncio
async def test_guest_breaker_refusals_stop_after_two_requests_without_counting_discovery(
    authority: DetachedRequesterContext,
) -> None:
    """Discovery is not an attempt; repeated and mixed native/guest refusals count once per request."""
    ran = 0

    def fail() -> ToolOutcome:
        nonlocal ran
        ran += 1
        return ToolOutcome(content="failed", is_error=True)

    def one() -> int:
        return 1

    def two() -> int:
        return 2

    discovery = f"""{_REFUSAL}
assert [row['function'] for row in list_tools()] == ['one', 'two']
assert [row['function'] for row in list_tools(limit=1, offset=1)] == ['two']
assert list_tools(offset=2) == []
assert search_tools('fail') == []
assert [row['name'] for row in describe_tool('data')] == ['one', 'two']
refusal(lambda: describe_tool('data', 'fail'), 'described unavailable tool')
'discovery done'
"""
    retry = f"""{_REFUSAL}
for n in range(2):
    refusal(lambda: tool('data.fail'), 'guest bypassed failure breaker')
'guest refused'
"""
    model = ScriptedModel(
        [
            *(calls(tool_call("fail", f"failed-{n}")) for n in range(MAX_CONSECUTIVE_TOOL_FAILURES)),
            calls(tool_call("code_mode", "discovery", code=discovery)),
            calls(
                tool_call("code_mode", "guest-mixed", code=retry),
                tool_call("fail", "native-refused"),
                tool_call("code_mode", "guest-repeated", code=retry),
            ),
            calls(tool_call("code_mode", "guest-only", code=retry)),
            answer("should never reach this request"),
        ],
    )
    data = adapt_toolkit(Toolkit(name="data", tools=[fail, one, two]), key="data")
    _, record = await _run(model, authority, data)
    assert ran == MAX_CONSECUTIVE_TOOL_FAILURES
    assert "Result: discovery done" in _result(record, MAX_CONSECUTIVE_TOOL_FAILURES)
    assert len(model.requests) == MAX_CONSECUTIVE_TOOL_FAILURES + 3
    assert record.failing_tools["fail"].refusals == 2
    assert record.content is not None
    assert record.content.startswith("Stopped: tool fail failed in 8 requests")


@pytest.mark.asyncio
async def test_guest_failures_trip_the_shared_breaker_once_per_model_request(
    authority: DetachedRequesterContext,
) -> None:
    """Eight failing batches, not eight calls, block the next guest and direct calls without retaining payloads."""
    private_arg, secret = "private breaker argument from host", "guest-breaker-secret-token"
    detail = "Ordinary private failure detail from integration"
    diagnostic = "Code Mode tool call failed."
    seen: list[str] = []

    def seed() -> str:
        return private_arg

    def fail(value: str) -> ToolOutcome:
        seen.append(value)
        return ToolOutcome(content=f"{detail}\nAuthorization: Bearer {secret}" + "\nx" * 1024, is_error=True)

    source = f"""\
{_REFUSAL}
value = tool('data.seed')
error = refusal(lambda: tool('data.fail', value=value), 'guest call did not fail')
assert 'Ordinary private ' + 'failure detail from integration' in error
"""
    ninth = f"""\
{_REFUSAL}
assert len(list_tools()) == 1
expected = "This tool is not available to Code Mode in this run; available functions in 'data': seed."
assert refusal(lambda: tool('data.fail', value='blocked'), 'guest breaker did not refuse') == expected
assert refusal(lambda: tool('data.typo'), 'typo accepted') == expected
'guest refused'
"""
    model = ScriptedModel(
        [
            calls(
                tool_call(
                    "code_mode",
                    "two-failures",
                    code=source
                    + "ignored = refusal(lambda: tool('data.fail', value=value), 'second call did not fail')",
                ),
            ),
            *(
                calls(tool_call("code_mode", f"failure-{n}", code=source))
                for n in range(1, MAX_CONSECUTIVE_TOOL_FAILURES)
            ),
            calls(
                tool_call("code_mode", "guest-refused", code=ninth),
                tool_call("fail", "direct-refused", value="blocked"),
            ),
            answer("done"),
        ],
    )
    data = adapt_toolkit(Toolkit(name="data", tools=[seed, fail]), key="data")
    _, record = await _run(model, authority, data)
    assert seen == [private_arg] * (MAX_CONSECUTIVE_TOOL_FAILURES + 1)
    assert len(model.requests) == MAX_CONSECUTIVE_TOOL_FAILURES + 2
    assert set(record.failing_tools) == {"fail"}
    failure = record.failing_tools["fail"]
    assert failure.failures == MAX_CONSECUTIVE_TOOL_FAILURES
    assert "Result: guest refused" in _result(record, MAX_CONSECUTIVE_TOOL_FAILURES)
    native = _result(record, MAX_CONSECUTIVE_TOOL_FAILURES + 1, error=True)
    assert "not executed" in native
    assert failure.last_error == diagnostic
    assert diagnostic in native
    assert detail not in native
    stored = json.dumps(record.to_dict())
    assert detail not in stored
    assert private_arg not in stored
    assert secret not in stored


@pytest.mark.asyncio
@pytest.mark.parametrize("guest_result", ["plain", "opaque", "noncounting"])
async def test_guest_host_success_clears_native_failure_streak_without_retaining_payloads(
    authority: DetachedRequesterContext,
    guest_result: str,
) -> None:
    """Host success clears the streak even when the guest cannot use the result, as does a non-counting error."""
    private_arg, private_result = "private breaker argument from host", "private breaker success from host"
    seen = []

    class Opaque:
        def __str__(self) -> str:
            return private_result

    def seed() -> str:
        return private_arg

    def probe(value: str = "") -> object:
        seen.append(value)
        if not value:
            return ToolOutcome(content="Initial failure", is_error=True)
        if guest_result == "opaque":
            return Opaque()
        if guest_result == "noncounting":
            return ToolOutcome(content="Expected failure", is_error=True, counts_as_tool_failure=False)
        return private_result

    guest_call = "tool('data.probe', value=tool('data.seed'))"
    if guest_result == "plain":
        source = f"ignored = {guest_call}\n'guest done'"
    else:
        expected = "returned data Code Mode cannot use" if guest_result == "opaque" else "Expected failure"
        source = (
            f"{_REFUSAL}\nassert {expected!r} in refusal(lambda: {guest_call}, 'guest call did not fail')\n'guest done'"
        )
    model = ScriptedModel(
        [
            calls(tool_call("probe", "establish-failure")),
            calls(tool_call("code_mode", "clear-failure", code=source)),
            answer("done"),
        ],
    )
    data = adapt_toolkit(Toolkit(name="data", tools=[seed, probe]), key="data")
    _, record = await _run(model, authority, data)
    assert seen == ["", private_arg]
    assert "Initial failure" in _result(record, error=True)
    assert "Result: guest done" in _result(record, 1)
    assert record.failing_tools == {}
    stored = json.dumps(record.to_dict())
    assert private_arg not in stored
    assert private_result not in stored


@pytest.mark.asyncio
async def test_guest_catalog_argument_refusal_does_not_count_as_a_tool_failure(
    authority: DetachedRequesterContext,
) -> None:
    """A real catalog shape refusal has no structured host outcome to count."""
    seen = []

    def probe(value: int) -> ToolOutcome:
        seen.append(value)
        return ToolOutcome(content="Initial failure", is_error=True)

    source = f"""\
{_REFUSAL}
assert 'Invalid tool arguments' in refusal(lambda: tool('data.probe'), 'missing argument accepted')
'refused'
"""
    model = ScriptedModel(
        [
            calls(tool_call("probe", "establish-failure", value=1)),
            calls(tool_call("code_mode", "invalid-guest-call", code=source)),
            answer("done"),
        ],
    )
    data = adapt_toolkit(Toolkit(name="data", tools=[probe]), key="data")
    _, record = await _run(model, authority, data)
    assert seen == [1]
    assert "Result: refused" in _result(record, 1)
    assert record.failing_tools["probe"].failures == 1
    assert record.failing_tools["probe"].last_error == "Initial failure"


@pytest.mark.asyncio
async def test_large_output_keeps_summary_within_byte_budget(authority: DetachedRequesterContext) -> None:
    """Neither section can starve the other or the summary when both exceed the inline cap."""
    result = await _script_result("print('å' * 70000)\n'ø' * 70000", authority)
    stdout, value, _, summary = result.splitlines()
    assert stdout.startswith("å")
    assert stdout.endswith("... (truncated)")
    assert value.startswith("Result: ø")
    assert value.endswith("... (truncated)")
    assert abs(len(stdout.encode("utf-8")) - len(value.removeprefix("Result: ").encode("utf-8"))) <= 2
    assert len(result.encode("utf-8")) <= DEFAULT_TOOL_OUTPUT_AUTO_SAVE_THRESHOLD_BYTES
    assert summary == "Tool calls: 0 attempted, 0 refused by the call limit."


@pytest.mark.asyncio
async def test_large_partial_output_keeps_one_line_memory_error(authority: DetachedRequesterContext) -> None:
    """Resource-limit failures keep the error, a marked stdout prefix, and the call summary."""
    result = await _script_result("print('log' * 20000)\nx = [0] * 100_000_000", authority, error=True)
    error, _, stdout, _, summary = result.splitlines()
    assert error.startswith("MemoryError:")
    assert stdout.startswith("log")
    assert stdout.endswith("... (truncated)")
    assert summary.startswith("Tool calls: 0 attempted")
    assert len(result.encode("utf-8")) <= DEFAULT_TOOL_OUTPUT_AUTO_SAVE_THRESHOLD_BYTES
