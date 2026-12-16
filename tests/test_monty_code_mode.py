"""Exercise real Monty against the exact tool surface offered by the native agent loop."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import signal
import time
from contextlib import asynccontextmanager
from copy import deepcopy
from dataclasses import replace
from functools import partial, wraps
from typing import TYPE_CHECKING, Annotated
from unittest.mock import AsyncMock, Mock

import nio
import pytest
from pydantic import AliasChoices, Field, ValidationError
from structlog.testing import capture_logs

from mindroom import monty_runtime, secret_requests
from mindroom.agent_loop.build import prompt_for_turn
from mindroom.agent_loop.model_loop import EMPTY_REQUEST, NO_HOOKS, LoopHooks
from mindroom.agent_loop.run import resume_agent, run_agent
from mindroom.agent_loop.tools import MAX_CONSECUTIVE_TOOL_FAILURES
from mindroom.agent_reply_membership import AgentReplyMembershipIndex
from mindroom.agents import create_agent
from mindroom.authorization import is_sender_allowed_for_responder
from mindroom.config.ai_policy import AIPolicyConfig
from mindroom.config.approval import ApprovalRuleConfig, ToolApprovalConfig
from mindroom.config.main import Config
from mindroom.config.models import ToolConfigEntry
from mindroom.config.triggers import GitHubEventSourceConfig
from mindroom.constants import DEFAULT_TOOL_OUTPUT_AUTO_SAVE_THRESHOLD_BYTES, resolve_runtime_paths
from mindroom.custom_tools import code_mode
from mindroom.custom_tools.browser import BrowserTools
from mindroom.custom_tools.code_mode import _SESSION, CodeModeTools
from mindroom.custom_tools.job import JobTools
from mindroom.custom_tools.triggers import TriggersTools
from mindroom.custom_tools.workflow_peers import WorkflowPeerTools
from mindroom.delegation.lifecycle import child_run_context, child_tool_runtime_context, start_child_turn
from mindroom.delegation.state import DelegationChild, SubagentPersona
from mindroom.desktop.client import DesktopRequestError
from mindroom.desktop.protocol import DesktopResponse
from mindroom.event_journal.approval_calls import ApprovalCall, approval_arguments_digest
from mindroom.history.request_messages import build_resume_request
from mindroom.history.tool_output_lookup import bind_tool_output_reader
from mindroom.hooks.context import HookBindings
from mindroom.hooks.decorators import hook
from mindroom.hooks.registry import HookRegistry
from mindroom.hooks.types import EVENT_TOOL_BEFORE_CALL, EVENT_TOOL_RESULT_TRANSFORM
from mindroom.llm.events import ToolProgress
from mindroom.llm.media import VIEWED_IMAGE_ID_PREFIX, Audio, File, Image, Video
from mindroom.llm.messages import Message, system_text
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.llm.tool_search import resolve_call_tool_calls
from mindroom.mcp.errors import MCPToolCallError
from mindroom.mcp.manager import MCPServerManager
from mindroom.mcp.toolkit import MindRoomMCPToolkit
from mindroom.mcp.types import MCPDiscoveredTool, MCPServerCatalog
from mindroom.message_target import MessageTarget
from mindroom.owner_run_options import OwnerRun, OwnerRunOption, resolve_owner_run
from mindroom.redaction import REDACTED
from mindroom.server_fetch_url import ServerFetchUrlError
from mindroom.session_storage.types import ConversationSession
from mindroom.shared_directories.store import (
    add_shared_directory_member,
    create_shared_directory,
    shared_directory_relative_path,
)
from mindroom.teams.members import _as_member
from mindroom.tool_system import sandbox_proxy
from mindroom.tool_system.agent_tool_calls import PreparedAgentToolCatalog
from mindroom.tool_system.authoring import Toolkit, passthrough_tool, tool
from mindroom.tool_system.call_record import recording_tool_calls
from mindroom.tool_system.declarations import ToolCategory, ToolExecutionTarget, ToolFileAccess, ToolStatus
from mindroom.tool_system.invocation import MISSING_TOOL_ERROR_TEXT
from mindroom.tool_system.media_transport import MAX_MEDIA_BYTES
from mindroom.tool_system.metadata import get_tool_by_name
from mindroom.tool_system.output_files import ToolOutputFilePolicy, with_output_files
from mindroom.tool_system.owner_tools import tool_output_offer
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
from mindroom.tool_system.tool_function import ToolGate, ToolOutcome, ToolValue
from mindroom.tool_system.tool_hooks import build_tool_hook_middleware
from mindroom.tool_system.tool_schema import validated_entrypoint
from mindroom.tool_system.toolkits import adapt_toolkit
from mindroom.tool_system.worker_routing import (
    ToolExecutionIdentity,
    agent_workspace_root_path,
    serialize_tool_execution_identity,
)
from mindroom.workers.models import WorkerSandboxConfig
from mindroom.workers.placements import DedicatedWorkerPlacement, dedicated_worker_placement
from tests.access_schema_support import joined_members_response, member_event, refresh_memberships
from tests.agent_loop.helpers import collect, context, gated, spec, toolkit
from tests.authorization_helpers import make_test_tool_runtime_context
from tests.bot_helpers import _hook_plugin
from tests.fakes.scripted_model import Await, ScriptedModel, answer, calls, tool_call
from tests.identity_helpers import persist_entity_accounts
from tests.runtime_fixture_helpers import flush_tool_call_logs, make_conversation_reader_mock, make_relation_lookup
from tests.turn_model_helpers import turn_model

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping
    from pathlib import Path
    from typing import Literal

    import pydantic_monty

    from mindroom.agent_loop.build import AgentBuild
    from mindroom.agent_loop.model_loop import LoopState
    from mindroom.agent_loop.tools import ToolBatch
    from mindroom.hooks.context import ToolBeforeCallContext, ToolResultTransformContext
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
    """The provider schema and runtime validation reject timeout and expose only code and reset_state."""
    (function,) = adapt_toolkit(code_mode.CodeModeTools(), key="code_mode").functions
    assert set(function.parameters["properties"]) == {"code", "reset_state"}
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
    build: AgentBuild | None = None,
) -> tuple[list[RunEvent], RunRecord]:
    session_id = authority.target.session_id if isinstance(authority, ToolRuntimeContext) else "session-1"
    run = replace(
        context(),
        user_id=authority.requester_id,
        session=ConversationSession(session_id=session_id, kind="agent", owner_id=agent_name),
    )
    agent = (
        replace(build.spec, system_messages=prompt_for_turn(build))
        if build is not None
        else replace(spec(model, _registered(authority), *other, max_tool_calls_per_turn=budget), id=agent_name)
    )

    async def outside_dispatch() -> AsyncIterator[RunEvent]:
        async for event in run_agent(
            agent,
            [Message(role="user", content="process data")],
            ctx=run,
            hooks=hooks,
            persist=None,
            request_template=build.request_template if build is not None else EMPTY_REQUEST,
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


async def _run_configured(
    model: ScriptedModel,
    authority: DetachedRequesterContext | ToolRuntimeContext,
) -> tuple[AgentBuild, RunRecord]:
    config, paths = authority.config, authority.runtime_paths
    build = create_agent(
        "code",
        config,
        paths,
        current_execution_identity(),
        supports_native_tool_approval=True,
        knowledge=None,
        model=turn_model(config, paths, "code"),
        provider=model,
        plugins=config_plugins(config, paths),
    )
    _, record = await _run(model, authority, build=build, hooks=LoopHooks(rewrite_tool_calls=resolve_call_tool_calls))
    return build, record


@pytest.mark.asyncio
async def test_monty_pages_inline_output_without_another_read(authority: DetachedRequesterContext) -> None:
    """Discover by literal then page original Unicode text by returned IDs, not by another read."""
    value = "lamp[7]:" + "é🪔" * 8_000 + "!"
    reads = 0

    def read_sample() -> str:
        nonlocal reads
        reads += 1
        return value if reads == 1 else "fresh sample"

    code = """\
name = 'read_tool_output.read_tool_output'
found = tool(name, query='LAMP[7]')
assert found.startswith('[tool_output '), found
assert found.count('message_id=') == 1, found
header = found.split('\\n')[0].split()
ids = dict(item.split('=', 1) for item in header[1:3])
assert tool(name, query='archived lamp').startswith('No matches')
offset = 0
lamps = 0
while True:
    page = tool(name, tool_call_id=ids['tool_call_id'], message_id=ids['message_id'], offset=offset, limit=2048)
    header, text = page.split('\\n', 2)[:2]
    end, total = header.split(' chars=')[1][:-1].split('/')
    end = int(end.split('-')[1])
    assert 0 < len(text) == end - offset <= 2048
    lamps += text.count('🪔')
    offset = end
    if end == int(total):
        break
print(offset, lamps)
"""
    lookup = "read_tool_output"
    model = ScriptedModel(
        [
            calls(tool_call("read_sample", "sample"), tool_call(lookup, "sibling", query="lamp[7]")),
            calls(tool_call("code_mode", "compute", code=code)),
            calls(tool_call("read_sample", "reread")),
            answer("done"),
        ],
    )

    async def read_then_lookup(_state: LoopState, batch: ToolBatch) -> ToolBatch:
        # The source finishes in the previous wave, but the model has not seen it yet.
        for call in batch.planned:
            call.stage = int(call.execution.tool_name == lookup)
        return batch

    reader = bind_tool_output_reader(None)
    ctx = replace(
        context(),
        session=ConversationSession(session_id="session-1", kind="agent", owner_id="code"),
        user_id=authority.requester_id,
        tool_output_reader=reader,
    )
    agent = spec(model, _registered(authority), toolkit(read_sample), tool_output_offer().project())
    _, record = await collect(
        run_agent(
            agent,
            [
                Message(role="assistant", tool_calls=[tool_call("read_sample", "archived")]),
                Message(role="tool", content="archived lamp", tool_call_id="archived", tool_name="read_sample"),
                Message(role="user", content="Summarize the sample."),
            ],
            ctx=ctx,
            hooks=LoopHooks(plan_tool_batch=read_then_lookup),
            persist=None,
            request_template=EMPTY_REQUEST,
        ),
    )
    assert record.status is RunStatus.completed
    source = next(message for message in model.requests[1].messages if message.tool_call_id == "sample")
    assert source.content == value
    assert _result(record, 1).startswith("No matches")
    assert "16009 8000" in _result(record, 2)
    assert reads == 2
    assert _result(record, 3) == "fresh sample"
    assert (await reader("sample", source.id)).status == "not_found"


@pytest.mark.asyncio
async def test_deferred_filesystem_calls_and_aliases(authority: DetachedRequesterContext) -> None:
    """The same canonical filesystem bindings serve every helper but never reach the model or tool search."""
    config = authority.config
    config.defaults.allow_shell_without_worker = True
    config.agents["code"].tools = [
        "code_mode",
        "shell",
        ToolConfigEntry(name="filesystem", defer="code_mode", overrides={"exclude_tools": ["grep"]}),
        ToolConfigEntry(name="sleep", defer=True),
    ]
    source = f"""\
{_REFUSAL}
all_rows = list_tools()
rows = [r for r in all_rows if r['toolkit'] == 'filesystem']
assert sorted(r['function'] for r in rows) == ['edit_file', 'find_files', 'ls', 'read_file', 'write_file']
assert all(r['toolkit'] not in ('file', 'coding', 'shell') for r in all_rows)
assert list_tools(toolkit='file') == rows
for query in ('coding', 'file'):
    assert search_tools(query, limit=1)[0]['toolkit'] == 'filesystem'
for query in ('file.read_file', 'coding read'):
    match = search_tools(query, limit=1)[0]
    assert (match['toolkit'], match['function']) == ('filesystem', 'read_file')
read = search_tools('read', toolkit='coding')[0]
assert (read['toolkit'], read['function']) == ('filesystem', 'read_file')
assert sorted(d['name'] for d in describe_tool('file')) == sorted(r['function'] for r in rows)
descriptor = describe_tool('file.read_file')
assert (descriptor['toolkit'], descriptor['name']) == ('filesystem', 'read_file')
assert tool('filesystem.write_file', path='notes.txt', content='first').startswith('Wrote')
tool('filesystem.edit_file', path='notes.txt', edits=[{{'old_text': 'first', 'new_text': 'second'}}])
assert 'second' in tool('file', 'read_file', path='notes.txt')
assert 'notes.txt' in tool('file.ls', path='.')
assert 'notes.txt' in tool('coding.ls', path='.')
for row in batch([('file', 'ls', {{}}), ('filesystem', 'find_files', {{'pattern': '*.txt'}})]):
    assert row['ok'] and 'notes.txt' in row['result']
assert 'not available' in refusal(lambda: tool('file.delete_file', path='notes.txt'), 'delete ran')
assert 'not available' in refusal(lambda: tool('coding.grep', pattern='second'), 'grep ran')
assert 'not available' in refusal(lambda: tool('shell.run_shell_command', args='printf blocked'), 'shell ran')
'files updated'
"""
    model = ScriptedModel(
        [
            calls(tool_call("tool_search", "search", query="filesystem.read_file")),
            calls(tool_call("code_mode", "files", code=source)),
            calls(tool_call("code_mode", "hint", code="file.ls()")),
            answer("done"),
        ],
    )
    with capture_logs() as logs:
        build, record = await _run_configured(model, authority)

    assert "run_shell_command" in build.spec.model_functions
    assert not any(f.registered_toolkit == "filesystem" for f in build.spec.model_functions.values())
    assert not any(row["toolkit"] == "filesystem" for row in json.loads(_result(record, 0))["matches"])
    assert "Result: files updated" in _result(record, 1)
    hint = _result(record, 2, error=True)
    assert "'file' is an alias for the 'filesystem' toolkit" in hint
    assert "Call tool('filesystem.<function>', **kwargs) or describe_tool('filesystem')." in hint
    assert not any(log["event"] == "code_mode_deferred_tools_unreachable" for log in logs)
    workspace = agent_workspace_root_path(authority.runtime_paths.storage_root, "code")
    assert (workspace / "notes.txt").read_text(encoding="utf-8") == "second"


@pytest.mark.asyncio
async def test_file_search_still_finds_other_toolkits(authority: DetachedRequesterContext) -> None:
    """An alias with no target in the catalog remains a normal search term."""

    def download_file() -> str:
        return "downloaded"

    result = await _script_result(
        "search_tools('file', limit=1)[0]['function']",
        authority,
        toolkit(download_file, name="mail"),
    )
    assert "Result: download_file" in result


@pytest.mark.asyncio
@pytest.mark.parametrize("file_access", ["workspace", "unrestricted"])
async def test_filesystem_in_code_mode_obeys_path_policy(
    authority: DetachedRequesterContext,
    tmp_path: Path,
    file_access: Literal["workspace", "unrestricted"],
) -> None:
    """Ordinary host paths need unrestricted access; workspace mode keeps joined shares read-only."""
    agent = authority.config.agents["code"]
    agent.tools = ["code_mode", "filesystem"]
    agent.file_access = file_access
    paths = authority.runtime_paths
    outside = tmp_path / "outside.txt"
    outside.write_text("original", encoding="utf-8")
    create_shared_directory(paths, owner="leader", name="report")
    add_shared_directory_member(paths, owner="leader", name="report", member="code")
    shared = paths.storage_root / shared_directory_relative_path("leader", "report") / "summary.txt"
    shared.write_text("shared text", encoding="utf-8")
    _, record = await _run_configured(
        _script(f"""\
outside = {str(outside)!r}
shared = {str(shared)!r}
read = tool('filesystem.read_file', path=outside)
write = tool('filesystem.write_file', path=outside, content='updated')
assert 'shared text' in tool('filesystem.read_file', path=shared)
if {file_access!r} == 'workspace':
    assert 'outside base_dir' in read and 'outside base_dir' in write
    assert 'only read' in tool('filesystem.write_file', path=shared, content='not allowed')
else:
    assert 'original' in read and write.startswith('Wrote')
'path policy checked'
"""),
        authority,
    )
    assert "Result: path policy checked" in _result(record)
    assert outside.read_text(encoding="utf-8") == ("original" if file_access == "workspace" else "updated")
    assert shared.read_text(encoding="utf-8") == "shared text"


@pytest.mark.asyncio
async def test_worker_routed_filesystem_keeps_its_target_and_approval_policy(
    authority: DetachedRequesterContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Monty forwards only the authorized call to the worker stand-in with the original turn identity."""
    authority.config.agents["code"].tools = ["code_mode", ToolConfigEntry(name="filesystem", defer="code_mode")]
    authority.config.tool_approval.rules = [ApprovalRuleConfig(match="write_file", action="require_approval")]
    paths = resolve_runtime_paths(
        config_path=authority.runtime_paths.config_path,
        process_env={"MINDROOM_SANDBOX_PROXY_URL": "http://sandbox.invalid"},
    )
    detached = replace(authority, runtime_paths=paths)
    identity = current_execution_identity()
    assert identity is not None
    dispatch = Mock(return_value="contents from the worker")
    monkeypatch.setattr(sandbox_proxy, "_call_proxy_sync", dispatch)
    model = _script(f"""\
{_REFUSAL}
assert 'not available' in refusal(lambda: tool('file.write_file', path='notes.txt', content='no'), 'gated write ran')
tool('file.read_file', path='notes.txt')
""")
    with detached_authority_scope(detached, identity):
        _, record = await _run_configured(model, detached)

    assert "Result: contents from the worker" in _result(record)
    dispatch.assert_called_once()
    sent = dispatch.call_args.kwargs
    assert sent["function_name"] == "read_file"
    assert sent["kwargs"] == {"path": "notes.txt"}
    stand_in = sent["stand_ins"]
    assert stand_in.tool_name == "filesystem"
    assert stand_in.worker_target.routing_agent_name == "code"
    assert stand_in.worker_target.execution_identity == identity


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ["full-turn", "narrowed-turn", "authored-persona"])
async def test_code_mode_only_calculator_is_discoverable_and_callable_only_in_monty(
    authority: DetachedRequesterContext,
    *,
    scope: str,
) -> None:
    """A real standard build admits the calculator in Monty, but never through a provider call or tool search."""
    narrowed = scope != "full-turn"
    config = authority.config
    config.agents["code"].tools = [
        "code_mode",
        {"calculator": {"defer": "code_mode"}},
    ]
    if not narrowed:
        config.agents["code"].tools.append(ToolConfigEntry(name="sleep", defer=True))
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
        knowledge=None,
        model=turn_model(config, paths, "code"),
        provider=model,
        plugins=config_plugins(config, paths),
        tool_names=("code_mode", "calculator") if scope == "narrowed-turn" else None,
        persona=SubagentPersona("inline", "", "Do math.", tools=("code_mode", "calculator.calculate"))
        if scope == "authored-persona"
        else None,
        delegation_depth=1 if scope == "authored-persona" else 0,
    )
    assert "calculate" not in build.spec.model_functions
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
    description = builtin_tool_registry().entries["calculator"].description
    assert (
        "Discover and call these toolkits only through `code_mode` (use `search_tools()` and `describe_tool()`):\n"
        f"- calculator [calculate] - {description}"
    ) in system_text(system)
    assert all("calculate" not in {tool.name for tool in request.tools} for request in model.requests)
    assert _result(record, 0, error=True) == MISSING_TOOL_ERROR_TEXT
    if narrowed:
        assert not build.request_template.deferred_tools.names
        assert {"tool_search", "call_tool"}.isdisjoint(build.spec.model_functions)
        assert _result(record, 1, error=True) == _result(record, 2, error=True) == MISSING_TOOL_ERROR_TEXT
    else:
        assert build.request_template.deferred_tools.names == frozenset({"sleep", "read_tool_output"})
        assert json.loads(_result(record, 1))["matches"] == []
        assert "'calculator.calculate' was not called" in _result(record, 2)
    assert '"result": 42.0' in _result(record, 3)
    assert record.nested_tool_calls == 1


@pytest.mark.parametrize("tool_name", ["calculator", "calculator.calculate"])
def test_authored_persona_refuses_code_mode_only_calculator_without_a_route(
    authority: DetachedRequesterContext,
    tool_name: str,
) -> None:
    """A standard child cannot start when its requested calculator has no nested route."""
    config = authority.config
    config.agents["code"].tools = ["code_mode", ToolConfigEntry(name="calculator", defer="code_mode")]
    paths = authority.runtime_paths
    with pytest.raises(ValueError, match=f"tool '{tool_name}' is not available to you"):
        create_agent(
            "code",
            config,
            paths,
            current_execution_identity(),
            knowledge=None,
            model=turn_model(config, paths, "code"),
            provider=ScriptedModel(answer("done")),
            plugins=config_plugins(config, paths),
            persona=SubagentPersona("inline", "", "Do math.", tools=(tool_name,)),
            delegation_depth=1,
        )


@pytest.mark.parametrize(
    ("toolkit_name", "function_name"),
    [("python_sandbox", "python_sandbox"), ("calculator", "calculate")],
)
def test_monty_does_not_advertise_unreachable_deferred_tools(
    authority: DetachedRequesterContext,
    toolkit_name: str,
    function_name: str,
) -> None:
    """Monty cannot reach Python Sandbox or a toolkit whose only function is gated."""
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
for selector in ('data.total', 'total'):
    assert describe_tool(selector).get('instructions', []) == {expected!r}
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
async def test_large_inner_tool_outputs_stay_in_monty(authority: DetachedRequesterContext, tmp_path: Path) -> None:
    """Both helpers pass full sync and async results to the guest without triggering auto-save."""
    policy = ToolOutputFilePolicy(tmp_path, auto_save_threshold_bytes=100)
    chunk, repeats = "large intermediate ", 4096
    payload = chunk * repeats

    def fetch_sync() -> str:
        return payload

    async def fetch_async() -> str:
        return payload

    data = adapt_toolkit(Toolkit(name="data", tools=[fetch_sync, fetch_async]), key="data")
    wrapped = replace(data, functions=tuple(with_output_files(function, policy) for function in data.functions))
    result = await _script_result(
        f"""\
expected = {chunk!r} * {repeats}
assert tool('data.fetch_sync') == expected
assert tool('data.fetch_async') == expected
rows = batch([('data', 'fetch_sync', {{}}), ('data', 'fetch_async', {{}})])
assert rows == [{{'ok': True, 'result': expected}}] * 2
len(expected)
""",
        authority,
        wrapped,
    )
    assert f"Result: {len(payload)}\n" in result
    assert chunk not in result
    assert not policy.saved_output_dir.exists()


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
    flush_tool_call_logs()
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

    dispatchers = [
        ("boxd", "boxd_run"),
        ("daytona", "daytona_run"),
        ("e2b", "e2b_run"),
        ("scheduler", "run_scheduled_call"),
    ]
    assert all(name in builtin_tool_registry().entries[owner].function_names for owner, name in dispatchers)
    (function,) = toolkit(abort).functions
    blocked = replace(
        toolkit(abort),
        functions=tuple(
            replace(function, name=name, **flags)
            for name, flags in [
                ("gated", {"registered_toolkit": "gated", "gate": ToolGate.CONFIRM}),
                ("native_direct", {"registered_toolkit": "hidden_lab", "direct_only": True}),
                ("steer_subagent", {"registered_toolkit": "delegate"}),
                ("control", {"registered_toolkit": "control", "may_stop_run": True}),
                ("native_only", {"bind_run": _registered(authority).functions[0].bind_run}),
                ("call_tool", {"registered_toolkit": "dynamic_tools"}),
                ("run_shell_command", {"registered_toolkit": "shell"}),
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

    def boxd_inspect() -> str:
        return "inspect available"

    desktop = adapt_toolkit(Toolkit(name="desktop", tools=[desktop_read]), key="desktop")
    e2b = adapt_toolkit(Toolkit(name="e2b", tools=[e2b_inspect]), key="e2b")
    boxd = adapt_toolkit(Toolkit(name="boxd", tools=[boxd_inspect]), key="boxd")
    result = await _script_result(
        f"""{_REFUSAL}
assert len(list_tools(limit=1)) == 1
rows = search_tools(toolkit='data')
assert sorted(row['function'] for row in rows) == ['read', 'total']
assert all(row['toolkit'] == 'data' and 'description' in row for row in rows)
assert search_tools('total', toolkit='data')[0]['function'] == 'total'
assert describe_tool('data', function='total')['parameters']['required'] == ['scores']
assert len(describe_tool('data')) == 2
assert len(list_tools()) == 5
assert tool('desktop.desktop_read') == 'read available'
assert describe_tool('desktop')[0]['name'] == 'desktop_read'
assert tool('e2b.e2b_inspect') == 'inspect available'
assert tool('boxd.boxd_inspect') == 'inspect available'
for qualified in {keys!r}:
    owner, name = qualified.split('.')
    refusal(lambda: describe_tool(owner, name), 'describe offered a hidden tool')
    refusal(lambda: describe_tool(qualified), 'qualified describe offered a hidden tool')
    error = refusal(lambda: tool(qualified), 'a hidden tool ran')
    assert refusal(lambda: tool(name), 'bare hidden tool ran') == refusal(lambda: tool('unknown'), 'unknown ran')
    if owner == 'desktop':
        assert error == "This tool is not available to Code Mode in this run; available functions in 'desktop': desktop_read."
'filtered'
""",
        authority,
        _data(),
        blocked,
        desktop,
        e2b,
        boxd,
        adapt_toolkit(JobTools(authority.runtime_paths)),
    )
    assert "Result: filtered" in result
    assert f"{3 * len(keys) + 3} attempted" in result
    footer = result.splitlines()[-1]
    assert f"unavailable failed x{3 * len(keys)}" in footer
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
async def test_code_mode_cannot_call_the_builtin_goal_tool(authority: DetachedRequesterContext) -> None:
    """Monty cannot discover or run the owning reply's native completion tool."""
    [offer] = resolve_owner_run(OwnerRun(OwnerRunOption.GOAL, "$goal")).owner_tool_offers
    [function] = offer.toolkit.functions
    name = f"{function.registered_toolkit or 'agent'}.complete_goal"
    result = await _script_result(
        f"""{_REFUSAL}
assert [entry['toolkit'] for entry in list_tools()] == ['data', 'data']
assert 'not available to Code Mode' in refusal(lambda: tool({name!r}), 'the direct completion tool ran')
'goal tool hidden'
""",
        authority,
        offer.project(),
        _data(),
    )
    assert "Result: goal tool hidden" in result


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
async def test_discovery_covers_toolkits_with_more_than_twenty_tools(authority: DetachedRequesterContext) -> None:
    """Both helpers discover the full toolkit by default, and listing supports scoped pagination."""
    ops = replace(_data(), name="mcp_ops")
    prototype = ops.functions[0]
    names = [f"ops_{index:02}" for index in range(25)]
    ops = replace(ops, functions=tuple(replace(prototype, name=name, registered_toolkit="mcp_ops") for name in names))
    result = await _script_result(
        f"""{_REFUSAL}
for rows in (search_tools(toolkit='mcp_ops'), search_tools('mcp_ops'), search_tools('ops')):
    assert sorted(row['function'] for row in rows) == {names!r}
    assert all(row['toolkit'] == 'mcp_ops' for row in rows)
assert sorted(row['function'] for row in list_tools(toolkit='mcp_ops')) == {names!r}
assert len(list_tools()) == 27
page = list_tools(limit=2, offset=23, toolkit='mcp_ops')
assert [row['function'] for row in page] == {names[-2:]!r}
for invalid in ('', 'x' * 129, 42):
    assert 'Expected a non-empty toolkit or function name' in refusal(lambda: list_tools(toolkit=invalid), 'invalid toolkit')
'discovered'
""",
        authority,
        _data(),
        ops,
    )
    assert "Result: discovered" in result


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
async def test_describe_tool_compact_schemas_are_display_only(authority: DetachedRequesterContext) -> None:
    """Schema compaction keeps named subschemas, literal data, and non-equivalent unions intact."""
    null = {"type": "null"}
    keep = {
        "choice": {"anyOf": [{"type": "string", "enum": ["yes"]}, null]},
        "constant": {"anyOf": [{"type": "string", "const": "yes"}, null]},
        "conflict": {"minLength": 2, "anyOf": [{"type": "string", "minLength": 1}, null]},
        "negated": {"anyOf": [{"type": "string", "not": {"maxLength": 2}}, null]},
        "closed": {"properties": {"x": {}}, "anyOf": [{"type": "object", "additionalProperties": False}, null]},
    }
    number = {"title": "Number", "type": "integer"}
    named_subschemas = {
        key: {"title": number} for key in ("$defs", "definitions", "patternProperties", "dependentSchemas")
    }
    literal = {"title": "literal data", "additionalProperties": True}
    evaluated = {
        "type": "object",
        "allOf": [{"additionalProperties": True}],
        "unevaluatedProperties": False,
    }
    parameters = {
        "type": "object",
        "title": "Arguments",
        "additionalProperties": True,
        "properties": {
            "title": {"title": "Title", "anyOf": [{"type": "string", "minLength": 1}, null], "default": None},
            "mixed": {"anyOf": [null, {"type": ["integer", "boolean"]}]},
            "payload": {"type": "object", "additionalProperties": False, "default": literal},
            "ratings": {"type": "object", "additionalProperties": number},
            "evaluated": evaluated,
            **keep,
        },
        **named_subschemas,
    }
    output_schema = {"title": "Output", "type": "object", "properties": {"title": number}}
    vacuous = {"title": "DictOutput", "type": "object", "additionalProperties": True}
    originals = deepcopy((parameters, output_schema, vacuous))
    data = _data()
    read, total = data.functions
    data = replace(
        data,
        functions=(
            replace(read, output_schema=vacuous),
            replace(total, parameters=parameters, output_schema=output_schema),
        ),
    )
    result = await _script_result(
        "import json\njson.dumps(describe_tool('data'))",
        authority,
        data,
    )
    read_desc, total_desc = json.loads(result.partition("\n\n")[0].removeprefix("Result: "))
    assert "output_schema" not in read_desc
    assert total_desc["output_schema"] == {"type": "object", "properties": {"title": {"type": "integer"}}}
    assert total_desc["parameters"] == {
        "type": "object",
        "additionalProperties": True,
        "properties": {
            "title": {"type": ["string", "null"], "minLength": 1, "default": None},
            "mixed": {"type": ["integer", "boolean", "null"]},
            "payload": {"type": "object", "additionalProperties": False, "default": literal},
            "ratings": {"type": "object", "additionalProperties": {"type": "integer"}},
            "evaluated": evaluated,
            **keep,
        },
        **{key: {"title": {"type": "integer"}} for key in named_subschemas},
    }
    assert (data.functions[1].parameters, data.functions[1].output_schema, data.functions[0].output_schema) == originals


@pytest.mark.asyncio
async def test_exact_function_names_work_in_calls_and_batch(authority: DetachedRequesterContext) -> None:
    """Single and mixed batch selectors dispatch exact names with the original tool keyword arguments."""

    def sample(*, toolkit: str, function: str, name: str) -> str:
        return f"{toolkit}/{function}/{name}"

    lab = adapt_toolkit(Toolkit(name="lab", tools=[sample]), key="lab")
    data = _data()
    mixed = replace(data, functions=(replace(data.functions[0], name="data"), data.functions[1]))
    result = await _script_result(
        f"""{_REFUSAL}
assert tool('sample', toolkit='a', function='b', name='c') == 'a/b/c'
assert tool('data', toolkit='a', function='b')['labels'] == ['a', 'b']
assert describe_tool('sample')['name'] == 'sample'
assert [row['name'] for row in describe_tool('data')] == ['data', 'total']
assert describe_tool('lab.sample') == describe_tool('lab', 'sample') == describe_tool('sample')
unknown = refusal(lambda: tool('missing'), 'missing function ran')
assert refusal(lambda: tool('lab'), 'toolkit shorthand ran') == unknown
calls = batch([('total', {{'scores': [2, 3]}}), ('lab.sample', {{'toolkit': 'd', 'function': 'e', 'name': 'f'}}),
               ('lab', 'total', {{'scores': [7]}}), ('.total', {{}}), ('data', 'total', {{'scores': [4]}})])
assert [item['ok'] for item in calls] == [True, True, False, False, True]
assert [item['result'] for item in calls if item['ok']] == [5, 'd/e/f', 4]
'exact'
""",
        authority,
        lab,
        mixed,
    )
    assert "Result: exact" in result
    assert "lab.sample ok x2" in result.splitlines()[-1]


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
async def test_batch_clamps_concurrency_but_rejects_invalid_values(authority: DetachedRequesterContext) -> None:
    """Both batch concurrency and discovery limits clamp above their max while rejecting invalid values."""
    barrier = asyncio.Barrier(8)
    active = peak = 0

    async def fetch() -> int:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        try:
            await asyncio.wait_for(barrier.wait(), timeout=5)
            return 42
        finally:
            active -= 1

    result = await _script_result(
        f"""{_REFUSAL}
for value in (0, True, 1.5):
    assert refusal(lambda: batch([], max_concurrent=value), 'invalid concurrency') == (
        'Expected max_concurrent to be a positive integer (clamped to 8).'
    )
for value in (0, -1, True, 1.5, '10'):
    for thunk in (lambda v=value: list_tools(limit=v), lambda v=value: search_tools(limit=v)):
        assert refusal(thunk, 'invalid limit') == 'Expected limit to be a positive integer (clamped to 100).'
assert len(list_tools(limit=500)) == 1
assert len(search_tools('fetch', limit=500)) == 1
assert batch([('data', 'fetch', {{}})] * 16, max_concurrent=16) == [{{'ok': True, 'result': 42}}] * 16
'clamped'
""",
        authority,
        adapt_toolkit(Toolkit(name="data", tools=[fetch]), key="data"),
    )
    assert "Result: clamped" in result
    assert peak == 8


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
print(batch([('opaque', {})])[0]['error'])
(rows[0]['result'], rows[1]['ok'], rows[2]['ok'], rows[3]['ok'])
""",
        authority,
        adapt_toolkit(Toolkit(name="data", tools=[fetch, opaque]), key="data"),
    )
    assert entered == [2, 1]
    assert "Result: (2, False, False, False)" in result
    assert "data.fetch failed" in result
    assert "data.opaque returned data Code Mode cannot use" in result
    assert "Tool opaque returned data Code Mode cannot use" in result
    assert "data.opaque failed x1" in result.splitlines()[-1]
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
        pytest.param(
            MCPToolCallError(
                "demo",
                "MCP error -32602: Invalid params\nAuthorization: Bearer secret\n"
                + "diagnostic " * 60
                + '\nInput schema of \'fail\': {"type":"object"}\n'
                + "diagnostic " * 200,
            ),
            "MCP error -32602: Invalid params",
            id="mcp-error",
        ),
        pytest.param(
            ValueError(
                "Desktop control is disabled; this bridge is observe-only.\nAuthorization: Bearer secret\n"
                + "diagnostic " * 100,
            ),
            f"Desktop control is disabled; this bridge is observe-only.\nAuthorization: Bearer {REDACTED}",
            id="observe-only",
        ),
        pytest.param(
            DesktopRequestError("A desktop request is already in progress for this device."),
            "A desktop request is already in progress for this device.",
            id="desktop-busy",
        ),
        pytest.param(ServerFetchUrlError(reason="loopback"), "URL is not allowed for server-side fetching", id="fetch"),
        pytest.param(ValueError(""), None, id="empty-value-error"),
        pytest.param(ValueError(" \t\n"), None, id="whitespace-value-error"),
        pytest.param(DesktopRequestError(""), None, id="empty-desktop-error"),
        pytest.param(
            ValidationError.from_exception_data("Tool input", [{"type": "int_parsing", "input": "secret"}]),
            None,
            id="validation-error",
        ),
        pytest.param(UnicodeDecodeError("utf-8", b"\xff", 0, 1, "secret"), None, id="unicode-error"),
        pytest.param(RuntimeError("secret"), None, id="runtime-error"),
        pytest.param(KeyError("secret"), None, id="key-error"),
        pytest.param(PermissionError("secret"), None, id="permission-error"),
        pytest.param(
            ToolOutcome(content="Expected failure", is_error=True, counts_as_tool_failure=False),
            "Expected failure",
            id="non-mcp-application-error",
        ),
        pytest.param(
            ToolOutcome(content="Approval denied", is_error=True, refused_by="approval"),
            "Approval denied",
            id="approval-denial",
        ),
        pytest.param(
            ToolOutcome(content="Plugin declined", is_error=True, refused_by="plugin_hook"),
            "Plugin declined",
            id="plugin-refusal",
        ),
    ],
)
async def test_guest_failure_details_surface_actionable_errors_and_refusals(
    authority: DetachedRequesterContext,
    error: Exception | ToolOutcome,
    expected: str | None,
) -> None:
    """The guest can act on a tool refusal without seeing credentials or arbitrary host exception text."""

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
    fallback = "Tool data.fail failed or rejected its arguments; check the tool's schema and availability."
    assert f"Result: {expected or fallback}" in result
    assert "secret" not in result
    if mcp_error:
        assert "Input schema of 'fail':" in result


@pytest.mark.asyncio
@pytest.mark.parametrize("check", ["keep", "rewrite", "withhold"])
async def test_guest_sees_only_the_checked_mcp_application_error(
    authority: DetachedRequesterContext,
    check: str,
) -> None:
    """A checked MCP schema hint gets more than 500 characters, but no unchecked or unbounded text escapes."""
    raw = "Invalid arguments\nAuthorization: Bearer example-token\n" + "detail " * 90
    schema = {"type": "object", "properties": {"query": {"description": "use a search phrase " * 100}}}
    remote = MCPDiscoveredTool("search", "demo_search", None, schema, None)
    manager = MCPServerManager(authority.runtime_paths)
    catalog = MCPServerCatalog("demo", "mcp_demo", "demo", (remote,), None, "hash")
    toolkit = adapt_toolkit(MindRoomMCPToolkit(server_id="demo", manager=manager, catalog=catalog), key="mcp_demo")
    manager.call_tool = AsyncMock(side_effect=MCPToolCallError("demo", raw, input_schema=schema))
    config = Config.model_validate(
        {
            "administrators": [_REQUESTER],
            "agents": {"code": {"display_name": "Code", "tools": ["code_mode", "mcp_demo"]}},
            "mcp_servers": {"demo": {"transport": "stdio", "command": "example"}},
        },
    )
    patched = replace(authority, config=config, config_provider=lambda: config)
    identity = current_execution_identity()
    assert identity is not None
    checked: list[str] = []
    rewritten = "Checked MCP arguments. " + "detail " * 90 + "Checked hint."

    @hook(EVENT_TOOL_RESULT_TRANSFORM)
    async def transform(ctx: ToolResultTransformContext) -> str | None:
        if ctx.tool_name != "demo_search":
            return None
        checked.append(ctx.result)
        if check == "withhold":
            msg = "MCP result check failed"
            raise ValueError(msg)
        return rewritten if check == "rewrite" else None

    registry = HookRegistry.from_plugins([_hook_plugin("mcp-result-check", [transform])])
    policy = build_tool_hook_middleware(HookBindings(registry=registry), config, authority.runtime_paths)
    with detached_authority_scope(patched, identity):
        result = await _script_result(
            f"{_REFUSAL}\nerror = refusal(lambda: tool('mcp_demo.demo_search'), 'MCP call should fail')\n"
            "assert len(error) <= 2000\nerror",
            patched,
            toolkit,
            hooks=LoopHooks(tool_middleware=(policy,)),
        )

    assert checked == [f"{raw}\n\nInput schema of 'search': {json.dumps(schema)}"]
    assert "example-token" not in result
    if check == "keep":
        assert REDACTED in result
        assert "Input schema of 'search':" in result
    elif check == "rewrite":
        assert rewritten in result
        assert "Input schema" not in result
        assert "Invalid arguments" not in result
    else:
        assert "The result of demo_search was withheld because a result check failed." in result
        assert "Input schema" not in result
        assert "Invalid arguments" not in result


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
    assert "fresh namespace" not in result


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("source", "message"),
    [("cached", "NameError: name 'cached' is not defined"), ("re.search('a', 'a')", "Did you forget to import 're'?")],
)
async def test_name_error_keeps_montys_message_without_appending_hints(
    authority: DetachedRequesterContext,
    source: str,
    message: str,
) -> None:
    """Ordinary missing variables and imports get only Monty's own diagnostic."""
    result = await _script_result(source, authority, error=True)
    assert message in result
    assert "Hint:" not in result


@pytest.mark.asyncio
async def test_name_error_toolkit_hint_survives_long_traceback(authority: DetachedRequesterContext) -> None:
    """A live toolkit gets a complete hint even when the traceback needs truncation."""
    source = f"data.total(scores=[{'🙂' * 1100!r}])"
    result = await _script_result(source, authority, _data(), error=True)
    error = result.partition("\n\n")[0]
    assert "... (truncated)" in error
    assert "NameError: name 'data' is not defined" in error
    assert error.endswith(
        "Hint: 'data' is a toolkit, not a Python object. Call tool('data.<function>', **kwargs) or describe_tool('data').",
    )
    assert len(error.encode("utf-8")) <= 2048


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("source", "module"),
    [
        ("from concurrent.futures import ThreadPoolExecutor", "concurrent"),
        ("import threading", "threading"),
        ("import multiprocessing", "multiprocessing"),
        ("import pprint", "pprint"),
    ],
)
async def test_import_error_hints_survive_long_traceback(
    authority: DetachedRequesterContext,
    source: str,
    module: str,
) -> None:
    """Unavailable imports get a usable alternative even when Monty returns a long traceback."""
    result = await _script_result(f"{source}  # {'🙂' * 1100}", authority, error=True)
    error = result.partition("\n\n")[0]
    assert "... (truncated)" in error
    assert f"ModuleNotFoundError: No module named '{module}" in error
    hint = (
        "Hint: Use print(json.dumps(value, indent=2)) instead of pprint."
        if module == "pprint"
        else "Hint: Use batch([(toolkit, function, kwargs), ...], max_concurrent=8) for concurrent tool calls."
    )
    assert error.endswith(hint)
    assert len(error.encode("utf-8")) <= code_mode._MAX_ERROR_BYTES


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
assert search_tools(toolkit='data') == []
assert describe_tool('data') == []
assert refusal(lambda: tool('data.should_not_run'), 'dispatch used stale authority') == expected
data.total(scores=[42])
""",
            detached,
            data,
            shell,
            error=True,
        )
    assert "NameError: name 'data' is not defined" in result
    assert "Hint:" not in result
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
    client.room_get_state.return_value = nio.RoomGetStateResponse(
        events=[{"type": "m.room.member", "state_key": _REQUESTER, "content": {"membership": "join"}}],
        room_id=_ROOM_ID,
    )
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
async def test_batch_marks_interrupted_desktop_browser_failed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Esc is a failed Monty batch row, not a successful browser tool response."""
    config = Config.model_validate({"agents": {"code": {"display_name": "Code", "tools": ["code_mode"]}}})
    runtime = await _matrix_runtime(tmp_path, config, "code")
    monkeypatch.setattr(runtime.client, "add_to_device_callback", Mock())
    browser = BrowserTools(
        runtime.runtime_paths,
        default_target="desktop",
        device_user_id="@desktop:example.org",
        device_id="DESKTOP",
        device_ed25519="fixture-fingerprint",
    )
    reply = DesktopResponse(
        "request",
        "session",
        False,
        error="Interrupted by Esc.",
        result={"interrupted_by_user": True, "requires_requery": True, "action_outcome": "not_sent"},
    )
    request = AsyncMock(return_value=reply)
    monkeypatch.setattr("mindroom.desktop.client.DesktopResponseRouter.request", request)
    with tool_runtime_context(runtime):
        result = await _script_result(
            "row = batch([('browser', 'browser_control', {'action': 'start'})])[0]\n"
            "print(row.get('error', 'no failure'))\n"
            "row['ok']",
            runtime,
            adapt_toolkit(browser, key="browser"),
        )
    assert "Result: False" in result, result
    assert "Interrupted by Esc." in result
    assert '"action_outcome": "not_sent"' in result
    assert '"requires_requery": true' in result
    request.assert_awaited_once()
    assert request.await_args.args[1].parameters["browser_action"] == "start"


@pytest.mark.asyncio
@pytest.mark.usefixtures("monty")
@pytest.mark.parametrize(
    "make_exception",
    [partial(MCPToolCallError, "demo"), ValueError, DesktopRequestError, None],
    ids=["mcp-exception", "value-error", "desktop-exception", "tool-failure"],
)
async def test_guest_failures_mask_active_temporary_secrets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    make_exception: Callable[[str], Exception] | None,
) -> None:
    """An unlabeled exact secret is masked before any actionable failure reaches Monty."""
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
        if make_exception is not None:
            raise make_exception(message)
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


@pytest.mark.asyncio
@pytest.mark.usefixtures("monty", "enforce_turn_authorization")
async def test_filesystem_in_code_mode_rechecks_function_approvals(tmp_path: Path) -> None:
    """A gated write stays unavailable, and a live rule can revoke a previously callable read."""
    config = Config.model_validate(
        {
            "agents": {
                "code": {
                    "display_name": "Code",
                    "tools": ["code_mode", "filesystem"],
                    "access": {"users": [_REQUESTER]},
                },
            },
            "tool_approval": {"rules": [{"match": "write_file", "action": "require_approval"}]},
            "background_tool_jobs": {"enabled": False},
        },
    )
    current = config
    runtime = replace(await _matrix_runtime(tmp_path, config, "code"), config_provider=lambda: current)
    persist_entity_accounts(config, runtime.runtime_paths)
    path = runtime.agent_workspace_root(create=True) / "notes.txt"
    path.write_text("original", encoding="utf-8")

    async def require_read_approval() -> None:
        nonlocal current
        current = config.model_copy(deep=True)
        current.tool_approval.rules.append(ApprovalRuleConfig(match="read_file", action="require_approval"))

    before = f"""\
{_REFUSAL}
assert 'write_file' not in [r['function'] for r in list_tools(toolkit='file')]
assert 'not available' in refusal(lambda: tool('file.write_file', path='notes.txt', content='changed'), 'write ran')
tool('file.read_file', path='notes.txt')
"""
    after = """\
assert 'read_file' not in [r['function'] for r in list_tools(toolkit='coding')]
assert refusal(lambda: tool('coding.read_file', path='notes.txt'), 'revoked read ran') == refusal(
    lambda: tool('filesystem.read_file', path='notes.txt'), 'revoked canonical read ran'
)
tool('file.ls')
"""
    model = ScriptedModel(
        [
            calls(tool_call("code_mode", "before", code=before)),
            [Await(require_read_approval), *calls(tool_call("code_mode", "after", code=after))],
            answer("done"),
        ],
    )
    with tool_runtime_context(runtime):
        build, record = await _run_configured(model, runtime)

    assert build.spec.functions["write_file"].gate is ToolGate.POLICY
    assert "Result: 1| original" in _result(record, 0)
    assert "Result: notes.txt" in _result(record, 1)
    assert path.read_text(encoding="utf-8") == "original"


@pytest.mark.asyncio
@pytest.mark.usefixtures("monty", "enforce_turn_authorization")
async def test_guest_matrix_catalog_survives_trigger_policy_reload(tmp_path: Path) -> None:
    """Keep the prepared tool catalog while reading the live trigger policy in the same turn."""
    github = GitHubEventSourceConfig(
        secret_env="GITHUB_WEBHOOK_SECRET",  # noqa: S106 - this is an environment variable name, not its value.
        allowed_repos=["org/app"],
        allowed_events=["pull_request"],
        subscribers=[_REQUESTER],
    )
    config = Config.model_validate(
        {
            "agents": {
                "code": {"display_name": "Code", "tools": ["code_mode", "triggers"], "access": {"users": [_REQUESTER]}},
            },
            "triggers": {"enabled": True, "reactive_enabled": True, "event_sources": {"github": github}},
        },
    )
    current = config
    runtime = replace(await _matrix_runtime(tmp_path, config, "code"), config_provider=lambda: current)

    def read() -> str:
        """Read about the external trigger manager."""
        return "visible"

    def reload_config() -> None:
        nonlocal current
        reloaded = config.model_copy(deep=True)
        source = reloaded.triggers.event_sources["github"]
        assert isinstance(source, GitHubEventSourceConfig)
        source.allowed_events.append("pull_request_review_comment")
        current = reloaded

    data = adapt_toolkit(Toolkit(name="data", tools=[read, reload_config]), key="data")
    with tool_runtime_context(runtime):
        result = await _script_result(
            """\
import json

def check(expected_events):
    names = sorted(row['function'] for row in list_tools())
    assert names == ['read', 'reload_config', 'triggers_read', 'triggers_write'], names
    assert tool('data.read') == 'visible'
    assert list_tools(toolkit='external_trigger_manager') == list_tools(toolkit='triggers')
    assert describe_tool('external_trigger_manager.triggers_read')['toolkit'] == 'triggers'
    assert search_tools('external_trigger_manager', limit=1)[0]['toolkit'] == 'triggers'
    listing = json.loads(tool('external_trigger_manager.triggers_read', action='list'))
    assert listing['status'] == 'ok', listing
    source = listing['event_sources'][0]
    assert source['source_id'] == 'github'
    assert source['allowed_events'] == expected_events

check(['pull_request'])
tool('data.reload_config')
check(['pull_request', 'pull_request_review_comment'])
'policy reloaded'
""",
            runtime,
            data,
            adapt_toolkit(TriggersTools(), key="triggers"),
        )
    assert "Result: policy reloaded" in result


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
@pytest.mark.parametrize(
    "source",
    [
        "import os\nos.stat({path})",
        "open({path}).read()",
        "from pathlib import Path\nPath({path}).read_text()",
        "from pathlib import Path\nPath({path}).write_text('not written')",
    ],
    ids=["os-stat", "open", "path-read", "path-write"],
)
async def test_os_suspension_is_denied_with_partial_prints(authority: DetachedRequesterContext, source: str) -> None:
    """The filesystem toolkit does not give Monty's Python code direct access to the same files."""
    authority.config.agents["code"].tools = ["code_mode", "filesystem"]
    workspace = agent_workspace_root_path(authority.runtime_paths.storage_root, "code")
    workspace.mkdir(parents=True)
    path = workspace / "notes.txt"
    path.write_text("host file content", encoding="utf-8")
    code = f"""\
assert 'host file' in tool('filesystem.read_file', path='notes.txt')
print('before OS call')
{source.format(path=repr(str(path)))}
"""
    _, record = await _run_configured(_script(code), authority)
    result = _result(record, error=True)
    assert "before OS call" in result
    assert "Tool calls: 1 attempted" in result
    assert "host file content" not in result
    assert path.read_text(encoding="utf-8") == "host file content"


@pytest.mark.asyncio
@pytest.mark.parametrize("access", ["available", "unavailable", "read-gated"])
async def test_open_permission_error_suggests_scoped_recovery(
    authority: DetachedRequesterContext,
    access: str,
) -> None:
    """The hint keeps the external fallback and names the scoped reader only if authorized."""
    config = authority.config
    if access != "unavailable":
        config.agents["code"].tools.append(ToolConfigEntry(name="filesystem", defer="code_mode"))
    if access == "read-gated":
        config.tool_approval.rules.append(ApprovalRuleConfig(match="read_file", action="require_approval"))
    workspace = agent_workspace_root_path(authority.runtime_paths.storage_root, "code")
    workspace.mkdir(parents=True)
    path = workspace / "notes.txt"
    path.write_text("host file content", encoding="utf-8")

    _, record = await _run_configured(_script(f"open({str(path)!r}).read()"), authority)
    error = _result(record, error=True).partition("\n\n")[0]

    assert "PermissionError:" in error
    assert "Code Mode has no direct host filesystem access" in error
    assert "file or shell tools outside Code Mode, if available" in error
    assert "call a read-only tool available in Code Mode via tool(...)" in error
    assert "filter its full result in memory without saving to disk" in error
    if access == "available":
        assert "tool('filesystem.read_file', ...) within its allowed scope" in error
    else:
        assert "filesystem.read_file" not in error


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
    error = result.partition("\n\n")[0]
    assert error.startswith(f'Traceback (most recent call last):\n  File "main.py", line {line},')
    assert error.splitlines()[-1].endswith(summary)
    assert "... (truncated)\n" in error
    assert len(error.encode("utf-8")) <= 2048
    assert result.splitlines()[-1].startswith("Tool calls:")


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
@pytest.mark.parametrize(
    ("where", "error_type"),
    [("bind", ValueError), ("authorize", ValueError), ("authorize", PermissionError)],
)
async def test_bare_tool_host_failures_hide_the_owner(
    authority: DetachedRequesterContext,
    monkeypatch: pytest.MonkeyPatch,
    where: str,
    error_type: type[Exception],
) -> None:
    """An inferred toolkit is not a diagnostic when the call fails to bind or authorize."""
    fault = AsyncMock(side_effect=error_type("private host payload"))
    if where == "bind":
        monkeypatch.setattr(PreparedAgentToolCatalog, "bind", fault)
    else:
        monkeypatch.setattr(code_mode, "authorize_prepared_tool_call", fault)
    result = await _script_result("tool('total', scores=[2, 3])", authority, _data(), error=True)
    assert "This tool is not available to Code Mode in this run." in result
    assert "data.total" not in result
    assert "private host payload" not in result


@pytest.mark.asyncio
async def test_bare_completed_failure_without_safe_detail_does_not_claim_unavailability(
    authority: DetachedRequesterContext,
) -> None:
    """Both helpers distinguish an authorized failure from a missing or denied function."""
    effects: list[str] = []

    def catalogue(*, subject: str) -> str:
        effects.append(subject)
        msg = "private host payload"
        raise RuntimeError(msg)

    result = await _script_result(
        f"{_REFUSAL}\nprint(refusal(lambda: tool('catalogue', subject='map'), 'tool did not raise'))\n"
        "batch([('catalogue', {'subject': 'chart'})])",
        authority,
        adapt_toolkit(Toolkit(name="observatory", tools=[catalogue]), key="observatory"),
    )
    assert effects == ["map", "chart"]
    assert result.count("Tool failed or rejected its arguments; check the tool's schema.") == 2
    assert "not available" not in result
    assert "observatory" not in result
    assert "private host payload" not in result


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
    result = _result(record, error=True)
    assert result.splitlines()[0] == "Code Mode is busy; try again shortly."
    assert "Note: Variables and imports from this call were not saved." in result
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
    """A failed first cell fits the error, stdout, rollback notice, and summary in the inline budget."""
    model = ScriptedModel(
        [
            _cm("fail", "state['unsaved'] = 1\nprint('log' * 20000)\nx = [0] * 100_000_000"),
            _cm("check", "assert state == {}\n'clean namespace'"),
            answer("done"),
        ],
    )
    _, record = await _run(model, authority)
    result = _result(record, error=True)
    error, _, stdout, _, notice, _, summary = result.splitlines()
    assert error.startswith("MemoryError:")
    assert stdout.startswith("log")
    assert stdout.endswith("... (truncated)")
    assert notice == "Note: Variables and imports from this call were not saved."
    assert summary.startswith("Tool calls: 0 attempted")
    assert len(result.encode("utf-8")) <= DEFAULT_TOOL_OUTPUT_AUTO_SAVE_THRESHOLD_BYTES
    assert "Result: clean namespace" in _result(record, 1)
    assert record.tools is not None
    assert not record.tools[0].counts_as_tool_failure


def _cm(call_id: str, code: str, **kwargs: object) -> object:
    return calls(tool_call("code_mode", call_id, code=code, **kwargs))


def _follow_up(model: ScriptedModel, request_index: int = 1) -> Message | None:
    msg = model.requests[request_index].messages[-1]
    return msg if msg.role == "user" and msg.content != "process data" else None


def _follow_up_image_ids(model: ScriptedModel, request_index: int = 1) -> list[str]:
    msg = _follow_up(model, request_index)
    return [img.id for img in (msg.images or ())] if msg is not None else []


@pytest.mark.asyncio
async def test_media_passthrough_preserves_kinds_ids_order_and_dedups(authority: DetachedRequesterContext) -> None:
    """All 4 media kinds flow verbatim into media_follow_up in deterministic call order with dedup."""
    second_done = asyncio.Event()

    def viewed() -> ToolValue:
        return ToolValue(
            content="viewed",
            images=(Image(id=f"{VIEWED_IMAGE_ID_PREFIX}att1", content=b"png-viewed", mime_type="image/png"),),
        )

    async def desktop(tag: str) -> ToolValue:
        if tag == "first":
            await second_done.wait()
            return ToolValue(content="first", images=(Image(id="desk-1", content=b"png-1", mime_type="image/png"),))
        second_done.set()
        return ToolValue(content="second", images=(Image(id="desk-2", content=b"png-2", mime_type="image/png"),))

    def dup_second() -> ToolValue:
        return ToolValue(content="dup", images=(Image(id="desk-2-dup", content=b"png-2", mime_type="image/png"),))

    def mixed() -> ToolValue:
        return ToolValue(
            content="mixed",
            audios=(Audio(id="aud-1", content=b"wav-1", mime_type="audio/wav"),),
            videos=(Video(id="vid-1", url="https://example.test/clip.mp4", mime_type="video/mp4"),),
            files=(
                File(id="file-str", content="hello text", mime_type="text/plain"),
                File(id="file-bytes", content=b"hello text", mime_type="text/plain"),
                File(id="file-path", filepath="workspace/report.pdf", mime_type="application/pdf"),
            ),
        )

    def dup_refs() -> ToolValue:
        return ToolValue(
            content="dup-refs",
            videos=(Video(id="vid-dup", url="https://example.test/clip.mp4", mime_type="video/mp4"),),
            files=(File(id="file-path-dup", filepath="workspace/report.pdf", mime_type="application/pdf"),),
        )

    source = """\
assert 'attachments' in tool('media.viewed')
rows = batch([('media', 'desktop', {'tag': 'first'}), ('media', 'desktop', {'tag': 'second'})])
assert [r['ok'] for r in rows] == [True, True]
tool('media.dup_second')
tool('media.mixed')
tool('media.dup_refs')
'done'
"""
    model = _script(source)
    media_tk = adapt_toolkit(Toolkit(name="media", tools=[viewed, desktop, dup_second, mixed, dup_refs]), key="media")
    _, record = await _run(model, authority, media_tk)
    result = _result(record)
    assert result.endswith("Media attached: 3 images, 1 audio, 1 video, 2 files.")
    assert "omitted" not in result
    tool_msg = next(m for m in model.requests[1].messages if m.role == "tool")
    assert (tool_msg.images, tool_msg.audio, tool_msg.videos, tool_msg.files) == (None, None, None, None)
    follow_up = _follow_up(model)
    assert follow_up is not None
    assert _follow_up_image_ids(model) == [f"{VIEWED_IMAGE_ID_PREFIX}att1", "desk-1", "desk-2-dup"]
    assert [a.id for a in follow_up.audio or ()] == ["aud-1"]
    assert [v.url for v in follow_up.videos or ()] == ["https://example.test/clip.mp4"]
    assert [f.id for f in follow_up.files or ()] == ["file-bytes", "file-path-dup"]


@pytest.mark.asyncio
@pytest.mark.parametrize("limit_kind", ["count", "single_item_bytes", "total_bytes"])
async def test_media_caps_keep_newest_items_and_report_omissions(
    authority: DetachedRequesterContext,
    limit_kind: str,
) -> None:
    """Count, per-item byte, and total byte caps retain the newest fitting items in ascending order."""

    def emit(idx: int) -> ToolValue:
        payload = (
            f"img-{idx}".encode()
            if limit_kind == "count"
            else b"x" * (MAX_MEDIA_BYTES + 1)
            if limit_kind == "single_item_bytes"
            else bytes([idx]) * (8 * 1024 * 1024)
        )
        return ToolValue(content=f"emit-{idx}", images=(Image(id=f"m-{idx}", content=payload, mime_type="image/png"),))

    count = {"count": 10, "single_item_bytes": 1, "total_bytes": 3}[limit_kind]
    model = _script(f"for i in range({count}):\n    tool('media.emit', idx=i)\n'done'")
    _, record = await _run(model, authority, adapt_toolkit(Toolkit(name="media", tools=[emit]), key="media"))
    result = _result(record)
    if limit_kind == "count":
        assert _follow_up_image_ids(model) == [f"m-{i}" for i in range(2, 10)]
        assert result.endswith("Media attached: 8 images (2 omitted due to limits).")
    elif limit_kind == "single_item_bytes":
        assert _follow_up(model) is None
        assert result.endswith("Media attached: none (1 omitted due to limits).")
    else:
        assert _follow_up_image_ids(model) == ["m-1", "m-2"]
        assert result.endswith("Media attached: 2 images (1 omitted due to limits).")


@pytest.mark.asyncio
async def test_media_discarded_on_inner_failures_and_worker_crash_but_kept_on_script_error(
    authority: DetachedRequesterContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Failed/refused/opaque inner calls and worker crashes drop media; script errors/timeouts keep captured media."""

    class Opaque:
        pass

    def good() -> ToolValue:
        return ToolValue(content="ok", images=(Image(id="good-img", content=b"ok-png", mime_type="image/png"),))

    def fail_media() -> ToolOutcome:
        return ToolOutcome(content="bad", is_error=True, images=(Image(id="b", content=b"b", mime_type="image/png"),))

    def opaque_media() -> ToolValue:
        return ToolValue(
            content="opaque",
            structured_content=Opaque(),
            images=(Image(id="op", content=b"op", mime_type="image/png"),),
        )

    def needs_int(n: int) -> ToolValue:
        return ToolValue(content=str(n), images=(Image(id="ref", content=b"ref", mime_type="image/png"),))

    monkeypatch.setattr(code_mode, "_COMPUTE_TIMEOUT_SECONDS", 0.5)
    media_tk = adapt_toolkit(
        Toolkit(name="media", tools=[good, fail_media, opaque_media, needs_int]),
        key="media",
    )
    discard_code = (
        f"{_REFUSAL}\nrefusal(lambda: tool('media.fail_media'), 'f')\n"
        "refusal(lambda: tool('media.opaque_media'), 'o')\nrefusal(lambda: tool('media.needs_int'), 'r')\n'clean'"
    )
    model = ScriptedModel(
        [
            _cm("discard", discard_code),
            _cm("err", "print('before-err')\ntool('media.good')\n1 / 0"),
            _cm("timeout", "tool('media.good')\nwhile True:\n    pass"),
            answer("done"),
        ],
    )
    async with asyncio.timeout(15):
        _, record = await _run(model, authority, media_tk)
    assert "Media attached:" not in _result(record, 0)
    assert _follow_up(model, 1) is None
    err_out = _result(record, 1, error=True)
    assert "before-err" in err_out
    assert err_out.endswith("Media attached: 1 image.")
    assert _follow_up_image_ids(model, 2) == ["good-img"]
    timeout_out = _result(record, 2, error=True)
    assert "TimeoutError" in timeout_out
    assert timeout_out.endswith("Media attached: 1 image.")
    assert _follow_up_image_ids(model, 3) == ["good-img"]
    assert "code_mode" not in record.failing_tools

    original_drive = monty_runtime.drive_monty

    async def crash_during_script(
        snapshot: pydantic_monty.AsyncSnapshot,
        reply: Callable[[pydantic_monty.AsyncFunctionSnapshot], Awaitable[pydantic_monty.ExternalResult]],
        *,
        unsupported: Exception,
    ) -> object:
        await original_drive(snapshot, reply, unsupported=unsupported)
        msg = "worker died"
        raise monty_runtime.MontyExecutionError(msg, worker_failed=True)

    monkeypatch.setattr(monty_runtime, "drive_monty", crash_during_script)
    crash_model = _script("tool('media.good')\n'ok'")
    _, crash_record = await _run(crash_model, authority, media_tk)
    crash_out = _result(crash_record, error=True)
    assert "worker died" in crash_out
    assert "Media attached:" not in crash_out
    assert _follow_up(crash_model, 1) is None
    assert "code_mode" in crash_record.failing_tools


@pytest.mark.asyncio
async def test_repl_persists_python_namespace_and_resets_in_one_run(authority: DetachedRequesterContext) -> None:
    """Native snapshots retain functions, imports, aliases, cycles, and non-JSON values."""
    seed = """\
assert state == {}
import re
cached = 'total: [40, 2]'
def total():
    return sum(json.loads(re.search(r'\\[.*\\]', cached).group()))
def divide():
    return 1 / 0
state['data'] = ({1, 2}, (3, 4), float('nan'))
state['cycle'] = state
"""
    reuse = """\
assert state['cycle'] is state
values, pair, nan = state['data']
assert values == {1, 2} and pair == (3, 4) and nan != nan
state['total'] = total()
state['total']
"""
    reset = """\
assert state == {}
assert json.loads('[1, 2]') == [1, 2]
for read in (lambda: cached, lambda: total, lambda: re):
    try:
        read()
    except NameError:
        pass
    else:
        raise AssertionError('old namespace survived reset')
state['fresh'] = True
'reset'
"""
    model = ScriptedModel(
        [
            _cm("seed", seed),
            _cm("reuse", reuse),
            _cm("traceback", "assert state['total'] == 42\ndivide()"),
            _cm("reset", reset, reset_state=True),
            _cm("bad-flag", "1", reset_state=1),
            _cm("check", "assert state == {'fresh': True}\n'ok'"),
            answer("done"),
        ],
    )
    _, record = await _run(model, authority)
    assert "Result: 42" in _result(record, 1)
    error = _result(record, 2, error=True)
    assert 'File "main.py", line 2, in <module>' in error
    assert 'File "main.py", line 7, in divide' in error
    assert "<python-input-" not in error
    assert "ZeroDivisionError" in error
    assert "Result: reset" in _result(record, 3)
    assert "Input should be a valid boolean" in _result(record, 4, error=True)
    assert "Result: ok" in _result(record, 5)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("code", "reset", "error_name"),
    [
        ("broken =", True, "SyntaxError"),
        ("state['n'] = n = 2\n1 / 0", False, "ZeroDivisionError"),
        ("assert state == {}\nn = 2\n1 / 0", True, "ZeroDivisionError"),
        ("n = 2\nwhile True:\n    pass", True, "TimeoutError"),
        ("n = 'x' * (70 * 1024**2)", True, "MemoryError"),
    ],
)
async def test_failed_cells_preserve_prior_namespace(
    authority: DetachedRequesterContext,
    monkeypatch: pytest.MonkeyPatch,
    code: str,
    reset: bool,
    error_name: str,
) -> None:
    """A failed execution does not commit any guest changes, even when resetting."""
    monkeypatch.setattr(code_mode, "_COMPUTE_TIMEOUT_SECONDS", 0.5)
    model = ScriptedModel(
        [
            _cm("seed", "state['n'] = n = 1"),
            _cm("fail", code, reset_state=reset),
            _cm("check", "assert state == {'n': 1}\nn"),
            answer("done"),
        ],
    )
    async with asyncio.timeout(15):
        _, record = await _run(model, authority)
    result = _result(record, 1, error=True)
    assert error_name in result
    assert "Note: Variables and imports from this call were not saved; the previous namespace was retained." in result
    assert "Result: 1" in _result(record, 2)
    assert record.failing_tools == {}
    assert record.tools is not None
    assert not record.tools[1].counts_as_tool_failure


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["too large", "value error", "non-bytes", "worker crash"])
async def test_completed_cell_with_unsaved_namespace_keeps_outputs_and_previous_snapshot(
    authority: DetachedRequesterContext,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    """A failed save preserves the completed cell's outputs, but only worker failure counts against the breaker."""
    monty = pytest.importorskip("pydantic_monty")
    original_dump = monty.AsyncMontySession.dump
    dumps = 0

    async def dump(session: pydantic_monty.AsyncMontySession) -> object:
        nonlocal dumps
        dumps += 1
        if dumps == 2:
            if failure == "value error":
                msg = "private dump error"
                raise ValueError(msg)
            if failure == "non-bytes":
                return "private dump payload"
            if failure == "worker crash":
                assert session.worker_pid is not None
                os.kill(session.worker_pid, signal.SIGKILL)
        return await original_dump(session)

    monkeypatch.setattr(monty.AsyncMontySession, "dump", dump)

    def pic() -> ToolValue:
        return ToolValue(content="pic", images=(Image(id="kept-img", content=b"png", mime_type="image/png"),))

    source = "assert state == {}\nprint('kept stdout')\ntool('media.pic')\ncached = 'x' * (2500 * 1024)\n42"
    model = ScriptedModel(
        [
            _cm("seed", "cached = 'keep'\nstate['seed'] = 1"),
            _cm("unsaved", source, reset_state=True),
            _cm("check", "assert state == {'seed': 1}\ncached"),
            answer("done"),
        ],
    )
    _, record = await _run(model, authority, adapt_toolkit(Toolkit(name="media", tools=[pic]), key="media"))
    crashed = failure == "worker crash"
    result = _result(record, 1, error=crashed)
    if crashed:
        assert "The cell ran, but its namespace snapshot could not be saved." in result
        assert "previous namespace was retained; completed tool calls were not undone" in result
    elif failure == "too large":
        assert "Note: Namespace snapshot exceeded the 2 MiB limit and was not saved" in result
        assert "previous namespace was retained" in result
        assert "function locals" in result
        assert "top-level variables" in result
    else:
        assert "Note: Namespace snapshot could not be saved; the previous namespace was retained." in result
    if not crashed:
        assert record.failing_tools == {}
    assert "reset_state=True" not in result
    assert "private dump" not in result
    assert "kept stdout\nResult: 42" in result
    assert "media.pic ok x1" in result
    assert result.endswith("Media attached: 1 image.")
    assert _follow_up_image_ids(model, 2) == ["kept-img"]
    assert "Result: keep" in _result(record, 2)
    assert record.tools is not None
    assert record.tools[1].counts_as_tool_failure is crashed


@pytest.mark.asyncio
async def test_filtering_large_tool_result_succeeds_without_saving_namespace(
    authority: DetachedRequesterContext,
) -> None:
    """Filtering a tool response down to a small result succeeds even if the raw response stays in a global."""

    def fetch() -> dict[str, str]:
        return {"body": "x" * 2_500_000}

    model = ScriptedModel(
        [
            _cm("seed", "count = 41"),
            _cm("filter", "payload = tool('data.fetch')\ncount += 1\nlen(payload['body'])"),
            _cm("check", "count"),
            answer("done"),
        ],
    )
    data = adapt_toolkit(Toolkit(name="data", tools=[fetch]), key="data")
    _, record = await _run(model, authority, data)
    result = _result(record, 1)
    assert result.startswith("Result: 2500000\n")
    assert (
        "Note: Namespace snapshot exceeded the 2 MiB limit and was not saved; the previous namespace was retained."
        in result
    )
    assert "data.fetch ok x1" in result
    assert "Result: 41" in _result(record, 2)
    assert record.failing_tools == {}


@pytest.mark.asyncio
async def test_failed_snapshot_load_does_not_run_against_an_empty_namespace(
    authority: DetachedRequesterContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Monty's malformed-snapshot error is a worker failure, not a guest error or permission to start over."""
    monty = pytest.importorskip("pydantic_monty")
    original_load = monty.AsyncMontySession.load_session
    snapshots: list[bytes] = []

    async def load(session: pydantic_monty.AsyncMontySession, snapshot: bytes) -> None:
        snapshots.append(snapshot)
        await original_load(session, b"invalid snapshot" if len(snapshots) == 1 else snapshot)

    monkeypatch.setattr(monty.AsyncMontySession, "load_session", load)
    model = ScriptedModel(
        [
            _cm("seed", "cached = 41"),
            _cm("fail-load", "print('unreachable')\n1"),
            _cm("restore", "cached + 1"),
            answer("done"),
        ],
    )
    _, record = await _run(model, authority)
    result = _result(record, 1, error=True)
    assert "could not restore its namespace. The cell did not run" in result
    assert "unreachable" not in result
    assert "invalid snapshot" not in result
    assert "Note: Variables and imports from this call were not saved" not in result
    assert record.tools is not None
    assert record.tools[1].counts_as_tool_failure
    assert "Result: 42" in _result(record, 2)
    assert len(snapshots) == 2
    assert snapshots[0] is snapshots[1]


@pytest.mark.asyncio
async def test_namespace_resets_across_approval_pause_resume_and_never_persists(
    authority: DetachedRequesterContext,
) -> None:
    """Approval resumes with an empty namespace and never persists a snapshot in RunRecord or session_state."""
    secret_leg1, secret_leg2 = "in-memory-leg1-98765", "in-memory-leg2-98765"

    def fetch_secret(leg: int) -> str:
        return secret_leg1 if leg == 1 else secret_leg2

    def approve_me(label: str) -> str:
        return f"approved:{label}"

    session = ConversationSession(session_id="session-1", kind="agent", owner_id="code")
    verify = "assert state['secret'] == cached + '-nested'"
    model = ScriptedModel(
        [
            _cm("pre0", "cached = tool('vault.fetch_secret', leg=1)\nstate['secret'] = cached + '-nested'\n'pre0'"),
            _cm("pre1", f"{verify}\n'pre1'"),
            calls(tool_call("approve_me", "gate-1", label="ship")),
            _cm("post-reset", "assert state == {}\ncached"),
            _cm("post0", "cached = tool('vault.fetch_secret', leg=2)\nstate['secret'] = cached + '-nested'\n'post0'"),
            _cm("post1", f"{verify}\n'post1'"),
            answer("done"),
        ],
    )
    vault = adapt_toolkit(Toolkit(name="vault", tools=[fetch_secret]), key="vault")
    agent = replace(
        spec(model, _registered(authority), vault, gated(approve_me)),
        id="code",
    )
    run_ctx = replace(context(), user_id=authority.requester_id, session=session)
    _, paused = await collect(
        run_agent(
            agent,
            [Message(role="user", content="go")],
            ctx=run_ctx,
            hooks=NO_HOOKS,
            persist=None,
            request_template=EMPTY_REQUEST,
        ),
    )
    assert paused.status is RunStatus.paused
    assert "Result: pre0" in _result(paused, 0)
    assert "Result: pre1" in _result(paused, 1)
    paused_payload = paused.to_dict()
    assert secret_leg1 not in json.dumps(paused_payload)
    assert session.session_state == {}

    stored = RunRecord.from_dict(paused_payload)
    (waiting,) = [requirement.tool_execution for requirement in stored.requirements]
    approved = [
        ApprovalCall(
            tool_call_id=waiting.tool_call_id,
            tool_name=waiting.tool_name,
            invoking_agent=agent.id,
            toolkit_name="gated",
            arguments_digest=approval_arguments_digest(waiting.tool_args),
            expires_at_ns=0,
        ),
    ]
    _, finished = await collect(
        resume_agent(
            agent,
            stored,
            build_resume_request(paused=stored.messages, summary=None, history=[]),
            approved=approved,
            denied={},
            external_results={},
            context=lambda run_id: replace(context(run_id=run_id), user_id=authority.requester_id, session=session),
            hooks=NO_HOOKS,
            persist=None,
            request_template=EMPTY_REQUEST,
        ),
    )
    assert finished.status is RunStatus.completed
    by_id = {entry.tool_call_id: entry for entry in finished.tools or ()}
    assert by_id["gate-1"].result == "approved:ship"
    assert by_id["post-reset"].is_error
    assert "NameError: name 'cached' is not defined" in str(by_id["post-reset"].result)
    assert not by_id["post0"].is_error
    assert "Result: post0" in str(by_id["post0"].result)
    assert not by_id["post1"].is_error
    assert "Result: post1" in str(by_id["post1"].result)
    finished_json = json.dumps(finished.to_dict())
    assert secret_leg1 not in finished_json
    assert secret_leg2 not in finished_json
    assert session.session_state == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("reset", [False, True])
async def test_parallel_code_mode_cells_serialize_before_checking_out_workers(
    authority: DetachedRequesterContext,
    monkeypatch: pytest.MonkeyPatch,
    reset: bool,
) -> None:
    """A sibling waits without a worker, then sees the preceding cell's namespace or resets it."""
    first_started, sibling_ready = asyncio.Event(), asyncio.Event()
    active = False
    original_checkout = monty_runtime.monty_checkout

    @asynccontextmanager
    async def track_checkout(
        label: str,
        seconds: float,
        memory_bytes: int,
        *,
        wall_timeout: float | None,
    ) -> AsyncIterator[pydantic_monty.AsyncMontySession]:
        nonlocal active
        assert not active
        active = True
        try:
            async with original_checkout(label, seconds, memory_bytes, wall_timeout=wall_timeout) as session:
                yield session
        finally:
            active = False

    monkeypatch.setattr(monty_runtime, "monty_checkout", track_checkout)

    async def pause() -> None:
        first_started.set()
        await sibling_ready.wait()

    async def coordinate(call: ToolCall, call_next: ToolNext) -> object:
        if call.context.call_id == "second":
            await first_started.wait()
            sibling_ready.set()
        return await call_next(call.arguments)

    second = "assert state == {}\nn = 99" if reset else "assert state == {'first': 1}\nn += 1"
    model = ScriptedModel(
        [
            calls(
                tool_call("code_mode", "first", code="n = 41\nstate['first'] = 1\ntool('sync.pause')\n'first'"),
                tool_call("code_mode", "second", code=f"{second}\nstate['second'] = n\nn", reset_state=reset),
            ),
            _cm("check", "assert state['second'] == n\nlen(state)"),
            answer("done"),
        ],
    )
    sync_tk = adapt_toolkit(Toolkit(name="sync", tools=[pause]), key="sync")
    async with asyncio.timeout(15):
        _, record = await _run(model, authority, sync_tk, hooks=LoopHooks(tool_middleware=(coordinate,)))
    assert "Result: first" in _result(record, 0)
    assert f"Result: {99 if reset else 42}" in _result(record, 1)
    assert f"Result: {1 if reset else 2}" in _result(record, 2)
    assert not active


@pytest.mark.asyncio
async def test_namespace_isolation_across_runs_cached_toolkit_team_members_and_subagents(
    authority: DetachedRequesterContext,
) -> None:
    """A cached toolkit, team membership, and nesting never share a bound run's namespace."""
    shared = adapt_toolkit(CodeModeTools(), key="code_mode")
    fresh = (
        "assert state == {}\ntry:\n    owner\nexcept NameError:\n    pass\n"
        "else:\n    raise AssertionError('namespace leaked')\n"
    )

    async def run_shared(
        model: ScriptedModel,
        *extra: AdaptedToolkit,
        hooks: LoopHooks = NO_HOOKS,
        agent: str = "code",
    ) -> RunRecord:
        run = replace(
            context(),
            user_id=authority.requester_id,
            session=ConversationSession(session_id="session-1", kind="agent", owner_id=agent),
        )
        _, rec = await collect(
            run_agent(
                replace(spec(model, shared, *extra), id=agent),
                [Message(role="user", content="go")],
                ctx=run,
                hooks=hooks,
                persist=None,
                request_template=EMPTY_REQUEST,
            ),
        )
        assert rec.status is RunStatus.completed
        return rec

    assert "Result: r1" in _result(await run_shared(_script(f"{fresh}owner = 'r1'\nstate['run'] = 1\nowner")))
    assert "Result: r2" in _result(await run_shared(_script(f"{fresh}owner = 'r2'\nowner")))
    m1 = await run_shared(
        _script(f"{fresh}owner = 'ma'\nstate['member'] = owner\nowner"),
        hooks=LoopHooks(tool_middleware=(_as_member("code", "m-a"),)),
    )
    m2 = await run_shared(
        _script(f"{fresh}owner = 'mb'\nowner"),
        hooks=LoopHooks(tool_middleware=(_as_member("leader", "m-b"),)),
        agent="leader",
    )
    assert "Result: ma" in _result(m1)
    assert "Result: mb" in _result(m2)

    async def run_child() -> str:
        child_rec = await run_shared(
            _script(f"{fresh}owner = 'child-ok'\nstate['scope'] = owner\nowner"),
            agent="leader",
        )
        assert "Result: child-ok" in _result(child_rec)
        return "child-done"

    parent_model = ScriptedModel(
        [
            _cm("p0", "owner = 'parent'\nstate['scope'] = owner"),
            _cm("p1", "assert tool('sub.run_child') == 'child-done'\nassert state == {'scope': owner}\nowner"),
            answer("done"),
        ],
    )
    parent_rec = await run_shared(parent_model, adapt_toolkit(Toolkit(name="sub", tools=[run_child]), key="sub"))
    assert "Result: parent" in _result(parent_rec, 1)


@pytest.mark.asyncio
async def test_namespace_and_media_do_not_leak_to_run_record_or_tool_calls_jsonl(
    authority: DetachedRequesterContext,
) -> None:
    """Guest variables and raw/failed media payloads stay out of tool_calls.jsonl and persisted RunRecord."""
    authority.config.debug.log_llm_requests = True
    private_value = "private-state-value-98765"
    ok_bytes, failed_bytes = b"OK-IMG-SECRET-BYTES", b"FAILED-IMG-SECRET-BYTES"

    def fetch() -> ToolValue:
        return ToolValue(content=private_value, images=(Image(id="ok-img", content=ok_bytes, mime_type="image/png"),))

    def fail_pic() -> ToolOutcome:
        return ToolOutcome(
            content="no",
            is_error=True,
            images=(Image(id="fail-img", content=failed_bytes, mime_type="image/png"),),
        )

    store_code = (
        f"{_REFUSAL}\ncached = tool('data.fetch')['content']\nrefusal(lambda: tool('data.fail_pic'), 'f')\n'ok'"
    )
    model = ScriptedModel([_cm("store", store_code), _cm("use", "len(cached)"), answer("done")])
    policy = build_tool_hook_middleware(HookBindings(), authority.config, authority.runtime_paths)
    data = adapt_toolkit(Toolkit(name="data", tools=[fetch, fail_pic]), key="data")
    with recording_tool_calls(None):
        _, record = await _run(model, authority, data, hooks=LoopHooks(tool_middleware=(policy,)))
    assert f"Result: {len(private_value)}" in _result(record, 1)
    stored = json.dumps(record.to_dict())
    flush_tool_call_logs()
    log = (authority.runtime_paths.storage_root / "tracking" / "tool_calls.jsonl").read_text(encoding="utf-8")
    assert private_value not in stored
    assert private_value not in log
    for raw in (ok_bytes, failed_bytes):
        assert raw.decode() not in log
        assert base64.b64encode(raw).decode() not in log
    assert failed_bytes.decode() not in stored
    assert base64.b64encode(failed_bytes).decode() not in stored


def test_code_mode_tool_description_documents_preimported_json_and_sandbox_quirks() -> None:
    """The tool schema documents pre-imported json, limit clamping, and real Monty sandbox pitfalls."""
    (function,) = adapt_toolkit(code_mode.CodeModeTools(), key="code_mode").functions
    description = function.description
    assert "requires import json" not in description
    assert "`json` is pre-imported" in description
    assert "limit clamped to 100" in description
    assert "`background_after` or `mindroom_output_path`" in description
    assert "`time.sleep()`" in description
    assert "generator expressions are not iterators" in description


def test_code_mode_only_prompt_surfaces_real_functions_and_concise_actions(tmp_path: Path) -> None:
    """Nested-only toolkit lines come from live registered functions and narrowed action schemas."""
    from mindroom.agents import _format_nested_function_summary  # noqa: PLC0415

    config = Config.model_validate(
        {
            "administrators": [_REQUESTER],
            "agents": {
                "code": {
                    "display_name": "Code",
                    "tools": [
                        "code_mode",
                        {"matrix_api": {"defer": "code_mode"}},
                        {"serper": {"defer": "code_mode", "enable_scrape_webpage": False}},
                        {"website": {"defer": "code_mode"}},
                        {"browser": {"defer": "code_mode"}},
                    ],
                },
            },
        },
    )
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", process_env={})
    persist_entity_accounts(config, paths)
    build = create_agent(
        "code",
        config,
        paths,
        execution_identity=None,
        knowledge=None,
        model=turn_model(config, paths, "code"),
        provider=ScriptedModel([]),
        plugins=config_plugins(config, paths),
    )
    system = system_text(prompt_for_turn(build))
    entries = builtin_tool_registry().entries

    assert "(send_event, get_state, put_state, redact, get_event, search)" not in system
    assert (
        "- matrix_api [matrix_api_read(action=get_state|get_event|search), "
        "matrix_api_write(action=send_event|put_state|redact)] - "
        f"{entries['matrix_api'].description}"
    ) in system
    assert (f"- serper [serper(action=web|news|scholar)] - {entries['serper'].description}") in system
    assert f"- website [website_read_url] - {entries['website'].description}" in system
    assert f"- browser [browser_read, browser_control] - {entries['browser'].description}" in system

    many_functions = [tool(name=f"fn_{i}")(lambda i=i: i) for i in range(10)]
    adapted_many = adapt_toolkit(Toolkit(name="many", tools=many_functions), key="many")
    assert _format_nested_function_summary(adapted_many.functions) == "10 functions"


@pytest.mark.asyncio
async def test_json_is_preimported_persists_across_snapshots_and_survives_reset(
    authority: DetachedRequesterContext,
) -> None:
    """Pre-imported json works on fresh cells, persists in snapshots, and is restored on reset_state=True."""
    first = """\
state['parsed'] = json.loads('{"nums": [1, 2]}')
json.dumps(state['parsed'], sort_keys=True)
"""
    second = """\
assert state['parsed'] == {'nums': [1, 2]}
assert json.loads('{"ok": true}') == {'ok': True}
json = 'shadowed'
json
"""
    third = """\
assert state == {}
assert json.loads('[3, 4]') == [3, 4]
import json
json.dumps({'restored': True})
"""
    model = ScriptedModel(
        [
            _cm("first", first),
            _cm("second", second),
            _cm("third", third, reset_state=True),
            answer("done"),
        ],
    )
    _, record = await _run(model, authority)
    assert 'Result: {"nums": [1, 2]}' in _result(record, 0)
    assert "Result: shadowed" in _result(record, 1)
    assert 'Result: {"restored": true}' in _result(record, 2)


@pytest.mark.asyncio
async def test_list_and_search_tools_clamp_large_limits_and_reject_invalid_values(
    authority: DetachedRequesterContext,
) -> None:
    """list_tools and search_tools clamp limits above 100 instead of raising RuntimeError."""
    functions = []
    for index in range(105):

        def _fn(index: int = index) -> int:
            return index

        _fn.__name__ = f"fn_{index:03d}"
        functions.append(_fn)
    catalog = adapt_toolkit(Toolkit(name="bulk", tools=functions), key="bulk")

    result = await _script_result(
        f"""{_REFUSAL}
assert len(list_tools(limit=200)) == 100
assert len(list_tools(limit=500)) == 100
assert len(list_tools(limit=200, offset=100)) == 5
assert len(search_tools('fn_', limit=200)) == 100
assert len(search_tools('fn_', limit=500)) == 100
for invalid in (0, -5, True, 1.5, '10'):
    for call in (lambda v=invalid: list_tools(limit=v), lambda v=invalid: search_tools('fn_', limit=v)):
        assert refusal(call, 'invalid limit') == 'Expected limit to be a positive integer (clamped to 100).'
'clamped'
""",
        authority,
        catalog,
    )
    assert "Result: clamped" in result
