"""Roomless workflows through the supervised shim, loopback gateways, and real tool and model paths."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from contextlib import AsyncExitStack, asynccontextmanager, closing, nullcontext
from dataclasses import replace
from functools import partial
from tempfile import TemporaryDirectory
from threading import Event, get_ident
from time import monotonic
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit
from uuid import uuid4

import httpx
import nio
import pytest
import pytest_asyncio

from mindroom import headless, logging_config
from mindroom.agent_loop.spec import RunContext
from mindroom.budgets.run_budget import (
    current_run_cost_budget,
    current_wall_time_budget,
    lookup_workflow_budget_binding,
    run_cost_budget_scope,
)
from mindroom.config.models import TOOL_PRESETS
from mindroom.constants import resolve_runtime_paths
from mindroom.custom_tools import workflow as workflow_tools
from mindroom.custom_tools.workflow import _detached_store, _resumption
from mindroom.delegation.lifecycle import running_child_id
from mindroom.file_locks import advisory_file_lock
from mindroom.headless import (
    HeadlessConfigError,
    HeadlessRun,
    HeadlessSession,
    HeadlessWorkflowResult,
    RunCostBudget,
    WallTimeBudget,
    run_turn,
    run_workflow,
    validate_config,
)
from mindroom.headless_runtime import config as _headless_config
from mindroom.headless_runtime import workflow as _headless_workflow
from mindroom.headless_runtime.workflow import _Owner
from mindroom.hooks.decorators import hook
from mindroom.hooks.types import EVENT_TOOL_RESULT_TRANSFORM
from mindroom.llm.messages import is_context_gauge_message
from mindroom.llm.provider import ModelIdentity
from mindroom.llm.request_context import current_llm_request_log_context
from mindroom.providers import model_http_client
from mindroom.runtime_resolution import resolve_agent_storage
from mindroom.script_runs.broker import ScriptToolBroker
from mindroom.script_runs.manager import ScriptRunManager, ScriptRunManagerError
from mindroom.script_runs.models import TERMINAL_SCRIPT_RUN_STATES, ScriptRunRecord
from mindroom.script_runs.store import ScriptRunStore
from mindroom.script_runs.worker_client import ScriptWorkerClient
from mindroom.session_storage.types import ConversationSession
from mindroom.shell.supervisor import background_script_supervision_supported
from mindroom.tool_system.agent_tool_calls import PreparedAgentToolCatalog
from mindroom.tool_system.context_scope import get_detached_requester_context
from mindroom.tool_system.plugins import config_plugins
from mindroom.tool_system.runtime_context import DetachedToolRuntime, tool_execution_scope
from mindroom.tool_system.worker_routing import ToolExecutionIdentity
from mindroom.turn_restrictions import AUTOMATION_WRITE_CAPABILITY, SLACK_WRITE_CAPABILITY, TurnRestrictions
from mindroom.workflow_constants import workflow_agent_scratch_dir
from mindroom.workflow_runs import agent_nodes, nodes
from mindroom.workflow_runs.engine import WorkflowEngine
from mindroom.workflow_runs.limits import WorkflowLimits
from mindroom.workflow_runs.models import (
    TERMINAL_RUN_STATES,
    NodeRequest,
    WorkflowNodeState,
    WorkflowRunState,
    new_workflow_run_id,
)
from mindroom.workflow_runs.peers import NodeRef, peek_unread
from mindroom.workflow_runs.recovery import recover_runs
from mindroom.workflow_runs.start import reserve_workflow
from mindroom.workflow_runs.store import WorkflowRunStore, WorkflowRunStoreError, open_workflow_run_store
from tests.budget_helpers import COUNT_SCHEMA, budget_monitor_with_spend, priced_model
from tests.fakes.scripted_model import Await, ScriptedModel, answer, calls, tool_call, usage
from tests.fakes.summary_model import formatted_summary
from tests.listener_helpers import record_listener_sockets
from tests.providers.golden_support import Wire
from tests.support.plugins import publish_hook_plugin
from tests.support.postgres import postgres_schema_target
from tests.support.turn_mocks import install_model_providers
from tests.test_headless import (
    _header_config,
    _last_tool_result,
    _path_options,
    _plugin,
    _Reply,
    _run_headers,
    _wire_reply,
)
from tests.test_headless_mcp_minimal import (  # noqa: F401
    _assert_process_gone,
    _cli,
    _config,
    _forbidden,
    _stdio,
    mcp_script,
)
from tests.test_workflow_run_store import _node
from tests.workflow_helpers import tool_args, workflow_stack

if TYPE_CHECKING:
    import socket
    from collections.abc import AsyncIterator, Callable
    from pathlib import Path

    import httpx2

    from mindroom.config.database import ResolvedStoreDatabase
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.hooks.context import ToolResultTransformContext
    from mindroom.tool_jobs.runtime import JobSpec
    from mindroom.tool_system.plugins import ConfigPlugins
    from mindroom.tool_system.runtime_context import DetachedRequesterContext
    from mindroom.workflow_runs.engine import ResumeAccess
    from mindroom.workflow_runs.models import WorkflowRun
    from tests.workflow_helpers import WorkflowStack

pytestmark = pytest.mark.skipif(not background_script_supervision_supported(), reason="Requires process supervision.")


_REVIEWER_SOURCE = """
from mindroom.workflow import agent, send

def main(args):
    send("reviewer", "Review the appendix")
    return agent("Review the draft", name="reviewer", minimal=args["minimal"])
"""


def _inline_write(call_id: str, action: str, /, **arguments: object) -> dict[str, Any]:
    """Ask a managed workflow for its report instead of handing off its job."""
    return tool_call("workflow_write", call_id, action=action, background_after=30, **arguments)


def _unread_reviewer_mail(storage: Path, result: WorkflowRun) -> list[str]:
    (node,) = [node for node in result.nodes if node.name == "reviewer"]
    reader = NodeRef(node.key, node.generation, "reviewer")
    with (
        closing(WorkflowRunStore(storage / "control_state" / "workflow_runs" / "workflow_runs.sqlite3")) as store,
        peek_unread(store, result.run_id, reader, ("reviewer", "*")) as unread,
    ):
        return [mail["text"] for _, mail in unread]


@pytest.fixture(autouse=True)
def _roomless(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(nio.AsyncClient, "__init__", _forbidden)
    monkeypatch.setattr(logging_config, "_library_logging", False)
    monkeypatch.setenv("MINDROOM_SANDBOX_EXECUTION_MODE", "local")


@pytest.mark.asyncio
async def test_headless_attempt_recovery_rebinds_restrictions_for_cli_catalog(tmp_path: Path) -> None:
    """A recovered detached attempt and the CLI catalog it prepares keep both saved and live denials."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path)
    config = validate_config(_config("workflow"), agent="coder", storage=tmp_path, workflow=True)
    requester, session_id = "@alice:localhost", "headless:" + "1" * 32
    identity = ToolExecutionIdentity("headless", "coder", requester, None, None, None, session_id)
    automation = TurnRestrictions(frozenset({AUTOMATION_WRITE_CAPABILITY}))
    slack = TurnRestrictions(frozenset({SLACK_WRITE_CAPABILITY}))
    plugins = config_plugins(config, paths)
    async with AsyncExitStack() as stack:
        scope = headless._requester_context(config, paths, identity, plugins=plugins)
        requester_context = await stack.enter_async_context(scope)
        authority = replace(requester_context, turn_restrictions=automation)
        detached = DetachedToolRuntime(authority, identity)
        store = stack.enter_context(closing(WorkflowRunStore(tmp_path / "workflow.sqlite3")))
        owner = _Owner(detached, store)
        scripts = ScriptRunStore(paths)
        broker = ScriptToolBroker(store=scripts, runtime_resolver=owner)
        engine = WorkflowEngine(
            store,
            ScriptRunManager(scripts, broker, ScriptWorkerClient(), None, ""),
            broker,
            runtime_paths=paths,
        )
        engine.owner_access = owner.authorize
        root = await reserve_workflow(WorkflowLimits(), engine, detached, "inline:root", {"source": "pass"})
        attempt = scripts.create_run(
            ScriptRunRecord(
                run_id="script-1",
                agent_name=root.agent_name,
                owner_user_id=root.owner_user_id,
                room_id=root.room_id,
                source_digest=root.source_digest,
                grants=(),
                token_hash="digest",  # noqa: S106
                execution_identity=root.execution_identity,
                workflow_run_id=root.run_id,
                local_unsafe=True,
                turn_restrictions=root.turn_restrictions,
            ),
        )
        root = store.update_run(root.run_id, root.epoch, state=WorkflowRunState.RUNNING, script_run_id=attempt.run_id)
        owner.run_id = root.run_id
        assert engine.authorize(root) is detached
        owner.context = replace(detached, authority=replace(authority, turn_restrictions=slack))
        rebound = owner.resolve(ScriptRunStore(paths).get_run(attempt.run_id), correlation_id="call")
        expected = TurnRestrictions(automation.denied | slack.denied)
        assert rebound.turn_restrictions == expected
        assert rebound.correlation_id == "call"
        admitted = engine.authorize(root)
        assert isinstance(admitted, DetachedToolRuntime)
        assert admitted.turn_restrictions == expected

        catalog = PreparedAgentToolCatalog(
            run=RunContext(
                run_id="run",
                user_id=requester,
                session=ConversationSession(session_id=session_id, kind="agent", owner_id="coder"),
            ),
            authority=rebound,
            store=None,
            middleware=(),
            max_tool_calls_per_turn=None,
        )
        with tool_execution_scope(owner.context), catalog.tool_scope():
            assert get_detached_requester_context() == rebound.authority


@pytest.mark.asyncio
@pytest.mark.parametrize("form", ["path", "absolute", "relative", "tilde", "storage", "config_dir", "workdir"])
async def test_run_workflow_accepts_path_forms(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    form: str,
    workflow_database: ResolvedStoreDatabase,
) -> None:
    """Workflow tools use the resolved workdir, config-relative plugins load, and state is stored at the given root."""
    config_dir = tmp_path / "cfg"
    config_dir.mkdir()
    _plugin(config_dir)
    config = _config("workflow", "shell")
    config["plugins"] = [{"path": "./plugin", "required": True}]
    if workflow_database.backend == "postgres":
        assert workflow_database.database_url is not None
        monkeypatch.setenv("MINDROOM_DATABASE_URL", workflow_database.database_url)
        config["workflow_runs"] = {"backend": "postgres", "postgres_schema": workflow_database.postgres_schema}
    result = await run_workflow(
        config,
        agent="coder",
        source="from mindroom.workflow import shell\n\ndef main(args):\n    return shell('pwd').output.strip()\n",
        **_path_options(tmp_path, monkeypatch, form),
    )
    assert (result.state, result.result, result.error) == (WorkflowRunState.COMPLETED, str(tmp_path), None)
    database_path = tmp_path / "storage" / "control_state" / "workflow_runs" / "workflow_runs.sqlite3"
    assert database_path.is_file() is (workflow_database.backend == "sqlite")
    with closing(WorkflowRunStore.from_database(workflow_database, sqlite_path=database_path)) as store:
        assert store.get_run(result.run_id).result == str(tmp_path)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "shell_options",
    [{}, {"sandbox": False}, {"mount_read_only": False}],
    ids=["default", "sandbox-off", "mount-read-only-off"],
)
async def test_standalone_workflow_shell(tmp_path: Path, shell_options: dict[str, bool]) -> None:
    """The real shim runs a local shell, including when sandbox options are explicitly disabled."""
    result = await run_workflow(
        _config("workflow", "shell"),
        agent="coder",
        storage=tmp_path / "storage",
        workdir=tmp_path,
        args={"key": "result", "shell_options": shell_options},
        max_wall_seconds=12,
        source="""
from mindroom.workflow import shell, state

def main(args):
    state.set(args["key"], shell("pwd", **args["shell_options"]).output.strip())
    return state.get(args["key"])
""",
    )
    assert (result.state, result.result, result.error) == (WorkflowRunState.COMPLETED, str(tmp_path.resolve()), None)


@pytest.mark.asyncio
async def test_workflow_sdk_shared_state_versions(tmp_path: Path) -> None:
    """The real script gateway supports CAS while plain SDK reads and writes keep their return values."""
    storage = tmp_path / "storage"
    run = await run_workflow(
        _config("workflow"),
        agent="coder",
        storage=storage,
        workdir=tmp_path,
        source="""
from mindroom.workflow import WorkflowError, state

def main(args):
    key = "count"
    assert state.get(key, 42) == 42
    assert state.get_versioned(key) == {"found": False, "value": None, "version": 0}
    assert state.set(key, 7, expected_version=3) == {
        "key": key, "saved": False, "conflict": True, "version": 0,
    }
    try:
        state.set(key, 7, expected_version=True)
    except WorkflowError as exc:
        assert "non-negative integer" in str(exc)
    else:
        raise AssertionError("bool was accepted")
    assert state.set(key, None) is None
    assert state.get(key, 42) is None
    entry = state.get_versioned(key)
    assert entry == {"found": True, "value": None, "version": 1}
    assert state.set(key, 7, expected_version=entry["version"]) == {"key": key, "saved": True, "version": 2}
    return state.get_versioned(key)
""",
    )
    assert (run.state, run.result, run.error) == (
        WorkflowRunState.COMPLETED,
        {"found": True, "value": 7, "version": 2},
        None,
    )
    with closing(WorkflowRunStore(storage / "control_state" / "workflow_runs" / "workflow_runs.sqlite3")) as store:
        nodes = store.nodes(run.run_id)
    assert [node.request for node in nodes if node.kind == "state" and "value" in node.request] == [
        {"op": "set_versioned", "key": "count", "value": 7, "expected_version": 3},
        {"op": "set_versioned", "key": "count", "value": 7, "expected_version": True},
        {"op": "set", "key": "count", "value": None},
        {"op": "set_versioned", "key": "count", "value": 7, "expected_version": 1},
    ]


def _lineage(run: HeadlessRun) -> dict[str, str]:
    assert run.workflow_run_id is not None
    assert run.workflow_node_key is not None
    return {
        **_run_headers(run),
        "x-workflow": run.workflow_run_id,
        "x-node": run.workflow_node_key,
        "x-label": run.workflow_node_label or "-",
        "x-name": run.workflow_node_name or "-",
    }


def _provider(
    monkeypatch: pytest.MonkeyPatch,
    respond: Callable[[httpx2.Request], _Reply],
) -> Wire:
    wire = Wire(lambda request: _wire_reply("chat", respond(request), len(wire.requests)))
    monkeypatch.setattr(model_http_client, "_loop_client", lambda: wire.client)
    return wire


@pytest.mark.asyncio
async def test_detached_workflow_agent_uses_owner_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A detached workflow agent chooses the fallback model when its owner's budget is spent."""
    config = _config("workflow")
    models = _header_config("chat")["models"]
    models["fallback"] = {**models["default"], "id": "budget-fallback"}
    models["default"]["pricing"] = {"input": 1, "output": 1}
    config["models"] = models
    config["budgets"] = {"monthly_limit_usd": 1, "fallback_model": "fallback"}

    requester_context = headless._requester_context

    @asynccontextmanager
    async def with_budget_monitor(
        validated: Config,
        paths: RuntimePaths,
        identity: ToolExecutionIdentity,
        *,
        plugins: ConfigPlugins,
    ) -> AsyncIterator[DetachedRequesterContext]:
        async with requester_context(validated, paths, identity, plugins=plugins) as context:
            monitor = budget_monitor_with_spend(paths, {context.requester_id: 2.0})
            yield replace(context, budget_monitor=monitor)

    monkeypatch.setattr(headless, "_requester_context", with_budget_monitor)
    wire = _provider(monkeypatch, lambda _: "child answer")
    async with wire.client:
        result = await run_workflow(
            config,
            agent="coder",
            storage=tmp_path,
            requester_id="@alice:localhost",
            source='from mindroom.workflow import agent\ndef main(args): return agent("Answer")',
            max_wall_seconds=10,
        )

    assert (result.state, result.result) == (WorkflowRunState.COMPLETED, "child answer"), result.error
    [request] = wire.requests
    assert json.loads(request.content)["model"] == "budget-fallback"


@pytest.mark.asyncio
async def test_detached_workflow_agent_inherits_owner_correlation_and_tool_filter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The node's model request keeps its workflow owner's correlation and restricted tool surface."""
    correlation_id = "workflow-correlation"
    correlations: list[object] = []
    authorize = _Owner.authorize

    def filtered_owner(owner: _Owner, run: WorkflowRun) -> ResumeAccess:
        context = authorize(owner, run)
        assert isinstance(context, DetachedToolRuntime)
        # Supply a live filter after admission: a filtered turn cannot start a workflow.
        return replace(
            context,
            correlation_id=correlation_id,
            tool_function_filter=lambda function: function.name != "calculate",
        )

    async def capture_correlation() -> None:
        correlations.append(current_llm_request_log_context().get("correlation_id"))

    monkeypatch.setattr(_Owner, "authorize", filtered_owner)
    model = ScriptedModel([[Await(capture_correlation), *answer("child answer")]])
    install_model_providers(monkeypatch, {"default": model})
    result = await run_workflow(
        _config("workflow", "file", "calculator"),
        agent="coder",
        storage=tmp_path,
        source='from mindroom.workflow import agent\ndef main(args): return agent("Answer")',
        max_wall_seconds=10,
    )
    assert (result.state, result.result) == (WorkflowRunState.COMPLETED, "child answer"), result.error
    [request] = model.requests
    names = {tool.name for tool in request.tools}
    assert (correlations, "calculate" in names) == ([correlation_id], False)
    assert "read_file" in names


@pytest.mark.asyncio
async def test_headless_workflow_tool_receives_the_active_send_correlation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Workflow execution gets the current send's correlation through its detached owner context."""
    correlations: list[tuple[str | None, object]] = []
    target = "prepare_workflow_job"
    prepare_job = getattr(headless, target)

    def prepare(context: DetachedToolRuntime, *args: Any, **kwargs: Any) -> JobSpec:  # noqa: ANN401 - Test spy.
        correlations.append((context.correlation_id, current_llm_request_log_context().get("correlation_id")))
        return prepare_job(context, *args, **kwargs)

    monkeypatch.setattr(headless, target, prepare)
    scripted = ScriptedModel(
        [calls(tool_call("workflow_write", "start", action="start", source="pass")), answer("Done")],
    )
    install_model_providers(monkeypatch, {"default": scripted})
    result = await run_turn(_config("workflow"), agent="coder", storage=tmp_path, prompt="Start a workflow")

    assert result.completed
    [(owner_id, turn_id)] = correlations
    assert owner_id
    assert owner_id == turn_id


@pytest.mark.asyncio
@pytest.mark.parametrize("explicit_storage", [False, True], ids=["temporary", "explicit"])
async def test_headless_workflow_tool_uses_postgres_only_with_explicit_storage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    postgres_journal_url: str,
    *,
    explicit_storage: bool,
) -> None:
    """A temporary session keeps its workflow rows beside its invocation-owned recovery markers."""
    target = postgres_schema_target(postgres_journal_url, prefix="workflow_session")
    monkeypatch.setenv("MINDROOM_DATABASE_URL", target.database_url)
    monkeypatch.setattr(_headless_config, "TemporaryDirectory", partial(TemporaryDirectory, dir=tmp_path))
    config = _config("workflow") | {"workflow_runs": {"backend": "postgres", "postgres_schema": target.schema}}
    model = ScriptedModel(
        [
            calls(
                _inline_write(
                    "start",
                    "start",
                    source="def main(args): return 42",
                ),
            ),
            answer("Done"),
        ],
    )
    install_model_providers(monkeypatch, {"default": model})
    async with HeadlessSession(config, agent="coder", storage=tmp_path if explicit_storage else None) as session:
        assert (await session.send("Start a workflow")).completed
        outcome = json.loads(_last_tool_result(model.requests[-1]))
        assert (outcome["status"], outcome["report"]) == ("completed", 42)
        local_databases = list(tmp_path.rglob("workflow_runs.sqlite3"))
        if explicit_storage:
            assert local_databases == []
            store = WorkflowRunStore.from_database(target.store_database(), sqlite_path=tmp_path / "unused.sqlite3")
        else:
            (database,) = local_databases
            store = WorkflowRunStore(database)
        with closing(store):
            assert store.is_postgres is explicit_storage
            assert store.get_run(outcome["run_id"]).result == 42
    if not explicit_storage:
        assert not list(tmp_path.iterdir())


@pytest.mark.asyncio
@pytest.mark.parametrize("saved", [False, True], ids=["inline", "saved"])
async def test_workflow_calls_and_session_peers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    saved: bool,
) -> None:
    """Saved sources resolve in the workspace; a session retains its child, but each turn has its own node."""
    config = _config("workflow", "shell", "file")
    config["models"] = _header_config("chat")["models"]
    storage, workdir = tmp_path / "storage", tmp_path / "work"
    workdir.mkdir()
    source = """
from mindroom.workflow import agent, inbox, parallel, send, shell, spawn, state, tool

def main(args):
    dev = spawn("developer")
    send("developer", "A note from the script")
    state.set("status", args["status"])
    first, other = parallel([lambda: dev.ask("read mail"), lambda: agent("draft", name="draft")])
    second = dev.ask("send mail")
    file = tool("filesystem", "read_file", path="marker.txt")
    return [first, other, second, inbox()["messages"][0]["text"], state.get("status"), file,
            shell("pwd").output.strip()]
"""
    options = {"source": source}
    if saved:
        paths = resolve_runtime_paths(config_path=storage / "config.yaml", storage_path=storage)
        validated = validate_config(config, agent="coder", storage=storage, workflow=True)
        workspace = resolve_agent_storage("coder", validated, paths, execution_identity=None).workspace(
            validated,
            paths,
        )
        (workspace.root / "workflows").mkdir(parents=True)
        (workspace.root / "workflows" / "review.py").write_text(source)
        (workdir / "workflows").mkdir()
        (workdir / "workflows" / "review.py").write_text("raise RuntimeError('wrong source')")
        options = {"name": "review"}
    (workdir / "marker.txt").write_text("read from workdir")

    def respond(request: httpx2.Request) -> _Reply:
        body = json.loads(request.content)
        assert "ask_user" not in {tool["function"]["name"] for tool in body["tools"]}
        assert "workflow_write" not in {tool["function"]["name"] for tool in body["tools"]}
        if request.headers["x-name"] == "draft":
            return "draft ready"
        prompt = [m["content"] for m in body["messages"] if m["role"] == "user"][-1]
        last = body["messages"][-1]
        if "send mail" in prompt:
            return "mail sent" if last["role"] == "tool" else ("send_peer_message", {"to": "script", "text": "hello"})
        if last["role"] == "tool":
            assert json.loads(last["content"]) == {"messages": []}
            return "mail read"
        assert "A note from the script" in last["content"]
        return ("read_peer_messages", {})

    wire = _provider(monkeypatch, respond)
    async with wire.client:
        result = await run_workflow(
            config,
            agent="coder",
            storage=storage,
            workdir=workdir,
            args={"status": "reviewing"},
            request_headers=_lineage,
            max_wall_seconds=15,
            **options,
        )
    assert (result.state, result.error) == (WorkflowRunState.COMPLETED, None), result
    assert isinstance(result.result, list)
    assert result.result[:5] == ["mail read", "draft ready", "mail sent", "hello", "reviewing"]
    assert "read from workdir" in str(result.result[5])
    assert result.result[6] == str(workdir.resolve())
    turns = [req.headers for req in wire.requests if req.headers["x-name"] == "developer"]
    assert len({hdr["x-run"] for hdr in turns}) == 1
    assert len({hdr["x-node"] for hdr in turns}) == 2
    assert all(hdr["x-depth"] == "1" for hdr in turns)
    assert result.usage.tool_calls == 2
    assert result.usage.input_tokens > 0
    assert result.usage.output_tokens > 0
    assert result.usage.cost_unknown


@pytest.mark.asyncio
async def test_workflow_agent_shell_scratch_is_private_and_reused(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Parallel nodes get separate scratch, while two asks of one spawned session share it."""
    config = _config("workflow", "shell")
    config["models"] = _header_config("chat")["models"]
    source = """
from mindroom.workflow import agent, parallel, spawn

def main(args):
    session = spawn("session")
    parallel([lambda: session.ask("Write cobalt"), lambda: agent("Write amber", name="sibling")])
    return session.ask("Read the marker")
"""
    prompts: dict[str, list[str]] = {"session": [], "sibling": []}

    def respond(request: httpx2.Request) -> _Reply:
        messages = json.loads(request.content)["messages"]
        name = request.headers["x-name"]
        last = messages[-1]
        task = [message["content"] for message in messages if message["role"] == "user"][-1]
        if last["role"] == "tool":
            if "Read the marker" in task:
                assert "cobalt" in str(last["content"])
                return "read cobalt"
            return "done"
        prompts[name].append("\n".join(m["content"] for m in messages if m["role"] == "system"))
        if "Read the marker" in task:
            return ("run_shell_command", {"args": 'cat "$TMPDIR/marker"'})
        word = "cobalt" if name == "session" else "amber"
        return ("run_shell_command", {"args": f'printf %s {word} >"$TMPDIR/marker"'})

    wire = _provider(monkeypatch, respond)
    async with wire.client:
        result = await run_workflow(
            config,
            agent="coder",
            storage=tmp_path,
            source=source,
            request_headers=_lineage,
            max_wall_seconds=15,
        )
    assert (result.state, result.error) == (WorkflowRunState.COMPLETED, None), result
    assert result.result == "read cobalt"
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path)
    with closing(open_workflow_run_store(paths, require_existing=True)) as store:
        root = workflow_agent_scratch_dir(store.directory, result.run_id)
        scratch = {marker.read_text(): marker.parent for marker in root.glob("*/marker")}
        assert scratch.keys() == {"cobalt", "amber"}
        for name, word in (("session", "cobalt"), ("sibling", "amber")):
            assert scratch[word].stat().st_mode & 0o777 == 0o700
            assert len(prompts[name]) == (2 if name == "session" else 1)
            for prompt in prompts[name]:
                assert "Return your result in your final answer." in prompt
                assert "inherited Matrix conversation" not in prompt
                lifetime = "it survives continuations and is pruned with the workflow run."
                assert prompt.count(f"`TMPDIR` `{scratch[word]}`; {lifetime}") == 1
        assert store.prune("2999-01-01T00:00:00Z") == 1
        assert not root.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("minimal", "withheld"),
    [(False, True), (True, False), (True, True)],
    ids=["standard-withheld", "minimal-offered", "minimal-withheld"],
)
async def test_headless_peer_delivery_follows_the_offered_read_surface(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    minimal: bool,
    withheld: bool,
) -> None:
    """A CLI-only peer tool can permit delivery; headless approval policy can withhold it in either mode."""
    config = _config("workflow", "shell")
    config["models"] = _header_config("chat")["models"]
    if withheld:
        config["tool_approval"] = {"rules": [{"match": "read_peer_messages", "action": "require_approval"}]}

    def respond(request: httpx2.Request) -> _Reply:
        body = json.loads(request.content)
        tools = {tool["function"]["name"] for tool in body["tools"]}
        assert "read_peer_messages" not in tools
        if minimal:
            assert "bash" in tools
        assert ("Review the appendix" in json.dumps(body["messages"])) is not withheld
        return "done"

    wire = _provider(monkeypatch, respond)
    async with wire.client:
        result = await run_workflow(
            config,
            agent="coder",
            storage=tmp_path,
            source=_REVIEWER_SOURCE,
            args={"minimal": minimal},
            max_wall_seconds=15,
        )
    assert (result.state, result.result) == (WorkflowRunState.COMPLETED, "done"), result.error
    assert len(wire.requests) == 1
    assert _unread_reviewer_mail(tmp_path, result) == (["Review the appendix"] if withheld else [])


@pytest.mark.asyncio
@pytest.mark.parametrize("hook_source", ["pinned", "build", "reload", "plugin-reload"])
async def test_headless_peer_delivery_defers_to_result_hooks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    hook_source: str,
) -> None:
    """Detached delivery honors a pinned or assembled hook, and a reload without pinned hooks."""

    @hook(EVENT_TOOL_RESULT_TRANSFORM)
    async def transform(_ctx: ToolResultTransformContext) -> None:
        pass

    requester_context = headless._requester_context
    live: Config | None = None
    reloads = hook_source in {"reload", "plugin-reload"}

    @asynccontextmanager
    async def reloadable_context(
        config: Config,
        runtime_paths: RuntimePaths,
        identity: ToolExecutionIdentity,
        *,
        plugins: ConfigPlugins,
    ) -> AsyncIterator[DetachedRequesterContext]:
        nonlocal live
        live = config
        if hook_source == "plugin-reload":
            publish_hook_plugin(config, runtime_paths, "inbox-policy", [])
        async with requester_context(config, runtime_paths, identity, plugins=plugins) as context:
            yield replace(context, hooks=None, config_provider=lambda: live)

    async def reload() -> None:
        nonlocal live
        context = get_detached_requester_context()
        assert live is not None
        assert context is not None
        assert context.hooks is None
        if hook_source == "reload":
            live = live.model_copy(update={"plugins": []})
        publish_hook_plugin(live, context.runtime_paths, "inbox-policy", [transform])

    if hook_source != "pinned":
        monkeypatch.setattr(headless, "_requester_context", reloadable_context)
    turns = [[Await(reload), *answer("")], answer("done")] if reloads else [answer("done")]
    model = ScriptedModel(turns)
    install_model_providers(monkeypatch, {"default": model})
    result = await run_workflow(
        _config("workflow", "shell"),
        agent="coder",
        storage=tmp_path,
        source=_REVIEWER_SOURCE,
        args={"minimal": False},
        hooks=[] if reloads else [transform],
    )
    assert (result.state, result.result) == (WorkflowRunState.COMPLETED, "done"), result.error
    assert len(model.requests) == (2 if reloads else 1)
    assert all("Review the appendix" not in message.get_content_string() for message in model.requests[-1].messages)
    assert _unread_reviewer_mail(tmp_path, result) == ["Review the appendix"]


@pytest.mark.asyncio
async def test_minimal_peer_delivery_rechecks_prepared_catalog_after_reload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stale detached CLI catalog cannot deliver mail again on an empty-response retry."""
    requester_context = headless._requester_context
    live: Config | None = None

    @asynccontextmanager
    async def reloadable_context(
        config: Config,
        runtime_paths: RuntimePaths,
        identity: ToolExecutionIdentity,
        *,
        plugins: ConfigPlugins,
    ) -> AsyncIterator[DetachedRequesterContext]:
        nonlocal live
        live = config
        async with requester_context(config, runtime_paths, identity, plugins=plugins) as context:
            yield replace(context, config_provider=lambda: live)

    async def reload() -> None:
        # A detached prepared catalog is scoped to the original snapshot, even if approval policy did not change.
        nonlocal live
        assert live is not None
        live = live.model_copy()

    monkeypatch.setattr(headless, "_requester_context", reloadable_context)
    model = ScriptedModel([[Await(reload), *answer("")], answer("done")])
    install_model_providers(monkeypatch, {"default": model})
    result = await run_workflow(
        _config("workflow", "shell"),
        agent="coder",
        storage=tmp_path,
        source=_REVIEWER_SOURCE,
        args={"minimal": True},
    )
    assert (result.state, result.result) == (WorkflowRunState.COMPLETED, "done"), result.error
    first, retry = model.requests
    assert any(message.meta.runtime_event == "workflow_peer" for message in first.messages)
    assert not any(message.meta.runtime_event == "workflow_peer" for message in retry.messages)
    assert _unread_reviewer_mail(tmp_path, result) == ["Review the appendix"]


@pytest.mark.asyncio
@pytest.mark.parametrize("max_concurrent", [1, 16])
async def test_provider_requests_have_node_and_nested_minimal_lineage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    max_concurrent: int,
) -> None:
    """One of two same-agent jobs uses Bash to delegate to a minimal child under its exact node scope."""
    config = _config("workflow", "shell", delegate_to=["helper"])
    config["agents"]["coder"]["tools"][0] = {"name": "workflow", "overrides": {"max_concurrent_agents": 2}}
    config["models"] = _header_config("chat")["models"]
    config["agents"]["helper"] = {"display_name": "Helper", "tools": ["shell", "file"]}
    delegate = _cli("delegate.run_subagent", agent_name="helper", task="write it", title="Write note", minimal=True)
    write = _cli("file.write_file", path="note.txt", content="nested note")

    def respond(request: httpx2.Request) -> _Reply:
        if request.headers["x-name"] == "plain":
            return "plain done"
        last = json.loads(request.content)["messages"][-1]
        if request.headers["x-agent"] == "helper":
            return "child done" if last["role"] == "tool" else ("bash", {"command": write})
        return "delegated done" if last["role"] == "tool" else ("bash", {"command": delegate})

    wire = _provider(monkeypatch, respond)
    async with wire.client:
        result = await run_workflow(
            config,
            agent="coder",
            storage=tmp_path / "storage",
            workdir=tmp_path,
            request_headers=_lineage,
            max_concurrent=max_concurrent,
            max_wall_seconds=20,
            source="""
from mindroom.workflow import agent, parallel

def main(args):
    return parallel([lambda: agent("call the helper", name="delegating", minimal=True),
                     lambda: agent("answer directly", name="plain")])
""",
        )
    assert (result.state, result.result) == (WorkflowRunState.COMPLETED, ["delegated done", "plain done"]), result
    assert (tmp_path / "note.txt").read_text() == "nested note"
    store = WorkflowRunStore(tmp_path / "storage" / "control_state" / "workflow_runs" / "workflow_runs.sqlite3")
    try:
        assert store.get_run(result.run_id).max_concurrent == min(max_concurrent, 2)
    finally:
        store.close()
    nodes = {node.name: node for node in result.nodes if node.kind == "agent"}
    assert nodes["plain"].key != nodes["delegating"].key
    assert nodes["plain"].label != nodes["delegating"].label
    owners = {req.headers["x-name"]: req.headers["x-run"] for req in wire.requests if req.headers["x-depth"] == "1"}
    assert owners["plain"] != owners["delegating"]
    assert len(wire.requests) == 5
    for req in wire.requests:
        hdr = req.headers
        name = hdr["x-name"]
        assert (hdr["x-workflow"], hdr["x-node"], hdr["x-label"]) == (result.run_id, nodes[name].key, nodes[name].label)
        if hdr["x-agent"] == "helper":
            assert hdr["x-depth"] == "2"
            assert hdr["x-parent"] == owners["delegating"] != hdr["x-run"]
        else:
            assert (hdr["x-depth"], hdr["x-parent"], hdr["x-run"]) == ("1", "-", owners[name])


_READY_SOURCE = """
import json
import os
from pathlib import Path

def ready(path):
    marker = Path(path)
    temporary = marker.with_suffix(".tmp")
    capability = Path(os.environ["MINDROOM_SCRIPT_TOKEN_PATH"])
    temporary.write_text(json.dumps({"pid": os.getpid(), "token": capability.read_text().strip(),
        "url": os.environ["MINDROOM_SCRIPT_GATEWAY_URL"], "attempt": os.environ["MINDROOM_SCRIPT_RUN_ID"]}))
    temporary.replace(marker)
"""


async def _wait_for_file(path: Path) -> None:
    async with asyncio.timeout(15):
        while not path.exists():  # noqa: ASYNC110 - another process writes the marker
            await asyncio.sleep(0.03)


def _assert_stopped(storage: Path, attempt: str) -> WorkflowRunState:
    paths = resolve_runtime_paths(storage_path=storage, config_path=storage / "config.yaml")
    saved = ScriptRunStore(paths).get_run(attempt)
    assert saved.state in TERMINAL_SCRIPT_RUN_STATES
    assert saved.workflow_run_id is not None
    assert saved.execution_identity["room_id"] is None
    assert saved.room_id == saved.execution_identity["session_id"]
    store = WorkflowRunStore(storage / "control_state" / "workflow_runs" / "workflow_runs.sqlite3")
    try:
        run = store.get_run(saved.workflow_run_id)
        assert run.room_id == saved.room_id
        assert run.execution_identity == saved.execution_identity
        assert run.state in TERMINAL_RUN_STATES
        return run.state
    finally:
        store.close()


async def _wait_for_process_exit(pid: int) -> None:
    async with asyncio.timeout(5):
        while True:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return
            await asyncio.sleep(0.03)


def _active_workflow_listener_count() -> int:
    return sum(task.get_name() == "headless_workflow_gateway" for task in asyncio.all_tasks())


async def _assert_workflow_teardown(
    info: dict[str, Any],
    sockets: list[tuple[socket.socket, int]],
    *,
    remaining_listeners: int = 0,
) -> None:
    port = urlsplit(info["url"]).port
    assert port is not None
    [sock] = [sock for sock, bound_port in sockets if bound_port == port]
    assert sock.fileno() == -1
    assert _active_workflow_listener_count() == remaining_listeners
    await _wait_for_process_exit(info["pid"])


async def _assert_isolated_capabilities(
    client: httpx.AsyncClient,
    left: dict[str, Any],
    right: dict[str, Any],
) -> None:
    assert left["url"] != right["url"]
    for own, other in ((left, right), (right, left)):
        target = f"{own['url']}/workflow/{own['attempt']}/run"
        assert (await client.get(target, headers={"Authorization": f"Bearer {own['token']}"})).status_code == 200
        for attempt in (own["attempt"], other["attempt"]):
            foreign = f"{own['url']}/workflow/{attempt}/run"
            assert (await client.get(foreign, headers={"Authorization": f"Bearer {other['token']}"})).status_code == 404


def _config_with_one_workflow() -> dict[str, Any]:
    config = _config()
    config["agents"]["coder"]["tools"] = [{"name": "workflow", "overrides": {"max_concurrent_runs": 1}}]
    return config


@pytest.mark.asyncio
async def test_headless_workflow_calls_bare_mcp_and_builtin_functions(
    tmp_path: Path,
    mcp_script: Path,  # noqa: F811 - imported fixture
) -> None:
    """A shared MCP catalog supports its own exact names without blocking unrelated ones."""
    config = _config("workflow", "calculator", "mcp_echo")
    pidfile = tmp_path / "mcp.pid"
    config["mcp_servers"] = {"echo": _stdio(mcp_script, pidfile, "published")}
    result = await run_workflow(
        config,
        agent="coder",
        storage=tmp_path / "storage",
        source="""
from mindroom.workflow import tool

def main(args):
    return [tool("echo_echo", text="hello"), tool("calculate", action="add", a=2, b=3)]
""",
        max_wall_seconds=20,
    )
    assert (result.state, result.error) == (WorkflowRunState.COMPLETED, None), result
    assert isinstance(result.result, list)
    echoed, calculated = result.result
    assert "published:hello" in str(echoed)
    assert isinstance(calculated, str)
    assert json.loads(calculated) == {"operation": "addition", "result": 5}
    _assert_process_gone(pidfile)


@pytest.mark.asyncio
async def test_shared_storage_isolates_jobs_headers_workdirs_and_mcp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mcp_script: Path,  # noqa: F811 - imported fixture
) -> None:
    """Both roots keep live jobs while a foreign bearer is rejected and one root is independently cancelled."""
    created = record_listener_sockets(monkeypatch)
    storage = tmp_path / "storage"
    left, right = tmp_path / "left", tmp_path / "right"
    for workdir in (left, right):
        workdir.mkdir()
        (workdir / "marker").write_text(f"{workdir.name}\n")
    source = (
        _READY_SOURCE
        + """
from mindroom.workflow import agent, tool

def main(args):
    before = tool("mcp_echo", "echo_echo", text="script")
    ready(args["ready"])
    first = agent("run the staged Bash command", name="worker", minimal=True)
    second = agent("call the MCP tool", name="direct")
    return [before, first, second]
"""
    )
    bash = "echo $$ > shell.pid; touch job-ready; while test ! -e release; do sleep 0.05; done; cat marker; "
    bash += _cli("mcp_echo.echo_echo", text="cli")

    def respond(request: httpx2.Request) -> _Reply:
        namespace = request.headers["x-invocation"]
        mode = request.headers["x-name"]
        last = json.loads(request.content)["messages"][-1]
        if last["role"] == "tool":
            assert f"{namespace}:{'cli' if mode == 'worker' else 'model'}" in last["content"]
            return last["content"]
        return ("bash", {"command": bash}) if mode == "worker" else ("echo_echo", {"text": "model"})

    wire = _provider(monkeypatch, respond)

    async def execute(workdir: Path) -> HeadlessWorkflowResult:
        config = _config("workflow", "shell", "mcp_echo")
        config["models"] = _header_config("chat")["models"]
        config["mcp_servers"] = {"echo": _stdio(mcp_script, workdir / "mcp.pid", workdir.name)}
        return await run_workflow(
            config,
            agent="coder",
            storage=storage,
            workdir=workdir,
            source=source,
            args={"ready": str(workdir / "ready.json")},
            max_wall_seconds=30,
            request_headers=lambda run: {**_lineage(run), "x-invocation": workdir.name},
        )

    async with wire.client, httpx.AsyncClient() as client, asyncio.TaskGroup() as tasks:
        left_run = tasks.create_task(execute(left))
        await _wait_for_file(left / "job-ready")
        with pytest.raises(HeadlessConfigError, match="1 workflow runs in progress"):
            await run_workflow(
                _config_with_one_workflow(),
                agent="coder",
                storage=storage,
                source="def main(args): return 1",
            )
        right_run = tasks.create_task(execute(right))
        await _wait_for_file(right / "job-ready")
        li, ri = (json.loads((workdir / "ready.json").read_text()) for workdir in (left, right))
        await _assert_isolated_capabilities(client, li, ri)
        left_run.cancel()
        with pytest.raises(asyncio.CancelledError):
            await left_run
        await _assert_workflow_teardown(li, created, remaining_listeners=1)  # The right workflow is still serving.
        await _wait_for_process_exit(int((left / "shell.pid").read_text()))
        assert _assert_stopped(storage, li["attempt"]) is WorkflowRunState.CANCELLED
        assert not right_run.done()
        (right / "release").touch()
        result = await right_run
    assert _active_workflow_listener_count() == 0
    assert (result.state, result.error) == (WorkflowRunState.COMPLETED, None), result
    assert isinstance(result.result, list)
    assert "right:script" in str(result.result[0])
    assert "right:cli" in str(result.result[1])
    assert "right:model" in str(result.result[2])
    assert "right\n" in str(result.result[1])
    assert all("left:" not in str(value) for value in result.result)
    assert len({request.headers["x-workflow"] for request in wire.requests}) == 2
    for workdir in (left, right):
        _assert_process_gone(workdir / "mcp.pid")
    journals = storage / "control_state" / "workflow_runs" / "jobs"
    assert len(list(journals.glob("wf-*.sqlite3"))) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("source", "refusal"),
    [
        ('from mindroom.workflow import ask_user\ndef main(args): return ask_user("Proceed?")', "cannot use ask_user"),
        ('from mindroom.workflow import shell\ndef main(args): return shell("touch no", sandbox=True)', "sandboxes"),
        ('from mindroom.workflow import shell\ndef main(args): return shell("touch no", worker="worker")', "sandboxes"),
        (
            'from mindroom.workflow import shell\ndef main(args): return shell("touch no", mount_dir="project")',
            "sandboxes",
        ),
        (
            'from mindroom.workflow import shell\ndef main(args): return shell("touch no", resource_profile="small")',
            "resource_profile requires worker",
        ),
        (
            'from mindroom.workflow import tool\ndef main(args): return tool("workflow", "workflow_read", action="list")',
            "no longer available",
        ),
        (
            'from mindroom.workflow import shell\ndef main(args): return shell("touch no")',
            "cannot request human approval",
        ),
        (
            'from mindroom.workflow import agent\ndef main(args): return agent("do it", agent_name="stranger")',
            "allowed target",
        ),
        (
            "from mindroom.workflow import tool\ndef main(args): "
            'return tool("delegate", "continue_subagent", subagent_id="deadbeef", message="More", max_cost_usd=1)',
            "cannot call delegate.continue_subagent",
        ),
    ],
)
async def test_unavailable_capabilities_are_refused(tmp_path: Path, source: str, refusal: str) -> None:
    """Room and worker capabilities cannot create a durable human wait or escape the local placement."""
    config = _config("workflow", "shell")
    config["agents"]["stranger"] = {"display_name": "Stranger"}
    config["agents"]["coder"]["delegate_to"] = ["coder"]
    config["tool_approval"] = {"rules": [{"match": "run_shell_command", "action": "require_approval"}]}
    result = await run_workflow(
        config,
        agent="coder",
        storage=tmp_path / "storage",
        workdir=tmp_path,
        source=source,
        max_wall_seconds=10,
    )
    assert result.state is WorkflowRunState.FAILED, result.error
    assert refusal in (result.error or "")
    assert not any(node.kind == "ask" for node in result.nodes)
    assert not (tmp_path / "no").exists()


def test_static_workflow_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Validate the owner, placement and storage before opening a socket or discovering an MCP server."""
    config = _config("workflow", "mcp_docs")
    config["mcp_servers"] = {
        "docs": {"transport": "streamable-http", "url": "https://example.org/mcp", "required": True},
    }
    assert validate_config(config, agent="coder", storage=tmp_path, workflow=True)
    assert not list(tmp_path.iterdir())
    with pytest.raises(HeadlessConfigError, match="cannot be combined"):
        validate_config(config, agent="coder", storage=tmp_path, workflow=True, minimal=True)
    with pytest.raises(HeadlessConfigError, match="workflow tool grant"):
        validate_config(_config(), agent="coder", storage=tmp_path, workflow=True)
    config["mcp_servers"]["docs"]["auth"] = {"type": "oauth"}
    with pytest.raises(HeadlessConfigError, match="OAuth-backed MCP"):
        validate_config(config, agent="coder", storage=tmp_path, workflow=True)
    monkeypatch.setenv("MINDROOM_CONTROL_STATE_PATH", str(tmp_path / "external"))
    with pytest.raises(HeadlessConfigError, match="no overrides"):
        validate_config(_config("workflow"), agent="coder", storage=tmp_path, workflow=True)


def test_workflow_validation_reports_missing_grant_and_local_placement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Report both workflow prerequisites instead of stopping at the missing grant."""
    monkeypatch.setenv("MINDROOM_SANDBOX_EXECUTION_MODE", "selective")
    with pytest.raises(HeadlessConfigError) as error:
        validate_config(_config(), agent="coder", storage=tmp_path, workflow=True)
    assert error.value.problems == [
        "agent 'coder' needs the workflow tool grant",
        "Headless workflows require local placement (got worker)",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("unavailable", "reason"),
    [
        ("no-local-opt-in", "require local placement"),
        ("worker", "require local placement"),
        ("control-state", "no overrides"),
        ("no-supervisor", "require Linux or macOS process supervision"),
    ],
)
async def test_reachable_workflow_grants_require_local_placement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    unavailable: str,
    reason: str,
) -> None:
    """Ordinary turns keep working without workflow, but the explicit workflow API refuses."""
    config = _config("workflow", delegate_to=["helper"])
    monkeypatch.setitem(TOOL_PRESETS, "example_tools", ("workflow",))
    config["agents"]["helper"] = {"display_name": "Helper", "tools": ["example_tools"]}
    if unavailable == "no-local-opt-in":
        monkeypatch.delenv("MINDROOM_SANDBOX_EXECUTION_MODE")
        config["defaults"]["allow_shell_without_worker"] = False
    elif unavailable == "worker":
        monkeypatch.setenv("MINDROOM_SANDBOX_EXECUTION_MODE", "selective")
    elif unavailable == "control-state":
        monkeypatch.setenv("MINDROOM_CONTROL_STATE_PATH", str(tmp_path / "external"))
    else:
        monkeypatch.setattr(_headless_workflow, "background_script_supervision_supported", lambda: False)
    assert validate_config(config, agent="coder", storage=tmp_path)
    with pytest.raises(HeadlessConfigError, match=reason):
        validate_config(config, agent="coder", storage=tmp_path, workflow=True)
    with pytest.raises(HeadlessConfigError, match=reason):
        await run_workflow(config, agent="coder", storage=tmp_path, source="def main(args): return 'unused'")
    model = ScriptedModel(
        [
            calls(tool_call("run_subagent", "child", agent_name="helper", task="Check it", title="Check it")),
            answer("Checked"),
            answer("Done"),
        ],
    )
    install_model_providers(monkeypatch, {"default": model})
    async with HeadlessSession(config, agent="coder", storage=tmp_path) as session:
        assert (await session.send("Check this")).text == "Done"
    assert len(model.requests) == 3
    for request in model.requests:
        assert {"workflow_read", "workflow_write"}.isdisjoint(tool.name for tool in request.tools)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"source": None}, "exactly one"),
        ({"name": "demo"}, "exactly one"),
        ({"args": {"n": [float("nan")]}}, "finite numbers"),
        ({"args": {"n": object()}}, "JSON-serializable"),
        ({"max_concurrent": True}, "whole number"),
        ({"max_cost_usd": 0}, "positive amount"),
        ({"max_cost_usd": 1 << 1024}, "positive amount"),
        ({"max_wall_seconds": float("inf")}, "positive and finite"),
        ({"max_wall_seconds": 1 << 1024}, "positive and finite"),
    ],
)
async def test_bad_workflow_arguments(tmp_path: Path, options: dict[str, Any], message: str) -> None:
    """Invalid invocation arguments create no workflow process or state."""
    kwargs: dict[str, Any] = {"source": "def main(args): return 1", **options}
    with pytest.raises(HeadlessConfigError, match=message):
        await run_workflow(_config("workflow"), agent="coder", storage=tmp_path, **kwargs)
    assert not list(tmp_path.iterdir())


@pytest.mark.asyncio
@pytest.mark.parametrize("termination", ["silent", "deadline", "caller"])
async def test_workflow_process_and_socket_are_settled(
    tmp_path: Path,
    termination: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A shim exit without /finish, a deadline, and caller cancellation all settle the owned attempt."""
    created = record_listener_sockets(monkeypatch)
    storage, marker = tmp_path / "storage", tmp_path / "ready.json"
    source = (
        _READY_SOURCE
        + """
import time

def main(args):
    ready(args["ready"])
    if args["silent"]:
        os._exit(0)
    time.sleep(60)
"""
    )
    config = _config("workflow")
    async with asyncio.TaskGroup() as tasks:
        running = tasks.create_task(
            run_workflow(
                config,
                agent="coder",
                storage=storage,
                source=source,
                args={"ready": str(marker), "silent": termination == "silent"},
                max_wall_seconds=2.5 if termination == "deadline" else 12,
            ),
        )
        await _wait_for_file(marker)
        if termination == "caller":
            running.cancel()
            with pytest.raises(asyncio.CancelledError):
                await running
            expected = WorkflowRunState.CANCELLED
        else:
            result = await running
            expected = WorkflowRunState.INTERRUPTED if termination == "deadline" else WorkflowRunState.FAILED
            assert result.state is expected
            assert ("max_wall_seconds" if termination == "deadline" else "without") in (result.error or "")
    info = json.loads(marker.read_text())
    await _assert_workflow_teardown(info, created)
    assert _assert_stopped(storage, info["attempt"]) is expected


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [ScriptRunManagerError, WorkflowRunStoreError])
async def test_reconciliation_error_is_reported_directly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error: type[ValueError],
) -> None:
    """A failed poll is translated into a config error, not wrapped in an exception group."""
    reconcile = ScriptRunManager.reconcile_durable

    async def fail_once(
        _manager: ScriptRunManager,
        *,
        run_id: str,
        broker_revoked: bool = False,
    ) -> ScriptRunRecord:
        assert run_id
        assert not broker_revoked
        monkeypatch.setattr(ScriptRunManager, "reconcile_durable", reconcile)
        msg = "could not reconcile the script"
        raise error(msg)

    monkeypatch.setattr(ScriptRunManager, "reconcile_durable", fail_once)
    with pytest.raises(HeadlessConfigError, match="could not reconcile the script"):
        await run_workflow(
            _config("workflow"),
            agent="coder",
            storage=tmp_path,
            source="import time\ndef main(args): time.sleep(60)",
            max_wall_seconds=10,
        )


@pytest_asyncio.fixture
async def foreign_workflow_reservation(tmp_path: Path) -> tuple[WorkflowRun, WorkflowRun, Path]:
    """Seed a resumable run and a second conversation's unlaunched reservation for the same quota owner."""
    completed = await run_workflow(_config("workflow"), agent="coder", storage=tmp_path, source="def main(args): pass")
    assert completed.state is WorkflowRunState.COMPLETED
    directory = tmp_path / "control_state" / "workflow_runs"
    with closing(WorkflowRunStore(directory / "workflow_runs.sqlite3")) as store:
        owned = store.get_run(completed.run_id)
        foreign_session = f"headless:{uuid4().hex}"
        owner = f"inline:{uuid4().hex}"
        # A reservation in another conversation, before its first script attempt.
        reserved, _ = store.reserve_run(
            replace(
                owned,
                run_id=new_workflow_run_id(),
                room_id=foreign_session,
                execution_identity=owned.execution_identity | {"session_id": foreign_session},
                state=WorkflowRunState.STARTING,
                owner=owner,
                origin_job_id=owner,
                attempt=0,
                epoch=0,
                script_run_id=None,
                result=None,
                finished_at=None,
            ),
        )
    lock = directory / "locks" / f"{owner}.lock"
    lock.touch(mode=0o600)
    return owned, reserved, lock


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["start", "resume"])
@pytest.mark.parametrize("live", [True, False], ids=["live-lock", "abandoned-quota"])
async def test_workflow_write_protects_live_owners_and_reclaims_dead_slots(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    foreign_workflow_reservation: tuple[WorkflowRun, WorkflowRun, Path],
    action: str,
    *,
    live: bool,
) -> None:
    """A locked reservation is untouchable; an abandoned one cannot consume another turn's only slot."""
    owned, reserved, lock = foreign_workflow_reservation
    config = _config("workflow") if live else _config_with_one_workflow()
    arguments = {"source": "def main(args): return 42"}
    if action == "resume":
        arguments["run_id"] = owned.run_id
    model = ScriptedModel(
        [calls(_inline_write(action, action, **arguments)), answer("Done")],
    )
    install_model_providers(monkeypatch, {"default": model})
    with advisory_file_lock(lock) if live else nullcontext():
        if action == "start":
            result = await run_turn(config, agent="coder", storage=tmp_path, prompt="Run a workflow")
        else:
            async with HeadlessSession(config, agent="coder", storage=tmp_path, session_id=owned.room_id) as session:
                result = await session.send("Resume my workflow")
    assert result.text == "Done"
    tool_result = _last_tool_result(model.requests[-1])
    assert tool_result.startswith("{"), tool_result
    report = json.loads(tool_result)
    assert report["status"] == "completed"
    assert report["report"] == 42
    with closing(WorkflowRunStore(lock.parent.parent / "workflow_runs.sqlite3")) as store:
        finished = store.get_run(report["run_id"])
        previous = store.get_run(reserved.run_id)
    assert finished.room_id != reserved.room_id
    assert (finished.run_id == owned.run_id) == (action == "resume")
    if live:
        assert previous == reserved
        assert lock.is_file()
    else:
        assert previous.state is WorkflowRunState.INTERRUPTED
        assert previous.attempt == 0
        assert not lock.exists()


@pytest.mark.asyncio
async def test_headless_workflow_tools_cannot_inspect_or_mutate_a_foreign_reservation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    foreign_workflow_reservation: tuple[WorkflowRun, WorkflowRun, Path],
) -> None:
    """Only quota admission can settle a dead reservation from another conversation."""
    owned, foreign, lock = foreign_workflow_reservation
    model = ScriptedModel(
        [
            calls(
                tool_call("workflow_read", "list", action="list"),
                tool_call("workflow_read", "get", action="get", run_id=foreign.run_id),
                tool_call("workflow_read", "node", action="node", run_id=foreign.run_id, node_id="n1"),
                tool_call("workflow_write", "save", action="save", run_id=foreign.run_id, name="foreign"),
                tool_call("workflow_write", "resume", action="resume", run_id=foreign.run_id),
                tool_call("workflow_write", "cancel", action="cancel", run_id=foreign.run_id),
            ),
            answer("Done"),
        ],
    )
    install_model_providers(monkeypatch, {"default": model})
    config = _config("workflow")
    async with HeadlessSession(config, agent="coder", storage=tmp_path, session_id=owned.room_id) as session:
        assert (await session.send("Inspect previous workflows")).text == "Done"
    listed, *denied = [str(message.content) for message in model.requests[-1].messages if message.role == "tool"]
    assert [run["run_id"] for run in json.loads(listed)["runs"]] == [owned.run_id]
    assert len(denied) == 5
    assert all(f"No workflow run {foreign.run_id} in your runs." in response for response in denied)
    with closing(WorkflowRunStore(lock.parent.parent / "workflow_runs.sqlite3")) as store:
        assert store.get_run(foreign.run_id) == foreign
    assert lock.is_file()


async def _restarted_workflow_action(
    monkeypatch: pytest.MonkeyPatch,
    storage: Path,
    run: WorkflowRun,
    action: str,
    *,
    agent: str = "coder",
) -> str:
    arguments = {} if action == "list" else {"run_id": run.run_id}
    if action == "resume":
        call = _inline_write("recover", action, source="def main(args): return 'resumed'", **arguments)
    else:
        function = "workflow_read" if action in {"get", "list"} else "workflow_write"
        call = tool_call(function, "recover", action=action, **arguments)
    model = ScriptedModel([calls(call), answer("Done")])
    config = _config_with_one_workflow()
    if agent != "coder":
        config["agents"][agent] = {"display_name": agent, "tools": ["workflow"]}
    with monkeypatch.context() as patch:
        install_model_providers(patch, {"default": model})
        async with HeadlessSession(
            config,
            agent=agent,
            storage=storage,
            session_id=run.room_id,
        ) as session:
            assert (await session.send("Inspect or recover the workflow")).text == "Done"
    return _last_tool_result(model.requests[-1])


async def _recover_with_standalone_workflow(
    monkeypatch: pytest.MonkeyPatch,
    storage: Path,
    config: dict[str, Any],
    run: WorkflowRun,
    first_action: str,
) -> None:
    directory = storage / "control_state" / "workflow_runs"
    agent = "coder"
    if first_action == "start-missing-lock":
        (directory / "locks" / f"{run.owner}.lock").unlink()
    if first_action == "start-other-agent":
        agent = "other"
        config["agents"][agent] = {"display_name": "Other", "tools": ["workflow"]}
        # The tool used by the other agent cannot inspect or take the abandoned run, much less settle it.
        response = await _restarted_workflow_action(monkeypatch, storage, run, "resume", agent=agent)
        assert f"No workflow run {run.run_id} in your runs." in response
        with closing(WorkflowRunStore(directory / "workflow_runs.sqlite3")) as store:
            assert store.get_run(run.run_id).state is WorkflowRunState.RUNNING
    result = await run_workflow(config, agent=agent, storage=storage, source="def main(args): return 'new'")
    assert (result.state, result.result) == (WorkflowRunState.COMPLETED, "new")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "first_action",
    ["start", "start-missing-lock", "start-other-agent", "resume", "get", "list", "cancel"],
)
async def test_first_workflow_call_after_owner_dies_recovers_the_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    first_action: str,
) -> None:
    """A live owner holds its slot; the first call after its death can inspect or resume the abandoned run."""
    storage, ready = tmp_path / "storage", tmp_path / "ready.json"
    directory = storage / "control_state" / "workflow_runs"
    config = _config_with_one_workflow()
    caller = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        """
import asyncio
import json
import sys
from pathlib import Path
from mindroom.headless import run_workflow

config, storage, source, ready = sys.argv[1:]
asyncio.run(run_workflow(json.loads(config), agent="coder", storage=Path(storage), source=source, args={"ready": ready}))
""",
        json.dumps(config),
        str(storage),
        _READY_SOURCE + "import time\ndef main(args):\n    ready(args['ready'])\n    time.sleep(60)\n",
        str(ready),
    )
    try:
        await _wait_for_file(ready)
        with closing(WorkflowRunStore(directory / "workflow_runs.sqlite3")) as store:
            (live,) = store.list_runs(include_finished=False)
            assert live.state is WorkflowRunState.RUNNING
            with pytest.raises(HeadlessConfigError, match="1 workflow runs in progress"):
                await run_workflow(config, agent="coder", storage=storage, source="def main(args): return 'new'")
            if first_action == "cancel":
                response = await _restarted_workflow_action(monkeypatch, storage, live, "cancel")
                assert "Cancel the awaiting tool call or headless send" in response
            assert store.get_run(live.run_id).state is WorkflowRunState.RUNNING
    finally:
        if caller.returncode is None:
            caller.kill()
        await caller.wait()

    assert (directory / "locks" / f"{live.owner}.lock").is_file()
    if first_action.startswith("start"):
        await _recover_with_standalone_workflow(monkeypatch, storage, config, live, first_action)
    else:
        report = json.loads(await _restarted_workflow_action(monkeypatch, storage, live, first_action))
        if first_action == "list":
            (report,) = report["runs"]
        assert report["run_id"] == live.run_id
        assert report["status"] == ("completed" if first_action == "resume" else "interrupted")
        if first_action == "resume":
            assert report["report"] == "resumed"
    with closing(WorkflowRunStore(directory / "workflow_runs.sqlite3")) as store:
        recovered = store.get_run(live.run_id)
        if first_action == "resume":
            assert recovered.state is WorkflowRunState.COMPLETED
            assert recovered.attempt == live.attempt + 1
        else:
            assert recovered.state is WorkflowRunState.INTERRUPTED
            assert recovered.error == "Headless workflow caller exited unexpectedly."
            assert recovered.attempt == live.attempt
    assert not list((directory / "locks").glob("*.lock"))
    info = json.loads(ready.read_text())
    # The OS closes the caller's sockets on exit; only the worker needs a separate check.
    assert caller.returncode is not None
    await _wait_for_process_exit(info["pid"])
    assert _assert_stopped(storage, info["attempt"]) is recovered.state


@pytest.mark.asyncio
async def test_workflow_never_launches_after_startup_exhausts_deadline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MCP setup consumes the wall budget, leaving a durable interruption with no attempt."""

    @asynccontextmanager
    async def slow_mcp_scope(*_: object) -> AsyncIterator[None]:
        await asyncio.sleep(0.03)
        yield

    monkeypatch.setattr(headless, "_headless_mcp_scope", slow_mcp_scope)
    marker = tmp_path / "launched"
    result = await run_workflow(
        _config("workflow"),
        agent="coder",
        storage=tmp_path,
        source="from pathlib import Path\ndef main(args): Path(args['marker']).touch()",
        args={"marker": str(marker)},
        max_wall_seconds=0.01,
    )
    assert result.state is WorkflowRunState.INTERRUPTED
    assert "max_wall_seconds" in (result.error or "")
    assert not marker.exists()
    with closing(WorkflowRunStore(tmp_path / "control_state" / "workflow_runs" / "workflow_runs.sqlite3")) as store:
        assert store.get_run(result.run_id).script_run_id is None


@pytest.mark.asyncio
async def test_minimal_subagent_workflow_preserves_lineage_and_send_headers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A deferred CLI call starts a workflow whose node still sees the initiating subagent as its parent."""
    config = _config("shell", "compact_context", delegate_to=["helper"])
    config["models"] = _header_config("chat", context_window=200_000)["models"]
    config["agents"]["helper"] = {
        "display_name": "Helper",
        "tools": ["shell", {"name": "workflow", "defer": True}],
    }
    source = 'from mindroom.workflow import agent\ndef main(args): return agent("Answer", name="review")'
    cli = _cli("workflow.workflow_write", action="start", source=source)
    replies = iter(
        [
            (
                "run_subagent",
                {"agent_name": "helper", "task": "Run the review", "title": "Run review", "minimal": True},
            ),
            ("bash", {"command": cli}),
            "node report",
            "helper done",
            ("compact_context", {}),
            formatted_summary("summary"),
            "done",
        ],
    )

    def respond(request: httpx2.Request) -> _Reply:
        body = json.loads(request.content)
        if request.headers.get("x-name") == "review":
            assert not {"workflow_read", "workflow_write"} & {
                tool["function"]["name"] for tool in body.get("tools", [])
            }
        elif request.headers["x-depth"] == "1" and body["messages"][-1]["role"] == "tool":
            assert "node report" in body["messages"][-1]["content"]
        return next(replies)

    def headers(run: HeadlessRun) -> dict[str, str]:
        return _run_headers(run) if run.workflow_run_id is None else _lineage(run)

    wire = _provider(monkeypatch, respond)
    async with (
        wire.client,
        HeadlessSession(
            config,
            agent="coder",
            storage=tmp_path,
            request_headers=lambda _: {"x-default": "unused"},
        ) as session,
    ):
        result = await session.send("Review", request_headers=headers, max_model_calls=6)
    assert result.text == "done"
    lead, helper, node, helper_again, *lead_again = [request.headers for request in wire.requests]
    assert helper["x-depth"] == helper_again["x-depth"] == "1"
    assert helper["x-run"] == helper_again["x-run"]
    assert node["x-depth"] == "2"
    assert node["x-parent"] == helper["x-run"]
    with closing(WorkflowRunStore(tmp_path / "control_state" / "workflow_runs" / "workflow_runs.sqlite3")) as store:
        run = store.get_run(node["x-workflow"])
        [saved] = store.nodes(run.run_id)
    assert run.room_id.startswith("headless:delegate:")
    assert run.depth == 1
    assert (node["x-node"], node["x-label"], node["x-name"]) == (saved.key, saved.label, saved.name)
    for req_headers in [lead, *lead_again]:
        assert (req_headers["x-run"], req_headers["x-depth"], req_headers["x-parent"]) == ("lead", "0", "-")
    assert all("x-workflow" not in hdrs for hdrs in [lead, helper, helper_again, *lead_again])


@pytest.mark.asyncio
@pytest.mark.parametrize("kept", [[], ["file"]], ids=["workflow-only", "workflow-and-file"])
async def test_narrowed_subagent_workflow_node_inherits_persona_without_workflow(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kept: list[str],
) -> None:
    """A workflow's default agent copy keeps the authored prompt and all allowed tools except workflow."""
    system = "Answer as the audit copy."
    source = 'from mindroom.workflow import agent\ndef main(args): return agent("Answer")'
    (tmp_path / "proof.txt").write_text("Read by the workflow node")
    node_tool = [calls(tool_call("read_file", "proof", path="proof.txt"))] if kept else []
    model = ScriptedModel(
        [
            calls(
                tool_call(
                    "run_subagent",
                    "copy",
                    agent_name="coder",
                    task="Run a workflow",
                    title="Audit",
                    system_prompt=system,
                    tools=["workflow", *kept],
                ),
            ),
            calls(tool_call("workflow_write", "rejected", action="start", source=source, background_after=0)),
            calls(tool_call("workflow_write", "start", action="start", source=source)),
            *node_tool,
            answer("node report"),
            answer("copy done"),
            answer("Done"),
        ],
    )
    install_model_providers(monkeypatch, {"default": model})
    config = _config("workflow", "file", "calculator", delegate_to=["coder"])
    async with HeadlessSession(config, agent="coder", storage=tmp_path, workdir=tmp_path) as session:
        assert (await session.send("Audit this")).text == "Done"
    lead, child, refused, node, *node_after, child_after, _ = model.requests
    if kept:
        [proof] = node_after
        assert "Read by the workflow node" in _last_tool_result(proof)
    assert "background_after" in _last_tool_result(refused)
    for request in (child, node):
        assert not any(
            tool.name == "job" or "background_after" in tool.parameters.get("properties", {}) for tool in request.tools
        )
    assert "background_after" not in next(
        tool.parameters["properties"] for tool in lead.tools if tool.name == "run_subagent"
    )
    assert "workflow_write" in {tool.name for tool in child.tools}
    assert any(message.role == "system" and system in str(message.content) for message in node.messages)
    names = {tool.name for tool in node.tools}
    assert names.isdisjoint({"workflow_write", "workflow_read", "calculate"})
    assert ("read_file" in names) == bool(kept)
    assert "calculate" in {tool.name for tool in lead.tools}
    assert json.loads(_last_tool_result(child_after))["report"] == "node report"


@pytest.mark.asyncio
async def test_cancelling_a_send_drains_its_workflow_and_keeps_the_session_usable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancellation drains both the script process and its waiting model node before another send starts."""
    created = record_listener_sockets(monkeypatch)
    marker = tmp_path / "ready.json"
    node_started = asyncio.Event()

    async def block_node() -> None:
        node_started.set()
        await asyncio.Future()

    source = (
        _READY_SOURCE
        + 'from mindroom.workflow import agent\ndef main(args):\n    ready(args["ready"])\n    agent("Block")'
    )
    model = ScriptedModel(
        [
            calls(
                _inline_write(
                    "start",
                    "start",
                    source=source,
                    args={"ready": str(marker)},
                ),
            ),
            [Await(block_node)],
            answer("Still here"),
        ],
    )
    install_model_providers(monkeypatch, {"default": model})
    async with HeadlessSession(_config("workflow"), agent="coder", storage=tmp_path) as session:
        async with asyncio.TaskGroup() as tasks:
            send = tasks.create_task(session.send("Start and wait"))
            await asyncio.wait_for(node_started.wait(), timeout=15)
            send.cancel()
            with pytest.raises(asyncio.CancelledError):
                await send
        info = json.loads(marker.read_text())
        await _assert_workflow_teardown(info, created)
        assert _assert_stopped(tmp_path, info["attempt"]) is WorkflowRunState.CANCELLED
        assert not list((tmp_path / "control_state" / "workflow_runs" / "locks").iterdir())
        assert (await session.send("Continue")).text == "Still here"


@pytest.mark.parametrize("fail_sync", [False, True], ids=["synced", "sync-failure"])
def test_postgres_owner_marker_must_be_durable_before_admission(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    fail_sync: bool,
) -> None:
    """Commit a marker's file and pinned directory before exposing the lock to the caller."""
    owner = f"inline:{uuid4().hex}"
    marker = tmp_path / f"{owner}.lock"
    directory = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    real_fsync = os.fsync
    synced: list[int] = []

    def fsync(fd: int) -> None:
        synced.append(os.fstat(fd).st_ino)
        if fail_sync and fd == directory:
            msg = "directory sync refused"
            raise OSError(msg)
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", fsync)
    admitted = False
    try:
        outcome = pytest.raises(OSError, match="directory sync refused") if fail_sync else nullcontext()
        with outcome, _headless_workflow._owner_lock(directory, owner, create=True, allow_missing=False) as acquired:
            assert acquired
            assert synced == [marker.stat().st_ino, tmp_path.stat().st_ino]
            admitted = True
        assert admitted is not fail_sync
        assert not marker.exists()
    finally:
        os.close(directory)


class _StoreProgressProbe:
    """Check that the loop runs a callback before a synchronous store operation returns."""

    def __init__(self) -> None:
        self.loop = asyncio.get_running_loop()
        self.loop_thread = get_ident()
        self.probed: set[str] = set()
        self.blocked: list[str] = []
        self.phase = "launch"

    def wrap[**P, T](self, operation: Callable[P, T]) -> Callable[P, T]:
        def delayed(*args: P.args, **kwargs: P.kwargs) -> T:
            label = f"{self.phase}/{operation.__name__}"
            progressed = Event()

            def acknowledge() -> None:
                self.probed.add(label)
                progressed.set()

            self.loop.call_soon_threadsafe(acknowledge)
            if get_ident() == self.loop_thread:
                # There can be no acknowledgement until this call unblocks the loop.
                self.blocked.append(label)
            else:
                assert progressed.wait(timeout=5), label  # Deadlock guard, not a latency assertion.
            return operation(*args, **kwargs)

        return delayed


@pytest.mark.asyncio
async def test_postgres_workflow_reads_keep_the_event_loop_responsive(
    tmp_path: Path,
    postgres_journal_url: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Blocking store calls let a scheduled event-loop callback run before they return."""
    target = postgres_schema_target(postgres_journal_url, prefix="workflow_slow_reads")
    probe = _StoreProgressProbe()

    with workflow_stack(tmp_path / "engine", database=target.store_database(), require_approval=()) as stack:
        reserved = stack.reserve(max_cost_usd=1.0, runtime_seconds_left=3600, max_concurrent=1)
        saved = stack.store.put_node(_node(run_id=reserved.run_id, state=WorkflowNodeState.COMPLETED), reserved.epoch)
        for method in (stack.store.get_run, stack.store.nodes, stack.store.node_by_id):
            monkeypatch.setattr(stack.store, method.__name__, probe.wrap(method))

        def owner_access(_run: WorkflowRun) -> ResumeAccess:
            assert asyncio.get_running_loop() is probe.loop
            return stack.context

        stack.engine.owner_access = owner_access
        try:
            running = await stack.engine.launch(reserved.run_id)
            assert running.state is WorkflowRunState.RUNNING
            probe.phase = "slots"
            await _check_queued_tools(stack, running)
            probe.phase = "cancel"
            assert (await stack.engine.cancel(reserved.run_id, reason="Stopped")).state is WorkflowRunState.CANCELLED
            probe.phase = "resume"
            arguments = {"run_id": reserved.run_id, "rerun": [f"n{saved.seq}"]}
            _, request = await _resumption(stack.engine, stack.context, arguments, WorkflowLimits(), owner="resume")
            reopened = await stack.engine.reopen(reserved.run_id, stack.context, owner="resume", **request)
            assert reopened.state is WorkflowRunState.STARTING
        finally:
            await stack.engine.close()

    probe.phase = "run_workflow"
    monkeypatch.setattr(WorkflowRunStore, "nodes", probe.wrap(WorkflowRunStore.nodes))
    monkeypatch.setenv("MINDROOM_DATABASE_URL", target.database_url)
    config = _config("workflow") | {"workflow_runs": {"backend": "postgres", "postgres_schema": target.schema}}
    result = await run_workflow(config, agent="coder", storage=tmp_path, source="def main(args): return 42")
    assert (result.state, result.result) == (WorkflowRunState.COMPLETED, 42)
    with closing(WorkflowRunStore.from_database(target.store_database(), sqlite_path=tmp_path / "unused")) as store:
        saved_run = store.get_run(result.run_id)

    probe.phase = "headless_tools"
    monkeypatch.setattr(workflow_tools, "open_workflow_run_store", probe.wrap(open_workflow_run_store))
    monkeypatch.setattr(WorkflowRunStore, "close", probe.wrap(WorkflowRunStore.close))
    await _check_finished_headless_tools(config, tmp_path, saved_run, monkeypatch)
    assert {
        "launch/get_run",
        "slots/get_run",
        "cancel/get_run",
        "resume/node_by_id",
        "run_workflow/nodes",
        "headless_tools/open_workflow_run_store",
        "headless_tools/close",
    } <= probe.probed
    assert not probe.blocked


async def _check_queued_tools(stack: WorkflowStack, run: WorkflowRun) -> None:
    assert run.script_run_id is not None
    attempt = stack.script_store.get_run(run.script_run_id)
    release = asyncio.Event()
    stack.counting_tool.after_effect = release.wait
    submit = partial(nodes.submit_node, stack.engine, attempt)
    await submit(NodeRequest("@1", "tool", tool_args("counter", "append", line="first"), {}))
    queued = await submit(NodeRequest("@2", "tool", tool_args("counter", "append", line="second"), {}))
    assert queued.state is WorkflowNodeState.QUEUED
    release.set()
    assert (await nodes.node_receipt(stack.engine, attempt, queued.id, wait=5)).result == "appended"
    assert stack.counting_tool.lines == ["first", "second"]


async def _check_finished_headless_tools(
    config: dict[str, Any],
    storage: Path,
    run: WorkflowRun,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = ScriptedModel(
        [
            calls(
                tool_call("workflow_read", "get", action="get", run_id=run.run_id),
                tool_call("workflow_write", "cancel", action="cancel", run_id=run.run_id),
            ),
            answer("Done"),
        ],
    )
    install_model_providers(monkeypatch, {"default": model})
    async with HeadlessSession(
        config,
        agent="coder",
        storage=storage,
        session_id=run.room_id,
        requester_id=run.owner_user_id,
    ) as session:
        assert (await session.send("Read and cancel the workflow")).text == "Done"
    reports = [json.loads(str(message.content)) for message in model.requests[-1].messages if message.role == "tool"]
    assert [(report["run_id"], report["status"]) for report in reports] == [(run.run_id, "completed")] * 2


@pytest.mark.asyncio
async def test_postgres_headless_invalid_source_leaves_no_owner_marker(
    tmp_path: Path,
    postgres_journal_url: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject invalid Python before admitting a run, without leaving a marker behind."""
    target = postgres_schema_target(postgres_journal_url, prefix="workflow_invalid_source")
    monkeypatch.setenv("MINDROOM_DATABASE_URL", target.database_url)
    config = _config("workflow") | {"workflow_runs": {"backend": "postgres", "postgres_schema": target.schema}}

    with pytest.raises(HeadlessConfigError, match="SyntaxError"):
        await run_workflow(config, agent="coder", storage=tmp_path, source="def main(")

    assert not list((tmp_path / "control_state" / "workflow_runs" / "locks").glob("*.lock"))


@pytest.mark.asyncio
async def test_postgres_headless_failure_after_reservation_keeps_owner_marker(
    tmp_path: Path,
    postgres_journal_url: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A committed run that fails before launch still has a marker for the next invocation to recover it."""
    target = postgres_schema_target(postgres_journal_url, prefix="workflow_failed_admit")
    monkeypatch.setenv("MINDROOM_DATABASE_URL", target.database_url)
    config = _config_with_one_workflow() | {"workflow_runs": {"backend": "postgres", "postgres_schema": target.schema}}

    async def fail_to_launch(*_args: object) -> None:
        msg = "lost workflow launcher"
        raise OSError(msg)

    monkeypatch.setattr(_headless_workflow, "_run_root", fail_to_launch)
    with pytest.raises(OSError, match="lost workflow launcher"):
        await run_workflow(config, agent="coder", storage=tmp_path, source="def main(args): return 42")

    directory = tmp_path / "control_state" / "workflow_runs"
    with closing(WorkflowRunStore.from_database(target.store_database(), sqlite_path=directory / "unused")) as store:
        (run,) = store.list_runs(include_finished=False)
    assert run.state is WorkflowRunState.STARTING
    assert (directory / "locks" / f"{run.owner}.lock").is_file()

    # A second pod cannot recover the first one's run, so its admission is refused at the shared quota.
    other = tmp_path / "other"
    with pytest.raises(HeadlessConfigError, match="1 workflow runs in progress"):
        await run_workflow(config, agent="coder", storage=other, source="def main(args): return 42")
    assert not list((other / "control_state" / "workflow_runs" / "locks").glob("*.lock"))


@pytest.mark.asyncio
async def test_postgres_headless_recovery_only_reclaims_local_owner_locks(
    tmp_path: Path,
    postgres_journal_url: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second pod can use the same workflow store but must never cancel a run for which it has no lock file."""
    db = postgres_schema_target(postgres_journal_url, prefix="workflow_headless")
    monkeypatch.setenv("MINDROOM_DATABASE_URL", db.database_url)
    authored = _config("workflow") | {"workflow_runs": {"backend": "postgres", "postgres_schema": db.schema}}
    root_a, root_b = tmp_path / "pod-a", tmp_path / "pod-b"
    paths_a = resolve_runtime_paths(config_path=root_a / "config.yaml", storage_path=root_a)
    paths_b = resolve_runtime_paths(config_path=root_b / "config.yaml", storage_path=root_b)
    assert paths_a.control_state_root is not None
    assert paths_b.control_state_root is not None
    config = validate_config(authored, agent="coder", storage=root_b, workflow=True)
    identity = ToolExecutionIdentity(
        "headless",
        "coder",
        "@alice:localhost",
        None,
        None,
        None,
        f"headless:{uuid4().hex}",
    )
    owner_id = f"inline:{uuid4().hex}"
    plugins = config_plugins(config, paths_b)
    async with headless._requester_context(config, paths_b, identity, plugins=plugins) as authority:
        pod_b = DetachedToolRuntime(authority, identity)
        pod_a = replace(pod_b, authority=replace(authority, runtime_paths=paths_a))
        async with _detached_store(pod_a) as store_a, _detached_store(pod_b) as store_b:
            engine = _headless_workflow._new_engine(_Owner(pod_a, store_a))
            try:
                run = await reserve_workflow(WorkflowLimits(), engine, pod_a, owner_id, {"source": "pass"})
                run = store_a.update_run(run.run_id, run.epoch, state=WorkflowRunState.RUNNING, attempt=1)
            finally:
                await engine.close()
            lock = paths_a.control_state_root / "workflow_runs" / "locks" / f"{owner_id}.lock"
            lock.parent.mkdir(parents=True, exist_ok=True)
            lock.touch(mode=0o600)
            with advisory_file_lock(lock):
                assert await _headless_workflow.recover_tool_workflows(pod_a, store_a, [run]) == [run]
                assert await _headless_workflow.recover_tool_workflows(pod_b, store_b, [run]) == [run]
                other_engine = _headless_workflow._new_engine(_Owner(pod_b, store_b))
                try:
                    assert await recover_runs(other_engine, lambda _job: "ended", lambda _job: asyncio.Lock()) == []
                    assert store_b.get_run(run.run_id) == run
                finally:
                    await other_engine.close()
                async with _headless_workflow.execute_workflow(
                    pod_b,
                    {"source": "def main(args): return 42"},
                    workdir=None,
                    mcp=None,
                    headers=lambda *_: nullcontext(),
                    wall_deadline=monotonic() + 12,
                    standalone=True,
                ) as (completed, active_store):
                    assert (completed.state, completed.result) == (WorkflowRunState.COMPLETED, 42)
                    assert active_store.get_run(run.run_id) == run
                    locks_b = paths_b.control_state_root / "workflow_runs" / "locks"
                    assert (locks_b / f"{completed.owner}.lock").is_file()
                    assert not (locks_b / lock.name).exists()
            assert not store_b.database_path.exists()
            (abandoned,) = await _headless_workflow.recover_tool_workflows(pod_a, store_a, [run])
            assert abandoned.state is WorkflowRunState.INTERRUPTED
            assert store_b.get_run(run.run_id) == abandoned
            assert not lock.exists()


_BUDGET_SCHEMA_SOURCE = f"""\
from mindroom.workflow import agent

def main(args):
    return agent("Find a count", model="worker", schema={dict(COUNT_SCHEMA, additionalProperties=False)!r})
"""


@pytest.mark.asyncio
async def test_headless_workflow_tighter_live_cap_survives_rpc_and_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    workflow_database: ResolvedStoreDatabase,
) -> None:
    """An RPC node wraps at the workflow cap, and a resume uses only the unspent part of its new total cap."""
    config = _config("workflow", "shell")
    if workflow_database.backend == "postgres":
        assert workflow_database.database_url is not None
        monkeypatch.setenv("MINDROOM_DATABASE_URL", workflow_database.database_url)
        postgres = {"backend": "postgres", "postgres_schema": workflow_database.postgres_schema}
        config.update(session_storage=postgres, workflow_runs=postgres)
    config["models"]["worker"] = priced_model("worker")
    lead = ScriptedModel(
        [
            calls(
                _inline_write(
                    "start",
                    "start",
                    source=_BUDGET_SCHEMA_SOURCE,
                    max_cost_usd=0.10,
                ),
            ),
            answer("Final synthesis"),
        ],
    )
    worker = ScriptedModel(
        [
            calls(tool_call("run_shell_command", "work", args="echo 2"), metrics=usage(92_000, 0)),
            answer('{"count": 2}'),
            calls(tool_call("run_shell_command", "work-resumed", args="echo 3"), metrics=usage(54_000, 0)),
            answer('{"count": 3}'),
        ],
        identity=ModelIdentity(id="worker", provider="OpenAI"),
    )
    install_model_providers(monkeypatch, {"default": lead, "worker": worker})
    launch_child = agent_nodes.launch_child

    async def rpc_without_caller_context(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        with run_cost_budget_scope(None):
            return await launch_child(*args, **kwargs)

    monkeypatch.setattr(agent_nodes, "launch_child", rpc_without_caller_context)
    async with HeadlessSession(config, agent="coder", storage=tmp_path, max_cost_usd=2) as session:
        result = await session.send("Run workflow", max_cost_usd=1)
        assert result.text == "Final synthesis"
        report = json.loads(_last_tool_result(lead.requests[-1]))
        run_id = report["run_id"]
        assert (report["status"], report["report"]) == ("completed", {"count": 2})
        assert report["budget_stopped"]["child_spend_usd"] == pytest.approx(0.092)
        assert report["budget_stopped"]["limiting_scope"] == "explicit_cap"
        assert lookup_workflow_budget_binding(run_id) is None
        lead.turns.extend(
            [
                calls(
                    _inline_write(
                        "resume",
                        "resume",
                        run_id=run_id,
                        max_cost_usd=0.15,
                        rerun=["n1"],
                    ),
                ),
                answer("Resumed synthesis"),
            ],
        )
        resumed = await session.send("Resume workflow", max_cost_usd=1)

    assert [bool(request.tools) for request in worker.requests] == [True, False, True, False]
    assert resumed.text == "Resumed synthesis"
    assert resumed.run_metadata["run_cost_budget"]["child_spend_usd"] == pytest.approx(0.054)
    assert resumed.run_metadata["run_cost_budget"]["run_remaining_usd"] == pytest.approx(0.946)
    report = json.loads(_last_tool_result(lead.requests[-1]))
    assert (report["status"], report["report"]) == ("completed", {"count": 3})
    assert report["budget_stopped"]["child_spend_usd"] == pytest.approx(0.054)
    assert lookup_workflow_budget_binding(run_id) is None
    database_path = tmp_path / "control_state/workflow_runs/workflow_runs.sqlite3"
    with closing(WorkflowRunStore.from_database(workflow_database, sqlite_path=database_path)) as store:
        assert store.get_run(run_id).max_cost_usd == pytest.approx(0.15)
        assert [node.result for node in store.nodes(run_id) if node.kind == "agent"] == [{"count": 3}]


@pytest.mark.asyncio
async def test_standalone_child_budget_report_includes_workflow_attempt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The uncapped lead sees its stopped child's own spend plus the workflow spend, exactly once."""
    config = _config("workflow", delegate_to=["coder"])
    for name in ("child", "worker"):
        config["models"][name] = priced_model(name)
    lead = ScriptedModel(
        [calls(tool_call("run_subagent", "child", task="Look", model="child", max_cost_usd=0.10)), answer("Done")],
    )
    source = 'from mindroom.workflow import agent\ndef main(args): return agent("Look", model="worker")'
    child = ScriptedModel(
        [calls(tool_call("workflow_write", "wf", action="start", source=source), metrics=usage(20_000, 0))],
        identity=ModelIdentity(id="child", provider="OpenAI"),
    )
    worker = ScriptedModel(
        [answer("Finding", usage(90_000, 0))],
        identity=ModelIdentity(id="worker", provider="OpenAI"),
    )
    install_model_providers(monkeypatch, {"default": lead, "child": child, "worker": worker})

    assert (await run_turn(config, agent="coder", prompt="Look", storage=tmp_path)).text == "Done"
    assert len(child.requests) == len(worker.requests) == 1
    report = json.loads(_last_tool_result(lead.requests[-1]))
    assert report["budget_stopped"]["child_spend_usd"] == pytest.approx(0.11)


@pytest.mark.asyncio
async def test_headless_workflow_reports_budget_stop_between_nodes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One final answer spends the cap; the refused second node reports which cap was reached."""
    config = _config("workflow")
    config["models"]["worker"] = priced_model("worker")
    source = """\
from mindroom.workflow import agent

def main(args):
    agent("First", model="worker")
    return agent("Second", model="worker")
"""
    lead = ScriptedModel(
        [
            calls(
                _inline_write(
                    "wf",
                    "start",
                    source=source,
                    max_cost_usd=0.10,
                ),
            ),
            answer("Done"),
        ],
    )
    worker = ScriptedModel(
        [answer("Finding", usage(100_000, 0))],
        identity=ModelIdentity(id="worker", provider="OpenAI"),
    )
    install_model_providers(monkeypatch, {"default": lead, "worker": worker})

    assert (await run_turn(config, agent="coder", prompt="Look", storage=tmp_path, max_cost_usd=1)).text == "Done"
    assert len(worker.requests) == 1
    report = json.loads(_last_tool_result(lead.requests[-1]))
    assert report["status"] == "interrupted"
    assert report["budget_stopped"]["child_spend_usd"] == pytest.approx(0.10)
    assert report["budget_stopped"]["limiting_scope"] == "explicit_cap"


@pytest.mark.asyncio
async def test_schema_corrections_share_one_workflow_branch_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two invalid answers cost $0.42 together, exceeding the $0.375 share while a sibling is active."""
    done = tmp_path / "count-done"
    source = """\
from pathlib import Path

from mindroom.workflow import WorkflowError, agent, parallel

def count(done):
    try:
        return agent("Count items", model="count", schema={"type": "integer"})
    except WorkflowError:
        return "count stopped"
    finally:
        Path(done).touch()

def main(args):
    return parallel(lambda: count(args["done"]), lambda: agent("Look for context", model="sibling"))
"""
    config = _config("workflow", "shell")
    for name in ("count", "sibling"):
        config["models"][name] = priced_model(name)
    sibling_active = asyncio.Event()

    async def wait_for_sibling() -> None:
        async with asyncio.timeout(10):
            await sibling_active.wait()

    async def hold_sibling() -> None:
        sibling_active.set()
        await _wait_for_file(done)

    lead = ScriptedModel(
        [
            calls(
                _inline_write(
                    "start",
                    "start",
                    source=source,
                    args={"done": str(done)},
                    max_concurrent=2,
                ),
            ),
            answer("Done"),
        ],
    )
    count = ScriptedModel(
        [
            [Await(wait_for_sibling), *answer("invalid", usage(210_000, 0))],
            answer("still invalid", usage(210_000, 0)),
            answer("2", usage(210_000, 0)),
        ],
        identity=ModelIdentity(id="count", provider="OpenAI"),
    )
    sibling = ScriptedModel(
        [
            [
                Await(hold_sibling),
                *calls(tool_call("run_shell_command", "check", args="echo context"), metrics=usage(300_000, 0)),
            ],
            answer("Sibling findings", usage(20_000, 0)),
        ],
        identity=ModelIdentity(id="sibling", provider="OpenAI"),
    )
    install_model_providers(monkeypatch, {"default": lead, "count": count, "sibling": sibling})

    result = await run_turn(config, agent="coder", prompt="Run workflow", storage=tmp_path, max_cost_usd=1)

    assert len(count.requests) == 2
    assert len(sibling.requests) == 2
    assert result.text == "Done"
    report = json.loads(_last_tool_result(lead.requests[-1]))
    assert (report["status"], report["report"]) == ("completed", ["count stopped", "Sibling findings"])
    stop = report["budget_stopped"]
    assert stop["limiting_scope"] == "branch_share"
    assert stop["binding_spend_usd"] == pytest.approx(0.42)
    assert stop["child_spend_usd"] == pytest.approx(0.74)
    assert stop["child_remaining_usd"] == pytest.approx(0.01)


@pytest.mark.asyncio
@pytest.mark.parametrize("caller_cap", [1, None], ids=["capped-caller", "uncapped-caller"])
async def test_workflow_delegate_tool_preserves_explicit_child_cap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caller_cap: float | None,
) -> None:
    """A delegate tool call converted to an agent node wraps up below its own cap, below the shared pool."""
    source = """\
from mindroom.workflow import tool

def main(args):
    return tool("delegate", "run_subagent", task="Find a count", model="worker", max_cost_usd=0.1)
"""
    config = _config("workflow", "shell", delegate_to=["coder"])
    config["models"]["worker"] = priced_model("worker")
    lead = ScriptedModel(
        [
            calls(_inline_write("start", "start", source=source)),
            answer("Done"),
        ],
    )
    worker = ScriptedModel(
        [calls(tool_call("run_shell_command", "work", args="echo 2"), metrics=usage(92_000, 0)), answer("Two")],
        identity=ModelIdentity(id="worker", provider="OpenAI"),
    )
    install_model_providers(monkeypatch, {"default": lead, "worker": worker})
    async with HeadlessSession(config, agent="coder", storage=tmp_path, max_cost_usd=caller_cap) as session:
        await session.send("Run workflow")
        report = json.loads(_last_tool_result(lead.requests[-1]))
        assert (report["status"], report["report"]) == ("completed", "Two"), report
        stop = report["budget_stopped"]
        assert stop["binding_cap_usd"] == pytest.approx(0.10)
        assert stop["binding_spend_usd"] == pytest.approx(0.092)
        if caller_cap is None:
            assert not {"run_cap_usd", "child_spend_usd"} & stop.keys()
            assert stop["child_remaining_usd"] is None
        else:
            assert stop["run_cap_usd"] == caller_cap
            assert stop["child_spend_usd"] == pytest.approx(0.092)
        assert "stop_reason" not in report["runtime"]
        [node] = report["nodes"]
        assert (node["status"], node["stop_reason"], node["steps"]) == ("completed", "cost_limit", 2)
        lead.turns.extend(
            [
                calls(
                    _inline_write(
                        "resume",
                        "resume",
                        run_id=report["run_id"],
                        source="def main(args): return 'clean'",
                    ),
                ),
                answer("Resumed"),
            ],
        )
        await session.send("Resume with clean source")

    assert len(worker.requests) == 2
    assert not worker.requests[-1].tools
    resumed = json.loads(_last_tool_result(lead.requests[-1]))
    assert (resumed["run_id"], resumed["status"], resumed["report"]) == (report["run_id"], "completed", "clean")
    assert resumed["runtime"]["status"] == "completed"
    assert "stop_reason" not in resumed["runtime"]


@pytest.mark.asyncio
@pytest.mark.parametrize("exhausted", [False, True])
async def test_standalone_workflow_uses_the_host_ledger_without_charging_its_spend_to_nodes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    exhausted: bool,
) -> None:
    """A standalone workflow gets the whole run pool, but drains normally if the outer cap is observed."""
    config = _config("workflow", default_subagent_model="worker")
    config["models"]["worker"] = priced_model("worker")
    outer = RunCostBudget(1)
    outer.record_spend("earlier", 0.12, is_child=False)
    budget = outer.for_send(0.9, 0.25)

    async def observe() -> None:
        assert current_run_cost_budget() is budget
        if exhausted:
            budget.record_observed_total_usd(1.1)

    model = ScriptedModel(
        [[Await(observe), *answer("Finding", usage(600_000, 0))], answer("Done")],
        identity=ModelIdentity(id="worker", provider="OpenAI"),
    )
    install_model_providers(monkeypatch, {"worker": model})
    result = await run_workflow(
        config,
        agent="coder",
        storage=tmp_path,
        cost_budget=budget,
        source='from mindroom.workflow import agent\ndef main(args):\n    agent("First")\n    return agent("Second")',
    )
    assert result.usage.cost_usd == pytest.approx(0.6)
    assert outer.child_spend_usd == pytest.approx(0.6)
    if exhausted:
        assert len(model.requests) == 1
        assert (result.state, result.error) == (
            WorkflowRunState.INTERRUPTED,
            "Stopped at the cost limit ($1.10 of $1.00).",
        )
    else:
        assert (result.state, result.result) == (WorkflowRunState.COMPLETED, "Done")
        assert outer.total_spend_usd == pytest.approx(0.72)


@pytest.mark.asyncio
async def test_standalone_workflow_node_meter_matches_host_ledger_admission(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The host's child reserve does not apply inside a standalone workflow."""
    config = _config("workflow", "calculator", default_subagent_model="worker")
    config["models"]["worker"] = priced_model("worker") | {"pricing": {"input": 1_000, "output": 1}}
    budget = RunCostBudget(10)

    async def check_admission() -> None:
        scope = running_child_id()
        assert scope is not None
        limit = budget.child_admission_limit(scope)
        assert (limit.spent_usd, limit.cap_usd, limit.remaining_usd) == (8, 10, 2)
        assert budget.children_exhausted  # In contrast, unscoped callers do use the reserve.

    model = ScriptedModel(
        [
            calls(tool_call("calculate", "first", action="add", a=1, b=2)),
            calls(tool_call("calculate", "second", action="add", a=2, b=3)),
            calls(tool_call("calculate", "third", action="add", a=3, b=4), metrics=usage(8_000, 0)),
            [Await(check_admission), *answer("Done")],
        ],
        identity=ModelIdentity(id="worker", provider="OpenAI"),
    )
    install_model_providers(monkeypatch, {"worker": model})
    result = await run_workflow(
        config,
        agent="coder",
        storage=tmp_path,
        cost_budget=budget,
        source='from mindroom.workflow import agent\ndef main(args): return agent("Count")',
    )

    assert (result.state, result.result) == (WorkflowRunState.COMPLETED, "Done")
    [meter] = [
        message.get_content_string() for message in model.requests[-1].messages if is_context_gauge_message(message)
    ]
    assert "cost $8.00/$10.0 80% ($2.00 left;" in meter
    assert "child pool" not in meter
    assert "$0.000 left" not in meter


@pytest.mark.asyncio
async def test_workflow_agent_calls_and_follow_ups_obey_the_model_allowlist(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both self-copies and named targets must use an allowed alias in a real workflow."""
    config = _config(
        "workflow",
        default_subagent_model="fast",
        allowed_subagent_models=["fast"],
        delegate_to=["helper"],
    )
    config["models"]["fast"] = priced_model("fast")
    config["agents"]["helper"] = {"display_name": "Helper"}
    model = ScriptedModel([answer(text) for text in ("Self", "Named", "First", "Follow-up")])
    install_model_providers(monkeypatch, {"fast": model})
    source = """\
from mindroom.workflow import AgentError, agent, spawn

def main(args):
    results = [agent("Self-copy"), agent("Named target", agent_name="helper", model="fast")]
    for options in ({"model": "default"}, {"agent_name": "helper"}):
        try:
            agent("Refused", **options)
        except AgentError as exc:
            results.append(str(exc))
    helper = spawn("reviewer", agent_name="helper", model="fast")
    return [*results, helper.ask("First"), helper.ask("Follow up")]
"""
    result = await run_workflow(config, agent="coder", storage=tmp_path, source=source)
    assert result.state == WorkflowRunState.COMPLETED, result.error
    refusal = "Cannot delegate: model is not allowed. Allowed models: fast."
    assert result.result == ["Self", "Named", refusal, refusal, "First", "Follow-up"]
    assert len(model.requests) == 4


@pytest.mark.asyncio
async def test_standalone_workflow_does_not_launch_at_the_cost_limit(tmp_path: Path) -> None:
    """A pre-exhausted host ledger prevents even a workflow with no nodes from starting a script."""
    budget = RunCostBudget(1)
    budget.record_observed_total_usd(1)
    result = await run_workflow(
        _config("workflow"),
        agent="coder",
        storage=tmp_path,
        cost_budget=budget,
        source='def main(args): return "done"',
    )

    assert (result.state, result.error) == (WorkflowRunState.INTERRUPTED, "Stopped at the cost limit ($1.00 of $1.00).")
    assert result.result is None
    assert result.usage.cost_usd == 0.0
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path)
    assert not ScriptRunStore(paths).list_runs()


@pytest.mark.asyncio
@pytest.mark.parametrize("advisory", [False, True])
async def test_time_only_workflow_shares_its_wall_window_over_loopback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    advisory: bool,
) -> None:
    """The child's job sees the runtime window even with no cost ledger and no enforced deadline."""
    wall = WallTimeBudget(monotonic() - 2, 1) if advisory else None

    async def check_wall() -> None:
        bound = current_wall_time_budget()
        assert bound is not None
        assert current_run_cost_budget() is None
        if advisory:
            assert bound is wall
            assert bound.elapsed_seconds() > bound.seconds
        else:
            assert bound.seconds == 60

    install_model_providers(monkeypatch, {"default": ScriptedModel([[Await(check_wall), *answer("Done")]])})
    result = await run_workflow(
        _config("workflow"),
        agent="coder",
        storage=tmp_path,
        wall_budget=wall,
        max_wall_seconds=None if advisory else 60,
        source='from mindroom.workflow import agent\ndef main(args): return agent("Check")',
    )
    assert (result.state, result.result) == (WorkflowRunState.COMPLETED, "Done"), result.error


@pytest.mark.asyncio
async def test_run_workflow_rejects_two_cost_limits(tmp_path: Path) -> None:
    """A supplied ledger and a workflow-local ceiling are mutually exclusive."""
    with pytest.raises(ValueError, match="either max_cost_usd or cost_budget"):
        await run_workflow({}, agent="coder", storage=tmp_path, max_cost_usd=1, cost_budget=RunCostBudget(1))


@pytest.mark.asyncio
@pytest.mark.parametrize("use_host_ledger", [False, True], ids=["workflow-cap", "host-ledger"])
async def test_standalone_workflow_explicit_node_cap_uses_the_full_run_pool(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    use_host_ledger: bool,
) -> None:
    """An explicit node cap does not reintroduce the child reserve in a standalone workflow."""
    config = _config("workflow", "shell")
    config["models"]["default"] = priced_model()
    worker = ScriptedModel(
        [calls(tool_call("run_shell_command", "work", args="echo 2"), metrics=usage(800_000, 0)), answer("Ready")],
        identity=ModelIdentity(id="scripted", provider="OpenAI"),
    )
    install_model_providers(monkeypatch, {"default": worker})
    result = await run_workflow(
        config,
        agent="coder",
        storage=tmp_path,
        source='from mindroom.workflow import agent\ndef main(args): return agent("Go", max_cost_usd=1)',
        max_cost_usd=None if use_host_ledger else 1,
        cost_budget=RunCostBudget(1) if use_host_ledger else None,
    )

    assert (result.state, result.result) == (WorkflowRunState.COMPLETED, "Ready"), result.error
    assert len(worker.requests) == 2
    assert result.usage.cost_usd == pytest.approx(0.8)


@pytest.mark.asyncio
@pytest.mark.parametrize("use_host_ledger", [False, True], ids=["workflow-cap", "host-ledger"])
@pytest.mark.parametrize("wraps", [False, True], ids=["full-run-pool", "explicit-wrap"])
async def test_standalone_workflow_delegates_under_the_full_run_pool(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    use_host_ledger: bool,
    wraps: bool,
) -> None:
    """A node and its delegate use the workflow's headroom for enforcement and reporting."""
    config = _config("workflow", "shell", delegate_to=["coder"])
    config["models"] = {"default": priced_model(), "worker": priced_model("worker")}
    cap, tokens = (0.5, 460_000) if wraps else (1, 800_000)
    lead = ScriptedModel(
        [
            calls(tool_call("run_subagent", "child", task="Find a count", model="worker", max_cost_usd=cap)),
            answer("Done"),
        ],
        identity=ModelIdentity(id="scripted", provider="OpenAI"),
    )
    worker = ScriptedModel(
        [calls(tool_call("run_shell_command", "work", args="echo 2"), metrics=usage(tokens, 0)), answer("Two")],
        identity=ModelIdentity(id="worker", provider="OpenAI"),
    )
    install_model_providers(monkeypatch, {"default": lead, "worker": worker})

    budget = RunCostBudget(1, child_budget_fraction=0.25) if use_host_ledger else None
    result = await run_workflow(
        config,
        agent="coder",
        storage=tmp_path,
        source='from mindroom.workflow import agent\ndef main(args): return agent("Delegate")',
        max_cost_usd=None if use_host_ledger else 1,
        cost_budget=budget,
    )

    assert (result.state, result.result) == (WorkflowRunState.COMPLETED, "Done"), result.error
    assert len(worker.requests) == 2
    tool_result = _last_tool_result(lead.requests[-1])
    assert "Two" in tool_result
    assert result.usage.cost_usd == pytest.approx(tokens / 1_000_000)
    if wraps:
        assert not worker.requests[-1].tools
        assert json.loads(tool_result)["budget_stopped"]["child_remaining_usd"] == pytest.approx(0.54)
        if budget is not None:
            assert budget.format_budget_status()["child_remaining_usd"] == 0


@pytest.mark.asyncio
async def test_standalone_workflow_enforces_its_own_budget_between_requests(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A standalone workflow stops the next paid request at its cap without charging an ambient budget."""
    config = _config("workflow", "shell")
    config["models"]["default"]["pricing"] = {"input": 1, "output": 1}
    worker = ScriptedModel(
        [calls(tool_call("run_shell_command", "work", args="echo 2"), metrics=usage(800_000, 0)), answer("Ready")],
        identity=ModelIdentity(id="scripted", provider="OpenAI"),
    )
    install_model_providers(monkeypatch, {"default": worker})
    ambient = RunCostBudget(1)
    ambient.record_spend("other", 0.8, is_child=True)
    with run_cost_budget_scope(ambient):
        result = await run_workflow(
            config,
            agent="coder",
            storage=tmp_path,
            source='from mindroom.workflow import agent\ndef main(args): return agent("Go")',
            max_cost_usd=0.5,
        )
    assert result.state is not WorkflowRunState.COMPLETED
    assert len(worker.requests) == 1
    assert result.usage.cost_usd == pytest.approx(0.8)
    assert ambient.child_spend_usd == pytest.approx(0.8)


@pytest.mark.asyncio
async def test_headless_workflow_rejects_resource_profile_before_reserving(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An authored profile is rejected even if a caller bypasses the offered schema."""
    lead = ScriptedModel(
        [
            calls(
                tool_call(
                    "workflow_write",
                    "start",
                    action="start",
                    source="def main(args): return 1",
                    resource_profile="large",
                ),
            ),
            answer("Done"),
        ],
    )
    install_model_providers(monkeypatch, {"default": lead})
    await run_turn(_config("workflow"), agent="coder", storage=tmp_path, prompt="Start workflow")
    assert "resource_profile requires a workflow worker backend" in _last_tool_result(lead.requests[-1])
    assert (
        "resource_profile"
        not in next(tool for tool in lead.requests[0].tools if tool.name == "workflow_write").description
    )
    with closing(WorkflowRunStore(tmp_path / "control_state/workflow_runs/workflow_runs.sqlite3")) as store:
        assert not store.list_runs()
