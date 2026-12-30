"""The `workflow` toolkit: start a workflow run as a background job, read it, cancel it, and resume it."""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections import Counter
from contextlib import asynccontextmanager, nullcontext, suppress
from dataclasses import replace
from functools import partial, wraps
from typing import TYPE_CHECKING, Any, Literal, cast
from uuid import uuid4

from pydantic import ValidationError

from mindroom.background_tasks import run_blocking_or_compensate, run_blocking_until_complete
from mindroom.budgets.limits import limit_reached
from mindroom.budgets.run_budget import binding_budget_facts
from mindroom.config.main import Config  # noqa: TC001  # resolved by tool contract introspection
from mindroom.constants import RuntimePaths  # noqa: TC001  # resolved by tool contract introspection
from mindroom.custom_tools._model_catalog import format_model_catalog
from mindroom.delegation.lifecycle import budget_for_child_admission, running_child_id, running_child_run
from mindroom.delegation.state import child_execution_identity
from mindroom.dispatch_source import is_automation_source_kind
from mindroom.matrix.event_types import WORKFLOW_ANSWER_EVENT_TYPE
from mindroom.matrix.state import resolve_room_aliases
from mindroom.tool_jobs.control import job_owns_execution, job_stopped_by_shutdown
from mindroom.tool_jobs.detached import ManagedWorkflowToolkit, current_detached_job_turn
from mindroom.tool_jobs.instances import get_background_runtime
from mindroom.tool_jobs.results import ToolResultPayload, encode_result_payload
from mindroom.tool_jobs.runtime import (
    JOB_ID_LENGTH,
    JOB_TURN_RESTRICTIONS_KEY,
    BackgroundOutcome,
    JobSpec,
    legacy_call_job_id,
    workflow_job_standing,
)
from mindroom.tool_system.agent_tool_calls import cli_dispatch_active
from mindroom.tool_system.authoring import Toolkit, tool
from mindroom.tool_system.context_scope import (
    current_tool_call,
    get_detached_requester_context,
    get_tool_runtime_context,
)
from mindroom.tool_system.invocation import DETACHED_SESSION_ID
from mindroom.tool_system.output_files import active_tool_output_file_request, current_tool_output_file_request
from mindroom.tool_system.runtime_context import (
    DetachedToolRuntime,
    ToolRuntimeContext,
    current_execution_identity,
    tool_runtime_context,
    with_derived_turn_restrictions,
)
from mindroom.tool_system.tool_schema import closed_parameters, validated_entrypoint
from mindroom.tool_system.worker_routing import durable_conversation_scope, parse_tool_execution_identity_payload
from mindroom.tools.native_helpers import validate_action_params
from mindroom.turn_origin import TurnIntent
from mindroom.workers.models import ScriptResourceProfileName  # noqa: TC001 - the tool schema reads it at runtime.
from mindroom.workflow_constants import WORKFLOW_SCOPE_RECEIPT_PREFIX
from mindroom.workflow_runs.agent_nodes import skip_agent
from mindroom.workflow_runs.answers import handle_workflow_answer
from mindroom.workflow_runs.limits import (
    WorkflowLimits,
    ceiling,
    duration_seconds,
    node_runtime_facts,
    receive_workflow_attempt_cost,
    received_workflow_budget_stop,
    run_usage,
    run_usage_with_breakdown,
    workflow_cost_limit,
    workflow_delivery,
    workflow_runtime_facts,
)
from mindroom.workflow_runs.models import (
    LIVE_NODE_STATES,
    NESTED_CALLER_OWNER_PREFIX,
    SERVED_RUN_STATES,
    TERMINAL_RUN_STATES,
    Amendment,
    WorkflowNodeState,
    WorkflowRun,
    WorkflowRunState,
    display_run_status,
    nested_owner_parent,
)
from mindroom.workflow_runs.nodes import resolve_source
from mindroom.workflow_runs.peers import all_messages, all_state, steer
from mindroom.workflow_runs.replay import calling_node, fanout_branch, nested_key, result_digest
from mindroom.workflow_runs.saved import list_saved, save_source
from mindroom.workflow_runs.start import (
    preflight_source,
    reserve_workflow,
    start_workflow_hooks,
    validate_max_concurrent,
    workflow_jobs_enabled,
    workflow_limits,
    workflow_resource_profiles_available,
)
from mindroom.workflow_runs.store import (
    WorkflowRunNotFoundError,
    WorkflowRunStore,
    WorkflowRunStoreError,
    matches_detached_owner,
    open_workflow_run_store,
    owned_run,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Mapping

    import nio

    from mindroom.tool_jobs.runtime import BackgroundJob, ToolJobRuntime
    from mindroom.tool_system.runtime_context import ToolExecutionContext
    from mindroom.tool_system.tool_function import ToolFunction
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity
    from mindroom.workflow_runs.engine import WorkflowEngine
    from mindroom.workflow_runs.models import WorkflowNode

__all__ = ["WorkflowTools", "continued_workflow_job", "handle_workflow_event", "stopped_workflow_job"]

_WORKFLOW_READ = "workflow_read"
_WORKFLOW_WRITE = "workflow_write"
_WORKFLOW_WRITE_DESCRIPTION = """\
Run durable Python with `start` using one of `source`, `path`, or saved `name` (optional `resource_profile`, `max_cost_usd`). Use `resume` (optional `source`/`path`/`rerun`), `cancel`, or `save` by `run_id`.
Same conversation: `steer` sends a `message` to `inbox()`; `amend` queues full `source` or `path` with `reason` for future steps.
`skip` requests stopping one direct parallel reviewer by `node_id` and `reason`; queue an amendment first unless the script handles the skip.
Read source with `workflow_read(action="get", run_id=run_id, include_source=True)` and check `amendments` (`queued` isn't applied).

    from mindroom.workflow import agent, parallel, shell
    def main(args):
        return parallel([
            lambda: agent(args["review"], agent_name=args.get("agent")),
            lambda: shell("pytest").output,
        ])

agent(task, agent_name=...) runs a fresh agent. shell(cmd) -> .ok, .exit_code, .output. MindRoom calls main(args). Return text or JSON. Write through shell/tool/agent so replay keeps their results. Check indeterminate effects before rerunning.
Managed root starts/resumes return jobs by default. A positive background_after bounds the wait. Nested calls and live controls stay inline; omit background_after. Headless jobs end when the send ends; wait or collect before answering.
Call workflow_read(action="help") for the SDK, a live amendment example, saved workflows, and available agents and models.
"""
_WORKFLOW_SDK_GUIDE = """\
Change a running workflow

Only the original requester can control a root run through the owning agent's own Matrix bot in the same room and thread, with current direct workflow access and normal approvals.
Live controls return inline; omit `background_after`.
- To advise the script, call `workflow_write(action="steer", run_id=run_id, message="Prioritize latency")`.
  This delivers owner mail without interrupting the script, which must read `inbox()` to act on it.
- To change future steps, fetch the current `source` with `workflow_read(action="get", run_id=run_id, include_source=True)`.
  Pass the complete replacement with `workflow_write(action="amend", run_id=run_id, source=replacement_source, reason="Benchmark before review")`, or give a workspace `path` instead of `source`.
  Keep completed and in-flight SDK calls identical, including their arguments, order, and parallel groups.
  No hook or checkpoint is needed: validation starts before a new top-level durable call or successful return from `main`, without interrupting active calls, groups, or nested workflows.
  A pending peer or human wait can delay that boundary indefinitely.
  Recorded SDK effects aren't repeated and the budget isn't reset; direct Python side effects aren't protected.
  A `queued` receipt isn't acceptance. The original owning agent gets an automatic follow-up when the amendment settles, if it can still respond there with workflow access.
  If you need to verify the outcome, use `workflow_read(action="get", run_id=run_id)` and match the proposal ID in `amendments`: `applied`, `rejected` (original stays in charge), or `overtaken`.
- To use enough completed reviews, find the running standalone agent with `workflow_read(action="get")`, then use `action="node"` for its `branch.group_id` and zero-based `branch.index`.
  Unless the script already handles the intended skip, FIRST use amend to queue a full replacement wrapping the identical group (or enclosing saved `run()`) in `except PartialFailure as e`.
  Require the expected failed index and `AgentError(kind="skipped")` in `e.errors`, re-raise other errors, and use `e.results` with its original indexes.
  THEN call `workflow_write(action="skip", run_id=run_id, node_id="n10", reason="Nine reviews suffice")` without waiting for amend to apply; pass the observed `attempt` after the first attempt.
  Skip requests stop only that reviewer, not sessions, proxy calls or schema correction turns; they neither undo tools nor replace a real answer.
  Give reviewers material upfront or use known read-only tools: even `git diff` via a general shell can make a stop indeterminate.
  `requested` isn't a skip result. The same automatic follow-up reports the reviewer's actual outcome.
  To verify, use `workflow_read(action="node", run_id=run_id, node_id=node_id)` and check that the node is from the requested attempt; use `get` for the amendment decision and final report.
  A clean skip can offer the amendment when the group has joined, not during it; without a handler, an uncaught skip still fails the run.

Before (tests are running, review has not started):
```python
from mindroom.workflow import agent, shell
def main(args):
    tests = shell("python -m pytest").output
    return {"tests": tests, "review": agent("Review the current change.")}
```

After (submit the whole script):
```python
from mindroom.workflow import agent, parallel, shell
def main(args):
    tests = shell("python -m pytest").output
    checks = parallel([
        lambda: shell("python -m timeit 'sum(range(100000))'").output,
        lambda: agent("As a performance expert, identify likely bottlenecks in the current change."),
    ])
    return {"tests": tests, "checks": checks, "review": agent("Review the current change.")}
```

Advanced workflow reference

- Fresh copies from agent(task, ...) do not inherit the conversation. Supply context in task. system_prompt replaces the role; tools/skills/knowledge narrow access (require system_prompt). A saved subagents/<profile>.md provides persona options. timeout is seconds; worker/sandbox options match run_subagent. spawn(name, **agent_opts) creates a conversation; use sequential s.ask(message, *, schema=None, timeout=None). Use separate sessions for concurrent asks. Use s.fork() to branch at a settled turn with its tool-bearing history.
- agent() and s.ask() accept include_stop_reason=True to return AgentResult(answer, stop_reason). tool("delegate", "run_subagent", ...) returns only the answer. For example, 'cost_limit' can accompany a usable budget wrap-up; None means no persisted reason is available, not a guarantee of exhaustive completion. Return its fields, not the object itself, in a JSON report.
- agent and ask return parsed JSON with schema (JSON Schema dict); up to 5 turns to match, then AgentError kind "schema", or "indeterminate" if the agent used tools. schema excludes output_path, which saves the answer in the caller workspace.
  To persist validated JSON, get the value first, then call tool("filesystem.write_file", path=..., content=json.dumps(value, indent=2)). Avoid script-level open() for writes, which repeat on replay. Check for a "Wrote ..." confirmation: errors are returned as text. This requires the owner's filesystem toolkit (use shell() if unavailable), and the node request must fit within 1 MiB. Resume reuses the cached write receipt; rerun the node to recreate a manually deleted file.
- foreach(items, fn) and parallel([fn1, fn2]) return in input order and wait for siblings before raising PartialFailure. max_concurrent caps parallelism; name labels the group; foreach item_label should return room-safe display text. parallel(fn1, fn2) also works; pass callables, not results.
  For PartialFailure e, .ok is a list of succeeded results in input order. .results is a list in input order with None at failed positions; None can be a real result, so check i in e.errors. .errors is a dict[int, BaseException] keyed by 0-based position for failures only; iterate for i, exc in e.errors.items(), not zip(e.items, e.errors). .items is the original foreach() input list in input order, including failed positions, or None for parallel().
- shell(cmd, timeout=3600, tail=2000, ...) returns ShellResult: .ok is true if .exit_code (int) is 0; .output is combined formatted text (last 50 KiB per stream, subject to tailing). The layout is stdout then 'Stderr:' on exit 0, 'Exit code N' then 'Output:'/'Stderr:' on non-zero exit, or 'Stopped after Ns.' on timeout followed by any output sections. Sections appear only for streams with output; tail notices may be included. Redirect stderr in the command (2>/tmp/err.log or 2>/dev/null) when you need clean stdout on success.
  sandbox=True or mount_dir=... selects a sandbox; worker reuses a run-scoped pod; name labels the command; workdir=None uses the default starting directory (an override affects only that command). tool("kit.fn", **kwargs) calls an owner's tool.
- Unsandboxed children have send_peer_message(to, text), read_peer_messages(wait_seconds=0), list_peers(), get_shared_state(key=None), set_shared_state(key, value, expected_version=None), and ask_user(question, options=None). Name peers in prompts; use "*" for unfinished agents or "script" for the parent. Mail to unstarted peers queues. Reads return unread {messages: [{from, text, sent_at}], note?}; waits free a lane until mail or timeout. Use bounded loops of short waits (10-30s).
- In scripts, use send(to, text), inbox(wait_seconds=0), state.get(key, default=None) for the value, or state.get_versioned(key) for {found, value, version}, as in get_shared_state(key) (which also returns key; omit key for the full dict). Pass JSON values directly to state.set(key, value, expected_version=...). Omit expected_version for last-write-wins (state.set returns None), use 0 to create only if absent, or use the read version to update only on a match. On conflict the write returns {key, saved: false, conflict: true, version}; read again with state.get_versioned(key) or get_shared_state(key) before retrying. ask_user(question, options=None) waits without blocking other lanes. Headless runs cannot request input or tool approval.
- phase(title) labels calls (also a context manager); log(text) appends a progress line. status(text) replaces live run progress; status(None) or status("") clears it. now() and random() are remembered across resumes (UTC datetime and float in [0, 1)). tool and shell accept cached=False to repeat external checks on resume.
- Resume reuses results until a changed call (unchanged fan-out branches are retained). Only proven-unstarted effects auto-retry; indeterminate calls may have written. Inspect workflow_read(action="node") and verify effects before authorizing rerun=["n4"]. workflow_read(action="get") shows status, usage and logs. At max_cost_usd, active calls finish and a script whose calls all settled successfully may still return its report; any further work or blocking wait is refused and interrupts the run once idle. Resume with a higher cap to do more work. Managed root starts and resumes return jobs; nested calls wait for the report. Room approvals pause the waiting lane.
- Pass mindroom_output_path="..." to workflow_read(action="node") to save the full node detail as JSON.
- Save by run_id and name (1-64 chars, [a-z0-9][a-z0-9_-]{0,63}); document with module docstring and ARGS mapping. Start a saved name, or use run(name, args=None) within a script. Use short 3-6 word titles. For model=, use a listed name or name@level, not the ID in parentheses.
"""
_OWN_RUN = "A call of a run cannot cancel that run or one it is inside. Return from main() or raise to end the script."
_AT_MOST_ONE_SOURCE = "Give at most one of source or path."
_NEEDS_JOBS = "Workflows need background tool jobs. Set background_tool_jobs.enabled: true and do not exclude workflow."

_LOG_LINES = 20
_LOG_LINE_CHARS = 500
_NODE_DETAIL_CHARS = 8192
_TRUNCATED = "... [truncated]"

_FAILED = frozenset({WorkflowNodeState.FAILED, WorkflowNodeState.INDETERMINATE})
_NODE_FILTERS = {"active": LIVE_NODE_STATES, "failed": _FAILED, "all": frozenset(WorkflowNodeState)}
_READ_ALLOWED: dict[str, frozenset[str]] = {
    "list": frozenset(),
    "get": frozenset({"run_id", "nodes", "messages", "include_source"}),
    "node": frozenset({"run_id", "node_id"}),
    "help": frozenset(),
}
_WRITE_ALLOWED: dict[str, frozenset[str]] = {
    "start": frozenset(
        {
            "source",
            "path",
            "name",
            "args",
            "title",
            "description",
            "max_concurrent",
            "resource_profile",
            "max_cost_usd",
        },
    ),
    "cancel": frozenset({"run_id"}),
    "steer": frozenset({"run_id", "message"}),
    "skip": frozenset({"run_id", "node_id", "reason", "attempt"}),
    "amend": frozenset({"run_id", "source", "path", "reason"}),
    "resume": frozenset({"run_id", "source", "path", "rerun", "max_cost_usd"}),
    "save": frozenset({"run_id", "name", "description"}),
}
_ALLOWED_BY_FUNCTION: dict[str, dict[str, frozenset[str]]] = {
    _WORKFLOW_READ: _READ_ALLOWED,
    _WORKFLOW_WRITE: _WRITE_ALLOWED,
}
_REQUIRED_PARAMS: dict[str, tuple[str, ...]] = {
    "get": ("run_id",),
    "node": ("run_id", "node_id"),
    "cancel": ("run_id",),
    "steer": ("run_id", "message"),
    "skip": ("run_id", "node_id", "reason"),
    "amend": ("run_id", "reason"),
    "resume": ("run_id",),
    "save": ("run_id", "name"),
}


def _validate_workflow_params(function_name: str, action: object, arguments: Mapping[str, Any]) -> None:
    """Validate workflow action and action-specific parameters, or raise WorkflowRunStoreError."""
    sibling = _WORKFLOW_WRITE if function_name == _WORKFLOW_READ else _WORKFLOW_READ
    if (
        error := validate_action_params(
            function_name,
            action,
            _ALLOWED_BY_FUNCTION[function_name],
            arguments,
            sibling=(sibling, _ALLOWED_BY_FUNCTION[sibling]),
        )
    ) is not None:
        raise WorkflowRunStoreError(error)
    assert isinstance(action, str)
    for key in _REQUIRED_PARAMS.get(action, ()):
        value = arguments.get(key)
        if not isinstance(value, str) or not value.strip():
            msg = f"`{key}` is required for action={action!r}."
            raise WorkflowRunStoreError(msg)


class WorkflowTools(Toolkit, ManagedWorkflowToolkit):
    """Start, inspect, cancel, resume, list, and save workflow runs for one agent and requester."""

    def __init__(
        self,
        runtime_config: Config | None = None,
        agent_name: str | None = None,
        current_room_id: str | None = None,
        runtime_paths: RuntimePaths | None = None,
        max_concurrent_runs: int = 8,
        max_runtime_hours: float = 72,
        max_tool_calls_per_minute: int = 600,
        max_concurrent_agents: int | None = None,
        large_run_notice_usd: float = 10,
    ) -> None:
        self.limits = WorkflowLimits(
            max_concurrent_runs=max_concurrent_runs,
            max_runtime_hours=max_runtime_hours,
            max_tool_calls_per_minute=max_tool_calls_per_minute,
            max_concurrent_agents=max_concurrent_agents,
            large_run_notice_usd=large_run_notice_usd,
        )
        self._authoring_context = (runtime_config, agent_name, current_room_id, runtime_paths)
        self._resource_profiles = (
            runtime_config is not None
            and runtime_paths is not None
            and workflow_resource_profiles_available(runtime_config, runtime_paths)
        )
        super().__init__(name="workflow")

    def offered_function(self, function: ToolFunction) -> ToolFunction:
        """List model choices in the source parameter, outside Claude Code's tool description limit."""
        config, agent_name, room_id, paths = self._authoring_context
        if function.name != _WORKFLOW_WRITE:
            return function
        if not self._resource_profiles:
            properties = {k: v for k, v in function.parameters["properties"].items() if k != "resource_profile"}
            function = replace(
                function,
                description=(function.description or "").replace("`resource_profile`, ", ""),
                parameters=closed_parameters(self.workflow_write, {**function.parameters, "properties": properties}),
            )
        if config is None or not config.models:
            return function
        properties = function.parameters["properties"]
        source = properties["source"]
        caller = config.agents.get(agent_name) if agent_name is not None else None
        catalog = format_model_catalog(
            config,
            agent_name,
            paths,
            execution_identity=current_execution_identity(),
            room_id=room_id,
        )
        description = (
            f"For agent(..., model=...), use a configured name or name@level, not the ID in parentheses.\n{catalog}"
        )
        if caller is not None and (default := caller.default_subagent_model) is not None:
            description += f"\nOmit model on self-copies to use {default} unless the profile sets it."
        if previous := source.get("description"):
            description = f"{previous}\n{description}"
        properties = {**properties, "source": {**source, "description": description}}
        return replace(function, parameters={**function.parameters, "properties": properties})

    @tool(offer_background_after=False, offer_output_path=True)
    async def workflow_read(
        self,
        action: Literal["list", "get", "node", "help"],
        run_id: str | None = None,
        nodes: Literal["active", "failed", "all"] | None = None,
        messages: bool | None = None,
        node_id: str | None = None,
        include_source: bool | None = None,
    ) -> str:
        """Inspect durable workflows.

        - `help`: SDK guide and available agents, models, and saved workflows.
        - `list`: recent runs in this conversation and saved workflows.
        - `get`: status, usage, logs, and calls (`run_id`; `nodes` defaults to `active`). Use `messages=True` for peer mail/state or `include_source=True` for the script.
        - `node`: request and result or error for one call (`run_id`, `node_id` such as `n4`).
        """
        params = {key: value for key, value in locals().items() if key not in {"self", "action"}}
        _validate_workflow_params(_WORKFLOW_READ, action, params)
        if action == "help":
            return await self._help()
        async with _storage() as (store, context):
            if action == "list":
                return await self._list(store, context)
            assert run_id is not None
            run = await _current_owned_run(store, context, run_id)
            if action == "node":
                assert node_id is not None
                return await self._node(store, run, node_id)
            return await self._get(
                store,
                run,
                nodes="active" if nodes is None else nodes,
                messages=bool(messages),
                include_source=bool(include_source),
            )

    @tool(description=_WORKFLOW_WRITE_DESCRIPTION, offer_background_after=True, offer_output_path=False)
    async def workflow_write(
        self,
        action: Literal["start", "cancel", "resume", "save", "steer", "amend", "skip"],
        run_id: str | None = None,
        source: str | None = None,
        path: str | None = None,
        name: str | None = None,
        args: dict[str, Any] | None = None,
        title: str | None = None,
        max_concurrent: int | None = None,
        resource_profile: ScriptResourceProfileName | None = None,
        max_cost_usd: float | None = None,
        rerun: list[str] | None = None,
        description: str | None = None,
        message: str | None = None,
        reason: str | None = None,
        node_id: str | None = None,
        attempt: int | None = None,
    ) -> str:
        """Manage durable Python workflows and change the future of a live run."""
        arguments: dict[str, Any] = {k: v for k, v in locals().items() if k not in {"self", "action"}}
        _validate_workflow_params(_WORKFLOW_WRITE, action, arguments)
        if action in ("start", "resume"):
            return await self._run_write(action, arguments)
        assert run_id is not None
        if action == "cancel":
            return await self._cancel(run_id)
        if action in ("steer", "amend", "skip"):
            engine, context = _runtime()
            with engine.live_control_admission():
                return await _live_control(engine, context, action, run_id, arguments)
        assert name is not None
        async with _storage() as (store, owner):
            run = await run_blocking_until_complete(_owned, store, owner, run_id)
            return await self._save(owner, run, name, description)

    @validated_entrypoint
    @wraps(workflow_write, updated=())  # Share the signature, not the @tool mark.
    def _write_arguments(self, **arguments: Any) -> dict[str, Any]:  # noqa: ANN401 - The signature above supplies types.
        return arguments

    async def _run_write(self, action: str, arguments: dict[str, Any]) -> str:
        if (context := _headless_context()) is not None:
            if (
                (turn := context.authority.job_host) is not None
                and context.execution_identity == turn.session.lead
                and (turn.frozen or not workflow_jobs_enabled(context.config, context.runtime_paths))
            ):
                msg = "This turn cannot start or resume managed workflows."
                raise WorkflowRunStoreError(msg)
            host = context.authority.workflow_host
            assert host is not None
            resume = partial(self._reopen_headless, arguments) if action == "resume" else None
            return await host.execute(context, arguments, self.limits, resume)
        return await (self._start(arguments) if action == "start" else self._resume(arguments))

    async def _start(self, arguments: dict[str, Any]) -> str:
        engine, context = _waiting_runtime()
        outer = _outer_call()
        # A run inside a run is found by its script, which is read once, here, for its key and for the run.
        if outer is None:
            text, origin, stopped = None, _inline_origin(context), None
        else:
            text = await resolve_source(engine, context, arguments)
            origin = nested_key(outer, text, arguments.get("args"))
            stopped = (
                await asyncio.to_thread(_resumable_child, engine, outer, text, arguments)
                if running_child_run() is None
                else None
            )
        if stopped is not None and outer is not None:
            op = partial(self._continue_child, engine, context, origin, outer, stopped, arguments)
        else:
            op = partial(reserve_workflow, self.limits, engine, context, origin, arguments, outer=outer, source=text)
        return await _attend_inline(engine, context, self.limits, origin, op, nested=outer is not None)

    async def _help(self) -> str:
        config, agent_name, room_id, paths = self._authoring_context
        context = get_tool_runtime_context() or _headless_context()
        if context is not None:
            config, agent_name, room_id, paths = (
                context.current_config,
                context.agent_name,
                context.execution_identity.room_id,
                context.runtime_paths,
            )
        agents = config.agents if config is not None else {}
        caller = agents.get(agent_name) if agent_name is not None else None
        models = format_model_catalog(
            config,
            agent_name,
            paths,
            prefix="Models",
            execution_identity=context.execution_identity if context is not None else None,
            room_id=room_id,
        )
        others = list(caller.delegate_to) if caller is not None else []
        if paths is not None:
            others += [
                name
                for name, agent in agents.items()
                if name not in (agent_name, *others) and room_id in resolve_room_aliases(agent.rooms, paths)
            ]
        saved = await _saved(context) if context is not None else []
        return (
            f"{_WORKFLOW_SDK_GUIDE}\n{models or 'Models: none configured.'}"
            f"\nAgents you can run with agent_name=: {', '.join(others) or 'none beyond your own'}."
            f"\nSaved workflows: {json.dumps(saved, ensure_ascii=False)}"
        )

    async def _get(
        self,
        store: WorkflowRunStore,
        run: WorkflowRun,
        *,
        nodes: str,
        messages: bool,
        include_source: bool,
    ) -> str:
        if nodes not in _NODE_FILTERS:
            msg = f"Invalid nodes filter {nodes!r}. Expected one of: active, failed, all."
            raise WorkflowRunStoreError(msg)
        listed = await run_blocking_until_complete(partial(store.nodes, run.run_id, light=True))
        calls = [node for node in listed if node.kind != "group"]
        shown = _NODE_FILTERS[nodes]
        previews = await run_blocking_until_complete(store.node_previews, run.run_id) if nodes == "all" else {}
        logs = await run_blocking_until_complete(partial(store.log, run.run_id, _LOG_LINES, attempt=run.attempt))
        # Each call shows usage for its current generation only.
        summary = await run_blocking_until_complete(
            partial(
                store.usage_summary,
                run.run_id,
                attempt=run.attempt,
                current_generations={node.key: node.generation for node in listed},
            ),
        )
        used = summary.by_node
        usage, breakdown = await run_blocking_until_complete(
            run_usage_with_breakdown,
            store,
            run.run_id,
            summary,
            listed,
        )
        status: dict[str, Any] = {
            "run_id": run.run_id,
            "title": run.title,
            "description": run.description,
            "status_text": None if run.state in TERMINAL_RUN_STATES else run.status_text,
            "status": display_run_status(run, calls),
            "attempt": run.attempt,
            "started_at": run.created_at,
            "ended_at": run.finished_at,
            "max_cost_usd": run.max_cost_usd,
            "runtime_seconds_left": run.runtime_seconds_left,
            "logs": [_clip(line, _LOG_LINE_CHARS) for line in logs],
            "counts": dict(Counter(node.state.value for node in calls)),
            "usage": usage,
            "breakdown": breakdown,
            "waiting": [
                {"id": node.public_id, "label": node.label, "waiting_on": node.waiting_on}
                for node in calls
                if node.state is WorkflowNodeState.WAITING
            ],
            "failed": [
                {"id": node.public_id, "label": node.label, "error": node.error}
                for node in calls
                if node.state in _FAILED
            ],
            "nodes": [
                _node_metadata(node)
                | {"status": node.state.value, "error": node.error}
                | ({"links": _public_links(node)} if node.links else {})
                | ({"preview": previews[node.key]} if node.key in previews else {})
                | ({"usage": used[node.key]} if node.key in used else {})
                | {"runtime": node_runtime_facts(node, used.get(node.key, {}))}
                for node in listed
                if (node.kind != "group" or "child_run_id" in node.links) and node.state in shown
            ],
        }
        if amendments := await run_blocking_until_complete(store.amendments, run.run_id):
            status["amendments"] = [_amendment_receipt(item) for item in amendments]
        if include_source:
            status["source"] = run.source
            if amendments:
                # The run snapshot can precede the receipts during transfer.
                status["source_digest"] = run.source_digest
        if messages:
            status["messages"] = await run_blocking_until_complete(all_messages, store, run.run_id)
            status["shared_state"] = await run_blocking_until_complete(all_state, store, run.run_id)
        if run.state in TERMINAL_RUN_STATES:
            # The report, or why there is none, also for a run whose caller is gone.
            status["result"] = run.outcome_text()
            status["runtime"] = workflow_runtime_facts(run, usage)
            if run.budget_stop is not None:
                status["budget_stopped"] = binding_budget_facts(run.budget_stop)
        return json.dumps(status, indent=2)

    async def _node(self, store: WorkflowRunStore, run: WorkflowRun, node_id: str) -> str:
        node = await run_blocking_until_complete(store.node_by_id, run.run_id, node_id)
        if node is None:
            msg = f"Run {run.run_id} has no call {node_id}."
            raise WorkflowRunStoreError(msg)
        output_request = current_tool_output_file_request()
        if output_request is not None:
            return await run_blocking_until_complete(
                _serialize_full_node_detail,
                store,
                node,
                output_request.policy.max_bytes,
            )

        detail = await run_blocking_until_complete(_node_detail, store, node)
        truncated_fields: list[str] = []
        detail["request"], clipped = _node_preview(detail["request"])
        if clipped:
            truncated_fields.append("request")
        if (error := node.error) is not None:
            if "message" in error:
                message, clipped = _node_preview(error["message"])
                error = error | {"message": message}
                if clipped:
                    truncated_fields.append("error.message")
            detail["error"] = error
        else:
            # Use the prefix in the row rather than loading a file-backed result.
            detail["result"], clipped = _node_preview(node.result, truncated=node.result_file is not None)
            if clipped:
                truncated_fields.append("result")
        if truncated_fields:
            detail["truncated_fields"] = truncated_fields
            if active_tool_output_file_request() is not None:
                detail["hint"] = 'Pass mindroom_output_path="..." to save the full untruncated node payload as JSON.'
        return json.dumps(detail, indent=2, ensure_ascii=False)

    async def _cancel(self, run_id: str) -> str:
        if (detached := _headless_context()) is not None:
            async with _detached_store(detached) as store:
                run = await _current_owned_run(store, detached, run_id)
                run = await _cancel_detached_workflow(detached, store, run)
                return json.dumps({"run_id": run.run_id, "status": run.state.value})
        engine, context = _runtime()
        run = await asyncio.to_thread(_owned, engine.store, context, run_id)
        # The end of a run waits until its calls have stopped, so a call inside it would wait for itself.
        if (outer := _outer_call()) and await asyncio.to_thread(_in_owner_chain, engine.store, outer[0], run.run_id):
            raise WorkflowRunStoreError(_OWN_RUN)
        ended = await engine.cancel(run.run_id, reason="Cancelled by the agent.")
        return json.dumps({"run_id": ended.run_id, "status": ended.state.value})

    async def _resume(self, arguments: dict[str, Any]) -> str:
        engine, context = _waiting_runtime()
        origin = _inline_origin(context)
        nested = False
        if (outer := _outer_call()) is not None:
            target = await asyncio.to_thread(_owned, engine.store, context, str(arguments.get("run_id")))
            if await asyncio.to_thread(_in_owner_chain, engine.store, outer[0], target.run_id):
                msg = "A call of a run cannot resume that run or one it is inside."
                raise WorkflowRunStoreError(msg)
            is_script_call = running_child_run() is None and calling_node() is not None
            nested = is_script_call or await asyncio.to_thread(_inside_workflow_tree, engine.store, target, outer[0])
            if nested and origin not in (target.owner, *target.claims):
                origin = f"{NESTED_CALLER_OWNER_PREFIX}{outer[0]}:{origin}"
        run, request = await _resumption(engine, context, arguments, self.limits, owner=origin)
        if run.owner != origin and (report := run.claims.get(origin)) is not None:
            # This call took the run before and another has it now: it gets the report of its own attempt.
            await receive_workflow_attempt_cost(
                engine.store,
                run,
                nested=nested,
                owner=origin,
                receipt_id=f"{WORKFLOW_SCOPE_RECEIPT_PREFIX}{run.run_id}:{origin}",
            )
            # LEGACY_COMPAT: Plain-string claims in claims_json through v2026.12.347 (replacement unreleased).
            # Return their original text; those entries did not retain any delivery facts. Covered by
            # tests/test_workflow_owner.py::test_owner_that_a_store_upgrade_left_unrecorded_is_remembered_when_the_run_is_taken_from_it.
            if isinstance(report, str):
                return report
            if isinstance(facts := report.get("budget_stopped"), dict):
                stop = received_workflow_budget_stop(
                    context.config,
                    facts,
                    parent_workflow_id=outer[0] if outer else None,
                )
                report = report | {"budget_stopped": stop}
            elif nested and running_child_run() is None:
                return "\n\n".join(str(report[key]) for key in ("notice", "report") if key in report)
            return json.dumps(report, ensure_ascii=False)
        reopen = partial(engine.reopen, run.run_id, context, limits=self.limits, owner=origin, **request)
        return await _attend_inline(engine, context, self.limits, origin, reopen, nested=nested, run_id=run.run_id)

    async def _reopen_headless(
        self,
        arguments: Mapping[str, Any],
        engine: WorkflowEngine,
        context: DetachedToolRuntime,
        owner: str,
    ) -> WorkflowRun:
        run, request = await _resumption(engine, context, arguments, self.limits, owner=owner)
        return await engine.reopen(run.run_id, context, limits=self.limits, owner=owner, **request)

    async def _list(self, store: WorkflowRunStore, context: ToolExecutionContext) -> str:
        identity = context.execution_identity
        list_runs = partial(
            store.list_runs,
            agent_name=context.agent_name,
            owner_user_id=context.requester_id,
            room_id=durable_conversation_scope(identity),
            thread_root_event_id=identity.resolved_thread_id,
            top_level_only=True,
            limit=20,
        )
        runs = await run_blocking_until_complete(list_runs)
        if isinstance(context, DetachedToolRuntime):
            host = context.authority.workflow_host
            assert host is not None
            runs = await host.recover(context, store, runs)
        saved = await _saved(context)
        statuses = {
            run.run_id: display_run_status(
                run,
                await run_blocking_until_complete(partial(store.nodes, run.run_id, light=True)),
            )
            for run in runs
            if run.state in (WorkflowRunState.STARTING, WorkflowRunState.WAITING)
        }
        payload = {
            "runs": [
                {
                    "run_id": run.run_id,
                    "title": run.title,
                    "description": run.description,
                    "status_text": None if run.state in TERMINAL_RUN_STATES else run.status_text,
                    "status": statuses.get(run.run_id, run.state.value),
                    "attempt": run.attempt,
                    "created_at": run.created_at,
                    "finished_at": run.finished_at,
                }
                for run in runs
            ],
            "saved": saved,
        }
        return json.dumps(payload, indent=2)

    async def _save(self, context: ToolExecutionContext, run: WorkflowRun, name: str, description: str | None) -> str:
        effective_description = description if description is not None and description.strip() else run.description
        try:
            workspace = await asyncio.to_thread(context.agent_workspace_root, create=True)
            await asyncio.to_thread(save_source, workspace, name, run.source, effective_description)
        except (OSError, ValueError) as exc:
            raise WorkflowRunStoreError(str(exc)) from exc
        return json.dumps({"name": name, "path": f"workflows/{name}.py"})

    async def has_job_reservation(self, function_name: str, arguments: Mapping[str, Any], *, job_id: str) -> bool:
        """A room workflow can keep an intent before job admission or a claim after job expiry."""
        # Detached workflows have a private job journal and use separate inline workflow owners.
        if get_tool_runtime_context() is None:
            return False
        action = arguments.get("action")
        if function_name != _WORKFLOW_WRITE or action not in ("start", "resume"):
            return False
        engine, context = _runtime()
        if action == "start":
            return await asyncio.to_thread(engine.store.run_at_origin, job_id) is not None
        run_id = arguments.get("run_id")
        if not isinstance(run_id, str) or not run_id.strip():
            return False
        try:
            run = await asyncio.to_thread(_owned, engine.store, context, run_id)
        except WorkflowRunNotFoundError:
            return False  # Leave validation and its error reporting to managed_job().
        return job_id == run.owner or job_id in run.claims

    async def managed_job(  # noqa: C901, PLR0911 - The two hosts prepare distinct kinds of admission.
        self,
        function_name: str,
        arguments: dict[str, Any],
        *,
        job_id: str,
        runtime: ToolJobRuntime,
    ) -> JobSpec | str | None:
        """Prepare a managed start or resume, return a refusal, or leave other actions inline.

        Room starts reserve an intent here; headless starts and all resumes take ownership in the job operation.
        """
        if function_name != _WORKFLOW_WRITE:
            return None
        action = arguments.get("action")
        if action not in ("start", "resume"):
            return None
        try:
            _validate_workflow_params(
                _WORKFLOW_WRITE,
                action,
                {k: v for k, v in arguments.items() if k != "action"},
            )
            # Check numeric limits before Pydantic can coerce booleans or strings to numbers.
            workflow_cost_limit(arguments.get("max_cost_usd"))
            if (concurrency := arguments.get("max_concurrent")) is not None:
                validate_max_concurrent(concurrency)
            validated = self._write_arguments(**arguments)
            arguments = {key: validated[key] for key in arguments}
            if (detached := _headless_context()) is not None:
                turn = current_detached_job_turn(detached.runtime_paths, detached.execution_identity, depth=0)
                if turn is None or turn.session.runtime is not runtime:
                    return "This call does not own detached workflow admission."
                host = detached.authority.workflow_host
                assert host is not None
                resume = partial(self._reopen_headless, arguments) if action == "resume" else None
                return host.prepare_job(detached, arguments, self.limits, resume, job_id, runtime)
            engine, context = _runtime()
            after = await start_workflow_hooks(context, arguments)
            if action == "resume":
                return await _resume_job(engine, context, arguments, self.limits, job_id, runtime, after=after)
            run = await reserve_workflow(self.limits, engine, context, job_id, arguments, job_id=job_id)

            async def refused() -> bool:
                deleted = await asyncio.to_thread(engine.store.delete_intent, run.run_id, job_id, run.epoch)
                if deleted:
                    engine.unbind_run_budget(run.run_id)
                return deleted
        except ValidationError as exc:
            details = "\n".join(
                f"{'.'.join(map(str, error['loc']))}: {error['msg']}"
                for error in exc.errors(include_input=False, include_url=False)
            )
            return f"Invalid workflow_write arguments:\n{details}"
        except ValueError as exc:
            return str(exc)
        return _run_job(engine, run, job_id, context, self.limits, after=after, refused=refused, runtime=runtime)

    async def _continue_child(
        self,
        engine: WorkflowEngine,
        context: ToolRuntimeContext,
        origin: str,
        outer: tuple[str, str, int],
        child: WorkflowRun,
        arguments: Mapping[str, Any],
    ) -> WorkflowRun:
        """Reopen an interrupted nested run under its outer node and refresh its group node."""
        reopened = await engine.reopen(
            child.run_id,
            context,
            max_cost_usd=await _resume_cost_limit(
                engine,
                child,
                workflow_cost_limit(arguments.get("max_cost_usd")),
                context.config,
                nested=True,
            ),
            limits=self.limits,
            owner=origin,
            epoch=child.epoch,
            persona=ceiling(context, (await asyncio.to_thread(engine.store.get_run, outer[0])).persona),
        )
        await engine.nest(reopened)
        return reopened


def _matches_live_owner(identity: ToolExecutionIdentity, run: WorkflowRun) -> bool:
    try:
        owner = parse_tool_execution_identity_payload(run.execution_identity)
    except TypeError:
        return False
    # The resolved thread is stable across a thread's first turn and follow-ups; self transport can be implicit.
    return owner.recipient == identity.recipient and identity == replace(
        owner,
        thread_id=identity.thread_id,
        transport_agent_name=identity.transport_agent_name,
    )


def _require_live_owner(context: ToolRuntimeContext, run: WorkflowRun) -> None:
    identity = context.execution_identity
    call = current_tool_call()
    if (
        identity.channel != "matrix"
        or identity.room_id is None
        or identity.session_id in (None, DETACHED_SESSION_ID)
        or identity.recipient != context.agent_name
        or not _matches_live_owner(identity, run)
        or (run.room_id, run.thread_root_event_id)
        != (durable_conversation_scope(identity), identity.resolved_thread_id)
        or run.parent_run_id is not None
        or run.depth != 0
        or context.is_delegated_child
        or cli_dispatch_active()
        or job_owns_execution()
        or running_child_run() is not None
        or calling_node() is not None
        or context.tool_function_filter is not None
        or context.persona is not None
        or context.turn_restrictions.is_restricted
        or is_automation_source_kind(context.source_kind)
        or is_automation_source_kind(context.automation_origin)
        or context.automation_origin == TurnIntent.JOB_FOLLOW_UP
        or (context.correlation_id or "").startswith(("background-script:", "workflow:", "script-check:"))
        or get_detached_requester_context() is not None
        or call is None
        or ((scope := call.context.history_scope) is not None and scope.kind == "team")
        or (call.function.registered_toolkit, call.function.name) != ("workflow", _WORKFLOW_WRITE)
        or call.context.session_id != identity.session_id
    ):
        msg = "Live workflow controls require the direct owner in the same conversation with current workflow access."
        raise WorkflowRunStoreError(msg)


def _amendment_receipt(amendment: Amendment) -> dict[str, object]:
    receipt: dict[str, object] = {
        "id": amendment.id,
        "status": amendment.status,
        "author": amendment.author,
        "reason": amendment.reason,
        "from_digest": amendment.from_digest,
        "to_digest": amendment.to_digest,
    }
    if amendment.detail is not None:
        receipt["detail"] = amendment.detail
    return receipt


def _amendment_ack(amendment: Amendment) -> dict[str, str]:
    receipt = {"id": amendment.id, "status": amendment.status}
    if amendment.status in ("queued", "validating"):
        receipt["message"] = (
            "Amendment not applied yet. The owning agent is notified automatically when it settles if it still has "
            "access. If you need a reviewer skip, request it now; don't wait for this amendment to apply."
        )
    elif amendment.status == "rejected" and amendment.detail is not None:
        receipt["detail"] = amendment.detail
    return receipt


def _control_reason(reason: str, *, subject: str) -> str:
    reason = reason.strip()
    if len(reason) > 1000 or "\0" in reason:
        msg = f"Give {subject} reason of at most 1,000 characters."
        raise WorkflowRunStoreError(msg)
    return reason


async def _live_control(
    engine: WorkflowEngine,
    context: ToolRuntimeContext,
    action: str,
    run_id: str,
    arguments: dict[str, Any],
) -> str:
    run = await run_blocking_until_complete(_owned, engine.store, context, run_id)
    _require_live_owner(context, run)
    op_id = f"owner:{_inline_origin(context)}"
    source, reason = None, ""
    if action == "skip":
        # The owner read can finish after the engine has already started draining its tasks.
        if engine.closed:
            msg = "This workflow is no longer accepting live controls."
            raise WorkflowRunStoreError(msg)
        return await engine.spawn(None, _live_skip(engine, context, run, op_id, arguments), finishing=True)
    if action == "amend":
        prior = await run_blocking_until_complete(engine.store.amendment, run_id, op_id)
        if prior is not None:
            return json.dumps({"run_id": run_id, **_amendment_ack(prior)})
        if run.state not in SERVED_RUN_STATES or run.finished_at is not None:
            msg = "This workflow is no longer accepting live controls."
            raise WorkflowRunStoreError(msg)
        if (detail := engine.live_control_refusal(run, recheck_membership=False)()) is not None:
            raise WorkflowRunStoreError(detail)
        reason = _control_reason(arguments["reason"], subject="an amendment")
        source = preflight_source(
            await engine.scripts.resolve_source(context, source=arguments.get("source"), path=arguments.get("path")),
        )
    async with (condition := engine.condition(run.run_id)):
        current = await run_blocking_until_complete(_owned, engine.store, context, run_id)
        _require_live_owner(context, current)
        refusal = engine.live_control_refusal(current)
        available = current.epoch == run.epoch and not (
            engine.is_stopping(run.run_id, epoch=current.epoch) or engine.shutting_down
        )
        if source is None:
            receipt = await run_blocking_until_complete(
                partial(
                    steer,
                    engine.store,
                    run_id,
                    op_id=op_id,
                    text=arguments["message"],
                    epoch=current.epoch if available else None,
                    refusal=refusal,
                ),
            )
            receipt["message"] = "Delivered to the workflow inbox; not proof the script read or acted on it."
        else:
            digest = hashlib.sha256(source.encode()).hexdigest()
            proposed = Amendment(
                op_id,
                current.epoch,
                context.requester_id,
                reason,
                current.source_digest,
                digest,
            )
            receipt = _amendment_ack(
                await run_blocking_until_complete(
                    partial(
                        engine.store.propose_amendment,
                        run_id,
                        proposed,
                        source,
                        available=available,
                        refusal=refusal,
                    ),
                ),
            )
        condition.notify_all()
    return json.dumps({"run_id": run_id, **receipt})


async def _live_skip(
    engine: WorkflowEngine,
    context: ToolRuntimeContext,
    run: WorkflowRun,
    op_id: str,
    arguments: dict[str, Any],
) -> str:
    reason = _control_reason(arguments["reason"], subject="a skip")
    node_id = arguments["node_id"]
    attempt = arguments["attempt"] if arguments["attempt"] is not None else 1
    async with engine.condition(run.run_id):
        current = await run_blocking_until_complete(_owned, engine.store, context, run.run_id)
        _require_live_owner(context, current)
        if attempt != current.attempt:
            msg = "The skip targets a different attempt. Read the current run before requesting a skip."
            raise WorkflowRunStoreError(msg)
        await skip_agent(engine, current, node_id, op_id=op_id, reason=reason, epoch=run.epoch)
    receipt = {
        "run_id": run.run_id,
        "id": op_id,
        "node_id": node_id,
        "attempt": attempt,
        "status": "requested",
        "message": (
            "Stop requested; reviewer not yet confirmed skipped. The owning agent is notified automatically "
            "of the outcome if it still has access."
        ),
    }
    return json.dumps(receipt)


def _in_owner_chain(store: WorkflowRunStore, inside: str | None, target: str) -> bool:
    seen: set[str] = set()
    while inside is not None and inside not in seen:
        if inside == target:
            return True
        seen.add(inside)
        enclosing = store.get_run(inside)
        inside = nested_owner_parent(enclosing.owner, enclosing.parent_run_id)
    return False


def _inside_workflow_tree(store: WorkflowRunStore, run: WorkflowRun, outer_run_id: str) -> bool:
    """Tell whether a nested owner would attribute this run's usage to the caller's workflow."""
    seen = {run.run_id}
    parent_id = run.parent_run_id
    while parent_id is not None and parent_id not in seen:
        if parent_id == outer_run_id:
            return True
        try:
            parent = store.get_run(parent_id)
        except WorkflowRunNotFoundError:
            return False
        seen.add(parent_id)
        parent_id = nested_owner_parent(parent.owner, parent.parent_run_id)
    return False


async def _attend_inline(
    engine: WorkflowEngine,
    context: ToolRuntimeContext,
    limits: WorkflowLimits,
    origin: str,
    reserve: Callable[[], Awaitable[WorkflowRun]],
    *,
    nested: bool,
    run_id: str | None = None,
) -> str:
    try:
        run = await engine.attend(origin, reserve, context, limits)
        return await _inline_delivery(engine, run, context.config, nested=nested)
    except asyncio.CancelledError:
        if not nested:
            with suppress(WorkflowRunStoreError):
                run = (
                    await asyncio.to_thread(engine.store.get_run, run_id)
                    if run_id is not None
                    else await asyncio.to_thread(engine.store.run_at_origin, origin)
                )
                if run is not None and run.owner == origin:
                    await receive_workflow_attempt_cost(engine.store, run, nested=False)
        raise


async def _inline_delivery(engine: WorkflowEngine, run: WorkflowRun, config: Config, *, nested: bool) -> str:
    report = await engine.delivery(run)
    await receive_workflow_attempt_cost(engine.store, run, nested=nested)
    outer = _outer_call()
    stop = received_workflow_budget_stop(config, run.budget_stop, parent_workflow_id=outer[0] if outer else None)
    # A script invoking another workflow as a tool still passes the report value back to that script.
    if nested and running_child_run() is None and stop is None:
        return report
    return await run_blocking_until_complete(partial(workflow_delivery, engine.store, run, report=report, stop=stop))


async def _resume_cost_limit(
    engine: WorkflowEngine,
    run: WorkflowRun,
    requested: float | None,
    config: Config,
    *,
    nested: bool = False,
) -> float | None:
    budget, remaining, scope_key = budget_for_child_admission(
        config,
        parent_workflow_id=run.parent_run_id if nested else None,
    )
    if budget is None:
        return requested
    if remaining <= 0:
        raise WorkflowRunStoreError(budget.child_refusal(scope_key))
    if nested:
        return requested
    already = (await run_blocking_until_complete(run_usage, engine.store, run.run_id))["cost_usd"]
    remaining = min(remaining, budget.remaining_for_child(None))
    if remaining <= 0:
        raise WorkflowRunStoreError(budget.child_refusal())
    effective = run.max_cost_usd if requested is None else requested
    return already + remaining if effective is None else min(effective, already + remaining)


def _resumable_child(
    engine: WorkflowEngine,
    outer: tuple[str, str, int],
    source: bytes,
    arguments: Mapping[str, Any],
) -> WorkflowRun | None:
    """Return the latest interrupted nested run of *outer*'s node with matching script and args, if any."""
    digest, args_digest = hashlib.sha256(source).hexdigest(), result_digest(arguments.get("args"))
    children = [
        child
        for child in engine.store.child_runs(outer[0])
        if child.parent_node_key == outer[1]
        and child.source_digest == digest
        and result_digest(child.args) == args_digest
    ]
    return children[0] if children and children[0].state is WorkflowRunState.INTERRUPTED else None


async def _resume_job(
    engine: WorkflowEngine,
    context: ToolRuntimeContext,
    arguments: Mapping[str, Any],
    limits: WorkflowLimits,
    job_id: str,
    runtime: ToolJobRuntime,
    after: Callable[..., Awaitable[object]] | None = None,
) -> JobSpec:
    """Return the job that resumes the run *arguments* name, for a tool call or a person's Resume; a refusal raises.

    The one check of a resume. A call or an event delivered again names the job that already holds what was
    accepted, and is checked no more.
    """
    known = runtime.retained_job(job_id)
    accepted = known.adapter.get("resume") if known is not None else None
    run, request = await _resumption(engine, context, arguments, limits, accepted, owner=job_id)
    baseline = await asyncio.to_thread(engine.store.settlement_revision, run.run_id) if known is None else None
    spec = _run_job(engine, run, job_id, context, limits, after=after, resume=request, runtime=runtime)
    return replace(spec, progress_revision=baseline)


async def _resumption(
    engine: WorkflowEngine,
    context: ToolExecutionContext,
    arguments: Mapping[str, Any],
    limits: WorkflowLimits,
    accepted: dict[str, Any] | None = None,
    *,
    owner: str,
) -> tuple[WorkflowRun, dict[str, Any]]:
    """Check one resume and return its run and the request its job is admitted with; a refusal raises.

    The request names the epoch the run has now, so it takes the run only if nothing else did since.
    *accepted* is the request this same call was admitted with before, which is returned unchecked, and so is
    the call that finds the run its own already, or among those that took it: *owner*, the job or the waiting
    call, took it before, and the write that takes a run refuses it a second time.
    """
    source, path, rerun = arguments.get("source"), arguments.get("path"), arguments.get("rerun") or ()
    max_cost = workflow_cost_limit(arguments.get("max_cost_usd"))
    if source is not None and path is not None:
        raise WorkflowRunStoreError(_AT_MOST_ONE_SOURCE)
    run = await run_blocking_until_complete(_owned, engine.store, context, str(arguments.get("run_id")))
    if accepted is not None or owner in (run.owner, *run.claims):
        return run, accepted or {}
    max_cost = await _resume_cost_limit(engine, run, max_cost, context.config)
    await engine.resumable(
        run.run_id,
        context,
        rerun,
        limits,
        max_cost_usd=max_cost,
        epoch=run.epoch if run.state in TERMINAL_RUN_STATES else None,
    )
    delivered = ("absent", "stopped", "ended")
    if run.job_id is not None and workflow_job_standing(context.runtime_paths, run.job_id) not in delivered:
        msg = f"Run {run.run_id} is still delivering its report. Try again in a moment."
        raise WorkflowRunStoreError(msg)
    text = None
    if source is not None or path is not None:
        text = preflight_source(await engine.scripts.resolve_source(context, source=source, path=path))
    # What the resume may hand on: the turn's persona, and no more than the run its call is made in keeps.
    outer = _outer_call() if isinstance(context, ToolRuntimeContext) else None
    parent = await asyncio.to_thread(engine.store.get_run, outer[0]) if outer else None
    persona = ceiling(context, parent.persona if parent else None)
    request: dict[str, Any] = {"source": text, "rerun": list(rerun), "epoch": run.epoch, "persona": persona}
    if max_cost is not None:
        request["max_cost_usd"] = max_cost
    return run, request


async def handle_workflow_event(
    room: nio.MatrixRoom,
    event: nio.UnknownEvent,
    *,
    agent_name: str,
    engine: Callable[[], WorkflowEngine],
) -> None:
    """Act on a person's workflow event for the bot of *agent_name*: an answer to a question, or a Resume."""
    handle = handle_workflow_answer if event.type == WORKFLOW_ANSWER_EVENT_TYPE else _handle_workflow_control
    await handle(room, event, agent_name=agent_name, engine=engine)


async def _handle_workflow_control(
    room: nio.MatrixRoom,
    event: nio.UnknownEvent,
    *,
    agent_name: str,
    engine: Callable[[], WorkflowEngine],
) -> bool:
    """Resume the run a person's control event names, as `workflow_write(action="resume")` does, and return whether it did.

    Every bot in the room gets the event. Only `{run, action: "resume"}` from the run's requester, in the run's room
    and thread, to the run's agent does anything: the run is checked as the tool's resume is and gets a new job, named
    after the event so that the event delivered again starts nothing. Anything else changes and sends nothing.
    """
    content, sender = event.source.get("content"), event.source.get("sender")
    if not isinstance(content, dict) or content.get("action") != "resume":
        return False
    relation = content.get("m.relates_to")
    threaded = isinstance(relation, dict) and relation.get("rel_type") == "m.thread"
    where = (agent_name, sender, room.room_id, relation.get("event_id") if threaded else None)
    workflows = engine()
    try:
        run = await asyncio.to_thread(workflows.store.get_run, str(content.get("run")))
        if (workflows.served_by(run), run.owner_user_id, run.room_id, run.thread_root_event_id) != where:
            return False
        context = workflows.authorize(run)
        if (
            not isinstance(context, ToolRuntimeContext)
            or (jobs := get_background_runtime(context.runtime_paths)) is None
        ):
            return False
        limits = await asyncio.to_thread(workflow_limits, context, run.agent_name)
        # LEGACY_COMPAT: Full-digest workflow control jobs.
        # Legacy format: workflow control events had 64-hex job IDs.
        # Last legacy release: v2026.12.351; this branch uses 16-hex IDs for new control events.
        # Handling: check both keys against durable claims and retained jobs to prevent a second resume.
        # Coverage: tests/test_workflow_control.py::test_resume_control_delivered_again_after_its_job_is_gone_starts_nothing.
        legacy_job_id = hashlib.sha256(f"workflow_control:{event.event_id}".encode()).hexdigest()
        job_id = legacy_job_id[:JOB_ID_LENGTH]
        if {job_id, legacy_job_id}.intersection((run.owner, *run.claims)):
            # The event took the run before, and its job is no longer kept: delivered again, it starts nothing.
            return False
        job_id = jobs.admission_job_id(job_id, legacy_id=legacy_job_id)
        async with jobs.admission(job_id):
            max_cost = content.get("max_cost_usd")
            if max_cost is None and run.max_cost_usd is not None:
                spent = (await asyncio.to_thread(run_usage, workflows.store, run.run_id))["cost_usd"]
                if limit_reached(spent, run.max_cost_usd):
                    max_cost = spent + run.max_cost_usd
            arguments = {"run_id": run.run_id, "max_cost_usd": max_cost}
            job = await _resume_job(workflows, context, arguments, limits, job_id, jobs)
            # In the owner's context, which the job's task keeps, as the job of a call's resume has it.
            with tool_runtime_context(context):
                _, claim = await jobs.start_spec(job_id, job, owner=context.execution_identity, depth=run.depth)
            # Nobody waits for this job, so nobody keeps its outcome: its report is a follow-up in the thread.
            await jobs.release_wait(job_id, claim)
    except ValueError:
        # No such run, a run that cannot be resumed now, or a job the runtime does not admit: nothing was started.
        return False
    return True


def _run_job(
    engine: WorkflowEngine,
    run: WorkflowRun,
    job_id: str,
    context: ToolRuntimeContext,
    limits: WorkflowLimits,
    *,
    after: Callable[..., Awaitable[object]] | None = None,
    refused: Callable[[], Awaitable[object]] | None = None,
    resume: dict[str, Any] | None = None,
    runtime: ToolJobRuntime | None,
) -> JobSpec:
    """Return the job of *run*: it starts each attempt the run waits for, and ends as the run ends.

    While the job is unfinished only its operation starts an attempt of the run, in *context* and under *limits* as
    `engine.admit` allows, so a Stop of the job cancels the one thing that could start one. *after* gets the report
    for the plugins' hooks, and *refused* undoes a start the runtime did not admit. *resume* is the accepted request
    of a resume, saved with the job so that a restart goes on with exactly it: the operation takes the run with it
    first, unless the run is this job's already.
    """
    run_id = run.run_id
    context = with_derived_turn_restrictions(context, run.turn_restrictions)

    async def operation() -> BackgroundOutcome:
        launch = partial(engine.launch, run_id, context, limits, owner=job_id)
        try:
            if resume is not None:
                await engine.reopen(run_id, context, limits=limits, owner=job_id, job_id=job_id, **resume)
            progress = (
                nullcontext()
                if runtime is None
                else engine.publish_settlements(
                    run_id,
                    partial(runtime.publish_progress_revision, job_id),
                    revision=runtime.workflow_progress_revision(job_id),
                )
            )
            async with progress:
                ended = await engine.wait(run_id, launch, job_id)
            outcome = await _workflow_job_outcome(engine, ended)
        except WorkflowRunStoreError as exc:
            # Another call took the run: this job owns nothing of it, waits for none of its reports, and says so.
            return BackgroundOutcome("failed", str(exc), encode_result_payload(ToolResultPayload(value=str(exc))))
        if after is not None:
            await after(result=outcome.result)
        return outcome

    def handle(job: BackgroundJob) -> str:
        return json.dumps(
            {
                "job_id": job.job_id,
                "run_id": run_id,
                "status": job.status,
                "title": run.title,
                "progress_revision": job.progress_revision,
            },
        )

    adapter = {"workflow_job": job_id, "workflow": run_id} | ({"resume": resume} if resume is not None else {})
    if (policy := context.turn_restrictions.to_dict()) is not None:
        adapter[JOB_TURN_RESTRICTIONS_KEY] = policy
    return JobSpec(
        tool_name="workflow",
        kind="workflow",
        toolkit_name="workflow",
        adapter=adapter,
        operation=operation,
        cancel=partial(stopped_workflow_job, engine),
        refused=refused,
        handle=handle,
    )


async def stopped_workflow_job(
    engine: WorkflowEngine,
    job: BackgroundJob,
    *,
    live: bool = True,
) -> BackgroundOutcome | None:
    """Stop the run of a stopped job and return how the job ends: as its run ended, while that run is still its own.

    A shutdown (`live=True`, `job_stopped_by_shutdown`) cancels no live run, so the next start can continue it, while
    a run that has already ended settles its job immediately instead of keeping it running across the restart. A
    restart recovery (`live=False`) of a running job defers to `continued_workflow_job`; a Stop that a restart found
    saved (`not job_stopped_by_shutdown`) returns the report of a run that had already ended.
    """
    if not live and job_stopped_by_shutdown():
        return None
    run_id = str(job.adapter.get("workflow"))
    try:
        run = await asyncio.to_thread(engine.store.get_run, run_id)
        if live and not job_stopped_by_shutdown():
            run = await engine.cancel(run_id, owner=job.job_id, **engine.job_stop(run, "The run's job was cancelled."))
    except WorkflowRunNotFoundError:
        return None
    # A run of another owner is left: a resume that never took it, or a job whose run was resumed since.
    ended = run.owner == job.job_id and run.state in TERMINAL_RUN_STATES
    return await _workflow_job_outcome(engine, run) if ended else None


async def continued_workflow_job(job: BackgroundJob) -> JobSpec | BackgroundOutcome:
    """Return what the job of a workflow run goes on as after a restart stopped it, or its outcome if it already ended.

    Called in the tool context of the job's conversation, once the job runtime granted the job again. The job waits
    for its run again and can cancel it, so every attempt the run waits for starts there: the first, the next once
    the engine's pass recorded the old one's end, and that of a resume that was admitted and stopped before it took
    the run. A run that has already ended settles the job at once, and one that is gone raises, which ends the job.
    """
    engine, context = _runtime()
    run = await asyncio.to_thread(engine.store.get_run, str(job.adapter.get("workflow")))
    if run.owner == job.job_id and run.state in TERMINAL_RUN_STATES:
        return await _workflow_job_outcome(engine, run)
    await engine.ensure_run_budget(run)
    limits = workflow_limits(context, run.agent_name)
    return _run_job(
        engine,
        run,
        job.job_id,
        context,
        limits,
        resume=job.adapter.get("resume"),
        runtime=get_background_runtime(context.runtime_paths),
    )


async def _workflow_job_outcome(engine: WorkflowEngine, run: WorkflowRun) -> BackgroundOutcome:
    """Return how the job of an ended run ends: with what the run delivers."""
    if run.state not in TERMINAL_RUN_STATES:
        raise ValueError(run.state)
    status = cast('Literal["completed", "failed", "cancelled", "interrupted"]', run.state.value)
    report = await engine.delivery(run)
    text = await run_blocking_until_complete(
        partial(workflow_delivery, engine.store, run, report=report, stop=run.budget_stop),
    )
    return BackgroundOutcome(status, report, encode_result_payload(ToolResultPayload(value=text)))


def _node_metadata(node: WorkflowNode) -> dict[str, object]:
    return {
        "id": node.public_id,
        "kind": node.kind,
        "label": node.label,
        "phase": node.phase,
        "attempt": node.attempt,
        "generation": node.generation,
        "cached": node.cached,
        "started_at": node.started_at,
        "ended_at": node.ended_at,
        "duration_seconds": duration_seconds(node.started_at, node.ended_at),
    }


def _public_links(node: WorkflowNode) -> dict[str, str]:
    """Exclude internal replay evidence from workflow inspection results."""
    return {key: value for key, value in node.links.items() if not key.startswith("_")}


def _node_detail(store: WorkflowRunStore, node: WorkflowNode) -> dict[str, object]:
    usage = store.node_usage(node.run_id, node.key, node.generation)
    detail = _node_metadata(node) | {
        "state": node.state.value,
        "request": {
            key: value for key, value in node.request.items() if not (node.kind == "session" and key == "fork")
        },
        "links": _public_links(node),
        "runtime": node_runtime_facts(node, usage),
    }
    if (branch := fanout_branch(node, store.get_node)) is not None:
        group, index = branch
        detail["branch"] = {"group_id": group.public_id, "index": index}
    return detail


def _serialize_full_node_detail(store: WorkflowRunStore, node: WorkflowNode, max_bytes: int) -> str:
    detail = _node_detail(store, node)
    if node.error is not None:
        detail["error"] = node.error
    elif node.result_file is not None:
        try:
            if store.result_size(node) > max_bytes:
                msg = "The workflow node result exceeds the output size limit."
                raise WorkflowRunStoreError(msg)
            detail["result"] = store.whole_result(node)
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            msg = "The workflow node result could not be read."
            raise WorkflowRunStoreError(msg) from None
    else:
        detail["result"] = node.result
    return json.dumps(detail, ensure_ascii=False, separators=(",", ":"))


def _node_preview(value: object, *, truncated: bool = False) -> tuple[object, bool]:
    """Keep small values and null as JSON; report whether the value is too large or incomplete."""
    if value is None:
        return None, truncated
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    if truncated or len(text) > _NODE_DETAIL_CHARS:
        return _clip(text, _NODE_DETAIL_CHARS, truncated=True), True
    return value, False


def _clip(text: str, limit: int, *, truncated: bool = False) -> str:
    return text[: limit - len(_TRUNCATED)] + _TRUNCATED if truncated or len(text) > limit else text


async def _saved(context: ToolExecutionContext) -> list[dict[str, object]]:
    try:
        workspace = await asyncio.to_thread(context.agent_workspace_root, create=False)
        saved = await asyncio.to_thread(list_saved, workspace)
    except (OSError, ValueError) as exc:
        raise WorkflowRunStoreError(str(exc)) from exc
    return [{"name": item.name, "description": item.description, "args": item.args} for item in saved]


def _runtime() -> tuple[WorkflowEngine, ToolRuntimeContext]:
    context = get_tool_runtime_context()
    if context is None or context.orchestrator is None:
        msg = "Workflows need an active room context."
        raise WorkflowRunStoreError(msg)
    return context.orchestrator.workflow_engine, context


def _waiting_runtime() -> tuple[WorkflowEngine, ToolRuntimeContext]:
    """Return the runtime of a call that waits for its run itself, which only a call inside another agent's turn may."""
    engine, context = _runtime()
    if running_child_id() is None and not workflow_jobs_enabled(context.config, context.runtime_paths):
        # A top-level call is a job or nothing.
        raise WorkflowRunStoreError(_NEEDS_JOBS)
    return engine, context


def _headless_context() -> DetachedToolRuntime | None:
    authority = get_detached_requester_context()
    if authority is None or (host := authority.workflow_host) is None:
        return None
    identity = current_execution_identity()
    observation = running_child_run()
    child = None if observation is None else observation.child
    expected = host.lead if child is None else child_execution_identity(child)
    if (
        identity is None
        or identity != expected
        or identity.requester_id != authority.requester_id
        or (child is not None and child.workflow_run_id is not None)
    ):
        msg = "Workflow call does not belong to this headless turn."
        raise WorkflowRunStoreError(msg)
    return DetachedToolRuntime(
        authority,
        identity,
        correlation_id=host.correlation_id,
        persona=None if child is None else child.persona,
    )


@asynccontextmanager
async def _detached_store(context: DetachedToolRuntime) -> AsyncIterator[WorkflowRunStore]:
    open_store = partial(open_workflow_run_store, context.runtime_paths, config=context.config)
    store = await run_blocking_or_compensate(open_store, lambda opened: opened.close())
    try:
        yield store
    finally:
        await run_blocking_until_complete(store.close)


@asynccontextmanager
async def _storage() -> AsyncIterator[tuple[WorkflowRunStore, ToolExecutionContext]]:
    if (detached := _headless_context()) is not None:
        async with _detached_store(detached) as store:
            yield store, detached
    else:
        engine, context = _runtime()
        yield engine.store, context


def _owned(store: WorkflowRunStore, context: ToolExecutionContext, run_id: str) -> WorkflowRun:
    run = owned_run(store, run_id, agent_name=context.agent_name, requester_id=context.requester_id)
    if isinstance(context, DetachedToolRuntime) and not matches_detached_owner(run, context.execution_identity):
        raise WorkflowRunNotFoundError(run_id)
    return run


async def _current_owned_run(store: WorkflowRunStore, context: ToolExecutionContext, run_id: str) -> WorkflowRun:
    run = await run_blocking_until_complete(_owned, store, context, run_id)
    if isinstance(context, DetachedToolRuntime) and run.state not in TERMINAL_RUN_STATES:
        host = context.authority.workflow_host
        assert host is not None
        (run,) = await host.recover(context, store, [run])
    return run


async def _cancel_detached_workflow(
    context: DetachedToolRuntime,
    store: WorkflowRunStore,
    run: WorkflowRun,
) -> WorkflowRun:
    turn = current_detached_job_turn(context.runtime_paths, context.execution_identity, depth=0)
    if turn is not None and (runtime := turn.session.runtime) is not None:
        session = turn.session
        for job in runtime.retained_jobs():
            if (
                job.is_terminal
                or job.owner != session.lead
                or (job.adapter.get("workflow"), job.adapter.get("workflow_owner")) != (run.run_id, run.owner)
            ):
                continue
            reserved = session.reserve_notices((job,))
            try:
                await runtime.cancel(job.job_id, owner=session.lead, depth=0, drain=True)
                ended = await run_blocking_until_complete(_owned, store, context, run.run_id)
            except BaseException:
                session.finish_notices(reserved, delivered=False)
                raise
            session.finish_notices(reserved, delivered=True)
            return ended
    if run.state in TERMINAL_RUN_STATES:
        return run
    msg = "Cancel the awaiting tool call or headless send that owns this live workflow."
    raise WorkflowRunStoreError(msg)


def _outer_call() -> tuple[str, str, int] | None:
    """Return the run, the node and its generation of the workflow call this call is made in, if it is made in one.

    That is the turn of an agent a run started, or a script's own `tool()` call.
    """
    child = running_child_run()
    if child is None or child.child.workflow_run_id is None:
        return calling_node()
    return child.child.workflow_run_id, str(child.child.workflow_node_key), child.child.workflow_generation or 1


def _inline_origin(context: ToolRuntimeContext) -> str:
    """Return the key a call that waits for its run owns that run by: its owner, its model run, and the call.

    A delivery of the same call finds its run again by it. A provider's call ID alone is never a key, so a call
    without its run gets a key of its own and is never found again.
    """
    call = current_tool_call()
    if call is None or not call.context.run_id or not call.context.call_id:
        return f"inline:{uuid4().hex}"
    return "inline:" + legacy_call_job_id(context.execution_identity, call.context.run_id, call.context.call_id)
